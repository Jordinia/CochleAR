"""FastAPI server for the local CochleAR research demo."""

from __future__ import annotations

import os
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from webapp.dicom_extract import (
    extract_from_dicom_zip,
    get_or_build_cohort_preview,
    render_dose_overlay,
)
from webapp.model_service import (
    BENCHMARKS,
    PRESETS,
    CochlearModelService,
    build_model_bundle,
)

WEBAPP_DIR = Path(__file__).resolve().parent
REPO_ROOT = WEBAPP_DIR.parent
V2_CSV = REPO_ROOT / "datasets" / "geometry_features_v2_coherent_edt_ibsi_142.csv"
ARTIFACTS_DIR = WEBAPP_DIR / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
CLOUDS_PATH = ARTIFACTS_DIR / "point_clouds_142.npz"
UNET_CUBES_PATH = ARTIFACTS_DIR / "unet_cubes_142.npz"
PREVIEW_DIR = ARTIFACTS_DIR / "previews"
STATIC_DIR = WEBAPP_DIR / "static"

DEFAULT_DATA_ROOT = Path(
    os.environ.get("AIIM_GK_DATA_DIR", "/home/jordinia/Documents/Projects/aiim-gamma-knife-research/data")
)
IDC_ROOT = DEFAULT_DATA_ROOT / "idc" / "vestibular_schwannoma_seg"
MODMAP_CSV = DEFAULT_DATA_ROOT / "supplementary" / "DirectoryNamesMappingModality.csv"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024


class PredictCaseRequest(BaseModel):
    patient_id: str
    model_id: str = "g3_gp"
    rx_gy: float | None = Field(default=None, ge=4.0, le=30.0)
    candidate_dose_gy: float | None = Field(default=None, ge=0.0, le=30.0)
    pre_plan_only: bool = False
    include_dose_map: bool = False


def _ensure_service() -> CochlearModelService:
    if not BUNDLE_PATH.is_file():
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        bundle = build_model_bundle(V2_CSV)
        joblib.dump(bundle, BUNDLE_PATH)
    return CochlearModelService.load(
        BUNDLE_PATH,
        point_clouds_path=CLOUDS_PATH,
        unet_cubes_path=UNET_CUBES_PATH,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = _ensure_service()
    yield


app = FastAPI(
    title="CochleAR dose review (research demo)",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def _no_stale_cache(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    elif path in ("/", "/index.html"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def _get_service() -> CochlearModelService:
    svc: CochlearModelService | None = getattr(app.state, "service", None)
    if svc is None:
        svc = _ensure_service()
        app.state.service = svc
    return svc


@app.get("/api/health")
def health() -> dict[str, Any]:
    svc = _get_service()
    return {
        "status": "ok",
        "cohort_n": len(svc.patient_ids),
        "idc_available": IDC_ROOT.is_dir(),
        "models": svc.list_models(),
    }


@app.get("/api/cohort")
def cohort() -> dict[str, Any]:
    svc = _get_service()
    rows = [
        {
            "patient_id": r["patient_id"],
            "rx_gy": r["rx_gy"],
            "min_dist_mm": r["min_dist_mm"],
            "tv_vol_cc": r["tv_vol_cc"],
            "planned_dmean_gy": r["planned_dmean_gy"],
            "exceed_4gy": r["exceed_4gy"],
            "fold": r["fold"],
        }
        for r in svc.bundle["cohort"]
    ]
    return {
        "cohort_n": len(rows),
        "default_patient_id": PRESETS[0]["patient_id"],
        "default_model_id": svc.default_model_id(),
        "presets": PRESETS,
        "models": svc.list_models(),
        "benchmarks": BENCHMARKS,
        "cohort": rows,
    }


@app.post("/api/predict-case")
def predict_case(req: PredictCaseRequest) -> dict[str, Any]:
    svc = _get_service()
    try:
        res = svc.predict_case(
            patient_id=req.patient_id,
            model_id=req.model_id,
            rx_override=req.rx_gy,
            candidate_dose_gy=req.candidate_dose_gy,
            pre_plan_only=req.pre_plan_only,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        preview = get_or_build_cohort_preview(req.patient_id, PREVIEW_DIR, IDC_ROOT, MODMAP_CSV)
    except Exception:
        preview = {"available": False}
    dose_info = res.pop("_dose_map_info", None)
    if dose_info is None and req.include_dose_map:
        dose_info = svc.predict_dose_map_for_case(req.patient_id, rx_override=req.rx_gy)
    if dose_info is not None and preview.get("available") and preview.get("crop_plane"):
        ov = render_dose_overlay(
            dose_info["dose_map_zyx"],
            dose_info["cube_center_lps"],
            preview["crop_plane"],
            res["rx_gy"],
        )
        ov["inference_ms"] = dose_info.get("inference_ms", res["prediction"]["inference_ms"])
        ov["device"] = dose_info.get("device", res["prediction"]["provenance"]["device"])
        res["dose_overlay"] = ov
    else:
        res["dose_overlay"] = None
    res["preview"] = preview
    return res


@app.post("/api/predict-dicom")
async def predict_dicom(
    file: UploadFile = File(...),
    rx_gy: float = Form(12.0),
    model_id: str = Form("g3_gp"),
    candidate_dose_gy: str | None = Form(None),
    include_dose_map: bool = Form(False),
) -> dict[str, Any]:
    svc = _get_service()
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded ZIP exceeds 200 MB limit.")

    manual_cand: float | None = None
    if candidate_dose_gy is not None and candidate_dose_gy.strip() != "":
        try:
            manual_cand = float(candidate_dose_gy)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="candidate_dose_gy must be numeric.") from exc

        if not 0.0 <= manual_cand <= 30.0:
            raise HTTPException(status_code=400, detail="Enter a mean dose between 0 and 30 Gy.")

    try:
        need_cloud = model_id in ("gcag", "pointnet")
        need_cube = model_id == "unet_dense" or (include_dose_map and "unet_dense" in svc.neural_runners)
        extracted = extract_from_dicom_zip(
            raw,
            rx_gy=rx_gy,
            include_point_cloud=need_cloud,
            include_unet_cube=need_cube,
        )
        if manual_cand is not None:
            cand_val = manual_cand
            cand_source = "manual"
        elif extracted["planned_cochlea_mean_gy"] is not None:
            cand_val = extracted["planned_cochlea_mean_gy"]
            cand_source = "rtdose"
        else:
            cand_val = None
            cand_source = "none"

        res = svc.predict_features(
            features=extracted["features"],
            model_id=model_id,
            candidate_dose_gy=cand_val,
            tv_vol_cc=extracted["tv_vol_cc"],
            laterality=extracted["laterality"],
            patient_id=extracted["patient_id"],
            candidate_source=cand_source,
            point_cloud_mm=extracted.get("point_cloud_mm"),
            unet_cube=extracted.get("unet_cube"),
        )
    except (ValueError, zipfile.BadZipFile) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    dose_info = res.pop("_dose_map_info", None)
    if dose_info is None and include_dose_map:
        dose_info = svc.predict_dose_map_for_cube(extracted.get("unet_cube"), res["rx_gy"])
    preview = extracted["preview"]
    if dose_info is not None and preview.get("available") and preview.get("crop_plane"):
        ov = render_dose_overlay(
            dose_info["dose_map_zyx"],
            dose_info["cube_center_lps"],
            preview["crop_plane"],
            res["rx_gy"],
        )
        ov["inference_ms"] = dose_info.get("inference_ms", res["prediction"]["inference_ms"])
        ov["device"] = dose_info.get("device", res["prediction"]["provenance"]["device"])
        res["dose_overlay"] = ov
    else:
        res["dose_overlay"] = None

    # Preserve the measured value even when the form supplies a manual comparison.
    res["recorded_dmean_gy"] = extracted["planned_cochlea_mean_gy"]
    res["has_rtdose"] = extracted["has_rtdose"]
    res["roi_names"] = extracted["roi_names"]
    res["mr_slice_count"] = extracted["mr_slice_count"]
    res["extract_ms"] = extracted["extract_ms"]
    res["preview"] = preview
    return res


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
