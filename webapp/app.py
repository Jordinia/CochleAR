"""FastAPI server for the local CochleAR live-inference clinical QA web app."""

from __future__ import annotations

import os
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from webapp.dicom_extract import extract_from_dicom_zip, get_or_build_cohort_preview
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


def _ensure_service() -> CochlearModelService:
    if not BUNDLE_PATH.is_file():
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        bundle = build_model_bundle(V2_CSV)
        joblib.dump(bundle, BUNDLE_PATH)
    return CochlearModelService.load(BUNDLE_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = _ensure_service()
    yield


app = FastAPI(
    title="CochleAR Clinical QA (Live G3/G2b)",
    version="1.0.0",
    lifespan=lifespan,
)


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
    res["preview"] = preview
    return res


@app.post("/api/predict-dicom")
async def predict_dicom(
    file: UploadFile = File(...),
    rx_gy: float = Form(12.0),
    model_id: str = Form("g3_gp"),
    candidate_dose_gy: str | None = Form(None),
) -> dict[str, Any]:
    svc = _get_service()
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded ZIP exceeds 200 MB limit.")

    manual_cand: float | None = None
    if candidate_dose_gy is not None and candidate_dose_gy.strip() != "":
        try:
            manual_cand = float(candidate_dose_gy)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="candidate_dose_gy must be numeric.") from exc

    try:
        extracted = extract_from_dicom_zip(raw, rx_gy=rx_gy)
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
        )
    except (ValueError, zipfile.BadZipFile) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    res["has_rtdose"] = extracted["has_rtdose"]
    res["roi_names"] = extracted["roi_names"]
    res["mr_slice_count"] = extracted["mr_slice_count"]
    res["extract_ms"] = extracted["extract_ms"]
    res["preview"] = extracted["preview"]
    return res


app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
