"""Build gitignored local model bundle, preset previews, and sample DICOM ZIPs."""

from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path

import joblib

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_geometry_dose_validation import discover_patient_series_strict, load_modmap  # noqa: E402
from webapp.dicom_extract import get_or_build_cohort_preview  # noqa: E402
from webapp.model_service import PRESETS, CochlearModelService, build_model_bundle  # noqa: E402
from webapp.neural_models import build_cohort_point_clouds, build_cohort_unet_cubes  # noqa: E402

V2_CSV = REPO_ROOT / "datasets" / "geometry_features_v2_coherent_edt_ibsi_142.csv"
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
CLOUDS_PATH = ARTIFACTS_DIR / "point_clouds_142.npz"
UNET_CUBES_PATH = ARTIFACTS_DIR / "unet_cubes_142.npz"
WEIGHTS_DIR = ARTIFACTS_DIR / "weights"
PREVIEW_DIR = ARTIFACTS_DIR / "previews"
SAMPLES_DIR = Path(__file__).resolve().parent / "sample_uploads"

DEFAULT_DATA_ROOT = Path(
    os.environ.get("AIIM_GK_DATA_DIR", "/home/jordinia/Documents/Projects/aiim-gamma-knife-research/data")
)
IDC_ROOT = DEFAULT_DATA_ROOT / "idc" / "vestibular_schwannoma_seg"
MODMAP_CSV = DEFAULT_DATA_ROOT / "supplementary" / "DirectoryNamesMappingModality.csv"


def _write_sample_zip(patient_id: str, out_zip: Path, include_rtdose: bool) -> None:
    modmap = load_modmap(MODMAP_CSV)
    smap = discover_patient_series_strict(patient_id, IDC_ROOT, modmap)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for dcm in smap["T1 image"][1]:
            zf.write(dcm, arcname=f"MR_T1/{dcm.name}")
        rtss = smap["T1 RTSTRUCT"][1][0]
        zf.write(rtss, arcname=f"RTSTRUCT/{rtss.name}")
        if include_rtdose:
            dose = smap["T1 RTDOSE"][1][0]
            zf.write(dose, arcname=f"RTDOSE/{dose.name}")


def main() -> None:
    t0 = time.perf_counter()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Fitting 5-fold G3 GP + G2b Elastic Net bundle from {V2_CSV.name} ...")
    bundle = build_model_bundle(V2_CSV)
    joblib.dump(bundle, BUNDLE_PATH)

    m = bundle["metrics"]
    g3_mae = m["g3_gp"]["oof_mae_gy"]
    g2b_mae = m["g2b_enet"]["oof_mae_gy"]
    g3_caught = m["g3_gp"]["warning_caught"]
    g3_flagged = m["g3_gp"]["warning_flagged"]

    print(f"      G3 GP OOF MAE      : {g3_mae:.5f} Gy (conformal 80% warning: {g3_caught}/26 caught, {g3_flagged}/142 flagged)")
    print(f"      G2b ENet OOF MAE   : {g2b_mae:.5f} Gy (conformal 80% warning: {m['g2b_enet']['warning_caught']}/26 caught, {m['g2b_enet']['warning_flagged']}/142 flagged)")

    assert abs(g3_mae - 0.62413) < 0.002, f"G3 MAE mismatch: {g3_mae}"
    assert abs(g2b_mae - 0.62627) < 0.002, f"G2b MAE mismatch: {g2b_mae}"
    assert g3_caught == 22, f"G3 caught mismatch: {g3_caught}"
    assert g3_flagged == 42, f"G3 flagged mismatch: {g3_flagged}"

    if IDC_ROOT.is_dir() and MODMAP_CSV.is_file():
        print("[2/4] Caching zoomed MRI + 3D contour previews for 5 presets ...")
        for p in PRESETS:
            pid = p["patient_id"]
            prev = get_or_build_cohort_preview(pid, PREVIEW_DIR, IDC_ROOT, MODMAP_CSV)
            assert prev.get("available"), f"Preview build failed for {pid}"
            print(f"      {pid}: slice {prev['slice_index']}/{prev['slice_count']}, crop {prev['crop_width_mm']} mm")

        print("[3/4] Creating untracked local DICOM ZIP fixtures in webapp/sample_uploads/ ...")
        plan_zip = SAMPLES_DIR / "VS-SEG-008_t1_plan.zip"
        preplan_zip = SAMPLES_DIR / "VS-SEG-004_t1_preplan.zip"
        _write_sample_zip("VS-SEG-008", plan_zip, include_rtdose=True)
        _write_sample_zip("VS-SEG-004", preplan_zip, include_rtdose=False)
        print(f"      {plan_zip.name}: {plan_zip.stat().st_size / 1e6:.1f} MB")
        print(f"      {preplan_zip.name}: {preplan_zip.stat().st_size / 1e6:.1f} MB")

        if "--rebuild-clouds" in sys.argv or not CLOUDS_PATH.is_file():
            print("[4/5] Extracting 142 flux_faces (320, 8) surface point clouds ...")
            pids = [r["patient_id"] for r in bundle["cohort"]]
            info = build_cohort_point_clouds(pids, IDC_ROOT, MODMAP_CSV, CLOUDS_PATH, workers=8)
            print(f"      Saved {CLOUDS_PATH.name}: {info}")
        else:
            print(f"[4/5] Reusing cached {CLOUDS_PATH.name} (pass --rebuild-clouds to regenerate)")

        if "--rebuild-cubes" in sys.argv or not UNET_CUBES_PATH.is_file():
            print("[5/5] Extracting 142 64^3 1 mm T1 cubes for 3D U-Net ...")
            pids = [r["patient_id"] for r in bundle["cohort"]]
            uinfo = build_cohort_unet_cubes(pids, IDC_ROOT, MODMAP_CSV, UNET_CUBES_PATH, workers=8)
            print(f"      Saved {UNET_CUBES_PATH.name}: {uinfo}")
        else:
            print(f"[5/5] Reusing cached {UNET_CUBES_PATH.name} (pass --rebuild-cubes to regenerate)")
    else:
        print("[2/5] Local IDC directory not found; skipping previews, sample ZIPs, point clouds, and U-Net cubes.")

    svc = CochlearModelService.load(
        BUNDLE_PATH,
        point_clouds_path=CLOUDS_PATH,
        unet_cubes_path=UNET_CUBES_PATH,
    )
    loaded = [m for m in svc.list_models() if m["id"] in ("gcag", "pointnet", "unet_dense") and m["available"]]
    if loaded:
        expected = {"gcag": (0.5723, 0.002), "pointnet": (0.5728, 0.002), "unet_dense": (0.5991, 0.005)}
        for m in loaded:
            print(
                f"      Neural ready [{m['device']}]: {m['id']} OOF MAE={m['oof_mae_gy']:.4f} Gy "
                f"({m['warning_caught']}/26 caught, {m['warning_flagged']}/142 flagged)"
            )
            tgt, tol = expected[m["id"]]
            assert abs(m["oof_mae_gy"] - tgt) < tol, f"{m['id']} OOF MAE {m['oof_mae_gy']} != {tgt} ± {tol}"
    else:
        print(f"      Neural weights not yet present; drop checkpoints into {WEIGHTS_DIR}")

    elapsed = time.perf_counter() - t0
    print(f"Done in {elapsed:.1f}s -> {BUNDLE_PATH}")


if __name__ == "__main__":
    main()
