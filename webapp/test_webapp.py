"""Automated verification suite for the CochleAR live-inference web app."""

from __future__ import annotations

import io
import math
import sys
import zipfile
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from webapp.app import app  # noqa: E402
from webapp.model_service import F_GEOM, evaluate_plan  # noqa: E402

V2_CSV = REPO_ROOT / "datasets" / "geometry_features_v2_coherent_edt_ibsi_142.csv"
SAMPLES_DIR = Path(__file__).resolve().parent / "sample_uploads"
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _check_static_guardrails() -> None:
    forbidden = ["https://cdn", "fonts.googleapis", ">Safe<", "Cleared", "False alarm", "Optimal"]
    for fp in sorted(STATIC_DIR.iterdir()):
        if not fp.is_file():
            continue
        txt = fp.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in txt, f"Forbidden token {token!r} found in {fp.name}"
    print("[PASS] Static offline & clinical wording guardrail scan")


def _check_boundary_equality() -> None:
    ev_4 = evaluate_plan(4.0, 4.0)
    assert ev_4["fixed_rule"]["triggered"] is False, f"4.0 exact should not trigger: {ev_4}"
    assert ev_4["cochlear_rule"]["flagged"] is False, f"ub exact should not flag: {ev_4}"
    assert ev_4["state"] == "within_both"
    ev_eps = evaluate_plan(4.0001, 4.0)
    assert ev_eps["fixed_rule"]["triggered"] is True
    assert ev_eps["cochlear_rule"]["flagged"] is True
    print("[PASS] Boundary equality (4.00 Gy and upper bound exact)")


def main() -> None:
    _check_static_guardrails()
    _check_boundary_equality()

    v2_df = pd.read_csv(V2_CSV).set_index("patient")

    with TestClient(app) as client:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200, r_health.text
        h = r_health.json()
        assert h["status"] == "ok" and h["cohort_n"] == 142
        print(f"[PASS] GET /api/health (cohort_n={h['cohort_n']}, idc={h['idc_available']})")

        r_coh = client.get("/api/cohort")
        assert r_coh.status_code == 200
        coh = r_coh.json()
        assert coh["cohort_n"] == 142
        assert coh["default_patient_id"] == "VS-SEG-008"
        for row in coh["cohort"]:
            assert math.isfinite(row["min_dist_mm"]) and math.isfinite(row["planned_dmean_gy"])
        print("[PASS] GET /api/cohort (142 finite cases, default VS-SEG-008)")

        # VS-SEG-008 (real unshifted sub-4 Gy flagged by G3)
        r008 = client.post("/api/predict-case", json={"patient_id": "VS-SEG-008", "model_id": "g3_gp"}).json()
        p008 = r008["prediction"]
        assert abs(p008["expected_mean_gy"] - 2.56) < 0.05, p008
        assert abs(p008["upper_bound_gy"] - 2.98) < 0.08, p008
        assert r008["plan_evaluation"]["fixed_rule"]["triggered"] is False
        assert r008["plan_evaluation"]["cochlear_rule"]["flagged"] is True
        assert r008["plan_evaluation"]["state"] == "above_bound_only"
        assert r008["prediction"]["provenance"]["mode"] == "out_of_fold"
        print(f"[PASS] VS-SEG-008 G3: pred={p008['expected_mean_gy']:.3f}, ub={p008['upper_bound_gy']:.3f}, state={r008['plan_evaluation']['state']}, {p008['inference_ms']} ms")

        # G2b check + Rx override switches to ensemble_5fold
        r008_g2b = client.post("/api/predict-case", json={"patient_id": "VS-SEG-008", "model_id": "g2b_enet"}).json()
        assert r008_g2b["prediction"]["provenance"]["mode"] == "out_of_fold"
        r008_rx = client.post("/api/predict-case", json={"patient_id": "VS-SEG-008", "model_id": "g3_gp", "rx_gy": 13.0}).json()
        assert r008_rx["prediction"]["provenance"]["mode"] == "ensemble_5fold"
        print(f"[PASS] G2b + Rx override routing (G2b pred={r008_g2b['prediction']['expected_mean_gy']:.3f}, Rx=13 mode=ensemble_5fold)")

        # GCAG disabled guard
        r_gcag = client.post("/api/predict-case", json={"patient_id": "VS-SEG-008", "model_id": "gcag"})
        assert r_gcag.status_code == 400
        print("[PASS] Disabled GCAG slot returns HTTP 400 cleanly")

        # VS-SEG-004 within_both at 2.66 -> above_bound_only at 3.66
        r004_a = client.post("/api/predict-case", json={"patient_id": "VS-SEG-004", "model_id": "g3_gp"}).json()
        assert r004_a["plan_evaluation"]["state"] == "within_both", r004_a["plan_evaluation"]
        r004_b = client.post(
            "/api/predict-case",
            json={"patient_id": "VS-SEG-004", "model_id": "g3_gp", "candidate_dose_gy": 3.66},
        ).json()
        assert r004_b["plan_evaluation"]["state"] == "above_bound_only", r004_b["plan_evaluation"]
        print("[PASS] VS-SEG-004 flips within_both (2.66) -> above_bound_only (3.66)")

        # VS-SEG-003 above_4gy_only at 5.20
        r003 = client.post("/api/predict-case", json={"patient_id": "VS-SEG-003", "model_id": "g3_gp"}).json()
        assert r003["plan_evaluation"]["state"] == "above_4gy_only", r003["plan_evaluation"]
        print(f"[PASS] VS-SEG-003 state=above_4gy_only (planned={r003['recorded_dmean_gy']:.2f}, ub={r003['prediction']['upper_bound_gy']:.2f})")

        # Real DICOM ZIP parity checks (when sample_uploads exist)
        plan_zip = SAMPLES_DIR / "VS-SEG-008_t1_plan.zip"
        preplan_zip = SAMPLES_DIR / "VS-SEG-004_t1_preplan.zip"
        if plan_zip.is_file():
            with open(plan_zip, "rb") as f:
                resp = client.post(
                    "/api/predict-dicom",
                    files={"file": (plan_zip.name, f, "application/zip")},
                    data={"rx_gy": "12.0", "model_id": "g3_gp"},
                )
            assert resp.status_code == 200, resp.text
            d = resp.json()
            assert d["has_rtdose"] is True
            assert d["candidate_source"] == "rtdose"
            ref = v2_df.loc["VS-SEG-008"]
            max_diff = max(abs(d["features"][c] - float(ref[c])) for c in F_GEOM)
            assert max_diff <= 1e-5, f"VS-SEG-008 F_GEOM parity diff {max_diff}"
            dose_diff = abs(d["plan_evaluation"]["candidate_dose_gy"] - float(ref["co_dmean_gy"]))
            assert dose_diff <= 1e-5, f"VS-SEG-008 RTDOSE parity diff {dose_diff}"
            assert d["preview"]["available"] is True and d["preview"]["image_data_url"].startswith("data:image/png;base64,")
            assert len(d["preview"]["paths_mm"]["tumor"]) > 0 and len(d["preview"]["paths_mm"]["cochlea"]) > 0
            print(f"[PASS] DICOM ZIP VS-SEG-008 plan: max_feat_diff={max_diff:.2e}, dose_diff={dose_diff:.2e}, extract={d['extract_ms']} ms")

        if preplan_zip.is_file():
            with open(preplan_zip, "rb") as f:
                resp = client.post(
                    "/api/predict-dicom",
                    files={"file": (preplan_zip.name, f, "application/zip")},
                    data={"rx_gy": "13.0", "model_id": "g3_gp"},
                )
            assert resp.status_code == 200, resp.text
            d = resp.json()
            assert d["has_rtdose"] is False
            assert d["plan_evaluation"] is None
            assert d["recorded_dmean_gy"] is None
            ref = v2_df.loc["VS-SEG-004"]
            max_diff = max(abs(d["features"][c] - float(ref[c])) for c in F_GEOM)
            assert max_diff <= 1e-5, f"VS-SEG-004 F_GEOM parity diff {max_diff}"
            print(f"[PASS] DICOM ZIP VS-SEG-004 pre-plan: has_rtdose=False, max_feat_diff={max_diff:.2e}, extract={d['extract_ms']} ms")

        # Negative ZIP tests
        r_bad = client.post(
            "/api/predict-dicom",
            files={"file": ("corrupt.zip", b"not a real zip", "application/zip")},
            data={"rx_gy": "12.0", "model_id": "g3_gp"},
        )
        assert r_bad.status_code == 400, r_bad.text

        # RTSTRUCT-only zip (missing MR slices)
        if plan_zip.is_file():
            buf = io.BytesIO()
            with zipfile.ZipFile(plan_zip, "r") as zin, zipfile.ZipFile(buf, "w") as zout:
                for name in zin.namelist():
                    if name.startswith("RTSTRUCT/"):
                        zout.writestr(name, zin.read(name))
            r_no_mr = client.post(
                "/api/predict-dicom",
                files={"file": ("rtstruct_only.zip", buf.getvalue(), "application/zip")},
                data={"rx_gy": "12.0", "model_id": "g3_gp"},
            )
            assert r_no_mr.status_code == 400, r_no_mr.text
        print("[PASS] Negative tests: corrupt ZIP and RTSTRUCT-only ZIP return HTTP 400")

        r_idx = client.get("/")
        assert r_idx.status_code == 200 and "CochleAR" in r_idx.text
        print("[PASS] GET / serves offline index.html")

    print("ALL WEBAPP VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
