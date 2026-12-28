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
    forbidden += ["Hospital 4.00 Gy Rule", "anatomical twins", "pGt4Val", "Post-Plan QA Check"]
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
        assert r_coh.headers.get("cache-control") == "no-store", r_coh.headers
        coh = r_coh.json()
        assert coh["cohort_n"] == 142
        assert coh["default_patient_id"] == "VS-SEG-008"
        for row in coh["cohort"]:
            assert math.isfinite(row["min_dist_mm"]) and math.isfinite(row["planned_dmean_gy"])
        print("[PASS] GET /api/cohort (142 finite cases, default VS-SEG-008)")

        # Separate pre-plan warnings from post-plan reviews (report Table 3).
        svc = app.state.service
        for mid, warnings, flags in (("g3_gp", 42, 27), ("g2b_enet", 38, 26)):
            cases = [svc.predict_case(pid, mid) for pid in svc.patient_ids]
            assert sum(c["prediction"]["pre_plan_above_4gy"] for c in cases) == warnings
            assert sum(c["plan_evaluation"]["cochlear_rule"]["flagged"] for c in cases) == flags
        print("[PASS] Pre-plan warnings and post-plan flags across both models")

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

        # Real weights checks (all 5 models live: GCAG, PointNet, 3D U-Net, G3 GP, G2b ENet)
        avail = {m["id"]: m["available"] for m in coh["models"]}
        weights_loaded = avail.get("gcag") and avail.get("pointnet") and avail.get("unet_dense")
        if weights_loaded:
            import torch

            assert coh["default_model_id"] == "gcag", coh["default_model_id"]
            expected_dev_prefix = "GPU" if torch.cuda.is_available() else "CPU"
            for mid, ref_008, tol in (
                ("gcag", 2.7137, 0.01),
                ("pointnet", 2.6116, 0.01),
                ("unet_dense", 2.6101, 0.02),
            ):
                r = client.post("/api/predict-case", json={"patient_id": "VS-SEG-008", "model_id": mid})
                assert r.status_code == 200, f"{mid}: {r.text}"
                body = r.json()
                pred = body["prediction"]
                assert abs(pred["expected_mean_gy"] - ref_008) <= tol, (
                    f"{mid} VS-SEG-008 mismatch: {pred['expected_mean_gy']:.4f} vs {ref_008}"
                )
                assert pred["provenance"]["mode"] == "out_of_fold"
                assert pred["provenance"]["device"].startswith(expected_dev_prefix), pred["provenance"]
                if mid == "unet_dense":
                    ov = body.get("dose_overlay")
                    assert ov and ov["available"] is True, ov
                    assert ov["image_data_url"].startswith("data:image/png;base64,")
                    assert len(ov["isodoses"]["4gy"]) > 0, ov["isodoses"]
                    assert ov["note"] == "U-Net prediction"
                    assert ov["inference_ms"] > 0
                    assert ov["device"].startswith(expected_dev_prefix)
                print(
                    f"[PASS] Real {mid} VS-SEG-008: pred={pred['expected_mean_gy']:.4f} "
                    f"(ref {ref_008:.4f}), ub={pred['upper_bound_gy']:.3f}, "
                    f"dev={pred['provenance']['device']}, {pred['inference_ms']} ms"
                )

            # On-demand 3D U-Net dose overlay while using GCAG scalar predictor
            r_gcag_map = client.post(
                "/api/predict-case",
                json={"patient_id": "VS-SEG-008", "model_id": "gcag", "include_dose_map": True},
            )
            assert r_gcag_map.status_code == 200
            d_gm = r_gcag_map.json()
            assert abs(d_gm["prediction"]["expected_mean_gy"] - 2.7137) <= 0.01
            assert d_gm["dose_overlay"] and d_gm["dose_overlay"]["available"] is True
            assert d_gm["dose_overlay"]["inference_ms"] > 0
            assert d_gm["dose_overlay"]["device"].startswith(expected_dev_prefix)
            print(
                f"[PASS] On-demand 3D U-Net dose overlay alongside GCAG "
                f"({d_gm['dose_overlay']['device']} {d_gm['dose_overlay']['inference_ms']} ms)"
            )

            # Verify disabled-weights guard using a clean empty weights_dirs service
            from webapp.model_service import CochlearModelService

            empty_svc = CochlearModelService.load(
                Path(__file__).resolve().parent / "artifacts" / "model_bundle.joblib",
                weights_dirs=[],
            )
            orig_svc = app.state.service
            app.state.service = empty_svc
            try:
                r_gcag = client.post("/api/predict-case", json={"patient_id": "VS-SEG-008", "model_id": "gcag"})
                assert r_gcag.status_code == 400
            finally:
                app.state.service = orig_svc
            print("[PASS] Disabled GCAG slot returns HTTP 400 cleanly (isolated empty-weights service)")
        else:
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
            assert all(row["patient_id"] != d["patient_id"] for row in d["twins"])
            assert d["prediction"]["provenance"]["mode"] == "ensemble_5fold"
            ref = v2_df.loc["VS-SEG-008"]
            max_diff = max(abs(d["features"][c] - float(ref[c])) for c in F_GEOM)
            assert max_diff <= 1e-5, f"VS-SEG-008 F_GEOM parity diff {max_diff}"
            dose_diff = abs(d["plan_evaluation"]["candidate_dose_gy"] - float(ref["co_dmean_gy"]))
            assert dose_diff <= 1e-5, f"VS-SEG-008 RTDOSE parity diff {dose_diff}"
            assert d["preview"]["available"] is True and d["preview"]["image_data_url"].startswith("data:image/png;base64,")
            assert len(d["preview"]["paths_mm"]["tumor"]) > 0 and len(d["preview"]["paths_mm"]["cochlea"]) > 0
            print(f"[PASS] DICOM ZIP VS-SEG-008 plan: max_feat_diff={max_diff:.2e}, dose_diff={dose_diff:.2e}, extract={d['extract_ms']} ms")

            manual = client.post(
                "/api/predict-dicom",
                files={"file": (plan_zip.name, plan_zip.read_bytes(), "application/zip")},
                data={"rx_gy": "12", "candidate_dose_gy": "4.20"},
            ).json()
            assert manual["candidate_source"] == "manual"
            assert manual["plan_evaluation"]["candidate_dose_gy"] == 4.20
            assert manual["recorded_dmean_gy"] == d["recorded_dmean_gy"]
            print("[PASS] Manual comparison preserves the extracted RTDOSE for Reset")

            if weights_loaded:
                zip_bytes = plan_zip.read_bytes()
                for mid in ("gcag", "pointnet", "unet_dense"):
                    resp_n = client.post(
                        "/api/predict-dicom",
                        files={"file": (plan_zip.name, zip_bytes, "application/zip")},
                        data={"rx_gy": "12.0", "model_id": mid},
                    )
                    assert resp_n.status_code == 200, f"{mid}: {resp_n.text}"
                    dn = resp_n.json()
                    assert dn["model_id"] == mid
                    assert dn["prediction"]["provenance"]["mode"] == "ensemble_5fold"
                    assert math.isfinite(dn["prediction"]["expected_mean_gy"])
                    assert math.isfinite(dn["prediction"]["upper_bound_gy"])
                    m_diff = max(abs(dn["features"][c] - float(ref[c])) for c in F_GEOM)
                    assert m_diff <= 1e-5, f"{mid} ZIP feature diff {m_diff}"
                    if mid == "unet_dense":
                        assert dn["dose_overlay"]["available"] is True
                        assert dn["dose_overlay"]["image_data_url"].startswith("data:image/png;base64,")
                    print(
                        f"[PASS] Live DICOM ZIP {mid}: pred={dn['prediction']['expected_mean_gy']:.3f}, "
                        f"ub={dn['prediction']['upper_bound_gy']:.3f}, "
                        f"dev={dn['prediction']['provenance']['device']}, {dn['prediction']['inference_ms']} ms"
                    )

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
            assert all(d["preview"]["outlines"][roi] for roi in ("tumor", "cochlea"))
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

            buf = io.BytesIO(plan_zip.read_bytes())
            with zipfile.ZipFile(buf, "a") as archive:
                dose = next(name for name in archive.namelist() if name.startswith("RTDOSE/"))
                archive.writestr("second-dose.dcm", archive.read(dose))
            multiple = client.post(
                "/api/predict-dicom",
                files={"file": ("two-doses.zip", buf.getvalue(), "application/zip")},
            )
            assert multiple.status_code == 400 and "Multiple RTDOSE" in multiple.json()["detail"]
            print("[PASS] Multiple RTDOSE files rejected")
        print("[PASS] Negative tests: corrupt ZIP and RTSTRUCT-only ZIP return HTTP 400")

        r_idx = client.get("/")
        assert r_idx.status_code == 200 and "CochleAR" in r_idx.text
        print("[PASS] GET / serves offline index.html")

        # Drop-in .pt checkpoint smoke test (exact 0b2d72d schema)
        clouds_path = Path(__file__).resolve().parent / "artifacts" / "point_clouds_142.npz"
        if clouds_path.is_file():
            import tempfile
            import numpy as np
            import torch
            from webapp.model_service import CochlearModelService
            from webapp.neural_models import _build_torch_model

            npz = np.load(clouds_path, allow_pickle=False)
            assert npz["points"].shape == (142, 320, 8), npz["points"].shape
            assert np.isfinite(npz["points"]).all()
            assert str(npz["surface_backend"]) == "flux_faces"
            print("[PASS] point_clouds_142.npz verified (142, 320, 8) finite flux_faces")

            bundle_path = Path(__file__).resolve().parent / "artifacts" / "model_bundle.joblib"
            with tempfile.TemporaryDirectory(prefix="cochlear_ckpt_test_") as tmp:
                wdir = Path(tmp)
                for kind in ("gcag", "pointnet"):
                    for f in range(5):
                        for s in range(5):
                            torch.manual_seed(100 * f + s + 42)
                            m = _build_torch_model(kind, global_dim=len(F_GEOM))
                            torch.save(
                                {
                                    "model": kind,
                                    "fold": f,
                                    "seed": 100 * f + s + 42,
                                    "glob_columns": list(F_GEOM),
                                    "best_epoch": 1,
                                    "state_dict": {k: v.cpu() for k, v in m.state_dict().items()},
                                    "xyz_scale": 10.0,
                                    "curv_mean": 0.0,
                                    "curv_std": 1.0,
                                    "glob_mean": torch.zeros(len(F_GEOM), dtype=torch.float64),
                                    "glob_scale": torch.ones(len(F_GEOM), dtype=torch.float64),
                                },
                                wdir / f"{kind}_f{f}_s{s}.pt",
                            )

                neural_svc = CochlearModelService.load(
                    bundle_path,
                    point_clouds_path=clouds_path,
                    weights_dirs=[wdir],
                )
                assert neural_svc.default_model_id() == "gcag"
                avail = {m["id"]: m["available"] for m in neural_svc.list_models()}
                assert avail["gcag"] is True and avail["pointnet"] is True, avail

                r_gcag_case = neural_svc.predict_case("VS-SEG-008", "gcag")
                assert math.isfinite(r_gcag_case["prediction"]["expected_mean_gy"])
                assert r_gcag_case["prediction"]["provenance"]["mode"] == "out_of_fold"
                r_gcag_rx = neural_svc.predict_case("VS-SEG-008", "gcag", rx_override=13.0)
                assert r_gcag_rx["prediction"]["provenance"]["mode"] == "ensemble_5fold"

                r_pn_case = neural_svc.predict_case("VS-SEG-008", "pointnet")
                assert math.isfinite(r_pn_case["prediction"]["expected_mean_gy"])
                assert r_pn_case["prediction"]["provenance"]["mode"] == "out_of_fold"

                orig_svc = app.state.service
                app.state.service = neural_svc
                try:
                    if plan_zip.is_file():
                        ref = v2_df.loc["VS-SEG-008"]
                        for kind in ("gcag", "pointnet"):
                            resp = client.post(
                                "/api/predict-dicom",
                                files={"file": (plan_zip.name, plan_zip.read_bytes(), "application/zip")},
                                data={"rx_gy": "12.0", "model_id": kind},
                            )
                            assert resp.status_code == 200, f"{kind}: {resp.text}"
                            d = resp.json()
                            assert d["model_id"] == kind
                            assert d["prediction"]["provenance"]["mode"] == "ensemble_5fold"
                            assert math.isfinite(d["prediction"]["expected_mean_gy"])
                            assert math.isfinite(d["prediction"]["upper_bound_gy"])
                            max_diff = max(abs(d["features"][c] - float(ref[c])) for c in F_GEOM)
                            assert max_diff <= 1e-5, f"{kind} parity diff {max_diff}"
                finally:
                    app.state.service = orig_svc
                print("[PASS] Drop-in synthetic GCAG + PointNet .pt load, OOF/ensemble routing, and DICOM ZIP inference")

        import torch
        if torch.cuda.is_available():
            peak_mb = torch.cuda.max_memory_allocated() / 1e6
            print(f"[INFO] Peak CUDA memory allocated during test suite: {peak_mb:.1f} MB")

    print("ALL WEBAPP VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
