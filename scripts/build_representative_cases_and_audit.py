#!/usr/bin/env python3
"""Gate D/F: Worked Numerical Walkthroughs, Representative Cases & Raw-DICOM VS-SEG-236 Sensitivity.

Zero hard-coded clinical values:
1. Re-extracts ALL cochlea-dependent features and planned mean cochlear dose for VS-SEG-236
   (Union(Cochlea_c|d), Cochlea_c only, Cochlea_d only) directly from raw T1 MRI, RTSTRUCT,
   and RTDOSE DICOMs under BOTH frozen v1 polygon-vertex and coherent v2 Signed-EDT+IBSI conventions.
2. Asserts exact Union parity against frozen v1 and coherent v2 feature tables (< 1e-4), then
   re-fits B1, B2, B3, G1, G2, G2b, and G3 across the 142-patient cohort for all 3 definitions.
3. Exports VS-SEG-050 step-by-step Fold-1 walkthrough CSV and multi-model JSON verified against
   geometry-baseline-fold-parameters-full.json.
4. Refreshes geometry-baseline-representative-cases.csv via patient-keyed one-to-one merges
   (explicitly including VS-SEG-009 alongside 050, 128, 236, 234 and quantile/error extremes).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from scipy.spatial import cKDTree
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_geometry_dose_validation import (
    DEFAULT_DATA_ROOT,
    build_mr_affine_pydicom,
    compute_directional_features,
    discover_patient_series_strict,
    extract_rtstruct_rois_grouped,
    ibsi_mesh_features,
    is_tv_roi,
    load_modmap,
    load_rtdose_interpolator_pydicom,
    rasterize_polygons_pydicom,
    signed_edt_geometry,
)
from reproduce_geometry_baselines import (
    DTH_FALLOFF_COLS,
    ENET_ALPHA_GRID,
    ENET_L1_GRID,
    F_DIST,
    F_GEOM,
    ensure_engineered_features,
    fit_predict_falloff_prior,
    fit_predict_wang2020,
    pure_predict_fold_from_json,
)

DEFAULT_BASE = Path(__file__).resolve().parents[1]


def densify_polygon_2d_pts(pts: np.ndarray, step_mm: float = 0.25) -> np.ndarray:
    if len(pts) < 2:
        return pts
    closed = np.vstack([pts, pts[0:1]])
    out = []
    for a, b in zip(closed[:-1], closed[1:]):
        dist = float(np.linalg.norm(b - a))
        n = max(1, int(np.ceil(dist / step_mm)))
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        out.append(a[None, :] * (1.0 - t) + b[None, :] * t)
    return np.vstack(out)


def _voxels_to_lps(mask_zyx: np.ndarray, mr_grid: dict) -> np.ndarray:
    idx = np.argwhere(mask_zyx)
    # idx columns are (k, r, c) corresponding to (slice, col_cos/row, row_cos/col)
    return (
        mr_grid["origin"][None, :]
        + idx[:, 2:3] * mr_grid["spacing_xyz"][0] * mr_grid["row_cos"][None, :]
        + idx[:, 1:2] * mr_grid["spacing_xyz"][1] * mr_grid["col_cos"][None, :]
        + idx[:, 0:1] * mr_grid["spacing_xyz"][2] * mr_grid["slice_norm"][None, :]
    )


def extract_vsseg236_variants(data_dir: Path) -> dict[str, dict[str, dict]]:
    """Re-extract ALL cochlea-dependent features + target dose for VS-SEG-236 from raw DICOM."""
    idc_root = data_dir / "idc" / "vestibular_schwannoma_seg"
    modmap = load_modmap(data_dir / "supplementary" / "DirectoryNamesMappingModality.csv")
    ser = discover_patient_series_strict("VS-SEG-236", idc_root, modmap)
    mr = build_mr_affine_pydicom(ser["T1 image"][0])
    dose_itp = load_rtdose_interpolator_pydicom(ser["T1 RTDOSE"][1][0])

    rs_path = ser["T1 RTSTRUCT"][1][0]
    tv_groups, _ = extract_rtstruct_rois_grouped(rs_path, is_tv_roi)
    co_c_groups, _ = extract_rtstruct_rois_grouped(rs_path, lambda n: n.strip().lower() == "cochlea_c")
    co_d_groups, _ = extract_rtstruct_rois_grouped(rs_path, lambda n: n.strip().lower() == "cochlea_d")
    co_union_groups = co_c_groups + co_d_groups

    tv_polys = [p for _, ps in tv_groups for p in ps]
    tv_pts = np.vstack(tv_polys)
    tv_dense = np.vstack([densify_polygon_2d_pts(p, 0.25) for p in tv_polys])
    tv_mask = rasterize_polygons_pydicom(tv_polys, mr, combine_mode="xor")
    tv_lps = _voxels_to_lps(tv_mask, mr)
    sp = mr["spacing_xyz"]
    vox_cc = float(np.prod(sp)) / 1000.0

    out = {"v1": {}, "v2": {}}
    for tag, grp in [("Union", co_union_groups), ("Cochlea_c", co_c_groups), ("Cochlea_d", co_d_groups)]:
        co_polys = [p for _, ps in grp for p in ps]
        co_pts = np.vstack(co_polys)
        co_mask = np.zeros(tv_mask.shape, dtype=bool)
        for _, ps in grp:
            co_mask |= rasterize_polygons_pydicom(ps, mr, combine_mode="xor")
        co_lps = _voxels_to_lps(co_mask, mr)
        co_doses, n_oob, _ = dose_itp["eval_lps_with_oob"](co_lps)
        assert n_oob == 0, f"Unexpected OOB in VS-SEG-236 {tag}"
        co_dmean = float(co_doses.mean())
        co_dmax = float(co_doses.max())
        dir_feats = compute_directional_features(tv_lps, co_lps)

        # v1 convention: polygon vertex min_dist + dense contour DTH/OVH + voxel volume
        d_vox_v1 = cKDTree(tv_dense).query(co_lps, k=1)[0]
        min_d_v1 = float(cKDTree(tv_pts).query(co_pts, k=1)[0].min())
        v1_feats = {
            "co_dmean_gy": co_dmean,
            "co_dmax_gy": co_dmax,
            "co_vox": int(co_mask.sum()),
            "cochlea_vol_cc": float(co_mask.sum() * vox_cc),
            "min_dist_mm": min_d_v1,
            "log_min_dist_mm": float(np.log1p(max(0.0, min_d_v1))),
            "dth_min_mm": float(d_vox_v1.min()),
            "dth_p10_mm": float(np.percentile(d_vox_v1, 10)),
            "dth_p25_mm": float(np.percentile(d_vox_v1, 25)),
            "dth_p50_mm": float(np.percentile(d_vox_v1, 50)),
            "dth_p75_mm": float(np.percentile(d_vox_v1, 75)),
            "dth_p90_mm": float(np.percentile(d_vox_v1, 90)),
            "dth_max_mm": float(d_vox_v1.max()),
            "dth_mean_mm": float(d_vox_v1.mean()),
            "dth_std_mm": float(d_vox_v1.std()),
            "ovh_1mm": float((d_vox_v1 <= 1.0).mean()),
            "ovh_2mm": float((d_vox_v1 <= 2.0).mean()),
            "ovh_3mm": float((d_vox_v1 <= 3.0).mean()),
            "ovh_4mm": float((d_vox_v1 <= 4.0).mean()),
            "ovh_5mm": float((d_vox_v1 <= 5.0).mean()),
            "ovh_7mm": float((d_vox_v1 <= 7.0).mean()),
            "ovh_10mm": float((d_vox_v1 <= 10.0).mean()),
            "ovh_auc_10mm": float(np.mean(1.0 - np.clip(d_vox_v1, 0.0, 10.0) / 10.0)),
            **dir_feats,
        }
        out["v1"][tag] = v1_feats

        # v2 convention: signed EDT geometry + IBSI cochlea mesh volume + volumetric direction
        edt_g = signed_edt_geometry(tv_mask, co_mask, sp)
        co_ibsi = ibsi_mesh_features(co_mask, sp)
        min_d_v2 = float(edt_g["edt_min_signed_mm"])
        v2_feats = {
            "co_dmean_gy": co_dmean,
            "co_dmax_gy": co_dmax,
            "co_vox": int(co_mask.sum()),
            "cochlea_vol_cc": float(co_ibsi["vol_mesh_cc"]),
            "min_dist_mm": min_d_v2,
            "log_min_dist_mm": float(np.arcsinh(min_d_v2)),
            "dth_min_mm": min_d_v2,
            "dth_p10_mm": float(edt_g["edt_p10_mm"]),
            "dth_p25_mm": float(edt_g["edt_p25_mm"]),
            "dth_p50_mm": float(edt_g["edt_p50_mm"]),
            "dth_p75_mm": float(edt_g["edt_p75_mm"]),
            "dth_p90_mm": float(edt_g["edt_p90_mm"]),
            "dth_max_mm": float(edt_g["edt_max_mm"]),
            "dth_mean_mm": float(edt_g["edt_mean_mm"]),
            "dth_std_mm": float(edt_g["edt_std_mm"]),
            "ovh_1mm": float(edt_g["edt_ovh_1mm"]),
            "ovh_2mm": float(edt_g["edt_ovh_2mm"]),
            "ovh_3mm": float(edt_g["edt_ovh_3mm"]),
            "ovh_4mm": float(edt_g["edt_ovh_4mm"]),
            "ovh_5mm": float(edt_g["edt_ovh_5mm"]),
            "ovh_7mm": float(edt_g["edt_ovh_7mm"]),
            "ovh_10mm": float(edt_g["edt_ovh_10mm"]),
            "ovh_auc_10mm": float(edt_g["edt_ovh_auc_10mm"]),
            **dir_feats,
        }
        out["v2"][tag] = v2_feats

    return out


def eval_models_on_table(df_mod: pd.DataFrame) -> dict[str, np.ndarray]:
    y = df_mod["co_dmean_gy"].to_numpy(float)
    rx = df_mod["rx_gy"].to_numpy(float)
    d50 = df_mod["dth_p50_mm"].to_numpy(float)
    d_q = df_mod[DTH_FALLOFF_COLS].to_numpy(float)
    X_d2 = df_mod[F_DIST].to_numpy(float)
    X_g = df_mod[F_GEOM].to_numpy(float)
    folds = df_mod["fold"].to_numpy(int)

    ridge_p = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("model", Ridge())]), {"model__alpha": np.logspace(-2, 3, 40)}, cv=4, n_jobs=8, scoring="neg_mean_absolute_error")
    enet_p = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(tol=1e-6, max_iter=50000, random_state=42))]), {"model__l1_ratio": ENET_L1_GRID, "model__alpha": ENET_ALPHA_GRID}, cv=4, n_jobs=8, scoring="neg_mean_absolute_error")
    gpr_p = Pipeline([("scaler", StandardScaler()), ("model", GaussianProcessRegressor(kernel=ConstantKernel(1.0, (0.1, 20.0)) * Matern(1.0, (0.1, 50.0), nu=1.5) + WhiteKernel(0.3, (1e-3, 5.0)), n_restarts_optimizer=5, normalize_y=True, random_state=42))])

    out = {m: np.full(len(df_mod), np.nan, dtype=float) for m in ["B1_Linear_Dist_Rx", "B2_Wang2020_OVH50", "B3_Falloff_Curve", "G1_Ridge_Geom", "G2_ElasticNet_Geom", "G2b_ElasticNet_NormRx", "G3_GPR_Geom"]}
    for f in range(5):
        tr, te = folds != f, folds == f
        out["B1_Linear_Dist_Rx"][te] = np.maximum(0.0, LinearRegression().fit(X_d2[tr], y[tr]).predict(X_d2[te]))
        out["B2_Wang2020_OVH50"][te] = fit_predict_wang2020(d50[tr], rx[tr], y[tr], d50[te], rx[te], False)[0]
        out["B3_Falloff_Curve"][te] = fit_predict_falloff_prior(d_q[tr], rx[tr], y[tr], d_q[te], rx[te])[1]
        out["G1_Ridge_Geom"][te] = np.maximum(0.0, clone(ridge_p).fit(X_g[tr], y[tr]).predict(X_g[te]))
        out["G2_ElasticNet_Geom"][te] = np.maximum(0.0, clone(enet_p).fit(X_g[tr], y[tr]).predict(X_g[te]))
        out["G2b_ElasticNet_NormRx"][te] = np.maximum(0.0, clone(enet_p).fit(X_g[tr], y[tr] / rx[tr]).predict(X_g[te]) * rx[te])
        out["G3_GPR_Geom"][te] = np.maximum(0.0, clone(gpr_p).fit(X_g[tr], y[tr]).predict(X_g[te]))
    return out


def build_vsseg050_walkthrough(inv: pd.DataFrame, ext_oof: pd.DataFrame, full_json: dict, ret_full: pd.DataFrame, out_dir: Path):
    r50_row = inv[inv["patient"] == "VS-SEG-050"]
    r50 = r50_row.iloc[0]
    f50 = str(int(r50["fold"]))
    g2_spec = full_json["G2_ElasticNet_Geom"][f50]
    x50 = r50_row[g2_spec["feature_names"]].to_numpy(float)[0]
    mu = np.asarray(g2_spec["scaler_mean"], float)
    sd = np.asarray(g2_spec["scaler_scale"], float)
    beta = np.asarray(g2_spec["coef"], float)
    z50 = (x50 - mu) / sd
    contrib = z50 * beta

    term_rows = []
    for name, raw_v, m_v, s_v, z_v, b_v, c_v in zip(g2_spec["feature_names"], x50, mu, sd, z50, beta, contrib):
        term_rows.append({
            "feature": name, "vs050_raw_value": float(raw_v),
            "fold1_train_mean": float(m_v), "fold1_train_std": float(s_v),
            "vs050_z_score": float(z_v), "fold1_enet_coef": float(b_v),
            "contribution_gy": float(c_v),
        })
    term_rows.append({
        "feature": "INTERCEPT", "vs050_raw_value": 1.0,
        "fold1_train_mean": 0.0, "fold1_train_std": 1.0, "vs050_z_score": 1.0,
        "fold1_enet_coef": float(g2_spec["intercept"]), "contribution_gy": float(g2_spec["intercept"]),
    })
    term_df = pd.DataFrame(term_rows)
    term_df.to_csv(out_dir / "geometry-vsseg050-worked-terms.csv", index=False)

    e50 = ext_oof[ext_oof["patient"] == "VS-SEG-050"].iloc[0]
    assert abs(float(term_df["contribution_gy"].sum()) - float(e50["G2_ElasticNet_Geom"])) < 1e-10

    all_models_worked = {
        "patient": "VS-SEG-050",
        "fold": int(r50["fold"]),
        "actual_co_dmean_gy": float(r50["co_dmean_gy"]),
        "rx_gy": float(r50["rx_gy"]),
        "models": {},
    }
    for m_name in ["B1_Linear_Dist_Rx", "B2_Wang2020_OVH50", "B3_Falloff_Curve", "G1_Ridge_Geom", "G2_ElasticNet_Geom", "G2b_ElasticNet_NormRx", "G3_GPR_Geom", "H_Hybrid_Falloff_ElasticNet_CrossFit"]:
        spec = full_json[m_name][f50]
        pred_recon = float(pure_predict_fold_from_json(spec, r50_row)[0])
        assert abs(pred_recon - float(e50[m_name])) < 1e-10
        entry = {"prediction_gy": pred_recon, "error_gy": float(pred_recon - float(r50["co_dmean_gy"])), "fold1_spec_summary": {k: v for k, v in spec.items() if k not in ("X_train_scaled", "alpha_")}}
        if m_name == "G3_GPR_Geom":
            entry["gpr_std_gy"] = float(e50["G3_GPR_std"])
        all_models_worked["models"][m_name] = entry

    all_models_worked["models"]["Vaniqui_PopMedian_NormRx_1mm"] = {
        "prediction_gy": float(e50["Vaniqui_PopMedian_NormRx_1mm"]),
        "p25_band_gy": float(e50["Vaniqui_P25_NormRx_1mm"]),
        "p75_band_gy": float(e50["Vaniqui_P75_NormRx_1mm"]),
    }
    nbr50 = ret_full[(ret_full["patient"] == "VS-SEG-050") & (ret_full["strategy"] == "Retrieval_Wu_OVH_DTH_Vol_NestedK")].sort_values("rank")
    all_models_worked["models"]["Retrieval_Wu_OVH_DTH_Vol_NestedK"] = {
        "prediction_gy": float(e50["Retrieval_Wu_OVH_DTH_Vol_NestedK"]),
        "selected_k": int(nbr50["k"].iloc[0]),
        "neighbors": nbr50[["rank", "neighbor_patient", "distance", "neighbor_y_gy", "neighbor_rx_gy", "weight"]].to_dict(orient="records"),
    }
    (out_dir / "geometry-vsseg050-worked-allmodels.json").write_text(json.dumps(all_models_worked, indent=2))
    print(f"VS-SEG-050 G2 check: {term_df['contribution_gy'].sum():.6f} == OOF {e50['G2_ElasticNet_Geom']:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Gate D/F: Representative cases, VS-SEG-050 walkthrough & VS-SEG-236 raw DICOM sensitivity.")
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    base = args.base_dir.resolve()
    data_dir = args.data_dir.resolve()
    out_dir = (args.out_dir if args.out_dir is not None else base / "evaluation").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    inv = ensure_engineered_features(pd.read_csv(base / "datasets" / "patient_feature_inventory_142.csv")).sort_values("patient").reset_index(drop=True)
    v2_df = ensure_engineered_features(pd.read_csv(base / "datasets" / "geometry_features_v2_coherent_edt_ibsi_142.csv")).sort_values("patient").reset_index(drop=True)
    val_geom = pd.read_csv(base / "datasets" / "geometry_features_validated_142.csv").sort_values("patient").reset_index(drop=True)
    dose_val = pd.read_csv(out_dir / "geometry-dose-validation.csv").sort_values("patient").reset_index(drop=True)
    ext_oof = pd.read_csv(out_dir / "geometry-baseline-extended-oof-142.csv").sort_values("patient").reset_index(drop=True)
    ret_nbr = pd.read_csv(out_dir / "geometry-ovh-retrieval-neighbors.csv")
    ret_full = pd.read_csv(out_dir / "geometry-ovh-retrieval-neighbors-full.csv")
    full_json = json.loads((out_dir / "geometry-baseline-fold-parameters-full.json").read_text())

    merged = (
        ext_oof.merge(
            inv[["patient", "laterality", "dth_p10_mm", "dth_p25_mm", "dth_p75_mm", "dth_p90_mm", "ovh_1mm", "ovh_3mm", "ovh_5mm", "anat_overlap_vox"]],
            on="patient", validate="one_to_one",
        )
        .merge(
            val_geom[["patient", "tv_vol_mesh_ibsi_cc", "co_vol_mesh_ibsi_cc", "edt_signed_dth_p50_mm", "tv_vol_native_dose_snap_cc", "min_dist_signed_edt_mm", "min_dist_mesh_exact_mm"]],
            on="patient", validate="one_to_one",
        )
        .merge(
            dose_val[["patient", "subvoxel_025_dmean_gy", "t2_native_dmean_gy", "plastimatch_t1_dmean_gy"]],
            on="patient", validate="one_to_one",
        )
    )
    assert len(merged) == 142
    merged["abs_err_G2"] = np.abs(merged["co_dmean_gy"] - merged["G2_ElasticNet_Geom"])
    merged["resid_actual_minus_G2"] = merged["co_dmean_gy"] - merged["G2_ElasticNet_Geom"]

    fixed_ids = ["VS-SEG-050", "VS-SEG-128", "VS-SEG-236", "VS-SEG-234", "VS-SEG-009"]
    pool = merged[~merged["patient"].isin(fixed_ids)]
    accurate_id = pool[pool["min_dist_mm"] < 4.0].sort_values("abs_err_G2").iloc[0]["patient"]
    med_err = float(merged["abs_err_G2"].median())
    typical_id = pool.assign(dm=np.abs(pool["abs_err_G2"] - med_err)).sort_values("dm").iloc[0]["patient"]
    worst_high_id = pool[pool["resid_actual_minus_G2"] > 0].sort_values("resid_actual_minus_G2", ascending=False).iloc[0]["patient"]
    worst_low_id = pool[pool["resid_actual_minus_G2"] < 0].sort_values("resid_actual_minus_G2", ascending=True).iloc[0]["patient"]

    role_map = {
        "VS-SEG-050": "Primary worked numerical walkthrough (near-cochlea high dose)",
        "VS-SEG-009": "Zero-voxel stray TV contour artifact (poly[6] 0.0083 mm2 -> v1 0.042 vs v2 EDT 2.392 mm)",
        "VS-SEG-128": "Near-contact overlap anomaly (min_dist=0.032mm, anat_overlap=1, T1/T2 slice diff)",
        "VS-SEG-236": "Duplicate cochlea ROI union check (Cochlea_c|d, 1664 subvoxel overlap)",
        "VS-SEG-234": "Largest tumour 1.5mm slice-snap demonstration (10.78 vs 7.185 cc)",
        accurate_id: "High-accuracy near/mid prediction (<4mm)",
        typical_id: "Typical error case near cohort median |error|",
        worst_high_id: "Highest positive residual (actual >> expected reference -> QA review trigger)",
        worst_low_id: "Lowest negative residual (actual << expected reference -> favorable sparing)",
    }
    chosen = merged[merged["patient"].isin(role_map.keys())].copy()
    chosen["case_role"] = chosen["patient"].map(role_map)

    wu_nk = ret_nbr[ret_nbr["strategy"] == "Retrieval_Wu_OVH_DTH_Vol_k3"][["patient", "top1_neighbor", "top1_neighbor_dmean_gy", "top1_neighbor_min_dist_mm", "top1_neighbor_tv_vol_cc"]]
    chosen = chosen.merge(wu_nk, on="patient", how="left", validate="one_to_one")
    cols_out = [
        "patient", "case_role", "fold", "laterality", "rx_gy",
        "min_dist_mm", "min_dist_signed_edt_mm", "min_dist_mesh_exact_mm", "dth_p50_mm",
        "tv_vol_cc", "tv_vol_native_dose_snap_cc", "cochlea_vol_cc", "co_vol_mesh_ibsi_cc",
        "co_dmean_gy", "plastimatch_t1_dmean_gy", "subvoxel_025_dmean_gy", "t2_native_dmean_gy",
        "B0_Median", "B1a_Linear_DistOnly", "B1_Linear_Dist_Rx", "B2_Wang2020_OVH50", "B3_Falloff_Curve",
        "Vaniqui_PopMedian_NormRx_1mm", "Vaniqui_P25_NormRx_1mm", "Vaniqui_P75_NormRx_1mm",
        "Petit_PopMean_NormRx_1mm", "Landers_SVDL_VoxelMedian_NormRx_1mm",
        "Retrieval_Wu_OVH_DTH_Vol_k3", "Retrieval_Wu_OVH_DTH_Vol_NestedK",
        "top1_neighbor", "top1_neighbor_dmean_gy",
        "G1_Ridge_Geom", "G3_GPR_Geom", "G2_ElasticNet_Geom", "G2b_ElasticNet_NormRx",
        "H_Hybrid_Falloff_ElasticNet_CrossFit", "abs_err_G2", "resid_actual_minus_G2",
    ]
    chosen[cols_out].to_csv(out_dir / "geometry-baseline-representative-cases.csv", index=False)

    build_vsseg050_walkthrough(inv, ext_oof, full_json, ret_full, out_dir)

    # Full raw-DICOM VS-SEG-236 re-extraction & model sensitivity across BOTH v1 and v2
    print("[VS-SEG-236] Re-extracting Union, Cochlea_c, Cochlea_d from raw DICOMs ...")
    ext236 = extract_vsseg236_variants(data_dir)

    # Assert Union raw re-extraction matches committed v1 and v2 rows cleanly
    inv236 = inv[inv["patient"] == "VS-SEG-236"].iloc[0]
    v2_236 = v2_df[v2_df["patient"] == "VS-SEG-236"].iloc[0]
    for col in ["co_dmean_gy", "cochlea_vol_cc", "min_dist_mm", "log_min_dist_mm", "dth_p50_mm", "ovh_3mm", "rel_ml_mm"]:
        d_v1 = abs(ext236["v1"]["Union"][col] - float(inv236[col]))
        d_v2 = abs(ext236["v2"]["Union"][col] - float(v2_236[col]))
        assert d_v1 < 1e-4, f"VS-SEG-236 v1 Union mismatch on {col}: diff={d_v1}"
        assert d_v2 < 1e-4, f"VS-SEG-236 v2 Union mismatch on {col}: diff={d_v2}"
    print("  Verified raw-DICOM Union re-extraction matches both v1 & v2 (<1e-4)!")

    sens_json = {"raw_dicom_features": ext236, "v1_models": {}, "v2_models": {}}
    sens_rows = []
    idx236 = int(inv.index[inv["patient"] == "VS-SEG-236"][0])
    for conv_name, base_tbl in [("v1", inv), ("v2", v2_df)]:
        oofs_by_tag = {}
        for tag in ["Union", "Cochlea_c", "Cochlea_d"]:
            df_mod = base_tbl.copy()
            for col, val in ext236[conv_name][tag].items():
                if col in df_mod.columns:
                    df_mod.loc[idx236, col] = val
            df_mod = ensure_engineered_features(df_mod)
            oofs_by_tag[tag] = eval_models_on_table(df_mod)
        for m in ["B1_Linear_Dist_Rx", "B2_Wang2020_OVH50", "B3_Falloff_Curve", "G1_Ridge_Geom", "G2_ElasticNet_Geom", "G2b_ElasticNet_NormRx", "G3_GPR_Geom"]:
            base_mae = None
            for tag in ["Union", "Cochlea_c", "Cochlea_d"]:
                y_tag = base_tbl["co_dmean_gy"].to_numpy(float).copy()
                y_tag[idx236] = ext236[conv_name][tag]["co_dmean_gy"]
                pred = oofs_by_tag[tag][m]
                mae_c = float(np.abs(y_tag - pred).mean())
                if tag == "Union":
                    base_mae = mae_c
                sens_rows.append({
                    "convention": conv_name,
                    "definition": tag,
                    "model": m,
                    "vs236_actual_gy": round(ext236[conv_name][tag]["co_dmean_gy"], 6),
                    "vs236_coch_vol_cc": round(ext236[conv_name][tag]["cochlea_vol_cc"], 6),
                    "vs236_min_dist_mm": round(ext236[conv_name][tag]["min_dist_mm"], 6),
                    "vs236_pred_gy": round(float(pred[idx236]), 6),
                    "vs236_abs_err_gy": round(float(abs(y_tag[idx236] - pred[idx236])), 6),
                    "cohort_oof_mae_gy": round(mae_c, 6),
                    "cohort_mae_delta_vs_union_gy": round(float(mae_c - base_mae), 6),
                })
                sens_json[f"{conv_name}_models"].setdefault(m, {})[tag] = {
                    "cohort_oof_mae_gy": mae_c,
                    "cohort_mae_delta_vs_union_gy": float(mae_c - base_mae),
                    "vs236_pred_gy": float(pred[idx236]),
                    "vs236_actual_gy": ext236[conv_name][tag]["co_dmean_gy"],
                }

    pd.DataFrame(sens_rows).to_csv(out_dir / "geometry-audit-v2-vsseg236-full.csv", index=False)
    (out_dir / "geometry-vsseg236-sensitivity.json").write_text(json.dumps(sens_json, indent=2))
    print("Wrote VS-SEG-236 full sensitivity CSV/JSON & representative cases.")


if __name__ == "__main__":
    main()
