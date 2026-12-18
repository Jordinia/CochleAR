#!/usr/bin/env python3
"""Gate D: Literature-Supported Extensions, Complete Ablations, Coherent v2 Audit,
Matched-Target Subvoxel Sensitivity, Held-Out Invariance Check, and Paired Statistics.

Implements strictly within frozen 5-fold CV splits (zero test leakage):
1. Cache SHA-256 verification from <cache-dir>/cochlea_voxel_pairs_142.meta.json.
2. Petit & van Elmpt (2015), Vaniqui et al. (2020), and Landers et al. (2018) 1D voxel-median
   population dose-distance models + all 5 folds' curve tables with support counts.
3. Wu et al. (2009) OVH/DTH/Vol retrieval (fixed k and nested inner-LOO k selector) vs
   Wang et al. (2020) Vol+Shape retrieval, exporting ALL neighbors and asserting zero self-retrieval.
4. Held-out Fold-0 +100 Gy perturbation invariance test across population & retrieval methods.
5. Full 24+ ablation suite (SingleGroup, Single_TVVol_Only, Single_CochVol_Only, Compact_4Feat,
   Cum_1..7, LOGO_Drop_*, coherent v2 vs legacy partial substitution) + ablation OOF export.
6. Core model ladder (B0..G3, H_CrossFit) on coherent v2 table (geometry_features_v2_coherent_edt_ibsi_142.csv)
   with isolated VS-SEG-009 effect.
7. Matched-target vs fixed-model 0.25 mm subvoxel target sensitivity.
8. Paired bootstrap CIs, Wilcoxon signed-rank p-values, and Holm-Bonferroni corrections
   (key ladder, Cum_4 vs Cum_5 focal test, 7-test LOGO family, coherent v2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from reproduce_geometry_baselines import (
    DTH_FALLOFF_COLS,
    ENET_ALPHA_GRID,
    ENET_L1_GRID,
    F_DIST,
    F_GEOM,
    bootstrap_mae_ci,
    ensure_engineered_features,
    fit_crossfit_hybrid,
    fit_predict_falloff_prior,
    fit_predict_wang2020,
    holm_adjust,
)

DEFAULT_BASE = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path("/home/jordinia/Documents/Projects/aiim-gamma-knife-research/data")

GROUPS = {
    "Rx": ["rx_gy"],
    "MinDist": ["min_dist_mm", "log_min_dist_mm"],
    "DTH": ["dth_mean_mm", "dth_p10_mm", "dth_p90_mm", "dth_std_mm"],
    "OVH": ["ovh_1mm", "ovh_2mm", "ovh_3mm", "ovh_5mm", "ovh_auc_10mm"],
    "Vol": ["log_tv_vol_cc", "cochlea_vol_cc"],
    "Morph": ["tv_elongation"],
    "Dir": ["tv_extent_toward_coch_mm", "rel_ml_mm", "rel_ap_mm", "rel_si_mm"],
}
GROUP_ORDER = ["Rx", "MinDist", "DTH", "OVH", "Vol", "Morph", "Dir"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_load_voxel_cache(cache_dir: Path, inv_path: Path):
    npz_path = cache_dir / "cochlea_voxel_pairs_142.npz"
    meta_path = cache_dir / "cochlea_voxel_pairs_142.meta.json"
    if not npz_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Verified NPZ cache/meta missing in {cache_dir}")
    meta = json.loads(meta_path.read_text())
    actual_npz_hash = sha256_file(npz_path)
    if actual_npz_hash != meta["npz_sha256"]:
        raise RuntimeError(f"NPZ cache SHA-256 mismatch: expected {meta['npz_sha256']}, got {actual_npz_hash}")
    actual_inv_hash = sha256_file(inv_path)
    if actual_inv_hash != meta["inv_sha256"]:
        raise RuntimeError(f"Inventory SHA-256 mismatch vs NPZ meta: expected {meta['inv_sha256']}, got {actual_inv_hash}")
    return np.load(npz_path), meta


def eval_metrics(y, p, d_min, rx, ref_b1, ref_g2, name, extra=None):
    err = np.abs(y - p)
    e_b1 = np.abs(y - ref_b1)
    e_g2 = np.abs(y - ref_g2)
    gt4 = (y > 4.0).astype(int)
    near = d_min < 2.0
    mid = (d_min >= 2.0) & (d_min < 4.0)
    far = d_min >= 4.0
    lo, hi = bootstrap_mae_ci(y, p)
    rmse = float(np.sqrt(np.mean((y - p) ** 2)))
    r2 = float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    pr = float(pearsonr(y, p)[0]) if np.std(p) > 1e-12 else 0.0
    sr = float(spearmanr(y, p)[0]) if np.std(p) > 1e-12 else 0.0
    auroc = float(roc_auc_score(gt4, p)) if np.std(p) > 1e-12 else 0.5
    auprc = float(average_precision_score(gt4, p)) if np.std(p) > 1e-12 else float(gt4.mean())
    pred_pos = p > 4.0
    tp = int((pred_pos & (gt4 == 1)).sum())
    fp = int((pred_pos & (gt4 == 0)).sum())
    fn = int((~pred_pos & (gt4 == 1)).sum())
    tn = int((~pred_pos & (gt4 == 0)).sum())
    out = {
        "model": name,
        "mae_gy": round(float(err.mean()), 4),
        "mae_ci95": f"[{lo:.3f}, {hi:.3f}]",
        "rmse_gy": round(rmse, 4),
        "medae_gy": round(float(np.median(err)), 4),
        "bias_gy": round(float(np.mean(p - y)), 4),
        "r2": round(r2, 4),
        "pearson_r": round(pr, 4),
        "spearman_rho": round(sr, 4),
        "mae_near_gy": round(float(err[near].mean()), 4),
        "mae_mid_gy": round(float(err[mid].mean()), 4),
        "mae_far_gy": round(float(err[far].mean()), 4),
        "auroc_gt4gy": round(auroc, 4),
        "auprc_gt4gy": round(auprc, 4),
        "sens_4gy": round(tp / max(1, tp + fn), 4),
        "spec_4gy": round(tn / max(1, tn + fp), 4),
        "delta_vs_B1": round(float(err.mean() - e_b1.mean()), 4),
        "wilcoxon_p_vs_B1": float(wilcoxon(err, e_b1).pvalue) if not np.allclose(err, e_b1) else np.nan,
        "delta_vs_G2_ENet": round(float(err.mean() - e_g2.mean()), 4),
        "wilcoxon_p_vs_G2_ENet": float(wilcoxon(err, e_g2).pvalue) if not np.allclose(err, e_g2) else np.nan,
    }
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------------------
# 1. Population Dose-Distance Curves (Petit, Vaniqui, Landers 1D SVDL)
# ---------------------------------------------------------------------------

def _fit_eval_pop_fold(tr_idx, te_idx, pats, rx, vox_map, dist_key, bw, norm_rx, agg_mode):
    bin_min = -2.0 if dist_key == "sdf" else 0.0
    edges = np.arange(bin_min, 30.0 + bw, bw)
    centers = edges[:-1] + 0.5 * bw

    pat_curves = np.full((len(tr_idx), len(centers)), np.nan)
    pooled_vals = [[] for _ in centers]
    n_pat_bin = np.zeros(len(centers), dtype=int)

    for r_i, idx in enumerate(tr_idx):
        p = pats[idx]
        dv = vox_map[f"{p}__{dist_key}"]
        dose_v = vox_map[f"{p}__dose"] / (rx[idx] if norm_rx else 1.0)
        b_ids = np.clip(np.digitize(dv, edges) - 1, 0, len(centers) - 1)
        for b in np.unique(b_ids):
            vals = dose_v[b_ids == b]
            pat_curves[r_i, b] = float(vals.mean())
            pooled_vals[b].extend(vals.tolist())
            n_pat_bin[b] += 1

    n_vox_bin = np.array([len(v) for v in pooled_vals], dtype=int)
    p25_c = np.full(len(centers), np.nan)
    p75_c = np.full(len(centers), np.nan)

    if agg_mode == "mean":
        raw_curve = np.array([np.mean(v) if len(v) >= 5 else np.nan for v in pooled_vals])
        valid = np.isfinite(raw_curve)
    elif agg_mode == "voxel_p50":
        raw_curve = np.array([np.median(v) if len(v) >= 5 else np.nan for v in pooled_vals])
        valid = np.isfinite(raw_curve)
    elif agg_mode == "p50":
        valid = n_pat_bin >= 3
        raw_curve = np.full(len(centers), np.nan)
        if valid.any():
            raw_curve[valid] = np.nanpercentile(pat_curves[:, valid], 50, axis=0)
            p25_c[valid] = np.nanpercentile(pat_curves[:, valid], 25, axis=0)
            p75_c[valid] = np.nanpercentile(pat_curves[:, valid], 75, axis=0)
    else:
        raise ValueError(f"Unknown agg_mode: {agg_mode}")

    c_v = centers[valid]
    y_v = raw_curve[valid]

    def eval_curve(d_vec, xv, yv):
        vals = np.interp(d_vec, xv, yv)
        tail = d_vec > xv[-1]
        if tail.any() and len(xv) >= 2 and yv[-1] > 1e-4 and yv[-2] > yv[-1]:
            k_tail = max(0.05, min(0.5, float(np.log(yv[-2] / yv[-1]) / max(1e-3, xv[-1] - xv[-2]))))
            vals[tail] = yv[-1] * np.exp(-k_tail * (d_vec[tail] - xv[-1]))
        return vals

    preds = np.full(len(te_idx), np.nan, dtype=float)
    preds_p25 = np.full(len(te_idx), np.nan, dtype=float)
    preds_p75 = np.full(len(te_idx), np.nan, dtype=float)
    for loc_i, idx in enumerate(te_idx):
        p = pats[idx]
        dv = vox_map[f"{p}__{dist_key}"]
        preds[loc_i] = max(0.0, float((eval_curve(dv, c_v, y_v) * (rx[idx] if norm_rx else 1.0)).mean()))
        if agg_mode == "p50":
            preds_p25[loc_i] = max(0.0, float((eval_curve(dv, c_v, p25_c[valid]) * rx[idx]).mean()))
            preds_p75[loc_i] = max(0.0, float((eval_curve(dv, c_v, p75_c[valid]) * rx[idx]).mean()))
    return preds, preds_p25, preds_p75, centers, n_vox_bin, n_pat_bin, raw_curve, p25_c, p75_c, valid


def run_population_dose_distance(df, vox_data, ref_b1, ref_g2):
    y = df["co_dmean_gy"].to_numpy(float)
    rx = df["rx_gy"].to_numpy(float)
    d_min = df["min_dist_mm"].to_numpy(float)
    folds = df["fold"].to_numpy(int)
    pats = list(df["patient"])

    configs = [
        ("Petit_PopMean_RawGy_1mm", "poly", 1.0, False, "mean"),
        ("Petit_PopMean_NormRx_1mm", "poly", 1.0, True, "mean"),
        ("Petit_PopMean_NormRx_05mm", "poly", 0.5, True, "mean"),
        ("Vaniqui_PopMedian_NormRx_1mm", "poly", 1.0, True, "p50"),
        ("Vaniqui_PopMedian_NormRx_05mm", "poly", 0.5, True, "p50"),
        ("Vaniqui_PopMedian_EDT_NormRx_1mm", "sdf", 1.0, True, "p50"),
        ("Landers_SVDL_VoxelMedian_NormRx_1mm", "poly", 1.0, True, "voxel_p50"),
        ("Landers_SVDL_VoxelMedian_NormRx_05mm", "poly", 0.5, True, "voxel_p50"),
    ]

    vox_map = {k: vox_data[k] for k in vox_data.files}
    results = []
    allfold_curve_rows = []
    fold0_curve_rows = []
    oof_store = {}
    vaniqui_p25 = np.full(len(df), np.nan, dtype=float)
    vaniqui_p75 = np.full(len(df), np.nan, dtype=float)

    for name, dist_key, bw, norm_rx, agg_mode in configs:
        oof = np.full(len(df), np.nan, dtype=float)
        for f in range(5):
            te_idx = np.where(folds == f)[0]
            tr_idx = np.where(folds != f)[0]
            pr, pr25, pr75, centers, nvox, npat, r50, r25, r75, valid = _fit_eval_pop_fold(
                tr_idx, te_idx, pats, rx, vox_map, dist_key, bw, norm_rx, agg_mode
            )
            oof[te_idx] = pr
            if name == "Vaniqui_PopMedian_NormRx_1mm":
                vaniqui_p25[te_idx] = pr25
                vaniqui_p75[te_idx] = pr75
                c_v = centers[valid]
                y25_i = np.interp(centers, c_v, r25[valid])
                y50_i = np.interp(centers, c_v, r50[valid])
                y75_i = np.interp(centers, c_v, r75[valid])
                for b_i, c_mm in enumerate(centers):
                    if c_mm <= 22.0:
                        prev_v = allfold_curve_rows[-1]["p50_norm_rx"] if (allfold_curve_rows and allfold_curve_rows[-1]["fold"] == f) else None
                        allfold_curve_rows.append({
                            "fold": int(f),
                            "bin_center_mm": float(c_mm),
                            "n_voxels": int(nvox[b_i]),
                            "n_patients": int(npat[b_i]),
                            "raw_valid": bool(valid[b_i]),
                            "p25_norm_rx": float(y25_i[b_i]),
                            "p50_norm_rx": float(y50_i[b_i]),
                            "p75_norm_rx": float(y75_i[b_i]),
                            "is_monotone_dec": True if prev_v is None else bool(y50_i[b_i] <= prev_v + 1e-12),
                            "p25_p75_valid": bool(y25_i[b_i] <= y50_i[b_i] + 1e-12 and y50_i[b_i] <= y75_i[b_i] + 1e-12),
                        })
                        if f == 0:
                            fold0_curve_rows.append({
                                "bin_center_mm": float(c_mm),
                                "n_voxels": int(nvox[b_i]),
                                "n_patients": int(npat[b_i]),
                                "p25_norm_rx": float(y25_i[b_i]),
                                "p50_norm_rx": float(y50_i[b_i]),
                                "p75_norm_rx": float(y75_i[b_i]),
                            })

        assert np.isfinite(oof).all(), f"NaN in {name}"
        oof_store[name] = oof
        cov_band = float(((y >= vaniqui_p25) & (y <= vaniqui_p75)).mean()) if name == "Vaniqui_PopMedian_NormRx_1mm" else np.nan
        results.append(eval_metrics(y, oof, d_min, rx, ref_b1, ref_g2, name, {"band_p25_p75_cov": round(cov_band, 4) if np.isfinite(cov_band) else np.nan}))

    return pd.DataFrame(results), oof_store, pd.DataFrame(fold0_curve_rows), pd.DataFrame(allfold_curve_rows), vaniqui_p25, vaniqui_p75


# ---------------------------------------------------------------------------
# 2. Historical Case Retrieval (Fixed K & Nested Inner-LOO K Selector)
# ---------------------------------------------------------------------------

def _predict_retrieval_fold(X_tr, vol_tr, elong_tr, y_tr, rx_tr, tr_pats, X_te, vol_te, elong_te, rx_te, te_pats, mode: str, k: int):
    preds = np.full(len(te_pats), np.nan, dtype=float)
    nbr_rows = []
    fallback_count = 0
    if mode == "wu_full":
        sc = StandardScaler().fit(X_tr)
        Z_tr = sc.transform(X_tr)
        Z_te = sc.transform(X_te)
    elif mode == "wu_ovh":
        Z_tr = X_tr
        Z_te = X_te

    tr_indices = np.arange(len(tr_pats))
    for i, pat in enumerate(te_pats):
        if mode == "wang":
            dv_rel = np.abs(vol_tr - vol_te[i]) / np.maximum(vol_tr, 1e-6)
            in10 = dv_rel <= 0.10
            if int(in10.sum()) >= k:
                cand = tr_indices[in10]
            else:
                cand = tr_indices
                fallback_count += 1
            scores = (np.abs(vol_tr[cand] - vol_te[i]) / np.maximum(0.01 * vol_te[i], 1e-6)) + (np.abs(elong_tr[cand] - elong_te[i]) / 0.01)
            order = np.argsort(scores)[:k]
            nbrs = cand[order]
            dists = scores[order]
        else:
            dists_all = np.linalg.norm(Z_tr - Z_te[i], axis=1)
            order = np.argsort(dists_all)[:k]
            nbrs = tr_indices[order]
            dists = dists_all[order]

        nbr_pats = [tr_pats[int(n)] for n in nbrs]
        if pat in nbr_pats:
            raise AssertionError(f"Self-retrieval detected for {pat}!")
        w = 1.0 / (dists + 1e-4)
        w /= w.sum()
        y_scaled = y_tr[nbrs] * (rx_te[i] / rx_tr[nbrs])
        preds[i] = float(np.sum(w * y_scaled))
        for rnk, (ni, d_val) in enumerate(zip(nbrs, dists), start=1):
            nbr_rows.append({
                "patient": pat,
                "rank": rnk,
                "neighbor_patient": tr_pats[int(ni)],
                "distance": float(d_val),
                "neighbor_y_gy": float(y_tr[int(ni)]),
                "neighbor_rx_gy": float(rx_tr[int(ni)]),
                "scaled_contrib_y_gy": float(y_tr[int(ni)] * (rx_te[i] / rx_tr[int(ni)])),
                "weight": float(w[rnk - 1]),
            })
    return preds, nbr_rows, fallback_count


def run_case_retrieval(df, ref_b1, ref_g2, y_override=None):
    y = df["co_dmean_gy"].to_numpy(float) if y_override is None else y_override.copy()
    rx = df["rx_gy"].to_numpy(float)
    vol = df["tv_vol_cc"].to_numpy(float)
    elong = df["tv_elongation"].to_numpy(float)
    d_min = df["min_dist_mm"].to_numpy(float)
    folds = df["fold"].to_numpy(int)
    pats = list(df["patient"])

    ovh_cols = ["ovh_1mm", "ovh_2mm", "ovh_3mm", "ovh_4mm", "ovh_5mm", "ovh_7mm", "ovh_10mm"]
    ovh_dth_cols = ovh_cols + ["dth_p10_mm", "dth_p50_mm", "dth_p90_mm", "log_tv_vol_cc"]
    X_ovh = df[ovh_cols].to_numpy(float)
    X_full = df[ovh_dth_cols].to_numpy(float)

    strategies = [
        ("Retrieval_Wang_VolShape_k1", "wang", 1),
        ("Retrieval_Wang_VolShape_k3", "wang", 3),
        ("Retrieval_Wang_VolShape_k5", "wang", 5),
        ("Retrieval_Wu_OVHCurve_k1", "wu_ovh", 1),
        ("Retrieval_Wu_OVHCurve_k3", "wu_ovh", 3),
        ("Retrieval_Wu_OVHCurve_k5", "wu_ovh", 5),
        ("Retrieval_Wu_OVHCurve_k10", "wu_ovh", 10),
        ("Retrieval_Wu_OVH_DTH_Vol_k3", "wu_full", 3),
        ("Retrieval_Wu_OVH_DTH_Vol_k5", "wu_full", 5),
        ("Retrieval_Wu_OVH_DTH_Vol_k10", "wu_full", 10),
        ("Retrieval_Wu_OVH_DTH_Vol_NestedK", "wu_full_nestedk", None),
    ]

    summary_rows = []
    oof_dict = {}
    neighbor_audit_rows = []
    full_nbr_rows = []
    nested_k_log = {}

    for name, mode, k_spec in strategies:
        oof = np.full(len(df), np.nan, dtype=float)
        fallback_10pct = 0
        for f in range(5):
            tr = np.where(folds != f)[0]
            te = np.where(folds == f)[0]
            tr_pats = [pats[i] for i in tr]
            te_pats = [pats[i] for i in te]

            if mode == "wu_full_nestedk":
                # True inner LOO on tr without looking at te
                k_cands = [3, 5, 7, 10, 15]
                sc_tr = StandardScaler().fit(X_full[tr])
                Z_tr_loo = sc_tr.transform(X_full[tr])
                dmat = np.linalg.norm(Z_tr_loo[:, None, :] - Z_tr_loo[None, :, :], axis=-1)
                np.fill_diagonal(dmat, np.inf)
                best_k, best_mae = None, float("inf")
                for kc in k_cands:
                    errs_loo = []
                    for j in range(len(tr)):
                        ord_j = np.argsort(dmat[j])[:kc]
                        assert j not in ord_j
                        wj = 1.0 / (dmat[j, ord_j] + 1e-4)
                        wj /= wj.sum()
                        pj = float(np.sum(wj * (y[tr[ord_j]] * (rx[tr[j]] / rx[tr[ord_j]]))))
                        errs_loo.append(abs(y[tr[j]] - pj))
                    mae_k = float(np.mean(errs_loo))
                    if mae_k < best_mae - 1e-12:
                        best_mae = mae_k
                        best_k = kc
                k_use = int(best_k)
                nested_k_log[int(f)] = {"k": k_use, "inner_loo_mae": round(best_mae, 5)}
                actual_mode = "wu_full"
            else:
                k_use = int(k_spec)
                actual_mode = mode

            X_src = X_ovh if actual_mode == "wu_ovh" else X_full
            pr, nrows, fb = _predict_retrieval_fold(
                X_src[tr], vol[tr], elong[tr], y[tr], rx[tr], tr_pats,
                X_src[te], vol[te], elong[te], rx[te], te_pats,
                actual_mode, k_use,
            )
            oof[te] = pr
            fallback_10pct += fb
            for r in nrows:
                r["fold"] = int(f)
                r["strategy"] = name
                r["k"] = k_use
                full_nbr_rows.append(r)
                if r["rank"] == 1 and name in ("Retrieval_Wang_VolShape_k1", "Retrieval_Wu_OVH_DTH_Vol_k3", "Retrieval_Wu_OVH_DTH_Vol_k10", "Retrieval_Wu_OVH_DTH_Vol_NestedK"):
                    idx_p = pats.index(r["patient"])
                    idx_n = pats.index(r["neighbor_patient"])
                    neighbor_audit_rows.append({
                        "strategy": name,
                        "patient": r["patient"],
                        "fold": int(f),
                        "actual_dmean_gy": float(y[idx_p]),
                        "pred_dmean_gy": float(oof[idx_p]),
                        "top1_neighbor": r["neighbor_patient"],
                        "top1_neighbor_dmean_gy": float(y[idx_n]),
                        "patient_min_dist_mm": float(d_min[idx_p]),
                        "top1_neighbor_min_dist_mm": float(d_min[idx_n]),
                        "patient_tv_vol_cc": float(vol[idx_p]),
                        "top1_neighbor_tv_vol_cc": float(vol[idx_n]),
                    })

        assert np.isfinite(oof).all()
        oof_dict[name] = oof
        summary_rows.append(eval_metrics(y, oof, d_min, rx, ref_b1, ref_g2, name, {"wang_10pct_fallback_count": fallback_10pct if mode == "wang" else 0}))

    return pd.DataFrame(summary_rows), oof_dict, pd.DataFrame(neighbor_audit_rows), pd.DataFrame(full_nbr_rows), nested_k_log


def run_heldout_fold0_perturbation_check(df, vox_data, ref_b1, ref_g2):
    """Add +100 Gy to Fold-0 test patients' targets & voxel doses; assert Fold-0 predictions change by 0.0."""
    folds = df["fold"].to_numpy(int)
    f0 = folds == 0
    y_pert = df["co_dmean_gy"].to_numpy(float).copy()
    y_pert[f0] += 100.0
    pats = list(df["patient"])
    vox_pert = {k: vox_data[k].copy() for k in vox_data.files}
    for i, p in enumerate(pats):
        if f0[i]:
            vox_pert[f"{p}__dose"] = vox_pert[f"{p}__dose"] + 100.0

    _, pop_clean, *_ = run_population_dose_distance(df, vox_data, ref_b1, ref_g2)
    class _DictWrapper:
        def __init__(self, d):
            self._d = d
            self.files = list(d.keys())
        def __getitem__(self, k):
            return self._d[k]
    _, pop_pert, *_ = run_population_dose_distance(df, _DictWrapper(vox_pert), ref_b1, ref_g2)

    max_pop_diff = 0.0
    for k in pop_clean:
        d = float(np.max(np.abs(pop_clean[k][f0] - pop_pert[k][f0])))
        max_pop_diff = max(max_pop_diff, d)
        if d != 0.0:
            raise AssertionError(f"Fold-0 invariance violated in {k}: diff={d}")

    _, ret_clean, *_ = run_case_retrieval(df, ref_b1, ref_g2)
    _, ret_pert, *_ = run_case_retrieval(df, ref_b1, ref_g2, y_override=y_pert)
    max_ret_diff = 0.0
    for k in ret_clean:
        d = float(np.max(np.abs(ret_clean[k][f0] - ret_pert[k][f0])))
        max_ret_diff = max(max_ret_diff, d)
        if d != 0.0:
            raise AssertionError(f"Fold-0 retrieval invariance violated in {k}: diff={d}")

    return {"max_pop_fold0_diff_gy": max_pop_diff, "max_retrieval_fold0_diff_gy": max_ret_diff}


# ---------------------------------------------------------------------------
# 3. Ablations, Coherent v2 Comparison, Matched Subvoxel & Paired Stats
# ---------------------------------------------------------------------------

def run_nested_enet_set(X, y, folds, tol=1e-6, max_iter=50000):
    pipe = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(tol=tol, max_iter=max_iter, random_state=42))]),
        {"model__l1_ratio": ENET_L1_GRID, "model__alpha": ENET_ALPHA_GRID},
        cv=4, n_jobs=8, scoring="neg_mean_absolute_error",
    )
    oof = np.full(len(y), np.nan, dtype=float)
    for f in range(5):
        tr, te = folds != f, folds == f
        m = clone(pipe).fit(X[tr], y[tr])
        oof[te] = np.maximum(0.0, m.predict(X[te]))
    assert np.isfinite(oof).all()
    return oof


def run_ablation_suite(df, val_geom, v2_df, dose_df, ref_b1, ref_g2):
    y = df["co_dmean_gy"].to_numpy(float)
    rx = df["rx_gy"].to_numpy(float)
    d_min = df["min_dist_mm"].to_numpy(float)
    folds = df["fold"].to_numpy(int)

    ablation_rows = []
    ablation_oof = {"patient": df["patient"].to_numpy(), "fold": folds, "co_dmean_gy": y}

    # 7 single groups + 3 compact single/4-feat controls
    for g in GROUP_ORDER:
        cols = GROUPS[g]
        oof = run_nested_enet_set(df[cols].to_numpy(float), y, folds, tol=1e-4, max_iter=10000)
        ablation_oof[f"Single_{g}"] = oof
        ablation_rows.append(eval_metrics(y, oof, d_min, rx, ref_b1, ref_g2, f"Single_{g}", {"ablation_type": "SingleGroup", "n_features": len(cols), "features": ";".join(cols)}))

    for cname, ccols, atype in [
        ("Single_TVVol_Only", ["log_tv_vol_cc"], "SingleSubFeature"),
        ("Single_CochVol_Only", ["cochlea_vol_cc"], "SingleSubFeature"),
        ("Compact_4Feat", ["rx_gy", "min_dist_mm", "log_tv_vol_cc", "cochlea_vol_cc"], "CompactControl"),
    ]:
        oof = run_nested_enet_set(df[ccols].to_numpy(float), y, folds)
        ablation_oof[cname] = oof
        ablation_rows.append(eval_metrics(y, oof, d_min, rx, ref_b1, ref_g2, cname, {"ablation_type": atype, "n_features": len(ccols), "features": ";".join(ccols)}))

    # 7 cumulative incremental additions
    cum_cols = []
    for idx_g, g in enumerate(GROUP_ORDER, start=1):
        cum_cols = cum_cols + GROUPS[g]
        name = f"Cum_{idx_g}_{'+'.join(GROUP_ORDER[:idx_g])}"
        oof = run_nested_enet_set(df[cum_cols].to_numpy(float), y, folds, tol=1e-4, max_iter=10000)
        ablation_oof[name] = oof
        ablation_rows.append(eval_metrics(y, oof, d_min, rx, ref_b1, ref_g2, name, {"ablation_type": "CumulativeForward", "n_features": len(cum_cols), "features": ";".join(cum_cols)}))

    # 7 leave-one-group-out from full 19 features
    full_cols = [c for g in GROUP_ORDER for c in GROUPS[g]]
    for g in GROUP_ORDER:
        drop_cols = [c for gg in GROUP_ORDER if gg != g for c in GROUPS[gg]]
        name = f"LOGO_Drop_{g}"
        oof = run_nested_enet_set(df[drop_cols].to_numpy(float), y, folds, tol=1e-4, max_iter=10000)
        ablation_oof[name] = oof
        ablation_rows.append(eval_metrics(y, oof, d_min, rx, ref_b1, ref_g2, name, {"ablation_type": "LeaveOneGroupOut", "n_features": len(drop_cols), "features": f"Full19 minus {g}"}))

    # Legacy partial substitution (kept transparently separate with accurate label)
    vg = df[["patient"]].merge(val_geom, on="patient", validate="one_to_one")
    d_leg = df.copy()
    d_leg["min_dist_mm"] = vg["min_dist_signed_edt_mm"]
    d_leg["log_min_dist_mm"] = np.log(np.maximum(1.0 + vg["min_dist_signed_edt_mm"], 0.1))
    d_leg["dth_mean_mm"] = vg["edt_signed_dth_mean_mm"]
    for mm_k in [1, 2, 3, 5]:
        d_leg[f"ovh_{mm_k}mm"] = vg[f"edt_signed_ovh_{mm_k}mm"]
    d_leg["log_tv_vol_cc"] = np.log1p(np.maximum(0.0, vg["tv_vol_mesh_ibsi_cc"]))
    d_leg["cochlea_vol_cc"] = vg["co_vol_mesh_ibsi_cc"]
    d_leg["tv_elongation"] = vg["tv_elongation_ibsi"]
    oof_leg = run_nested_enet_set(d_leg[full_cols].to_numpy(float), y, folds, tol=1e-4, max_iter=10000)
    ablation_oof["Legacy_Partial_SignedEDT_Plus_BboxDiag"] = oof_leg
    ablation_rows.append(eval_metrics(y, oof_leg, d_min, rx, ref_b1, ref_g2, "Legacy_Partial_SignedEDT_Plus_BboxDiag", {"ablation_type": "SensitivityMeasurementLegacy", "n_features": len(full_cols), "features": "Partial SignedEDT+IBSI with legacy p10/p90/std, ovh_auc, Dir"}))

    # Fully coherent v2 SignedEDT + IBSI (100% consistent spacing-aware voxel/mesh table)
    oof_coh = run_nested_enet_set(v2_df[full_cols].to_numpy(float), y, folds, tol=1e-6, max_iter=50000)
    ablation_oof["Sens_Coherent_v2_SignedEDT_IBSI_ENet"] = oof_coh
    ablation_rows.append(eval_metrics(y, oof_coh, v2_df["min_dist_mm"].to_numpy(float), rx, ref_b1, ref_g2, "Sens_Coherent_v2_SignedEDT_IBSI_ENet", {"ablation_type": "SensitivityMeasurementCoherentV2", "n_features": len(full_cols), "features": "100% Coherent spacing-aware SignedEDT + IBSI + Volumetric Dir"}))

    ext_v2_cols = full_cols + ["tv_flatness", "tv_max3d_diam_ibsi_mm", "tv_sphericity_ibsi", "tv_lateral_lobe_frac"]
    oof_coh_ext = run_nested_enet_set(v2_df[ext_v2_cols].to_numpy(float), y, folds, tol=1e-6, max_iter=50000)
    ablation_oof["Sens_Coherent_v2_Extended_IBSI_ENet"] = oof_coh_ext
    ablation_rows.append(eval_metrics(y, oof_coh_ext, v2_df["min_dist_mm"].to_numpy(float), rx, ref_b1, ref_g2, "Sens_Coherent_v2_Extended_IBSI_ENet", {"ablation_type": "SensitivityExtendedCoherentV2", "n_features": len(ext_v2_cols), "features": ";".join(ext_v2_cols)}))

    # Legacy Extended (explicitly noting bbox diag tv_max_diam_mm included historically)
    ext_leg_cols = full_cols + ["tv_flatness", "tv_max_diam_mm", "tv_lateral_lobe_frac", "tv_sphericity_ibsi"]
    d_ext_l = df.copy()
    d_ext_l["tv_sphericity_ibsi"] = vg["tv_sphericity_ibsi"]
    oof_ext_l = run_nested_enet_set(d_ext_l[ext_leg_cols].to_numpy(float), y, folds, tol=1e-4, max_iter=10000)
    ablation_oof["Sens_Extended_IBSI_Morph_ENet_LegacyBbox"] = oof_ext_l
    ablation_rows.append(eval_metrics(y, oof_ext_l, d_min, rx, ref_b1, ref_g2, "Sens_Extended_IBSI_Morph_ENet_LegacyBbox", {"ablation_type": "SensitivityExtendedLegacy", "n_features": len(ext_leg_cols), "features": ";".join(ext_leg_cols)}))

    return pd.DataFrame(ablation_rows), pd.DataFrame(ablation_oof)


def run_core_ladder_on_df(d: pd.DataFrame, target_override: np.ndarray | None = None) -> dict[str, np.ndarray]:
    y = d["co_dmean_gy"].to_numpy(float) if target_override is None else target_override.copy()
    rx = d["rx_gy"].to_numpy(float)
    d50 = d["dth_p50_mm"].to_numpy(float)
    d_q = d[DTH_FALLOFF_COLS].to_numpy(float)
    X_d1 = d[["min_dist_mm"]].to_numpy(float)
    X_d2 = d[F_DIST].to_numpy(float)
    X_g = d[F_GEOM].to_numpy(float)
    folds = d["fold"].to_numpy(int)

    ridge_pipe = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("model", Ridge())]), {"model__alpha": np.logspace(-2, 3, 40)}, cv=4, n_jobs=8, scoring="neg_mean_absolute_error")
    enet_pipe = GridSearchCV(Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(tol=1e-6, max_iter=50000, random_state=42))]), {"model__l1_ratio": ENET_L1_GRID, "model__alpha": ENET_ALPHA_GRID}, cv=4, n_jobs=8, scoring="neg_mean_absolute_error")
    gpr_pipe = Pipeline([("scaler", StandardScaler()), ("model", GaussianProcessRegressor(kernel=ConstantKernel(1.0, (0.1, 20.0)) * Matern(1.0, (0.1, 50.0), nu=1.5) + WhiteKernel(0.3, (1e-3, 5.0)), n_restarts_optimizer=5, normalize_y=True, random_state=42))])

    models = ["B0_Median", "B1a_Linear_DistOnly", "B1_Linear_Dist_Rx", "B2_Wang2020_OVH50", "B2b_Wang2020_OVH50_NormRx", "B3_Falloff_Curve", "G1_Ridge_Geom", "G2_ElasticNet_Geom", "G2b_ElasticNet_NormRx", "G3_GPR_Geom", "H_Hybrid_Falloff_ElasticNet_CrossFit"]
    out = {m: np.full(len(d), np.nan, dtype=float) for m in models}
    for f in range(5):
        tr, te = folds != f, folds == f
        out["B0_Median"][te] = float(np.median(y[tr]))
        out["B1a_Linear_DistOnly"][te] = np.maximum(0.0, LinearRegression().fit(X_d1[tr], y[tr]).predict(X_d1[te]))
        out["B1_Linear_Dist_Rx"][te] = np.maximum(0.0, LinearRegression().fit(X_d2[tr], y[tr]).predict(X_d2[te]))
        out["B2_Wang2020_OVH50"][te] = fit_predict_wang2020(d50[tr], rx[tr], y[tr], d50[te], rx[te], False)[0]
        out["B2b_Wang2020_OVH50_NormRx"][te] = fit_predict_wang2020(d50[tr], rx[tr], y[tr], d50[te], rx[te], True)[0]
        out["B3_Falloff_Curve"][te] = fit_predict_falloff_prior(d_q[tr], rx[tr], y[tr], d_q[te], rx[te])[1]
        out["G1_Ridge_Geom"][te] = np.maximum(0.0, clone(ridge_pipe).fit(X_g[tr], y[tr]).predict(X_g[te]))
        out["G2_ElasticNet_Geom"][te] = np.maximum(0.0, clone(enet_pipe).fit(X_g[tr], y[tr]).predict(X_g[te]))
        out["G2b_ElasticNet_NormRx"][te] = np.maximum(0.0, clone(enet_pipe).fit(X_g[tr], y[tr] / rx[tr]).predict(X_g[te]) * rx[te])
        out["G3_GPR_Geom"][te] = np.maximum(0.0, clone(gpr_pipe).fit(X_g[tr], y[tr]).predict(X_g[te]))
        out["H_Hybrid_Falloff_ElasticNet_CrossFit"][te] = fit_crossfit_hybrid(d_q[tr], rx[tr], y[tr], X_g[tr], d_q[te], rx[te], X_g[te])[0]
    for m in models:
        assert np.isfinite(out[m]).all()
    return out


def compute_paired_stats_table(ext_oof, abl_oof, v2_df, v2_oofs):
    def pair_row(family, pair_name, y_vec, p_cand, p_ref):
        ec = np.abs(y_vec - p_cand)
        er = np.abs(y_vec - p_ref)
        diff = ec - er
        delta = float(diff.mean())
        rng = np.random.default_rng(42)
        n = len(diff)
        boots = np.array([diff[rng.integers(0, n, size=n)].mean() for _ in range(2000)], dtype=float)
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        pval = float(wilcoxon(ec, er).pvalue) if not np.allclose(ec, er) else 1.0
        return {
            "family": family, "comparison": pair_name,
            "cand_mae_gy": float(ec.mean()), "ref_mae_gy": float(er.mean()),
            "delta_mae_gy": delta, "delta_ci95_lo": lo, "delta_ci95_hi": hi,
            "wilcoxon_p_raw": pval,
        }

    y = ext_oof["co_dmean_gy"].to_numpy(float)
    rows = []
    # 1. Key model ladder vs G2b
    for m_ref in ["B1_Linear_Dist_Rx", "B2_Wang2020_OVH50", "B3_Falloff_Curve", "G1_Ridge_Geom", "G3_GPR_Geom", "H_Hybrid_Falloff_ElasticNet_CrossFit", "Nested_Cum_Selector_ENet", "Retrieval_Wu_OVH_DTH_Vol_NestedK", "Landers_SVDL_VoxelMedian_NormRx_1mm"]:
        rows.append(pair_row("key_ladder_vs_G2b", f"G2b_vs_{m_ref}", y, ext_oof["G2b_ElasticNet_NormRx"].to_numpy(float), ext_oof[m_ref].to_numpy(float)))
    # 2. Focal Cum_5 vs Cum_4
    rows.append(pair_row("cum4_vs_cum5_focal", "Cum_5_vs_Cum_4", y, abl_oof["Cum_5_Rx+MinDist+DTH+OVH+Vol"].to_numpy(float), abl_oof["Cum_4_Rx+MinDist+DTH+OVH"].to_numpy(float)))
    # 3. 7-test LOGO family vs G2
    for g in GROUP_ORDER:
        rows.append(pair_row("logo_7_drops", f"LOGO_Drop_{g}_vs_G2", y, abl_oof[f"LOGO_Drop_{g}"].to_numpy(float), ext_oof["G2_ElasticNet_Geom"].to_numpy(float)))
    # 4. Coherent v2 checks
    yv2 = v2_df["co_dmean_gy"].to_numpy(float)
    rows.append(pair_row("coherent_v2", "v2_G2_vs_v2_B1", yv2, v2_oofs["G2_ElasticNet_Geom"], v2_oofs["B1_Linear_Dist_Rx"]))
    rows.append(pair_row("coherent_v2", "v2_G2b_vs_v2_B1", yv2, v2_oofs["G2b_ElasticNet_NormRx"], v2_oofs["B1_Linear_Dist_Rx"]))

    pdf = pd.DataFrame(rows)
    pdf["holm_p_within_family"] = np.nan
    for fam, grp in pdf.groupby("family"):
        adj = holm_adjust(grp["wilcoxon_p_raw"].tolist())
        pdf.loc[grp.index, "holm_p_within_family"] = adj
    return pdf


def main():
    parser = argparse.ArgumentParser(description="Gate D: Literature extensions, ablations, coherent v2 & stats.")
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    base = args.base_dir.resolve()
    data_dir = args.data_dir.resolve()
    cache_dir = (args.cache_dir if args.cache_dir is not None else data_dir / "audit" / "cache").resolve()
    out_dir = (args.out_dir if args.out_dir is not None else base / "evaluation").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    inv_path = base / "datasets" / "patient_feature_inventory_142.csv"
    df = ensure_engineered_features(pd.read_csv(inv_path)).sort_values("patient").reset_index(drop=True)
    v2_df = ensure_engineered_features(pd.read_csv(base / "datasets" / "geometry_features_v2_coherent_edt_ibsi_142.csv")).sort_values("patient").reset_index(drop=True)
    val_geom = pd.read_csv(base / "datasets" / "geometry_features_validated_142.csv").sort_values("patient").reset_index(drop=True)
    dose_df = pd.read_csv(out_dir / "geometry-dose-validation.csv").sort_values("patient").reset_index(drop=True)
    base_oof = pd.read_csv(out_dir / "geometry-baseline-oof-142.csv").sort_values("patient").reset_index(drop=True)

    for other_name, other_df in [("v2_df", v2_df), ("val_geom", val_geom), ("dose_df", dose_df), ("base_oof", base_oof)]:
        assert (df["patient"] == other_df["patient"]).all(), f"Patient order mismatch in {other_name}"
        assert (df["fold"] == other_df["fold"]).all(), f"Fold mismatch in {other_name}"

    vox_data, cache_meta = verify_and_load_voxel_cache(cache_dir, inv_path)
    ref_b1 = base_oof["B1_Linear_Dist_Rx"].to_numpy(float)
    ref_g2 = base_oof["G2_ElasticNet_Geom"].to_numpy(float)
    y = df["co_dmean_gy"].to_numpy(float)

    print("[1/6] Running Petit / Vaniqui / Landers-SVDL Population Dose-Distance ...")
    pop_df, pop_oofs, curves_f0, curves_all, van_p25, van_p75 = run_population_dose_distance(df, vox_data, ref_b1, ref_g2)
    pop_df.to_csv(out_dir / "geometry-population-falloff-results.csv", index=False)
    curves_f0.to_csv(out_dir / "geometry-population-falloff-curves-fold0.csv", index=False)
    curves_all.to_csv(out_dir / "geometry-population-falloff-curves-allfolds.csv", index=False)
    print(pop_df[["model", "mae_gy", "rmse_gy", "r2", "auroc_gt4gy", "band_p25_p75_cov"]].to_string(index=False))

    print("\n[2/6] Running Wu OVH & Wang Vol+Shape Retrieval + Nested-K + Held-Out +100 Gy Test ...")
    ret_df, ret_oofs, ret_audit, ret_full_nbrs, nested_k_log = run_case_retrieval(df, ref_b1, ref_g2)
    ret_df.to_csv(out_dir / "geometry-ovh-retrieval-results.csv", index=False)
    ret_audit.to_csv(out_dir / "geometry-ovh-retrieval-neighbors.csv", index=False)
    ret_full_nbrs.to_csv(out_dir / "geometry-ovh-retrieval-neighbors-full.csv", index=False)
    inv_test = run_heldout_fold0_perturbation_check(df, vox_data, ref_b1, ref_g2)
    print("  Nested-K selections:", nested_k_log)
    print("  Fold-0 +100 Gy invariance test:", inv_test)
    print(ret_df[["model", "mae_gy", "rmse_gy", "r2", "auroc_gt4gy", "wang_10pct_fallback_count"]].to_string(index=False))

    print("\n[3/6] Unifying geometry-baseline-extended-oof-142.csv ...")
    ext_oof = base_oof.copy()
    for k, v in pop_oofs.items():
        ext_oof[k] = v
    ext_oof["Vaniqui_P25_NormRx_1mm"] = van_p25
    ext_oof["Vaniqui_P75_NormRx_1mm"] = van_p75
    for k, v in ret_oofs.items():
        ext_oof[k] = v
    ext_oof.to_csv(out_dir / "geometry-baseline-extended-oof-142.csv", index=False)

    print("\n[4/6] Running 24+ Ablations (incl. Single TV/Coch, Compact4, Coherent v2) ...")
    abl_df, abl_oof = run_ablation_suite(df, val_geom, v2_df, dose_df, ref_b1, ref_g2)
    abl_df.to_csv(out_dir / "geometry-feature-group-ablation.csv", index=False)
    abl_oof.to_csv(out_dir / "geometry-ablation-oof-142.csv", index=False)
    print(abl_df[["ablation_type", "model", "mae_gy", "rmse_gy", "r2", "delta_vs_G2_ENet"]].to_string(index=False))

    print("\n[5/6] Running Coherent v2 Core Ladder + VS-SEG-009 Isolation + Subvoxel Target Sensitivity ...")
    v2_oofs = run_core_ladder_on_df(v2_df)
    idx_009 = int(df.index[df["patient"] == "VS-SEG-009"][0])
    mask_no009 = np.arange(len(df)) != idx_009
    coh_rows = []
    for m, p_v2 in v2_oofs.items():
        p_v1 = base_oof[m].to_numpy(float) if m in base_oof.columns else np.full(len(df), np.nan)
        e1 = np.abs(y - p_v1)
        e2 = np.abs(y - p_v2)
        coh_rows.append({
            "model": m,
            "v1_mae_142": round(float(e1.mean()), 5),
            "v2_mae_142": round(float(e2.mean()), 5),
            "delta_v2_minus_v1_142": round(float(e2.mean() - e1.mean()), 5),
            "v1_mae_excl009": round(float(e1[mask_no009].mean()), 5),
            "v2_mae_excl009": round(float(e2[mask_no009].mean()), 5),
            "delta_excl009": round(float(e2[mask_no009].mean() - e1[mask_no009].mean()), 5),
            "vs009_v1_err_gy": round(float(e1[idx_009]), 4),
            "vs009_v2_err_gy": round(float(e2[idx_009]), 4),
            "v1_pred_009": round(float(p_v1[idx_009]), 4),
            "v2_pred_009": round(float(p_v2[idx_009]), 4),
        })
    coh_df = pd.DataFrame(coh_rows)
    coh_df.to_csv(out_dir / "geometry-audit-v2-coherent-comparison.csv", index=False)
    print(coh_df.to_string(index=False))

    # Matched-target vs Fixed-model 0.25 mm subvoxel target sensitivity
    y_sub = dose_df["subvoxel_025_dmean_gy"].to_numpy(float)
    sub_refit = run_core_ladder_on_df(df, target_override=y_sub)
    sub_rows = []
    for m in ["B1_Linear_Dist_Rx", "G2_ElasticNet_Geom", "G2b_ElasticNet_NormRx", "G3_GPR_Geom", "H_Hybrid_Falloff_ElasticNet_CrossFit"]:
        p_t1_tr = base_oof[m].to_numpy(float)
        p_sub_tr = sub_refit[m]
        sub_rows.append({
            "model": m,
            "t1_trained_vs_t1_target_mae_gy": round(float(np.abs(y - p_t1_tr).mean()), 5),
            "t1_trained_vs_sub025_target_mae_gy": round(float(np.abs(y_sub - p_t1_tr).mean()), 5),
            "sub025_trained_vs_sub025_target_mae_gy": round(float(np.abs(y_sub - p_sub_tr).mean()), 5),
            "mae_diff_matched_minus_t1_gy": round(float(np.abs(y_sub - p_sub_tr).mean() - np.abs(y - p_t1_tr).mean()), 5),
        })
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(out_dir / "geometry-audit-v2-subvoxel-target-sensitivity.csv", index=False)
    print("\nSubvoxel 0.25mm Target Sensitivity:")
    print(sub_df.to_string(index=False))

    print("\n[6/6] Computing Paired Bootstrap & Holm-Adjusted Wilcoxon Statistics ...")
    pstats = compute_paired_stats_table(ext_oof, abl_oof, v2_df, v2_oofs)
    pstats.to_csv(out_dir / "geometry-audit-v2-paired-stats.csv", index=False)
    print(pstats.to_string(index=False))


if __name__ == "__main__":
    main()
