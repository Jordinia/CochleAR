#!/usr/bin/env python3
"""Phase P0-C: Strictly Leak-Free Conformal Uncertainty Calibration.

Corrects cross-fold contamination in run_occlusion_and_uncertainty.py and tests
proper finite-sample quantile behavior (NO clamping to s[n-1]; returns inf when
ceil((1 - alpha) * (n + 1)) > n):
  - U0: Proper Global Split Conformal ElasticNet (75% proper train / 25% cal inside folds != f)
  - U1: Proper Distance-Tertile Mondrian Split Conformal ElasticNet (inside 25% cal)
  - U2: Distance-Adaptive Normalized Split Conformal ElasticNet (scale fitted on proper train only)
  - U3: Strict Outer-Isolated Nested Barber CV+ ElasticNet
  - U4: Strict Split-Calibrated D1 CNN (when split-cal predictions CSV is supplied)

Includes explicit finite-sample quantile unit assertions before execution.
"""
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from phase2_common import build_feature_sets, make_nested_enet, wilson_ci

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
)
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
OUT_PHASE2 = os.path.join(AUDIT_DIR, "phase2")
os.makedirs(OUT_PHASE2, exist_ok=True)


def conformal_q_exact(scores, alpha=0.10):
    """Exact finite-sample split conformal quantile without clamping.
    Returns np.inf when n < ceil((1-alpha)/alpha) (e.g., n < 9 for alpha=0.10).
    """
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    if n == 0:
        return np.inf
    k_rank = int(np.ceil((1.0 - alpha) * (n + 1)))  # 1-indexed
    if k_rank > n:
        return np.inf
    return float(s[max(k_rank - 1, 0)])


def cvplus_q_lower(vals, alpha=0.10):
    """Barber et al. (2021) CV+ lower endpoint: Quantile(vals, alpha - 1/(n+1)) -> -inf if < 1."""
    s = np.sort(np.asarray(vals, float))
    n = len(s)
    k_rank = int(np.floor(alpha * (n + 1)))
    if k_rank < 1:
        return -np.inf
    return float(s[min(k_rank - 1, n - 1)])


def _run_quantile_unit_tests():
    # For alpha=0.10: n=8 -> ceil(9*0.9)=9 > 8 -> MUST return inf; n=9 -> ceil(10*0.9)=9 -> s[8]
    s8 = np.arange(1, 9, dtype=float)
    s9 = np.arange(1, 10, dtype=float)
    assert np.isinf(conformal_q_exact(s8, 0.10)), "n=8 must return inf at alpha=0.10!"
    assert conformal_q_exact(s9, 0.10) == 9.0, f"n=9 must return max=9.0, got {conformal_q_exact(s9, 0.10)}"
    assert conformal_q_exact([], 0.10) == np.inf
    print("[UNIT TEST PASSED] Exact finite-sample conformal quantile (no clamping).")


def fit_scale_model(X_fit_diff, r_abs_cv):
    """Parsimonious strictly positive scale sigma(x) = exp(w^T z + b) fitted on proper-train inner-OOF |resid|."""
    mu_r = np.mean(r_abs_cv)
    z = (X_fit_diff - X_fit_diff.mean(axis=0)) / np.maximum(X_fit_diff.std(axis=0), 1e-6)
    target = np.log(np.maximum(r_abs_cv, 0.08))

    def obj(params):
        w, b = params[:-1], params[-1]
        pred = z @ w + b
        return float(np.mean((pred - target) ** 2) + 0.5 * np.sum(w ** 2))

    res = minimize(obj, np.zeros(z.shape[1] + 1), method="BFGS")
    w, b = res.x[:-1], res.x[-1]
    mean_z, std_z = X_fit_diff.mean(axis=0), np.maximum(X_fit_diff.std(axis=0), 1e-6)

    def predict_sigma(X_new):
        zn = (X_new - mean_z) / std_z
        return np.clip(np.exp(np.clip(zn @ w + b, -1.5, 1.5)), 0.15, max(5.0, 4.0 * mu_r))

    return predict_sigma


def eval_interval_row(name, y, p, lo2, hi2, hi1, near_m, mid_m, far_m, n_cal_desc):
    cov2 = ((y >= lo2) & (y <= hi2))
    cov1 = (y <= hi1)
    fin2 = np.isfinite(hi2) & np.isfinite(lo2)
    fin1 = np.isfinite(hi1)
    c2_lo, c2_hi = wilson_ci(int(cov2.sum()), len(y))
    c1_lo, c1_hi = wilson_ci(int(cov1.sum()), len(y))

    span4 = (lo2 < 4.0) & (hi2 >= 4.0)
    below4 = hi2 < 4.0
    above4 = lo2 >= 4.0
    hist_exc = y > hi1

    return {
        "method": name,
        "cal_n_desc": n_cal_desc,
        "cov_2s_90": round(float(cov2.mean()), 4),
        "cov_2s_ci95": f"[{c2_lo:.2f}, {c2_hi:.2f}]",
        "cov_1s_up90": round(float(cov1.mean()), 4),
        "cov_1s_ci95": f"[{c1_lo:.2f}, {c1_hi:.2f}]",
        "n_inf_2s": int((~fin2).sum()),
        "n_inf_1s": int((~fin1).sum()),
        "mean_width_2s_finite": round(float((hi2[fin2] - lo2[fin2]).mean()), 4) if fin2.any() else np.nan,
        "median_width_2s": round(float(np.median(hi2[fin2] - lo2[fin2])), 4) if fin2.any() else np.nan,
        "mean_margin_1s_finite": round(float((hi1[fin1] - p[fin1]).mean()), 4) if fin1.any() else np.nan,
        "near_cov_1s": round(float(cov1[near_m].mean()), 4),
        "mid_cov_1s": round(float(cov1[mid_m].mean()), 4),
        "far_cov_1s": round(float(cov1[far_m].mean()), 4),
        "near_cov_2s": round(float(cov2[near_m].mean()), 4),
        "frac_below_4gy": round(float(below4.mean()), 4),
        "frac_above_4gy": round(float(above4.mean()), 4),
        "frac_spanning_4gy": round(float(span4.mean()), 4),
        "hist_exceed_upper_n": int(hist_exc.sum()),
    }


def main():
    _run_quantile_unit_tests()
    df_inv = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    d, _, f_geom, _, _ = build_feature_sets(df_inv)
    X = d[f_geom].values
    X_diff = np.column_stack([d["min_dist_mm"].values, np.log1p(d["tv_vol_cc"].values), d["rx_gy"].values])
    y = d["co_dmean_gy"].values
    dist = d["min_dist_mm"].values
    folds = d["fold"].values
    n = len(d)

    t1, t2 = np.quantile(dist, [1 / 3, 2 / 3])
    near_m = dist < t1
    mid_m = (dist >= t1) & (dist <= t2)
    far_m = dist > t2

    store = {}
    for m in ("U0_ENet_GlobalSplit", "U1_ENet_MondrianSplit", "U2_ENet_DistAdaptive", "U3_ENet_NestedCVPlus"):
        store[m] = {k: np.zeros(n) for k in ("p", "lo2", "hi2", "hi1")}

    mondrian_bin_counts = []

    for f in range(5):
        tr = folds != f
        te = folds == f
        X_tr, y_tr, d_tr = X[tr], y[tr], dist[tr]
        Xd_tr, Xd_te = X_diff[tr], X_diff[te]
        X_te = X[te]

        # Strict 75% proper-train / 25% calibration split ONLY inside outer training fold != f
        yb_tr = (y_tr > 4.0).astype(int)
        sk = StratifiedKFold(n_splits=4, shuffle=True, random_state=200 + f)
        fit_i, cal_i = next(sk.split(X_tr, yb_tr))

        # Fit frozen model ONLY on proper-train (fit_i)
        m_fit = make_nested_enet().fit(X_tr[fit_i], y_tr[fit_i])
        p_cal = np.maximum(0.0, m_fit.predict(X_tr[cal_i]))
        p_te_split = np.maximum(0.0, m_fit.predict(X_te))
        r_signed_cal = y_tr[cal_i] - p_cal
        r_abs_cal = np.abs(r_signed_cal)

        # U0: Global Split Conformal
        q1_g = conformal_q_exact(r_signed_cal, 0.10)
        q2_g = conformal_q_exact(r_abs_cal, 0.10)
        store["U0_ENet_GlobalSplit"]["p"][te] = p_te_split
        store["U0_ENet_GlobalSplit"]["lo2"][te] = np.maximum(0.0, p_te_split - q2_g)
        store["U0_ENet_GlobalSplit"]["hi2"][te] = p_te_split + q2_g
        store["U0_ENet_GlobalSplit"]["hi1"][te] = p_te_split + q1_g

        # U1: Mondrian Split Conformal (tertile cutoffs computed from proper-train distances ONLY)
        ct1, ct2 = np.quantile(d_tr[fit_i], [1 / 3, 2 / 3])
        bins_cal = np.where(d_tr[cal_i] < ct1, 0, np.where(d_tr[cal_i] <= ct2, 1, 2))
        bins_te = np.where(dist[te] < ct1, 0, np.where(dist[te] <= ct2, 1, 2))
        mondrian_bin_counts.append({
            "fold": f, "n_cal_total": len(cal_i),
            "n_near": int((bins_cal == 0).sum()),
            "n_mid": int((bins_cal == 1).sum()),
            "n_far": int((bins_cal == 2).sum()),
        })
        te_idx = np.where(te)[0]
        store["U1_ENet_MondrianSplit"]["p"][te] = p_te_split
        for b in (0, 1, 2):
            sel = te_idx[bins_te == b]
            q1_b = conformal_q_exact(r_signed_cal[bins_cal == b], 0.10)
            q2_b = conformal_q_exact(r_abs_cal[bins_cal == b], 0.10)
            store["U1_ENet_MondrianSplit"]["lo2"][sel] = np.maximum(0.0, p_te_split[bins_te == b] - q2_b) if np.isfinite(q2_b) else 0.0
            store["U1_ENet_MondrianSplit"]["hi2"][sel] = p_te_split[bins_te == b] + q2_b
            store["U1_ENet_MondrianSplit"]["hi1"][sel] = p_te_split[bins_te == b] + q1_b

        # U2: Distance-Adaptive Normalized Split Conformal
        # Fit scale sigma(x) strictly from 4-fold inner-OOF |residuals| inside proper-train fit_i
        in_kf_u2 = StratifiedKFold(n_splits=4, shuffle=True, random_state=300 + f)
        oof_fit_p = np.zeros(len(fit_i))
        for j_tr, j_va in in_kf_u2.split(X_tr[fit_i], yb_tr[fit_i]):
            mj = make_nested_enet().fit(X_tr[fit_i][j_tr], y_tr[fit_i][j_tr])
            oof_fit_p[j_va] = np.maximum(0.0, mj.predict(X_tr[fit_i][j_va]))
        scale_fn = fit_scale_model(Xd_tr[fit_i], np.abs(y_tr[fit_i] - oof_fit_p))
        sig_cal = scale_fn(Xd_tr[cal_i])
        sig_te = scale_fn(Xd_te)
        q1_norm = conformal_q_exact(r_signed_cal / sig_cal, 0.10)
        q2_norm = conformal_q_exact(r_abs_cal / sig_cal, 0.10)
        store["U2_ENet_DistAdaptive"]["p"][te] = p_te_split
        store["U2_ENet_DistAdaptive"]["lo2"][te] = np.maximum(0.0, p_te_split - q2_norm * sig_te)
        store["U2_ENet_DistAdaptive"]["hi2"][te] = p_te_split + q2_norm * sig_te
        store["U2_ENet_DistAdaptive"]["hi1"][te] = p_te_split + q1_norm * sig_te

        # U3: True Nested CV+ inside outer training fold != f (K=5, exact Barber et al. 2021)
        in_kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + f)
        n_tr = len(y_tr)
        lo_m = np.zeros((n_tr, int(te.sum())))
        hi_m = np.zeros((n_tr, int(te.sum())))
        hi1_m = np.zeros((n_tr, int(te.sum())))
        p_cv_te = []
        for itr, iva in in_kf.split(X_tr, yb_tr):
            mi = make_nested_enet().fit(X_tr[itr], y_tr[itr])
            pv = np.maximum(0.0, mi.predict(X_tr[iva]))
            pte_i = np.maximum(0.0, mi.predict(X_te))
            p_cv_te.append(pte_i)
            rs = y_tr[iva] - pv
            ra = np.abs(rs)
            for lpos, opos in enumerate(iva):
                lo_m[opos] = pte_i - ra[lpos]
                hi_m[opos] = pte_i + ra[lpos]
                hi1_m[opos] = pte_i + rs[lpos]
        store["U3_ENet_NestedCVPlus"]["p"][te] = np.mean(p_cv_te, axis=0)
        for j in range(int(te.sum())):
            idx_t = np.where(te)[0][j]
            store["U3_ENet_NestedCVPlus"]["lo2"][idx_t] = max(0.0, cvplus_q_lower(lo_m[:, j], 0.10))
            store["U3_ENet_NestedCVPlus"]["hi2"][idx_t] = conformal_q_exact(hi_m[:, j], 0.10)
            store["U3_ENet_NestedCVPlus"]["hi1"][idx_t] = conformal_q_exact(hi1_m[:, j], 0.10)

    # Also evaluate U4 Split-Cal D1 CNN if predictions CSV exists
    u4_path = os.path.join(OUT_PHASE2, "u4_d1_splitcal_oof_142.csv")
    if os.path.exists(u4_path):
        u4_df = pd.read_csv(u4_path)
        u4_df = d[["patient"]].merge(u4_df, on="patient", how="left")
        assert not u4_df.isna().any().any()
        store["U4_D1_CNN_GlobalSplit"] = {
            "p": u4_df["pred"].values,
            "lo2": u4_df["lo2_glob"].values,
            "hi2": u4_df["hi2_glob"].values,
            "hi1": u4_df["hi1_glob"].values,
        }
        store["U4b_D1_CNN_DistAdaptive"] = {
            "p": u4_df["pred"].values,
            "lo2": u4_df["lo2_adapt"].values,
            "hi2": u4_df["hi2_adapt"].values,
            "hi1": u4_df["hi1_adapt"].values,
        }

    desc_map = {
        "U0_ENet_GlobalSplit": "~28-29 cal / fold",
        "U1_ENet_MondrianSplit": "~8-11 cal / tertile / fold",
        "U2_ENet_DistAdaptive": "~28-29 cal / fold (normalized)",
        "U3_ENet_NestedCVPlus": "~113-114 nested K=5",
        "U4_D1_CNN_GlobalSplit": "~28-29 isolated CNN cal / fold",
        "U4b_D1_CNN_DistAdaptive": "~28-29 isolated CNN cal / fold",
    }
    rows = []
    out_pat = d[["patient", "fold", "min_dist_mm", "co_dmean_gy"]].copy()
    for m, dct in store.items():
        rows.append(eval_interval_row(
            m, y, dct["p"], dct["lo2"], dct["hi2"], dct["hi1"],
            near_m, mid_m, far_m, desc_map.get(m, ""),
        ))
        for k in ("p", "lo2", "hi2", "hi1"):
            out_pat[f"{m}_{k}"] = dct[k]

    res_df = pd.DataFrame(rows)
    res_df.to_csv(os.path.join(OUT_PHASE2, "phase2_conformal_corrected_142.csv"), index=False)
    out_pat.to_csv(os.path.join(OUT_PHASE2, "phase2_conformal_patient_intervals_142.csv"), index=False)
    pd.DataFrame(mondrian_bin_counts).to_csv(os.path.join(OUT_PHASE2, "phase2_mondrian_bin_counts.csv"), index=False)

    print("=== P0-C Corrected Zero-Leakage Conformal Uncertainty (n = 142) ===")
    print(res_df.to_string(index=False))
    print("\nMondrian Split Calibration Bin Sizes per Fold:")
    print(pd.DataFrame(mondrian_bin_counts).to_string(index=False))


if __name__ == "__main__":
    main()
