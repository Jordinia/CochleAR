#!/usr/bin/env python3
"""Corrected leakage-free classical ML baselines, Wang (2020) OVH power-law model,
separated 4-way MRI ablation, and valid Split Conformal + Barber et al. (2021) CV+
uncertainty calibration on TCIA VS-SEG (n=142, 5-fold stratified CV).
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import least_squares
from scipy.stats import norm, pearsonr, spearmanr, wilcoxon
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/jordinia/Documents/Projects/aiim-gamma-knife-research",
)
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
OUT_CSV = os.path.join(AUDIT_DIR, "classical_v2_comparison_142.csv")
OUT_OOF = os.path.join(AUDIT_DIR, "classical_v2_oof_142.csv")
OUT_JSON = os.path.join(AUDIT_DIR, "classical_v2_results_20261216.json")


def build_feature_sets(df):
    d = df.copy()
    d["log_tv_vol_cc"] = np.log1p(d["tv_vol_cc"])
    d["log_min_dist_mm"] = np.log1p(np.maximum(d["min_dist_mm"], 0.0))

    f_dist = ["min_dist_mm", "rx_gy"]
    f_geom = [
        "rx_gy",
        "min_dist_mm",
        "log_min_dist_mm",
        "dth_mean_mm",
        "dth_p10_mm",
        "dth_p90_mm",
        "dth_std_mm",
        "ovh_1mm",
        "ovh_2mm",
        "ovh_3mm",
        "ovh_5mm",
        "ovh_auc_10mm",
        "log_tv_vol_cc",
        "cochlea_vol_cc",
        "tv_elongation",
        "tv_extent_toward_coch_mm",
        "rel_ml_mm",
        "rel_ap_mm",
        "rel_si_mm",
    ]
    f_meta = ["is_ciss", "is_3T", "t1_slice_mm"]
    f_int = [
        "t1_tv_zmean",
        "t1_tv_zstd",
        "t1_tv_zp90",
        "t2_tv_zmean",
        "t2_tv_zstd",
        "t1_co_zmean",
        "t2_co_zmean",
        "t2_co_zstd",
    ]
    return d, f_dist, f_geom, f_meta, f_int


def fit_predict_wang2020(d50_tr, rx_tr, y_tr, d50_te, rx_te, normalize_rx=False):
    """Wang et al. (2020, arXiv:2009.06813) power-law OVH-50% model:
    D_mean(d_50%) = a * max(d_50%, eps)^b + c, fitted strictly on training fold.
    """
    eps = 0.25  # mm guard for near-zero or negative OVH 50% expansion distance
    x_tr = np.maximum(np.asarray(d50_tr, float), eps)
    x_te = np.maximum(np.asarray(d50_te, float), eps)
    target = (y_tr / rx_tr) if normalize_rx else y_tr

    def pred(p, x):
        return p[0] * np.power(x, p[1]) + p[2]

    x0 = [0.5 if normalize_rx else 6.0, -0.6, 0.05 if normalize_rx else 0.5]
    hi_a = 2.0 if normalize_rx else 25.0
    hi_c = 1.0 if normalize_rx else 10.0
    res = least_squares(
        lambda p: pred(p, x_tr) - target,
        x0=x0,
        bounds=([0.0, -3.0, -2.0], [hi_a, -0.05, hi_c]),
        loss="linear",
    )
    p_te = pred(res.x, x_te)
    if normalize_rx:
        p_te = p_te * rx_te
    return p_te, res.x.tolist()


def fit_predict_falloff_prior(df_tr, df_te):
    qcols = ["dth_p10_mm", "dth_p25_mm", "dth_p50_mm", "dth_p75_mm", "dth_p90_mm"]
    D_tr = df_tr[qcols].values
    D_te = df_te[qcols].values
    rx_tr = df_tr["rx_gy"].values
    rx_te = df_te["rx_gy"].values
    y_tr = df_tr["co_dmean_gy"].values

    def pred_fn(params, D_mat, rx_vec):
        a, k1, b, k2 = params
        f = a * np.exp(-k1 * np.clip(D_mat, 0.0, 40.0)) + b * np.exp(-k2 * np.clip(D_mat, 0.0, 40.0))
        return rx_vec * f.mean(axis=1)

    res = least_squares(
        lambda p: pred_fn(p, D_tr, rx_tr) - y_tr,
        x0=[0.6, 0.55, 0.25, 0.08],
        bounds=([0.0, 0.05, 0.0, 0.001], [1.15, 2.0, 0.5, 0.3]),
        loss="soft_l1",
        f_scale=0.5,
    )
    return pred_fn(res.x, D_tr, rx_tr), pred_fn(res.x, D_te, rx_te), res.x.tolist()


def conformal_quantile_high(scores, alpha=0.10):
    scores = np.sort(np.asarray(scores, float))
    n = len(scores)
    k = int(np.ceil((1.0 - alpha) * (n + 1))) - 1
    k = min(max(k, 0), n - 1)
    return float(scores[k])


def conformal_quantile_low(scores, alpha=0.10):
    scores = np.sort(np.asarray(scores, float))
    n = len(scores)
    k = int(np.floor(alpha * (n + 1))) - 1
    k = min(max(k, 0), n - 1)
    return float(scores[k])


def delong_roc_test(y_true, y_score1, y_score2):
    y_true = np.asarray(y_true, dtype=int)
    pos = y_true == 1
    neg = y_true == 0
    m, n = int(pos.sum()), int(neg.sum())
    if m == 0 or n == 0:
        return np.nan, np.nan

    def auc_and_v(scores):
        sp = scores[pos][:, None]
        sn = scores[neg][None, :]
        psi = (sp > sn).astype(float) + 0.5 * (sp == sn).astype(float)
        return float(psi.mean()), psi.mean(axis=1), psi.mean(axis=0)

    auc1, v10_1, v01_1 = auc_and_v(np.asarray(y_score1, float))
    auc2, v10_2, v01_2 = auc_and_v(np.asarray(y_score2, float))
    s10 = np.cov(v10_1, v10_2)
    s01 = np.cov(v01_1, v01_2)
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    if var <= 1e-12:
        return 0.0, 1.0
    z = (auc1 - auc2) / np.sqrt(var)
    return float(z), float(2.0 * norm.sf(abs(z)))


def paired_bootstrap_ci(err_a, err_b=None, stat_fn=np.mean, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(err_a)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(stat_fn(err_a[idx] if err_b is None else err_a[idx] - err_b[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def holm_bonferroni(pvals):
    pvals = np.asarray(pvals, float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, pvals[idx] * (m - rank)))
        adj[idx] = running_max
    return adj


def make_nested_ridge():
    return GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
        {"model__alpha": np.logspace(-2, 3, 40)},
        cv=4,
        scoring="neg_mean_absolute_error",
    )


def make_nested_enet():
    return GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(max_iter=10000, random_state=42))]),
        {"model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9], "model__alpha": np.logspace(-3, 1, 30)},
        cv=4,
        scoring="neg_mean_absolute_error",
    )


def make_gpr_pipe(n_restarts=5):
    kernel = ConstantKernel(1.0, (0.1, 20.0)) * Matern(length_scale=1.0, length_scale_bounds=(0.1, 50.0), nu=1.5) + WhiteKernel(noise_level=0.3, noise_level_bounds=(1e-3, 5.0))
    return Pipeline([("scaler", StandardScaler()), ("model", GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=n_restarts, normalize_y=True, random_state=42))])


def main():
    df_raw = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    d, f_dist, f_geom, f_meta, f_int = build_feature_sets(df_raw)
    f_geom_meta = f_geom + f_meta
    f_geom_int = f_geom + f_int
    f_geom_all = f_geom + f_meta + f_int

    y = d["co_dmean_gy"].values
    rx = d["rx_gy"].values
    folds = d["fold"].values
    n_pts = len(d)

    model_names = [
        "B0_Median",
        "B1a_Linear_DistOnly",
        "B1_Linear_Dist_Rx",
        "B2_Wang2020_OVH50",
        "B2b_Wang2020_OVH50_NormRx",
        "B3_Falloff_Curve",
        "G1_Ridge_Geom",
        "G2_ElasticNet_Geom",
        "G2b_ElasticNet_NormRx",
        "G3_GPR_Geom",
        "G4_SVR_Geom",
        "G5_LightGBM_Geom",
        "G6_HistGBR_Geom",
        "G7_RF_Geom",
        "H_Hybrid_Falloff_ElasticNet",
        "Abl_Ridge_GeomMeta",
        "Abl_Ridge_GeomInt",
        "Abl_Ridge_GeomMetaInt",
        "Abl_ENet_GeomMeta",
        "Abl_ENet_GeomInt",
        "Abl_ENet_GeomMetaInt",
        "Abl_GPR_GeomMeta",
        "Abl_GPR_GeomInt",
        "Abl_GPR_GeomMetaInt",
    ]
    oof = {m: np.zeros(n_pts) for m in model_names}
    gpr_std = np.zeros(n_pts)

    # Conformal tracking (nominal 90%): Split Conformal & Barber CV+
    conf_cols = {}
    for cname in [
        "Split_ENet", "Split_GPR",
        "CVPlus_ENet", "CVPlus_GPR", "CVPlus_Hybrid",
    ]:
        for suffix in ["lo_2s", "hi_2s", "hi_1s"]:
            conf_cols[f"{cname}_{suffix}"] = np.zeros(n_pts)

    wang_params_folds = []
    enet_params_folds = []
    ridge_coefs = []

    for f in range(5):
        tr = folds != f
        te = folds == f
        df_tr, df_te = d.loc[tr], d.loc[te]
        y_tr, y_te = y[tr], y[te]
        rx_tr, rx_te = rx[tr], rx[te]

        # B0..B3
        oof["B0_Median"][te] = np.median(y_tr)
        oof["B1a_Linear_DistOnly"][te] = LinearRegression().fit(df_tr[["min_dist_mm"]].values, y_tr).predict(df_te[["min_dist_mm"]].values)
        oof["B1_Linear_Dist_Rx"][te] = LinearRegression().fit(df_tr[f_dist].values, y_tr).predict(df_te[f_dist].values)
        p_w, wp = fit_predict_wang2020(df_tr["dth_p50_mm"].values, rx_tr, y_tr, df_te["dth_p50_mm"].values, rx_te, False)
        oof["B2_Wang2020_OVH50"][te] = p_w
        wang_params_folds.append(wp)
        p_wn, _ = fit_predict_wang2020(df_tr["dth_p50_mm"].values, rx_tr, y_tr, df_te["dth_p50_mm"].values, rx_te, True)
        oof["B2b_Wang2020_OVH50_NormRx"][te] = p_wn
        p_tr_f, p_te_f, _ = fit_predict_falloff_prior(df_tr, df_te)
        oof["B3_Falloff_Curve"][te] = p_te_f

        # G1 Ridge (strict nested Pipeline inside GridSearchCV)
        g1 = make_nested_ridge().fit(df_tr[f_geom].values, y_tr)
        oof["G1_Ridge_Geom"][te] = g1.predict(df_te[f_geom].values)
        ridge_coefs.append(g1.best_estimator_.named_steps["model"].coef_)

        # G2 ElasticNet (strict nested Pipeline inside GridSearchCV)
        g2 = make_nested_enet().fit(df_tr[f_geom].values, y_tr)
        oof["G2_ElasticNet_Geom"][te] = g2.predict(df_te[f_geom].values)
        enet_params_folds.append({k: float(v) for k, v in g2.best_params_.items()})

        # G2b NormRx ElasticNet
        g2n = make_nested_enet().fit(df_tr[f_geom].values, y_tr / rx_tr)
        oof["G2b_ElasticNet_NormRx"][te] = g2n.predict(df_te[f_geom].values) * rx_te

        # G3 GPR
        g3 = make_gpr_pipe(n_restarts=5).fit(df_tr[f_geom].values, y_tr)
        X_te_sc = g3.named_steps["scaler"].transform(df_te[f_geom].values)
        mu_g3, sd_g3 = g3.named_steps["model"].predict(X_te_sc, return_std=True)
        oof["G3_GPR_Geom"][te] = mu_g3
        gpr_std[te] = sd_g3

        # G4 SVR
        g4 = GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("model", SVR(kernel="rbf"))]),
            {"model__C": [0.5, 1.0, 3.0, 10.0], "model__epsilon": [0.1, 0.25, 0.5], "model__gamma": ["scale", 0.05, 0.1]},
            cv=4,
            scoring="neg_mean_absolute_error",
        ).fit(df_tr[f_geom].values, y_tr)
        oof["G4_SVR_Geom"][te] = g4.predict(df_te[f_geom].values)

        # G5 LightGBM, G6 HistGBR, G7 RF
        g5 = GridSearchCV(
            LGBMRegressor(subsample=0.85, colsample_bytree=0.85, random_state=42, verbose=-1),
            {"n_estimators": [60, 100], "max_depth": [2, 3], "num_leaves": [4, 6], "min_child_samples": [8, 14], "learning_rate": [0.04, 0.07], "reg_lambda": [2.0, 8.0]},
            cv=4,
            scoring="neg_mean_absolute_error",
        ).fit(df_tr[f_geom].values, y_tr)
        oof["G5_LightGBM_Geom"][te] = g5.predict(df_te[f_geom].values)

        g6 = GridSearchCV(
            HistGradientBoostingRegressor(random_state=42),
            {"max_iter": [60, 120], "max_depth": [2, 3], "min_samples_leaf": [8, 15], "l2_regularization": [1.0, 5.0], "learning_rate": [0.04, 0.08]},
            cv=4,
            scoring="neg_mean_absolute_error",
        ).fit(df_tr[f_geom].values, y_tr)
        oof["G6_HistGBR_Geom"][te] = g6.predict(df_te[f_geom].values)

        g7 = GridSearchCV(
            RandomForestRegressor(random_state=42),
            {"n_estimators": [200], "max_depth": [4, 6, None], "min_samples_leaf": [3, 6]},
            cv=4,
            scoring="neg_mean_absolute_error",
        ).fit(df_tr[f_geom].values, y_tr)
        oof["G7_RF_Geom"][te] = g7.predict(df_te[f_geom].values)

        # H: Falloff prior + nested ElasticNet residual
        h_en = make_nested_enet().fit(df_tr[f_geom].values, y_tr - p_tr_f)
        oof["H_Hybrid_Falloff_ElasticNet"][te] = p_te_f + h_en.predict(df_te[f_geom].values)

        # Separated 4-way MRI ablation
        for suffix, cols in [("GeomMeta", f_geom_meta), ("GeomInt", f_geom_int), ("GeomMetaInt", f_geom_all)]:
            oof[f"Abl_Ridge_{suffix}"][te] = make_nested_ridge().fit(df_tr[cols].values, y_tr).predict(df_te[cols].values)
            oof[f"Abl_ENet_{suffix}"][te] = make_nested_enet().fit(df_tr[cols].values, y_tr).predict(df_te[cols].values)
            oof[f"Abl_GPR_{suffix}"][te] = make_gpr_pipe(n_restarts=3).fit(df_tr[cols].values, y_tr).predict(df_te[cols].values)

        # --- Proper Split Conformal (stratified 75% fit / 25% cal within outer train fold) ---
        y_bin_tr = (y_tr > 4.0).astype(int)
        sk_cal = StratifiedKFold(n_splits=4, shuffle=True, random_state=100 + f)
        fit_idx, cal_idx = next(sk_cal.split(df_tr, y_bin_tr))
        df_fit, df_cal = df_tr.iloc[fit_idx], df_tr.iloc[cal_idx]
        y_fit, y_cal = y_tr[fit_idx], y_tr[cal_idx]
        for cname, est in [("Split_ENet", make_nested_enet()), ("Split_GPR", make_gpr_pipe(n_restarts=3))]:
            m_fit = clone(est).fit(df_fit[f_geom].values, y_fit)
            r_cal = y_cal - m_fit.predict(df_cal[f_geom].values)
            p_te_split = m_fit.predict(df_te[f_geom].values)
            q1 = conformal_quantile_high(r_cal, 0.10)
            q2 = conformal_quantile_high(np.abs(r_cal), 0.10)
            conf_cols[f"{cname}_lo_2s"][te] = np.maximum(0.0, p_te_split - q2)
            conf_cols[f"{cname}_hi_2s"][te] = p_te_split + q2
            conf_cols[f"{cname}_hi_1s"][te] = p_te_split + q1

        # --- True Barber et al. (2021) K-fold CV+ inside outer train fold (K=5) ---
        in_kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + f)
        n_tr = len(df_tr)
        for cname, kind in [("CVPlus_ENet", "enet"), ("CVPlus_GPR", "gpr"), ("CVPlus_Hybrid", "hybrid")]:
            lo_mat = np.zeros((n_tr, int(te.sum())))
            hi_mat = np.zeros((n_tr, int(te.sum())))
            hi1_mat = np.zeros((n_tr, int(te.sum())))
            for itr, iva in in_kf.split(df_tr, y_bin_tr):
                df_i, df_v = df_tr.iloc[itr], df_tr.iloc[iva]
                y_i, y_v = y_tr[itr], y_tr[iva]
                if kind == "enet":
                    est_i = make_nested_enet().fit(df_i[f_geom].values, y_i)
                    p_v = est_i.predict(df_v[f_geom].values)
                    p_te_i = est_i.predict(df_te[f_geom].values)
                elif kind == "gpr":
                    est_i = make_gpr_pipe(n_restarts=2).fit(df_i[f_geom].values, y_i)
                    p_v = est_i.predict(df_v[f_geom].values)
                    p_te_i = est_i.predict(df_te[f_geom].values)
                else:
                    p_i_f, p_v_f, _ = fit_predict_falloff_prior(df_i, df_v)
                    _, p_te_f_i, _ = fit_predict_falloff_prior(df_i, df_te)
                    est_i = make_nested_enet().fit(df_i[f_geom].values, y_i - p_i_f)
                    p_v = p_v_f + est_i.predict(df_v[f_geom].values)
                    p_te_i = p_te_f_i + est_i.predict(df_te[f_geom].values)
                r_signed = y_v - p_v
                r_abs = np.abs(r_signed)
                # Populate one row per calibration point in iva
                for local_idx, orig_pos in enumerate(iva):
                    lo_mat[orig_pos] = p_te_i - r_abs[local_idx]
                    hi_mat[orig_pos] = p_te_i + r_abs[local_idx]
                    hi1_mat[orig_pos] = p_te_i + r_signed[local_idx]
            # Per test point j, compute exact Barber et al. (2021) quantiles across i=1..n_tr
            for j in range(int(te.sum())):
                idx_te = np.where(te)[0][j]
                conf_cols[f"{cname}_lo_2s"][idx_te] = max(0.0, conformal_quantile_low(lo_mat[:, j], 0.10))
                conf_cols[f"{cname}_hi_2s"][idx_te] = conformal_quantile_high(hi_mat[:, j], 0.10)
                conf_cols[f"{cname}_hi_1s"][idx_te] = conformal_quantile_high(hi1_mat[:, j], 0.10)

    # Save OOF predictions (physical clip >= 0)
    oof_df = d[["patient", "fold", "min_dist_mm", "dth_p50_mm", "rx_gy", "co_dmean_gy", "exceed_4gy", "tv_vol_cc", "t2_family"]].copy()
    for m in model_names:
        oof[m] = np.maximum(0.0, oof[m])
        oof_df[f"pred_{m}"] = oof[m]
    oof_df["std_G3_GPR"] = gpr_std
    for ck, cv in conf_cols.items():
        oof_df[ck] = cv
    oof_df.to_csv(OUT_OOF, index=False)

    t1, t2 = np.quantile(d["min_dist_mm"].values, [1 / 3, 2 / 3])
    near_m = d["min_dist_mm"].values < t1
    mid_m = (d["min_dist_mm"].values >= t1) & (d["min_dist_mm"].values <= t2)
    far_m = d["min_dist_mm"].values > t2
    y_bin = d["exceed_4gy"].values
    err_b1 = np.abs(oof["B1_Linear_Dist_Rx"] - y)
    err_g2 = np.abs(oof["G2_ElasticNet_Geom"] - y)

    rows = []
    raw_p_b1, idx_b1 = [], []
    raw_p_g2, idx_g2 = [], []
    for m in model_names:
        p = oof[m]
        ae = np.abs(p - y)
        ci_lo, ci_hi = paired_bootstrap_ci(ae)
        pr = float(pearsonr(y, p).statistic) if np.std(p) > 1e-8 else 0.0
        sr = float(spearmanr(y, p).statistic) if np.std(p) > 1e-8 else 0.0
        auroc = float(roc_auc_score(y_bin, p)) if np.std(p) > 1e-8 else 0.5
        auprc = float(average_precision_score(y_bin, p)) if np.std(p) > 1e-8 else float(y_bin.mean())
        tn, fp, fn, tp = confusion_matrix(y_bin, (p > 4.0).astype(int)).ravel()

        d_b1 = float((ae - err_b1).mean())
        wp_b1 = float(wilcoxon(ae, err_b1).pvalue) if m != "B1_Linear_Dist_Rx" else np.nan
        if m != "B1_Linear_Dist_Rx":
            raw_p_b1.append(wp_b1); idx_b1.append(len(rows))
        d_g2 = float((ae - err_g2).mean())
        wp_g2 = float(wilcoxon(ae, err_g2).pvalue) if m != "G2_ElasticNet_Geom" else np.nan
        if m != "G2_ElasticNet_Geom":
            raw_p_g2.append(wp_g2); idx_g2.append(len(rows))

        rows.append({
            "model": m,
            "mae_gy": round(float(ae.mean()), 4),
            "mae_ci95": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            "rmse_gy": round(float(root_mean_squared_error(y, p)), 4),
            "medae_gy": round(float(median_absolute_error(y, p)), 4),
            "r2": round(float(r2_score(y, p)), 4),
            "pearson_r": round(pr, 4),
            "spearman_rho": round(sr, 4),
            "mae_near_gy": round(float(ae[near_m].mean()), 4),
            "mae_mid_gy": round(float(ae[mid_m].mean()), 4),
            "mae_far_gy": round(float(ae[far_m].mean()), 4),
            "auroc_gt4gy": round(auroc, 4),
            "auprc_gt4gy": round(auprc, 4),
            "tp_4gy": int(tp), "fp_4gy": int(fp), "fn_4gy": int(fn), "tn_4gy": int(tn),
            "sens_4gy": round(float(tp / max(tp + fn, 1)), 4),
            "spec_4gy": round(float(tn / max(tn + fp, 1)), 4),
            "delta_vs_B1": round(d_b1, 4),
            "wilcoxon_p_vs_B1": wp_b1,
            "delta_vs_G2_ENet": round(d_g2, 4),
            "wilcoxon_p_vs_G2_ENet": wp_g2,
        })

    for ri, ap in zip(idx_b1, holm_bonferroni(raw_p_b1)):
        rows[ri]["holm_p_vs_B1"] = round(float(ap), 6)
    for ri, ap in zip(idx_g2, holm_bonferroni(raw_p_g2)):
        rows[ri]["holm_p_vs_G2_ENet"] = round(float(ap), 6)

    df_comp = pd.DataFrame(rows)
    df_comp.to_csv(OUT_CSV, index=False)
    print("\n=== Classical v2 5-Fold OOF Comparison (n = 142) ===")
    print(df_comp[["model", "mae_gy", "mae_ci95", "r2", "spearman_rho", "auroc_gt4gy", "tp_4gy", "fp_4gy", "mae_near_gy", "mae_far_gy", "wilcoxon_p_vs_G2_ENet"]].to_string(index=False))

    unc_rows = []
    # Analytic GPR
    mu_g = oof["G3_GPR_Geom"]
    unc_rows.append({
        "method": "GPR Analytic 2-sided 90%",
        "coverage": round(float(((y >= np.maximum(0.0, mu_g - 1.6449 * gpr_std)) & (y <= mu_g + 1.6449 * gpr_std)).mean()), 4),
        "upper_bound_coverage": round(float((y <= mu_g + 1.6449 * gpr_std).mean()), 4),
        "mean_width_gy": round(float((mu_g + 1.6449 * gpr_std - np.maximum(0.0, mu_g - 1.6449 * gpr_std)).mean()), 4),
        "near_cov": round(float(((y[near_m] >= np.maximum(0.0, mu_g[near_m] - 1.6449 * gpr_std[near_m])) & (y[near_m] <= mu_g[near_m] + 1.6449 * gpr_std[near_m])).mean()), 4),
        "far_cov": round(float(((y[far_m] >= np.maximum(0.0, mu_g[far_m] - 1.6449 * gpr_std[far_m])) & (y[far_m] <= mu_g[far_m] + 1.6449 * gpr_std[far_m])).mean()), 4),
    })
    unc_rows.append({
        "method": "GPR Analytic 1-sided Upper 90%",
        "coverage": round(float((y <= mu_g + 1.2816 * gpr_std).mean()), 4),
        "upper_bound_coverage": round(float((y <= mu_g + 1.2816 * gpr_std).mean()), 4),
        "mean_width_gy": round(float((1.2816 * gpr_std).mean()), 4),
        "near_cov": round(float((y[near_m] <= mu_g[near_m] + 1.2816 * gpr_std[near_m]).mean()), 4),
        "far_cov": round(float((y[far_m] <= mu_g[far_m] + 1.2816 * gpr_std[far_m]).mean()), 4),
    })
    for cname in ["Split_ENet", "Split_GPR", "CVPlus_ENet", "CVPlus_GPR", "CVPlus_Hybrid"]:
        lo2, hi2, hi1 = conf_cols[f"{cname}_lo_2s"], conf_cols[f"{cname}_hi_2s"], conf_cols[f"{cname}_hi_1s"]
        unc_rows.append({
            "method": f"{cname} 2-sided 90%",
            "coverage": round(float(((y >= lo2) & (y <= hi2)).mean()), 4),
            "upper_bound_coverage": round(float((y <= hi2).mean()), 4),
            "mean_width_gy": round(float((hi2 - lo2).mean()), 4),
            "near_cov": round(float(((y[near_m] >= lo2[near_m]) & (y[near_m] <= hi2[near_m])).mean()), 4),
            "far_cov": round(float(((y[far_m] >= lo2[far_m]) & (y[far_m] <= hi2[far_m])).mean()), 4),
        })
        unc_rows.append({
            "method": f"{cname} 1-sided Upper 90%",
            "coverage": round(float((y <= hi1).mean()), 4),
            "upper_bound_coverage": round(float((y <= hi1).mean()), 4),
            "mean_width_gy": round(float((hi1 - oof["G2_ElasticNet_Geom" if "ENet" in cname else ("G3_GPR_Geom" if "GPR" in cname else "H_Hybrid_Falloff_ElasticNet")]).mean()), 4),
            "near_cov": round(float((y[near_m] <= hi1[near_m]).mean()), 4),
            "far_cov": round(float((y[far_m] <= hi1[far_m]).mean()), 4),
        })
    df_unc = pd.DataFrame(unc_rows)
    print("\n=== Strict Conformal Calibration (n = 142 OOF) ===")
    print(df_unc.to_string(index=False))

    with open(OUT_JSON, "w") as f:
        json.dump({
            "tertile_cutoffs_mm": [round(float(t1), 4), round(float(t2), 4)],
            "wang2020_params_folds": wang_params_folds,
            "enet_params_folds": enet_params_folds,
            "ridge_mean_std_coefs": {feat: round(float(c), 4) for feat, c in zip(f_geom, np.mean(ridge_coefs, axis=0))},
            "uncertainty": unc_rows,
        }, f, indent=2)


if __name__ == "__main__":
    main()
