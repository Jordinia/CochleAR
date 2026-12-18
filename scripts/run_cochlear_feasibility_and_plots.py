#!/usr/bin/env python3
"""Bounded empirical feasibility benchmarks, statistical tests, conformal uncertainty
checks, and figure generation for Cochlear Mean-Dose Regression (n=142, 5-fold CV).

Zero leakage: all scalers, empirical dose-falloff priors, inner-CV hyperparameters,
and conformal calibration quantiles are fitted strictly inside each training fold.

Outputs:
  - data/audit/feasibility_results_20261215.json
  - data/audit/feasibility_model_comparison_142.csv
  - data/audit/feasibility_oof_predictions_142.csv
  - reports/figures/cochlear_regression_*.png (7 empirical figures)
"""
import json
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMRegressor
from scipy.optimize import least_squares
from scipy.stats import spearmanr, wilcoxon, pearsonr
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNetCV, LinearRegression, RidgeCV
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    median_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

PROJECT_ROOT = "/home/jordinia/Documents/Projects/aiim-gamma-knife-research"
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
FIG_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 240,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.5,
})


def fit_predict_falloff_prior(df_tr, df_te):
    """Fit monotonic bi-exponential distance-dose falloff f(d; Rx) ONLY on df_tr.
    Integrated over each cochlea's 5 distance quantiles [dth_p10, p25, p50, p75, p90].
    """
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
    return pred_fn(res.x, D_tr, rx_tr), pred_fn(res.x, D_te, rx_te), res.x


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
    f_mri = f_geom + [
        "is_ciss",
        "is_3T",
        "t1_slice_mm",
        "t1_tv_zmean",
        "t1_tv_zstd",
        "t2_tv_zmean",
        "t2_co_zmean",
        "t2_co_zstd",
    ]
    return d, f_dist, f_geom, f_mri


def delong_roc_test(y_true, y_score1, y_score2):
    """Exact two-sided Delong test comparing correlated AUROCs on paired predictions."""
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
        auc = float(psi.mean())
        v10 = psi.mean(axis=1)
        v01 = psi.mean(axis=0)
        return auc, v10, v01

    auc1, v10_1, v01_1 = auc_and_v(np.asarray(y_score1, float))
    auc2, v10_2, v01_2 = auc_and_v(np.asarray(y_score2, float))
    s10 = np.cov(v10_1, v10_2)
    s01 = np.cov(v01_1, v01_2)
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    if var <= 1e-12:
        return 0.0, 1.0
    z = (auc1 - auc2) / np.sqrt(var)
    from scipy.stats import norm
    p = float(2.0 * norm.sf(abs(z)))
    return float(z), p


def paired_bootstrap_ci(err_a, err_b=None, stat_fn=np.mean, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(err_a)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if err_b is None:
            vals.append(stat_fn(err_a[idx]))
        else:
            vals.append(stat_fn(err_a[idx] - err_b[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def holm_bonferroni(pvals):
    pvals = np.asarray(pvals, float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def conformal_quantile(scores, alpha=0.10):
    scores = np.sort(np.asarray(scores, float))
    n = len(scores)
    q_level = min(1.0, np.ceil((1.0 - alpha) * (n + 1)) / n)
    return float(np.quantile(scores, q_level, method="higher"))


def run_cv(df_raw):
    d, f_dist, f_geom, f_mri = build_feature_sets(df_raw)
    y = d["co_dmean_gy"].values
    rx = d["rx_gy"].values
    folds = d["fold"].values

    oof = {
        "B0_Median": np.zeros(len(d)),
        "B1_Falloff_Curve": np.zeros(len(d)),
        "M1_Linear_Dist": np.zeros(len(d)),
        "M2a_Ridge_Geom": np.zeros(len(d)),
        "M2a_ElasticNet_Geom": np.zeros(len(d)),
        "M2a_Ridge_NormRx": np.zeros(len(d)),
        "M2b_SVR_Geom": np.zeros(len(d)),
        "M2b_LightGBM_Geom": np.zeros(len(d)),
        "M2c_GPR_Geom": np.zeros(len(d)),
        "M2c_GPR_Geom_std": np.zeros(len(d)),
        "M5_Hybrid_Falloff_Ridge": np.zeros(len(d)),
        "M5b_Hybrid_Falloff_GPR": np.zeros(len(d)),
        "M5b_Hybrid_Falloff_GPR_std": np.zeros(len(d)),
        "M6_Ridge_Geom_MRI": np.zeros(len(d)),
        "M6b_GPR_Geom_MRI": np.zeros(len(d)),
    }

    # Also track leak-free split/cross-conformal 90% intervals (alpha=0.10) for M2a_Ridge & M2c_GPR
    conf_cols = {}
    for prefix in ["M2a_Ridge", "M2c_GPR", "M5_Hybrid_Ridge"]:
        for k in ["lo_2s", "hi_2s", "hi_1s", "q_1s", "q_2s"]:
            conf_cols[f"{prefix}_{k}"] = np.zeros(len(d))

    falloff_params_folds = []
    ridge_coefs = []

    for f in range(5):
        tr_mask = folds != f
        te_mask = folds == f
        df_tr, df_te = d.loc[tr_mask], d.loc[te_mask]
        y_tr, y_te = y[tr_mask], y[te_mask]

        # B0 Median
        oof["B0_Median"][te_mask] = np.median(y_tr)

        # B1 Empirical distance-falloff prior (fit strictly inside train fold)
        p_tr_b1, p_te_b1, f_params = fit_predict_falloff_prior(df_tr, df_te)
        falloff_params_folds.append(f_params.tolist())
        oof["B1_Falloff_Curve"][te_mask] = p_te_b1

        # M1 Linear Dist + Rx
        m1 = LinearRegression().fit(df_tr[f_dist].values, y_tr)
        oof["M1_Linear_Dist"][te_mask] = m1.predict(df_te[f_dist].values)

        # M2a Ridge Geometry (nested inner 4-fold CV)
        ridge_pipe = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 40), cv=4))
        ridge_pipe.fit(df_tr[f_geom].values, y_tr)
        oof["M2a_Ridge_Geom"][te_mask] = ridge_pipe.predict(df_te[f_geom].values)
        ridge_coefs.append(ridge_pipe.named_steps["ridgecv"].coef_)

        # M2a ElasticNet Geometry
        enet_pipe = make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-3, 1, 30), cv=4, max_iter=5000, random_state=42))
        enet_pipe.fit(df_tr[f_geom].values, y_tr)
        oof["M2a_ElasticNet_Geom"][te_mask] = enet_pipe.predict(df_te[f_geom].values)

        # Target-normalized Ridge: predict y / rx_gy then multiply by rx_gy
        ridge_norm = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 40), cv=4))
        ridge_norm.fit(df_tr[f_geom].values, y_tr / df_tr["rx_gy"].values)
        oof["M2a_Ridge_NormRx"][te_mask] = ridge_norm.predict(df_te[f_geom].values) * df_te["rx_gy"].values

        # M2b SVR (RBF) nested inner CV
        svr_gs = GridSearchCV(
            make_pipeline(StandardScaler(), SVR(kernel="rbf")),
            {"svr__C": [0.5, 1.0, 3.0, 10.0], "svr__epsilon": [0.1, 0.25, 0.5], "svr__gamma": ["scale", 0.05, 0.1]},
            cv=4,
            scoring="neg_mean_absolute_error",
        )
        svr_gs.fit(df_tr[f_geom].values, y_tr)
        oof["M2b_SVR_Geom"][te_mask] = svr_gs.predict(df_te[f_geom].values)

        # M2b Regularized LightGBM
        lgb = LGBMRegressor(
            n_estimators=80, max_depth=3, num_leaves=6, min_child_samples=10,
            learning_rate=0.05, reg_lambda=5.0, subsample=0.85, colsample_bytree=0.85,
            random_state=42, verbose=-1,
        )
        lgb.fit(df_tr[f_geom].values, y_tr)
        oof["M2b_LightGBM_Geom"][te_mask] = lgb.predict(df_te[f_geom].values)

        # M2c Gaussian Process Regression (Matern 3/2 + WhiteKernel)
        gpr_kernel = ConstantKernel(1.0, (0.1, 20.0)) * Matern(length_scale=1.0, length_scale_bounds=(0.1, 50.0), nu=1.5) + WhiteKernel(noise_level=0.3, noise_level_bounds=(1e-3, 5.0))
        gpr_pipe = make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=5, normalize_y=True, random_state=42))
        gpr_pipe.fit(df_tr[f_geom].values, y_tr)
        X_te_sc = gpr_pipe.named_steps["standardscaler"].transform(df_te[f_geom].values)
        mu_gpr, std_gpr = gpr_pipe.named_steps["gaussianprocessregressor"].predict(X_te_sc, return_std=True)
        oof["M2c_GPR_Geom"][te_mask] = mu_gpr
        oof["M2c_GPR_Geom_std"][te_mask] = std_gpr

        # M5 Hybrid: B1 falloff prior + Ridge residual
        res_tr = y_tr - p_tr_b1
        hyb_ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 40), cv=4))
        hyb_ridge.fit(df_tr[f_geom].values, res_tr)
        oof["M5_Hybrid_Falloff_Ridge"][te_mask] = p_te_b1 + hyb_ridge.predict(df_te[f_geom].values)

        # M5b Hybrid: B1 falloff prior + GPR residual
        hyb_gpr = make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=5, normalize_y=True, random_state=42))
        hyb_gpr.fit(df_tr[f_geom].values, res_tr)
        X_te_h = hyb_gpr.named_steps["standardscaler"].transform(df_te[f_geom].values)
        mu_hg, std_hg = hyb_gpr.named_steps["gaussianprocessregressor"].predict(X_te_h, return_std=True)
        oof["M5b_Hybrid_Falloff_GPR"][te_mask] = p_te_b1 + mu_hg
        oof["M5b_Hybrid_Falloff_GPR_std"][te_mask] = std_hg

        # M6 Geom + MRI Intensity & Protocol ablation
        m6_r = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 40), cv=4))
        m6_r.fit(df_tr[f_mri].values, y_tr)
        oof["M6_Ridge_Geom_MRI"][te_mask] = m6_r.predict(df_te[f_mri].values)

        m6_g = make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=5, normalize_y=True, random_state=42))
        m6_g.fit(df_tr[f_mri].values, y_tr)
        oof["M6b_GPR_Geom_MRI"][te_mask] = m6_g.predict(df_te[f_mri].values)

        # Leak-free inner cross-conformal calibration for M2a_Ridge, M2c_GPR, M5_Hybrid_Ridge (alpha=0.10)
        inner_kf = KFold(n_splits=4, shuffle=True, random_state=42 + f)
        in_res_ridge, in_res_gpr, in_res_hyb = [], [], []
        X_tr_geom = df_tr[f_geom].values
        for itr, iva in inner_kf.split(X_tr_geom):
            df_itr, df_iva = df_tr.iloc[itr], df_tr.iloc[iva]
            y_itr, y_iva = y_tr[itr], y_tr[iva]

            # inner Ridge
            ir = clone(ridge_pipe).fit(df_itr[f_geom].values, y_itr)
            in_res_ridge.append(y_iva - ir.predict(df_iva[f_geom].values))

            # inner GPR
            ig = make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=gpr_kernel, n_restarts_optimizer=2, normalize_y=True, random_state=42))
            ig.fit(df_itr[f_geom].values, y_itr)
            in_res_gpr.append(y_iva - ig.predict(df_iva[f_geom].values))

            # inner Hybrid
            p_itr_b1, p_iva_b1, _ = fit_predict_falloff_prior(df_itr, df_iva)
            ih = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 40), cv=3))
            ih.fit(df_itr[f_geom].values, y_itr - p_itr_b1)
            in_res_hyb.append(y_iva - (p_iva_b1 + ih.predict(df_iva[f_geom].values)))

        for prefix, res_list, pred_te in [
            ("M2a_Ridge", in_res_ridge, oof["M2a_Ridge_Geom"][te_mask]),
            ("M2c_GPR", in_res_gpr, oof["M2c_GPR_Geom"][te_mask]),
            ("M5_Hybrid_Ridge", in_res_hyb, oof["M5_Hybrid_Falloff_Ridge"][te_mask]),
        ]:
            r_all = np.concatenate(res_list)
            q_1s = conformal_quantile(r_all, alpha=0.10)
            q_2s = conformal_quantile(np.abs(r_all), alpha=0.10)
            conf_cols[f"{prefix}_q_1s"][te_mask] = q_1s
            conf_cols[f"{prefix}_q_2s"][te_mask] = q_2s
            conf_cols[f"{prefix}_lo_2s"][te_mask] = np.maximum(0.0, pred_te - q_2s)
            conf_cols[f"{prefix}_hi_2s"][te_mask] = pred_te + q_2s
            conf_cols[f"{prefix}_hi_1s"][te_mask] = pred_te + q_1s

    # Clip physical non-negative predictions for metrics
    models = [k for k in oof.keys() if not k.endswith("_std")]
    oof_df = d[["patient", "fold", "min_dist_mm", "rx_gy", "co_dmean_gy", "exceed_4gy", "tv_vol_cc", "t2_family"]].copy()
    for m in models:
        oof[m] = np.maximum(0.0, oof[m])
        oof_df[f"pred_{m}"] = oof[m]
    oof_df["std_M2c_GPR"] = oof["M2c_GPR_Geom_std"]
    oof_df["std_M5b_GPR"] = oof["M5b_Hybrid_Falloff_GPR_std"]
    for ck, cv in conf_cols.items():
        oof_df[ck] = cv
    oof_df.to_csv(os.path.join(AUDIT_DIR, "feasibility_oof_predictions_142.csv"), index=False)

    # Tertiles for subgroup MAE
    t1, t2 = np.quantile(d["min_dist_mm"].values, [1 / 3, 2 / 3])
    near_m = d["min_dist_mm"].values < t1
    mid_m = (d["min_dist_mm"].values >= t1) & (d["min_dist_mm"].values <= t2)
    far_m = d["min_dist_mm"].values > t2
    y_bin = d["exceed_4gy"].values

    err_m1 = np.abs(oof["M1_Linear_Dist"] - y)
    err_m2a = np.abs(oof["M2a_Ridge_Geom"] - y)

    rows = []
    raw_p_vs_m1 = []
    raw_p_idx = []
    for m in models:
        p = oof[m]
        ae = np.abs(p - y)
        mae = float(ae.mean())
        ci_lo, ci_hi = paired_bootstrap_ci(ae)
        rmse = float(root_mean_squared_error(y, p))
        medae = float(median_absolute_error(y, p))
        r2 = float(r2_score(y, p))
        bias = float((p - y).mean())
        pr = float(pearsonr(y, p).statistic) if np.std(p) > 1e-8 else 0.0
        sr = float(spearmanr(y, p).statistic) if np.std(p) > 1e-8 else 0.0
        auroc = float(roc_auc_score(y_bin, p)) if np.std(p) > 1e-8 else 0.5
        auprc = float(average_precision_score(y_bin, p)) if np.std(p) > 1e-8 else float(y_bin.mean())
        # Binary rule: predict > 4.0 Gy directly from predicted mean dose
        pred_4 = (p > 4.0).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_bin, pred_4).ravel()
        sens_4 = float(tp / max(tp + fn, 1))
        spec_4 = float(tn / max(tn + fp, 1))
        prec_4 = float(tp / max(tp + fp, 1)) if (tp + fp) > 0 else np.nan

        if m != "M1_Linear_Dist":
            d_lo, d_hi = paired_bootstrap_ci(ae, err_m1)
            wp = float(wilcoxon(ae, err_m1).pvalue)
            dz, dp = delong_roc_test(y_bin, p, oof["M1_Linear_Dist"])
            raw_p_vs_m1.append(wp)
            raw_p_idx.append(len(rows))
        else:
            d_lo = d_hi = wp = dp = np.nan

        rows.append({
            "model": m,
            "mae_gy": round(mae, 4),
            "mae_ci95": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            "rmse_gy": round(rmse, 4),
            "medae_gy": round(medae, 4),
            "r2": round(r2, 4),
            "bias_gy": round(bias, 4),
            "pearson_r": round(pr, 4),
            "spearman_rho": round(sr, 4),
            "mae_near_gy": round(float(ae[near_m].mean()), 4),
            "mae_mid_gy": round(float(ae[mid_m].mean()), 4),
            "mae_far_gy": round(float(ae[far_m].mean()), 4),
            "auroc_gt4gy": round(auroc, 4),
            "auprc_gt4gy": round(auprc, 4),
            "sens_at_4gy": round(sens_4, 4),
            "spec_at_4gy": round(spec_4, 4),
            "prec_at_4gy": round(prec_4, 4) if not np.isnan(prec_4) else np.nan,
            "delta_mae_vs_M1": round(float((ae - err_m1).mean()), 4) if m != "M1_Linear_Dist" else 0.0,
            "delta_ci95_vs_M1": f"[{d_lo:+.3f}, {d_hi:+.3f}]" if m != "M1_Linear_Dist" else "ref",
            "wilcoxon_p_vs_M1": wp,
            "delong_p_vs_M1": dp,
        })

    adj_p = holm_bonferroni(raw_p_vs_m1)
    for r_i, ap in zip(raw_p_idx, adj_p):
        rows[r_i]["holm_p_vs_M1"] = float(ap)

    df_comp = pd.DataFrame(rows)
    df_comp.to_csv(os.path.join(AUDIT_DIR, "feasibility_model_comparison_142.csv"), index=False)
    print("\n=== Empirical 5-Fold CV Feasibility Comparison (n = 142 OOF) ===")
    print(df_comp[["model", "mae_gy", "mae_ci95", "rmse_gy", "r2", "spearman_rho", "auroc_gt4gy", "mae_near_gy", "mae_far_gy", "holm_p_vs_M1"]].to_string(index=False))

    # MRI vs Geom paired comparison
    ae_m6r = np.abs(oof["M6_Ridge_Geom_MRI"] - y)
    ae_m2r = np.abs(oof["M2a_Ridge_Geom"] - y)
    p_mri_ridge = float(wilcoxon(ae_m6r, ae_m2r).pvalue)
    ci_mri_ridge = paired_bootstrap_ci(ae_m6r, ae_m2r)

    # Uncertainty Calibration Summary (nominal 90% = alpha 0.10)
    unc_summary = []
    # 1. GPR analytic Gaussian
    mu_g, sd_g = oof["M2c_GPR_Geom"], oof["M2c_GPR_Geom_std"]
    unc_summary.append({
        "method": "GPR Analytic 2-sided 90%",
        "coverage": round(float(((y >= mu_g - 1.6449 * sd_g) & (y <= mu_g + 1.6449 * sd_g)).mean()), 4),
        "upper_bound_coverage": round(float((y <= mu_g + 1.6449 * sd_g).mean()), 4),
        "mean_width_or_margin_gy": round(float((2 * 1.6449 * sd_g).mean()), 4),
        "near_cov": round(float(((y[near_m] >= mu_g[near_m] - 1.6449 * sd_g[near_m]) & (y[near_m] <= mu_g[near_m] + 1.6449 * sd_g[near_m])).mean()), 4),
        "far_cov": round(float(((y[far_m] >= mu_g[far_m] - 1.6449 * sd_g[far_m]) & (y[far_m] <= mu_g[far_m] + 1.6449 * sd_g[far_m])).mean()), 4),
    })
    unc_summary.append({
        "method": "GPR Analytic 1-sided Upper 90%",
        "coverage": round(float((y <= mu_g + 1.2816 * sd_g).mean()), 4),
        "upper_bound_coverage": round(float((y <= mu_g + 1.2816 * sd_g).mean()), 4),
        "mean_width_or_margin_gy": round(float((1.2816 * sd_g).mean()), 4),
        "near_cov": round(float((y[near_m] <= mu_g[near_m] + 1.2816 * sd_g[near_m]).mean()), 4),
        "far_cov": round(float((y[far_m] <= mu_g[far_m] + 1.2816 * sd_g[far_m]).mean()), 4),
    })
    for prefix, label in [("M2a_Ridge", "Cross-Conformal Ridge"), ("M2c_GPR", "Cross-Conformal GPR"), ("M5_Hybrid_Ridge", "Cross-Conformal Hybrid")]:
        lo2, hi2, hi1 = oof_df[f"{prefix}_lo_2s"].values, oof_df[f"{prefix}_hi_2s"].values, oof_df[f"{prefix}_hi_1s"].values
        q2, q1 = oof_df[f"{prefix}_q_2s"].values, oof_df[f"{prefix}_q_1s"].values
        unc_summary.append({
            "method": f"{label} 2-sided 90%",
            "coverage": round(float(((y >= lo2) & (y <= hi2)).mean()), 4),
            "upper_bound_coverage": round(float((y <= hi2).mean()), 4),
            "mean_width_or_margin_gy": round(float((hi2 - lo2).mean()), 4),
            "near_cov": round(float(((y[near_m] >= lo2[near_m]) & (y[near_m] <= hi2[near_m])).mean()), 4),
            "far_cov": round(float(((y[far_m] >= lo2[far_m]) & (y[far_m] <= hi2[far_m])).mean()), 4),
        })
        unc_summary.append({
            "method": f"{label} 1-sided Upper 90%",
            "coverage": round(float((y <= hi1).mean()), 4),
            "upper_bound_coverage": round(float((y <= hi1).mean()), 4),
            "mean_width_or_margin_gy": round(float(q1.mean()), 4),
            "near_cov": round(float((y[near_m] <= hi1[near_m]).mean()), 4),
            "far_cov": round(float((y[far_m] <= hi1[far_m]).mean()), 4),
        })

    df_unc = pd.DataFrame(unc_summary)
    print("\n=== Uncertainty & Prediction-Interval Calibration (n = 142 OOF) ===")
    print(df_unc.to_string(index=False))

    # Feature correlations with y
    corr_cols = [c for c in f_mri if c != "rx_gy"] + ["rx_gy", "centroid_dist_mm", "dth_p50_mm", "tv_vol_cc", "inv_ovh_5mm"]
    corr_rows = []
    for c in sorted(set(corr_cols)):
        sp_r = spearmanr(d[c], y)
        pe_r = pearsonr(d[c], y)
        corr_rows.append({"feature": c, "spearman_rho": round(float(sp_r.statistic), 4), "spearman_p": float(sp_r.pvalue), "pearson_r": round(float(pe_r.statistic), 4)})
    df_corr = pd.DataFrame(corr_rows).sort_values("spearman_rho", key=abs, ascending=False)
    df_corr.to_csv(os.path.join(AUDIT_DIR, "feature_target_correlations_142.csv"), index=False)

    # Save master JSON
    mean_coef = np.mean(ridge_coefs, axis=0)
    res_json = {
        "tertile_cutoffs_mm": [round(float(t1), 4), round(float(t2), 4)],
        "falloff_params_per_fold": falloff_params_folds,
        "ridge_mean_std_coefs": {f: round(float(c), 4) for f, c in zip(f_geom, mean_coef)},
        "mri_ablation_ridge_mae_diff_gy": round(float((ae_m6r - ae_m2r).mean()), 4),
        "mri_ablation_ridge_ci95": [round(ci_mri_ridge[0], 4), round(ci_mri_ridge[1], 4)],
        "mri_ablation_ridge_wilcoxon_p": p_mri_ridge,
        "uncertainty_calibration": unc_summary,
        "top_correlations": corr_rows,
    }
    with open(os.path.join(AUDIT_DIR, "feasibility_results_20261215.json"), "w") as fh:
        json.dump(res_json, fh, indent=2)

    # ---------------- Generate Empirical Figures ----------------
    generate_figures(d, df_comp, oof_df, df_unc, mean_coef, f_geom, t1, t2)


def generate_figures(d, df_comp, oof_df, df_unc, mean_coef, f_geom, t1, t2):
    y = d["co_dmean_gy"].values

    # Fig 1: Actual Dataset Target & Clinical Covariates (4 panels)
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)
    ax = axes[0, 0]
    ax.hist(y, bins=np.linspace(0, 7.5, 25), color="#2b5c8f", edgecolor="white", alpha=0.88)
    ax.axvline(4.0, color="#c44e52", ls="--", lw=1.8, label=f"4.0 Gy reference ({(y > 4.0).sum()}/142 = {(y > 4.0).mean()*100:.1f}%)")
    ax.axvline(np.median(y), color="#e69f00", ls="-", lw=1.8, label=f"Median = {np.median(y):.2f} Gy")
    ax.set_xlabel("Reference Cochlea Mean Dose (Gy)")
    ax.set_ylabel("Patients")
    ax.set_title(f"A. Cochlea Mean Dose Distribution (n = 142, skew = {pd.Series(y).skew():.2f})")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    rx_counts = d["rx_gy"].value_counts().sort_index()
    ax.bar([f"{k:.0f} Gy" for k in rx_counts.index], rx_counts.values, color="#4c72b0", alpha=0.85)
    for idx_b, v in enumerate(rx_counts.values):
        ax.text(idx_b, v + 2, str(v), ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Prescription Margin Dose (Rx)")
    ax.set_ylabel("Patients")
    ax.set_title("B. Prescription Dose Distribution (142 Clean Cases)")

    ax = axes[1, 0]
    sns.boxplot(data=d, x="t2_family", y="co_dmean_gy", hue="t2_family", palette={"CISS": "#55a868", "TSE": "#dd8452"}, legend=False, ax=ax)
    ax.axhline(4.0, color="#c44e52", ls="--", lw=1.2)
    ax.set_xlabel("T2 MRI Acquisition Protocol")
    ax.set_ylabel("Cochlea Mean Dose (Gy)")
    ax.set_title("C. Cochlea Mean Dose by T2 Protocol (CISS n=124 vs TSE n=18)")

    ax = axes[1, 1]
    sc = ax.scatter(d["tv_vol_cc"], y, c=d["min_dist_mm"], cmap="viridis_r", s=36, alpha=0.85, edgecolors="k", lw=0.3)
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("Min TV-Cochlea Gap (mm)")
    ax.set_xscale("log")
    ax.axhline(4.0, color="#c44e52", ls="--", lw=1.2)
    ax.set_xlabel("Tumor Volume (cm³, log scale)")
    ax.set_ylabel("Cochlea Mean Dose (Gy)")
    ax.set_title("D. Cochlea Dose vs. Tumor Volume Colored by Proximity")
    fig.savefig(os.path.join(FIG_DIR, "cochlear_fig01_dataset_distributions.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 2: Actual Distance vs Dose Scatter + B1 Falloff Predictions & Resampling Sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0), constrained_layout=True)
    ax = axes[0]
    sc = ax.scatter(d["min_dist_mm"], y, c=d["ovh_3mm"] * 100.0, cmap="plasma", s=40, alpha=0.88, edgecolors="k", lw=0.3, label="Observed Cochlea Dmean")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("OVH within 3 mm (%)")
    # Overlay actual B1 OOF predictions binned smooth trend vs min_dist_mm (same x-axis!)
    ord_d = np.argsort(d["min_dist_mm"].values)
    b1_pred = oof_df["pred_B1_Falloff_Curve"].values
    # Rolling median smooth over 11 sorted points for clean visualization of actual B1 OOF trend
    b1_smooth = pd.Series(b1_pred[ord_d]).rolling(11, center=True, min_periods=1).median().values
    ax.plot(d["min_dist_mm"].values[ord_d], b1_smooth, color="black", lw=2.3, label="B1 Falloff Prior (5-fold OOF trend)")
    ax.axhline(4.0, color="#c44e52", ls="--", lw=1.3, label="4.0 Gy reference")
    ax.axvline(t1, color="gray", ls=":", lw=1.1)
    ax.axvline(t2, color="gray", ls=":", lw=1.1, label=f"Tertiles ({t1:.2f}, {t2:.2f} mm)")
    ax.set_xlabel("Minimum Tumor–Cochlea Surface Distance (mm)")
    ax.set_ylabel("Cochlea Mean Dose (Gy)")
    ax.set_ylim(0, 7.6)
    ax.set_title("A. Proximity–Dose Nonlinearity & OVH Scatter")
    ax.legend(fontsize=7.8, loc="upper right")

    ax = axes[1]
    targ_df = pd.read_csv(os.path.join(AUDIT_DIR, "target_resampling_audit_142.csv"))
    diffs = pd.DataFrame({
        "T2 native\n(0.47 mm)": targ_df["diff_t2_minus_t1"],
        "Sub-voxel\n(0.25 mm)": targ_df["diff_sub_minus_t1"],
        "Direct 1mm\nRTDOSE": targ_df["diff_native_minus_t1"],
        "96³ Crop\nLin>=0.5": targ_df["diff_crop96lin_minus_t1"],
        "96³ Crop\nNN 1mm": targ_df["diff_crop96nn_minus_t1"],
    })
    sns.boxplot(data=diffs, ax=ax, color="#74a57f", showfliers=True, fliersize=3)
    ax.tick_params(axis="x", labelsize=8.3)
    ax.axhline(0.0, color="black", ls="--", lw=1.1)
    ax.set_ylabel("Mean Dose Deviation vs. T1-Grid Reference (Gy)")
    ax.set_title("B. Target Label Sensitivity to Cochlea Resampling (n = 142)")
    fig.savefig(os.path.join(FIG_DIR, "cochlear_fig02_distance_dose_and_resampling.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 3: Actual Geometric & MRI Feature Correlation Matrix
    corr_cols = [
        "co_dmean_gy", "co_dmax_gy", "min_dist_mm", "centroid_dist_mm", "dth_mean_mm",
        "ovh_1mm", "ovh_3mm", "ovh_5mm", "ovh_auc_10mm", "tv_vol_cc", "cochlea_vol_cc",
        "tv_elongation", "tv_extent_toward_coch_mm", "inv_ovh_5mm", "rx_gy", "t1_tv_zmean", "t2_co_zmean",
    ]
    short_names = [
        "Coch Dmean", "Coch Dmax", "Min Dist", "Cent Dist", "DTH Mean",
        "OVH 1mm", "OVH 3mm", "OVH 5mm", "OVH AUC10", "TV Vol", "Coch Vol",
        "Elongation", "Extent->Coch", "Inv OVH5", "Rx", "T1 TV Z", "T2 Coch Z",
    ]
    cmat = d[corr_cols].corr(method="spearman")
    cmat.index = short_names
    cmat.columns = short_names
    fig, ax = plt.subplots(figsize=(10.6, 8.8), constrained_layout=True)
    sns.heatmap(cmat, annot=True, fmt=".2f", cmap="RdBu_r", center=0.0, vmin=-1.0, vmax=1.0, annot_kws={"size": 7.5}, ax=ax)
    ax.set_title("Spearman Correlation Matrix: Targets, Geometry, OVH, Directional & MRI Summaries (n = 142)")
    fig.savefig(os.path.join(FIG_DIR, "cochlear_fig03_correlation_matrix.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 4: Empirical 5-Fold CV Baseline Comparison (MAE + 95% CI & Subgroup Tertiles)
    order_models = [
        "B0_Median", "M1_Linear_Dist", "B1_Falloff_Curve",
        "M2a_Ridge_Geom", "M2a_ElasticNet_Geom", "M2a_Ridge_NormRx",
        "M2b_SVR_Geom", "M2b_LightGBM_Geom", "M2c_GPR_Geom",
        "M5_Hybrid_Falloff_Ridge", "M5b_Hybrid_Falloff_GPR",
        "M6_Ridge_Geom_MRI", "M6b_GPR_Geom_MRI",
    ]
    sub = df_comp.set_index("model").loc[order_models].reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), constrained_layout=True)
    ax = axes[0]
    y_pos = np.arange(len(sub))
    ax.barh(y_pos, sub["mae_gy"], color=["#7f7f7f" if m.startswith("B") else ("#e69f00" if m.startswith("M6") else ("#2ca02c" if m.startswith("M5") else "#2b5c8f")) for m in sub["model"]], alpha=0.88)
    for i, r in sub.iterrows():
        ax.text(r["mae_gy"] + 0.015, i, f"{r['mae_gy']:.3f} Gy (R²={r['r2']:.2f}, AUC={r['auroc_gt4gy']:.2f})", va="center", fontsize=7.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["model"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.38)
    ax.set_xlabel("5-Fold OOF Mean Absolute Error (Gy, lower is better)")
    ax.set_title("A. Empirical 5-Fold CV Baseline Ladder (n = 142)")

    ax = axes[1]
    key_m = ["M1_Linear_Dist", "B1_Falloff_Curve", "M2a_Ridge_Geom", "M2c_GPR_Geom", "M5_Hybrid_Falloff_Ridge", "M6_Ridge_Geom_MRI"]
    sub2 = df_comp.set_index("model").loc[key_m]
    x = np.arange(len(key_m))
    w = 0.25
    ax.bar(x - w, sub2["mae_near_gy"], width=w, color="#c44e52", label=f"Near (<{t1:.2f} mm)")
    ax.bar(x, sub2["mae_mid_gy"], width=w, color="#e69f00", label=f"Mid ({t1:.2f}-{t2:.2f} mm)")
    ax.bar(x + w, sub2["mae_far_gy"], width=w, color="#4c72b0", label=f"Far (>{t2:.2f} mm)")
    ax.set_xticks(x)
    ax.set_xticklabels([k.replace("_", "\n") for k in key_m], fontsize=7.8)
    ax.set_ylabel("Subgroup MAE (Gy)")
    ax.set_title("B. Error Breakdown by Tumour–Cochlea Distance Tertile")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG_DIR, "cochlear_fig04_baseline_comparison.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 5: Feature Importance (Ridge std coefs) & Predicted vs Observed + Calibration
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), constrained_layout=True)
    ax = axes[0]
    coef_df = pd.DataFrame({"feature": f_geom, "coef": mean_coef}).sort_values("coef", key=abs, ascending=True)
    cols_c = ["#c44e52" if v > 0 else "#2b5c8f" for v in coef_df["coef"]]
    ax.barh(coef_df["feature"], coef_df["coef"], color=cols_c, alpha=0.88)
    ax.axvline(0.0, color="black", lw=1.0)
    ax.set_xlabel("Mean Standardized Ridge Coefficient (Gy per 1 SD)")
    ax.set_title("A. Standardized Geometric Effects\n(M2a Ridge, 5-Fold Mean)")

    ax = axes[1]
    best_p = oof_df["pred_M2c_GPR_Geom"].values
    hi_1s = oof_df["M2c_GPR_hi_1s"].values
    order = np.argsort(best_p)
    x_i = np.arange(len(y))
    ax.fill_between(x_i, 0, hi_1s[order], color="#4c72b0", alpha=0.18, label="90% 1-sided Conformal Upper Bound")
    ax.plot(x_i, best_p[order], color="#2b5c8f", lw=1.8, label="GPR Predicted Mean Dose")
    exceed = y[order] > hi_1s[order]
    ax.scatter(x_i[~exceed], y[order][~exceed], s=18, color="#55a868", alpha=0.8, label=f"Observed <= Upper Bound ({(~exceed).sum()}/142)")
    ax.scatter(x_i[exceed], y[order][exceed], s=28, color="#c44e52", marker="^", label=f"Flagged > Upper Bound ({exceed.sum()}/142 = {exceed.mean()*100:.1f}%)")
    ax.axhline(4.0, color="gray", ls="--", lw=1.1, label="4.0 Gy fixed threshold")
    ax.set_xlabel("Patients Sorted by Predicted Cochlear Mean Dose (0..141)")
    ax.set_ylabel("Cochlea Mean Dose (Gy)")
    ax.set_title("B. One-Sided 90% Upper Reference Bound\n(OOF GPR + Inner Cross-Conformal)")
    ax.legend(fontsize=7.5, loc="upper left")
    fig.savefig(os.path.join(FIG_DIR, "cochlear_fig05_interpretability_and_intervals.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 6: Bland-Altman & Calibration Scatter (M1 Distance vs Best M2c GPR vs M6 +MRI)
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), constrained_layout=True)
    ax = axes[0]
    for m, lbl, col in [("M1_Linear_Dist", "M1 Linear Dist", "#7f7f7f"), ("M2c_GPR_Geom", "M2c GPR Geom", "#2b5c8f"), ("M6_Ridge_Geom_MRI", "M6 Ridge+MRI", "#e69f00")]:
        pr = oof_df[f"pred_{m}"].values
        ax.scatter(pr, y, s=22, alpha=0.55, color=col, label=f"{lbl} (MAE={mean_absolute_error(y, pr):.3f})")
    ax.plot([0, 7.5], [0, 7.5], "k--", lw=1.3, label="Identity (y = pred)")
    ax.axhline(4.0, color="#c44e52", ls=":", lw=1.1)
    ax.axvline(4.0, color="#c44e52", ls=":", lw=1.1)
    ax.set_xlabel("Out-of-Fold Predicted Cochlea Mean Dose (Gy)")
    ax.set_ylabel("Reference Cochlea Mean Dose (Gy)")
    ax.set_title("A. Predicted vs. Reference Cochlea Mean Dose")
    ax.legend(fontsize=8)

    ax = axes[1]
    pr_g = oof_df["pred_M2c_GPR_Geom"].values
    mean_ba = 0.5 * (pr_g + y)
    diff_ba = pr_g - y
    md, sd = float(diff_ba.mean()), float(diff_ba.std())
    ax.scatter(mean_ba, diff_ba, c=d["min_dist_mm"], cmap="viridis_r", s=34, alpha=0.85, edgecolors="k", lw=0.3)
    ax.axhline(md, color="black", lw=1.5, label=f"Mean bias = {md:+.3f} Gy")
    ax.axhline(md + 1.96 * sd, color="#c44e52", ls="--", lw=1.3, label=f"95% LoA = [{md-1.96*sd:+.2f}, {md+1.96*sd:+.2f}] Gy")
    ax.axhline(md - 1.96 * sd, color="#c44e52", ls="--", lw=1.3)
    ax.set_xlabel("Mean of Predicted & Reference Dose (Gy)")
    ax.set_ylabel("Predicted − Reference Dose (Gy)")
    ax.set_title("B. Bland-Altman Plot (M2c GPR Geometry)")
    ax.legend(fontsize=8)
    fig.savefig(os.path.join(FIG_DIR, "cochlear_fig06_calibration_and_bland_altman.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Fig 7: Empirical OVH Curves Across Proximity Tertiles & Dose Exceedance Profile
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9), constrained_layout=True)
    r_grid = np.array([0, 1, 2, 3, 4, 5, 7, 10], float)
    ovh_cols = ["ovh_1mm", "ovh_2mm", "ovh_3mm", "ovh_4mm", "ovh_5mm", "ovh_7mm", "ovh_10mm"]
    near_m = d["min_dist_mm"].values < t1
    mid_m = (d["min_dist_mm"].values >= t1) & (d["min_dist_mm"].values <= t2)
    far_m = d["min_dist_mm"].values > t2
    ax = axes[0]
    for grp_m, col, lbl in [
        (near_m, "#c44e52", f"Near (<{t1:.2f} mm, n={near_m.sum()})"),
        (mid_m, "#e69f00", f"Mid ({t1:.2f}-{t2:.2f} mm, n={mid_m.sum()})"),
        (far_m, "#4c72b0", f"Far (>{t2:.2f} mm, n={far_m.sum()})"),
    ]:
        mat = np.hstack([np.zeros((grp_m.sum(), 1)), d.loc[grp_m, ovh_cols].values * 100.0])
        med = np.median(mat, axis=0)
        q25 = np.percentile(mat, 25, axis=0)
        q75 = np.percentile(mat, 75, axis=0)
        ax.plot(r_grid, med, marker="o", ms=4, lw=2.2, color=col, label=lbl)
        ax.fill_between(r_grid, q25, q75, color=col, alpha=0.16)
    ax.set_xlabel("Distance Expansion Radius r from Tumour Surface (mm)")
    ax.set_ylabel("Cochlea Volume Within r mm (%)")
    ax.set_title("A. Empirical Cochlea OVH Curves by Proximity Tertile (Median & IQR)")
    ax.set_xlim(0, 10)
    ax.set_ylim(-2, 104)
    ax.legend(fontsize=8)

    ax = axes[1]
    from sklearn.metrics import roc_curve
    for m, lbl, col in [
        ("M1_Linear_Dist", "M1 Dist+Rx", "#7f7f7f"),
        ("B1_Falloff_Curve", "B1 Falloff Prior", "#55a868"),
        ("M2a_Ridge_Geom", "M2a Ridge Geom", "#2b5c8f"),
        ("M2c_GPR_Geom", "M2c GPR Geom", "#c44e52"),
    ]:
        pr = oof_df[f"pred_{m}"].values
        fpr, tpr, _ = roc_curve(d["exceed_4gy"].values, pr)
        auc_v = roc_auc_score(d["exceed_4gy"].values, pr)
        ax.plot(fpr, tpr, lw=2.0, color=col, label=f"{lbl} (AUROC = {auc_v:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0)
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("B. ROC Curve for Flagging Observed Cochlea Dmean > 4 Gy (26/142 Positive)")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(os.path.join(FIG_DIR, "cochlear_fig07_ovh_and_roc.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Generated all 7 empirical figures cleanly.")


if __name__ == "__main__":
    df_in = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    run_cv(df_in)
