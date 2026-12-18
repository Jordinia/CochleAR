#!/usr/bin/env python3
"""Gate C: Independent Reproduction of Frozen Geometry Baselines,
Solver Convergence Diagnostics, Shuffled-Row Invariance, Full-Precision Parameter Export,
Pure-NumPy/SciPy Reconstruction Verification, Leak-Free Hybrid Cross-Fitting, and Nested Selector Audit.

Reproduces all core geometry baselines strictly from datasets/patient_feature_inventory_142.csv
with zero shared imports from legacy scripts, preserves historical predictions identically
(`30/30` < 1e-12 Gy), exports full-precision parameters and standalone reconstruction checks,
logs Elastic Net / least_squares / GPR diagnostics, and adds strict-tolerance and leak-free
cross-fit hybrid sensitivities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from lightgbm import LGBMRegressor
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

DEFAULT_BASE = Path(__file__).resolve().parents[1]

CANONICAL_FROZEN_SHA256 = {
    "datasets/patient_feature_inventory_142.csv": "e5887d4b85564409feb1678fe6d1345559fe2ca402c6950d496c92c2f1c06ee9",
    "evaluation/classical_v2_oof_142.csv": "db0e45d8aafa16c88c985c29f257b5db5582e08677c2dc5fc11e563019cd0494",
    "evaluation/phase2/phase2_master_oof_142.csv": "6710320e433584dddf3ca1b56cdf35957a738f13ffdb11a7a22966883cc60a2f",
}

F_DIST = ["min_dist_mm", "rx_gy"]
F_GEOM = [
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
DTH_FALLOFF_COLS = ["dth_p10_mm", "dth_p25_mm", "dth_p50_mm", "dth_p75_mm", "dth_p90_mm"]

CUM_GROUPS = [
    ("Cum_1_Rx", ["rx_gy"]),
    ("Cum_2_Rx+MinDist", ["rx_gy", "min_dist_mm", "log_min_dist_mm"]),
    ("Cum_3_Rx+MinDist+DTH", ["rx_gy", "min_dist_mm", "log_min_dist_mm", "dth_mean_mm", "dth_p10_mm", "dth_p90_mm", "dth_std_mm"]),
    ("Cum_4_Rx+MinDist+DTH+OVH", ["rx_gy", "min_dist_mm", "log_min_dist_mm", "dth_mean_mm", "dth_p10_mm", "dth_p90_mm", "dth_std_mm", "ovh_1mm", "ovh_2mm", "ovh_3mm", "ovh_5mm", "ovh_auc_10mm"]),
    ("Cum_5_Rx+MinDist+DTH+OVH+Vol", ["rx_gy", "min_dist_mm", "log_min_dist_mm", "dth_mean_mm", "dth_p10_mm", "dth_p90_mm", "dth_std_mm", "ovh_1mm", "ovh_2mm", "ovh_3mm", "ovh_5mm", "ovh_auc_10mm", "log_tv_vol_cc", "cochlea_vol_cc"]),
    ("Cum_6_+Morph", ["rx_gy", "min_dist_mm", "log_min_dist_mm", "dth_mean_mm", "dth_p10_mm", "dth_p90_mm", "dth_std_mm", "ovh_1mm", "ovh_2mm", "ovh_3mm", "ovh_5mm", "ovh_auc_10mm", "log_tv_vol_cc", "cochlea_vol_cc", "tv_elongation"]),
    ("Cum_7_Full19", F_GEOM),
]

ENET_L1_GRID = [0.1, 0.3, 0.5, 0.7, 0.9]
ENET_ALPHA_GRID = np.logspace(-3, 1, 30)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_canonical_inputs(base: Path) -> dict[str, str]:
    actual = {}
    for rel, expected in CANONICAL_FROZEN_SHA256.items():
        fp = base / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Canonical frozen file missing: {fp}")
        got = sha256_file(fp)
        if got != expected:
            raise RuntimeError(
                f"SHA-256 mismatch for frozen file {rel}: expected {expected}, got {got}"
            )
        actual[rel] = got

    manifest_path = base / "evaluation" / "geometry-benchmark-manifest.json"
    if manifest_path.is_file():
        m = json.loads(manifest_path.read_text())
        m_hashes = m.get("canonical_inputs_sha256", m.get("input_hashes_sha256", {}))
        for rel, expected in CANONICAL_FROZEN_SHA256.items():
            if rel in m_hashes and m_hashes[rel] != expected:
                raise RuntimeError(
                    f"Manifest canonical hash mismatch for {rel}: manifest={m_hashes[rel]}, canonical={expected}"
                )
    return actual


def ensure_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "log_min_dist_mm" not in out.columns:
        out["log_min_dist_mm"] = np.log1p(np.maximum(0.0, out["min_dist_mm"]))
    if "log_tv_vol_cc" not in out.columns:
        out["log_tv_vol_cc"] = np.log1p(np.maximum(0.0, out["tv_vol_cc"]))
    return out


def _fit_wang2020_with_x0(d50_tr, rx_tr, y_tr, normalize_rx: bool, x0):
    eps = 0.25
    x_tr = np.maximum(d50_tr, eps)
    target_tr = (y_tr / rx_tr) if normalize_rx else y_tr
    hi_a = 2.0 if normalize_rx else 25.0
    hi_c = 1.0 if normalize_rx else 10.0
    lb = np.array([0.0, -3.0, -2.0], dtype=float)
    ub = np.array([hi_a, -0.05, hi_c], dtype=float)

    def resid(p):
        return p[0] * (x_tr ** p[1]) + p[2] - target_tr

    res = least_squares(resid, x0=x0, bounds=(lb, ub), loss="linear")
    return res, lb, ub


def fit_predict_wang2020(d50_tr, rx_tr, y_tr, d50_te, rx_te, normalize_rx: bool = False):
    x0 = [0.5 if normalize_rx else 6.0, -0.6, 0.05 if normalize_rx else 0.5]
    res, lb, ub = _fit_wang2020_with_x0(d50_tr, rx_tr, y_tr, normalize_rx, x0)
    x_te = np.maximum(d50_te, 0.25)
    pred = res.x[0] * (x_te ** res.x[1]) + res.x[2]
    if normalize_rx:
        pred = pred * rx_te
    return np.maximum(0.0, pred), res.x, res, lb, ub


def _eval_falloff(params, d_q, rx):
    a, k1, b, k2 = params
    d = np.clip(d_q, 0.0, 40.0)
    frac = np.mean(a * np.exp(-k1 * d) + b * np.exp(-k2 * d), axis=1)
    return rx * frac


def _fit_falloff_with_x0(d_q_tr, rx_tr, y_tr, x0):
    lb = np.array([0.0, 0.05, 0.0, 0.001], dtype=float)
    ub = np.array([1.15, 2.0, 0.5, 0.3], dtype=float)

    def resid(p):
        return _eval_falloff(p, d_q_tr, rx_tr) - y_tr

    res = least_squares(resid, x0=x0, bounds=(lb, ub), loss="soft_l1", f_scale=0.5, max_nfev=3000)
    return res, lb, ub


def fit_predict_falloff_prior(d_q_tr, rx_tr, y_tr, d_q_te, rx_te):
    x0 = np.array([0.6, 0.55, 0.25, 0.08], dtype=float)
    res, lb, ub = _fit_falloff_with_x0(d_q_tr, rx_tr, y_tr, x0)
    return (
        _eval_falloff(res.x, d_q_tr, rx_tr),
        np.maximum(0.0, _eval_falloff(res.x, d_q_te, rx_te)),
        res.x,
        res,
        lb,
        ub,
    )


def fit_grid_with_warning_audit(estimator, X_tr, y_tr):
    est = clone(estimator)
    if hasattr(est, "n_jobs"):
        est.set_params(n_jobs=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        fitted = est.fit(X_tr, y_tr)
    n_conv = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))
    return fitted, n_conv


def fit_normrx_gy_scorer_enet(X_tr, rx_tr, y_tr, X_te, rx_te, tol=1e-6, max_iter=50000):
    """Tune normalized-Rx Elastic Net inside 4-fold inner CV scoring directly on Gy MAE."""
    kf = KFold(n_splits=4, shuffle=False)
    splits = list(kf.split(X_tr))
    best_score = float("inf")
    best_params = None
    total_conv_warns = 0
    y_norm = y_tr / rx_tr

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for l1_r in ENET_L1_GRID:
            for alpha in ENET_ALPHA_GRID:
                fold_errs = []
                for itr, iva in splits:
                    scaler = StandardScaler().fit(X_tr[itr])
                    est = ElasticNet(alpha=float(alpha), l1_ratio=float(l1_r), tol=tol, max_iter=max_iter, random_state=42)
                    est.fit(scaler.transform(X_tr[itr]), y_norm[itr])
                    pred_gy_va = est.predict(scaler.transform(X_tr[iva])) * rx_tr[iva]
                    fold_errs.append(np.abs(y_tr[iva] - pred_gy_va).mean())
                sc = float(np.mean(fold_errs))
                if sc < best_score - 1e-12:
                    best_score = sc
                    best_params = (float(l1_r), float(alpha))
        scaler = StandardScaler().fit(X_tr)
        est = ElasticNet(alpha=best_params[1], l1_ratio=best_params[0], tol=tol, max_iter=max_iter, random_state=42)
        est.fit(scaler.transform(X_tr), y_norm)
        total_conv_warns = sum(1 for w in caught if issubclass(w.category, ConvergenceWarning))

    pred_te = np.maximum(0.0, est.predict(scaler.transform(X_te)) * rx_te)
    return pred_te, best_params, best_score, scaler, est, total_conv_warns


def fit_crossfit_hybrid(d_q_tr, rx_tr, y_tr, X_tr, d_q_te, rx_te, X_te, tol=1e-6, max_iter=50000):
    """Leak-free hybrid: inside each 4-fold inner split, refit B3 strictly on inner-train."""
    kf = KFold(n_splits=4, shuffle=False)
    splits = list(kf.split(X_tr))
    inner_cache = []
    for itr, iva in splits:
        p_it_b3, p_iv_b3, _, _, _, _ = fit_predict_falloff_prior(d_q_tr[itr], rx_tr[itr], y_tr[itr], d_q_tr[iva], rx_tr[iva])
        res_it = y_tr[itr] - p_it_b3
        res_iva_true = y_tr[iva] - p_iv_b3
        sc_i = StandardScaler().fit(X_tr[itr])
        inner_cache.append((sc_i.transform(X_tr[itr]), res_it, sc_i.transform(X_tr[iva]), res_iva_true))

    best_sc = float("inf")
    best_params = None
    for l1_r in ENET_L1_GRID:
        for alpha in ENET_ALPHA_GRID:
            errs = []
            for X_it_s, res_it, X_iv_s, res_iv_true in inner_cache:
                est = ElasticNet(alpha=float(alpha), l1_ratio=float(l1_r), tol=tol, max_iter=max_iter, random_state=42)
                est.fit(X_it_s, res_it)
                errs.append(np.abs(res_iv_true - est.predict(X_iv_s)).mean())
            sc = float(np.mean(errs))
            if sc < best_sc - 1e-12:
                best_sc = sc
                best_params = (float(l1_r), float(alpha))

    p_tr_b3, p_te_b3, params_b3, _, _, _ = fit_predict_falloff_prior(d_q_tr, rx_tr, y_tr, d_q_te, rx_te)
    scaler = StandardScaler().fit(X_tr)
    est_f = ElasticNet(alpha=best_params[1], l1_ratio=best_params[0], tol=tol, max_iter=max_iter, random_state=42)
    est_f.fit(scaler.transform(X_tr), y_tr - p_tr_b3)
    pred_te = np.maximum(0.0, p_te_b3 + est_f.predict(scaler.transform(X_te)))

    # Also compute Inner-OOF residual training variant
    inner_oof_b3 = np.full(len(y_tr), np.nan, dtype=float)
    for itr, iva in splits:
        _, p_iv_b3, _, _, _, _ = fit_predict_falloff_prior(d_q_tr[itr], rx_tr[itr], y_tr[itr], d_q_tr[iva], rx_tr[iva])
        inner_oof_b3[iva] = p_iv_b3
    assert np.isfinite(inner_oof_b3).all()
    enet_oof = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(tol=tol, max_iter=max_iter, random_state=42))]),
        {"model__l1_ratio": ENET_L1_GRID, "model__alpha": ENET_ALPHA_GRID},
        cv=4,
        n_jobs=8,
        scoring="neg_mean_absolute_error",
    ).fit(X_tr, y_tr - inner_oof_b3)
    pred_te_inneroof = np.maximum(0.0, p_te_b3 + enet_oof.predict(X_te))
    return pred_te, pred_te_inneroof, best_params, best_sc, params_b3, scaler, est_f


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[orig_i] = running_max
    return adj


def bootstrap_mae_ci(y_true, y_pred, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    err = np.abs(y_true - y_pred)
    n = len(err)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = err[idx].mean()
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def pure_predict_fold_from_json(spec: dict, df_te: pd.DataFrame) -> np.ndarray:
    """Standalone pure-NumPy/SciPy reconstruction with zero scikit-learn predict() calls."""
    kind = spec["kind"]
    if kind == "constant":
        return np.full(len(df_te), float(spec["median_gy"]), dtype=float)
    if kind == "linear":
        X = df_te[spec["feature_names"]].to_numpy(dtype=float)
        raw = X @ np.asarray(spec["coef"], dtype=float) + float(spec["intercept"])
        return np.maximum(0.0, raw)
    if kind == "wang2020":
        x = np.maximum(df_te["dth_p50_mm"].to_numpy(dtype=float), float(spec["eps"]))
        raw = float(spec["a"]) * (x ** float(spec["b"])) + float(spec["c"])
        if spec["normalize_rx"]:
            raw = raw * df_te["rx_gy"].to_numpy(dtype=float)
        return np.maximum(0.0, raw)
    if kind == "falloff":
        d = np.clip(df_te[spec["feature_names"]].to_numpy(dtype=float), 0.0, 40.0)
        rx = df_te["rx_gy"].to_numpy(dtype=float)
        frac = np.mean(
            float(spec["a"]) * np.exp(-float(spec["k1"]) * d)
            + float(spec["b"]) * np.exp(-float(spec["k2"]) * d),
            axis=1,
        )
        return np.maximum(0.0, rx * frac)
    if kind == "scaled_linear":
        X = df_te[spec["feature_names"]].to_numpy(dtype=float)
        Xs = (X - np.asarray(spec["scaler_mean"], dtype=float)) / np.asarray(spec["scaler_scale"], dtype=float)
        raw = Xs @ np.asarray(spec["coef"], dtype=float) + float(spec["intercept"])
        if spec.get("multiply_by_rx", False):
            raw = raw * df_te["rx_gy"].to_numpy(dtype=float)
        return np.maximum(0.0, raw)
    if kind == "gpr":
        X = df_te[spec["feature_names"]].to_numpy(dtype=float)
        Xs = (X - np.asarray(spec["scaler_mean"], dtype=float)) / np.asarray(spec["scaler_scale"], dtype=float)
        X_tr_s = np.asarray(spec["X_train_scaled"], dtype=float)
        ls = float(spec["length_scale"])
        dists = cdist(Xs / ls, X_tr_s / ls, metric="euclidean")
        arg = np.sqrt(3.0) * dists
        K_trans = float(spec["constant_value"]) * (1.0 + arg) * np.exp(-arg)
        alpha = np.asarray(spec["alpha_"], dtype=float)
        mu = float(spec["y_train_std"]) * (K_trans @ alpha) + float(spec["y_train_mean"])
        return np.maximum(0.0, mu)
    if kind == "hybrid_falloff_linear":
        p_b3 = pure_predict_fold_from_json(spec["falloff"], df_te)
        X = df_te[spec["feature_names"]].to_numpy(dtype=float)
        Xs = (X - np.asarray(spec["scaler_mean"], dtype=float)) / np.asarray(spec["scaler_scale"], dtype=float)
        res_pred = Xs @ np.asarray(spec["coef"], dtype=float) + float(spec["intercept"])
        return np.maximum(0.0, p_b3 + res_pred)
    raise ValueError(f"Unknown spec kind: {kind}")


def verify_standalone_reconstruction(full_params: dict, df: pd.DataFrame, oof: dict[str, np.ndarray]) -> dict[str, float]:
    folds = df["fold"].to_numpy(dtype=int)
    diffs = {}
    for m, fold_map in full_params.items():
        recon = np.full(len(df), np.nan, dtype=float)
        for f_str, spec in fold_map.items():
            f = int(f_str)
            te = folds == f
            recon[te] = pure_predict_fold_from_json(spec, df.loc[te])
        assert np.isfinite(recon).all(), f"Non-finite reconstruction for {m}"
        dmax = float(np.max(np.abs(recon - oof[m])))
        if dmax >= 1e-10:
            raise AssertionError(f"Standalone JSON reconstruction mismatch for {m}: max_diff={dmax}")
        diffs[m] = dmax
    return diffs


def run_core_cv(df_in: pd.DataFrame):
    """Canonical-sort, NaN-init CV fit returning core predictions for shuffled-row test."""
    df = ensure_engineered_features(df_in).sort_values("patient").reset_index(drop=True)
    y = df["co_dmean_gy"].to_numpy(dtype=float)
    rx = df["rx_gy"].to_numpy(dtype=float)
    d50 = df["dth_p50_mm"].to_numpy(dtype=float)
    d_q = df[DTH_FALLOFF_COLS].to_numpy(dtype=float)
    X_dist_only = df[["min_dist_mm"]].to_numpy(dtype=float)
    X_dist_rx = df[F_DIST].to_numpy(dtype=float)
    X_geom = df[F_GEOM].to_numpy(dtype=float)
    folds = df["fold"].to_numpy(dtype=int)

    ridge_pipe = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
        {"model__alpha": np.logspace(-2, 3, 40)},
        cv=4, n_jobs=8, scoring="neg_mean_absolute_error",
    )
    enet_pipe = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(max_iter=10000, random_state=42))]),
        {"model__l1_ratio": ENET_L1_GRID, "model__alpha": ENET_ALPHA_GRID},
        cv=4, n_jobs=8, scoring="neg_mean_absolute_error",
    )
    gpr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, (0.1, 20.0)) * Matern(1.0, (0.1, 50.0), nu=1.5) + WhiteKernel(0.3, (1e-3, 5.0)),
            n_restarts_optimizer=5, normalize_y=True, random_state=42,
        )),
    ])
    names = [
        "B0_Median", "B1a_Linear_DistOnly", "B1_Linear_Dist_Rx",
        "B2_Wang2020_OVH50", "B2b_Wang2020_OVH50_NormRx", "B3_Falloff_Curve",
        "G1_Ridge_Geom", "G2_ElasticNet_Geom", "G2b_ElasticNet_NormRx",
        "G3_GPR_Geom", "H_Hybrid_Falloff_ElasticNet", "H_Hybrid_Falloff_ElasticNet_CrossFit",
    ]
    out = {m: np.full(len(df), np.nan, dtype=float) for m in names}
    for f in sorted(np.unique(folds)):
        te = folds == f
        tr = ~te
        out["B0_Median"][te] = float(np.median(y[tr]))
        out["B1a_Linear_DistOnly"][te] = np.maximum(0.0, LinearRegression().fit(X_dist_only[tr], y[tr]).predict(X_dist_only[te]))
        out["B1_Linear_Dist_Rx"][te] = np.maximum(0.0, LinearRegression().fit(X_dist_rx[tr], y[tr]).predict(X_dist_rx[te]))
        out["B2_Wang2020_OVH50"][te] = fit_predict_wang2020(d50[tr], rx[tr], y[tr], d50[te], rx[te], False)[0]
        out["B2b_Wang2020_OVH50_NormRx"][te] = fit_predict_wang2020(d50[tr], rx[tr], y[tr], d50[te], rx[te], True)[0]
        p_tr_b3, p_b3, *_ = fit_predict_falloff_prior(d_q[tr], rx[tr], y[tr], d_q[te], rx[te])
        out["B3_Falloff_Curve"][te] = p_b3
        out["G1_Ridge_Geom"][te] = np.maximum(0.0, clone(ridge_pipe).fit(X_geom[tr], y[tr]).predict(X_geom[te]))
        out["G2_ElasticNet_Geom"][te] = np.maximum(0.0, clone(enet_pipe).fit(X_geom[tr], y[tr]).predict(X_geom[te]))
        out["G2b_ElasticNet_NormRx"][te] = np.maximum(0.0, clone(enet_pipe).fit(X_geom[tr], y[tr] / rx[tr]).predict(X_geom[te]) * rx[te])
        m_g3 = clone(gpr_pipe).fit(X_geom[tr], y[tr])
        out["G3_GPR_Geom"][te] = np.maximum(0.0, m_g3.predict(X_geom[te]))
        m_hyb = clone(enet_pipe).fit(X_geom[tr], y[tr] - p_tr_b3)
        out["H_Hybrid_Falloff_ElasticNet"][te] = np.maximum(0.0, p_b3 + m_hyb.predict(X_geom[te]))
        out["H_Hybrid_Falloff_ElasticNet_CrossFit"][te] = fit_crossfit_hybrid(
            d_q[tr], rx[tr], y[tr], X_geom[tr], d_q[te], rx[te], X_geom[te]
        )[0]
    res_df = df[["patient"]].copy()
    for m in names:
        assert np.isfinite(out[m]).all()
        res_df[m] = out[m]
    return res_df


def run_benchmark(base: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    canon_hashes = verify_canonical_inputs(base)

    inv_path = base / "datasets" / "patient_feature_inventory_142.csv"
    df_raw = pd.read_csv(inv_path)
    df = ensure_engineered_features(df_raw).sort_values("patient").reset_index(drop=True)
    assert len(df) == 142
    assert df["patient"].nunique() == 142
    assert df[F_GEOM + ["co_dmean_gy", "fold"]].isna().sum().sum() == 0
    assert df["fold"].value_counts().sort_index().to_dict() == {0: 29, 1: 29, 2: 28, 3: 28, 4: 28}
    assert df["rx_gy"].value_counts().sort_index().to_dict() == {12.0: 22, 13.0: 120}
    assert int((df["co_dmean_gy"] == 4.0).sum()) == 0

    y = df["co_dmean_gy"].to_numpy(dtype=float)
    rx = df["rx_gy"].to_numpy(dtype=float)
    d_min = df["min_dist_mm"].to_numpy(dtype=float)
    d50 = df["dth_p50_mm"].to_numpy(dtype=float)
    d_q = df[DTH_FALLOFF_COLS].to_numpy(dtype=float)
    X_dist_only = df[["min_dist_mm"]].to_numpy(dtype=float)
    X_dist_rx = df[F_DIST].to_numpy(dtype=float)
    X_geom = df[F_GEOM].to_numpy(dtype=float)
    folds = df["fold"].to_numpy(dtype=int)

    core_models = [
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
    ]
    appendix_models = [
        "G4_SVR_Geom",
        "G5_LightGBM_Geom",
        "G6_HistGBR_Geom",
        "G7_RF_Geom",
        "H_Hybrid_Falloff_ElasticNet",
        "Nested_Cum_Selector_ENet",
    ]
    audit_models = [
        "G2_ElasticNet_Geom_StrictTol",
        "G2b_ElasticNet_NormRx_StrictTol",
        "G2b_ElasticNet_NormRx_GyScorer",
        "H_Hybrid_Falloff_ElasticNet_CrossFit",
        "H_Hybrid_Falloff_ElasticNet_InnerOOFResid",
    ]
    models = core_models + appendix_models + audit_models
    oof = {m: np.full(len(df), np.nan, dtype=float) for m in models}
    assigned = {m: np.zeros(len(df), dtype=bool) for m in models}
    gpr_std = np.full(len(df), np.nan, dtype=float)

    fold_param_rows = []
    full_params: dict[str, dict[str, dict]] = {
        m: {} for m in (core_models + ["H_Hybrid_Falloff_ElasticNet", "H_Hybrid_Falloff_ElasticNet_CrossFit", "G2b_ElasticNet_NormRx_GyScorer"])
    }
    diag_rows = []
    nested_rows = []

    ridge_pipe = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", Ridge())]),
        {"model__alpha": np.logspace(-2, 3, 40)},
        cv=4, n_jobs=8, scoring="neg_mean_absolute_error",
    )
    enet_pipe = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(max_iter=10000, random_state=42))]),
        {"model__l1_ratio": ENET_L1_GRID, "model__alpha": ENET_ALPHA_GRID},
        cv=4, n_jobs=8, scoring="neg_mean_absolute_error",
    )
    enet_strict_pipe = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(tol=1e-6, max_iter=50000, random_state=42))]),
        {"model__l1_ratio": ENET_L1_GRID, "model__alpha": ENET_ALPHA_GRID},
        cv=4, n_jobs=8, scoring="neg_mean_absolute_error",
    )
    gpr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, (0.1, 20.0)) * Matern(1.0, (0.1, 50.0), nu=1.5) + WhiteKernel(0.3, (1e-3, 5.0)),
            n_restarts_optimizer=5, normalize_y=True, random_state=42,
        )),
    ])

    for f in sorted(np.unique(folds)):
        te = folds == f
        tr = ~te
        fs = str(int(f))

        def assign(name, vals):
            assert len(vals) == int(te.sum())
            oof[name][te] = vals
            assigned[name][te] = True

        # B0 Median
        med_f = float(np.median(y[tr]))
        assign("B0_Median", np.full(int(te.sum()), med_f, dtype=float))
        fold_param_rows.append({"model": "B0_Median", "fold": int(f), "n_train": int(tr.sum()), "n_test": int(te.sum()), "params_json": json.dumps({"median_gy": med_f})})
        full_params["B0_Median"][fs] = {"kind": "constant", "median_gy": med_f}

        # B1a Linear DistOnly
        m_b1a = LinearRegression().fit(X_dist_only[tr], y[tr])
        assign("B1a_Linear_DistOnly", np.maximum(0.0, m_b1a.predict(X_dist_only[te])))
        fold_param_rows.append({"model": "B1a_Linear_DistOnly", "fold": int(f), "n_train": int(tr.sum()), "n_test": int(te.sum()), "params_json": json.dumps({"intercept": float(m_b1a.intercept_), "coef_min_dist_mm": float(m_b1a.coef_[0])})})
        full_params["B1a_Linear_DistOnly"][fs] = {"kind": "linear", "feature_names": ["min_dist_mm"], "intercept": float(m_b1a.intercept_), "coef": [float(c) for c in m_b1a.coef_]}

        # B1 Linear Dist + Rx
        m_b1 = LinearRegression().fit(X_dist_rx[tr], y[tr])
        assign("B1_Linear_Dist_Rx", np.maximum(0.0, m_b1.predict(X_dist_rx[te])))
        fold_param_rows.append({"model": "B1_Linear_Dist_Rx", "fold": int(f), "n_train": int(tr.sum()), "n_test": int(te.sum()), "params_json": json.dumps({"intercept": float(m_b1.intercept_), "coef_min_dist_mm": float(m_b1.coef_[0]), "coef_rx_gy": float(m_b1.coef_[1])})})
        full_params["B1_Linear_Dist_Rx"][fs] = {"kind": "linear", "feature_names": F_DIST, "intercept": float(m_b1.intercept_), "coef": [float(c) for c in m_b1.coef_]}

        # B2 & B2b Wang 2020 + multi-start check
        p_b2, params_b2, res_b2, lb_b2, ub_b2 = fit_predict_wang2020(d50[tr], rx[tr], y[tr], d50[te], rx[te], normalize_rx=False)
        assign("B2_Wang2020_OVH50", p_b2)
        fold_param_rows.append({"model": "B2_Wang2020_OVH50", "fold": int(f), "n_train": int(tr.sum()), "n_test": int(te.sum()), "params_json": json.dumps({"a": float(params_b2[0]), "b": float(params_b2[1]), "c": float(params_b2[2])})})
        full_params["B2_Wang2020_OVH50"][fs] = {"kind": "wang2020", "eps": 0.25, "normalize_rx": False, "a": float(params_b2[0]), "b": float(params_b2[1]), "c": float(params_b2[2])}

        p_b2b, params_b2b, res_b2b, lb_b2b, ub_b2b = fit_predict_wang2020(d50[tr], rx[tr], y[tr], d50[te], rx[te], normalize_rx=True)
        assign("B2b_Wang2020_OVH50_NormRx", p_b2b)
        fold_param_rows.append({"model": "B2b_Wang2020_OVH50_NormRx", "fold": int(f), "n_train": int(tr.sum()), "n_test": int(te.sum()), "params_json": json.dumps({"a_norm": float(params_b2b[0]), "b": float(params_b2b[1]), "c_norm": float(params_b2b[2])})})
        full_params["B2b_Wang2020_OVH50_NormRx"][fs] = {"kind": "wang2020", "eps": 0.25, "normalize_rx": True, "a": float(params_b2b[0]), "b": float(params_b2b[1]), "c": float(params_b2b[2])}

        # B3 Falloff Curve
        p_tr_b3, p_b3, params_b3, res_b3, lb_b3, ub_b3 = fit_predict_falloff_prior(d_q[tr], rx[tr], y[tr], d_q[te], rx[te])
        assign("B3_Falloff_Curve", p_b3)
        fold_param_rows.append({"model": "B3_Falloff_Curve", "fold": int(f), "n_train": int(tr.sum()), "n_test": int(te.sum()), "params_json": json.dumps({"a": float(params_b3[0]), "k1": float(params_b3[1]), "b": float(params_b3[2]), "k2": float(params_b3[3])})})
        full_params["B3_Falloff_Curve"][fs] = {"kind": "falloff", "feature_names": DTH_FALLOFF_COLS, "a": float(params_b3[0]), "k1": float(params_b3[1]), "b": float(params_b3[2]), "k2": float(params_b3[3])}

        # 10 multi-starts for B2, B2b, B3
        rng_ms = np.random.default_rng(1000 + int(f))
        for mname, base_res, lb, ub, norm_flag, is_b3 in [
            ("B2_Wang2020_OVH50", res_b2, lb_b2, ub_b2, False, False),
            ("B2b_Wang2020_OVH50_NormRx", res_b2b, lb_b2b, ub_b2b, True, False),
            ("B3_Falloff_Curve", res_b3, lb_b3, ub_b3, False, True),
        ]:
            max_pdiff, max_ydiff = 0.0, 0.0
            for _ in range(10):
                x0_r = lb + rng_ms.uniform(0.05, 0.95, size=len(lb)) * (ub - lb)
                if not is_b3:
                    r_ms, _, _ = _fit_wang2020_with_x0(d50[tr], rx[tr], y[tr], norm_flag, x0_r)
                    pr_ms = r_ms.x[0] * (np.maximum(d50[te], 0.25) ** r_ms.x[1]) + r_ms.x[2]
                    if norm_flag:
                        pr_ms = pr_ms * rx[te]
                    pr_ms = np.maximum(0.0, pr_ms)
                    pr_base = oof[mname][te]
                else:
                    r_ms, _, _ = _fit_falloff_with_x0(d_q[tr], rx[tr], y[tr], x0_r)
                    pr_ms = np.maximum(0.0, _eval_falloff(r_ms.x, d_q[te], rx[te]))
                    pr_base = p_b3
                max_pdiff = max(max_pdiff, float(np.max(np.abs(r_ms.x - base_res.x))))
                max_ydiff = max(max_ydiff, float(np.max(np.abs(pr_ms - pr_base))))
            active_lb = [int(i) for i in range(len(lb)) if abs(base_res.x[i] - lb[i]) < 1e-6]
            active_ub = [int(i) for i in range(len(ub)) if abs(ub[i] - base_res.x[i]) < 1e-6]
            diag_rows.append({
                "model": mname, "fold": int(f), "solver": "scipy.least_squares",
                "status": int(base_res.status), "nfev": int(base_res.nfev), "cost": float(base_res.cost),
                "conv_warnings": 0, "max_iter_or_n_iter": int(base_res.nfev), "dual_gap": np.nan,
                "multistart10_max_param_diff": max_pdiff, "multistart10_max_pred_diff_gy": max_ydiff,
                "active_bounds": f"lb={active_lb};ub={active_ub}", "lml": np.nan,
                "notes": f"optimality={base_res.optimality:.3e}",
            })

        # G1 Ridge
        m_g1 = clone(ridge_pipe).fit(X_geom[tr], y[tr])
        assign("G1_Ridge_Geom", np.maximum(0.0, m_g1.predict(X_geom[te])))
        sc1 = m_g1.best_estimator_.named_steps["scaler"]
        est1 = m_g1.best_estimator_.named_steps["model"]
        fold_param_rows.append({"model": "G1_Ridge_Geom", "fold": int(f), "n_train": int(tr.sum()), "n_test": int(te.sum()), "params_json": json.dumps({"alpha": float(m_g1.best_params_["model__alpha"]), "intercept": float(est1.intercept_)})})
        full_params["G1_Ridge_Geom"][fs] = {
            "kind": "scaled_linear", "feature_names": F_GEOM, "alpha": float(m_g1.best_params_["model__alpha"]),
            "scaler_mean": [float(v) for v in sc1.mean_], "scaler_scale": [float(v) for v in sc1.scale_],
            "intercept": float(est1.intercept_), "coef": [float(v) for v in est1.coef_], "multiply_by_rx": False,
        }

        # G2 ElasticNet (historical tol=1e-4, max_iter=10000) + warning capture
        m_g2, n_conv_g2 = fit_grid_with_warning_audit(enet_pipe, X_geom[tr], y[tr])
        assign("G2_ElasticNet_Geom", np.maximum(0.0, m_g2.predict(X_geom[te])))
        sc_e = m_g2.best_estimator_.named_steps["scaler"]
        est_e = m_g2.best_estimator_.named_steps["model"]
        coefs = {col: round(float(c), 6) for col, c in zip(F_GEOM, est_e.coef_)}
        fold_param_rows.append({"model": "G2_ElasticNet_Geom", "fold": int(f), "n_train": int(tr.sum()), "n_test": int(te.sum()), "params_json": json.dumps({"alpha": float(m_g2.best_params_["model__alpha"]), "l1_ratio": float(m_g2.best_params_["model__l1_ratio"]), "intercept": float(est_e.intercept_), "coefs": coefs})})
        full_params["G2_ElasticNet_Geom"][fs] = {
            "kind": "scaled_linear", "feature_names": F_GEOM, "alpha": float(m_g2.best_params_["model__alpha"]),
            "l1_ratio": float(m_g2.best_params_["model__l1_ratio"]),
            "scaler_mean": [float(v) for v in sc_e.mean_], "scaler_scale": [float(v) for v in sc_e.scale_],
            "intercept": float(est_e.intercept_), "coef": [float(v) for v in est_e.coef_], "multiply_by_rx": False,
        }
        diag_rows.append({
            "model": "G2_ElasticNet_Geom", "fold": int(f), "solver": "ElasticNet(tol=1e-4,max_iter=10000)",
            "status": 0 if n_conv_g2 == 0 else 1, "nfev": int(est_e.n_iter_), "cost": np.nan,
            "conv_warnings": int(n_conv_g2), "max_iter_or_n_iter": int(est_e.n_iter_), "dual_gap": float(est_e.dual_gap_),
            "multistart10_max_param_diff": np.nan, "multistart10_max_pred_diff_gy": np.nan,
            "active_bounds": "none", "lml": np.nan,
            "notes": f"alpha={m_g2.best_params_['model__alpha']:.5g},l1={m_g2.best_params_['model__l1_ratio']}",
        })

        # G2 StrictTol
        m_g2s, n_conv_g2s = fit_grid_with_warning_audit(enet_strict_pipe, X_geom[tr], y[tr])
        assign("G2_ElasticNet_Geom_StrictTol", np.maximum(0.0, m_g2s.predict(X_geom[te])))
        est_es = m_g2s.best_estimator_.named_steps["model"]
        diag_rows.append({
            "model": "G2_ElasticNet_Geom_StrictTol", "fold": int(f), "solver": "ElasticNet(tol=1e-6,max_iter=50000)",
            "status": 0 if n_conv_g2s == 0 else 1, "nfev": int(est_es.n_iter_), "cost": np.nan,
            "conv_warnings": int(n_conv_g2s), "max_iter_or_n_iter": int(est_es.n_iter_), "dual_gap": float(est_es.dual_gap_),
            "multistart10_max_param_diff": np.nan, "multistart10_max_pred_diff_gy": float(np.max(np.abs(oof["G2_ElasticNet_Geom_StrictTol"][te] - oof["G2_ElasticNet_Geom"][te]))),
            "active_bounds": "none", "lml": np.nan,
            "notes": f"alpha={m_g2s.best_params_['model__alpha']:.5g},l1={m_g2s.best_params_['model__l1_ratio']}",
        })

        # G2b ElasticNet NormRx (historical)
        m_g2b, n_conv_g2b = fit_grid_with_warning_audit(enet_pipe, X_geom[tr], y[tr] / rx[tr])
        assign("G2b_ElasticNet_NormRx", np.maximum(0.0, m_g2b.predict(X_geom[te]) * rx[te]))
        sc_eb = m_g2b.best_estimator_.named_steps["scaler"]
        est_eb = m_g2b.best_estimator_.named_steps["model"]
        coefs_b = {col: round(float(c), 6) for col, c in zip(F_GEOM, est_eb.coef_)}
        fold_param_rows.append({"model": "G2b_ElasticNet_NormRx", "fold": int(f), "n_train": int(tr.sum()), "n_test": int(te.sum()), "params_json": json.dumps({"alpha": float(m_g2b.best_params_["model__alpha"]), "l1_ratio": float(m_g2b.best_params_["model__l1_ratio"]), "intercept": float(est_eb.intercept_), "coefs": coefs_b})})
        full_params["G2b_ElasticNet_NormRx"][fs] = {
            "kind": "scaled_linear", "feature_names": F_GEOM, "alpha": float(m_g2b.best_params_["model__alpha"]),
            "l1_ratio": float(m_g2b.best_params_["model__l1_ratio"]),
            "scaler_mean": [float(v) for v in sc_eb.mean_], "scaler_scale": [float(v) for v in sc_eb.scale_],
            "intercept": float(est_eb.intercept_), "coef": [float(v) for v in est_eb.coef_], "multiply_by_rx": True,
        }
        diag_rows.append({
            "model": "G2b_ElasticNet_NormRx", "fold": int(f), "solver": "ElasticNet(tol=1e-4,max_iter=10000)",
            "status": 0 if n_conv_g2b == 0 else 1, "nfev": int(est_eb.n_iter_), "cost": np.nan,
            "conv_warnings": int(n_conv_g2b), "max_iter_or_n_iter": int(est_eb.n_iter_), "dual_gap": float(est_eb.dual_gap_),
            "multistart10_max_param_diff": np.nan, "multistart10_max_pred_diff_gy": np.nan,
            "active_bounds": "none", "lml": np.nan,
            "notes": f"alpha={m_g2b.best_params_['model__alpha']:.5g},l1={m_g2b.best_params_['model__l1_ratio']}",
        })

        # G2b StrictTol & GyScorer
        m_g2bs, n_conv_g2bs = fit_grid_with_warning_audit(enet_strict_pipe, X_geom[tr], y[tr] / rx[tr])
        assign("G2b_ElasticNet_NormRx_StrictTol", np.maximum(0.0, m_g2bs.predict(X_geom[te]) * rx[te]))
        est_ebs = m_g2bs.best_estimator_.named_steps["model"]
        diag_rows.append({
            "model": "G2b_ElasticNet_NormRx_StrictTol", "fold": int(f), "solver": "ElasticNet(tol=1e-6,max_iter=50000)",
            "status": 0 if n_conv_g2bs == 0 else 1, "nfev": int(est_ebs.n_iter_), "cost": np.nan,
            "conv_warnings": int(n_conv_g2bs), "max_iter_or_n_iter": int(est_ebs.n_iter_), "dual_gap": float(est_ebs.dual_gap_),
            "multistart10_max_param_diff": np.nan, "multistart10_max_pred_diff_gy": float(np.max(np.abs(oof["G2b_ElasticNet_NormRx_StrictTol"][te] - oof["G2b_ElasticNet_NormRx"][te]))),
            "active_bounds": "none", "lml": np.nan,
            "notes": f"alpha={m_g2bs.best_params_['model__alpha']:.5g},l1={m_g2bs.best_params_['model__l1_ratio']}",
        })

        pred_gy_sc, bp_gy, sc_gy_mae, sc_gy_s, est_gy_s, n_conv_gy = fit_normrx_gy_scorer_enet(
            X_geom[tr], rx[tr], y[tr], X_geom[te], rx[te], tol=1e-6, max_iter=50000
        )
        assign("G2b_ElasticNet_NormRx_GyScorer", pred_gy_sc)
        full_params["G2b_ElasticNet_NormRx_GyScorer"][fs] = {
            "kind": "scaled_linear", "feature_names": F_GEOM, "alpha": bp_gy[1], "l1_ratio": bp_gy[0],
            "scaler_mean": [float(v) for v in sc_gy_s.mean_], "scaler_scale": [float(v) for v in sc_gy_s.scale_],
            "intercept": float(est_gy_s.intercept_), "coef": [float(v) for v in est_gy_s.coef_], "multiply_by_rx": True,
        }
        diag_rows.append({
            "model": "G2b_ElasticNet_NormRx_GyScorer", "fold": int(f), "solver": "ElasticNet(tol=1e-6,GyScorer)",
            "status": 0 if n_conv_gy == 0 else 1, "nfev": int(est_gy_s.n_iter_), "cost": np.nan,
            "conv_warnings": int(n_conv_gy), "max_iter_or_n_iter": int(est_gy_s.n_iter_), "dual_gap": float(est_gy_s.dual_gap_),
            "multistart10_max_param_diff": np.nan, "multistart10_max_pred_diff_gy": float(np.max(np.abs(pred_gy_sc - oof["G2b_ElasticNet_NormRx"][te]))),
            "active_bounds": "none", "lml": np.nan,
            "notes": f"alpha={bp_gy[1]:.5g},l1={bp_gy[0]},inner_gy_mae={sc_gy_mae:.5f}",
        })

        # G3 GPR
        m_g3 = clone(gpr_pipe).fit(X_geom[tr], y[tr])
        sc_g3 = m_g3.named_steps["scaler"]
        X_te_sc = sc_g3.transform(X_geom[te])
        mu_g3, sd_g3 = m_g3.named_steps["model"].predict(X_te_sc, return_std=True)
        assign("G3_GPR_Geom", np.maximum(0.0, mu_g3))
        gpr_std[te] = sd_g3
        best_g = m_g3.named_steps["model"]
        k1_f = best_g.kernel_.k1.k1
        k2_f = best_g.kernel_.k1.k2
        w_f = best_g.kernel_.k2
        cval = float(k1_f.constant_value)
        lsval = float(k2_f.length_scale)
        nval = float(w_f.noise_level)
        gpr_bounds_hit = []
        if np.isclose(cval, 0.1, rtol=1e-2) or np.isclose(cval, 20.0, rtol=1e-2):
            gpr_bounds_hit.append("constant")
        if np.isclose(lsval, 0.1, rtol=1e-2) or np.isclose(lsval, 50.0, rtol=1e-2):
            gpr_bounds_hit.append("length_scale")
        if np.isclose(nval, 1e-3, rtol=1e-2) or np.isclose(nval, 5.0, rtol=1e-2):
            gpr_bounds_hit.append("noise_level")
        fold_param_rows.append({"model": "G3_GPR_Geom", "fold": int(f), "n_train": int(tr.sum()), "n_test": int(te.sum()), "params_json": json.dumps({"kernel_": str(best_g.kernel_), "lml": float(best_g.log_marginal_likelihood_value_)})})
        full_params["G3_GPR_Geom"][fs] = {
            "kind": "gpr", "feature_names": F_GEOM,
            "scaler_mean": [float(v) for v in sc_g3.mean_], "scaler_scale": [float(v) for v in sc_g3.scale_],
            "constant_value": cval, "length_scale": lsval, "noise_level": nval,
            "y_train_mean": float(best_g._y_train_mean), "y_train_std": float(best_g._y_train_std),
            "alpha_": [float(v) for v in np.ravel(best_g.alpha_)],
            "X_train_scaled": best_g.X_train_.tolist(),
        }
        diag_rows.append({
            "model": "G3_GPR_Geom", "fold": int(f), "solver": "L-BFGS-B(restarts=5)",
            "status": 0, "nfev": np.nan, "cost": np.nan,
            "conv_warnings": 0, "max_iter_or_n_iter": np.nan, "dual_gap": np.nan,
            "multistart10_max_param_diff": np.nan, "multistart10_max_pred_diff_gy": np.nan,
            "active_bounds": ",".join(gpr_bounds_hit) if gpr_bounds_hit else "none",
            "lml": float(best_g.log_marginal_likelihood_value_),
            "notes": str(best_g.kernel_),
        })

        # G4 SVR, G5 LightGBM, G6 HistGBR, G7 RF
        g4 = GridSearchCV(
            Pipeline([("scaler", StandardScaler()), ("model", SVR(kernel="rbf"))]),
            {"model__C": [0.5, 1.0, 3.0, 10.0], "model__epsilon": [0.1, 0.25, 0.5], "model__gamma": ["scale", 0.05, 0.1]},
            cv=4, n_jobs=8, scoring="neg_mean_absolute_error",
        ).fit(X_geom[tr], y[tr])
        assign("G4_SVR_Geom", np.maximum(0.0, g4.predict(X_geom[te])))

        g5 = GridSearchCV(
            LGBMRegressor(subsample=0.85, colsample_bytree=0.85, random_state=42, verbose=-1),
            {"n_estimators": [60, 100], "max_depth": [2, 3], "num_leaves": [4, 6], "min_child_samples": [8, 14], "learning_rate": [0.04, 0.07], "reg_lambda": [2.0, 8.0]},
            cv=4, n_jobs=8, scoring="neg_mean_absolute_error",
        ).fit(X_geom[tr], y[tr])
        assign("G5_LightGBM_Geom", np.maximum(0.0, g5.predict(X_geom[te])))

        g6 = GridSearchCV(
            HistGradientBoostingRegressor(random_state=42),
            {"max_iter": [60, 120], "max_depth": [2, 3], "min_samples_leaf": [8, 15], "l2_regularization": [1.0, 5.0], "learning_rate": [0.04, 0.08]},
            cv=4, n_jobs=8, scoring="neg_mean_absolute_error",
        ).fit(X_geom[tr], y[tr])
        assign("G6_HistGBR_Geom", np.maximum(0.0, g6.predict(X_geom[te])))

        g7 = GridSearchCV(
            RandomForestRegressor(random_state=42),
            {"n_estimators": [200], "max_depth": [4, 6, None], "min_samples_leaf": [3, 6]},
            cv=4, n_jobs=8, scoring="neg_mean_absolute_error",
        ).fit(X_geom[tr], y[tr])
        assign("G7_RF_Geom", np.maximum(0.0, g7.predict(X_geom[te])))

        # H Historical (preserved exact for 30/30 parity) + H_CrossFit + H_InnerOOFResid
        m_hyb, n_conv_hyb = fit_grid_with_warning_audit(enet_pipe, X_geom[tr], y[tr] - p_tr_b3)
        assign("H_Hybrid_Falloff_ElasticNet", np.maximum(0.0, p_b3 + m_hyb.predict(X_geom[te])))
        sc_h = m_hyb.best_estimator_.named_steps["scaler"]
        est_h = m_hyb.best_estimator_.named_steps["model"]
        diag_rows.append({
            "model": "H_Hybrid_Falloff_ElasticNet", "fold": int(f), "solver": "ElasticNet(tol=1e-4,max_iter=10000)",
            "status": 0 if n_conv_hyb == 0 else 1, "nfev": int(est_h.n_iter_), "cost": np.nan,
            "conv_warnings": int(n_conv_hyb), "max_iter_or_n_iter": int(est_h.n_iter_), "dual_gap": float(est_h.dual_gap_),
            "multistart10_max_param_diff": np.nan, "multistart10_max_pred_diff_gy": np.nan,
            "active_bounds": "none", "lml": np.nan,
            "notes": f"alpha={m_hyb.best_params_['model__alpha']:.5g},l1={m_hyb.best_params_['model__l1_ratio']}",
        })
        full_params["H_Hybrid_Falloff_ElasticNet"][fs] = {
            "kind": "hybrid_falloff_linear",
            "falloff": full_params["B3_Falloff_Curve"][fs],
            "feature_names": F_GEOM,
            "scaler_mean": [float(v) for v in sc_h.mean_], "scaler_scale": [float(v) for v in sc_h.scale_],
            "intercept": float(est_h.intercept_), "coef": [float(v) for v in est_h.coef_],
        }

        p_hcf, p_hioof, bp_hcf, bsc_hcf, params_b3_cf, sc_hcf, est_hcf = fit_crossfit_hybrid(
            d_q[tr], rx[tr], y[tr], X_geom[tr], d_q[te], rx[te], X_geom[te]
        )
        assign("H_Hybrid_Falloff_ElasticNet_CrossFit", p_hcf)
        assign("H_Hybrid_Falloff_ElasticNet_InnerOOFResid", p_hioof)
        fold_param_rows.append({"model": "H_Hybrid_Falloff_ElasticNet_CrossFit", "fold": int(f), "n_train": int(tr.sum()), "n_test": int(te.sum()), "params_json": json.dumps({"alpha": bp_hcf[1], "l1_ratio": bp_hcf[0], "inner_cv_mae": round(bsc_hcf, 5)})})
        full_params["H_Hybrid_Falloff_ElasticNet_CrossFit"][fs] = {
            "kind": "hybrid_falloff_linear",
            "falloff": {"kind": "falloff", "feature_names": DTH_FALLOFF_COLS, "a": float(params_b3_cf[0]), "k1": float(params_b3_cf[1]), "b": float(params_b3_cf[2]), "k2": float(params_b3_cf[3])},
            "feature_names": F_GEOM,
            "scaler_mean": [float(v) for v in sc_hcf.mean_], "scaler_scale": [float(v) for v in sc_hcf.scale_],
            "intercept": float(est_hcf.intercept_), "coef": [float(v) for v in est_hcf.coef_],
        }

        # Nested cumulative subset selector (Cum_1..7 selected strictly inside outer training fold)
        cand_records = []
        best_sc, best_gn, best_pr = 1e9, None, None
        for gname, cols in CUM_GROUPS:
            m_sel = clone(enet_pipe).fit(df.loc[tr, cols].to_numpy(float), y[tr])
            sc = -float(m_sel.best_score_)
            pr_cand = np.maximum(0.0, m_sel.predict(df.loc[te, cols].to_numpy(float)))
            outer_mae_cand = float(np.abs(y[te] - pr_cand).mean())
            cand_records.append((gname, len(cols), sc, m_sel.best_params_["model__alpha"], m_sel.best_params_["model__l1_ratio"], outer_mae_cand, pr_cand))
            if sc < best_sc:
                best_sc = sc
                best_gn = gname
                best_pr = pr_cand
        for gname, nf, sc, a_b, l1_b, omae, _ in cand_records:
            nested_rows.append({
                "fold": int(f), "candidate": gname, "n_features": nf,
                "inner_cv_mae_gy": sc, "best_alpha": float(a_b), "best_l1_ratio": float(l1_b),
                "candidate_outer_fold_mae_gy": omae, "is_selected": (gname == best_gn),
            })
        assign("Nested_Cum_Selector_ENet", best_pr)
        fold_param_rows.append({"model": "Nested_Cum_Selector_ENet", "fold": int(f), "n_train": int(tr.sum()), "n_test": int(te.sum()), "params_json": json.dumps({"selected_group": best_gn, "inner_cv_mae": round(best_sc, 4)})})

    for m in models:
        assert assigned[m].all(), f"Incomplete fold assignment for {m}"
        assert np.isfinite(oof[m]).all(), f"Non-finite OOF predictions for {m}"
    assert np.isfinite(gpr_std).all()

    # Verify standalone NumPy/SciPy reconstruction from full_params JSON
    full_json_path = out_dir / "geometry-baseline-fold-parameters-full.json"
    full_json_path.write_text(json.dumps(full_params, indent=2))
    recon_diffs = verify_standalone_reconstruction(json.loads(full_json_path.read_text()), df, oof)

    # Shuffled-row invariance test
    df_shuf = df_raw.sample(frac=1.0, random_state=2026).reset_index(drop=True)
    assert (df_shuf["patient"].to_numpy() != df["patient"].to_numpy()).any()
    shuf_res = run_core_cv(df_shuf)
    merged_shuf = df[["patient"]].merge(shuf_res, on="patient", validate="one_to_one")
    shuf_max_diff = 0.0
    for m in (core_models + ["H_Hybrid_Falloff_ElasticNet", "H_Hybrid_Falloff_ElasticNet_CrossFit"]):
        d = float(np.max(np.abs(merged_shuf[m].to_numpy(float) - oof[m])))
        shuf_max_diff = max(shuf_max_diff, d)
    if shuf_max_diff >= 1e-12:
        raise AssertionError(f"Shuffled-row invariance check failed: max_diff={shuf_max_diff}")

    # Export OOF + Smoke + Fold Params + Diagnostics + Nested Log
    oof_df = df[["patient", "fold", "rx_gy", "min_dist_mm", "dth_p50_mm", "tv_vol_cc", "cochlea_vol_cc", "co_dmean_gy", "exceed_4gy"]].copy()
    for m in models:
        oof_df[m] = oof[m]
    oof_df["G3_GPR_std"] = gpr_std
    oof_df.to_csv(out_dir / "geometry-baseline-oof-142.csv", index=False)

    smoke_ids = ["VS-SEG-124", "VS-SEG-050", "VS-SEG-236", "VS-SEG-101", "VS-SEG-128"]
    smoke_df = oof_df[oof_df["patient"].isin(smoke_ids)].sort_values("fold").copy()
    smoke_df.insert(0, "benchmark_slice", "SMOKE_EXAMPLE_5_FROM_FROZEN_142")
    smoke_df.to_csv(out_dir / "geometry-baseline-smoke-5patients.csv", index=False)

    pd.DataFrame(fold_param_rows).to_csv(out_dir / "geometry-baseline-fold-parameters.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(out_dir / "geometry-audit-v2-solver-diagnostics.csv", index=False)
    pd.DataFrame(nested_rows).to_csv(out_dir / "geometry-audit-v2-nested-selector-log.csv", index=False)

    # Pooled OOF metrics (strictly p > 4.0)
    near = d_min < 2.0
    mid = (d_min >= 2.0) & (d_min < 4.0)
    far = d_min >= 4.0
    gt4 = (y > 4.0).astype(int)

    e_b1 = np.abs(y - oof["B1_Linear_Dist_Rx"])
    e_g2 = np.abs(y - oof["G2_ElasticNet_Geom"])

    comp_rows, p_b1_list, p_g2_list, p_b1_idx, p_g2_idx = [], [], [], [], []
    for idx_m, m in enumerate(models):
        p = oof[m]
        err = np.abs(y - p)
        ci_lo, ci_hi = bootstrap_mae_ci(y, p)
        rmse = float(np.sqrt(np.mean((y - p) ** 2)))
        medae = float(np.median(err))
        bias = float(np.mean(p - y))
        r2 = float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
        pr = float(pearsonr(y, p)[0]) if np.std(p) > 1e-12 else 0.0
        sr = float(spearmanr(y, p)[0]) if np.std(p) > 1e-12 else 0.0
        auroc = float(roc_auc_score(gt4, p))
        auprc = float(average_precision_score(gt4, p))
        pred_pos = p > 4.0
        tp = int((pred_pos & (gt4 == 1)).sum())
        fp = int((pred_pos & (gt4 == 0)).sum())
        fn = int((~pred_pos & (gt4 == 1)).sum())
        tn = int((~pred_pos & (gt4 == 0)).sum())
        sens = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        fold_maes = [float(np.abs(y[folds == f] - p[folds == f]).mean()) for f in sorted(np.unique(folds))]

        delta_b1 = float(err.mean() - e_b1.mean())
        delta_g2 = float(err.mean() - e_g2.mean())
        wb1, wg2 = np.nan, np.nan
        if m != "B1_Linear_Dist_Rx":
            wb1 = float(wilcoxon(err, e_b1).pvalue)
            p_b1_list.append(wb1)
            p_b1_idx.append(idx_m)
        if m != "G2_ElasticNet_Geom":
            wg2 = float(wilcoxon(err, e_g2).pvalue)
            p_g2_list.append(wg2)
            p_g2_idx.append(idx_m)

        comp_rows.append({
            "model": m,
            "mae_gy": round(float(err.mean()), 4),
            "mae_ci95": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            "rmse_gy": round(rmse, 4),
            "medae_gy": round(medae, 4),
            "bias_gy": round(bias, 4),
            "r2": round(r2, 4),
            "pearson_r": round(pr, 4),
            "spearman_rho": round(sr, 4),
            "mae_near_gy": round(float(err[near].mean()), 4),
            "mae_mid_gy": round(float(err[mid].mean()), 4),
            "mae_far_gy": round(float(err[far].mean()), 4),
            "fold0_mae_gy": round(fold_maes[0], 4),
            "fold1_mae_gy": round(fold_maes[1], 4),
            "fold2_mae_gy": round(fold_maes[2], 4),
            "fold3_mae_gy": round(fold_maes[3], 4),
            "fold4_mae_gy": round(fold_maes[4], 4),
            "fold_mae_mean_unweighted": round(float(np.mean(fold_maes)), 4),
            "fold_mae_sd": round(float(np.std(fold_maes, ddof=1)), 4),
            "auroc_gt4gy": round(auroc, 4),
            "auprc_gt4gy": round(auprc, 4),
            "tp_4gy": tp, "fp_4gy": fp, "fn_4gy": fn, "tn_4gy": tn,
            "sens_4gy": round(sens, 4), "spec_4gy": round(spec, 4),
            "delta_vs_B1": round(delta_b1, 4), "wilcoxon_p_vs_B1": wb1,
            "delta_vs_G2_ENet": round(delta_g2, 4), "wilcoxon_p_vs_G2_ENet": wg2,
        })

    for idx_m, p_adj in zip(p_b1_idx, holm_adjust(p_b1_list)):
        comp_rows[idx_m]["holm_p_vs_B1"] = round(p_adj, 6)
    for idx_m, p_adj in zip(p_g2_idx, holm_adjust(p_g2_list)):
        comp_rows[idx_m]["holm_p_vs_G2_ENet"] = round(p_adj, 6)
    for r in comp_rows:
        r.setdefault("holm_p_vs_B1", np.nan)
        r.setdefault("holm_p_vs_G2_ENet", np.nan)

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "geometry-baseline-comparison.csv", index=False)

    # Check exact diff against stored OOF artifacts with patient-keyed validate="one_to_one"
    stored_v2 = pd.read_csv(base / "evaluation" / "classical_v2_oof_142.csv")
    stored_p2 = pd.read_csv(base / "evaluation" / "phase2" / "phase2_master_oof_142.csv")
    repro_rows = []
    for m in (core_models + appendix_models):
        pcol = f"pred_{m}"
        for src_name, src_df in [("classical_v2_oof_142", stored_v2), ("phase2_master_oof_142", stored_p2)]:
            if pcol not in src_df.columns:
                continue
            src_cols = ["patient", pcol]
            if "co_dmean_gy" in src_df.columns:
                src_cols.append("co_dmean_gy")
            if "fold" in src_df.columns:
                src_cols.append("fold")
            merged = oof_df[["patient", "fold", "co_dmean_gy", m]].merge(
                src_df[src_cols], on="patient", validate="one_to_one", suffixes=("", "_src")
            )
            assert len(merged) == 142
            if "fold_src" in merged.columns:
                assert (merged["fold"] == merged["fold_src"]).all()
            if "co_dmean_gy_src" in merged.columns:
                assert np.allclose(merged["co_dmean_gy"], merged["co_dmean_gy_src"], atol=1e-12, rtol=0.0)
            y_m = merged["co_dmean_gy"].to_numpy(float)
            p_new = merged[m].to_numpy(float)
            p_st = merged[pcol].to_numpy(float)
            f_m = merged["fold"].to_numpy(int)
            diff = np.abs(p_new - p_st)
            e_new = np.abs(y_m - p_new)
            e_st = np.abs(y_m - p_st)
            r2_new = 1.0 - np.sum((y_m - p_new) ** 2) / np.sum((y_m - y_m.mean()) ** 2)
            r2_st = 1.0 - np.sum((y_m - p_st) ** 2) / np.sum((y_m - y_m.mean()) ** 2)
            fmaes = [float(np.abs(y_m[f_m == ff] - p_new[f_m == ff]).mean()) for ff in range(5)]
            repro_rows.append({
                "model": m,
                "reference_file": src_name,
                "mae_repro": round(float(e_new.mean()), 6),
                "mae_stored": round(float(e_st.mean()), 6),
                "rmse_repro": round(float(np.sqrt(np.mean((y_m - p_new) ** 2))), 6),
                "rmse_stored": round(float(np.sqrt(np.mean((y_m - p_st) ** 2))), 6),
                "medae_repro": round(float(np.median(e_new)), 6),
                "medae_stored": round(float(np.median(e_st)), 6),
                "r2_repro": round(float(r2_new), 6),
                "r2_stored": round(float(r2_st), 6),
                "bias_repro": round(float(np.mean(p_new - y_m)), 6),
                "bias_stored": round(float(np.mean(p_st - y_m)), 6),
                "fold0_mae": round(fmaes[0], 4), "fold1_mae": round(fmaes[1], 4),
                "fold2_mae": round(fmaes[2], 4), "fold3_mae": round(fmaes[3], 4),
                "fold4_mae": round(fmaes[4], 4),
                "max_abs_diff_gy": float(diff.max()),
                "mean_abs_diff_gy": float(diff.mean()),
                "exact_match_1e12": bool(diff.max() < 1e-12),
                "exact_match_1e6": bool(diff.max() < 1e-6),
            })

    repro_df = pd.DataFrame(repro_rows)
    repro_df.to_csv(out_dir / "geometry-baseline-reproduction-comparison.csv", index=False)
    assert len(repro_df) == 30 and repro_df["exact_match_1e12"].all()

    manifest = {
        "benchmark_version": "frozen_v1_clean142_20261216",
        "audit_version": "audit_v2_20261217",
        "historical_reference_commit": "9fbc3f49aceb18c04866cdb15043738222a94678",
        "audited_reference_commit": "c0f56e3ff889205dd9f5c67a3bf53614ffcb31e9",
        "n_patients": int(len(df)),
        "n_folds": int(len(np.unique(folds))),
        "fold_counts": {str(int(k)): int(v) for k, v in df["fold"].value_counts().sort_index().items()},
        "rx_counts_gy": {str(float(k)): int(v) for k, v in df["rx_gy"].value_counts().sort_index().items()},
        "n_exceed_4gy": int((y > 4.0).sum()),
        "threshold_operator": "strict > 4.0 Gy",
        "target_col": "co_dmean_gy",
        "f_dist": F_DIST,
        "f_geom": F_GEOM,
        "dth_falloff_cols": DTH_FALLOFF_COLS,
        "nonnegative_clipping": True,
        "canonical_inputs_sha256": CANONICAL_FROZEN_SHA256,
        "verified_inputs_sha256": canon_hashes,
        "gate_c_checks": {
            "historical_30_of_30_max_diff_gy": float(repro_df["max_abs_diff_gy"].max()),
            "shuffled_row_max_diff_gy": shuf_max_diff,
            "standalone_json_recon_max_diff_gy": recon_diffs,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": __import__("lightgbm").__version__,
        },
    }
    (out_dir / "geometry-benchmark-manifest.json").write_text(json.dumps(manifest, indent=2))

    print("=== Independent Reproduction Comparison (30/30 max_diff=%.3e Gy) ===" % repro_df["max_abs_diff_gy"].max())
    print("=== Shuffled-Row Invariance Max Diff: %.3e Gy ===" % shuf_max_diff)
    print("=== Standalone JSON Reconstruction Max Diff: %.3e Gy ===" % max(recon_diffs.values()))
    print("\n=== Pooled OOF Comparison ===")
    print(comp_df[["model", "mae_gy", "rmse_gy", "r2", "auroc_gt4gy", "sens_4gy", "spec_4gy"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Gate C: Geometry baseline reproduction & diagnostics.")
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    base = args.base_dir.resolve()
    out_dir = (args.out_dir if args.out_dir is not None else base / "evaluation").resolve()
    run_benchmark(base, out_dir)


if __name__ == "__main__":
    main()
