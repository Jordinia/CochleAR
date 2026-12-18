#!/usr/bin/env python3
"""Shared feature-set, statistical, and nested-estimator helpers for AIIM Phase 2."""
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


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


def make_nested_enet():
    return GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(max_iter=10000, random_state=42))]),
        {"model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9], "model__alpha": np.logspace(-3, 1, 30)},
        cv=4,
        scoring="neg_mean_absolute_error",
    )


def wilson_ci(k, n, z=1.95996):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / denom
    h = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, float(c - h)), min(1.0, float(c + h))


def holm_bonferroni(pvals):
    pvals = np.asarray(pvals, float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, float)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, pvals[idx] * (m - rank)))
        adj[idx] = rmax
    return adj


def paired_bootstrap_ci(diff_arr, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(diff_arr)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff_arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)
