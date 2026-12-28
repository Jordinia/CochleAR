#!/usr/bin/env python3
"""Can a nonlinear model (or an interaction term) use the aperture fluid feature?

Follow-up to aperture_check.py (job 88): G2b + gap_fluid_frac gave no gain. G2b is linear,
so it cannot learn "fluid only matters when the tumour is near". Two tests, fixed before
running:
  A. G3 (Jordhie's Gaussian process on F_GEOM) + gap_fluid_frac
  B. G2b + gap_fluid_frac + gap_fluid_frac x near   (near = min_dist below the first tertile)
Models rebuilt exactly as in Jordhie's run_core_ladder_on_df (repo commit e45ea5f; settings
copied from the job 88 log and reproduce_geometry_baselines.py). Plain G2b and G3 must
reproduce his v2 MAEs (0.6263, 0.6241) or the script stops.

Input: aperture/aperture_features_with_preds.csv from job 88 (v2 features + aperture features,
gap_fluid_frac with its one missing value filled by the cohort median). No images.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

F_GEOM = ['rx_gy', 'min_dist_mm', 'log_min_dist_mm', 'dth_mean_mm', 'dth_p10_mm', 'dth_p90_mm', 'dth_std_mm',
          'ovh_1mm', 'ovh_2mm', 'ovh_3mm', 'ovh_5mm', 'ovh_auc_10mm', 'log_tv_vol_cc', 'cochlea_vol_cc',
          'tv_elongation', 'tv_extent_toward_coch_mm', 'rel_ml_mm', 'rel_ap_mm', 'rel_si_mm']
ENET_L1_GRID = [0.1, 0.3, 0.5, 0.7, 0.9]
ENET_ALPHA_GRID = np.logspace(-3, 1, 30)
REPO_V2 = {"G2b": 0.62627, "G3": 0.62413}
TOL = 0.002

ENET = GridSearchCV(Pipeline([("scaler", StandardScaler()),
                              ("model", ElasticNet(tol=1e-6, max_iter=50000, random_state=42))]),
                    {"model__l1_ratio": ENET_L1_GRID, "model__alpha": ENET_ALPHA_GRID},
                    cv=4, n_jobs=1, scoring="neg_mean_absolute_error")
GPR = Pipeline([("scaler", StandardScaler()),
                ("model", GaussianProcessRegressor(
                    kernel=ConstantKernel(1.0, (0.1, 20.0)) * Matern(1.0, (0.1, 50.0), nu=1.5) + WhiteKernel(0.3, (1e-3, 5.0)),
                    n_restarts_optimizer=5, normalize_y=True, random_state=42))])


def oof(df, feats, kind):
    """Out-of-fold predictions on the frozen folds, same loop as Jordhie's."""
    X, y, rx = df[feats].to_numpy(float), df["co_dmean_gy"].to_numpy(float), df["rx_gy"].to_numpy(float)
    folds, p = df["fold"].to_numpy(int), np.full(len(df), np.nan)
    for f in range(5):
        tr, te = folds != f, folds == f
        if kind == "G2b":
            p[te] = np.maximum(0.0, clone(ENET).fit(X[tr], y[tr] / rx[tr]).predict(X[te]) * rx[te])
        else:
            p[te] = np.maximum(0.0, clone(GPR).fit(X[tr], y[tr]).predict(X[te]))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    df = pd.read_csv(args.inp).sort_values("patient").reset_index(drop=True)
    y = df["co_dmean_gy"].to_numpy(float)
    d = df["min_dist_mm"].to_numpy(float)
    cut = float(np.quantile(d, 1 / 3))
    near = d < cut
    df["fluid_x_near"] = df["gap_fluid_frac"] * near
    groups = {"all": np.ones(len(df), bool), "near": near, "gt4": df["exceed_4gy"].to_numpy() == 1,
              "ciss": df["mr_desc"].astype(str).str.lower().str.startswith("t2_ci").to_numpy()}
    print(f"n={len(df)}  near = min_dist < {cut:.2f} mm (n={near.sum()})  gt4 n={groups['gt4'].sum()}  CISS n={groups['ciss'].sum()}")

    base = {k: oof(df, F_GEOM, k) for k in ("G2b", "G3")}
    ok = True
    for k, p in base.items():
        mae = float(np.abs(p - y).mean())
        good = abs(mae - REPO_V2[k]) <= TOL
        ok &= good
        print(f"check {k}: rebuilt MAE {mae:.4f} vs repo {REPO_V2[k]} -> {'OK' if good else 'MISMATCH'}")
    g2b_job88 = df["g2b_err"].to_numpy(float) + y
    print(f"check G2b vs job 88 predictions: max |diff| {np.abs(base['G2b'] - g2b_job88).max():.2e} Gy")
    if not ok:
        print("stop: rebuilt models do not match the repo")
        return

    tests = {"G3 + fluid": ("G3", F_GEOM + ["gap_fluid_frac"]),
             "G2b + fluid + fluid x near": ("G2b", F_GEOM + ["gap_fluid_frac", "fluid_x_near"])}
    rows = []
    for name, (kind, feats) in tests.items():
        p0, p1 = base[kind], oof(df, feats, kind)
        df[f"pred_{name}"] = p1
        for g, m in groups.items():
            e0, e1 = np.abs(p0 - y)[m], np.abs(p1 - y)[m]
            diff = e1 - e0
            boot = diff[rng.integers(0, len(diff), size=(args.n_boot, len(diff)))].mean(axis=1)
            try:
                pw = float(wilcoxon(e1, e0).pvalue)
            except ValueError:
                pw = np.nan
            row = {"test": name, "vs": kind, "group": g, "n": int(m.sum()), "mae_base": e0.mean(), "mae_new": e1.mean(),
                   "diff": diff.mean(), "ci_lo": np.quantile(boot, 0.025), "ci_hi": np.quantile(boot, 0.975),
                   "wilcoxon_p": pw}
            if g == "gt4":
                row["gt4_caught_base"], row["gt4_caught_new"] = int((p0[m] > 4).sum()), int((p1[m] > 4).sum())
            rows.append(row)
    res = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.out / "aperture_nonlinear.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n(diff < 0 = new model better than its own base, same v2 folds)")
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
