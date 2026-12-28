"""Moved unchanged from experiments/04_surface_shape_features/surface_shape_check.py.

The code below is a character-for-character copy of the original definitions; only imports were added."""

import numpy as np


# Exact v2 baseline specification from Jordhie's repo (commit e45ea5f, run_core_ladder_on_df)
F_GEOM = [
    "rx_gy", "min_dist_mm", "log_min_dist_mm",
    "dth_mean_mm", "dth_p10_mm", "dth_p90_mm", "dth_std_mm",
    "ovh_1mm", "ovh_2mm", "ovh_3mm", "ovh_5mm", "ovh_auc_10mm",
    "log_tv_vol_cc", "cochlea_vol_cc", "tv_elongation", "tv_extent_toward_coch_mm",
    "rel_ml_mm", "rel_ap_mm", "rel_si_mm",
]
ENET_L1_GRID = [0.1, 0.3, 0.5, 0.7, 0.9]
ENET_ALPHA_GRID = np.logspace(-3, 1, 30)
REPO_V2 = {"G2b": 0.62627, "G3": 0.62413}
CHECK_TOL_GY = 0.002


def make_pipelines():
    """Exact Jordhie v2 G2b and G3 pipelines with fold-internal median imputation + StandardScaler."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import ElasticNet
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    enet = GridSearchCV(
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", ElasticNet(tol=1e-6, max_iter=50000, random_state=42)),
        ]),
        {"model__l1_ratio": ENET_L1_GRID, "model__alpha": ENET_ALPHA_GRID},
        cv=4,
        n_jobs=1,
        scoring="neg_mean_absolute_error",
    )
    gpr = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", GaussianProcessRegressor(
            kernel=ConstantKernel(1.0, (0.1, 20.0)) * Matern(1.0, (0.1, 50.0), nu=1.5)
            + WhiteKernel(0.3, (1e-3, 5.0)),
            n_restarts_optimizer=5,
            normalize_y=True,
            random_state=42,
        )),
    ])
    return enet, gpr


def run_oof(df, feats, kind):
    """Out-of-fold predictions on the frozen 5 folds, returning (preds, per_fold_coefs_or_none)."""
    from sklearn.base import clone

    enet_proto, gpr_proto = make_pipelines()
    X = df[feats].to_numpy(float)
    y = df["co_dmean_gy"].to_numpy(float)
    rx = df["rx_gy"].to_numpy(float)
    folds = df["fold"].to_numpy(int)
    preds = np.full(len(df), np.nan, dtype=float)
    coefs = [] if kind == "G2b" else None

    for f in range(5):
        tr, te = folds != f, folds == f
        if kind == "G2b":
            est = clone(enet_proto).fit(X[tr], y[tr] / rx[tr])
            preds[te] = np.maximum(0.0, est.predict(X[te]) * rx[te])
            coefs.append(np.asarray(est.best_estimator_.named_steps["model"].coef_, dtype=float))
        else:
            est = clone(gpr_proto).fit(X[tr], y[tr])
            preds[te] = np.maximum(0.0, est.predict(X[te]))
    assert np.isfinite(preds).all(), f"non-finite predictions in {kind}"
    return preds, coefs
