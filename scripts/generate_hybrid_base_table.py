#!/usr/bin/env python3
"""Generate strictly leak-free nested out-of-fold ElasticNet base predictions per outer fold
for Hybrid CNN residual learning (H1/H2).

For each outer fold f in {0..4} (with val_fold = (f + 1) % 5):
  - Held-out test patients (fold == f): predicted by ElasticNet fit on folds != f.
  - Inner val patients (fold == val_fold): predicted by ElasticNet fit on folds not in {f, val_fold}.
  - Inner train patients (3 remaining folds): out-of-fold predicted across the 3 inner folds
    (fit strictly on the other 2 inner folds, NEVER in-sample!), ensuring zero leakage.
"""
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from run_classical_baselines_v2 import build_feature_sets, make_nested_enet

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/jordinia/Documents/Projects/aiim-gamma-knife-research",
)
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")


def main():
    df_raw = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    d, _, f_geom, _, _ = build_feature_sets(df_raw)
    X = d[f_geom].values
    y = d["co_dmean_gy"].values
    folds = d["fold"].values

    out = pd.DataFrame({"patient": d["patient"], "fold": folds, "co_dmean_gy": y})
    for f in range(5):
        val_fold = (f + 1) % 5
        tr_folds = [k for k in range(5) if k not in (f, val_fold)]
        col = np.zeros(len(d), dtype=float)

        # 1. Held-out outer test fold f: fit on all folds != f
        tr_outer = folds != f
        te_outer = folds == f
        m_outer = make_nested_enet().fit(X[tr_outer], y[tr_outer])
        col[te_outer] = np.maximum(0.0, m_outer.predict(X[te_outer]))

        # 2. Inner val fold val_fold: fit strictly on the 3 remaining train folds
        tr_inner_all = np.isin(folds, tr_folds)
        m_val = make_nested_enet().fit(X[tr_inner_all], y[tr_inner_all])
        col[folds == val_fold] = np.maximum(0.0, m_val.predict(X[folds == val_fold]))

        # 3. Each inner train fold in tr_folds: fit strictly on the other 2 inner folds
        for tf in tr_folds:
            fit_m = np.isin(folds, [k for k in tr_folds if k != tf])
            pred_m = folds == tf
            m_in = make_nested_enet().fit(X[fit_m], y[fit_m])
            col[pred_m] = np.maximum(0.0, m_in.predict(X[pred_m]))

        out[f"base_fold{f}"] = col
        mae_te = float(np.mean(np.abs(col[te_outer] - y[te_outer])))
        mae_in = float(np.mean(np.abs(col[tr_inner_all] - y[tr_inner_all])))
        print(f"Outer fold {f}: outer test ENet MAE={mae_te:.4f} Gy | strict inner-OOF train MAE={mae_in:.4f} Gy")

    out_path = os.path.join(AUDIT_DIR, "hybrid_enet_base_142.csv")
    out.to_csv(out_path, index=False)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
