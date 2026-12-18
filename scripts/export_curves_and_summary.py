#!/usr/bin/env python3
"""Export all 105 CNN/Med3D run metadata, epoch training curves, representative cases, and training curve figure."""
import glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = "/home/digilab/Documents/testing/aiim-cochlear-dose-regression"
OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs")
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
FIG_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")

EXPS = [
    "D1_1mm_geom", "D2_1mm_mri_geom", "D3_05mm_geom", "D4_05mm_mri_geom",
    "D5_1mm_t2_geom", "D6_1mm_t1_geom",
    "H1_1mm_geom_hybrid", "H2_1mm_mri_hybrid", "H3_05mm_mri_hybrid",
    "E1_1mm_med3d_frozen", "E2_1mm_med3d_finetune",
]

run_rows = []
curve_rows = []
for exp in EXPS:
    for p in sorted(glob.glob(f"{OUT_ROOT}/{exp}/seed*_fold*/metrics.json")):
        d = json.load(open(p))
        m = d["meta"]
        run_rows.append({
            "exp": m["exp"],
            "res": m.get("res", ""),
            "modality": m.get("modality", ""),
            "seed": int(m["seed"]),
            "fold": int(m["fold"]),
            "params": int(m.get("params", 0)),
            "best_epoch": int(m["best_epoch"]),
            "best_inner_val_mae": float(m["best_inner_val_mae"]),
            "test_mae_gy": float(m["test_mae_gy"]),
            "peak_mb": float(m["peak_mb"]),
            "train_sec": float(m["train_sec"]),
            "status": "completed",
        })
        for h in d.get("history", []):
            curve_rows.append({
                "exp": m["exp"],
                "seed": int(m["seed"]),
                "fold": int(m["fold"]),
                "epoch": int(h["epoch"]),
                "train_loss": float(h["train_loss"]),
                "val_mae": float(h["val_mae"]),
            })

run_df = pd.DataFrame(run_rows).sort_values(["exp", "seed", "fold"])
run_df.to_csv(os.path.join(AUDIT_DIR, "cnn_run_summary_105.csv"), index=False)

curve_raw = pd.DataFrame(curve_rows)
curve_agg = (
    curve_raw.groupby(["exp", "epoch"])[["train_loss", "val_mae"]]
    .agg(["mean", "std"])
    .reset_index()
)
curve_agg.columns = ["exp", "epoch", "train_loss_mean", "train_loss_std", "val_mae_mean", "val_mae_std"]
curve_agg.to_csv(os.path.join(AUDIT_DIR, "cnn_training_curves.csv"), index=False)

# Representative cases from OOF table
oof = pd.read_csv(os.path.join(AUDIT_DIR, "final_oof_predictions_142.csv"))
inv = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
merged = oof.merge(inv[["patient", "cochlea_vol_cc", "laterality"]], on="patient", how="left")

for col in ["pred_G2_ElasticNet_Geom", "pred_CNN_D1_1mm_geom_ens", "pred_CNN_E1_1mm_med3d_frozen_s42", "pred_CNN_H1_1mm_geom_hybrid_s42"]:
    merged[f"abs_err_{col}"] = (merged[col] - merged["co_dmean_gy"]).abs()

near_good = merged[merged["min_dist_mm"] < 1.61].sort_values("abs_err_pred_CNN_E1_1mm_med3d_frozen_s42").head(2)
med_case = merged.iloc[(merged["min_dist_mm"] - 2.06).abs().argsort()[:1]]
boundary_4gy = merged[merged["co_dmean_gy"] >= 4.0].sort_values("abs_err_pred_CNN_D1_1mm_geom_ens").head(2)
worst_under = merged.assign(signed=merged["pred_CNN_D1_1mm_geom_ens"] - merged["co_dmean_gy"]).sort_values("signed").head(2)
worst_over = merged.assign(signed=merged["pred_CNN_D1_1mm_geom_ens"] - merged["co_dmean_gy"]).sort_values("signed", ascending=False).head(2)

rep = pd.concat([
    near_good.assign(case_group="accurate_near"),
    med_case.assign(case_group="median_gap"),
    boundary_4gy.assign(case_group="accurate_gt4gy"),
    worst_under.assign(case_group="largest_underpred"),
    worst_over.assign(case_group="largest_overpred"),
]).drop_duplicates(subset=["patient"])

keep_cols = [
    "case_group", "patient", "fold", "min_dist_mm", "tv_vol_cc", "cochlea_vol_cc", "rx_gy", "laterality", "t2_family",
    "co_dmean_gy", "pred_B2_Wang2020_OVH50", "pred_G2_ElasticNet_Geom",
    "pred_CNN_D1_1mm_geom_ens", "pred_CNN_D2_1mm_mri_geom_ens",
    "pred_CNN_E1_1mm_med3d_frozen_s42", "pred_CNN_H1_1mm_geom_hybrid_s42"
]
rep[keep_cols].round(3).to_csv(os.path.join(AUDIT_DIR, "representative_cases_142.csv"), index=False)
print(rep[keep_cols].round(3).to_string(index=False))
