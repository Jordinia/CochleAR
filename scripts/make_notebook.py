#!/usr/bin/env python3
"""Generate comprehensive, executable Jupyter notebook cochlear_dose_regression_experiments.ipynb for AIIM Group 4."""
import os
import nbformat as nbf


def main():
    nb = nbf.v4.new_notebook()
    cells = []

    def md(txt):
        cells.append(nbf.v4.new_markdown_cell(txt.strip()))

    def code(txt):
        cells.append(nbf.v4.new_code_cell(txt.strip()))

    md("""
# AIIM Group 4: Cochlear Mean-Dose Prediction in Gamma Knife Radiosurgery
- **Course:** National Taiwan University, Artificial Intelligence and Intelligent Medicine (`CommE5064`, Prof. Che Lin)
- **Team:** Group 4 (Rizki, Bobby, Li Chuin, Lya, Angela)
- **Dataset:** TCIA `Vestibular-Schwannoma-SEG` ($n = 242$ total $\\to n = 142$ clean cohort)
- **Operational Research Question:** Can historical planned mean cochlear dose (`co_dmean_gy`) in Gamma Knife radiosurgery for vestibular schwannoma be predicted from pre-planning anatomy before shot planning, and does 3D MRI intensity add predictive value beyond geometry derived from the expert tumour and cochlea contours?
- **Clinical Boundaries:** Models reproduce historical clinical practice (`GammaPlan TMR10` water-head dose) as a pre-planning reference (`> 4.0 Gy` screening and post-plan QA benchmarking). They do not prove physical deliverability, predict hearing preservation outcomes, or generate deliverable Gamma Knife sector/shot sequences.
""")

    code("""
import glob, json, os, sys
import numpy as np
import pandas as pd
import torch
from IPython.display import Image, display

# Support both training host and Knowledge repository layouts
CANDIDATES = [
    os.environ.get("PROJECT_ROOT", ""),
    os.path.abspath(os.path.join(os.getcwd(), "..")),
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
]
PROJECT_ROOT = next((p for p in CANDIDATES if p and (os.path.exists(os.path.join(p, "data", "audit")) or os.path.exists(os.path.join(p, "evaluation")))), os.getcwd())
EVAL_DIR = os.path.join(PROJECT_ROOT, "data", "audit") if os.path.exists(os.path.join(PROJECT_ROOT, "data", "audit")) else os.path.join(PROJECT_ROOT, "evaluation")
DATA_DIR = EVAL_DIR if os.path.exists(os.path.join(EVAL_DIR, "cohort_ledger_242.csv")) else os.path.join(PROJECT_ROOT, "datasets")
FIG_DIR = os.path.join(PROJECT_ROOT, "reports", "figures") if os.path.exists(os.path.join(PROJECT_ROOT, "reports", "figures")) else os.path.join(PROJECT_ROOT, "visualization", "figures")

print("Python:", sys.executable)
print("PyTorch:", torch.__version__, "| HIP:", torch.version.hip, "| GPUs:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("Device[0]:", torch.cuda.get_device_name(0))
print("Resolved EVAL_DIR:", EVAL_DIR)
""")

    md("""
## 1. Dataset Overview, Cohort Selection (`242 -> 142`), and Target Audit
Target definition (`y_t1grid`): native `T1`-aligned `RTDOSE` mean inside the ipsilateral whole-cochlea contour (`Gy`), kept invariant across `1.0 mm` (`64^3`) and `0.5 mm` (`128^3`) model inputs. Pre-planning `64 mm` crops are centered at the physical LPS bounding-box midpoint of `(TV union Cochlea)` with zero dose leakage.
""")
    code("""
ledger = pd.read_csv(os.path.join(DATA_DIR, "cohort_ledger_242.csv"))
inv = pd.read_csv(os.path.join(DATA_DIR, "patient_feature_inventory_142.csv"))
targ = pd.read_csv(os.path.join(DATA_DIR, "target_resampling_audit_142.csv"))
cache_aud = pd.read_csv(os.path.join(DATA_DIR, "cache_audit_142.csv"))
with open(os.path.join(DATA_DIR, "cache_audit_summary.json")) as f:
    csum = json.load(f)

print("Cohort exclusion funnel (242 -> 142):")
print(ledger["exclusion_reason"].value_counts())
print("\\nClean cohort summary (n=142):")
display(inv[["co_dmean_gy", "rx_gy", "min_dist_mm", "tv_vol_cc", "cochlea_vol_cc", "dth_p50_mm"]].describe().round(3))
n_gt4 = int(inv["exceed_4gy"].sum())
pct_gt4 = float(inv["exceed_4gy"].mean() * 100.0)
print(f"Cases > 4.0 Gy: {n_gt4}/{len(inv)} ({pct_gt4:.1f}%)")
print("Cache & 64mm FoV audit:", json.dumps(csum, indent=2))
assert csum["all_fov_contained_64mm"], "FoV containment check failed!"
assert csum["max_y_inv_diff"] < 1e-4, "Target mismatch!"
display(Image(filename=os.path.join(FIG_DIR, "cache_qc_overlays_4cases.png")))
""")

    md("""
## 2. Geometry Features, OVH (`Wang 2020`), and Leakage-Free Classical Baselines
- All scalers, regularization (`GridSearchCV` over `Pipeline([StandardScaler, model])`), empirical falloff priors, **Wang et al. (2020)** `OVH-50%` power-law parameters (`a * d50^b + c`), and conformal quantiles are fitted strictly inside outer-training folds.
- Tabular MRI ablations separate scanner acquisition flags (`is_ciss, is_3T, t1_slice_mm`) from ROI intensity statistics (`T1/T2 zmean/zstd/p90`).
""")
    code("""
cl_df = pd.read_csv(os.path.join(EVAL_DIR, "classical_v2_comparison_142.csv"))
with open(os.path.join(EVAL_DIR, "classical_v2_results_20261216.json")) as f:
    cl_meta = json.load(f)

cols_show = ["model", "mae_gy", "mae_ci95", "r2", "spearman_rho", "auroc_gt4gy", "tp_4gy", "fp_4gy", "mae_near_gy", "mae_far_gy", "wilcoxon_p_vs_G2_ENet"]
display(cl_df[cols_show])
print("Distance tertile boundaries (mm):", [round(x, 3) for x in cl_meta["tertile_cutoffs_mm"]])
print("Wang (2020) OVH-50% [a, b, c] per fold:", np.round(cl_meta["wang2020_params_folds"], 3).tolist())
""")

    md("""
## 3. Neural Architectures, Training Configuration, and Actual Epoch Curves
- **Core CNN (`CochleaROIScalarResNetV2`, `2.08M` params):** `6`-channel spatial input (`TV_mask`, `CO_mask`, `TV_SDM`, `CO_SDM`, `T1`, `T2`; absent MRI modalities zeroed so architecture and parameter count stay identical), `24 -> 48 -> 96 -> 192` residual encoder with `GroupNorm`, full stem-resolution cochlea ROI pooling + `1`-voxel pericochlear shell (`assert denom > 1e-6`), global + tumour + cochlea pooling, `Rx` fusion, `BF16` conv autocast + `FP32` pooling/loss (`train_3d_cnn.py`).
- **Pretrained `Med3D ResNet-10` (`train_med3d_cnn.py`):** External `MedicalNet resnet_10_23dataset.pth` (`pre-2021`, `0` VS-SEG overlap), compared frozen (`613.6k` trainable params, `E1`) vs full fine-tune (`29.3M`, `E2`).
- **Training Configuration:** `AdamW(lr=3e-4, wd=1e-4)`, `SmoothL1Loss(beta=0.1)` on `y / Rx`, `90` epochs (`1.0 mm bs=8`) / `70` epochs (`0.5 mm bs=4`), post-warmup inner-validation checkpointing (`>= epochs // 6`).
""")
    code("""
run_df = pd.read_csv(os.path.join(EVAL_DIR, "cnn_run_summary_105.csv"))
gpu_hours = float(run_df["train_sec"].sum() / 3600.0)
print(f"Completed GPU runs: {len(run_df)}/105 | Total GPU compute: {gpu_hours:.2f} GPU-hours across 4 x R9700 GPUs")
display(run_df.groupby("exp")[["params", "best_epoch", "best_inner_val_mae", "test_mae_gy", "peak_mb", "train_sec"]].agg({"params": "first", "best_epoch": "mean", "best_inner_val_mae": "mean", "test_mae_gy": "mean", "peak_mb": "max", "train_sec": "sum"}).round(2))
display(Image(filename=os.path.join(FIG_DIR, "final_training_curves.png")))
""")

    md("## 4. Full `5`-Fold OOF Model Comparison, Fold Stability, and Seed Stability")
    code("""
final_comp = pd.read_csv(os.path.join(EVAL_DIR, "final_model_comparison_142.csv"))
display(final_comp[["model", "mae_gy", "mae_ci95", "rmse_gy", "r2", "spearman_rho", "auroc_gt4gy", "mae_near_gy", "mae_mid_gy", "mae_far_gy", "delta_vs_ENet", "wilcoxon_p_vs_ENet", "holm_p_vs_ENet"]])

sdf = pd.read_csv(os.path.join(EVAL_DIR, "cnn_seed_breakdown.csv"))
print("\\nMulti-seed stability summary (seeds 42, 123, 2026):")
display(sdf.groupby("exp")[["mae_gy", "r2", "auroc"]].agg(["mean", "std"]).round(4))

s42 = run_df[run_df["seed"] == 42]
print("\\nFold-level test MAE (Gy) for seed 42:")
display(s42.pivot(index="exp", columns="fold", values="test_mae_gy").round(4))
""")

    md("## 5. Parity, Error Distributions, Distance Subgroups, and `> 4.0 Gy` ROC Screening")
    code("""
for fname in ["final_model_mae_comparison.png", "final_parity_and_roc.png", "final_tertile_and_conformal.png"]:
    display(Image(filename=os.path.join(FIG_DIR, fname)))
""")

    md("""
## 6. Conformal Prediction Intervals (`Split`, `Barber CV+`, `Mondrian`) and `y_t2grid` Target Sensitivity
Global conformal bounds under-cover `< 1.61 mm` (`Near`) tumours (`72.3%–83.0%`). Distance-tertile **Mondrian calibration** restores `Near` one-sided upper coverage to **`91.5%–93.6%`** (`92.3%–93.0%` overall).
""")
    code("""
display(pd.read_csv(os.path.join(EVAL_DIR, "conformal_mondrian_comparison_142.csv")))
display(pd.read_csv(os.path.join(EVAL_DIR, "t2grid_sensitivity_142.csv")))
""")

    md("## 7. Interpretability: Channel Zeroing, Spatial Occlusion, and Representative Patient Cases")
    code("""
for ap in sorted(glob.glob(os.path.join(EVAL_DIR, "channel_attribution_*.csv"))):
    print(os.path.basename(ap))
    display(pd.read_csv(ap))

display(Image(filename=os.path.join(FIG_DIR, "cnn_occlusion_sensitivity_D2_1mm_mri_geom.png")))

print("Representative OOF patients (accurate Near, median gap, >4 Gy boundary, largest under- and over-predictions):")
display(pd.read_csv(os.path.join(EVAL_DIR, "representative_cases_142.csv")))
""")

    md("""
## 8. Reproducibility Instructions (`ai` Conda Env, Optional Retraining)
This reporting notebook loads verified experimental outputs without triggering a `5`-hour GPU re-run. To reproduce from raw TCIA caches on the training host:
1. Build caches: `/home/digilab/miniconda3/envs/ai/bin/python scripts/build_caches_dg.py`
2. Run classical baselines & hybrid residuals: `/home/digilab/miniconda3/envs/ai/bin/python scripts/run_classical_baselines_v2.py && /home/digilab/miniconda3/envs/ai/bin/python scripts/generate_hybrid_base_table.py`
3. Run `4`-GPU training queues (`ROCR_VISIBLE_DEVICES=0..3`): `scripts/run_4gpu_queue.py` (`95` CNN runs) and `scripts/run_med3d_queue.py` (`10` Med3D runs)
4. Evaluate & generate figures: `scripts/evaluate_all_and_plot.py`, `scripts/run_occlusion_and_uncertainty.py`, `scripts/export_curves_and_summary.py`
""")

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {
        "display_name": "Python (ai)",
        "language": "python",
        "name": "python3",
    }
    proj = os.environ.get("PROJECT_ROOT", "/home/digilab/Documents/testing/aiim-cochlear-dose-regression")
    out_nb = os.path.join(proj, "notebooks", "cochlear_dose_regression_experiments.ipynb")
    os.makedirs(os.path.dirname(out_nb), exist_ok=True)
    with open(out_nb, "w") as f:
        nbf.write(nb, f)
    print("Wrote:", out_nb)


if __name__ == "__main__":
    main()
