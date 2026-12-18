#!/usr/bin/env python3
"""Generate Phase 2 executable Jupyter notebook: cochlear_dose_regression_phase2_validation.ipynb"""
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
# AIIM Phase 2: Cochlear Mean-Dose Prediction — Validation, Audit Corrections, and Matched Experiments
- **Course:** National Taiwan University, Artificial Intelligence and Intelligent Medicine (`CommE5064`, Prof. Che Lin)
- **Team:** Group 4 (Rizki, Bobby, Li Chuin, Lya, Angela)
- **Dataset:** TCIA `Vestibular-Schwannoma-SEG` (`n = 242 -> 142` clean cases; native `y_t1grid` Gy primary target, `y_t2grid` & `0.25 mm` sensitivity targets)
- **Operational Scope:** Retrospective pre-planning regression of historical planned mean cochlear dose (`co_dmean_gy`) for benchmarking completed plans and secondary high-dose (`> 4.0 Gy`) risk flagging. Does not predict clinical optimality, physical deliverability, shot settings, or hearing outcomes.
""")

    code("""
import json, os, sys
import numpy as np
import pandas as pd
import torch
from IPython.display import Image, display

CANDIDATES = [
    os.environ.get("PROJECT_ROOT", ""),
    os.path.abspath(os.path.join(os.getcwd(), "..")),
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
]
PROJECT_ROOT = next((p for p in CANDIDATES if p and (os.path.exists(os.path.join(p, "data", "audit", "phase2")) or os.path.exists(os.path.join(p, "evaluation", "phase2")))), os.getcwd())
EVAL_DIR = os.path.join(PROJECT_ROOT, "data", "audit") if os.path.exists(os.path.join(PROJECT_ROOT, "data", "audit")) else os.path.join(PROJECT_ROOT, "evaluation")
PH2_DIR = os.path.join(EVAL_DIR, "phase2")
DATA_DIR = EVAL_DIR if os.path.exists(os.path.join(EVAL_DIR, "cohort_ledger_242.csv")) else os.path.join(PROJECT_ROOT, "datasets")
FIG_DIR = os.path.join(PROJECT_ROOT, "reports", "figures_phase2") if os.path.exists(os.path.join(PROJECT_ROOT, "reports", "figures_phase2")) else os.path.join(PROJECT_ROOT, "visualization", "figures_phase2")

print("Python:", sys.executable)
print("PyTorch:", torch.__version__, "| HIP:", torch.version.hip, "| GPUs:", torch.cuda.device_count())
print("Resolved Phase 2 Dir:", PH2_DIR)
""")

    md("## 1. Independent Reproducibility Audit, Target Sensitivity, and Workflow Overview")
    code("""
inv = pd.read_csv(os.path.join(DATA_DIR, "patient_feature_inventory_142.csv"))
ts = pd.read_csv(os.path.join(PH2_DIR, "phase2_target_sensitivity_all.csv"))
print(f"Verified cohort n={len(inv)} unique patients ({int(inv['exceed_4gy'].sum())} > 4.0 Gy = {inv['exceed_4gy'].mean()*100:.1f}%)")
print("Target sensitivity (T1 vs T2 vs 0.25mm supersampled, incl. all 3-seed ensembles):")
display(ts.head(14))
display(Image(filename=os.path.join(FIG_DIR, "phase2_fig01_cohort_and_workflow.png")))
display(Image(filename=os.path.join(FIG_DIR, "phase2_fig02_inputs_representation.png")))
""")

    md("""
## 2. Master Phase 2 Model Comparison & Pre-Specified Family-Wise Paired Tests
Includes Phase 1 models (`B0..H3`, `E1/E2`), corrected matched official MedicalNet controls (`M1` geom, `M2` official frozen, `M3` random frozen; `3` seeds × `5` folds each), complete `3`-seed `H1` hybrid, sample-matched `ElasticNet_Matched85` (`~85` train), `D1_refit114`, `SDM` ablations, compact MRI (`F1..F4`), and nested fusion.
""")
    code("""
master = pd.read_csv(os.path.join(PH2_DIR, "phase2_master_comparison_142.csv"))
paired = pd.read_csv(os.path.join(PH2_DIR, "phase2_paired_comparisons_complete.csv"))
display(master[["model", "family", "seeds_folds", "mae_gy", "mae_ci95", "rmse_gy", "r2", "spearman_rho", "auroc", "mae_near", "mae_gt4gy", "mae_t2grid", "rank_t1", "rank_t2"]].head(26))
display(paired[["family", "model_A", "model_B", "mae_A", "mae_B", "delta_mae", "delta_ci95", "wins_A", "wins_B", "holm_p_family"]])
for fn in ["phase2_fig03_main_mae_comparison.png", "phase2_fig04_paired_effect_sizes.png"]:
    display(Image(filename=os.path.join(FIG_DIR, fn)))
""")

    md("## 3. Official MedicalNet Matched Experiment (`M1` vs `M2` vs `M3`) & MRI Ablations (`F1..F4`)")
    code("""
f_df = pd.read_csv(os.path.join(PH2_DIR, "phase2_compact_mri_F1_F4.csv"))
sm_df = pd.read_csv(os.path.join(PH2_DIR, "phase2_sample_matched_enet.csv"))
lc_df = pd.read_csv(os.path.join(PH2_DIR, "phase2_learning_curve_enet.csv"))
display(f_df); display(sm_df); display(lc_df)
for fn in ["phase2_fig05_mri_ablation_and_compact.png", "phase2_fig06_med3d_matched_comparison.png", "phase2_fig14_multiseed_and_fold_robustness.png"]:
    display(Image(filename=os.path.join(FIG_DIR, fn)))
""")

    md("## 4. High-Dose (`> 4.0 Gy`) Calibration, Subgroup Errors, and Nested Screening (`S0..S4`)")
    code("""
hd_df = pd.read_csv(os.path.join(PH2_DIR, "phase2_highdose_calibration_ph1.csv"))
scr_df = pd.read_csv(os.path.join(PH2_DIR, "phase2_nested_screening_142.csv"))
display(hd_df); display(scr_df)
for fn in ["phase2_fig07_parity_scatter.png", "phase2_fig08_calibration_and_residuals.png", "phase2_fig09_highdose_roc_pr.png", "phase2_fig10_highdose_confusion_matrices.png", "phase2_fig11_subgroup_errors.png"]:
    display(Image(filename=os.path.join(FIG_DIR, fn)))
""")

    md("## 5. Leak-Free Conformal Prediction Intervals (`U0..U4`)")
    code("""
conf_df = pd.read_csv(os.path.join(PH2_DIR, "phase2_conformal_corrected_142.csv"))
mb_df = pd.read_csv(os.path.join(PH2_DIR, "phase2_mondrian_bin_counts.csv"))
display(conf_df); display(mb_df)
display(Image(filename=os.path.join(FIG_DIR, "phase2_fig12_conformal_corrected.png")))
""")

    md("## 6. Representative Patient Audit (`8` Cases), Plan Correlations & Supplementary Checks")
    code("""
rep_df = pd.read_csv(os.path.join(PH2_DIR, "phase2_representative_8cases_detail.csv"))
pcorr = pd.read_csv(os.path.join(PH2_DIR, "phase2_plan_residual_correlations.csv"))
display(rep_df); display(pcorr.head(14))
for fn in ["phase2_fig13_representative_8cases.png", "phase2_figS1_rank_and_residual_corr.png"]:
    display(Image(filename=os.path.join(FIG_DIR, fn)))
""")

    md("""
## 7. Reproduction Instructions (`ai` Conda Environment, Zero Auto-Retraining)
To reproduce Phase 2 audits, GPU training, evaluation, figures, and this notebook on `dg-threadripper`:
1. Official MedicalNet verification: `python scripts/verify_medicalnet_official.py`
2. Audits, screening, conformal & compact MRI: `python scripts/phase2_audit_target_highdose.py && python scripts/phase2_conformal_uncertainty.py && python scripts/phase2_targeted_analyses.py`
3. 4-GPU Phase 2 queue (`75` runs: `M1/M2/M3`, `H1` seeds, `U4`, `SDM` ablations, `D1_refit114`): `python scripts/run_phase2_gpu_queue.py`
4. Master evaluation & 15 figures: `python scripts/phase2_evaluate_and_plot_all.py && python scripts/phase2_representative_patient_audit.py`
""")

    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"display_name": "Python (ai)", "language": "python", "name": "python3"}
    proj = os.environ.get("PROJECT_ROOT", "/home/digilab/Documents/testing/aiim-cochlear-dose-regression")
    out_nb = os.path.join(proj, "notebooks", "cochlear_dose_regression_phase2_validation.ipynb")
    os.makedirs(os.path.dirname(out_nb), exist_ok=True)
    with open(out_nb, "w") as f:
        nbf.write(nb, f)
    print("Wrote:", out_nb)


if __name__ == "__main__":
    main()
