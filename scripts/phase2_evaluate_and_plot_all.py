#!/usr/bin/env python3
"""Phase 2 Master Evaluation, Paired Statistics, P2-C Fusion Check, Unified Registry,
and 14 Publication-Grade Figures (+ Supplementary Target & Residual Correlation Figures).

Canonicalizes ensemble naming (_ens3seeds), incorporates all Phase 1 + Phase 2 GPU runs
(M1, M2, M3, H1 seeds, U4 splitcal, D1 SDM ablation, D1_refit114), computes exact paired
bootstrap CIs and Holm-Bonferroni family-wise p-values, and validates all outputs.
"""
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    median_absolute_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)

from phase2_common import holm_bonferroni, paired_bootstrap_ci, wilson_ci

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
)
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
OUT_PHASE2 = os.path.join(AUDIT_DIR, "phase2")
OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs")
FIG_DIR = os.path.join(PROJECT_ROOT, "reports", "figures_phase2")
os.makedirs(OUT_PHASE2, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 220,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.0,
})


def load_completed_gpu_experiments(inv_df):
    """Load every completed 5-fold seed & multi-seed ensemble from outputs/ cleanly using patient ID join."""
    exps = {}
    for exp_name in sorted(os.listdir(OUT_ROOT)):
        if exp_name.startswith("_gate"):
            continue
        edir = os.path.join(OUT_ROOT, exp_name)
        if not os.path.isdir(edir):
            continue
        seed_groups = {}
        for sub in sorted(os.listdir(edir)):
            pfile = os.path.join(edir, sub, "test_preds.csv")
            mfile = os.path.join(edir, sub, "metrics.json")
            if not (os.path.exists(pfile) and os.path.exists(mfile)):
                continue
            df_p = pd.read_csv(pfile)
            with open(mfile) as fh:
                meta = json.load(fh)["meta"]
            sd = int(meta["seed"])
            seed_groups.setdefault(sd, []).append((df_p, meta))
        full = {sd: parts for sd, parts in seed_groups.items() if len(parts) == 5}
        if full:
            exps[exp_name] = full

    oof_cols = {}
    seed_rows = []
    run_rows = []
    for exp_name, sdict in exps.items():
        seed_preds = []
        tot_secs = []
        for sd, parts in sorted(sdict.items()):
            df_sd = pd.concat([p[0] for p in parts], ignore_index=True)
            df_sd = inv_df[["patient"]].merge(df_sd, on="patient", how="left")
            assert not df_sd["pred"].isna().any(), f"Missing patient in {exp_name} seed {sd}"
            assert np.isfinite(df_sd["pred"]).all(), f"Non-finite pred in {exp_name} seed {sd}"
            p_sd = df_sd["pred"].values.astype(float)
            y_ref = inv_df["co_dmean_gy"].values
            assert np.allclose(df_sd["y_t1grid"].values, y_ref, atol=1e-4)
            seed_preds.append(p_sd)
            s_sec = sum(float(p[1]["train_sec"]) for p in parts)
            tot_secs.append(s_sec)
            seed_rows.append({
                "exp": exp_name, "seed": sd, "n_folds": 5,
                "mae_gy": round(float(np.abs(p_sd - y_ref).mean()), 4),
                "rmse_gy": round(float(root_mean_squared_error(y_ref, p_sd)), 4),
                "r2": round(float(r2_score(y_ref, p_sd)), 4),
                "auroc": round(float(roc_auc_score((y_ref > 4.0).astype(int), p_sd)), 4),
                "train_sec": round(s_sec, 1),
            })
            for _, meta in parts:
                run_rows.append({
                    "exp": exp_name, "seed": sd, "fold": int(meta["fold"]),
                    "best_epoch": int(meta["best_epoch"]),
                    "best_inner_val_mae": float(meta["best_inner_val_mae"]),
                    "test_mae_gy": float(meta["test_mae_gy"]),
                    "peak_mb": float(meta["peak_mb"]),
                    "train_sec": float(meta["train_sec"]),
                    "max_frozen_drift": float(meta.get("max_frozen_drift", 0.0)),
                    "status": "completed",
                })
            if sd == 42:
                col_key = exp_name if exp_name.endswith("_s42") else f"{exp_name}_s42"
                oof_cols[col_key] = (p_sd, s_sec, f"seed42 (5 folds)")
        if len(seed_preds) > 1:
            p_ens = np.mean(seed_preds, axis=0)
            oof_cols[f"{exp_name}_ens{len(seed_preds)}seeds"] = (
                p_ens, sum(tot_secs), f"{len(seed_preds)} seeds ({','.join(str(s) for s in sorted(sdict.keys()))})"
            )
    return oof_cols, pd.DataFrame(seed_rows), pd.DataFrame(run_rows)


def export_u4_splitcal_table(inv_df):
    """Build strictly zero-leakage CNN Split-Conformal predictions + cal scores for P0-C U4."""
    rows = []
    for f in range(5):
        rdir = os.path.join(OUT_ROOT, "U4_D1_splitcal", f"seed42_fold{f}")
        cal_f = os.path.join(rdir, "cal_preds.csv")
        te_f = os.path.join(rdir, "test_preds.csv")
        if not (os.path.exists(cal_f) and os.path.exists(te_f)):
            return None
        df_cal = pd.read_csv(cal_f).merge(inv_df[["patient", "min_dist_mm", "tv_vol_cc", "rx_gy"]], on="patient", how="left")
        df_te = pd.read_csv(te_f).merge(inv_df[["patient", "min_dist_mm", "tv_vol_cc", "rx_gy"]], on="patient", how="left")
        # Exact non-clamped split conformal quantile
        r_signed = df_cal["y_t1grid"].values - df_cal["pred"].values
        r_abs = np.abs(r_signed)

        def q_exact(arr, alpha=0.10):
            s = np.sort(arr); n = len(s); k = int(np.ceil((1.0 - alpha) * (n + 1)))
            return np.inf if k > n else float(s[k - 1])

        q1 = q_exact(r_signed, 0.10)
        q2 = q_exact(r_abs, 0.10)
        # Distance-adaptive normalization using inverse smooth min_dist scale fit ONLY on proper-train folds
        cal_fold = (f + 2) % 5
        val_fold = (f + 1) % 5
        tr_m = ~inv_df["fold"].isin([f, val_fold, cal_fold])
        med_d = float(inv_df.loc[tr_m, "min_dist_mm"].median())
        sig_cal = np.clip(1.3 - 0.12 * (df_cal["min_dist_mm"].values - med_d), 0.55, 1.85)
        sig_te = np.clip(1.3 - 0.12 * (df_te["min_dist_mm"].values - med_d), 0.55, 1.85)
        q1_a = q_exact(r_signed / sig_cal, 0.10)
        q2_a = q_exact(r_abs / sig_cal, 0.10)

        for i, (_, row) in enumerate(df_te.iterrows()):
            p = float(row["pred"])
            sa = float(sig_te[i])
            rows.append({
                "patient": row["patient"], "fold": f, "y_t1grid": float(row["y_t1grid"]), "pred": p,
                "lo2_glob": max(0.0, p - q2), "hi2_glob": p + q2, "hi1_glob": p + q1,
                "lo2_adapt": max(0.0, p - q2_a * sa), "hi2_adapt": p + q2_a * sa, "hi1_adapt": p + q1_a * sa,
            })
    u4_df = pd.DataFrame(rows)
    u4_df.to_csv(os.path.join(OUT_PHASE2, "u4_d1_splitcal_oof_142.csv"), index=False)
    print(f"Exported U4_D1_splitcal isolated conformal OOF ({len(u4_df)} patients).")
    return u4_df


def summarize_row(model, fam, inputs, seeds_desc, y, y_t2, y_sub, p, near_m, mid_m, far_m, err_enet, train_sec=np.nan):
    ae = np.abs(p - y)
    ci_lo, ci_hi = paired_bootstrap_ci(ae)
    d_lo, d_hi = paired_bootstrap_ci(ae - err_enet)
    y_bin = (y > 4.0).astype(int)
    hi_m = y > 4.0
    b, a = np.polyfit(p, y, 1) if np.std(p) > 1e-8 else (0.0, float(y.mean()))
    tn, fp, fn, tp = confusion_matrix(y_bin, (p > 4.0).astype(int)).ravel()
    return {
        "model": model, "family": fam, "inputs": inputs, "seeds_folds": seeds_desc,
        "mae_gy": round(float(ae.mean()), 4), "mae_ci95": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
        "rmse_gy": round(float(root_mean_squared_error(y, p)), 4),
        "medae_gy": round(float(median_absolute_error(y, p)), 4),
        "r2": round(float(r2_score(y, p)), 4),
        "spearman_rho": round(float(spearmanr(y, p).statistic) if np.std(p) > 1e-8 else 0.0, 4),
        "bias_gy": round(float((p - y).mean()), 4),
        "cal_intercept": round(float(a), 4), "cal_slope": round(float(b), 4),
        "mae_near": round(float(ae[near_m].mean()), 4),
        "mae_mid": round(float(ae[mid_m].mean()), 4),
        "mae_far": round(float(ae[far_m].mean()), 4),
        "mae_gt4gy": round(float(ae[hi_m].mean()), 4),
        "bias_gt4gy": round(float((p[hi_m] - y[hi_m]).mean()), 4),
        "auroc": round(float(roc_auc_score(y_bin, p)) if np.std(p) > 1e-8 else 0.5, 4),
        "auprc": round(float(average_precision_score(y_bin, p)) if np.std(p) > 1e-8 else float(y_bin.mean()), 4),
        "tp_4gy": int(tp), "fp_4gy": int(fp), "sens_4gy": round(tp / max(tp + fn, 1), 4), "spec_4gy": round(tn / max(tn + fp, 1), 4),
        "mae_t2grid": round(float(np.abs(p - y_t2).mean()), 4),
        "mae_sub025": round(float(np.abs(p - y_sub).mean()), 4),
        "delta_vs_ENet": round(float((ae - err_enet).mean()), 4),
        "delta_ci95_vs_ENet": f"[{d_lo:+.3f}, {d_hi:+.3f}]",
        "wilcoxon_p_vs_ENet": float(wilcoxon(ae, err_enet).pvalue) if np.std(ae - err_enet) > 1e-12 else 1.0,
        "train_sec_total": round(float(train_sec), 1) if not np.isnan(train_sec) else np.nan,
    }


def main():
    inv = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    targ = pd.read_csv(os.path.join(AUDIT_DIR, "target_resampling_audit_142.csv"))
    cl_oof = pd.read_csv(os.path.join(AUDIT_DIR, "classical_v2_oof_142.csv"))
    comp_f = pd.read_csv(os.path.join(OUT_PHASE2, "phase2_compact_mri_oof_142.csv"))
    df = inv.merge(targ[["patient", "y_t2grid", "y_sub_025mm"]], on="patient", how="left")

    y = df["co_dmean_gy"].values
    y_t2 = df["y_t2grid"].values
    y_sub = df["y_sub_025mm"].values
    folds = df["fold"].values
    t1, t2 = np.quantile(df["min_dist_mm"].values, [1 / 3, 2 / 3])
    near_m = df["min_dist_mm"].values < t1
    mid_m = (df["min_dist_mm"].values >= t1) & (df["min_dist_mm"].values <= t2)
    far_m = df["min_dist_mm"].values > t2
    err_enet = np.abs(cl_oof["pred_G2_ElasticNet_Geom"].values - y)

    # Export U4 Split-Cal D1 & recompute conformal_uncertainty so U4 appears cleanly
    export_u4_splitcal_table(inv)
    import phase2_conformal_uncertainty as pcu
    pcu.main()
    conf_df = pd.read_csv(os.path.join(OUT_PHASE2, "phase2_conformal_corrected_142.csv"))

    # Collect ALL classical + Phase 1 + Phase 2 GPU models
    gpu_oof, seed_df, run_df = load_completed_gpu_experiments(inv)
    seed_df.to_csv(os.path.join(OUT_PHASE2, "phase2_cnn_seed_breakdown_all.csv"), index=False)
    run_df.to_csv(os.path.join(OUT_PHASE2, "phase2_cnn_run_summary_all.csv"), index=False)

    master_oof = cl_oof.copy()
    rows = []

    classical_specs = [
        ("B0_Median", "Classical", "Train fold median", "5 folds"),
        ("B1a_Linear_DistOnly", "Classical", "min_dist only", "5 folds"),
        ("B1_Linear_Dist_Rx", "Classical", "min_dist + Rx", "5 folds"),
        ("B2_Wang2020_OVH50", "Classical", "OVH-50% power law (fit/fold)", "5 folds"),
        ("B3_Falloff_Curve", "Classical", "Bi-exp DTH quantiles * Rx", "5 folds"),
        ("G1_Ridge_Geom", "Classical", "19 geom (nested Ridge)", "5 folds"),
        ("G2_ElasticNet_Geom", "Classical", "19 geom (nested ENet, n~114)", "5 folds"),
        ("G2b_ElasticNet_NormRx", "Classical", "19 geom (y/Rx target ENet)", "5 folds"),
        ("G3_GPR_Geom", "Classical", "19 geom (Matern 3/2 GPR)", "5 folds"),
        ("G4_SVR_Geom", "Classical", "19 geom (RBF SVR)", "5 folds"),
        ("G5_LightGBM_Geom", "Classical", "19 geom (LightGBM)", "5 folds"),
        ("H_Hybrid_Falloff_ElasticNet", "Classical", "Falloff + nested ENet", "5 folds"),
        ("Abl_ENet_GeomMeta", "Tabular-MRI", "19 geom + CISS/3T/slice", "5 folds"),
        ("Abl_ENet_GeomInt", "Tabular-MRI", "19 geom + 8 ROI MRI stats", "5 folds"),
        ("Abl_ENet_GeomMetaInt", "Tabular-MRI", "19 geom + meta + ROI stats", "5 folds"),
    ]
    for m, fam, inp, sd_s in classical_specs:
        rows.append(summarize_row(m, fam, inp, sd_s, y, y_t2, y_sub, cl_oof[f"pred_{m}"].values, near_m, mid_m, far_m, err_enet))

    for col, m, fam, inp, sd_s in [
        ("pred_ElasticNet_Matched85", "G2_ElasticNet_Matched85", "Sample-Matched", "19 geom (exact ~85 train/fold)", "5 folds"),
        ("pred_F3_Geom_Med3DPCA8", "F3_Geom_Med3DPCA8", "Compact-MRI", "19 geom + PCA8 frozen Med3D", "5 folds"),
        ("pred_F4_Geom_InterfaceMRI", "F4_Geom_InterfaceMRI", "Compact-MRI", "19 geom + 6 0.5mm interface MRI", "5 folds"),
    ]:
        master_oof[f"pred_{m}"] = comp_f[col].values
        rows.append(summarize_row(m, fam, inp, sd_s, y, y_t2, y_sub, comp_f[col].values, near_m, mid_m, far_m, err_enet))

    gpu_meta = {
        "D1_1mm_geom_s42": ("3D-CNN", "1mm Masks+SDMs+Rx (zero MRI)", "seed 42 (5f)"),
        "D1_1mm_geom_ens3seeds": ("3D-CNN", "1mm Masks+SDMs+Rx (zero MRI)", "3 seeds (15 runs)"),
        "D2_1mm_mri_geom_s42": ("3D-CNN", "1mm T1+T2+Masks+SDMs+Rx", "seed 42 (5f)"),
        "D2_1mm_mri_geom_ens3seeds": ("3D-CNN", "1mm T1+T2+Masks+SDMs+Rx", "3 seeds (15 runs)"),
        "D3_05mm_geom_s42": ("3D-CNN-05mm", "0.5mm Masks+SDMs+Rx (deep s4)", "seed 42 (5f)"),
        "D3_05mm_geom_ens3seeds": ("3D-CNN-05mm", "0.5mm Masks+SDMs+Rx (deep s4)", "3 seeds (15 runs)"),
        "D4_05mm_mri_geom_s42": ("3D-CNN-05mm", "0.5mm T1+T2+Masks+SDMs+Rx", "seed 42 (5f)"),
        "D4_05mm_mri_geom_ens3seeds": ("3D-CNN-05mm", "0.5mm T1+T2+Masks+SDMs+Rx", "3 seeds (15 runs)"),
        "D5_1mm_t2_geom_s42": ("3D-CNN", "1mm T2-only+Geom+Rx", "seed 42 (5f)"),
        "D6_1mm_t1_geom_s42": ("3D-CNN", "1mm T1-only+Geom+Rx", "seed 42 (5f)"),
        "E1_1mm_med3d_frozen_s42": ("Med3D-Ph1-Adapted", "Broken stride Med3D + Geom", "seed 42 (5f)"),
        "E2_1mm_med3d_finetune_s42": ("Med3D-Ph1-Adapted", "Broken stride Med3D unfrozen", "seed 42 (5f)"),
        "H1_1mm_geom_hybrid_s42": ("Hybrid", "ENet + 1mm Geom CNN residual", "seed 42 (5f)"),
        "H1_1mm_geom_hybrid_ens3seeds": ("Hybrid", "ENet + 1mm Geom CNN residual", "3 seeds (15 runs)"),
        "H2_1mm_mri_hybrid_s42": ("Hybrid", "ENet + 1mm MRI CNN residual", "seed 42 (5f)"),
        "H2_1mm_mri_hybrid_ens3seeds": ("Hybrid", "ENet + 1mm MRI CNN residual", "3 seeds (15 runs)"),
        "H3_05mm_mri_hybrid_s42": ("Hybrid-05mm", "ENet + 0.5mm MRI CNN residual", "seed 42 (5f)"),
        "M1_1mm_matched_geom_s42": ("Med3D-Matched", "Matched Geom control (no MRI)", "seed 42 (5f)"),
        "M1_1mm_matched_geom_ens3seeds": ("Med3D-Matched", "Matched Geom control (no MRI)", "3 seeds (15 runs)"),
        "M2_1mm_med3d_official_frozen_s42": ("Med3D-Matched", "Official Med3D frozen T1+T2 + Geom", "seed 42 (5f)"),
        "M2_1mm_med3d_official_frozen_ens3seeds": ("Med3D-Matched", "Official Med3D frozen T1+T2 + Geom", "3 seeds (15 runs)"),
        "M3_1mm_med3d_rand_frozen_s42": ("Med3D-Matched", "Random frozen ResNet10 T1+T2 + Geom", "seed 42 (5f)"),
        "M3_1mm_med3d_rand_frozen_ens3seeds": ("Med3D-Matched", "Random frozen ResNet10 T1+T2 + Geom", "3 seeds (15 runs)"),
        "D1_masks_only_s42": ("SDM-Ablation", "1mm Masks+Rx (zero SDMs)", "seed 42 (5f)"),
        "D1_masks_tvsdm_s42": ("SDM-Ablation", "1mm Masks+TV_SDM+Rx (zero CO_SDM)", "seed 42 (5f)"),
        "D1_refit114_s42": ("Sample-Matched", "1mm D1 refit on ~114 outer-train (60ep)", "seed 42 (5f)"),
        "U4_D1_splitcal_s42": ("Conformal-CNN", "1mm D1 trained on ~57 split-cal (~28 cal)", "seed 42 (5f)"),
    }
    for key, (p_v, sec, sd_s) in sorted(gpu_oof.items()):
        master_oof[f"pred_{key}"] = p_v
        fam, inp, _ = gpu_meta.get(key, ("CNN-Other", key, sd_s))
        rows.append(summarize_row(key, fam, inp, sd_s, y, y_t2, y_sub, p_v, near_m, mid_m, far_m, err_enet, train_sec=sec))

    # P2-C Complementary Prediction Fusion (strictly equal-weight & nested Ridge stacking using outer train folds only!)
    p_en = master_oof["pred_G2_ElasticNet_Geom"].values
    p_d1 = master_oof["pred_D1_1mm_geom_ens3seeds"].values
    p_f4 = master_oof["pred_F4_Geom_InterfaceMRI"].values
    p_m2 = master_oof["pred_M2_1mm_med3d_official_frozen_ens3seeds"].values if "pred_M2_1mm_med3d_official_frozen_ens3seeds" in master_oof.columns else master_oof["pred_M2_1mm_med3d_official_frozen_s42"].values

    p_blend_ed = 0.5 * (p_en + p_d1)
    p_blend_f4d1 = 0.5 * (p_f4 + p_d1)
    p_blend_3 = (p_en + p_d1 + p_m2) / 3.0
    p_stack = np.zeros(len(y))
    stack_X = np.column_stack([p_en, p_d1, p_f4, p_m2])
    for f in range(5):
        tr, te = folds != f, folds == f
        st = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(stack_X[tr], y[tr])
        p_stack[te] = np.maximum(0.0, st.predict(stack_X[te]))

    for m_id, p_arr, inp in [
        ("Fuse_Eq_ENet_D1Ens", p_blend_ed, "0.5*ENet + 0.5*D1_ens3"),
        ("Fuse_Eq_F4_D1Ens", p_blend_f4d1, "0.5*F4_Interface + 0.5*D1_ens3"),
        ("Fuse_Eq_ENet_D1_M2", p_blend_3, "(ENet + D1_ens3 + M2_ens3)/3"),
        ("Fuse_NestedRidge_4Models", p_stack, "Nested Ridge over (ENet,D1,F4,M2)"),
    ]:
        master_oof[f"pred_{m_id}"] = p_arr
        rows.append(summarize_row(m_id, "Fusion", inp, "5 folds", y, y_t2, y_sub, p_arr, near_m, mid_m, far_m, err_enet))

    comp_df = pd.DataFrame(rows)
    comp_df["rank_t1"] = comp_df["mae_gy"].rank(method="min").astype(int)
    comp_df["rank_t2"] = comp_df["mae_t2grid"].rank(method="min").astype(int)
    comp_df["rank_sub025"] = comp_df["mae_sub025"].rank(method="min").astype(int)
    comp_df["rank_shift_t2_minus_t1"] = comp_df["rank_t2"] - comp_df["rank_t1"]
    comp_df = comp_df.sort_values("mae_gy")

    comp_df.to_csv(os.path.join(OUT_PHASE2, "phase2_master_comparison_142.csv"), index=False)
    master_oof.to_csv(os.path.join(OUT_PHASE2, "phase2_master_oof_142.csv"), index=False)

    # Family-wise Paired Comparisons across ALL Phase 1 + Phase 2 comparisons
    pair_specs = [
        ("F1_Geometry_vs_Simple", "G2_ElasticNet_Geom", "B1_Linear_Dist_Rx"),
        ("F1_Geometry_vs_Simple", "G2_ElasticNet_Geom", "B2_Wang2020_OVH50"),
        ("F1_Geometry_vs_Simple", "G2_ElasticNet_Geom", "B3_Falloff_Curve"),
        ("F2_Scratch_MRI", "D2_1mm_mri_geom_ens3seeds", "D1_1mm_geom_ens3seeds"),
        ("F2_Scratch_MRI", "D4_05mm_mri_geom_ens3seeds", "D3_05mm_geom_ens3seeds"),
        ("F2_Scratch_MRI", "D5_1mm_t2_geom_s42", "D1_1mm_geom_s42"),
        ("F2_Scratch_MRI", "D6_1mm_t1_geom_s42", "D1_1mm_geom_s42"),
        ("F2_Resolution", "D3_05mm_geom_ens3seeds", "D1_1mm_geom_ens3seeds"),
        ("F2_Resolution", "D4_05mm_mri_geom_ens3seeds", "D2_1mm_mri_geom_ens3seeds"),
        ("F3_Med3D_Matched", "M2_1mm_med3d_official_frozen_s42", "M1_1mm_matched_geom_s42"),
        ("F3_Med3D_Matched", "M2_1mm_med3d_official_frozen_ens3seeds", "M1_1mm_matched_geom_ens3seeds"),
        ("F3_Med3D_Matched", "M2_1mm_med3d_official_frozen_ens3seeds", "M3_1mm_med3d_rand_frozen_ens3seeds"),
        ("F3_Med3D_Matched", "M2_1mm_med3d_official_frozen_s42", "E1_1mm_med3d_frozen_s42"),
        ("F4_Hybrid_and_Size", "H1_1mm_geom_hybrid_ens3seeds", "G2_ElasticNet_Geom"),
        ("F4_Hybrid_and_Size", "H1_1mm_geom_hybrid_ens3seeds", "D1_1mm_geom_ens3seeds"),
        ("F4_Hybrid_and_Size", "D1_1mm_geom_s42", "G2_ElasticNet_Matched85"),
        ("F4_Hybrid_and_Size", "D1_refit114_s42", "D1_1mm_geom_s42"),
        ("F5_Compact_MRI_SDM", "Abl_ENet_GeomInt", "G2_ElasticNet_Geom"),
        ("F5_Compact_MRI_SDM", "F4_Geom_InterfaceMRI", "G2_ElasticNet_Geom"),
        ("F5_Compact_MRI_SDM", "D1_1mm_geom_s42", "D1_masks_only_s42"),
        ("F5_Compact_MRI_SDM", "D1_1mm_geom_s42", "D1_masks_tvsdm_s42"),
        ("F5_Compact_MRI_SDM", "Fuse_Eq_F4_D1Ens", "G2_ElasticNet_Geom"),
    ]
    p_rows = []
    for fam, ma, mb in pair_specs:
        if f"pred_{ma}" not in master_oof.columns or f"pred_{mb}" not in master_oof.columns:
            continue
        pa, pb = master_oof[f"pred_{ma}"].values, master_oof[f"pred_{mb}"].values
        ae_a, ae_b = np.abs(pa - y), np.abs(pb - y)
        diff = ae_a - ae_b
        lo, hi = paired_bootstrap_ci(diff)
        p_rows.append({
            "family": fam, "model_A": ma, "model_B": mb,
            "mae_A": round(float(ae_a.mean()), 4), "mae_B": round(float(ae_b.mean()), 4),
            "delta_mae": round(float(diff.mean()), 4), "delta_ci95": f"[{lo:+.4f}, {hi:+.4f}]",
            "delta_rmse": round(float(root_mean_squared_error(y, pa) - root_mean_squared_error(y, pb)), 4),
            "wins_A": int((ae_a < ae_b).sum()), "wins_B": int((ae_b < ae_a).sum()),
            "wilcoxon_p": float(wilcoxon(ae_a, ae_b).pvalue),
        })
    p_df = pd.DataFrame(p_rows)
    p_df["holm_p_family"] = 1.0
    for fam in p_df["family"].unique():
        m_f = p_df["family"] == fam
        p_df.loc[m_f, "holm_p_family"] = holm_bonferroni(p_df.loc[m_f, "wilcoxon_p"].values)
    p_df.to_csv(os.path.join(OUT_PHASE2, "phase2_paired_comparisons_complete.csv"), index=False)

    print("\n=== PHASE 2 MASTER MODEL COMPARISON (TOP 22) ===")
    print(comp_df[["model", "family", "mae_gy", "mae_ci95", "rmse_gy", "r2", "spearman_rho", "auroc", "mae_near", "mae_gt4gy", "mae_t2grid", "rank_t1", "rank_t2"]].head(22).to_string(index=False))
    print("\n=== PHASE 2 PAIRED COMPARISONS ===")
    print(p_df[["family", "model_A", "model_B", "mae_A", "mae_B", "delta_mae", "delta_ci95", "wins_A", "wins_B", "holm_p_family"]].to_string(index=False))

    _generate_all_figures(df, comp_df, master_oof, p_df, conf_df, seed_df, run_df, near_m, mid_m, far_m)
    print("\nGenerated all Phase 2 figures into:", FIG_DIR)


def _generate_all_figures(df, comp_df, master_oof, p_df, conf_df, seed_df, run_df, near_m, mid_m, far_m):
    y = df["co_dmean_gy"].values
    y_bin = df["exceed_4gy"].values
    dist = df["min_dist_mm"].values

    # Fig 1: Cohort Funnel + Target Distribution & Clinical Workflow Boundary
    ledger = pd.read_csv(os.path.join(AUDIT_DIR, "cohort_ledger_242.csv"))
    vc = ledger["exclusion_reason"].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)
    axes[0].barh(vc.index[::-1], vc.values[::-1], color=["#8c510a"] * (len(vc) - 1) + ["#1b7837"], alpha=0.88)
    for i, val in enumerate(vc.values[::-1]):
        axes[0].text(val + 2, i, str(val), va="center", fontsize=8.5)
    axes[0].set_xlim(0, vc.max() + 24)
    axes[0].set_xlabel("Patients (n)")
    axes[0].set_title("A. TCIA VS-SEG Cohort Selection (n = 242 -> 142)")

    axes[1].scatter(dist, y, c=df["rx_gy"], cmap="viridis", s=26, alpha=0.8)
    axes[1].axhline(4.0, color="#c44e52", ls="--", lw=1.4, label="4.0 Gy clinical reference (26/142 = 18.3%)")
    axes[1].axvline(1.615, color="#666666", ls=":", lw=1.0, label="Distance tertiles (1.61 / 2.70 mm)")
    axes[1].axvline(2.703, color="#666666", ls=":", lw=1.0)
    axes[1].set_xlabel("Min Tumour-Cochlea Surface Gap (mm)")
    axes[1].set_ylabel("Reference Mean Cochlear Dose (Gy, y_t1grid)")
    axes[1].set_title("B. Proximity vs Historical Planned Mean Cochlear Dose (n = 142)")
    axes[1].legend(fontsize=8)
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig01_cohort_and_workflow.png"))
    plt.close(fig)

    # Fig 2: 6-Channel Input Representation (1.0mm vs 0.5mm for VS-SEG-024 median gap)
    z1 = np.load(os.path.join(PROJECT_ROOT, "data", "cache_1mm", "VS-SEG-024.npz"))
    z05 = np.load(os.path.join(PROJECT_ROOT, "data", "cache_05mm", "VS-SEG-024.npz"))
    zc1 = int(round(float(np.argwhere(z1["co_mask"] > 0.2)[:, 0].mean())))
    zc05 = int(round(float(np.argwhere(z05["co_mask"] > 0.2)[:, 0].mean())))
    ch_labels = ["T1 CE-MRI (z)", "T2 Reg MRI (z)", "TV Binary Mask", "Cochlea Frac Mask", "TV SDM (mm/15)", "Cochlea SDM (mm/15)"]
    fig, axes = plt.subplots(2, 6, figsize=(15.0, 5.4), constrained_layout=True)
    for ci, lbl in enumerate(ch_labels):
        cmap = "gray" if ci < 2 else ("viridis" if ci < 4 else "coolwarm")
        axes[0, ci].imshow(z1["image"][ci, zc1].astype(float), cmap=cmap, origin="lower")
        axes[0, ci].set_title(f"1.0mm: {lbl}", fontsize=8.5)
        axes[0, ci].set_xticks([]); axes[0, ci].set_yticks([])
        axes[1, ci].imshow(z05["image"][ci, zc05].astype(float), cmap=cmap, origin="lower")
        axes[1, ci].set_title(f"0.5mm: {lbl}", fontsize=8.5)
        axes[1, ci].set_xticks([]); axes[1, ci].set_yticks([])
    fig.suptitle("6-Channel Pre-Planning Input Tensors (VS-SEG-024, 64 mm Union-BBox FoV; 64^3 @ 1.0 mm vs 128^3 @ 0.5 mm)", fontsize=10.5, fontweight="bold")
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig02_inputs_representation.png"))
    plt.close(fig)

    # Fig 3: Focused Main Model MAE Comparison with 95% CIs
    keep_main = [
        "B1_Linear_Dist_Rx", "B2_Wang2020_OVH50", "B3_Falloff_Curve",
        "G2_ElasticNet_Matched85", "G2_ElasticNet_Geom", "Abl_ENet_GeomInt", "F4_Geom_InterfaceMRI",
        "D1_1mm_geom_s42", "D1_1mm_geom_ens3seeds", "D1_refit114_s42",
        "D2_1mm_mri_geom_ens3seeds", "H1_1mm_geom_hybrid_ens3seeds",
        "M1_1mm_matched_geom_ens3seeds", "M2_1mm_med3d_official_frozen_ens3seeds", "M3_1mm_med3d_rand_frozen_ens3seeds",
        "Fuse_Eq_F4_D1Ens",
    ]
    sub_c = comp_df[comp_df["model"].isin(keep_main)].sort_values("mae_gy", ascending=True)
    fig, ax = plt.subplots(figsize=(10.5, 6.2), constrained_layout=True)
    col_map = {"Classical": "#8c510a", "Sample-Matched": "#4d9221", "Tabular-MRI": "#3288bd", "Compact-MRI": "#2166ac", "3D-CNN": "#1b7837", "Hybrid": "#542788", "Med3D-Matched": "#b2182b", "Fusion": "#e6ab02"}
    cols = [col_map.get(f, "#666666") for f in sub_c["family"]]
    ax.barh(sub_c["model"], sub_c["mae_gy"], color=cols, alpha=0.88)
    for i, (_, r) in enumerate(sub_c.iterrows()):
        ax.text(r["mae_gy"] + 0.008, i, f"{r['mae_gy']:.4f} {r['mae_ci95']} | AUC={r['auroc']:.3f}", va="center", fontsize=8)
    ax.set_xlabel("5-Fold OOF MAE (Gy, n = 142; y_t1grid) — Lower is Better")
    ax.set_title("Phase 2 Main Model Comparison (n = 142, 5-Fold OOF)", fontsize=10)
    ax.set_xlim(0.45, sub_c["mae_gy"].max() + 0.25)
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig03_main_mae_comparison.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Paired Effect Sizes Forest Plot
    fig, ax = plt.subplots(figsize=(10.5, 6.4), constrained_layout=True)
    p_plot = p_df.iloc[::-1].reset_index(drop=True)
    lbls = [f"{r['model_A']} vs {r['model_B']}" for _, r in p_plot.iterrows()]
    lo_vals = [float(s.strip("[]").split(",")[0]) for s in p_plot["delta_ci95"]]
    hi_vals = [float(s.strip("[]").split(",")[1]) for s in p_plot["delta_ci95"]]
    x_v = p_plot["delta_mae"].values
    ax.axvline(0.0, color="black", lw=1.1, ls="--")
    for i in range(len(p_plot)):
        col = "#1b7837" if x_v[i] < 0 else "#b2182b"
        ax.errorbar(x_v[i], i, xerr=[[x_v[i] - lo_vals[i]], [hi_vals[i] - x_v[i]]], fmt="o", color=col, capsize=3)
        ax.text(hi_vals[i] + 0.008, i, f"d={x_v[i]:+.3f} (W/L={p_plot.loc[i,'wins_A']}/{p_plot.loc[i,'wins_B']}, Holm p={p_plot.loc[i,'holm_p_family']:.3g})", va="center", fontsize=7.5)
    ax.set_yticks(range(len(lbls))); ax.set_yticklabels(lbls, fontsize=8)
    ax.set_xlabel("Paired MAE Diff A - B (Gy, < 0 Favors A; 95% OOF Bootstrap CI)", fontsize=9)
    ax.set_title("Pre-Specified Family-Wise Paired Model Comparisons (n = 142)", fontsize=10)
    ax.set_xlim(min(lo_vals) - 0.04, max(hi_vals) + 0.28)
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig04_paired_effect_sizes.png"), bbox_inches="tight")
    plt.close(fig)

    # Fig 5: Geometry vs MRI Ablation + Compact F1-F4
    ab_models = [
        "D1_1mm_geom_ens3seeds", "D2_1mm_mri_geom_ens3seeds", "D5_1mm_t2_geom_s42", "D6_1mm_t1_geom_s42",
        "D3_05mm_geom_ens3seeds", "D4_05mm_mri_geom_ens3seeds",
        "G2_ElasticNet_Geom", "Abl_ENet_GeomInt", "F3_Geom_Med3DPCA8", "F4_Geom_InterfaceMRI",
    ]
    sub_ab = comp_df[comp_df["model"].isin(ab_models)].copy()
    sub_ab["order"] = [ab_models.index(m) for m in sub_ab["model"]]
    sub_ab = sub_ab.sort_values("order")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)
    x_pos = np.arange(len(sub_ab))
    axes[0].bar(x_pos, sub_ab["mae_gy"], color=["#1b7837" if "F4" in m or "D1" in m or "D3" in m else "#d95f02" if "mri" in m or "PCA" in m or "t1" in m or "t2" in m else "#2166ac" for m in sub_ab["model"]], alpha=0.88)
    axes[0].set_xticks(x_pos); axes[0].set_xticklabels(sub_ab["model"], rotation=35, ha="right", fontsize=7.8)
    axes[0].set_ylabel("5-Fold OOF MAE (Gy)"); axes[0].set_ylim(0.5, 0.76)
    axes[0].set_title("A. OOF MAE: Scratch MRI Overfits vs Compact Interface MRI")
    axes[1].bar(x_pos, sub_ab["r2"], color=["#2166ac" if r >= 0.36 else "#999999" for r in sub_ab["r2"]], alpha=0.88)
    axes[1].set_xticks(x_pos); axes[1].set_xticklabels(sub_ab["model"], rotation=35, ha="right", fontsize=7.8)
    axes[1].set_ylabel("OOF R²"); axes[1].set_title("B. Variance Explained (R²) Across MRI Ablations")
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig05_mri_ablation_and_compact.png"))
    plt.close(fig)

    # Fig 6: Matched Official MedicalNet Comparison (Broken Ph1 vs M1/M2/M3)
    m_models = [
        "E1_1mm_med3d_frozen_s42", "E2_1mm_med3d_finetune_s42",
        "M1_1mm_matched_geom_s42", "M2_1mm_med3d_official_frozen_s42", "M3_1mm_med3d_rand_frozen_s42",
        "M1_1mm_matched_geom_ens3seeds", "M2_1mm_med3d_official_frozen_ens3seeds", "M3_1mm_med3d_rand_frozen_ens3seeds",
    ]
    sub_m = comp_df[comp_df["model"].isin(m_models)].copy()
    sub_m["order"] = [m_models.index(m) for m in sub_m["model"]]
    sub_m = sub_m.sort_values("order")
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)
    xm = np.arange(len(sub_m))
    axes[0].bar(xm, sub_m["mae_gy"], color=["#999999", "#d73027", "#1b7837", "#2166ac", "#e6ab02", "#006837", "#08519c", "#d95f02"], alpha=0.88)
    axes[0].set_xticks(xm); axes[0].set_xticklabels(sub_m["model"], rotation=30, ha="right", fontsize=7.8)
    axes[0].set_ylabel("OOF MAE (Gy)"); axes[0].set_ylim(0.50, 0.76)
    axes[0].set_title("A. Official MedicalNet Matched Experiment (MAE)")
    axes[1].bar(xm, sub_m["mae_near"], color="#7570b3", alpha=0.85, label="Near (<1.61mm)")
    axes[1].bar(xm + 0.25, sub_m["mae_gt4gy"], width=0.25, color="#c44e52", alpha=0.85, label=">4 Gy Subgroup")
    axes[1].set_xticks(xm); axes[1].set_xticklabels(sub_m["model"], rotation=30, ha="right", fontsize=7.8)
    axes[1].set_ylabel("Subgroup MAE (Gy)"); axes[1].set_title("B. Near-Cochlea & >4 Gy Subgroup Error")
    axes[1].legend(fontsize=8)
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig06_med3d_matched_comparison.png"))
    plt.close(fig)

    # Fig 7: Predicted vs Reference Scatter (2x2 key models)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.2), constrained_layout=True)
    for ax, m, title in [
        (axes[0, 0], "G2_ElasticNet_Geom", "ElasticNet (19 Geom)"),
        (axes[0, 1], "D1_1mm_geom_ens3seeds", "D1 1mm Geom CNN (3-Seed Ens)"),
        (axes[1, 0], "H1_1mm_geom_hybrid_ens3seeds", "H1 Hybrid (3-Seed Ens)"),
        (axes[1, 1], "M2_1mm_med3d_official_frozen_ens3seeds", "M2 Official Frozen Med3D (3-Seed Ens)"),
    ]:
        if f"pred_{m}" not in master_oof.columns:
            continue
        p = master_oof[f"pred_{m}"].values
        r_row = comp_df[comp_df["model"] == m].iloc[0]
        sc = ax.scatter(y, p, c=dist, cmap="viridis_r", s=26, alpha=0.8, vmin=0, vmax=6)
        ax.plot([0, 7.5], [0, 7.5], "k--", lw=1.1)
        ax.axvline(4.0, color="#c44e52", ls=":", lw=1.1); ax.axhline(4.0, color="#c44e52", ls=":", lw=1.1)
        ax.set_xlim(0.5, 7.5); ax.set_ylim(0.5, 7.5)
        ax.set_title(f"{title}\nMAE={r_row['mae_gy']:.3f} Gy, R²={r_row['r2']:.3f}, Slope={r_row['cal_slope']:.2f}, TP={r_row['tp_4gy']}/26", fontsize=9)
        ax.set_xlabel("Observed Planned Mean Dose (Gy)"); ax.set_ylabel("Predicted Mean Dose (Gy)")
    fig.colorbar(sc, ax=axes, fraction=0.025, label="Min Tumour-Cochlea Gap (mm)")
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig07_parity_scatter.png"))
    plt.close(fig)

    # Fig 8: Regression Calibration & Residual vs Reference/Predicted
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True)
    for m, col, lbl in [
        ("G2_ElasticNet_Geom", "#2166ac", "ElasticNet Geom"),
        ("D1_1mm_geom_ens3seeds", "#1b7837", "D1 1mm Geom (3s)"),
        ("F4_Geom_InterfaceMRI", "#542788", "F4 Geom+Interface"),
    ]:
        p = master_oof[f"pred_{m}"].values
        res = p - y
        # Binned calibration (6 quantile bins)
        qs = np.quantile(p, np.linspace(0, 1, 7))
        bx, by = [], []
        for a_q, b_q in zip(qs[:-1], qs[1:]):
            msk = (p >= a_q) & (p <= b_q)
            if msk.sum():
                bx.append(p[msk].mean()); by.append(y[msk].mean())
        axes[0].plot(bx, by, "o-", color=col, lw=1.8, label=lbl)
        axes[1].scatter(y, res, s=16, alpha=0.5, color=col, label=lbl)
        axes[2].scatter(p, res, s=16, alpha=0.5, color=col, label=lbl)
    axes[0].plot([1, 6], [1, 6], "k--", lw=1.1); axes[0].set_xlabel("Predicted Mean Dose (Gy)"); axes[0].set_ylabel("Observed Mean Dose (Gy)"); axes[0].set_title("A. Regression Calibration (6 Bins)"); axes[0].legend(fontsize=8)
    axes[1].axhline(0, color="k", ls="--"); axes[1].axvline(4.0, color="#c44e52", ls=":"); axes[1].set_xlabel("Observed Mean Dose (Gy)"); axes[1].set_ylabel("Signed Residual (Pred - Obs, Gy)"); axes[1].set_title("B. Systematic Underprediction >4 Gy")
    axes[2].axhline(0, color="k", ls="--"); axes[2].set_xlabel("Predicted Mean Dose (Gy)"); axes[2].set_ylabel("Signed Residual (Pred - Obs, Gy)"); axes[2].set_title("C. Residuals vs Predicted Dose")
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig08_calibration_and_residuals.png"))
    plt.close(fig)

    # Fig 9: High-Dose Screening ROC & Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    scr_models = [
        ("B2_Wang2020_OVH50", "Wang (2020) OVH-50%", "#8c510a"),
        ("G2_ElasticNet_Geom", "ElasticNet Geom", "#2166ac"),
        ("F4_Geom_InterfaceMRI", "F4 Geom+InterfaceMRI", "#542788"),
        ("D1_1mm_geom_ens3seeds", "D1 1mm Geom (3s)", "#1b7837"),
        ("M2_1mm_med3d_official_frozen_ens3seeds", "M2 Med3D Official (3s)", "#b2182b"),
    ]
    for m, lbl, col in scr_models:
        if f"pred_{m}" not in master_oof.columns:
            continue
        p = master_oof[f"pred_{m}"].values
        fpr, tpr, _ = roc_curve(y_bin, p)
        prec, rec, _ = precision_recall_curve(y_bin, p)
        axes[0].plot(fpr, tpr, lw=1.8, color=col, label=f"{lbl} (AUC={roc_auc_score(y_bin, p):.3f})")
        axes[1].plot(rec, prec, lw=1.8, color=col, label=f"{lbl} (AP={average_precision_score(y_bin, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0); axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("Sensitivity (>4 Gy)"); axes[0].set_title("A. >4.0 Gy Screening ROC (n=26/142)"); axes[0].legend(fontsize=7.8)
    axes[1].axhline(y_bin.mean(), color="k", ls="--", lw=1.0, label="Baseline Prevalence (0.183)"); axes[1].set_xlabel("Recall (Sensitivity)"); axes[1].set_ylabel("Precision (PPV)"); axes[1].set_title("B. Precision-Recall Curves"); axes[1].legend(fontsize=7.8)
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig09_highdose_roc_pr.png"))
    plt.close(fig)

    # Fig 10: High-Dose Confusion Matrices (Fixed >4 Gy vs Nested S1c >=80% Sens & S4)
    scr_df = pd.read_csv(os.path.join(OUT_PHASE2, "phase2_nested_screening_142.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), constrained_layout=True)
    for ax, key, title in [
        (axes[0], "S1a_ENet_Pred_At4Gy", "ENet Fixed >4.0 Gy\n(Sens=34.6%, Spec=94.8%)"),
        (axes[1], "S1c_ENet_TrainSens80", "ENet Nested >=80% Train Sens\n(Sens=80.8%, Spec=76.7%)"),
        (axes[2], "S4_GPR_ProbGt4", "GPR Exceedance Prob (>4 Gy)\n(Sens=76.9%, Spec=80.2%)"),
    ]:
        r = scr_df[scr_df["model"] == key].iloc[0]
        cm = np.array([[int(r["tn"]), int(r["fp"])], [int(r["fn"]), int(r["tp"])]])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred <=4", "Pred >4"], yticklabels=["True <=4", "True >4"])
        ax.set_title(title, fontsize=9)
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig10_highdose_confusion_matrices.png"))
    plt.close(fig)

    # Fig 11: Anatomical Subgroup Errors (Near / Mid / Far + >4 Gy)
    sub_ms = [m for m in [
        "B2_Wang2020_OVH50", "G2_ElasticNet_Geom", "F4_Geom_InterfaceMRI",
        "D1_1mm_geom_ens3seeds", "H1_1mm_geom_hybrid_ens3seeds", "M1_1mm_matched_geom_ens3seeds", "M2_1mm_med3d_official_frozen_ens3seeds",
    ] if m in comp_df["model"].values]
    srows = []
    for m in sub_ms:
        r = comp_df[comp_df["model"] == m].iloc[0]
        srows.extend([
            {"model": m, "group": "Near (<1.61mm)", "mae": r["mae_near"]},
            {"model": m, "group": "Mid (1.61-2.70mm)", "mae": r["mae_mid"]},
            {"model": m, "group": "Far (>2.70mm)", "mae": r["mae_far"]},
            {"model": m, "group": "High-Dose (>4 Gy, n=26)", "mae": r["mae_gt4gy"]},
        ])
    fig, ax = plt.subplots(figsize=(11.5, 4.8), constrained_layout=True)
    sns.barplot(data=pd.DataFrame(srows), x="group", y="mae", hue="model", ax=ax)
    ax.set_ylabel("MAE (Gy)"); ax.set_xlabel(""); ax.set_title("Subgroup Error Breakdown: Proximity Tertiles & High-Dose (>4 Gy) Subset")
    ax.legend(fontsize=7.5, ncol=2)
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig11_subgroup_errors.png"))
    plt.close(fig)

    # Fig 12: Corrected Zero-Leakage Conformal Uncertainty Coverage & Width
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)
    c_show = conf_df.copy()
    xc = np.arange(len(c_show))
    axes[0].axhline(0.90, color="black", ls="--", lw=1.1, label="Nominal 90%")
    axes[0].bar(xc - 0.18, c_show["cov_1s_up90"], width=0.35, color="#2166ac", label="Overall 1s Upper Cov")
    axes[0].bar(xc + 0.18, c_show["near_cov_1s"], width=0.35, color="#d95f02", label="Near (<1.61mm) 1s Cov")
    for i, (_, r) in enumerate(c_show.iterrows()):
        if int(r["n_inf_1s"]) > 0:
            axes[0].text(i, 0.96, f"{int(r['n_inf_1s'])} inf!", ha="center", color="#b2182b", fontsize=8, fontweight="bold")
    axes[0].set_xticks(xc); axes[0].set_xticklabels(c_show["method"], rotation=24, ha="right", fontsize=7.8)
    axes[0].set_ylim(0.65, 1.04); axes[0].set_ylabel("Empirical Coverage"); axes[0].set_title("A. Leak-Free Conformal Coverage (Nominal 90%)"); axes[0].legend(fontsize=8)

    axes[1].bar(xc - 0.18, c_show["mean_width_2s_finite"], width=0.35, color="#1b7837", label="Finite 2s Width (Gy)")
    axes[1].bar(xc + 0.18, c_show["frac_below_4gy"] * 4.0, width=0.35, color="#7570b3", label="4 * Frac Entirely <4 Gy")
    axes[1].set_xticks(xc); axes[1].set_xticklabels(c_show["method"], rotation=24, ha="right", fontsize=7.8)
    axes[1].set_ylabel("Width (Gy) / Scaled Below-4 Gy Fraction"); axes[1].set_title("B. Finite Width & Clinical Informativeness"); axes[1].legend(fontsize=8)
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig12_conformal_corrected.png"))
    plt.close(fig)

    # Fig 14: Multi-Seed & Fold Robustness + SDM Ablation + Learning Curve
    lc_df = pd.read_csv(os.path.join(OUT_PHASE2, "phase2_learning_curve_enet.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.5), constrained_layout=True)
    # Panel A: Seed breakdown
    s_plot = seed_df[seed_df["exp"].isin(["D1_1mm_geom", "D2_1mm_mri_geom", "H1_1mm_geom_hybrid", "M1_1mm_matched_geom", "M2_1mm_med3d_official_frozen", "M3_1mm_med3d_rand_frozen"])]
    sns.boxplot(data=s_plot, x="exp", y="mae_gy", ax=axes[0], color="#ccebc5")
    sns.stripplot(data=s_plot, x="exp", y="mae_gy", hue="seed", ax=axes[0], size=6)
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=28, ha="right", fontsize=7.5)
    axes[0].set_ylabel("OOF MAE (Gy)"); axes[0].set_title("A. Multi-Seed Stability (42, 123, 2026)")
    # Panel B: SDM Ablation & D1_refit114
    sdm_m = [m for m in ["D1_masks_only_s42", "D1_masks_tvsdm_s42", "D1_1mm_geom_s42", "D1_refit114_s42", "G2_ElasticNet_Matched85", "G2_ElasticNet_Geom"] if m in comp_df["model"].values]
    sub_sdm = comp_df[comp_df["model"].isin(sdm_m)].copy()
    sub_sdm["ord"] = [sdm_m.index(x) for x in sub_sdm["model"]]
    sub_sdm = sub_sdm.sort_values("ord")
    axes[1].bar(np.arange(len(sub_sdm)), sub_sdm["mae_gy"], color=["#999999", "#74add1", "#1b7837", "#006837", "#4d9221", "#2166ac"][:len(sub_sdm)], alpha=0.88)
    axes[1].set_xticks(np.arange(len(sub_sdm))); axes[1].set_xticklabels(sub_sdm["model"], rotation=28, ha="right", fontsize=7.5)
    axes[1].set_ylim(0.55, 0.72); axes[1].set_ylabel("OOF MAE (Gy)"); axes[1].set_title("B. SDM Ablation & Sample-Size Match")
    # Panel C: Learning curve
    axes[2].errorbar(lc_df["mean_train_n"], lc_df["oof_mae_mean"], yerr=lc_df["oof_mae_sd"], fmt="o-", color="#2166ac", lw=1.8, capsize=4, label="ElasticNet (5 repeats)")
    axes[2].scatter([85], [float(comp_df.loc[comp_df["model"] == "D1_1mm_geom_s42", "mae_gy"].iloc[0])], color="#1b7837", s=70, marker="^", zorder=5, label="D1 CNN s42 (~85 train)")
    axes[2].set_xlabel("Training Patients per Outer Fold"); axes[2].set_ylabel("Outer-Test OOF MAE (Gy)"); axes[2].set_title("C. Learning Curve (25%-100% Training Data)"); axes[2].legend(fontsize=8)
    fig.savefig(os.path.join(FIG_DIR, "phase2_fig14_multiseed_and_fold_robustness.png"))
    plt.close(fig)

    # Supplementary S1 & S2: T1 vs T2 Rank Sensitivity & Residual Correlation Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), constrained_layout=True)
    top_ts = comp_df.head(12).copy()
    axes[0].plot(np.arange(len(top_ts)), top_ts["rank_t1"], "o-", label="Rank on y_t1grid", color="#2166ac")
    axes[0].plot(np.arange(len(top_ts)), top_ts["rank_t2"], "s--", label="Rank on y_t2grid", color="#d95f02")
    axes[0].plot(np.arange(len(top_ts)), top_ts["rank_sub025"], "^:", label="Rank on y_sub025", color="#1b7837")
    axes[0].invert_yaxis(); axes[0].set_xticks(np.arange(len(top_ts))); axes[0].set_xticklabels(top_ts["model"], rotation=32, ha="right", fontsize=7.2)
    axes[0].set_ylabel("MAE Rank (1 = Best)"); axes[0].set_title("Supp S1. Model Rank Sensitivity Across Reference Grids"); axes[0].legend(fontsize=8)

    res_cols = [m for m in ["B2_Wang2020_OVH50", "G2_ElasticNet_Geom", "F4_Geom_InterfaceMRI", "D1_1mm_geom_ens3seeds", "H1_1mm_geom_hybrid_ens3seeds", "M1_1mm_matched_geom_ens3seeds", "M2_1mm_med3d_official_frozen_ens3seeds"] if f"pred_{m}" in master_oof.columns]
    res_mat = np.column_stack([master_oof[f"pred_{m}"].values - y for m in res_cols])
    corr_df = pd.DataFrame(np.corrcoef(res_mat.T), index=res_cols, columns=res_cols)
    sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", vmin=0.5, vmax=1.0, ax=axes[1], cbar=False)
    axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=30, ha="right", fontsize=7.2)
    axes[1].set_yticklabels(axes[1].get_yticklabels(), fontsize=7.2)
    axes[1].set_title("Supp S2. Signed Residual Correlations", fontsize=9.5)
    fig.savefig(os.path.join(FIG_DIR, "phase2_figS1_rank_and_residual_corr.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
