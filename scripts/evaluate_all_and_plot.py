#!/usr/bin/env python3
"""Comprehensive multi-model OOF evaluation, statistical significance testing,
conformal uncertainty comparison, distance-tertile breakdown, T2-grid label
sensitivity check, and publication-grade figure generation across classical ML
and trained 3D CNN models.
"""
import glob
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import norm, pearsonr, spearmanr, wilcoxon
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    median_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
)
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs")
FIG_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 240,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.5,
})


def paired_bootstrap_ci(err_a, err_b=None, stat_fn=np.mean, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(err_a)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        vals.append(stat_fn(err_a[idx] if err_b is None else err_a[idx] - err_b[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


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


def delong_roc_test(y_true, s1, s2):
    y_true = np.asarray(y_true, dtype=int)
    pos, neg = y_true == 1, y_true == 0
    m, n = int(pos.sum()), int(neg.sum())
    if m == 0 or n == 0:
        return np.nan, np.nan

    def auc_v(sc):
        sp, sn = sc[pos][:, None], sc[neg][None, :]
        psi = (sp > sn).astype(float) + 0.5 * (sp == sn).astype(float)
        return float(psi.mean()), psi.mean(axis=1), psi.mean(axis=0)

    a1, v10_1, v01_1 = auc_v(np.asarray(s1, float))
    a2, v10_2, v01_2 = auc_v(np.asarray(s2, float))
    s10 = np.cov(v10_1, v10_2)
    s01 = np.cov(v01_1, v01_2)
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    if var <= 1e-12:
        return 0.0, 1.0
    z = (a1 - a2) / np.sqrt(var)
    return float(z), float(2.0 * norm.sf(abs(z)))


def load_cnn_experiments():
    """Collect all completed 5-fold CNN experiments (both single-seed and multi-seed)."""
    exps = {}
    if not os.path.exists(OUT_ROOT):
        return exps
    for exp_name in sorted(os.listdir(OUT_ROOT)):
        if exp_name.startswith("_gate"):
            continue
        exp_dir = os.path.join(OUT_ROOT, exp_name)
        if not os.path.isdir(exp_dir):
            continue
        # Group by seed
        seed_groups = {}
        for sub in sorted(os.listdir(exp_dir)):
            pfile = os.path.join(exp_dir, sub, "test_preds.csv")
            mfile = os.path.join(exp_dir, sub, "metrics.json")
            if not (os.path.exists(pfile) and os.path.exists(mfile)):
                continue
            df_p = pd.read_csv(pfile)
            with open(mfile) as fh:
                meta = json.load(fh)["meta"]
            sd = int(meta["seed"])
            seed_groups.setdefault(sd, []).append((df_p, meta))
        full_seeds = {sd: parts for sd, parts in seed_groups.items() if len(parts) == 5}
        if full_seeds:
            exps[exp_name] = full_seeds
    return exps


def eval_metrics_row(name, y, p, y_bin, near_m, mid_m, far_m, err_b1, err_enet, p_enet, train_sec=np.nan):
    ae = np.abs(p - y)
    ci_lo, ci_hi = paired_bootstrap_ci(ae)
    pr = float(pearsonr(y, p).statistic) if np.std(p) > 1e-8 else 0.0
    sr = float(spearmanr(y, p).statistic) if np.std(p) > 1e-8 else 0.0
    auroc = float(roc_auc_score(y_bin, p)) if np.std(p) > 1e-8 else 0.5
    auprc = float(average_precision_score(y_bin, p)) if np.std(p) > 1e-8 else float(y_bin.mean())
    tn, fp, fn, tp = confusion_matrix(y_bin, (p > 4.0).astype(int)).ravel()
    wp_b1 = float(wilcoxon(ae, err_b1).pvalue)
    wp_en = float(wilcoxon(ae, err_enet).pvalue)
    _, dp_en = delong_roc_test(y_bin, p, p_enet)
    d_en_lo, d_en_hi = paired_bootstrap_ci(ae, err_enet)
    return {
        "model": name,
        "mae_gy": round(float(ae.mean()), 4),
        "mae_ci95": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
        "rmse_gy": round(float(root_mean_squared_error(y, p)), 4),
        "medae_gy": round(float(median_absolute_error(y, p)), 4),
        "r2": round(float(r2_score(y, p)), 4),
        "pearson_r": round(pr, 4),
        "spearman_rho": round(sr, 4),
        "mae_near_gy": round(float(ae[near_m].mean()), 4),
        "mae_mid_gy": round(float(ae[mid_m].mean()), 4),
        "mae_far_gy": round(float(ae[far_m].mean()), 4),
        "auroc_gt4gy": round(auroc, 4),
        "auprc_gt4gy": round(auprc, 4),
        "tp_4gy": int(tp), "fp_4gy": int(fp), "fn_4gy": int(fn), "tn_4gy": int(tn),
        "sens_4gy": round(float(tp / max(tp + fn, 1)), 4),
        "spec_4gy": round(float(tn / max(tn + fp, 1)), 4),
        "delta_vs_ENet": round(float((ae - err_enet).mean()), 4),
        "delta_ci95_vs_ENet": f"[{d_en_lo:+.3f}, {d_en_hi:+.3f}]",
        "wilcoxon_p_vs_ENet": wp_en,
        "delong_p_vs_ENet": dp_en,
        "wilcoxon_p_vs_B1": wp_b1,
        "train_sec_total": round(float(train_sec), 1) if not np.isnan(train_sec) else np.nan,
    }


def main():
    df_inv = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    df_targ = pd.read_csv(os.path.join(AUDIT_DIR, "target_resampling_audit_142.csv"))
    oof_cl = pd.read_csv(os.path.join(AUDIT_DIR, "classical_v2_oof_142.csv"))

    df = df_inv.merge(df_targ[["patient", "y_t2grid", "y_sub_025mm"]], on="patient", how="left")
    y = df["co_dmean_gy"].values
    y_t2 = df["y_t2grid"].values
    y_bin = df["exceed_4gy"].values
    t1, t2 = np.quantile(df["min_dist_mm"].values, [1 / 3, 2 / 3])
    near_m = df["min_dist_mm"].values < t1
    mid_m = (df["min_dist_mm"].values >= t1) & (df["min_dist_mm"].values <= t2)
    far_m = df["min_dist_mm"].values > t2

    err_b1 = np.abs(oof_cl["pred_B1_Linear_Dist_Rx"].values - y)
    p_enet = oof_cl["pred_G2_ElasticNet_Geom"].values
    err_enet = np.abs(p_enet - y)

    rows = []
    # Select representative classical models
    cl_keep = [
        "B0_Median", "B1_Linear_Dist_Rx", "B2_Wang2020_OVH50", "B3_Falloff_Curve",
        "G1_Ridge_Geom", "G2_ElasticNet_Geom", "G2b_ElasticNet_NormRx", "G3_GPR_Geom",
        "G4_SVR_Geom", "G5_LightGBM_Geom", "H_Hybrid_Falloff_ElasticNet",
        "Abl_ENet_GeomMeta", "Abl_ENet_GeomInt", "Abl_ENet_GeomMetaInt",
    ]
    master_oof = oof_cl.copy()
    for m in cl_keep:
        rows.append(eval_metrics_row(m, y, oof_cl[f"pred_{m}"].values, y_bin, near_m, mid_m, far_m, err_b1, err_enet, p_enet))

    # Load all completed CNN runs
    cnn_exps = load_cnn_experiments()
    seed_breakdown = []
    fold_breakdown = []
    for exp_name, seed_dict in cnn_exps.items():
        seed_preds = []
        tot_secs = []
        for sd, parts in sorted(seed_dict.items()):
            df_sd = pd.concat([p[0] for p in parts], ignore_index=True)
            df_sd = df[["patient"]].merge(df_sd, on="patient", how="left")
            assert not df_sd["pred"].isna().any(), f"Missing patients in {exp_name} seed {sd}"
            p_sd = df_sd["pred"].values
            seed_preds.append(p_sd)
            s_sec = sum(p[1]["train_sec"] for p in parts)
            tot_secs.append(s_sec)
            mae_sd = float(np.mean(np.abs(p_sd - y)))
            seed_breakdown.append({
                "exp": exp_name, "seed": sd, "mae_gy": round(mae_sd, 4),
                "r2": round(float(r2_score(y, p_sd)), 4),
                "auroc": round(float(roc_auc_score(y_bin, p_sd)), 4),
                "train_sec": round(s_sec, 1),
            })
            if sd == 42:
                rows.append(eval_metrics_row(
                    f"CNN_{exp_name}_s42", y, p_sd, y_bin, near_m, mid_m, far_m, err_b1, err_enet, p_enet, train_sec=s_sec
                ))
                master_oof[f"pred_CNN_{exp_name}_s42"] = p_sd
                for df_part, meta in parts:
                    fold_breakdown.append({
                        "exp": exp_name, "seed": sd, "fold": meta["fold"],
                        "best_epoch": meta["best_epoch"], "inner_val_mae": meta["best_inner_val_mae"],
                        "test_mae_gy": meta["test_mae_gy"], "peak_mb": meta["peak_mb"], "train_sec": meta["train_sec"],
                    })

        if len(seed_preds) > 1:
            p_ens = np.mean(seed_preds, axis=0)
            rows.append(eval_metrics_row(
                f"CNN_{exp_name}_ens{len(seed_preds)}seeds", y, p_ens, y_bin, near_m, mid_m, far_m, err_b1, err_enet, p_enet, train_sec=sum(tot_secs)
            ))
            master_oof[f"pred_CNN_{exp_name}_ens"] = p_ens

    comp_df = pd.DataFrame(rows)
    # Holm-Bonferroni vs ENet across CNN & ablations
    mask_p = comp_df["model"] != "G2_ElasticNet_Geom"
    comp_df.loc[mask_p, "holm_p_vs_ENet"] = holm_bonferroni(comp_df.loc[mask_p, "wilcoxon_p_vs_ENet"].values)

    # Sensitivity analysis vs T2-grid cochlea label
    t2_sens = []
    for col in [c for c in master_oof.columns if c.startswith("pred_")]:
        m_name = col.replace("pred_", "")
        if m_name in comp_df["model"].values:
            p_v = master_oof[col].values
            t2_sens.append({
                "model": m_name,
                "mae_vs_t1grid": round(float(np.abs(p_v - y).mean()), 4),
                "mae_vs_t2grid": round(float(np.abs(p_v - y_t2).mean()), 4),
                "delta_t2_minus_t1_mae": round(float(np.abs(p_v - y_t2).mean() - np.abs(p_v - y).mean()), 4),
            })

    comp_df.to_csv(os.path.join(AUDIT_DIR, "final_model_comparison_142.csv"), index=False)
    master_oof.to_csv(os.path.join(AUDIT_DIR, "final_oof_predictions_142.csv"), index=False)
    pd.DataFrame(seed_breakdown).to_csv(os.path.join(AUDIT_DIR, "cnn_seed_breakdown.csv"), index=False)
    pd.DataFrame(fold_breakdown).to_csv(os.path.join(AUDIT_DIR, "cnn_fold_breakdown.csv"), index=False)
    pd.DataFrame(t2_sens).to_csv(os.path.join(AUDIT_DIR, "t2grid_sensitivity_142.csv"), index=False)

    print("\n=== FINAL BENCHMARK TABLE (n=142 OOF) ===")
    print(comp_df[["model", "mae_gy", "mae_ci95", "r2", "spearman_rho", "auroc_gt4gy", "mae_near_gy", "mae_far_gy", "delta_vs_ENet", "wilcoxon_p_vs_ENet"]].to_string(index=False))
    if seed_breakdown:
        print("\n=== MULTI-SEED CNN BREAKDOWN ===")
        print(pd.DataFrame(seed_breakdown).to_string(index=False))

    # Generate master comparison figures
    _make_figures(df, comp_df, master_oof, y, y_bin, near_m, mid_m, far_m)


def _make_figures(df, comp_df, master_oof, y, y_bin, near_m, mid_m, far_m):
    # 1. Model MAE horizontal bar comparison
    fig, ax = plt.subplots(figsize=(10.5, max(5.2, 0.34 * len(comp_df))), constrained_layout=True)
    plot_df = comp_df.sort_values("mae_gy", ascending=True)
    colors = ["#1b7837" if "CNN_" in m else ("#2166ac" if m.startswith(("G", "H", "Abl")) else "#8c510a") for m in plot_df["model"]]
    ax.barh(plot_df["model"], plot_df["mae_gy"], color=colors, alpha=0.88)
    for idx_i, (_, r) in enumerate(plot_df.iterrows()):
        ax.text(r["mae_gy"] + 0.01, idx_i, f"{r['mae_gy']:.3f} Gy (R²={r['r2']:.2f}, AUC={r['auroc_gt4gy']:.2f})", va="center", fontsize=8)
    ax.set_xlabel("5-Fold OOF Mean Absolute Error (Gy) — Lower is Better")
    ax.set_title("Classical Baselines vs. 3D CNN Ablations & Hybrids (n = 142)")
    ax.set_xlim(0, plot_df["mae_gy"].max() + 0.35)
    fig.savefig(os.path.join(FIG_DIR, "final_model_mae_comparison.png"))
    plt.close(fig)

    # 2. Parity + ROC comparison for key models
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), constrained_layout=True)
    key_candidates = [
        ("B2_Wang2020_OVH50", "Wang (2020) OVH-50%", "#8c510a"),
        ("G2_ElasticNet_Geom", "ElasticNet (Geom)", "#2166ac"),
        ("Abl_ENet_GeomInt", "ElasticNet (Geom+Int)", "#7570b3"),
    ]
    for cname, label, col in [
        ("CNN_D1_1mm_geom_ens3seeds", "3D CNN 1mm Geom (3-seed)", "#1b7837"),
        ("CNN_E1_1mm_med3d_frozen_s42", "3D CNN + Med3D Frozen", "#66a61e"),
        ("CNN_D2_1mm_mri_geom_ens3seeds", "3D CNN 1mm MRI+Geom (3-seed)", "#d95f02"),
        ("CNN_D4_05mm_mri_geom_ens3seeds", "3D CNN 0.5mm MRI+Geom (3-seed)", "#e7298a"),
        ("CNN_H1_1mm_geom_hybrid_s42", "Hybrid ENet + 1mm Geom CNN", "#e6ab02"),
    ]:
        if f"pred_{cname}" in master_oof.columns:
            key_candidates.append((cname, label, col))

    best_cnn = [c[0] for c in key_candidates if c[0].startswith("CNN_")]
    if best_cnn:
        best_col = min(best_cnn, key=lambda c: np.abs(master_oof[f"pred_{c}"].values - y).mean())
        p_best = master_oof[f"pred_{best_col}"].values
        p_en = master_oof["pred_G2_ElasticNet_Geom"].values
        axes[0].scatter(y, p_en, s=26, alpha=0.65, color="#2166ac", label=f"ElasticNet (MAE={np.abs(p_en-y).mean():.3f})")
        axes[0].scatter(y, p_best, s=26, alpha=0.70, color="#1b7837", marker="^", label=f"{best_col} (MAE={np.abs(p_best-y).mean():.3f})")
        lim = max(y.max(), p_best.max(), p_en.max()) + 0.5
        axes[0].plot([0, lim], [0, lim], "k--", lw=1.2)
        axes[0].axvline(4.0, color="#c44e52", ls=":", lw=1.2)
        axes[0].axhline(4.0, color="#c44e52", ls=":", lw=1.2)
        axes[0].set_xlabel("Reference Planned Cochlea Mean Dose (Gy)")
        axes[0].set_ylabel("Predicted Cochlea Mean Dose (Gy)")
        axes[0].set_title("A. OOF Parity Plot: ElasticNet vs. Best 3D CNN")
        axes[0].legend(fontsize=8)

    for m, label, col in key_candidates:
        col_name = f"pred_{m}"
        if col_name in master_oof.columns:
            p_m = master_oof[col_name].values
            fpr, tpr, _ = roc_curve(y_bin, p_m)
            auc_v = roc_auc_score(y_bin, p_m)
            axes[1].plot(fpr, tpr, lw=1.8, color=col, label=f"{label} (AUC={auc_v:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.0)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate (> 4.0 Gy)")
    axes[1].set_title("B. Flagging Cochlea Dose > 4 Gy (OOF ROC)")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.savefig(os.path.join(FIG_DIR, "final_parity_and_roc.png"))
    plt.close(fig)

    # 3. Subgroup distance tertile MAE + conformal coverage comparison
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), constrained_layout=True)
    sub_models = [m for m in [
        "B2_Wang2020_OVH50",
        "G2_ElasticNet_Geom",
        "Abl_ENet_GeomInt",
        "CNN_D1_1mm_geom_ens3seeds",
        "CNN_D2_1mm_mri_geom_ens3seeds",
        "CNN_E1_1mm_med3d_frozen_s42",
    ] if m in comp_df["model"].values]
    sub_rows = []
    for m in sub_models:
        r = comp_df[comp_df["model"] == m].iloc[0]
        sub_rows.extend([
            {"model": m, "tertile": f"Near (<{np.quantile(df['min_dist_mm'],1/3):.2f}mm)", "mae": r["mae_near_gy"]},
            {"model": m, "tertile": "Mid", "mae": r["mae_mid_gy"]},
            {"model": m, "tertile": f"Far (>{np.quantile(df['min_dist_mm'],2/3):.2f}mm)", "mae": r["mae_far_gy"]},
        ])
    sns.barplot(data=pd.DataFrame(sub_rows), x="tertile", y="mae", hue="model", ax=axes[0])
    axes[0].set_ylabel("MAE (Gy)")
    axes[0].set_xlabel("Tumour–Cochlea Surface Distance Tertile")
    axes[0].set_title("A. Subgroup MAE Across Anatomical Proximity Tertiles")
    axes[0].legend(fontsize=7.5)

    # Conformal upper 90% margin vs coverage on Near/Mid/Far
    if "CVPlus_ENet_hi_1s" in master_oof.columns:
        hi = master_oof["CVPlus_ENet_hi_1s"].values
        p_e = master_oof["pred_G2_ElasticNet_Geom"].values
        order = np.argsort(df["min_dist_mm"].values)
        d_s = df["min_dist_mm"].values[order]
        y_s = y[order]
        p_s = p_e[order]
        hi_s = hi[order]
        lo_s = master_oof["CVPlus_ENet_lo_2s"].values[order]
        hi2_s = master_oof["CVPlus_ENet_hi_2s"].values[order]
        axes[1].fill_between(d_s, lo_s, hi2_s, color="#2166ac", alpha=0.18, label="CV+ 2-sided 90% PI")
        axes[1].plot(d_s, hi_s, color="#d95f02", lw=1.4, ls="--", label=f"CV+ 1-sided Upper 90% (cov={(y<=hi).mean()*100:.1f}%)")
        axes[1].plot(d_s, p_s, color="#2166ac", lw=1.5, label="ElasticNet point pred")
        axes[1].scatter(d_s, y_s, s=16, color="black", alpha=0.7, label="Reference Dmean")
        axes[1].axhline(4.0, color="#c44e52", ls=":", lw=1.2)
        axes[1].set_xlabel("Tumour–Cochlea Gap (mm)")
        axes[1].set_ylabel("Cochlea Mean Dose (Gy)")
        axes[1].set_title("B. Barber CV+ Predictive Bounds Across Distance (n=142)")
        axes[1].legend(fontsize=7.5)
    fig.savefig(os.path.join(FIG_DIR, "final_tertile_and_conformal.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
