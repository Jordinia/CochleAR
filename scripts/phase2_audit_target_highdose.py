#!/usr/bin/env python3
"""Phase P0-A, P0-B, and P0-D Audit Script:
1. Patient-level reproducibility assertions (n=142, fold alignment, target parity).
2. Canonical ensemble naming standardization (_ens -> _ens3seeds) across all OOF columns.
3. Corrected Target-Definition Sensitivity (T1-grid vs T2-grid vs 0.25mm supersampled)
   across ALL models including multi-seed ensembles, documenting exact rank changes.
4. Family-wise Direct Scientific Paired Comparisons (Section 7.4).
5. High-Dose (> 4.0 Gy, n=26) Calibration, Regression Slope/Intercept, and Nested Screening (S0-S4).
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, wilcoxon
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from phase2_common import build_feature_sets, holm_bonferroni, paired_bootstrap_ci, wilson_ci

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
)
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
OUT_PHASE2 = os.path.join(AUDIT_DIR, "phase2")
os.makedirs(OUT_PHASE2, exist_ok=True)


def standardize_oof_columns(oof_df):
    """Canonicalize ensemble names (_ens -> _ens3seeds) cleanly without losing compatibility."""
    rename_map = {}
    for col in oof_df.columns:
        if col.startswith("pred_CNN_") and col.endswith("_ens"):
            rename_map[col] = col + "3seeds"
    out = oof_df.rename(columns=rename_map).copy()
    return out


def compute_calibration_and_highdose(df, pred_cols):
    y = df["co_dmean_gy"].values
    y_bin = df["exceed_4gy"].values
    hi_m = y > 4.0
    rows = []
    for col in pred_cols:
        name = col.replace("pred_", "")
        p = df[col].values
        res = p - y  # signed: + = overprediction, - = underprediction
        ae = np.abs(res)
        # OLS calibration slope & intercept: y ~ a + b * p
        b, a = np.polyfit(p, y, 1) if np.std(p) > 1e-8 else (0.0, float(y.mean()))
        tp = int(((p > 4.0) & hi_m).sum())
        fp = int(((p > 4.0) & (~hi_m)).sum())
        fn = int(((p <= 4.0) & hi_m).sum())
        tn = int(((p <= 4.0) & (~hi_m)).sum())
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        s_lo, s_hi = wilson_ci(tp, tp + fn)
        sp_lo, sp_hi = wilson_ci(tn, tn + fp)
        rows.append({
            "model": name,
            "mae_all": round(float(ae.mean()), 4),
            "bias_all": round(float(res.mean()), 4),
            "cal_intercept": round(float(a), 4),
            "cal_slope": round(float(b), 4),
            "within_0p5gy_pct": round(float((ae <= 0.5).mean() * 100.0), 1),
            "within_1p0gy_pct": round(float((ae <= 1.0).mean() * 100.0), 1),
            "hi4_n": int(hi_m.sum()),
            "hi4_mae": round(float(ae[hi_m].mean()), 4),
            "hi4_rmse": round(float(root_mean_squared_error(y[hi_m], p[hi_m])), 4),
            "hi4_bias": round(float(res[hi_m].mean()), 4),
            "hi4_underpred_pct": round(float((res[hi_m] < 0).mean() * 100.0), 1),
            "auroc": round(float(roc_auc_score(y_bin, p)) if np.std(p) > 1e-8 else 0.5, 4),
            "auprc": round(float(average_precision_score(y_bin, p)) if np.std(p) > 1e-8 else float(y_bin.mean()), 4),
            "tp_at4": tp, "fp_at4": fp, "fn_at4": fn, "tn_at4": tn,
            "sens_at4": round(sens, 4),
            "sens_ci95": f"[{s_lo:.2f}, {s_hi:.2f}]",
            "spec_at4": round(spec, 4),
            "spec_ci95": f"[{sp_lo:.2f}, {sp_hi:.2f}]",
        })
    return pd.DataFrame(rows)


def run_nested_screening(df_inv, oof_std):
    """Section 10.2: Nested patient-level >4 Gy screening comparison (S0..S4 + All-Flag)."""
    d, _, f_geom, _, f_int = build_feature_sets(df_inv)
    y = d["co_dmean_gy"].values
    y_bin = d["exceed_4gy"].values
    folds = d["fold"].values
    n = len(d)

    oof_scores = {
        "S0_Distance_Neg": -d["min_dist_mm"].values,
        "S1a_ENet_Pred_At4Gy": oof_std["pred_G2_ElasticNet_Geom"].values,
        "S1b_ENet_TrainYouden": oof_std["pred_G2_ElasticNet_Geom"].values,
        "S1c_ENet_TrainSens80": oof_std["pred_G2_ElasticNet_Geom"].values,
        "S1d_D1Ens_TrainSens80": oof_std["pred_CNN_D1_1mm_geom_ens3seeds"].values,
        "S2_LogReg_Geom": np.zeros(n),
        "S3_LogReg_GeomInt": np.zeros(n),
        "S4_GPR_ProbGt4": norm.sf((4.0 - oof_std["pred_G3_GPR_Geom"].values) / np.maximum(oof_std["std_G3_GPR"].values, 1e-4)),
    }
    pred_flags = {k: np.zeros(n, dtype=int) for k in oof_scores}

    for f in range(5):
        tr = folds != f
        te = folds == f
        yb_tr = y_bin[tr]

        # S0: train-fold distance cutoff targeting >=80% inner sensitivity
        dist_tr = d["min_dist_mm"].values[tr]
        best_th_d = float(np.median(dist_tr))
        for cand in np.sort(dist_tr):
            if ((dist_tr <= cand) & (yb_tr == 1)).sum() / max(yb_tr.sum(), 1) >= 0.80:
                best_th_d = float(cand)
                break
        pred_flags["S0_Distance_Neg"][te] = (d["min_dist_mm"].values[te] <= best_th_d).astype(int)

        # S1a fixed 4.0 Gy
        pred_flags["S1a_ENet_Pred_At4Gy"][te] = (oof_scores["S1a_ENet_Pred_At4Gy"][te] > 4.0).astype(int)

        # S1b Youden on inner train OOF scores
        sc_en_tr = oof_scores["S1b_ENet_TrainYouden"][tr]
        grid_th = np.linspace(1.5, 5.0, 141)
        best_youd = -1.0; th_youd = 4.0
        for th in grid_th:
            tp_i = ((sc_en_tr >= th) & (yb_tr == 1)).sum()
            tn_i = ((sc_en_tr < th) & (yb_tr == 0)).sum()
            j = tp_i / max(yb_tr.sum(), 1) + tn_i / max((yb_tr == 0).sum(), 1) - 1.0
            if j > best_youd:
                best_youd = j; th_youd = float(th)
        pred_flags["S1b_ENet_TrainYouden"][te] = (oof_scores["S1b_ENet_TrainYouden"][te] >= th_youd).astype(int)

        # S1c & S1d target >= 80% inner-train sensitivity (largest threshold still >= 80% sens)
        for key in ("S1c_ENet_TrainSens80", "S1d_D1Ens_TrainSens80"):
            sc_tr = oof_scores[key][tr]
            th_s80 = 2.0
            for th in sorted(np.unique(sc_tr), reverse=True):
                if ((sc_tr >= th) & (yb_tr == 1)).sum() / max(yb_tr.sum(), 1) >= 0.80:
                    th_s80 = float(th)
                    break
            pred_flags[key][te] = (oof_scores[key][te] >= th_s80).astype(int)

        # S2 & S3: nested L2 LogisticRegression
        for key, cols in [("S2_LogReg_Geom", f_geom), ("S3_LogReg_GeomInt", f_geom + f_int)]:
            clf = GridSearchCV(
                Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=5000, random_state=42))]),
                {"lr__C": np.logspace(-3, 2, 16)},
                cv=4,
                scoring="neg_brier_score",
            ).fit(d.loc[tr, cols].values, yb_tr)
            probs = clf.predict_proba(d.loc[te, cols].values)[:, 1]
            oof_scores[key][te] = probs
            # Flag threshold: >= 0.25 calibrated risk (or train Youden)
            probs_tr = clf.predict_proba(d.loc[tr, cols].values)[:, 1]
            th_lr = 0.20
            for cand in np.linspace(0.05, 0.80, 76):
                if ((probs_tr >= cand) & (yb_tr == 1)).sum() / max(yb_tr.sum(), 1) >= 0.80:
                    th_lr = float(cand)
            pred_flags[key][te] = (probs >= th_lr).astype(int)

        # S4 GPR probability threshold for ~80% train sensitivity
        p4_tr = oof_scores["S4_GPR_ProbGt4"][tr]
        th_p4 = 0.20
        for cand in np.linspace(0.05, 0.80, 76):
            if ((p4_tr >= cand) & (yb_tr == 1)).sum() / max(yb_tr.sum(), 1) >= 0.80:
                th_p4 = float(cand)
        pred_flags["S4_GPR_ProbGt4"][te] = (oof_scores["S4_GPR_ProbGt4"][te] >= th_p4).astype(int)

    # Always flag reference
    pred_flags["Ref_Always_Flag"] = np.ones(n, dtype=int)
    oof_scores["Ref_Always_Flag"] = np.ones(n, dtype=float)

    rows = []
    for key, fl in pred_flags.items():
        sc = oof_scores[key]
        tp = int(((fl == 1) & (y_bin == 1)).sum())
        fp = int(((fl == 1) & (y_bin == 0)).sum())
        fn = int(((fl == 0) & (y_bin == 1)).sum())
        tn = int(((fl == 0) & (y_bin == 0)).sum())
        is_prob = key in ("S2_LogReg_Geom", "S3_LogReg_GeomInt", "S4_GPR_ProbGt4")
        rows.append({
            "model": key,
            "auroc": round(float(roc_auc_score(y_bin, sc)) if np.std(sc) > 1e-8 else 0.5, 4),
            "auprc": round(float(average_precision_score(y_bin, sc)) if np.std(sc) > 1e-8 else float(y_bin.mean()), 4),
            "brier": round(float(brier_score_loss(y_bin, np.clip(sc, 0, 1))), 4) if is_prob else np.nan,
            "flagged_n": tp + fp,
            "flagged_pct": round((tp + fp) / n * 100.0, 1),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sens": round(tp / max(tp + fn, 1), 4),
            "spec": round(tn / max(tn + fp, 1), 4),
            "ppv": round(tp / max(tp + fp, 1), 4),
            "npv": round(tn / max(tn + fn, 1), 4),
        })
    return pd.DataFrame(rows)


def compute_paired_comparisons(oof_std, y):
    """Section 7.4 direct scientific paired comparisons grouped by families."""
    families = [
        ("F1_Baseline", "G2_ElasticNet_Geom", "B1_Linear_Dist_Rx"),
        ("F1_Baseline", "G2_ElasticNet_Geom", "B2_Wang2020_OVH50"),
        ("F1_Baseline", "G2_ElasticNet_Geom", "B3_Falloff_Curve"),
        ("F2_MRI_Scratch", "CNN_D2_1mm_mri_geom_s42", "CNN_D1_1mm_geom_s42"),
        ("F2_MRI_Scratch", "CNN_D2_1mm_mri_geom_ens3seeds", "CNN_D1_1mm_geom_ens3seeds"),
        ("F2_MRI_Scratch", "CNN_D4_05mm_mri_geom_ens3seeds", "CNN_D3_05mm_geom_ens3seeds"),
        ("F2_MRI_Scratch", "CNN_D5_1mm_t2_geom_s42", "CNN_D1_1mm_geom_s42"),
        ("F2_MRI_Scratch", "CNN_D6_1mm_t1_geom_s42", "CNN_D1_1mm_geom_s42"),
        ("F2_Resolution", "CNN_D3_05mm_geom_ens3seeds", "CNN_D1_1mm_geom_ens3seeds"),
        ("F2_Resolution", "CNN_D4_05mm_mri_geom_ens3seeds", "CNN_D2_1mm_mri_geom_ens3seeds"),
        ("F3_Med3D_Adapt", "CNN_E2_1mm_med3d_finetune_s42", "CNN_E1_1mm_med3d_frozen_s42"),
        ("F4_Hybrid_TabularMRI", "CNN_H1_1mm_geom_hybrid_s42", "G2_ElasticNet_Geom"),
        ("F4_Hybrid_TabularMRI", "CNN_H1_1mm_geom_hybrid_s42", "CNN_D1_1mm_geom_s42"),
        ("F4_Hybrid_TabularMRI", "Abl_ENet_GeomInt", "G2_ElasticNet_Geom"),
    ]
    rows = []
    for fam, ma, mb in families:
        pa = oof_std[f"pred_{ma}"].values
        pb = oof_std[f"pred_{mb}"].values
        ae_a = np.abs(pa - y)
        ae_b = np.abs(pb - y)
        diff = ae_a - ae_b  # negative = model A better than model B
        ci_lo, ci_hi = paired_bootstrap_ci(diff)
        rmse_a = float(root_mean_squared_error(y, pa))
        rmse_b = float(root_mean_squared_error(y, pb))
        wp = float(wilcoxon(ae_a, ae_b).pvalue)
        wins_a = int((ae_a < ae_b).sum())
        wins_b = int((ae_b < ae_a).sum())
        rows.append({
            "family": fam,
            "model_A": ma,
            "model_B": mb,
            "mae_A": round(float(ae_a.mean()), 4),
            "mae_B": round(float(ae_b.mean()), 4),
            "delta_mae_A_minus_B": round(float(diff.mean()), 4),
            "delta_ci95_desc": f"[{ci_lo:+.4f}, {ci_hi:+.4f}]",
            "rmse_A": round(rmse_a, 4),
            "rmse_B": round(rmse_b, 4),
            "delta_rmse_A_minus_B": round(rmse_a - rmse_b, 4),
            "wins_A": wins_a,
            "wins_B": wins_b,
            "wilcoxon_p": wp,
        })
    df_p = pd.DataFrame(rows)
    df_p["holm_p_within_family"] = 1.0
    for fam in df_p["family"].unique():
        mask = df_p["family"] == fam
        df_p.loc[mask, "holm_p_within_family"] = holm_bonferroni(df_p.loc[mask, "wilcoxon_p"].values)
    return df_p


def compute_target_sensitivity(oof_std, df_targ):
    """P0-B: Evaluate ALL models (including ensembles!) against T1, T2, and 0.25mm targets + rank shifts."""
    m_df = oof_std.merge(df_targ[["patient", "y_t2grid", "y_sub_025mm"]], on="patient", how="left")
    assert not m_df["y_t2grid"].isna().any()
    y_t1 = m_df["co_dmean_gy"].values
    y_t2 = m_df["y_t2grid"].values
    y_sub = m_df["y_sub_025mm"].values

    pred_cols = [c for c in m_df.columns if c.startswith("pred_")]
    rows = []
    for col in pred_cols:
        name = col.replace("pred_", "")
        p = m_df[col].values
        rows.append({
            "model": name,
            "mae_t1": round(float(np.abs(p - y_t1).mean()), 4),
            "mae_t2": round(float(np.abs(p - y_t2).mean()), 4),
            "mae_sub025": round(float(np.abs(p - y_sub).mean()), 4),
            "rmse_t1": round(float(root_mean_squared_error(y_t1, p)), 4),
            "rmse_t2": round(float(root_mean_squared_error(y_t2, p)), 4),
            "auroc_t1": round(float(roc_auc_score((y_t1 > 4.0).astype(int), p)) if np.std(p) > 1e-8 else 0.5, 4),
            "auroc_t2": round(float(roc_auc_score((y_t2 > 4.0).astype(int), p)) if np.std(p) > 1e-8 else 0.5, 4),
            "sens4_t1": round(float(((p > 4.0) & (y_t1 > 4.0)).sum() / (y_t1 > 4.0).sum()), 4),
            "sens4_t2": round(float(((p > 4.0) & (y_t2 > 4.0)).sum() / (y_t2 > 4.0).sum()), 4),
        })
    ts = pd.DataFrame(rows)
    ts["rank_t1"] = ts["mae_t1"].rank(method="min").astype(int)
    ts["rank_t2"] = ts["mae_t2"].rank(method="min").astype(int)
    ts["rank_sub025"] = ts["mae_sub025"].rank(method="min").astype(int)
    ts["rank_shift_t2_minus_t1"] = ts["rank_t2"] - ts["rank_t1"]
    return ts.sort_values("mae_t1")


def main():
    df_inv = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    df_targ = pd.read_csv(os.path.join(AUDIT_DIR, "target_resampling_audit_142.csv"))
    oof_raw = pd.read_csv(os.path.join(AUDIT_DIR, "final_oof_predictions_142.csv"))

    # Strict provenance & patient identity assertions
    assert len(df_inv) == 142 and df_inv["patient"].nunique() == 142
    assert list(df_inv["patient"]) == list(oof_raw["patient"])
    assert list(df_inv["patient"]) == list(df_targ["patient"])
    assert np.allclose(df_inv["co_dmean_gy"], oof_raw["co_dmean_gy"], atol=1e-7)
    assert np.allclose(df_inv["co_dmean_gy"], df_targ["y_t1grid"], atol=1e-7)

    oof_std = standardize_oof_columns(oof_raw)
    oof_std.to_csv(os.path.join(OUT_PHASE2, "phase1_oof_standardized_142.csv"), index=False)

    # 1. Corrected Target Sensitivity across ALL models including ensembles
    ts = compute_target_sensitivity(oof_std, df_targ)
    ts.to_csv(os.path.join(OUT_PHASE2, "phase2_target_sensitivity_all.csv"), index=False)
    print("=== P0-B Target Sensitivity Top-12 (All Models incl. Ensembles) ===")
    print(ts.head(12).to_string(index=False))

    # 2. Direct Paired Comparisons
    paired = compute_paired_comparisons(oof_std, df_inv["co_dmean_gy"].values)
    paired.to_csv(os.path.join(OUT_PHASE2, "phase2_paired_comparisons_ph1.csv"), index=False)
    print("\n=== P0-A Direct Paired Comparisons ===")
    print(paired[["family", "model_A", "model_B", "mae_A", "mae_B", "delta_mae_A_minus_B", "delta_ci95_desc", "wins_A", "wins_B", "holm_p_within_family"]].to_string(index=False))

    # 3. High-Dose & Calibration Audit
    key_cols = [
        "pred_B1_Linear_Dist_Rx", "pred_B2_Wang2020_OVH50",
        "pred_G2_ElasticNet_Geom", "pred_G2b_ElasticNet_NormRx", "pred_Abl_ENet_GeomInt",
        "pred_CNN_D1_1mm_geom_s42", "pred_CNN_D1_1mm_geom_ens3seeds",
        "pred_CNN_D2_1mm_mri_geom_ens3seeds", "pred_CNN_E1_1mm_med3d_frozen_s42",
        "pred_CNN_H1_1mm_geom_hybrid_s42",
    ]
    hd = compute_calibration_and_highdose(oof_std, key_cols)
    hd.to_csv(os.path.join(OUT_PHASE2, "phase2_highdose_calibration_ph1.csv"), index=False)
    print("\n=== P0-D High-Dose & Calibration Audit ===")
    print(hd[["model", "mae_all", "cal_intercept", "cal_slope", "hi4_mae", "hi4_bias", "tp_at4", "fp_at4", "sens_at4", "spec_at4", "auroc", "auprc"]].to_string(index=False))

    # 4. Nested Screening Comparison (S0-S4)
    scr = run_nested_screening(df_inv, oof_std)
    scr.to_csv(os.path.join(OUT_PHASE2, "phase2_nested_screening_142.csv"), index=False)
    print("\n=== P0-D Secondary Screening Comparison (Nested S0-S4) ===")
    print(scr.to_string(index=False))


if __name__ == "__main__":
    main()
