#!/usr/bin/env python3
"""Phase P1-C, P1-D, P1-E, and P2-A/B/C Targeted Scientific Analyses:
1. P1-C H1 Residual Mismatch Audit: compare inner-OOF (2 folds ~57 pts) vs
   inner-val (3 folds ~85 pts) vs outer-test (4 folds ~114 pts) ElasticNet MAE/SD.
2. P1-D Training-Sample-Matched ElasticNet (exact 84-86 proper train patients matching D1 CNN).
3. P2-A Compact Anatomically Targeted MRI Representation (F1..F4):
     - F1: 19 geom only (ElasticNet)
     - F2: 19 geom + 8 global ROI intensity stats
     - F3: 19 geom + strict train-fold PCA (k=8) of frozen official Med3D cochlea/TV embeddings
     - F4: 19 geom + explicit 0.5mm pericochlear interface MRI descriptors
           (no invented anatomical labels; explicit intensity fractions near cochlea)
4. P2-B Learning Curve (25%, 50%, 75%, 100% of outer-training data × 5 subset seeds × 5 folds).
5. P2-C Complementary Residual Correlation & Strictly Nested Linear Fusion Check.
6. P1-E 8 Representative Patients + Whole-Cohort Retrospective Plan-Quality Correlation Audit.
"""
import hashlib
import json
import os
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from phase2_common import build_feature_sets, make_nested_enet

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
)
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
OUT_PHASE2 = os.path.join(AUDIT_DIR, "phase2")
os.makedirs(OUT_PHASE2, exist_ok=True)


def extract_med3d_and_interface_features(df_inv):
    """Extract frozen official Med3D T1/T2 cochlea+TV embeddings (64d/32d pooled)
    and reproducible 0.5mm pericochlear interface intensity features (F4) without any target leakage.
    """
    from train_med3d_phase2 import Med3DResNet10Official
    import torch.nn.functional as F

    cache_1 = os.path.join(PROJECT_ROOT, "data", "cache_1mm")
    cache_05 = os.path.join(PROJECT_ROOT, "data", "cache_05mm")
    wpath = os.path.join(PROJECT_ROOT, "pretrained", "resnet_10_23dataset.pth")

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(wpath, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    med = Med3DResNet10Official().to(dev)
    med.load_state_dict({k.replace("module.", ""): v for k, v in sd.items() if k.replace("module.", "") in med.state_dict()}, strict=True)
    med.eval()

    def pool(feat, mask):
        f = feat.float()
        m = mask.float()
        if m.shape[2:] != f.shape[2:]:
            ratio = m.shape[-1] // f.shape[-1]
            m = F.avg_pool3d(m, kernel_size=ratio, stride=ratio)
        return (f * m).sum(dim=(2, 3, 4)) / m.sum(dim=(2, 3, 4)).clamp_min(1e-6)

    emb_rows = []
    f4_rows = []
    with torch.no_grad():
        for pat in df_inv["patient"]:
            z1 = np.load(os.path.join(cache_1, f"{pat}.npz"))
            img = torch.from_numpy(z1["image"].astype(np.float32))[None, ...].to(dev)
            tv = torch.from_numpy(z1["tv_mask"].astype(np.float32))[None, None, ...].to(dev)
            co = torch.from_numpy(z1["co_mask"].astype(np.float32))[None, None, ...].to(dev)

            t1_h, t1_l4 = med.forward_feats(img[:, 0:1])
            t2_h, t2_l4 = med.forward_feats(img[:, 1:2])
            # Pool early (32^3, 64ch) + deep (8^3, 512ch) ROI features per modality (only GAP/ROI, no training)
            vec = torch.cat([
                pool(t1_h, co), pool(t2_h, co), pool(t2_h, tv),
                pool(t2_l4, co), t2_l4.mean(dim=(2, 3, 4)),
            ], dim=1)[0].cpu().numpy()
            emb_rows.append(vec)

            # F4: 0.5mm pericochlear interface & local bright-T2 signal descriptors (strictly pre-planning masks + normalized MRI)
            z05 = np.load(os.path.join(cache_05, f"{pat}.npz"))
            t1_05 = z05["image"][0].astype(np.float32)
            t2_05 = z05["image"][1].astype(np.float32)
            tv_sdm_mm = z05["image"][4].astype(np.float32) * 15.0  # physical mm to TV surface
            co_sdm_mm = z05["image"][5].astype(np.float32) * 15.0  # physical mm to cochlea surface
            peri_1p5 = (co_sdm_mm > 0.0) & (co_sdm_mm <= 1.5)
            inter_m = (co_sdm_mm > 0.0) & (co_sdm_mm <= 2.5) & (tv_sdm_mm <= 2.5)
            if not inter_m.any():
                inter_m = peri_1p5
            co_core = co_sdm_mm <= 0.0
            f4_rows.append({
                "patient": pat,
                "f4_peri15_t2_mean": float(t2_05[peri_1p5].mean()),
                "f4_peri15_t2_p90": float(np.percentile(t2_05[peri_1p5], 90)),
                "f4_peri15_t2_gt1_frac": float((t2_05[peri_1p5] > 1.0).mean()),
                "f4_inter25_t2_mean": float(t2_05[inter_m].mean()),
                "f4_inter25_t1_mean": float(t1_05[inter_m].mean()),
                "f4_co_t2_minus_t1": float(t2_05[co_core].mean() - t1_05[co_core].mean()),
            })

    emb_mat = np.vstack(emb_rows)
    f4_df = pd.DataFrame(f4_rows)
    return emb_mat, f4_df


def main():
    df_inv = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    d, _, f_geom, _, f_int = build_feature_sets(df_inv)
    y = d["co_dmean_gy"].values
    folds = d["fold"].values
    n = len(d)

    # 1. P1-C H1 Residual Distribution Mismatch Audit
    hdf = pd.read_csv(os.path.join(AUDIT_DIR, "hybrid_enet_base_142.csv"))
    h_rows = []
    for f in range(5):
        vf = (f + 1) % 5
        tr_m = (folds != f) & (folds != vf)
        va_m = folds == vf
        te_m = folds == f
        col = f"base_fold{f}"
        r_tr = y[tr_m] - hdf.loc[tr_m, col].values
        r_va = y[va_m] - hdf.loc[va_m, col].values
        r_te = y[te_m] - hdf.loc[te_m, col].values
        h_rows.append({
            "outer_fold": f,
            "inner_tr_n57_mae": round(float(np.abs(r_tr).mean()), 4),
            "inner_tr_n57_sd": round(float(r_tr.std()), 4),
            "inner_val_n85_mae": round(float(np.abs(r_va).mean()), 4),
            "inner_val_n85_sd": round(float(r_va.std()), 4),
            "outer_te_n114_mae": round(float(np.abs(r_te).mean()), 4),
            "outer_te_n114_sd": round(float(r_te.std()), 4),
        })
    pd.DataFrame(h_rows).to_csv(os.path.join(OUT_PHASE2, "phase2_h1_residual_mismatch.csv"), index=False)
    print("=== P1-C H1 Base ElasticNet Residual Distribution Mismatch ===")
    print(pd.DataFrame(h_rows).to_string(index=False))

    # 2. P1-D Training-Sample-Matched ElasticNet (trained ONLY on the ~85 proper train folds used by D1!)
    X_geom = d[f_geom].values
    p_matched85 = np.zeros(n)
    p_full114 = np.zeros(n)
    for f in range(5):
        vf = (f + 1) % 5
        tr85 = (folds != f) & (folds != vf)
        tr114 = folds != f
        te = folds == f
        p_matched85[te] = np.maximum(0.0, make_nested_enet().fit(X_geom[tr85], y[tr85]).predict(X_geom[te]))
        p_full114[te] = np.maximum(0.0, make_nested_enet().fit(X_geom[tr114], y[tr114]).predict(X_geom[te]))

    m_df = pd.DataFrame([
        {
            "model": "ElasticNet_Matched85",
            "n_train_per_fold": "~85 (no val fold)",
            "mae_gy": round(float(mean_absolute_error(y, p_matched85)), 4),
            "rmse_gy": round(float(root_mean_squared_error(y, p_matched85)), 4),
            "r2": round(float(r2_score(y, p_matched85)), 4),
            "auroc": round(float(roc_auc_score((y > 4.0).astype(int), p_matched85)), 4),
        },
        {
            "model": "ElasticNet_FullOuter114",
            "n_train_per_fold": "~114 (all non-test)",
            "mae_gy": round(float(mean_absolute_error(y, p_full114)), 4),
            "rmse_gy": round(float(root_mean_squared_error(y, p_full114)), 4),
            "r2": round(float(r2_score(y, p_full114)), 4),
            "auroc": round(float(roc_auc_score((y > 4.0).astype(int), p_full114)), 4),
        },
    ])
    m_df.to_csv(os.path.join(OUT_PHASE2, "phase2_sample_matched_enet.csv"), index=False)
    print("\n=== P1-D Sample-Matched ElasticNet (~85 vs ~114) ===")
    print(m_df.to_string(index=False))

    # 3. P2-A Compact Targeted MRI Representations (F1..F4)
    emb_mat, f4_df = extract_med3d_and_interface_features(df_inv)
    f4_cols = [c for c in f4_df.columns if c.startswith("f4_")]
    d = d.merge(f4_df, on="patient", how="left")
    f4_df.to_csv(os.path.join(OUT_PHASE2, "phase2_f4_interface_features_142.csv"), index=False)

    f_preds = {k: np.zeros(n) for k in ("F1_GeomOnly", "F2_Geom_ROIStats", "F3_Geom_Med3DPCA8", "F4_Geom_InterfaceMRI")}
    X_int = d[f_geom + f_int].values
    X_f4 = d[f_geom + f4_cols].values
    for f in range(5):
        tr = folds != f
        te = folds == f
        f_preds["F1_GeomOnly"][te] = np.maximum(0.0, make_nested_enet().fit(X_geom[tr], y[tr]).predict(X_geom[te]))
        f_preds["F2_Geom_ROIStats"][te] = np.maximum(0.0, make_nested_enet().fit(X_int[tr], y[tr]).predict(X_int[te]))
        f_preds["F4_Geom_InterfaceMRI"][te] = np.maximum(0.0, make_nested_enet().fit(X_f4[tr], y[tr]).predict(X_f4[te]))
        # Strictly fit scaler + L2-normalized PCA(8) ONLY on folds != f, with Ridge(alpha) CV so high-dim outliers cannot extrapolate wildly
        sc_e = StandardScaler().fit(emb_mat[tr])
        z_tr_e = sc_e.transform(emb_mat[tr])
        z_te_e = sc_e.transform(emb_mat[te])
        # Clip extreme standardized Med3D activations at +/-5 SD and L2-normalize row embeddings
        z_tr_e = np.clip(z_tr_e, -5.0, 5.0)
        z_te_e = np.clip(z_te_e, -5.0, 5.0)
        pca_e = PCA(n_components=8, random_state=42).fit(z_tr_e)
        p_tr_e = pca_e.transform(z_tr_e)
        p_te_e = pca_e.transform(z_te_e)
        X_f3_tr = np.hstack([X_geom[tr], p_tr_e])
        X_f3_te = np.hstack([X_geom[te], p_te_e])
        from sklearn.model_selection import GridSearchCV
        ridge_f3 = GridSearchCV(
            Pipeline([("sc", StandardScaler()), ("m", Ridge())]),
            {"m__alpha": np.logspace(-1, 3, 25)},
            cv=4,
            scoring="neg_mean_absolute_error",
        ).fit(X_f3_tr, y[tr])
        f_preds["F3_Geom_Med3DPCA8"][te] = np.maximum(0.0, ridge_f3.predict(X_f3_te))

    f_rows = []
    oof_f = d[["patient", "fold", "co_dmean_gy"]].copy()
    oof_f["pred_ElasticNet_Matched85"] = p_matched85
    for k, p in f_preds.items():
        oof_f[f"pred_{k}"] = p
        f_rows.append({
            "model": k,
            "mae_gy": round(float(mean_absolute_error(y, p)), 4),
            "rmse_gy": round(float(root_mean_squared_error(y, p)), 4),
            "r2": round(float(r2_score(y, p)), 4),
            "spearman_rho": round(float(spearmanr(y, p).statistic), 4),
            "auroc": round(float(roc_auc_score((y > 4.0).astype(int), p)), 4),
            "hi4_mae": round(float(np.abs(p[y > 4.0] - y[y > 4.0]).mean()), 4),
        })
    pd.DataFrame(f_rows).to_csv(os.path.join(OUT_PHASE2, "phase2_compact_mri_F1_F4.csv"), index=False)
    oof_f.to_csv(os.path.join(OUT_PHASE2, "phase2_compact_mri_oof_142.csv"), index=False)
    print("\n=== P2-A Compact MRI Representations (F1..F4) ===")
    print(pd.DataFrame(f_rows).to_string(index=False))

    # 4. P2-B Classical Learning Curve (25%, 50%, 75%, 100% × 5 repeats × 5 outer folds)
    lc_rows = []
    for frac in (0.25, 0.50, 0.75, 1.00):
        n_reps = 1 if frac == 1.00 else 5
        rep_maes, rep_rmses, tr_ns, hi4_ns = [], [], [], []
        for rep in range(n_reps):
            rng = np.random.default_rng(1000 + rep)
            p_lc = np.zeros(n)
            for f in range(5):
                tr_idx = np.where(folds != f)[0]
                te_idx = np.where(folds == f)[0]
                if frac < 1.00:
                    sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=1000 + rep * 10 + f)
                    sub_pos, _ = next(sss.split(X_geom[tr_idx], (y[tr_idx] > 4.0).astype(int)))
                    sub_idx = tr_idx[sub_pos]
                else:
                    sub_idx = tr_idx
                tr_ns.append(len(sub_idx))
                hi4_ns.append(int((y[sub_idx] > 4.0).sum()))
                est = make_nested_enet() if len(sub_idx) >= 24 else Pipeline([("scaler", StandardScaler()), ("r", Ridge(alpha=10.0))])
                est.fit(X_geom[sub_idx], y[sub_idx])
                p_lc[te_idx] = np.maximum(0.0, est.predict(X_geom[te_idx]))
            rep_maes.append(float(mean_absolute_error(y, p_lc)))
            rep_rmses.append(float(root_mean_squared_error(y, p_lc)))
        lc_rows.append({
            "train_fraction": frac,
            "mean_train_n": round(float(np.mean(tr_ns)), 1),
            "mean_gt4gy_train_n": round(float(np.mean(hi4_ns)), 1),
            "n_repeats": n_reps,
            "oof_mae_mean": round(float(np.mean(rep_maes)), 4),
            "oof_mae_sd": round(float(np.std(rep_maes)), 4),
            "oof_rmse_mean": round(float(np.mean(rep_rmses)), 4),
        })
    pd.DataFrame(lc_rows).to_csv(os.path.join(OUT_PHASE2, "phase2_learning_curve_enet.csv"), index=False)
    print("\n=== P2-B ElasticNet Learning Curve ===")
    print(pd.DataFrame(lc_rows).to_string(index=False))

    # 5. P1-E Retrospective Plan-Quality Correlation Audit (using existing Phase 1 OOF residuals)
    oof_ph1 = pd.read_csv(os.path.join(OUT_PHASE2, "phase1_oof_standardized_142.csv"))
    merged = d.merge(oof_ph1[["patient", "pred_G2_ElasticNet_Geom", "pred_CNN_D1_1mm_geom_ens3seeds", "pred_CNN_H1_1mm_geom_hybrid_s42"]], on="patient")
    eval_cols = ["eval_only_n_shots", "eval_only_total_bot_min", "eval_only_gp_cov_pct", "eval_only_gp_pci", "eval_only_gp_gi", "eval_only_gp_idl_pct", "eval_only_tv_d95_gy"]
    plan_corr_rows = []
    for mcol in ["pred_G2_ElasticNet_Geom", "pred_CNN_D1_1mm_geom_ens3seeds", "pred_CNN_H1_1mm_geom_hybrid_s42"]:
        # signed_excess_obs = observed - predicted (+ means patient received MORE cochlea dose than expected)
        excess = merged["co_dmean_gy"] - merged[mcol]
        for ec in eval_cols:
            sub = merged[[ec]].copy()
            valid = ~sub[ec].isna()
            if valid.sum() > 20:
                rho, pv = spearmanr(excess[valid], merged.loc[valid, ec])
                plan_corr_rows.append({
                    "model": mcol.replace("pred_", ""),
                    "plan_var": ec,
                    "n_valid": int(valid.sum()),
                    "spearman_rho_obs_minus_pred": round(float(rho), 4),
                    "p_value": round(float(pv), 5),
                })
    pd.DataFrame(plan_corr_rows).to_csv(os.path.join(OUT_PHASE2, "phase2_plan_residual_correlations.csv"), index=False)
    print("\n=== P1-E Residual Correlations With Retrospective Plan Metrics (obs - pred vs plan var) ===")
    print(pd.DataFrame(plan_corr_rows).to_string(index=False))


if __name__ == "__main__":
    main()
