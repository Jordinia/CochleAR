#!/usr/bin/env python3
"""Interpretability & Conformal Calibration Analysis:
1) Channel-drop & permutation sensitivity across all 142 OOF test predictions
   for best trained 3D CNN (T1, T2, TV_mask, CO_mask, TV_SDM, CO_SDM).
2) 3D Spatial Occlusion Sensitivity map (8x8x8mm cube sweep on T1/T2 MRI channels)
   across representative near/mid/far test patients, saved as PNG.
3) Distance-stratified Mondrian Conformal & Barber CV+ evaluation on both
   ElasticNet and best 3D CNN (marginal + Near/Mid/Far tertile coverage).
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from train_3d_cnn import CacheDataset, CochleaROIScalarResNetV2, evaluate_loader

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
)
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
OUT_ROOT = os.path.join(PROJECT_ROOT, "outputs")
FIG_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def conformal_q_high(scores, alpha=0.10):
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = min(max(int(np.ceil((1.0 - alpha) * (n + 1))) - 1, 0), n - 1)
    return float(s[k])


def run_mondrian_conformal_eval(df_inv, oof_df):
    """Compare global CV+/Split vs Distance-Tertile Mondrian Conformal (strictly train-fold calibrated)."""
    y = df_inv["co_dmean_gy"].values
    dist = df_inv["min_dist_mm"].values
    folds = df_inv["fold"].values
    t1, t2 = np.quantile(dist, [1 / 3, 2 / 3])
    near_m = dist < t1
    mid_m = (dist >= t1) & (dist <= t2)
    far_m = dist > t2

    candidates = [("ElasticNet_Geom", "pred_G2_ElasticNet_Geom")]
    for col in sorted(oof_df.columns):
        if col in (
            "pred_CNN_D1_1mm_geom_s42",
            "pred_CNN_D1_1mm_geom_ens3seeds",
            "pred_CNN_D2_1mm_mri_geom_s42",
            "pred_CNN_D4_05mm_mri_geom_s42",
            "pred_CNN_E1_1mm_med3d_frozen_s42",
            "pred_CNN_H1_1mm_geom_hybrid_s42",
            "pred_CNN_H3_05mm_mri_hybrid_s42",
        ):
            candidates.append((col.replace("pred_", ""), col))

    rows = []
    for name, col in candidates:
        p = oof_df[col].values
        res_signed = y - p
        res_abs = np.abs(res_signed)
        # Out-of-fold Global Conformal & Mondrian (tertile) Conformal calibrated ONLY on folds != f
        hi_1s_glob = np.zeros(len(y))
        lo_2s_glob = np.zeros(len(y))
        hi_2s_glob = np.zeros(len(y))
        hi_1s_mond = np.zeros(len(y))
        lo_2s_mond = np.zeros(len(y))
        hi_2s_mond = np.zeros(len(y))

        for f in range(5):
            tr = folds != f
            te = folds == f
            tr_t1, tr_t2 = np.quantile(dist[tr], [1 / 3, 2 / 3])
            q1_g = conformal_q_high(res_signed[tr], 0.10)
            q2_g = conformal_q_high(res_abs[tr], 0.10)
            hi_1s_glob[te] = p[te] + q1_g
            lo_2s_glob[te] = np.maximum(0.0, p[te] - q2_g)
            hi_2s_glob[te] = p[te] + q2_g

            # Tertile-specific conformal quantiles inside training fold
            bins_tr = np.where(dist[tr] < tr_t1, 0, np.where(dist[tr] <= tr_t2, 1, 2))
            bins_te = np.where(dist[te] < tr_t1, 0, np.where(dist[te] <= tr_t2, 1, 2))
            te_indices = np.where(te)[0]
            for b in (0, 1, 2):
                q1_b = conformal_q_high(res_signed[tr][bins_tr == b], 0.10)
                q2_b = conformal_q_high(res_abs[tr][bins_tr == b], 0.10)
                sel = te_indices[bins_te == b]
                hi_1s_mond[sel] = p[sel] + q1_b
                lo_2s_mond[sel] = np.maximum(0.0, p[sel] - q2_b)
                hi_2s_mond[sel] = p[sel] + q2_b

        for label, lo2, hi2, hi1 in [
            (f"{name}_OOF_Global", lo_2s_glob, hi_2s_glob, hi_1s_glob),
            (f"{name}_OOF_Mondrian", lo_2s_mond, hi_2s_mond, hi_1s_mond),
        ]:
            rows.append({
                "method": label,
                "cov_2s_90": round(float(((y >= lo2) & (y <= hi2)).mean()), 4),
                "cov_1s_up90": round(float((y <= hi1).mean()), 4),
                "width_2s_gy": round(float((hi2 - lo2).mean()), 4),
                "margin_1s_gy": round(float((hi1 - p).mean()), 4),
                "near_cov_1s": round(float((y[near_m] <= hi1[near_m]).mean()), 4),
                "mid_cov_1s": round(float((y[mid_m] <= hi1[mid_m]).mean()), 4),
                "far_cov_1s": round(float((y[far_m] <= hi1[far_m]).mean()), 4),
            })

    cdf = pd.DataFrame(rows)
    cdf.to_csv(os.path.join(AUDIT_DIR, "conformal_mondrian_comparison_142.csv"), index=False)
    print("\n=== Mondrian vs Global Conformal Comparison ===")
    print(cdf.to_string(index=False))


def run_cnn_channel_and_occlusion(exp_name, res="1mm", modality="mri_geom", seed=42):
    os.environ["ROCR_VISIBLE_DEVICES"] = "0"
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    df_inv = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    cache_dir = os.path.join(PROJECT_ROOT, "data", "cache_1mm" if res == "1mm" else "cache_05mm")
    hybrid_csv = os.path.join(AUDIT_DIR, "hybrid_enet_base_142.csv")
    is_hybrid = "hybrid" in exp_name
    hdf = pd.read_csv(hybrid_csv) if is_hybrid else None

    ch_names = ["T1_MRI", "T2_MRI", "TV_mask", "CO_mask", "TV_SDM", "CO_SDM"]
    base_err, zero_errs = [], {c: [] for c in ch_names}
    all_preds = {}

    for f in range(5):
        ckpt = os.path.join(OUT_ROOT, exp_name, f"seed{seed}_fold{f}", "best.pt")
        if not os.path.exists(ckpt):
            print(f"Skipping channel attribution: {ckpt} not found")
            return
        model = CochleaROIScalarResNetV2(in_channels=6, widths=(24, 48, 96, 192), deep_s4=(res == "05mm")).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model"])
        model.eval()
        te_pats = df_inv.loc[df_inv["fold"] == f, "patient"].tolist()
        bp = dict(zip(hdf["patient"], hdf[f"base_fold{f}"])) if is_hybrid else None
        ds = CacheDataset(cache_dir, te_pats, modality=modality, base_preds=bp)

        with torch.no_grad():
            for idx in range(len(ds)):
                img, tv, co, rx_n, b, y, pat = ds[idx]
                img_b, tv_b, co_b = img.unsqueeze(0).to(dev).float(), tv.unsqueeze(0).to(dev).float(), co.unsqueeze(0).to(dev).float()
                rx_b, b_b = rx_n.unsqueeze(0).to(dev), b.unsqueeze(0).to(dev)
                p0 = float(model(img_b, tv_b, co_b, rx_b, base_pred=(b_b if is_hybrid else None)).clamp_min(0.0).item())
                yv = float(y.item())
                base_err.append(abs(p0 - yv))
                all_preds[pat] = (yv, p0, f)
                for ci, cname in enumerate(ch_names):
                    img_z = img_b.clone()
                    img_z[:, ci] = 0.0
                    pz = float(model(img_z, tv_b, co_b, rx_b, base_pred=(b_b if is_hybrid else None)).clamp_min(0.0).item())
                    zero_errs[cname].append(abs(pz - yv) - abs(p0 - yv))

    attr_rows = []
    for cname in ch_names:
        deltas = np.asarray(zero_errs[cname])
        attr_rows.append({
            "channel": cname,
            "mean_delta_mae_when_zeroed_gy": round(float(deltas.mean()), 4),
            "median_delta_mae_gy": round(float(np.median(deltas)), 4),
            "frac_worsened": round(float((deltas > 0).mean()), 4),
        })
    adf = pd.DataFrame(attr_rows).sort_values("mean_delta_mae_when_zeroed_gy", ascending=False)
    adf.to_csv(os.path.join(AUDIT_DIR, f"channel_attribution_{exp_name}.csv"), index=False)
    print(f"\n=== Zero-Channel Attribution on {exp_name} (n=142 OOF) ===")
    print(adf.to_string(index=False))

    # 3D Occlusion Sensitivity on 4 representative test cases (zeroing 8x8x8mm MRI patches on ch 0:2)
    if res != "1mm" or modality != "mri_geom":
        return
    p_med = df_inv.iloc[(df_inv["min_dist_mm"] - df_inv["min_dist_mm"].median()).abs().argsort()[:1]]["patient"].iloc[0]
    p_close = df_inv.sort_values("min_dist_mm").iloc[0]["patient"]
    p_near_good = df_inv[(df_inv["patient"] != p_close) & (df_inv["min_dist_mm"] < 1.5)].sort_values("co_dmean_gy", ascending=False).iloc[0]["patient"]
    p_large = df_inv.sort_values("tv_vol_cc", ascending=False).iloc[0]["patient"]
    picks = [
        ("Smallest gap (<1mm)", p_close),
        ("Close high-dose (<1.5mm)", p_near_good),
        ("Median gap (~2mm)", p_med),
        ("Largest Tumor", p_large),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.2), constrained_layout=True)
    stride, ksz = 4, 8
    for ax, (tag, pat) in zip(axes.ravel(), picks):
        _, p0, f = all_preds[pat]
        ckpt = os.path.join(OUT_ROOT, exp_name, f"seed{seed}_fold{f}", "best.pt")
        model = CochleaROIScalarResNetV2(in_channels=6, widths=(24, 48, 96, 192), deep_s4=False).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["model"])
        model.eval()
        bp = dict(zip(hdf["patient"], hdf[f"base_fold{f}"])) if is_hybrid else None
        ds = CacheDataset(cache_dir, [pat], modality=modality, base_preds=bp)
        img, tv, co, rx_n, b, y, _ = ds[0]
        co_mask = co[0].numpy() > 0.1
        zc = int(round(float(np.argwhere(co_mask)[:, 0].mean())))
        sens_map = np.zeros((64, 64), dtype=np.float32)
        cnt_map = np.zeros((64, 64), dtype=np.float32)

        img_b, tv_b, co_b = img.unsqueeze(0).to(dev).float(), tv.unsqueeze(0).to(dev).float(), co.unsqueeze(0).to(dev).float()
        rx_b, b_b = rx_n.unsqueeze(0).to(dev), b.unsqueeze(0).to(dev)
        z0 = max(0, zc - ksz // 2)
        z1 = min(64, z0 + ksz)
        with torch.no_grad():
            for y0 in range(0, 64 - ksz + 1, stride):
                for x0 in range(0, 64 - ksz + 1, stride):
                    occ = img_b.clone()
                    occ[:, 0:2, z0:z1, y0:y0 + ksz, x0:x0 + ksz] = 0.0
                    p_occ = float(model(occ, tv_b, co_b, rx_b, base_pred=(b_b if is_hybrid else None)).clamp_min(0.0).item())
                    sens_map[y0:y0 + ksz, x0:x0 + ksz] += abs(p_occ - p0)
                    cnt_map[y0:y0 + ksz, x0:x0 + ksz] += 1.0
        sens_map /= np.maximum(cnt_map, 1.0)
        ax.imshow(img[1, zc].numpy(), cmap="gray", origin="lower")
        hm = ax.imshow(sens_map, cmap="hot", alpha=0.52, origin="lower")
        if tv[0, zc].any():
            ax.contour(tv[0, zc].numpy() >= 0.5, levels=[0.5], colors=["#ff4d4d"], linewidths=1.4)
        ax.contour(co[0, zc].numpy() >= 0.2, levels=[0.5], colors=["#00e5ff"], linewidths=1.6)
        fig.colorbar(hm, ax=ax, fraction=0.046, label="|ΔPred| (Gy) on 8mm MRI occl.")
        ax.set_title(f"{tag}: {pat}\nTrue={float(y):.2f} Gy, Pred={p0:.2f} Gy (|Δ|={abs(p0-float(y)):.2f})", fontsize=9.5)
        ax.set_xticks([]); ax.set_yticks([])

    fig.savefig(os.path.join(FIG_DIR, f"cnn_occlusion_sensitivity_{exp_name}.png"), dpi=180)
    plt.close(fig)


def main():
    df_inv = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    oof_path = os.path.join(AUDIT_DIR, "final_oof_predictions_142.csv")
    if os.path.exists(oof_path):
        run_mondrian_conformal_eval(df_inv, pd.read_csv(oof_path))
    p = argparse.ArgumentParser()
    p.add_argument("--exp", type=str, default="D2_1mm_mri_geom")
    p.add_argument("--res", type=str, default="1mm")
    p.add_argument("--modality", type=str, default="mri_geom")
    args = p.parse_args()
    run_cnn_channel_and_occlusion(args.exp, res=args.res, modality=args.modality)


if __name__ == "__main__":
    main()
