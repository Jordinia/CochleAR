#!/usr/bin/env python3
"""Render multi-patient orthogonal QC overlay PNG from built 1.0mm and 0.5mm caches
so spatial alignment between T1, T2, TV, Cochlea, SDMs, and 64mm FoV is visually verified.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
)
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
FIG_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    df = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    picks = [
        ("Smallest gap", df.sort_values("min_dist_mm").iloc[0]["patient"]),
        ("Median gap", df.iloc[(df["min_dist_mm"] - df["min_dist_mm"].median()).abs().argsort()[:1]]["patient"].iloc[0]),
        ("Largest gap", df.sort_values("min_dist_mm", ascending=False).iloc[0]["patient"]),
        ("Largest TV", df.sort_values("tv_vol_cc", ascending=False).iloc[0]["patient"]),
    ]

    fig, axes = plt.subplots(len(picks), 4, figsize=(13.5, 3.2 * len(picks)), constrained_layout=True)
    for r_idx, (tag, pat) in enumerate(picks):
        z1 = np.load(os.path.join(PROJECT_ROOT, "data", "cache_1mm", f"{pat}.npz"))
        z05 = np.load(os.path.join(PROJECT_ROOT, "data", "cache_05mm", f"{pat}.npz"))
        img1 = z1["image"].astype(np.float32)
        img05 = z05["image"].astype(np.float32)
        # Choose axial slice passing through Cochlea center
        co1 = z1["co_mask"] > 0.1
        zc1 = int(round(float(np.argwhere(co1)[:, 0].mean())))
        co05 = z05["co_mask"] > 0.1
        zc05 = int(round(float(np.argwhere(co05)[:, 0].mean())))

        row_meta = df[df["patient"] == pat].iloc[0]
        panels = [
            (img1[0, zc1], z1["tv_mask"][zc1], z1["co_mask"][zc1], f"{tag}: {pat}\nT1 1mm (gap={row_meta['min_dist_mm']:.2f}mm)"),
            (img1[1, zc1], z1["tv_mask"][zc1], z1["co_mask"][zc1], f"T2 reg 1mm (Dco={float(z1['y_t1grid']):.2f} Gy)"),
            (img05[1, zc05], z05["tv_mask"][zc05], z05["co_mask"][zc05], f"T2 0.5mm (co_vox={int(z05['co_vox_05mm'])})"),
            (img05[4, zc05], z05["tv_mask"][zc05], z05["co_mask"][zc05], f"TV SDM 0.5mm + Contours"),
        ]
        for c_idx, (bg, tv_sl, co_sl, ttl) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            cmap = "coolwarm" if c_idx == 3 else "gray"
            ax.imshow(bg, cmap=cmap, origin="lower")
            if tv_sl.any():
                ax.contour(tv_sl >= 0.5, levels=[0.5], colors=["#ff4d4d"], linewidths=1.3)
            if co_sl.any():
                ax.contour(co_sl >= 0.2, levels=[0.5], colors=["#00e5ff"], linewidths=1.3)
            ax.set_title(ttl, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])

    out_path = os.path.join(FIG_DIR, "cache_qc_overlays_4cases.png")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print("Saved QC overlay:", out_path)


if __name__ == "__main__":
    main()
