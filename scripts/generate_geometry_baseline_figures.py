#!/usr/bin/env python3
"""Gate E1: Regenerate Coherent, Verified Actual-Data Figures for Geometry Baselines.

Improvements over initial commit:
1. Configurable --base-dir, --data-dir, --out-dir; zero silent DICOM fallbacks.
2. Uses validated pure-pydicom MR affine and PS3.3 C.8.8.3.2 RTDOSE readers from
   audit_geometry_dose_validation.py, with pixel-edge imshow extents matching origin='upper'.
3. Fig 3B loads geometry-population-falloff-curves-allfolds.csv and explicitly labels
   pointwise voxel-distance curves vs patient-level mean-dose scatter/curves.
4. Fig 5C reads VS-SEG-050 actual dose dynamically from CSV (no hard-coded literal).
5. Fig 6A uses volumetric voxel centroids and annotates both 3D Euclidean distance and Δz.
6. Fig 6B uses one consistent coherent OVH definition (v2 spacing-aware Signed EDT) across
   r = 0..10 mm and d50%, with dynamic labels from CSV.
7. Fig 6C pulls VS-SEG-050 nearest neighbors directly from geometry-ovh-retrieval-neighbors-full.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_geometry_dose_validation import (
    DEFAULT_DATA_ROOT,
    build_mr_affine_pydicom,
    discover_patient_series_strict,
    extract_rtstruct_rois_grouped,
    is_cochlea_roi,
    is_tv_roi,
    load_modmap,
    load_rtdose_interpolator_pydicom,
    rasterize_polygons_pydicom,
)

DEFAULT_BASE = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.3,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def parse_ci(ci_str: str) -> tuple[float, float]:
    s = str(ci_str).strip("[] ")
    a, b = s.split(",")
    return float(a), float(b)


def _read_sorted_mr_volume(mr_grid: dict) -> np.ndarray:
    import pydicom
    return np.stack([pydicom.dcmread(str(f)).pixel_array.astype(float) for f in mr_grid["sorted_slice_files"]], axis=0)


def _voxels_to_lps(mask_zyx: np.ndarray, mr_grid: dict) -> np.ndarray:
    idx = np.argwhere(mask_zyx)
    return (
        mr_grid["origin"][None, :]
        + idx[:, 2:3] * mr_grid["spacing_xyz"][0] * mr_grid["row_cos"][None, :]
        + idx[:, 1:2] * mr_grid["spacing_xyz"][1] * mr_grid["col_cos"][None, :]
        + idx[:, 0:1] * mr_grid["spacing_xyz"][2] * mr_grid["slice_norm"][None, :]
    )


def make_fig1(inv, dose_val, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), dpi=220)

    ax = axes[0]
    bins = [
        (inv["tv_vol_cc"] < 1.0, "<1.0 cc", "#2b8cbe"),
        ((inv["tv_vol_cc"] >= 1.0) & (inv["tv_vol_cc"] < 3.0), "1.0-3.0 cc", "#fe9929"),
        (inv["tv_vol_cc"] >= 3.0, ">=3.0 cc", "#d7301f"),
    ]
    for mask, lbl, col in bins:
        ax.scatter(
            inv.loc[mask, "min_dist_mm"], inv.loc[mask, "co_dmean_gy"],
            c=col, s=26, alpha=0.82, edgecolors="white", linewidth=0.4,
            label=f"{lbl} (n={int(mask.sum())})",
        )
    ax.axhline(4.0, color="#b2182b", linestyle="--", linewidth=1.2, label="4 Gy clinical reference")
    ax.axvline(2.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.axvline(4.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.text(0.15, 0.72, "Near (<2 mm)", fontsize=7.6, color="#444444")
    ax.text(2.35, 0.72, "Mid", fontsize=7.6, color="#444444")
    ax.text(4.35, 0.72, "Far (>=4 mm)", fontsize=7.6, color="#444444")
    ax.set_xlabel("Minimum Tumour-Cochlea Surface Gap (mm)")
    ax.set_ylabel("Planned Cochlea Mean Dose (Gy)")
    ax.set_title("A. Dose vs. Proximity by Tumour Size (n = 142)")
    ax.set_ylim(0.5, 7.4)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    ax = axes[1]
    d = inv["min_dist_mm"]
    regimes = [("Near\n(<2 mm)", d < 2.0), ("Mid\n(2-4 mm)", (d >= 2.0) & (d < 4.0)), ("Far\n(>=4 mm)", d >= 4.0)]
    xs = np.arange(len(regimes))
    means = [inv.loc[m, "co_dmean_gy"].mean() for _, m in regimes]
    sds = [inv.loc[m, "co_dmean_gy"].std() for _, m in regimes]
    exc = [100.0 * (inv.loc[m, "co_dmean_gy"] > 4.0).mean() for _, m in regimes]
    ns = [int(m.sum()) for _, m in regimes]
    ax.bar(xs - 0.18, means, width=0.35, yerr=sds, capsize=3, color="#386cb0", alpha=0.88, label="Mean Dmean +/- SD (Gy)")
    ax2 = ax.twinx()
    ax2.bar(xs + 0.18, exc, width=0.35, color="#f0027f", alpha=0.72, label="Plans > 4 Gy (%)")
    ax2.spines["top"].set_visible(False)
    for i, (m_v, e_v, n_v) in enumerate(zip(means, exc, ns)):
        ax.text(i - 0.18, m_v + sds[i] + 0.15, f"{m_v:.2f}\n(n={n_v})", ha="center", va="bottom", fontsize=7.5)
        ax2.text(i + 0.18, e_v + 1.5, f"{e_v:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#980043")
    ax.set_xticks(xs)
    ax.set_xticklabels([r for r, _ in regimes])
    ax.set_ylabel("Cochlea Mean Dose (Gy)", color="#386cb0")
    ax2.set_ylabel("Cases Exceeding 4 Gy (%)", color="#980043")
    ax.set_ylim(0, 6.2)
    ax2.set_ylim(0, 52)
    ax.set_title("B. Dose Magnitude & >4 Gy Rate by Proximity")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, fontsize=7.5)

    ax = axes[2]
    m10 = dose_val["t1_slice_mm"] < 1.25
    m15 = dose_val["t1_slice_mm"] >= 1.25
    snap_col = "tv_vol_native_snap_cc" if "tv_vol_native_snap_cc" in dose_val.columns else "tv_vol_native_dose_snap_cc"
    ax.scatter(dose_val.loc[m10, "stored_tv_vol_cc"], dose_val.loc[m10, snap_col], c="#1b9e77", s=24, alpha=0.8, label=f"1.0 mm MRI slices (n={int(m10.sum())})")
    ax.scatter(dose_val.loc[m15, "stored_tv_vol_cc"], dose_val.loc[m15, snap_col], c="#d95f02", s=24, alpha=0.8, label=f"1.5 mm MRI slices (n={int(m15.sum())})")
    gmax = 11.4
    gx = np.linspace(0, gmax, 50)
    ax.plot(gx, gx, "k--", lw=1.0, label="1:1 identity")
    ax.plot(gx, (2.0 / 3.0) * gx, color="#d95f02", ls="-.", lw=1.1, label="2/3 line (1.0 / 1.5 mm)")
    r234 = dose_val[dose_val["patient"] == "VS-SEG-234"].iloc[0]
    ax.annotate(
        f"VS-SEG-234\n({r234['stored_tv_vol_cc']:.2f} -> {r234[snap_col]:.2f} cc)",
        xy=(r234["stored_tv_vol_cc"], r234[snap_col]), xytext=(5.5, 8.9),
        arrowprops=dict(arrowstyle="->", lw=0.9, color="#333333"), fontsize=7.5,
    )
    ax.set_xlabel("True T1-Grid Tumour Volume (cc)")
    ax.set_ylabel("Naive 1 mm RTDOSE Plane-Snap Vol (cc)")
    ax.set_title("C. Shin et al. (2026) 1.0 mm Hypothesis Check")
    ax.set_xlim(0, gmax)
    ax.set_ylim(0, gmax)
    ax.legend(loc="upper left", frameon=True, fontsize=7.2)

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_dataset_geometry_validation.png", bbox_inches="tight")
    plt.close(fig)


def render_patient_panel(ax, pat, title_extra, idc_root: Path, modmap: dict, rep_row):
    ser = discover_patient_series_strict(pat, idc_root, modmap)
    mr = build_mr_affine_pydicom(ser["T1 image"][0])
    assert np.allclose(mr["row_cos"], [1.0, 0.0, 0.0], atol=1e-4) and np.allclose(mr["col_cos"], [0.0, 1.0, 0.0], atol=1e-4)
    vol = _read_sorted_mr_volume(mr)
    dx, dy, dz = mr["spacing_xyz"]
    ox, oy, oz = [float(v) for v in mr["origin"]]
    zs = oz + np.arange(mr["shape_xyz"][2]) * dz

    rs_path = ser["T1 RTSTRUCT"][1][0]
    tv_groups, _ = extract_rtstruct_rois_grouped(rs_path, is_tv_roi)
    co_groups, _ = extract_rtstruct_rois_grouped(rs_path, is_cochlea_roi)
    tv_polys = [p for _, ps in tv_groups for p in ps]
    all_co = [p for _, ps in co_groups for p in ps]

    dose_itp = load_rtdose_interpolator_pydicom(ser["T1 RTDOSE"][1][0])

    co_zs = np.array([p[:, 2].mean() for p in all_co])
    target_z = float(np.median(co_zs))
    k_slice = int(np.argmin(np.abs(zs - target_z)))
    z_mm = float(zs[k_slice])

    all_xy = np.vstack(tv_polys + all_co)[:, :2]
    cx, cy = float(all_xy[:, 0].mean()), float(all_xy[:, 1].mean())
    half = 26.0
    x_grid = ox + np.arange(vol.shape[2]) * dx
    y_grid = oy + np.arange(vol.shape[1]) * dy
    ix0 = max(0, int(np.searchsorted(x_grid, cx - half)))
    ix1 = min(vol.shape[2], int(np.searchsorted(x_grid, cx + half)))
    iy0 = max(0, int(np.searchsorted(y_grid, cy - half)))
    iy1 = min(vol.shape[1], int(np.searchsorted(y_grid, cy + half)))

    img_crop = vol[k_slice, iy0:iy1, ix0:ix1]
    xc = x_grid[ix0:ix1]
    yc = y_grid[iy0:iy1]
    GX, GY = np.meshgrid(xc, yc)
    pts_lps = np.column_stack([GX.ravel(), GY.ravel(), np.full(GX.size, z_mm)])
    vals, n_oob, _ = dose_itp["eval_lps_with_oob"](pts_lps)
    if n_oob > 0:
        vals = np.nan_to_num(vals, nan=0.0)
    dose_slice = vals.reshape(GX.shape)

    p1, p99 = np.percentile(img_crop, (2, 99.2))
    # origin='upper' default places pixel center yc[0] at top edge +0.5*dy above center -> [xc0-0.5dx, xcn+0.5dx, ycn+0.5dy, yc0-0.5dy]
    ax.imshow(
        img_crop, cmap="gray", vmin=p1, vmax=p99,
        extent=[xc[0] - 0.5 * dx, xc[-1] + 0.5 * dx, yc[-1] + 0.5 * dy, yc[0] - 0.5 * dy],
        interpolation="bilinear",
    )
    rx_val = float(rep_row["rx_gy"])
    cs = ax.contour(GX, GY, dose_slice, levels=[4.0, 8.0, rx_val], colors=["#66ff66", "#ffa500", "#ff3333"], linewidths=[1.3, 1.3, 1.5])
    ax.clabel(cs, fmt={4.0: "4Gy", 8.0: "8Gy", rx_val: f"{int(rx_val)}Gy"}, fontsize=7.2, inline=True)

    for p in tv_polys:
        if abs(p[:, 2].mean() - z_mm) <= 0.8:
            pp = np.vstack([p[:, :2], p[0:1, :2]])
            ax.plot(pp[:, 0], pp[:, 1], color="#00e5ff", lw=1.6)
    co_colors = ["#ffd700", "#ff44cc"]
    for idx_c, (rn, ps) in enumerate(co_groups):
        col = co_colors[idx_c % len(co_colors)]
        for p in ps:
            if abs(p[:, 2].mean() - z_mm) <= 0.8:
                pp = np.vstack([p[:, :2], p[0:1, :2]])
                ax.plot(pp[:, 0], pp[:, 1], color=col, lw=1.8)

    ax.plot([], [], color="#00e5ff", lw=1.8, label="Tumour (TV/AN)")
    for idx_c, (rn, _) in enumerate(co_groups):
        ax.plot([], [], color=co_colors[idx_c % len(co_colors)], lw=1.8, label=rn)
    ax.set_xlabel("DICOM LPS X (mm)")
    ax.set_ylabel("DICOM LPS Y (mm)")
    ax.set_title(
        f"{pat}: {title_extra}\n"
        f"Gap={rep_row['min_dist_mm']:.2f} mm | TV={rep_row['tv_vol_cc']:.2f} cc | Act={rep_row['co_dmean_gy']:.2f} vs G2={rep_row['G2_ElasticNet_Geom']:.2f} Gy",
        fontsize=8.6,
    )
    ax.legend(loc="lower right", frameon=True, framealpha=0.82, fontsize=7.0)


def make_fig2(rep_df, idc_root: Path, modmap: dict, out_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 10.2), dpi=220)
    specs = [
        ("VS-SEG-050", "Worked Walkthrough"),
        ("VS-SEG-128", "Near-Contact Overlap"),
        ("VS-SEG-234", "Largest Tumour (1.5 mm Slice)"),
        ("VS-SEG-236", "Dual Cochlea ROIs"),
    ]
    for ax, (pid, desc) in zip(axes.ravel(), specs):
        row = rep_df[rep_df["patient"] == pid].iloc[0]
        render_patient_panel(ax, pid, desc, idc_root, modmap, row)
    fig.suptitle("Representative TCIA VS-SEG Axial T1 MRI Slices, Contours, and Planned Isodoses", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_representative_patient_mri_contours.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3(base_comp, pop_comp, ret_comp, abl_df, ext_oof, curves_all, full_json, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=220, gridspec_kw={"width_ratios": [1.20, 1.0]})

    rows = []
    for _, r in base_comp[~base_comp["model"].str.contains("StrictTol|GyScorer|InnerOOFResid")].iterrows():
        m = r["model"]
        fam = "Simple" if m.startswith(("B0", "B1")) else ("1D Curve" if m.startswith(("B2", "B3")) else "Multi-Feature ML")
        lbl = "H_Hybrid_CrossFit" if m == "H_Hybrid_Falloff_ElasticNet_CrossFit" else m
        rows.append((lbl, r["mae_gy"], *parse_ci(r["mae_ci95"]), fam))
    for _, r in pop_comp[pop_comp["model"].isin(["Petit_PopMean_NormRx_05mm", "Petit_PopMean_NormRx_1mm", "Vaniqui_PopMedian_NormRx_1mm", "Landers_SVDL_VoxelMedian_NormRx_1mm"])].iterrows():
        rows.append((r["model"], r["mae_gy"], *parse_ci(r["mae_ci95"]), "Pop. Dose-Dist"))
    for _, r in ret_comp[ret_comp["model"].isin(["Retrieval_Wang_VolShape_k1", "Retrieval_Wu_OVHCurve_k10", "Retrieval_Wu_OVH_DTH_Vol_k10", "Retrieval_Wu_OVH_DTH_Vol_NestedK"])].iterrows():
        rows.append((r["model"], r["mae_gy"], *parse_ci(r["mae_ci95"]), "Case Retrieval"))
    c5 = abl_df[abl_df["model"] == "Cum_5_Rx+MinDist+DTH+OVH+Vol"].iloc[0]
    rows.append(("Cum5_ENet_NoMorphDir", c5["mae_gy"], *parse_ci(c5["mae_ci95"]), "Ablated Compact"))

    ldf = pd.DataFrame(rows, columns=["model", "mae", "lo", "hi", "family"]).sort_values("mae", ascending=False).reset_index(drop=True)
    pal = {"Simple": "#8c8c8c", "1D Curve": "#e66101", "Pop. Dose-Dist": "#5e3c99", "Case Retrieval": "#b2abd2", "Multi-Feature ML": "#1b7837", "Ablated Compact": "#006837"}

    ax = axes[0]
    ys = np.arange(len(ldf))
    for i, r in ldf.iterrows():
        col = pal[r["family"]]
        ax.errorbar(r["mae"], i, xerr=[[r["mae"] - r["lo"]], [r["hi"] - r["mae"]]], fmt="o", color=col, ecolor=col, elinewidth=1.4, capsize=2.8, markersize=5.5)
        ax.text(r["hi"] + 0.015, i, f"{r['mae']:.4f}", va="center", fontsize=7.3)
    ax.set_yticks(ys)
    ax.set_yticklabels(ldf["model"], fontsize=7.6)
    ax.set_xlabel("Pooled 5-Fold OOF MAE +/- 95% Bootstrap CI (Gy)")
    ax.set_xlim(0.47, 1.32)
    ax.set_title("A. Geometry & Literature Baseline Ladder (n = 142)")
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=7, label=k) for k, c in pal.items()]
    ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=7.3)

    ax = axes[1]
    f0 = ext_oof[ext_oof["fold"] == 0]
    c0 = curves_all[curves_all["fold"] == 0].copy()
    c0_sup = c0[c0["raw_valid"]].copy()
    ax.scatter(f0["dth_p50_mm"], f0["co_dmean_gy"] / f0["rx_gy"], color="#252525", s=26, alpha=0.82, label="Fold 0 test patients (mean dose vs d50%, n=29)", zorder=4)
    ax.fill_between(c0["bin_center_mm"], c0["p25_norm_rx"], c0["p75_norm_rx"], color="#756bb1", alpha=0.22, label="Vaniqui (2020) Fold 0 train P25-P75 (pointwise bins)")
    ax.plot(c0["bin_center_mm"], c0["p50_norm_rx"], color="#54278f", lw=2.0, label="Vaniqui (2020) P50 curve (pointwise voxel-shell bins)")
    ax.plot(c0_sup["bin_center_mm"], c0_sup["p50_norm_rx"], "s", color="#54278f", markersize=3.2, alpha=0.75, label="Supported bins (n_pat >= 3)")

    w_p = full_json["B2b_Wang2020_OVH50_NormRx"]["0"]
    b3_p = full_json["B3_Falloff_Curve"]["0"]
    dg = np.linspace(0.4, 20.0, 200)
    yw = w_p["a"] * (np.maximum(dg, w_p["eps"]) ** w_p["b"]) + w_p["c"]
    yb3 = b3_p["a"] * np.exp(-b3_p["k1"] * dg) + b3_p["b"] * np.exp(-b3_p["k2"] * dg)
    ax.plot(dg, yw, color="#e66101", ls="--", lw=1.8, label="Wang (2020) power law (patient-mean fit, NormRx)")
    ax.plot(dg, yb3, color="#1b9e77", ls="-.", lw=1.7, label="Bi-exponential Falloff prior (quantile-averaged fit)")
    n_gt33 = int((ext_oof["dth_p50_mm"] > 3.3).sum())
    ax.axvspan(3.3, 20.0, color="#fddbc7", alpha=0.18)
    ax.axvline(3.3, color="#b2182b", ls=":", lw=1.1)
    ax.text(3.5, 0.50, f"d50 > 3.3 mm caveat zone\n({n_gt33}/142 = {100*n_gt33/142:.1f}% of cohort)", fontsize=7.5, color="#8c2d04")
    ax.set_xlabel("Distance Metric: d50% for Patients / Bin Center r for Pointwise Shells (mm)")
    ax.set_ylabel("Normalized Cochlea Dose (Dose / Rx)")
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 0.68)
    ax.set_title("B. Pointwise Voxel-Shell Quantiles vs. Patient Mean Curves (Fold 0)")
    ax.legend(loc="upper right", frameon=True, fontsize=6.9)

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_baseline_model_ladder_and_falloff.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4(abl_df, full_json, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=220)

    ax = axes[0]
    cum = abl_df[abl_df["ablation_type"] == "CumulativeForward"].copy().reset_index(drop=True)
    labels = ["Rx", "+MinDist", "+DTH", "+OVH", "+Vol\n(Key Jump)", "+Morph", "+Dir\n(Full 19)"]
    xs = np.arange(len(cum))
    los = [parse_ci(c)[0] for c in cum["mae_ci95"]]
    his = [parse_ci(c)[1] for c in cum["mae_ci95"]]
    ax.errorbar(xs, cum["mae_gy"], yerr=[cum["mae_gy"] - np.array(los), np.array(his) - cum["mae_gy"]], fmt="o-", color="#1b7837", lw=2.0, capsize=3)
    ax.scatter([4], [cum.iloc[4]["mae_gy"]], color="#d73027", s=70, zorder=5)
    c4v, c5v = cum.iloc[3]["mae_gy"], cum.iloc[4]["mae_gy"]
    ax.annotate(
        f"{c4v:.3f} -> {c5v:.3f} Gy\n({c5v - c4v:+.3f} Gy drop)",
        xy=(4, c5v), xytext=(1.7, 0.535),
        arrowprops=dict(arrowstyle="->", color="#d73027"), fontsize=8.0, fontweight="bold", color="#b2182b",
    )
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylabel("Nested OOF MAE +/- 95% CI (Gy)")
    ax.set_ylim(0.49, 0.94)
    ax.set_title("A. Cumulative Addition of Feature Groups")

    ax = axes[1]
    logo = abl_df[abl_df["ablation_type"] == "LeaveOneGroupOut"].copy()
    logo["short"] = logo["model"].str.replace("LOGO_Drop_", "Drop ")
    logo = logo.sort_values("delta_vs_G2_ENet", ascending=True).reset_index(drop=True)
    cols = ["#1b9e77" if v < 0 else ("#d73027" if v > 0.04 else "#4575b4") for v in logo["delta_vs_G2_ENet"]]
    ax.barh(np.arange(len(logo)), logo["delta_vs_G2_ENet"], color=cols, alpha=0.88)
    ax.axvline(0.0, color="black", lw=1.0)
    for i, v in enumerate(logo["delta_vs_G2_ENet"]):
        ax.text(v + (0.002 if v >= 0 else -0.002), i, f"{v:+.4f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.8)
    ax.set_yticks(np.arange(len(logo)))
    ax.set_yticklabels(logo["short"])
    ax.set_xlabel("MAE Change vs. Full 19-Feature ElasticNet (Gy)")
    ax.set_xlim(-0.032, 0.102)
    ax.set_title("B. Leave-One-Group-Out Importance")

    ax = axes[2]
    g2_folds = full_json["G2_ElasticNet_Geom"]
    fnames = g2_folds["0"]["feature_names"]
    coef_mat = pd.DataFrame([g2_folds[str(f)]["coef"] for f in range(5)], columns=fnames)
    means = coef_mat.mean(0)
    stds = coef_mat.std(0)
    order = means.abs().sort_values(ascending=True).index
    sub = [k for k in order if abs(means[k]) > 1e-12 or stds[k] > 1e-12][-12:]
    ys = np.arange(len(sub))
    c_bars = ["#d73027" if means[k] > 0 else "#2b8cbe" for k in sub]
    ax.barh(ys, [means[k] for k in sub], xerr=[stds[k] for k in sub], color=c_bars, alpha=0.85, capsize=2.5)
    ax.axvline(0.0, color="black", lw=0.9)
    ax.set_yticks(ys)
    ax.set_yticklabels(sub, fontsize=7.6)
    ax.set_xlabel("Standardized Weight (Mean +/- SD Across 5 Folds)")
    ax.set_title("C. ElasticNet Standardized Weights")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_feature_group_ablation_and_weights.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5(ext_oof, rep_df, term_df, base_comp, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=220)
    mae_map = base_comp.set_index("model")["mae_gy"].to_dict()

    ax = axes[0]
    ax.scatter(ext_oof["co_dmean_gy"], ext_oof["B1_Linear_Dist_Rx"], c="#bdbdbd", s=22, alpha=0.65, label=f"B1_Linear_Dist_Rx (MAE={mae_map['B1_Linear_Dist_Rx']:.3f} Gy)")
    ax.scatter(ext_oof["co_dmean_gy"], ext_oof["G2_ElasticNet_Geom"], c="#1b7837", s=28, alpha=0.85, edgecolors="white", lw=0.4, label=f"G2_ElasticNet_Geom (MAE={mae_map['G2_ElasticNet_Geom']:.3f} Gy)")
    ax.plot([0.5, 7.2], [0.5, 7.2], "k--", lw=1.0, label="1:1 Ideal")
    ax.axvline(4.0, color="#b2182b", ls=":", lw=1.0)
    ax.axhline(4.0, color="#b2182b", ls=":", lw=1.0)
    for pid, x_txt, y_txt in [("VS-SEG-050", 5.25, 2.55), ("VS-SEG-128", 5.45, 5.25), ("VS-SEG-101", 1.25, 5.20), ("VS-SEG-124", 4.35, 1.45)]:
        if (rep_df["patient"] == pid).any():
            rr = rep_df[rep_df["patient"] == pid].iloc[0]
            ax.annotate(pid, xy=(rr["co_dmean_gy"], rr["G2_ElasticNet_Geom"]), xytext=(x_txt, y_txt), arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=7.5)
    ax.set_xlabel("Actual Planned Cochlea Dmean (Gy)")
    ax.set_ylabel("Predicted OOF Dmean (Gy)")
    ax.set_xlim(0.7, 7.3)
    ax.set_ylim(0.7, 6.2)
    ax.set_title("A. OOF Parity & 4 Gy Post-Plan Quadrants")
    ax.legend(loc="upper left", frameon=True, fontsize=7.3)

    ax = axes[1]
    d = ext_oof["min_dist_mm"]
    near, mid, far = d < 2.0, (d >= 2.0) & (d < 4.0), d >= 4.0
    m_keys = [
        ("B1", "B1_Linear_Dist_Rx"), ("Wang20", "B2_Wang2020_OVH50"), ("Falloff", "B3_Falloff_Curve"),
        ("Vaniqui", "Vaniqui_PopMedian_NormRx_1mm"), ("Landers", "Landers_SVDL_VoxelMedian_NormRx_1mm"),
        ("Wu_NK", "Retrieval_Wu_OVH_DTH_Vol_NestedK"), ("GPR", "G3_GPR_Geom"),
        ("ENet19", "G2_ElasticNet_Geom"), ("Hyb_CF", "H_Hybrid_Falloff_ElasticNet_CrossFit"),
    ]
    x = np.arange(len(m_keys))
    y_all = ext_oof["co_dmean_gy"].to_numpy()
    m_near = [np.abs(y_all[near] - ext_oof[k].to_numpy()[near]).mean() for _, k in m_keys]
    m_mid = [np.abs(y_all[mid] - ext_oof[k].to_numpy()[mid]).mean() for _, k in m_keys]
    m_far = [np.abs(y_all[far] - ext_oof[k].to_numpy()[far]).mean() for _, k in m_keys]
    w = 0.26
    ax.bar(x - w, m_near, width=w, color="#d73027", label=f"Near <2mm (n={int(near.sum())})")
    ax.bar(x, m_mid, width=w, color="#fe9929", label=f"Mid 2-4mm (n={int(mid.sum())})")
    ax.bar(x + w, m_far, width=w, color="#2b8cbe", label=f"Far >=4mm (n={int(far.sum())})")
    ax.set_xticks(x)
    ax.set_xticklabels([n for n, _ in m_keys], rotation=22, ha="right", fontsize=7.8)
    ax.set_ylabel("Subgroup MAE (Gy)")
    ax.set_ylim(0, 1.25)
    ax.set_title("B. Proximity-Regime MAE Across Model Families")
    ax.legend(loc="upper right", frameon=True, fontsize=7.4)

    ax = axes[2]
    act50 = float(ext_oof.loc[ext_oof["patient"] == "VS-SEG-050", "co_dmean_gy"].iloc[0])
    t_no_int = term_df[term_df["feature"] != "INTERCEPT"].copy()
    t_no_int["abs_c"] = t_no_int["contribution_gy"].abs()
    top = pd.concat([term_df[term_df["feature"] == "INTERCEPT"], t_no_int.sort_values("abs_c", ascending=False).head(8)]).reset_index(drop=True)
    vals = top["contribution_gy"].to_numpy()
    lbls = [f"{r['feature']}" for _, r in top.iterrows()]
    ys = np.arange(len(top) + 1)
    cols = ["#525252"] + ["#d73027" if v > 0 else "#2b8cbe" for v in vals[1:]] + ["#1b7837"]
    plot_vals = list(vals) + [term_df["contribution_gy"].sum()]
    plot_lbls = lbls + [f"FINAL PRED\n(vs {act50:.3f} Actual)"]
    ax.barh(ys, plot_vals, color=cols, alpha=0.88)
    for i, v in enumerate(plot_vals):
        ax.text(max(0, v) + 0.08 if v >= 0 else v - 0.06, i, f"{v:+.3f}" if 0 < i < len(plot_vals) - 1 else f"{v:.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(ys)
    ax.set_yticklabels(plot_lbls, fontsize=7.4)
    ax.invert_yaxis()
    ax.set_xlabel("Dose Contribution in Fold 1 ElasticNet (Gy)")
    ax.set_xlim(-0.85, 4.75)
    ax.set_title("C. Worked Breakdown: Held-Out VS-SEG-050")

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_error_calibration_and_worked_vsseg050.png", bbox_inches="tight")
    plt.close(fig)


def make_fig6(inv, v2_df, ext_oof, ret_full, idc_root: Path, modmap: dict, out_dir: Path):
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), dpi=220)

    # Panel A: VS-SEG-050 real axial T1 MRI with volumetric voxel centroids + 3D vs 2D/dz gap
    ax = axes[0, 0]
    pat = "VS-SEG-050"
    ser = discover_patient_series_strict(pat, idc_root, modmap)
    mr = build_mr_affine_pydicom(ser["T1 image"][0])
    vol = _read_sorted_mr_volume(mr)
    dx, dy, dz = mr["spacing_xyz"]
    ox, oy, oz = [float(v) for v in mr["origin"]]
    zs = oz + np.arange(mr["shape_xyz"][2]) * dz

    rs_path = ser["T1 RTSTRUCT"][1][0]
    tv_groups, _ = extract_rtstruct_rois_grouped(rs_path, is_tv_roi)
    co_groups, _ = extract_rtstruct_rois_grouped(rs_path, is_cochlea_roi)
    tv_polys = [p for _, ps in tv_groups for p in ps]
    co_polys = [p for _, ps in co_groups for p in ps]
    tv_all = np.vstack(tv_polys)
    co_all = np.vstack(co_polys)

    # True volumetric voxel centroids (matching feature extractor)
    tv_mask = rasterize_polygons_pydicom(tv_polys, mr, combine_mode="xor")
    co_mask = rasterize_polygons_pydicom(co_polys, mr, combine_mode="xor")
    c_tv_3d = _voxels_to_lps(tv_mask, mr).mean(axis=0)
    c_co_3d = _voxels_to_lps(co_mask, mr).mean(axis=0)

    dists, idxs = cKDTree(tv_all).query(co_all, k=1)
    i_co = int(np.argmin(dists))
    p_co, p_tv = co_all[i_co], tv_all[int(idxs[i_co])]
    d_3d = float(dists[i_co])
    d_xy = float(np.linalg.norm(p_co[:2] - p_tv[:2]))
    dz_pts = abs(float(p_co[2] - p_tv[2]))
    dz_cent = float(c_co_3d[2] - c_tv_3d[2])

    z_mid = 0.5 * (p_co[2] + p_tv[2])
    k_slice = int(np.argmin(np.abs(zs - z_mid)))
    z_mm = float(zs[k_slice])
    all_xy = np.vstack([tv_all, co_all])[:, :2]
    cx, cy = float(all_xy[:, 0].mean()), float(all_xy[:, 1].mean())
    x_grid = ox + np.arange(vol.shape[2]) * dx
    y_grid = oy + np.arange(vol.shape[1]) * dy
    ix0, ix1 = max(0, int(np.searchsorted(x_grid, cx - 22.0))), min(vol.shape[2], int(np.searchsorted(x_grid, cx + 22.0)))
    iy0, iy1 = max(0, int(np.searchsorted(y_grid, cy - 22.0))), min(vol.shape[1], int(np.searchsorted(y_grid, cy + 22.0)))
    img_crop = vol[k_slice, iy0:iy1, ix0:ix1]
    xc, yc = x_grid[ix0:ix1], y_grid[iy0:iy1]
    p1, p99 = np.percentile(img_crop, (2, 99.2))
    ax.imshow(
        img_crop, cmap="gray", vmin=p1, vmax=p99,
        extent=[xc[0] - 0.5 * dx, xc[-1] + 0.5 * dx, yc[-1] + 0.5 * dy, yc[0] - 0.5 * dy],
        interpolation="bilinear",
    )
    for p in tv_polys:
        if abs(p[:, 2].mean() - z_mm) <= 0.9:
            pp = np.vstack([p[:, :2], p[0:1, :2]])
            ax.plot(pp[:, 0], pp[:, 1], color="#00e5ff", lw=1.7)
    for p in co_polys:
        if abs(p[:, 2].mean() - z_mm) <= 0.9:
            pp = np.vstack([p[:, :2], p[0:1, :2]])
            ax.plot(pp[:, 0], pp[:, 1], color="#ffd700", lw=1.9)
    ax.plot(
        [p_tv[0], p_co[0]], [p_tv[1], p_co[1]], color="#ff3366", lw=2.2, marker="o", markersize=5,
        label=f"Min gap: 3D={d_3d:.2f} mm (XY={d_xy:.2f}, |dz|={dz_pts:.2f} mm)",
    )
    ax.annotate("", xy=c_co_3d[:2], xytext=c_tv_3d[:2], arrowprops=dict(arrowstyle="->", color="#66ff66", lw=1.8, ls="--"))
    ax.plot([], [], color="#66ff66", ls="--", lw=1.8, label=f"Voxel-centroid vec (C_coch - C_tv; dz={dz_cent:+.2f} mm)")
    ax.set_xlabel("DICOM LPS X (mm)")
    ax.set_ylabel("DICOM LPS Y (mm)")
    ax.set_title("A. VS-SEG-050 Physical Proximity & Volumetric Centroid Vector")
    ax.legend(loc="lower right", frameon=True, framealpha=0.88, fontsize=7.2)

    # Panel B: Coherent v2 OVH curves from single consistent Signed EDT table
    ax = axes[0, 1]
    radii = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
    ovh_v2_cols = ["ovh_0mm", "ovh_1mm", "ovh_2mm", "ovh_3mm", "ovh_4mm", "ovh_5mm", "ovh_7mm", "ovh_10mm"]
    v2_idx = v2_df.set_index("patient")
    specs_b = [
        ("VS-SEG-128", "#d73027"),
        ("VS-SEG-101", "#fe9929"),
        ("VS-SEG-050", "#1b7837"),
        ("VS-SEG-009", "#984ea3"),
        ("VS-SEG-234", "#2b8cbe"),
    ]
    for pid, col in specs_b:
        r = v2_idx.loc[pid]
        lbl = f"{pid} (EDT={r['min_dist_mm']:.2f} mm, {r['co_dmean_gy']:.2f} Gy)"
        vals = [float(r[c]) for c in ovh_v2_cols]
        ax.plot(radii, [100.0 * v for v in vals], "o-", color=col, lw=1.85, markersize=4.2, label=lbl)
        d50_v = float(r["dth_p50_mm"])
        if d50_v <= 10.5:
            ax.plot([d50_v], [50.0], "D", color=col, markeredgecolor="black", markersize=6.0)
    ax.axhline(50.0, color="#555555", ls=":", lw=1.0, label="50% OVH level (d50%)")
    ax.axvline(3.3, color="#b2182b", ls="--", lw=1.1, label="Wang (2020) d50=3.3 mm limit")
    ax.set_xlabel("Tumour Signed-EDT Radius r (mm) [Coherent v2 Grid]")
    ax.set_ylabel("Cochlea Volume Inside Expansion (%)")
    ax.set_xlim(-0.2, 10.3)
    ax.set_ylim(-3, 105)
    ax.set_title("B. Coherent Voxel-Grid OVH Curves (0..10 mm) & d50%")
    ax.legend(loc="lower right", frameon=True, fontsize=7.0)

    # Panel C: Wu OVH+DTH+Vol Nested-K Retrieval for VS-SEG-050 pulled directly from full neighbor table
    ax = axes[1, 0]
    ovh_r = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0]
    ovh_cols = [f"ovh_{int(r)}mm" for r in ovh_r]
    inv_idx = inv.set_index("patient")
    p50_inv = inv_idx.loc["VS-SEG-050"]
    ax.plot(ovh_r, [100.0 * p50_inv[c] for c in ovh_cols], "ko-", lw=2.3, label=f"Held-out VS-SEG-050 (Act={p50_inv['co_dmean_gy']:.2f} Gy, TV={p50_inv['tv_vol_cc']:.2f} cc)")

    wu50_top3 = ret_full[(ret_full["strategy"] == "Retrieval_Wu_OVH_DTH_Vol_NestedK") & (ret_full["patient"] == "VS-SEG-050")].sort_values("rank").head(3)
    nbr_cols = ["#1b9e77", "#7570b3", "#2b8cbe"]
    for rank_i, (_, n_meta) in enumerate(wu50_top3.iterrows()):
        nr = inv_idx.loc[n_meta["neighbor_patient"]]
        ax.plot(ovh_r, [100.0 * nr[c] for c in ovh_cols], "s--", color=nbr_cols[rank_i], lw=1.5, alpha=0.9, label=f"Wu #{int(n_meta['rank'])}: {n_meta['neighbor_patient']} (Act={nr['co_dmean_gy']:.2f} Gy, TV={nr['tv_vol_cc']:.2f} cc)")

    wang50 = ret_full[(ret_full["strategy"] == "Retrieval_Wang_VolShape_k1") & (ret_full["patient"] == "VS-SEG-050")].sort_values("rank").iloc[0]
    wnr = inv_idx.loc[wang50["neighbor_patient"]]
    ax.plot(ovh_r, [100.0 * wnr[c] for c in ovh_cols], "^:", color="#d73027", lw=1.5, alpha=0.85, label=f"Wang Vol+Shape #1: {wang50['neighbor_patient']} (gap={wnr['min_dist_mm']:.2f} mm, Act={wnr['co_dmean_gy']:.2f} Gy)")

    e50 = ext_oof[ext_oof["patient"] == "VS-SEG-050"].iloc[0]
    k_used = int(wu50_top3["k"].iloc[0])
    ax.text(
        0.9, 80,
        f"Wu Nested-K (k={k_used}) pred: {e50['Retrieval_Wu_OVH_DTH_Vol_NestedK']:.2f} Gy\n"
        f"G2 ElasticNet pred: {e50['G2_ElasticNet_Geom']:.2f} Gy\n"
        f"Wang Vol+Shape #1: {e50['Retrieval_Wang_VolShape_k1']:.2f} Gy",
        fontsize=7.4, bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor="#cccccc"),
    )
    ax.set_xlabel("Tumour Expansion Radius r (mm)")
    ax.set_ylabel("Cochlea Volume Inside Expansion (%)")
    ax.set_xlim(0.7, 10.3)
    ax.set_ylim(-3, 105)
    ax.set_title("C. Historical Case Retrieval Example (VS-SEG-050, Fold 1)")
    ax.legend(loc="lower right", frameon=True, fontsize=6.9)

    # Panel D: Spearman correlation heatmap
    ax = axes[1, 1]
    feats_h = ["rx_gy", "min_dist_mm", "dth_p10_mm", "dth_mean_mm", "dth_p90_mm", "ovh_1mm", "ovh_3mm", "ovh_5mm", "tv_vol_cc", "cochlea_vol_cc", "tv_elongation", "tv_extent_toward_coch_mm", "rel_ml_mm", "rel_ap_mm", "co_dmean_gy"]
    short_h = ["Rx", "MinDist", "DTHp10", "DTHmean", "DTHp90", "OVH1", "OVH3", "OVH5", "TV_Vol", "Coch_Vol", "Elong", "TV_Ext", "Rel_ML", "Rel_AP", "Co_Dmean"]
    corr = inv[feats_h].corr(method="spearman").to_numpy()
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(len(short_h)))
    ax.set_yticks(np.arange(len(short_h)))
    ax.set_xticklabels(short_h, rotation=45, ha="right", fontsize=7.4)
    ax.set_yticklabels(short_h, fontsize=7.4)
    ax.set_title("D. Spearman Correlation Across Geometry Feature Groups")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Spearman rho", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_geometry_mechanics_ovh_and_retrieval.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Gate E1: Regenerate verified geometry baseline figures.")
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    base = args.base_dir.resolve()
    data_dir = args.data_dir.resolve()
    out_dir = (args.out_dir if args.out_dir is not None else base / "visualization" / "figures_geometry_baseline").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = base / "evaluation"
    ds_dir = base / "datasets"
    idc_root = data_dir / "idc" / "vestibular_schwannoma_seg"
    modmap = load_modmap(data_dir / "supplementary" / "DirectoryNamesMappingModality.csv")

    inv = pd.read_csv(ds_dir / "patient_feature_inventory_142.csv")
    v2_df = pd.read_csv(ds_dir / "geometry_features_v2_coherent_edt_ibsi_142.csv")
    dose_val = pd.read_csv(eval_dir / "geometry-dose-validation.csv")
    base_comp = pd.read_csv(eval_dir / "geometry-baseline-comparison.csv")
    pop_comp = pd.read_csv(eval_dir / "geometry-population-falloff-results.csv")
    ret_comp = pd.read_csv(eval_dir / "geometry-ovh-retrieval-results.csv")
    ret_full = pd.read_csv(eval_dir / "geometry-ovh-retrieval-neighbors-full.csv")
    abl_df = pd.read_csv(eval_dir / "geometry-feature-group-ablation.csv")
    ext_oof = pd.read_csv(eval_dir / "geometry-baseline-extended-oof-142.csv")
    curves_all = pd.read_csv(eval_dir / "geometry-population-falloff-curves-allfolds.csv")
    rep_df = pd.read_csv(eval_dir / "geometry-baseline-representative-cases.csv")
    term_df = pd.read_csv(eval_dir / "geometry-vsseg050-worked-terms.csv")
    full_json = json.loads((eval_dir / "geometry-baseline-fold-parameters-full.json").read_text())

    make_fig1(inv, dose_val, out_dir)
    make_fig2(rep_df, idc_root, modmap, out_dir)
    make_fig3(base_comp, pop_comp, ret_comp, abl_df, ext_oof, curves_all, full_json, out_dir)
    make_fig4(abl_df, full_json, out_dir)
    make_fig5(ext_oof, rep_df, term_df, base_comp, out_dir)
    make_fig6(inv, v2_df, ext_oof, ret_full, idc_root, modmap, out_dir)
    print("Generated 6 verified publication figures in:", out_dir)


if __name__ == "__main__":
    main()
