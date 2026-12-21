#!/usr/bin/env python3
"""Figures for the Q1/Q3 check. Reads the outputs of q1_q3_check.py only.

usage: python q1_q3_figures.py --res experiments/02_noise_floor_and_error/results
writes <res>/figures/*.png
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # categorical slots 1-3
REF = "G2b_ElasticNet_NormRx"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def ref_line(ax, x, label, color, vertical=True):
    if vertical:
        ax.axvline(x, color=color, lw=1.5, ls="--", zorder=1)
        ax.text(x, 1.01, f"{label}\n{x:.3f} Gy", color=TEXT, ha="center", va="bottom",
                fontsize=8.5, transform=ax.get_xaxis_transform())
    else:
        ax.axhline(x, color=color, lw=1.5, ls="--", zorder=1)


def fig_q1_floor(s, q1a, out):
    g2b = s["v2_regeneration_check"][REF]["mae_regenerated"]
    b0 = s["v2_regeneration_check"]["B0_Median"]["mae_regenerated"]
    pick = lambda m: q1a[(q1a.measure == m) & (q1a.group == "all") & ~q1a.excl_audit_flagged].floor_mae_est_gy.iloc[0]
    rows = [
        ("Label noise: T1 vs T2 contour", pick("diff_t2_minus_t1"), None),
        ("Label noise: 0.25 mm subvoxel vs stored", pick("diff_subvoxel_minus_stored"), None),
        ("Geometry twins: 4 compact features", s["q1b_compact"]["floor_mae_est_gy"], s["q1b_compact"]["floor_mae_ci95_gy"]),
        ("Geometry twins: 18 G2b features", s["q1b_F_GEOM_noRx"]["floor_mae_est_gy"], s["q1b_F_GEOM_noRx"]["floor_mae_ci95_gy"]),
    ][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    for i, (lab, v, ci) in enumerate(rows):
        if ci:
            ax.plot(ci, [i, i], color=TEXT, lw=2, solid_capstyle="round")
        ax.scatter(v, i, s=70, color=TEXT, edgecolor="white", linewidth=2, zorder=3)
        txt = f"{v:.3f}" + (f"  (95% CI {ci[0]:.2f} to {ci[1]:.2f})" if ci else "")
        ax.text(v, i + 0.22, txt, ha="center", va="bottom", fontsize=8.5, color=TEXT2)
    ref_line(ax, g2b, "G2b v2", BLUE)
    ref_line(ax, b0, "B0 median", TEXT2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("Estimated floor MAE (Gy): the lowest MAE these sources of noise allow")
    ax.grid(axis="y", visible=False)
    ax.set_title("Q1  How low can MAE go? (v2, n = 142)", loc="left", fontweight="bold", pad=28)
    fig.savefig(out / "q1_noise_floor.png")
    plt.close(fig)


def fig_q1_twins(bins, s, out):
    g2b = s["v2_regeneration_check"][REF]["mae_regenerated"]
    labels = ["0-1%", "1-2%", "2-5%", "5-10%", "10-25%", "25-50%", "50-100%"]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    x = np.arange(len(labels))
    for key, name, c in [("compact", "4 compact features", BLUE), ("F_GEOM_noRx", "18 G2b features", ORANGE)]:
        b = bins[bins.features == key]
        y = b.mean_abs_dose_diff_gy.to_numpy() / np.sqrt(2)
        ax.plot(x, y, color=c, lw=2, marker="o", ms=7, mec="white", mew=2, zorder=3)
        ax.text(x[-1] + 0.12, y[-1], name, color=TEXT, va="center", fontsize=9)
    ax.axhline(g2b, color=TEXT2, lw=1.5, ls="--")
    ax.text(x[-1] + 0.12, g2b + 0.015, f"G2b v2 MAE {g2b:.3f} Gy", color=TEXT, fontsize=8.5, va="bottom")
    n = bins[bins.features == "compact"].n_pairs.to_numpy()
    ax.set_xticks(x, [f"{l}\n{k}" for l, k in zip(labels, n)], fontsize=8.5)
    ax.set_xlim(-0.4, len(labels) + 1.4)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Patient pairs sorted by geometry distance, closest first (bin, number of pairs)")
    ax.set_ylabel("Mean |dose difference| / √2 (Gy)")
    ax.set_title("Q1b  Patients with similar geometry still differ in cochlea dose", loc="left", fontweight="bold")
    fig.savefig(out / "q1b_geometry_twins.png")
    plt.close(fig)


def fig_q3_subgroups(q3, out):
    names = {"dist_tertile": "Tumour-cochlea distance", "label_4gy": "Cochlea dose label", "rx": "Prescription",
             "t2_family": "T2 sequence", "tv_vol_tertile": "Tumour volume"}
    pretty = {"near": "near (<1.83 mm)", "mid": "mid", "far": "far (>3.02 mm)", "gt4": ">4 Gy", "le4": "≤4 Gy",
              "small": "small (<0.71 cc)", "medium": "medium", "large": "large (>2.38 cc)"}
    order = {"dist_tertile": ["near", "mid", "far"], "label_4gy": ["gt4", "le4"], "rx": ["13Gy", "12Gy"],
             "t2_family": ["CISS", "TSE"], "tv_vol_tertile": ["small", "medium", "large"]}
    g = q3[q3.model == REF].set_index(["grouping", "group"])
    overall = g.loc[("all", "all"), "mae_gy"]
    rows, ylab, y, ypos, heads = [], [], 0, [], []
    for gcol, groups in order.items():
        heads.append((y, names[gcol]))
        y += 1
        for grp in groups:
            rows.append(g.loc[(gcol, grp)])
            ylab.append(pretty.get(grp, grp))
            ypos.append(y)
            y += 1
        y += 0.4
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    for r, yy in zip(rows, ypos):
        ax.plot([r.mae_ci95_lo, r.mae_ci95_hi], [yy, yy], color=BLUE, lw=2, solid_capstyle="round")
        ax.scatter(r.mae_gy, yy, s=60, color=BLUE, edgecolor="white", linewidth=2, zorder=3)
        ax.text(1.62, yy, f"n={r.n:<3d}  {r.mae_gy:.2f} Gy   bias {r.bias_gy:+.2f}   {r.share_of_model_total_error:.0%} of error",
                va="center", fontsize=8, color=TEXT2, family="monospace")
    for yy, h in heads:
        ax.text(0.0, yy, h, fontweight="bold", va="center", fontsize=9.5)
    ax.axvline(overall, color=TEXT2, lw=1.5, ls="--")
    ax.text(overall, 1.0, f"all 142: {overall:.3f} Gy", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5)
    ax.set_yticks(ypos, ylab)
    ax.set_ylim(y - 0.2, -0.8)
    ax.set_xlim(0, 1.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("G2b v2 MAE (Gy), dot = mean, line = 95% bootstrap CI")
    ax.set_title("Q3  Where G2b's error lives (v2, n = 142)", loc="left", fontweight="bold", pad=18)
    fig.savefig(out / "q3_subgroup_mae.png")
    plt.close(fig)


def fig_q3_scatter(oof, out):
    y, p, d = oof.co_dmean_gy.to_numpy(), oof[f"pred_{REF}"].to_numpy(), oof.min_dist_mm.to_numpy()
    t1, t2 = np.quantile(d, [1 / 3, 2 / 3])
    grp = np.where(d < t1, "near", np.where(d <= t2, "mid", "far"))
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    lim = 7.5
    ax.plot([0, lim], [0, lim], color=TEXT2, lw=1, zorder=1)
    ax.axvline(4, color="#b3b3b3", lw=1.2, ls="--", zorder=1)
    ax.axhline(4, color="#b3b3b3", lw=1.2, ls="--", zorder=1)
    ax.text(0.1, 4.08, "4 Gy", ha="left", fontsize=8, color=TEXT2)
    for name, c in [("near", ORANGE), ("mid", AQUA), ("far", BLUE)]:
        m = grp == name
        ax.scatter(y[m], p[m], s=40, color=c, edgecolor="white", linewidth=1.5, zorder=3,
                   label=f"{name} ({m.sum()})")
    hi = y > 4
    caught = int((p[hi] > 4).sum())
    false_flag = int((p[~hi] > 4).sum())
    ax.text(4.1, 0.3, f"label >4 Gy: {hi.sum()} patients\npredicted >4 Gy: {caught} of them\n"
            f"false flags (label ≤4): {false_flag}", fontsize=8.5, color=TEXT)
    ax.text(lim - 0.1, lim - 0.35, "perfect prediction", ha="right", fontsize=8, color=TEXT2, rotation=45,
            rotation_mode="anchor", va="bottom")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("Actual cochlea mean dose (Gy)")
    ax.set_ylabel("G2b v2 prediction (Gy)")
    ax.legend(title="distance tertile", frameon=False, loc="upper left", fontsize=8.5, title_fontsize=8.5)
    ax.set_title("Q3  G2b squeezes predictions toward the middle", loc="left", fontweight="bold")
    fig.savefig(out / "q3_pred_vs_actual.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=Path, required=True, help="output folder of q1_q3_check.py")
    args = ap.parse_args()
    out = args.res / "figures"
    out.mkdir(exist_ok=True)
    s = json.loads((args.res / "summary.json").read_text())
    fig_q1_floor(s, pd.read_csv(args.res / "q1a_label_noise.csv"), out)
    fig_q1_twins(pd.read_csv(args.res / "q1b_twin_bins.csv"), s, out)
    fig_q3_subgroups(pd.read_csv(args.res / "q3_subgroups.csv"), out)
    fig_q3_scatter(pd.read_csv(args.res / "v2_oof_core_ladder_142.csv"), out)
    print(f"wrote {sorted(p.name for p in out.glob('*.png'))} to {out}")


if __name__ == "__main__":
    main()
