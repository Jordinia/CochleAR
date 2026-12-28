"""Figures for the 2026-12-20 23:35 log entry: GCAG error per patient, and what GCAG / PointNet lose per part.

Run from anywhere: python main_method/error_ablation_figures.py (numpy, pandas, matplotlib, scipy).
Writes main_method/results/gcag_ablation_job108/gcag_error_scatter.png and gcag_inside_ablation.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SC = ROOT  # cochlear-dose/ folder (this was ROOT / "server_checks")
sys.path.insert(0, str(SC))
from cochlear_dose.stats import paired_bootstrap_ci  # noqa: E402

BLUE, ORANGE, AQUA, INK2 = "#257de0", "#f47230", "#00b894", "#666666"
g = pd.read_csv(ROOT.parent / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")
g = g.sort_values("patient").reset_index(drop=True)
y, d = g.co_dmean_gy.to_numpy(), g.min_dist_mm.to_numpy()
t1, t2 = np.quantile(d, [1 / 3, 2 / 3])
groups = {"All": np.ones(len(y), bool), "Near": d < t1, "Above 4 Gy": y > 4}


def col(f, c):
    t = pd.read_csv(f).set_index("patient").loc[g.patient]
    assert np.allclose(t.co_dmean_gy, y)
    return t[c].to_numpy(float)


inside = SC / "main_method/results/gcag_ablation_job108/gcag_v2_oof.csv"
j93 = SC / "main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv"
gcag = col(inside, "pred_gcag_rerun_ens")

# 1. GCAG error per patient vs planned dose
fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
for key, m, c, mk, lab in (("n", d < t1, BLUE, "o", f"Near (under {t1:.2f} mm)"), ("m", (d >= t1) & (d < t2), ORANGE, "^", "Middle"),
                           ("f", d >= t2, AQUA, "s", f"Far ({t2:.2f} mm or more)")):
    ax.scatter(y[m], gcag[m] - y[m], s=36, c=c, marker=mk, edgecolors="white", linewidths=0.8, label=f"{lab}, {m.sum()}")
ax.axhline(0, color=INK2, lw=1.2, ls=(0, (6, 4)))
ax.axvline(4, color=INK2, lw=1.2, ls=(0, (6, 4)))
ax.text(4.08, 1.95, "4 Gy", color=INK2, fontsize=9)
ax.text(1.05, 1.95, "too high", color=INK2, fontsize=9)
ax.text(1.05, -2.9, "too low", color=INK2, fontsize=9)
ax.set_xlim(1, 7.2); ax.set_ylim(-3, 2.2)
ax.set_xlabel("Planned cochlear dose (Gy)"); ax.set_ylabel("GCAG error, predicted - planned (Gy)")
ax.set_title("GCAG: points + 19 geo, error per patient (job 105/108, 142 patients)", loc="left", fontsize=11)
ax.grid(color="#e7e7e7", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="upper right")
out1 = SC / "main_method/results/gcag_ablation_job108/gcag_error_scatter.png"
fig.savefig(out1, dpi=150); plt.close(fig)

# 2. what each part is worth: difference vs its own full model, with 95% bootstrap ranges
pn = col(j93, "pred_B_rerun_ens")
rows = [("GCAG without geometric bias", col(inside, "pred_gcag_no_edge_bias_ens"), gcag),
        ("GCAG distance-only edges", col(inside, "pred_gcag_distance_only_ens"), gcag),
        ("GCAG without 19 geo", col(inside, "pred_gcag_no_geo_ens"), gcag),
        ("GCAG without surface points\n(19 geo only network)", col(j93, "pred_C0_HeadOnly_ens"), gcag),
        ("PointNet without 19 geo", col(SC / "main_method/results/pointnet_l0_job92/pointnet_l0_oof_predictions.csv", "pred_A_Points_Rx_ens"), pn),
        ("PointNet without surface points\n(19 geo only network)", col(j93, "pred_C0_HeadOnly_ens"), pn)]
rng = np.random.default_rng(42)
fig, ax = plt.subplots(figsize=(8, 6.2), constrained_layout=True)
colors, marks = (BLUE, ORANGE, AQUA), ("o", "^", "s")
yt, yl = [], []
for i, (name, p, full) in enumerate(rows):
    base = i * 4
    for j, (gname, m) in enumerate(groups.items()):
        diff = np.abs(p[m] - y[m]) - np.abs(full[m] - y[m])
        mean, lo, hi = paired_bootstrap_ci(diff, 10000, rng)
        yy = base + j
        ax.plot([lo, hi], [yy, yy], color=colors[j], lw=2, solid_capstyle="round")
        ax.scatter([mean], [yy], color=colors[j], marker=marks[j], s=46, edgecolors="white", linewidths=0.8, zorder=3,
                   label=gname if i == 0 else None)
    yt.append(base + 1); yl.append(name)
ax.axvline(0, color=INK2, lw=1.2, ls=(0, (6, 4)))
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=9); ax.invert_yaxis()
ax.set_xlabel("How much worse than the full model (Gy), 95% range\nright of the dashed line = the part helps")
ax.set_title("What each part is worth (jobs 92, 93, 108; same 142 patients)", loc="left", fontsize=11)
ax.grid(axis="x", color="#e7e7e7", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="lower right")
out2 = SC / "main_method/results/gcag_ablation_job108/gcag_inside_ablation.png"
fig.savefig(out2, dpi=150); plt.close(fig)
print("saved", out1, out2)
