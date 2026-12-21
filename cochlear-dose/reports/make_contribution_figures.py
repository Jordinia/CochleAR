"""Figures for reports/contributions.tex: who did what (Bobby from experiment_notes/, Lichun from his 20 Dec report).

Writes reports/figures/contrib_pipeline.png (the timeline is in make_contribution_timeline.py).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
BOBBY, LICHUN, JORDHIE, INK, INK2 = "#257de0", "#f47230", "#878787", "#1a1a1a", "#666666"

# ---------------------------------------------------------------- 1. pipeline: who built each stage
stages = [
    ("1. Read anatomy", [
        (JORDHIE, "19 geometry features (v2 table)"),
        (LICHUN, "Re-implemented the 19 features\nfrom DICOM"),
        (BOBBY, "Surface point clouds, 1 mm dose cubes"),
        (BOBBY, "MRI sampling (points, gap);\nT1 label check")]),
    ("2. Predict expected dose", [
        (JORDHIE, "Geometry baselines\n(Gaussian process 0.624)"),
        (BOBBY, "PointNet / GCAG 0.57; full-map U-Net"),
        (LICHUN, "Feature sweep: physics prior, tissue,\nshape, patient fields (no gain)"),
        (LICHUN, "Recalibration, quantile regression")]),
    ("3. Compare and flag", [
        (LICHUN, "Conformal 4 Gy warning,\ndecision curves, saved final model"),
        (BOBBY, "Clinical checks\n(rule-out, calibration)"),
        (BOBBY, "Warning on our models;\nplan-check flags"),
        (BOBBY, "Error sources, ablations, Q2 power")]),
]
fig, ax = plt.subplots(figsize=(13.5, 4.8))
ax.set_xlim(0, 3); ax.set_ylim(0, 1); ax.axis("off")
for i, (title, items) in enumerate(stages):
    x0 = i + 0.04
    ax.add_patch(FancyBboxPatch((x0, 0.04), 0.92, 0.9, boxstyle="round,pad=0.005,rounding_size=0.03",
                                fc="#f7f7f7", ec="#c2c2c2", lw=0.8))
    ax.text(x0 + 0.46, 0.88, title, ha="center", va="center", fontsize=12, color=INK, weight="bold")
    for j, (c, txt) in enumerate(items):
        y = 0.72 - j * 0.18
        ax.add_patch(FancyBboxPatch((x0 + 0.04, y - 0.07), 0.84, 0.14, boxstyle="round,pad=0.004,rounding_size=0.02",
                                    fc="white", ec=c, lw=1.6))
        ax.add_patch(FancyBboxPatch((x0 + 0.04, y - 0.07), 0.025, 0.14, boxstyle="square,pad=0", fc=c, ec=c))
        ax.text(x0 + 0.09, y, txt, ha="left", va="center", fontsize=8.6, color=INK)
    if i < 2:
        ax.annotate("", xy=(i + 1.035, 0.5), xytext=(i + 0.965, 0.5),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
ax.legend(handles=[Patch(color=BOBBY, label="Bobby"), Patch(color=LICHUN, label="Lichun"),
                   Patch(color=JORDHIE, label="Jordhie (shared foundation)")],
          loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False, fontsize=10)
fig.savefig(OUT / "contrib_pipeline.png", dpi=170, bbox_inches="tight")
plt.close(fig)

print("saved", OUT / "contrib_pipeline.png")
