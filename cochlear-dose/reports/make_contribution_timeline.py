"""Contribution timeline: Bobby (from experiment_notes/) and Lichun (from his 19 Dec sync and 20 Dec report),
on Jordhie's shared foundation. Writes reports/figures/contrib_timeline.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
BOBBY, LICHUN, JORDHIE, INK, INK2 = "#257de0", "#f47230", "#878787", "#1a1a1a", "#666666"
HELP, NULL, WORSE, DIAG = "#0aac23", "#9a9a9a", "#dc3c3d", "#6a4ce2"

cols = ["Dec 13", "Dec 18", "Dec 19", "Dec 20", "Dec 21"]
widths = [1.45, 1.5, 1.45, 2.35, 1.45]
lanes = {
    "Bobby": (BOBBY, {
        0: [(DIAG, "Planners don't spare the\ncochlea: tumour shape does")],
        1: [(DIAG, "Baseline review,\nquestion list Q1 to Q10")],
        2: [(DIAG, "Q1 floor about 0.5 Gy"), (DIAG, "Q3 error: near cochlea,\nhigh dose too low"),
            (NULL, "Aperture fluid (4 tests)")],
        3: [(NULL, "Hand-made shape features"), (HELP, "PointNet 0.573: beats geometry"),
            (NULL, "GCAG ties PointNet (0.572)"), (NULL, "MRI at points, gap, tumour"),
            (DIAG, "Clinical checks, rule-out"), (HELP, "U-Net dose map (ties on number)"),
            (WORSE, "GCAG 'improvements' hurt"), (NULL, "Our models in Lichun's warning"),
            (DIAG, "Error sources, ablations")],
        4: [(DIAG, "Near-cochlea floor"), (DIAG, "Q2: 0.06 Gy detectable"),
            (DIAG, "Plan check: 1 in 5 flagged"), (DIAG, "Full report")],
    }),
    "Lichun": (LICHUN, {
        2: [(DIAG, "Plan agreed (sync):\nfirst-guess dose, water/void,\nT1-T2 features")],
        3: [(NULL, "Physics prior (shot packing)"), (WORSE, "MRI tissue maps"),
            (NULL, "Sphericity; age, sex, protocol"), (NULL, "Recalibration, quantile reg."),
            (HELP, "Conformal 4 Gy warning:\n23/26 caught, 32% flagged"),
            (HELP, "Features rebuilt from DICOM;\nsaved end-to-end model")],
    }),
    "Jordhie": (JORDHIE, {
        1: [(HELP, "v2 geometry features (19 geo),\nfolds, baselines (GP 0.624)")],
    }),
}
lane_h = {"Bobby": 5.4, "Lichun": 3.7, "Jordhie": 1.7}
x_edges = [0]
for w in widths:
    x_edges.append(x_edges[-1] + w)
total_h = sum(lane_h.values())
fig, ax = plt.subplots(figsize=(17, 10))
ax.set_xlim(-0.95, x_edges[-1]); ax.set_ylim(total_h + 0.2, -0.55); ax.axis("off")
for k, c in enumerate(cols):
    xm = (x_edges[k] + x_edges[k + 1]) / 2
    ax.text(xm, -0.3, c, ha="center", va="center", fontsize=12, weight="bold", color=INK)
    if k:
        ax.plot([x_edges[k]] * 2, [-0.1, total_h], color="#e2e2e2", lw=1, zorder=0)
y0 = 0
for name, (colr, cells) in lanes.items():
    h = lane_h[name]
    ax.add_patch(FancyBboxPatch((-0.9, y0 + 0.05), 0.8, h - 0.1, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=colr, ec="none"))
    ax.text(-0.5, y0 + h / 2, name, ha="center", va="center", fontsize=12, weight="bold", color="white", rotation=90)
    ax.plot([-0.1, x_edges[-1]], [y0 + h] * 2, color="#cfcfcf", lw=1)
    for k, items in cells.items():
        y = y0 + 0.35
        for oc, txt in items:
            nl = txt.count("\n") + 1
            ax.scatter([x_edges[k] + 0.09], [y + 0.12 * (nl - 1)], s=70, color=oc, edgecolors="white", linewidths=0.8, zorder=3)
            ax.text(x_edges[k] + 0.19, y + 0.12 * (nl - 1), txt, va="center", fontsize=8.6, color=INK, linespacing=1.05)
            y += 0.3 + 0.25 * nl
    y0 += h
handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=10, label=t)
           for c, t in ((HELP, "helped / working tool"), (NULL, "no effect"), (WORSE, "made it worse"),
                        (DIAG, "answer / diagnosis / plan"))]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.005), ncol=4, frameon=False, fontsize=10)
ax.text(x_edges[-1], total_h + 0.15, "Lichun's Dec 20 items come from his report (individual dates not stated).",
        ha="right", va="top", fontsize=8.5, color=INK2, style="italic")
fig.savefig(OUT / "contrib_timeline.png", dpi=160, bbox_inches="tight")
print("saved", OUT / "contrib_timeline.png")
