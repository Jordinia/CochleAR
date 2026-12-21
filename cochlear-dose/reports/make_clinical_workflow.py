"""Clinical workflow figure for the report: where CochleAR sits in Gamma Knife planning.
Writes reports/figures/clinical_workflow.png.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
INK, INK2 = "#1a1a1a", "#666666"
CLIN, MODEL, OUTC = "#efefef", "#e6f1fb", "#faeeda"
EDGE_C, EDGE_M, EDGE_O = "#9a9a9a", "#257de0", "#ba7517"

fig, ax = plt.subplots(figsize=(13.5, 5.6))
ax.set_xlim(0, 13.2); ax.set_ylim(-0.2, 5.3); ax.axis("off")


def box(x, y, w, h, title, sub, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center", fontsize=10.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + (h - 0.45) / 2, sub, ha="center", va="center", fontsize=8.6, color=INK, linespacing=1.15)


def arrow(x1, y1, x2, y2, txt=None):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.3))
    if txt:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.17, txt, ha="center", fontsize=8, color=INK2)


# clinical steps (top row)
box(0.2, 3.6, 2.4, 1.5, "1. MRI + outlines", "tumour and cochlea\ndrawn as usual", CLIN, EDGE_C)
box(5.3, 3.6, 2.4, 1.5, "3. Planning", "planner places shots\nin GammaPlan", CLIN, EDGE_C)
box(10.4, 3.6, 2.4, 1.5, "5. Review", "physicist or clinician:\naccept, or replan", CLIN, EDGE_C)
arrow(2.6, 4.35, 5.3, 4.35)
arrow(7.7, 4.35, 10.4, 4.35)
ax.text(9.05, 4.5, "planned cochlear dose", ha="center", fontsize=8, color=INK2)
# model steps (bottom row)
box(2.9, 0.35, 3.0, 2.3, "2. Before planning",
    "CochleAR: expected cochlear dose,\n80% upper range, P(above 4 Gy)\n(advisory only)", MODEL, EDGE_M)
box(8.0, 0.35, 3.0, 2.3, "4. Plan check",
    "CochleAR: planned dose above\nthe patient's upper range?\nflag + dose-map view\n(about 1 in 5 plans)", MODEL, EDGE_M)
arrow(1.4, 3.6, 3.9, 2.65)
ax.text(2.75, 3.25, "outlines + Rx", ha="left", fontsize=8, color=INK2)
arrow(5.9, 1.9, 6.2, 3.6)
ax.text(6.15, 2.6, "heads-up", ha="left", fontsize=8, color=INK2)
arrow(6.5, 3.6, 9.0, 2.65)
ax.text(7.85, 3.25, "finished plan", ha="left", fontsize=8, color=INK2)
arrow(11.0, 1.9, 11.4, 3.6)
ax.text(11.35, 2.6, "flag", ha="left", fontsize=8, color=INK2)
ax.text(8.0, 0.2, "A flag means 'higher than usual for this anatomy', not 'a bad plan'. The reviewer decides.",
        fontsize=8.3, color=EDGE_O, style="italic", va="top")
ax.add_patch(FancyBboxPatch((0.2, 0.35), 2.4, 2.3, boxstyle="round,pad=0.02,rounding_size=0.12", fc=OUTC, ec=EDGE_O, lw=1.2))
ax.text(1.4, 2.32, "Not validated yet", ha="center", fontsize=9.5, weight="bold", color=INK)
ax.text(1.4, 1.35, "external cohort,\nclinician review of\nflagged plans,\nlocal recalibration", ha="center", va="center",
        fontsize=8.4, color=INK, linespacing=1.15)
fig.savefig(OUT / "clinical_workflow.png", dpi=170, bbox_inches="tight")
print("saved", OUT / "clinical_workflow.png")
