"""Model-comparison figure for the LaTeX report (reports/figures/model_mae.png). Numbers are the v2 out-of-fold MAEs
recorded in experiment_notes (2026-12-18 to 2026-12-21) and in Lichun's report; derived Lichun values are marked.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
GRAY, ORANGE, BLUE = "#878787", "#f47230", "#257de0"
rows = [  # name, MAE (Gy), group
    ("GCAG: points + 19 geo", 0.572, "o"), ("PointNet: points + 19 geo", 0.573, "o"),
    ("PointNet + T2 MRI", 0.588, "o"), ("PointNet++: points + 19 geo", 0.596, "o"), ("U-Net, full dose map", 0.599, "o"), ("U-Net, cochlea average only", 0.602, "o"),
    ("GCAG improved (summary + point doses)", 0.604, "o"),
    ("Lichun: median regression", 0.615, "l"), ("Lichun: Gaussian process, recalibrated", 0.616, "l"),
    ("Lichun: Elastic Net + physics prior*", 0.622, "l"),
    ("Gaussian process (19 geo)", 0.624, "b"), ("Elastic Net, normalized (19 geo)", 0.626, "b"), ("Elastic Net (19 geo)", 0.633, "b"),
    ("Lichun: Gaussian process + physics prior*", 0.634, "l"), ("Lichun: best of sweep (nested)", 0.650, "l"),
    ("Network: 19 geo only, no points", 0.670, "o"), ("GCAG: points only", 0.696, "o"), ("Blur guess (physics prior)", 0.703, "o"),
    ("PointNet: points only", 0.706, "o"), ("Analytic dose falloff", 0.732, "b"), ("OVH model (Wang)", 0.753, "b"),
    ("Median guess", 0.758, "b"), ("Distance + Rx (linear)", 0.794, "b")]
col = {"o": BLUE, "l": ORANGE, "b": GRAY}
fig, ax = plt.subplots(figsize=(8, 7.2), constrained_layout=True)
ys = range(len(rows))[::-1]
ax.barh(list(ys), [r[1] - 0.4 for r in rows], left=0.4, color=[col[r[2]] for r in rows], height=0.7)
for yv, r in zip(ys, rows):
    ax.text(r[1] + 0.004, yv, f"{r[1]:.3f}", va="center", fontsize=8, color="#444444")
ax.set_yticks(list(ys)); ax.set_yticklabels([r[0] for r in rows], fontsize=9)
ax.axvline(0.5, color="#666666", lw=1.2, ls=(0, (6, 4)))
ax.text(0.503, len(rows) - 0.4, "realistic floor (Q1) about 0.5", fontsize=8, color="#666666")
ax.set_xlim(0.4, 0.84)
ax.set_xlabel("MAE (Gy), out-of-fold, 142 patients; axis starts at 0.4")
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=BLUE, label="This work"), Patch(color=ORANGE, label="Lichun (teammate)"),
                   Patch(color=GRAY, label="Geometry baselines (Jordhie)")], frameon=False, loc="upper center", bbox_to_anchor=(0.35, -0.08), ncol=3, fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="x", color="#e7e7e7"); ax.set_axisbelow(True)
fig.savefig(OUT / "model_mae.png", dpi=170)
print("saved", OUT / "model_mae.png")
