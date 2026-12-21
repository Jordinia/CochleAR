"""Real vs predicted dose around the cochlea (Q5, job 101). Patients picked by a fixed rule (not by looking).

Run from anywhere: python experiments/07_q5_dense_unet/q5_dose_map_figure.py (needs numpy, scipy, pandas, matplotlib).
Reads q5_feasibility_t1/q5_cubes_142.npz and q5_dense_unet/{q5_unet_maps.npz, q5_unet_oof.csv};
writes q5_dense_unet/q5_dose_map_examples.png.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]   # cochlear-dose/ folder (this file lives in experiments/07_q5_dense_unet/)
sys.path.insert(0, str(Path(__file__).resolve().parent))   # q5_dense_unet_check.py sits next to this file
import q5_dense_unet_check as q  # noqa: E402

df = pd.read_csv(ROOT.parent / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")
df = df.sort_values("patient").reset_index(drop=True)
rx = df.rx_gy.to_numpy(float)
z = np.load(ROOT / "experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_cubes_142.npz", allow_pickle=True)
X, T, W, ring, fl = q.build_arrays(z, rx)
m = np.load(ROOT / "experiments/07_q5_dense_unet/results/q5_unet_maps.npz", allow_pickle=True)
assert (m["flipped"] == fl).all()
o = pd.read_csv(ROOT / "experiments/07_q5_dense_unet/results/q5_unet_oof.csv").set_index("patient").loc[df.patient].reset_index()

# fixed selection rule
y = o.co_dmean_gy.to_numpy()
err = np.abs(o.pred_dense_ens.to_numpy() - y)
d = o.min_dist_mm.to_numpy()
near, far = d < np.quantile(d, 1 / 3), d >= np.quantile(d, 2 / 3)


def median_case(mask):
    idx = np.where(mask)[0]
    return idx[np.argsort(err[idx])[len(idx) // 2]]


picks = [("Near the cochlea, typical error", median_case(near)),
         ("Far from the cochlea, typical error", median_case(far)),
         ("High dose (> 4 Gy), typical error", median_case(y > 4)),
         ("Largest error of all 142", int(np.argmax(err)))]

cols = ["Real plan", "U-Net, full dose map", "U-Net, cochlea average only", "Blur guess", "Full map minus real"]
fig, axes = plt.subplots(len(picks), 5, figsize=(16, 3.4 * len(picks)), constrained_layout=True)
HALF = 16  # mm either side of the cochlea
for r, (label, i) in enumerate(picks):
    co = X[i, 1].astype(np.float32)
    tv = X[i, 0].astype(np.float32)
    zz, yy, xx = (np.arange(64) for _ in range(3))
    cz = int(round((co.sum((1, 2)) * zz).sum() / co.sum()))
    cy = int(round((co.sum((0, 2)) * yy).sum() / co.sum()))
    cx = int(round((co.sum((0, 1)) * xx).sum() / co.sum()))
    y0, y1 = max(cy - HALF, 0), min(cy + HALF, 64)
    x0, x1 = max(cx - HALF, 0), min(cx + HALF, 64)
    sl = (cz, slice(y0, y1), slice(x0, x1))
    real = T[i].astype(np.float32)[sl] * rx[i]
    maps = [real, m["map_dense"][i].astype(np.float32)[sl] * rx[i], m["map_scalar"][i].astype(np.float32)[sl] * rx[i],
            X[i, 4].astype(np.float32)[sl] * rx[i]]
    vmax = float(np.percentile(real, 99))
    tin = tv[sl] >= 0.5
    if tin.any():
        print(f"  check {o.patient[i]}: real dose inside tumour (slice) median {np.median(real[tin]):.1f} Gy vs outside {np.median(real[~tin]):.1f} Gy")
    preds = [y[i], o.pred_dense_ens[i], o.pred_scalar_ens[i], o.pred_prior4[i]]
    for c in range(5):
        ax = axes[r, c]
        ext = (x0 - cx - 0.5, x1 - cx - 0.5, y1 - cy - 0.5, y0 - cy - 0.5)   # pixel edges, row 0 at top
        gx, gy = np.arange(x0, x1) - cx, np.arange(y0, y1) - cy              # pixel centres for the outlines
        if c < 4:
            im = ax.imshow(maps[c], cmap="viridis", vmin=0, vmax=vmax, extent=ext)
            col_tv, col_co = "white", "#ff7f0e"
            ax.set_title(f"{cols[c]}\ncochlea avg {preds[c]:.2f} Gy", fontsize=9)
        else:
            diff = maps[1] - maps[0]
            imd = ax.imshow(diff, cmap="RdBu_r", vmin=-3, vmax=3, extent=ext)
            col_tv, col_co = "black", "#2ca02c"
            ax.set_title(f"{cols[c]}\n(red = too high, blue = too low)", fontsize=9)
        ax.contour(gx, gy, tv[sl], levels=[0.5], colors=col_tv, linewidths=1.0)
        ax.contour(gx, gy, co[sl], levels=[0.5], colors=col_co, linewidths=1.4)
        ax.set_xticks([-15, 0, 15]); ax.set_yticks([-15, 0, 15]); ax.tick_params(labelsize=7)
        if c == 0:
            ax.set_ylabel(f"{o.patient[i]}\n{label}\ngap to cochlea {d[i]:.1f} mm, Rx {rx[i]:g} Gy", fontsize=9)
    fig.colorbar(im, ax=axes[r, :4].tolist(), shrink=0.85, label="dose (Gy)")
    fig.colorbar(imd, ax=axes[r, 4], shrink=0.85, label="Gy")
fig.suptitle("Dose around the cochlea: real plan vs predictions (job 101, test-fold predictions, 5-seed average)\n"
             "One flat slice through the cochlea, 32 x 32 mm, mm from the cochlea centre. Orange/green = cochlea, white/black = tumour. "
             "Cubes mirrored so the cochlea is on the right of the tumour.", fontsize=10)
out = ROOT / "experiments/07_q5_dense_unet/results/q5_dose_map_examples.png"
fig.savefig(out, dpi=130)
print("saved", out)
for label, i in picks:
    print(f"{label}: {o.patient[i]} | real {y[i]:.2f} | full map {o.pred_dense_ens[i]:.2f} | avg only {o.pred_scalar_ens[i]:.2f} | blur {o.pred_prior4[i]:.2f} | gap {d[i]:.2f} mm")
