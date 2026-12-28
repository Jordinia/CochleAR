"""How much of the Near-cochlea error could be won back? (v2, saved predictions + job 99 dose maps, no training)

  - Overall MAE if PointNet's Near error fell to a given level.
  - Rough noise floor per group: each patient's closest geometry twin (standardised 18 geometry features without Rx,
    same Rx), |dose difference| / sqrt(2). Crude: "closest" twins still differ, so this overstates the floor.
  - Dose steepness at the cochlea (Gy per mm) from the real dose maps.
  - Label ambiguity (T2 vs T1 outline, job 98) by group.

Usage: python experiments/11_near_cochlea_floor/near_floor_check.py <out.txt>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import sobel
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]  # cochlear-dose/ folder
SC = ROOT  # cochlear-dose/ folder (this was ROOT / "server_checks")
sys.path.insert(0, str(ROOT.parent / "scripts"))
sys.path.insert(0, str(SC))
import reproduce_geometry_baselines as rgb  # noqa: E402
from cochlear_dose.baselines import F_GEOM  # noqa: E402


def main(out):
    L = []
    g = rgb.ensure_engineered_features(pd.read_csv(ROOT.parent / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv"))
    g = g.sort_values("patient").reset_index(drop=True)
    y, d, rx = g.co_dmean_gy.to_numpy(), g.min_dist_mm.to_numpy(), g.rx_gy.to_numpy()
    near, far = d < np.quantile(d, 1 / 3), d >= np.quantile(d, 2 / 3)
    mid = ~near & ~far
    o = pd.read_csv(SC / "main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv").set_index("patient").loc[g.patient]
    e = np.abs(o.pred_B_rerun_ens.to_numpy() - y)
    rest = e[~near].mean()
    L.append(f"PointNet: Near {e[near].mean():.3f}, rest {rest:.3f}, all {e.mean():.3f} Gy")
    for t in (0.8, 0.7, 0.6, 0.51):
        L.append(f"  if Near error fell to {t:.2f}: overall {(near.sum() * t + (~near).sum() * rest) / len(y):.3f}")

    F = [f for f in F_GEOM if f != "rx_gy"]
    X = g[F].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    tw = np.empty(len(y))
    for i in range(len(y)):
        cand = np.where((np.abs(rx - rx[i]) < 0.1) & (np.arange(len(y)) != i))[0]
        j = cand[np.argmin(((X[cand] - X[i]) ** 2).sum(1))]
        tw[i] = abs(y[i] - y[j])
    L.append(f"\nclosest geometry twin |dose difference| / sqrt(2): Near {tw[near].mean() / np.sqrt(2):.2f} | "
             f"middle {tw[mid].mean() / np.sqrt(2):.2f} | far {tw[far].mean() / np.sqrt(2):.2f} Gy")

    z = np.load(SC / "experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_cubes_142.npz", allow_pickle=True)
    grad = np.empty(len(y))
    for i in range(len(y)):
        D = z["dose"][i].astype(np.float32)
        co = z["co_frac"][i].astype(np.float32)
        gm = np.sqrt(sobel(D, 0) ** 2 + sobel(D, 1) ** 2 + sobel(D, 2) ** 2) / 32.0   # Gy per mm (3D Sobel scale)
        grad[i] = (gm * co).sum() / co.sum()
    L.append(f"dose steepness at the cochlea (Gy per mm): Near median {np.median(grad[near]):.2f} | "
             f"middle {np.median(grad[mid]):.2f} | far {np.median(grad[far]):.2f}")
    L.append(f"  a 0.5 mm shift moves the cochlear dose by about {0.5 * np.median(grad[near]):.2f} Gy (Near) vs "
             f"{0.5 * np.median(grad[far]):.2f} (far)")
    r, p = spearmanr(e[near], grad[near])
    L.append(f"  within Near, PointNet error vs steepness rho {r:+.2f} (p {p:.2g})")
    a98 = pd.read_csv(SC / "experiments/06_q5_dose_map_feasibility/results/t2_outlines_job98/q5_patient_audit.csv").set_index("patient").loc[g.patient]
    lg = np.abs(a98.cmean_cube.to_numpy() - y)
    L.append(f"label ambiguity |T2 - T1|: Near {lg[near].mean():.2f} | middle {lg[mid].mean():.2f} | far {lg[far].mean():.2f} Gy")
    txt = "\n".join(L)
    Path(out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "near_floor_check.txt")
