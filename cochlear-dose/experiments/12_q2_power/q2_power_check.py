"""Q2: what is the smallest improvement 142 patients can detect? (v2, saved predictions only)

For a paired comparison of two models (difference in each patient's absolute error), the smallest true average
gain detected 80% of the time at two-sided alpha 0.05 is about (1.96 + 0.84) x SD(difference) / sqrt(n).
SD(difference) is taken from real model pairs we compared, for All (142), Near (43) and above 4 Gy (26).
A simulation (resampling patients and shifting the difference by a known gain, paired bootstrap 95% CI as in all our
tests) checks the formula for one pair.

Usage: python experiments/12_q2_power/q2_power_check.py <out.txt>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # cochlear-dose/ folder
SC = ROOT  # cochlear-dose/ folder (this was ROOT / "server_checks")
Z = 1.959964 + 0.841621


def main(out):
    g = pd.read_csv(ROOT.parent / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")
    g = g.sort_values("patient").reset_index(drop=True)
    y, d = g.co_dmean_gy.to_numpy(), g.min_dist_mm.to_numpy()
    groups = {"All": np.ones(len(y), bool), "Near": d < np.quantile(d, 1 / 3), "Above 4 Gy": y > 4}

    def col(f, c):
        t = pd.read_csv(f).set_index("patient").loc[g.patient]
        assert np.allclose(t.co_dmean_gy, y)
        return t[c].to_numpy(float)

    j93 = SC / "main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv"
    ins = SC / "main_method/results/gcag_ablation_job108/gcag_v2_oof.csv"
    q5 = SC / "experiments/07_q5_dense_unet/results/q5_unet_oof.csv"
    pairs = {
        "PointNet vs Gaussian process (different model families)": (col(j93, "pred_B_rerun_ens"), col(j93, "pred_G3")),
        "GCAG vs PointNet (two similar deep models)": (col(ins, "pred_gcag_rerun_ens"), col(j93, "pred_B_rerun_ens")),
        "GCAG vs GCAG without geometric bias (one part removed)": (col(ins, "pred_gcag_rerun_ens"), col(ins, "pred_gcag_no_edge_bias_ens")),
        "U-Net full map vs cochlea average only (same net, other loss)": (col(q5, "pred_dense_ens"), col(q5, "pred_scalar_ens")),
    }
    L = ["Smallest true gain (Gy) detected 80% of the time, two-sided alpha 0.05, paired comparison of absolute errors",
         "MDE = 2.80 x SD(paired difference) / sqrt(n)", ""]
    L.append(f"{'pair':62s} " + " | ".join(f"{gname} (n={m.sum()}) SD  MDE" for gname, m in groups.items()))
    mdes = {k: [] for k in groups}
    for name, (a, b) in pairs.items():
        cells = []
        for gname, m in groups.items():
            diff = np.abs(a[m] - y[m]) - np.abs(b[m] - y[m])
            sd = diff.std(ddof=1)
            mde = Z * sd / np.sqrt(m.sum())
            mdes[gname].append(mde)
            cells.append(f"{sd:15.3f} {mde:5.3f}")
        L.append(f"{name:62s} " + " | ".join(cells))
    L += ["", "Typical (median over the pairs): " + ", ".join(f"{k} {np.median(v):.3f} Gy (range {min(v):.3f} to {max(v):.3f})"
                                                           for k, v in mdes.items())]
    # relative to the baseline error
    base = col(j93, "pred_G3")
    L.append("As a share of the Gaussian process error: " + ", ".join(
        f"{k} {100 * np.median(mdes[k]) / np.abs(base[m] - y[m]).mean():.0f}%" for k, m in groups.items()))

    # simulation check for one pair: shift the paired difference to a known true gain, resample patients,
    # count how often the paired bootstrap 95% CI excludes 0 (2,000 bootstrap draws, 400 simulated studies)
    rng = np.random.default_rng(42)
    a, b = pairs["PointNet vs Gaussian process (different model families)"]
    L += ["", "Simulation check (PointNet vs Gaussian process pair, All, paired bootstrap 95% CI like our tests):"]
    diff0 = np.abs(a - y) - np.abs(b - y)
    for gain in (0.02, 0.04, 0.06, 0.08):
        centred = diff0 - diff0.mean() - gain
        hits = 0
        for _ in range(400):
            s = centred[rng.integers(0, len(y), len(y))]
            bm = s[rng.integers(0, len(s), (2000, len(s)))].mean(axis=1)
            hits += np.quantile(bm, 0.975) < 0
        L.append(f"  true gain {gain:.2f} Gy: detected in {100 * hits / 400:.0f}% of simulated studies")
    txt = "\n".join(L)
    Path(out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "q2_power_check.txt")
