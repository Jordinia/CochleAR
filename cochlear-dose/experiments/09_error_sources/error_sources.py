"""Where does the error of our best models come from? (v2, saved predictions only, no retraining)

Reads: job 93 / 105 / 101 out-of-fold predictions, job 99 cubes (real T1-frame dose maps), job 98 audit (T2-frame
cochlear mean), job 103 inputs (TSE flag), the v2 feature table.

Sections:
  1. By patient group: share of the total error, average error and average signed error (+ = too high).
  2. Shared or model-specific: correlation of the models' signed errors, and the best-of-all-models error per
     patient (if even the best model per patient is far off, the error is in the data, not the model).
  3. Plan style (only known after planning, so no pre-planning model can see it): from the real dose map, how much
     dose the planner put in a 1-3 mm shell just outside the tumour (relative to Rx), and how hot the tumour is.
     Does this explain what our models get wrong?
  4. Label definition: the cochlear mean on the T2-frame outline (job 98) vs the official T1 label. How much of the
     error sits in patients whose label depends on which outline is used?

Usage: python experiments/09_error_sources/error_sources.py <out.txt>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]  # cochlear-dose/ folder
SC = ROOT  # cochlear-dose/ folder (this was ROOT / "server_checks")
MODELS = {
    "Gaussian process (19 geo)": (SC / "main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv", "pred_G3"),
    "PointNet: points + 19 geo": (SC / "main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv", "pred_B_rerun_ens"),
    "GCAG: points + 19 geo": (SC / "experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv", "pred_gcag_rerun_ens"),
    "U-Net, full dose map": (SC / "experiments/07_q5_dense_unet/results/q5_unet_oof.csv", "pred_dense_ens"),
}
SHORT = {"Gaussian process (19 geo)": "GP", "PointNet: points + 19 geo": "PointNet", "GCAG: points + 19 geo": "GCAG",
         "U-Net, full dose map": "U-Net"}


def main(out):
    L = []
    geo = pd.read_csv(ROOT.parent / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")
    geo = geo.sort_values("patient").reset_index(drop=True)
    pats = list(geo["patient"])
    y = geo["co_dmean_gy"].to_numpy(float)
    rx = geo["rx_gy"].to_numpy(float)
    gap = geo["min_dist_mm"].to_numpy(float)
    vol = geo["tv_vol_cc"].to_numpy(float)
    err = {}
    for name, (f, col) in MODELS.items():
        d = pd.read_csv(f).set_index("patient").loc[pats]
        assert np.allclose(d["co_dmean_gy"].to_numpy(float), y, atol=1e-6)
        err[name] = d[col].to_numpy(float) - y
    iz = np.load(SC / "main_method/results/gcag_inputs_job103/gcag_inputs_142.npz", allow_pickle=True)
    assert [str(p) for p in iz["patients"]] == pats
    tse = iz["is_tse"].astype(bool)

    # 1. groups
    t1, t2 = np.quantile(gap, [1 / 3, 2 / 3])
    v1, v2 = np.quantile(vol, [1 / 3, 2 / 3])
    groups = {
        "Near (< %.2f mm)" % t1: gap < t1, "Middle": (gap >= t1) & (gap < t2), "Far (>= %.2f mm)" % t2: gap >= t2,
        "Above 4 Gy": y > 4, "4 Gy or below": y <= 4,
        "Rx 12 Gy": rx < 12.5, "Rx 13 Gy": rx >= 12.5,
        "CISS T2 scan": ~tse, "TSE T2 scan": tse,
        "Small tumour": vol < v1, "Medium tumour": (vol >= v1) & (vol < v2), "Large tumour": vol >= v2,
    }
    L.append(f"n = {len(y)}. Error = predicted - planned (Gy). 'Share' = this group's part of all absolute error.\n")
    L.append("== 1. Where the error lives, by patient group")
    hdr = f"{'group':22s} {'n':>4s} | " + " | ".join(f"{SHORT[m]:>8s} avg  share  bias" for m in MODELS)
    L.append(hdr)
    for g, m in groups.items():
        cells = []
        for name, e in err.items():
            a = np.abs(e)
            cells.append(f"{a[m].mean():>12.2f} {100 * a[m].sum() / a.sum():4.0f}% {e[m].mean():+5.2f}")
        L.append(f"{g:22s} {int(m.sum()):4d} | " + " | ".join(cells))

    # 2. shared vs model-specific
    L += ["", "== 2. Is the error shared by all models?"]
    names = list(MODELS)
    E = np.column_stack([err[n] for n in names])
    C = np.corrcoef(E.T)
    L.append("  correlation of signed errors: " + ", ".join(
        f"{SHORT[names[i]]}-{SHORT[names[j]]} {C[i, j]:.2f}" for i in range(len(names)) for j in range(i + 1, len(names))))
    best = np.abs(E).min(axis=1)
    L.append(f"  best model per patient (picked with hindsight): average error {best.mean():.3f} Gy "
             f"(each model alone: " + ", ".join(f"{SHORT[n]} {np.abs(err[n]).mean():.3f}" for n in names) + ")")
    allbad = (np.abs(E) > 1.0).all(axis=1)
    L.append(f"  patients where every model is off by more than 1 Gy: {int(allbad.sum())} "
             f"({', '.join(np.array(pats)[allbad])}); they hold {100 * np.abs(E)[allbad].sum() / np.abs(E).sum():.0f}% of all error")
    sign_same = (np.sign(E) == np.sign(E[:, :1])).all(axis=1)
    L.append(f"  patients where all models err in the same direction: {int(sign_same.sum())} of {len(y)}")

    # 3. plan style from the real dose maps (job 99, T1 frame)
    z = np.load(SC / "experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_cubes_142.npz", allow_pickle=True)
    assert [str(p) for p in z["patients"]] == pats
    shell_r, hot_r, far_shell_r = np.empty(len(y)), np.empty(len(y)), np.empty(len(y))
    for i in range(len(y)):
        tv = z["tv"][i].astype(np.float32) >= 0.5
        co = z["co_frac"][i].astype(np.float32) > 0
        dose = z["dose"][i].astype(np.float32)
        d_out = distance_transform_edt(~tv)
        d_co = distance_transform_edt(~co)
        shell = (d_out > 0) & (d_out <= 3)
        far = shell & (d_co > 10)                       # same shell, but away from the cochlea
        shell_r[i] = dose[shell].mean() / rx[i]
        far_shell_r[i] = dose[far].mean() / rx[i] if far.any() else np.nan
        hot_r[i] = dose[tv].mean() / rx[i]
    L += ["", "== 3. Plan style (from the real dose map; not available before planning)",
          f"  dose in the 1-3 mm shell outside the tumour / Rx: median {np.median(shell_r):.2f} "
          f"(range {shell_r.min():.2f} to {shell_r.max():.2f}); same shell >10 mm from the cochlea: median {np.nanmedian(far_shell_r):.2f}",
          f"  tumour mean dose / Rx: median {np.median(hot_r):.2f} (range {hot_r.min():.2f} to {hot_r.max():.2f})"]
    for name, e in err.items():
        r1, p1 = spearmanr(-e, far_shell_r, nan_policy="omit")
        r2, p2 = spearmanr(-e, hot_r)
        ok = np.isfinite(far_shell_r)
        X = np.column_stack([np.ones(ok.sum()), far_shell_r[ok], hot_r[ok]])
        coef, *_ = np.linalg.lstsq(X, -e[ok], rcond=None)
        r2_lin = 1 - ((-e[ok] - X @ coef) ** 2).sum() / ((-e[ok] - (-e[ok]).mean()) ** 2).sum()
        L.append(f"  {SHORT[name]:8s}: under-prediction vs spill away from the cochlea rho {r1:+.2f} (p {p1:.1e}) | "
                 f"vs tumour hotness rho {r2:+.2f} (p {p2:.1e}) | both together explain {100 * r2_lin:.0f}% of the error variance")
    hi = y > 4
    L.append(f"  high-dose patients vs the rest: spill away from the cochlea {np.nanmedian(far_shell_r[hi]):.2f} vs "
             f"{np.nanmedian(far_shell_r[~hi]):.2f}; tumour hotness {np.median(hot_r[hi]):.2f} vs {np.median(hot_r[~hi]):.2f}")

    # 4. label definition (T1 label vs T2-outline cochlear mean, job 98)
    a98 = pd.read_csv(SC / "experiments/06_q5_dose_map_feasibility/results/t2_outlines_job98/q5_patient_audit.csv").set_index("patient").loc[pats]
    lab_gap = np.abs(a98["cmean_cube"].to_numpy(float) - y)
    L += ["", "== 4. Label definition: cochlear mean on the T2 outline vs the official T1 label",
          f"  average |T2 - T1| {lab_gap.mean():.3f} Gy; above 0.3 Gy for {int((lab_gap > 0.3).sum())} patients"]
    for name, e in err.items():
        r, p = spearmanr(np.abs(e), lab_gap)
        L.append(f"  {SHORT[name]:8s}: error vs label ambiguity rho {r:+.2f} (p {p:.2g}); patients with |T2 - T1| > 0.3 Gy hold "
                 f"{100 * np.abs(e)[lab_gap > 0.3].sum() / np.abs(e).sum():.0f}% of the error")
    L.append(f"  upper bound on what label ambiguity alone can explain: {lab_gap.mean():.3f} of the ~0.57-0.62 Gy average error")
    txt = "\n".join(L)
    Path(out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "error_sources.txt")
