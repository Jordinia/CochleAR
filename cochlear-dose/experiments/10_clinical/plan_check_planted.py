"""After-planning framing (CochleAR plan check): can the flag catch plans we KNOW are worse for the cochlea?
(v2, saved out-of-fold predictions + saved 1 mm T1-outline cubes from job 99, no training)

Flag = planned cochlear mean dose above the model's per-patient normalised conformal 80% upper bound (same bound as
plan_check_flags.py / warning_conformal.py). The anatomy does not change, so each model's bound stays the same.

Planted worse plans (fixed before running):
  - Shift: move the patient's real dose cube s = 0.5 / 1.0 / 1.5 / 2.0 mm along the line from the tumour centre to
    the cochlea centre (linear interpolation). Planted dose = label + (shifted - original cube cochlear mean), so
    the original plan reproduces the label exactly. Also report tumour coverage (fraction of tumour >= Rx) before
    and after, to see which shift sizes a planner would notice anyway.
  - Fixed excess: label + 0.5 / 1.0 / 1.5 Gy (1.5 Gy = the replanning gain quoted on the team deck slide 5,
    Koetsier 2023, not verified yet).
Readouts per model and scenario: detection rate (planted plans flagged), false alarm rate (original plans flagged),
detection among planted plans still <= 4 Gy (the cases a 4 Gy rule cannot see), detection by distance group.
Threshold-free: AUC original vs planted, score = (planned - predicted) / sigma, vs "planned dose alone" (no anatomy).
Primary comparison (fixed before running): AUC at the 1.0 mm shift among plans whose planted dose is <= 4 Gy,
each model vs planned dose alone, paired bootstrap over patients (2000 draws).
  FLAW found after running: selecting on the planted dose caps the originals at 4 - delta but the planted plans at 4,
  so the top band holds only planted plans and raw dose wins by construction. Kept as fixed, but not interpretable.
Post hoc (added after seeing the flaw, no selection on the outcome): (a) AUC on all 142 at each scenario, model vs
planned dose alone, paired bootstrap; (b) a raw-dose threshold set to the same number of false alarms on the
original plans as the Gaussian process (27), detection overall and among planted plans still <= 4 Gy;
(c) every model cut at the same 27 false alarms (PointNet's own bound gives 30), same readouts.

Usage: python experiments/10_clinical/plan_check_planted.py <out.txt>   (from the project folder)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import shift as nd_shift

sys.path.insert(0, str(Path(__file__).resolve().parent))
import warning_conformal as w  # noqa: E402

SC = w.ROOT  # cochlear-dose/ folder (this was ROOT / "server_checks")
SHIFTS, EXCESS, N_BOOT = (0.5, 1.0, 1.5, 2.0), (0.5, 1.0, 1.5), 2000


def load_all():
    geo, preds = w.load()
    lad = pd.read_csv(SC / "experiments/02_noise_floor_and_error/results/v2_oof_core_ladder_142.csv").set_index("patient").loc[geo.patient]
    assert np.allclose(lad.co_dmean_gy.to_numpy(float), geo.co_dmean_gy.to_numpy(float), atol=1e-6)
    assert np.allclose(lad.pred_G3_GPR_Geom.to_numpy(float), preds["Gaussian process (19 geo)"], atol=1e-4), "ladder != ablation G3"
    out = {"Median guess": lad.pred_B0_Median.to_numpy(float), "Distance + Rx (linear)": lad.pred_B1_Linear_Dist_Rx.to_numpy(float)}
    out.update(preds)
    return geo, out


def planted_shift(geo):
    """Cochlear-mean change and tumour coverage for each shift, per patient."""
    z = np.load(SC / "experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_cubes_142.npz", allow_pickle=True)
    order = list(z["patients"])
    idx = [order.index(p) for p in geo.patient]
    rx = geo.rx_gy.to_numpy(float)
    delta = np.zeros((len(idx), len(SHIFTS)))
    cov = np.zeros((len(idx), len(SHIFTS) + 1))
    grid = np.indices((64, 64, 64)).reshape(3, -1).T.astype(float)
    for k, i in enumerate(idx):
        D = z["dose"][i].astype(np.float64)
        tv = z["tv"][i].astype(np.float64).ravel()
        co = z["co_frac"][i].astype(np.float64).ravel()
        assert z["dose_valid"][i].all()
        u = (grid * co[:, None]).sum(0) / co.sum() - (grid * tv[:, None]).sum(0) / tv.sum()
        u /= np.linalg.norm(u)
        base = (D.ravel() * co).sum() / co.sum()
        cov[k, 0] = (tv * (D.ravel() >= rx[k])).sum() / tv.sum()
        for j, s in enumerate(SHIFTS):
            Ds = nd_shift(D, s * u, order=1, mode="nearest").ravel()
            delta[k, j] = (Ds * co).sum() / co.sum() - base
            cov[k, j + 1] = (tv * (Ds >= rx[k])).sum() / tv.sum()
    return delta, cov


def auc(pos, neg):
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def main(out):
    geo, preds = load_all()
    y, gap, folds = geo.co_dmean_gy.to_numpy(float), geo.min_dist_mm.to_numpy(float), geo.fold.to_numpy(int)
    t1, t2 = np.quantile(gap, [1 / 3, 2 / 3])
    grp = np.where(gap < t1, 0, np.where(gap < t2, 1, 2))
    bound = {}
    for n, p in preds.items():
        ub, _, sig = w.upper_bound(p, y, gap, folds)
        bound[n] = (ub, p, sig)
    delta, cov = planted_shift(geo)

    L = [f"n={len(y)}  flag = planned cochlear mean > model's 80% upper bound (anatomy unchanged, bound unchanged)", "",
         "== Planted shifts: cochlear dose added and tumour coverage (fraction of tumour >= Rx)",
         f"original coverage: median {np.median(cov[:, 0]):.3f} [5th pct {np.quantile(cov[:, 0], .05):.3f}]"]
    for j, s in enumerate(SHIFTS):
        L.append(f"  {s:.1f} mm: added dose median {np.median(delta[:, j]):.2f} Gy (Near {np.median(delta[grp == 0, j]):.2f} | "
                 f"middle {np.median(delta[grp == 1, j]):.2f} | far {np.median(delta[grp == 2, j]):.2f}) | coverage median "
                 f"{np.median(cov[:, j + 1]):.3f}, loss {np.median(cov[:, 0] - cov[:, j + 1]):.3f} | planted > 4 Gy: "
                 f"{int((y + delta[:, j] > 4).sum())}")

    scen = [(f"shift {s:.1f} mm", y + delta[:, j]) for j, s in enumerate(SHIFTS)] + [(f"+{e:.1f} Gy", y + e) for e in EXCESS]
    rules = {"4 Gy rule": None, **{n: n for n in preds}}
    L += ["", "== False alarms on the original 142 plans",
          "  " + " | ".join(f"{n} {int((y > bound[n][0]).sum())}" for n in preds) + f" | 4 Gy rule {int((y > 4).sum())}"]
    L += ["", "== Detection of planted plans (flagged / n); 'under 4' = planted plans still <= 4 Gy; groups = Near/middle/far"]
    for sname, yp in scen:
        u4 = yp <= 4
        L.append(f"-- {sname}: planted plans still <= 4 Gy: {u4.sum()}")
        for rn, n in rules.items():
            fl = yp > 4 if n is None else yp > bound[n][0]
            gs = "/".join(f"{fl[grp == g].mean():.2f}" for g in range(3))
            L.append(f"   {rn:34s} all {fl.mean():.2f} ({fl.sum():3d}) | under 4: {fl[u4].mean():.2f} ({fl[u4].sum():3d}/{u4.sum()}) | groups {gs}")

    L += ["", "== AUC original vs planted (score = (planned - predicted)/sigma; 'planned dose alone' = no anatomy)",
          f"   {'':34s} " + " ".join(f"{s:>11s}" for s, _ in scen)]
    def score(n, v, ii=slice(None)):
        return (v - bound[n][1][ii]) / bound[n][2][ii]
    for rn in ["planned dose alone", *preds]:
        row = []
        for _, yp in scen:
            row.append(auc(yp, y) if rn == "planned dose alone" else auc(score(rn, yp), score(rn, y)))
        L.append(f"   {rn:34s} " + " ".join(f"{a:11.3f}" for a in row))

    # primary: 1.0 mm shift, plans whose planted dose <= 4 Gy, model vs planned dose alone
    j = SHIFTS.index(1.0)
    yp = y + delta[:, j]
    keep = np.where(yp <= 4)[0]
    rng = np.random.default_rng(11)
    boots = [rng.choice(keep, len(keep)) for _ in range(N_BOOT)]
    ref = lambda ii: auc(yp[ii], y[ii])
    L += ["", f"== Primary: 1.0 mm shift, {len(keep)} patients whose planted plan is still <= 4 Gy; AUC model - planned dose alone "
          f"(paired bootstrap, {N_BOOT} draws)", f"   planned dose alone AUC {ref(keep):.3f}"]
    for n in preds:
        m = lambda ii: auc(score(n, yp[ii], ii), score(n, y[ii], ii))
        dd = np.array([m(ii) - ref(ii) for ii in boots])
        L.append(f"   {n:34s} AUC {m(keep):.3f} | diff {m(keep) - ref(keep):+.3f} [{np.quantile(dd, .025):+.3f}, {np.quantile(dd, .975):+.3f}]")

    # ---- post hoc, no selection on the outcome
    allp = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    L += ["", "== Post hoc (a): AUC on all 142, model - planned dose alone, paired bootstrap"]
    for sname, ypp in scen:
        ref_a = lambda ii: auc(ypp[ii], y[ii])
        parts = []
        for n in ("Gaussian process (19 geo)", "PointNet: points + 19 geo", "GCAG: points + 19 geo", "Median guess"):
            ma = lambda ii: auc(score(n, ypp[ii], ii), score(n, y[ii], ii))
            ar = np.arange(len(y))
            dd = np.array([ma(ii) - ref_a(ii) for ii in allp[:500]])
            parts.append(f"{n.split(' (')[0].split(':')[0]} {ma(ar) - ref_a(ar):+.3f} [{np.quantile(dd, .025):+.3f}, {np.quantile(dd, .975):+.3f}]")
        L.append(f"   {sname:12s} " + " | ".join(parts))
    nfa = int((y > bound["Gaussian process (19 geo)"][0]).sum())
    thr = np.sort(y)[-nfa - 1]
    L += ["", f"== Post hoc (b): raw-dose rule 'planned > {thr:.2f} Gy' (same {int((y > thr).sum())} false alarms as the Gaussian process) "
          "vs Gaussian process / PointNet flag"]
    for sname, ypp in scen:
        u4 = ypp <= 4
        row = [f"raw {(ypp > thr).mean():.2f} (under 4: {(ypp > thr)[u4].sum()}/{u4.sum()})"]
        for n in ("Gaussian process (19 geo)", "PointNet: points + 19 geo"):
            fl = ypp > bound[n][0]
            row.append(f"{n.split(' (')[0].split(':')[0]} {fl.mean():.2f} (under 4: {fl[u4].sum()}/{u4.sum()})")
        L.append(f"   {sname:12s} " + " | ".join(row))

    L += ["", f"== Post hoc (c): every model at exactly {nfa} false alarms (flag the {nfa} highest scores (planned - predicted)/sigma "
          "among the original plans; same cut applied to planted plans). Caught overall | under 4 Gy"]
    cuts = {n: np.sort(score(n, y))[-nfa - 1] for n in preds}
    for n in preds:
        assert int((score(n, y) > cuts[n]).sum()) == nfa, n
    for sname, ypp in scen:
        u4 = ypp <= 4
        row = [f"raw {(ypp > thr).sum()} | {(ypp > thr)[u4].sum()}/{u4.sum()}"]
        for n in preds:
            fl = score(n, ypp) > cuts[n]
            row.append(f"{n.split(' (')[0].split(':')[0]} {fl.sum()} | {fl[u4].sum()}")
        L.append(f"   {sname:12s} " + " ; ".join(row))

    txt = "\n".join(L)
    Path(out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "plan_check_planted.txt")
