#!/usr/bin/env python3
"""Worsened-plan demonstration for the report: does CochleAR catch plans we KNOW are worse, split by where they end
up relative to 4 Gy? (v2, saved out-of-fold predictions + job 99 dose cubes, no training)

After planning, a plan above 4 Gy is visible without any model, so "flag > 4 Gy" alone is trivial. The question here
is whether CochleAR notices plans that are worse than they needed to be. Each real plan is made worse by sliding its
dose cube 0.5 / 1.0 / 1.5 / 2.0 mm toward the cochlea (plan_check_planted.planted_shift, same as plan_check_planted.py),
and the worsened plans are split into:
  pushed over 4 Gy   original <= 4 Gy, worsened > 4 Gy   (a plain 4 Gy rule catches these by definition)
  still under 4 Gy   worsened <= 4 Gy                    (a plain 4 Gy rule can never catch these)
  already over 4 Gy  original > 4 Gy                     (a 4 Gy rule already flagged the original too)
Flag = planned (worsened) cochlear mean above the model's per-patient normalised conformal 80% upper bound
(warning_conformal.upper_bound, the bound used in the report). Compared with the plain 4 Gy rule.
False alarms = flags on the 142 original, unchanged plans.

Pre-registered reading (written 2026-12-21, before running), GCAG, 1.0 mm shift:
  CochleAR shows added value over the 4 Gy rule if it flags at least 30% of the worsened plans that stay under 4 Gy
  (the 4 Gy rule: 0%) while its false alarms on the original plans are within +/- 3 of the 4 Gy rule's (26).
  Everything else is reported for the report: every model, shift and subset, plus a per-patient CSV for the figure.

Usage (project folder, env with numpy/scipy/pandas/sklearn):
  python experiments/10_clinical/plan_check_cross4.py experiments/10_clinical/plan_check_cross4.txt
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_check_planted as pp  # noqa: E402
import warning_conformal as w  # noqa: E402

MAIN = "GCAG: points + 19 geo"
THR = 4.0


def main(out):
    geo, preds = pp.load_all()
    y, gap, folds = geo.co_dmean_gy.to_numpy(float), geo.min_dist_mm.to_numpy(float), geo.fold.to_numpy(int)
    t1, t2 = np.quantile(gap, [1 / 3, 2 / 3])
    grp = np.where(gap < t1, "Near", np.where(gap < t2, "Middle", "Far"))
    ub = {n: w.upper_bound(p, y, gap, folds)[0] for n, p in preds.items()}
    delta, _ = pp.planted_shift(geo)

    fa4 = int((y > THR).sum())
    L = [f"Worsened-plan demonstration (v2, n = {len(y)}). Flag = planned above the model's 80% upper bound; "
         f"4 Gy rule = planned > 4 Gy. Rule fixed before running (see docstring).", "",
         f"== Alarms on the 142 original plans: 4 Gy rule {fa4}; " +
         "; ".join(f"{n} {int((y > ub[n]).sum())}" for n in preds)]
    res = {}
    for j, s in enumerate(pp.SHIFTS):
        yp = y + delta[:, j]
        subsets = {"pushed over 4 Gy": (y <= THR) & (yp > THR), "still under 4 Gy": yp <= THR,
                   "already over 4 Gy": y > THR}
        L += ["", f"-- shift {s:.1f} mm toward the cochlea: added dose median {np.median(delta[:, j]):.2f} Gy "
                  f"(Near {np.median(delta[grp == 'Near', j]):.2f}, Far {np.median(delta[grp == 'Far', j]):.2f})",
              f"   {'rule':34s} " + "  ".join(f"{k} (n {int(m.sum())})" for k, m in subsets.items()) + "   all worsened"]
        rows = [("4 Gy rule", yp > THR)] + [(n, yp > ub[n]) for n in preds]
        for name, fl in rows:
            cells = [f"{fl[m].mean():.2f} ({int(fl[m].sum())}/{int(m.sum())})" if m.sum() else "-" for m in subsets.values()]
            L.append(f"   {name:34s} " + "   ".join(f"{c:>22s}" for c in cells) + f"   {fl.mean():.2f}")
            res[(s, name)] = {k: (int(fl[m].sum()), int(m.sum())) for k, m in subsets.items()}
            res[(s, name)]["all"] = (int(fl.sum()), len(fl))
        near_u4 = (yp <= THR) & (grp == "Near")
        if near_u4.sum():
            L.append(f"   still under 4 Gy, Near only (n {int(near_u4.sum())}): " + "; ".join(
                f"{n.split(':')[0].split(' (')[0]} {(yp > ub[n])[near_u4].mean():.2f}" for n in preds))

    k, n = res[(1.0, MAIN)]["still under 4 Gy"]
    fa = int((y > ub[MAIN]).sum())
    share_ok, fa_ok = k / n >= 0.30, abs(fa - fa4) <= 3
    L += ["", f"== Verdict (GCAG, 1.0 mm): worsened plans still under 4 Gy flagged {k}/{n} = {k / n:.2f} "
              f"(need >= 0.30: {'ok' if share_ok else 'NO'}); 4 Gy rule 0/{n}. Alarms on original plans {fa} vs 4 Gy "
              f"rule {fa4} (need +/- 3: {'ok' if fa_ok else 'NO'}) -> " +
              ("CochleAR adds value over the 4 Gy rule" if share_ok and fa_ok else "no clear added value")]

    import pandas as pd
    df = pd.DataFrame({"patient": geo.patient, "group": grp, "planned": y,
                       "ub_gcag": ub[MAIN], "ub_gp": ub["Gaussian process (19 geo)"]})
    for j, s in enumerate(pp.SHIFTS):
        df[f"added_{s:.1f}mm"] = delta[:, j]
    df.to_csv(Path(out).with_name("plan_check_cross4_patients.csv"), index=False)
    text = "\n".join(L)
    Path(out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "plan_check_cross4.txt")
