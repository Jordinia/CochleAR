#!/usr/bin/env python3
"""Planted-plan recheck: does the per-group 80% line still catch plans we KNOW are worse? (v2, no training)

Context: group_flag_check.py (2026-12-21 19:00) adopted a per-distance-group line for the CochleAR plan check. It
flags fewer Near plans (GCAG 12 -> 7), and Near is where a worse plan adds the most dose (1 mm shift: median +1.42 Gy
Near vs +0.47 Far, plan_check_planted.txt). This reruns plan_check_planted.py's planted scenarios with both lines.

Lines: current = warning_conformal.upper_bound (normalised conformal 80%, calibration = other folds); per-group = the
same sigma model and floor, but the conformal quantile is taken within each distance third (Near / Middle / Far, cuts
= quantiles 1/3, 2/3 of min_dist over all 142) of the calibration folds. Sanity: the per-group function with one group
must equal warning_conformal.upper_bound, else stop. Planted plans: plan_check_planted.planted_shift (shift the real
dose cube 0.5 / 1.0 / 1.5 / 2.0 mm toward the cochlea; job 99 cubes) and fixed excess +0.5 / 1.0 / 1.5 Gy.

Pre-registered reading (written 2026-12-21, before running), GCAG, 1.0 mm shift:
  KEEP the per-group line for the plan check if
    - Near detection drops by less than 10 percentage points vs the current line, AND
    - overall detection drops by no more than 5 points, AND
    - false alarms on the original 142 plans are within +/- 3 of the current line.
  Otherwise go back to the current line, or decide explicitly between fair flags and catching Near.
  Reported, not part of the rule: every model and scenario, detection per group and among planted plans still <= 4 Gy.

Usage (project folder, env with numpy/scipy/pandas/sklearn, cubes at experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_cubes_142.npz):
  python experiments/10_clinical/plan_check_planted_groups.py experiments/10_clinical/plan_check_planted_groups.txt
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_check_planted as pp  # noqa: E402
import warning_conformal as w  # noqa: E402

MAIN = "GCAG: points + 19 geo"
PRIMARY_SHIFT = 1.0


def upper_bound_groups(pred, y, gap, folds, grp):
    """warning_conformal.upper_bound, with the conformal quantile taken per group."""
    n = len(y)
    ub = np.empty(n)
    x = np.arcsinh(gap)[:, None]
    for f in np.unique(folds):
        cal, te = folds != f, folds == f
        r = y[cal] - pred[cal]
        model = Ridge(alpha=1.0).fit(x[cal], np.log(np.abs(r) + 1e-6))
        s_cal = np.exp(model.predict(x[cal]))
        floor = 0.25 * np.median(s_cal)
        s_cal = np.maximum(s_cal, floor)
        s_all = np.maximum(np.exp(model.predict(x)), floor)
        sc_all = r / s_cal
        for g in np.unique(grp):
            scores = np.sort(sc_all[grp[cal] == g])
            k = int(np.ceil(w.LEVEL * (len(scores) + 1))) - 1
            q = scores[min(k, len(scores) - 1)]
            tg = te & (grp == g)
            ub[tg] = pred[tg] + q * s_all[tg]
    return ub


def main(out):
    geo, preds = pp.load_all()
    y, gap, folds = geo.co_dmean_gy.to_numpy(float), geo.min_dist_mm.to_numpy(float), geo.fold.to_numpy(int)
    t1, t2 = np.quantile(gap, [1 / 3, 2 / 3])
    grp = np.where(gap < t1, 0, np.where(gap < t2, 1, 2))
    lines = {}
    for name, p in preds.items():
        cur = w.upper_bound(p, y, gap, folds)[0]
        one = upper_bound_groups(p, y, gap, folds, np.zeros(len(y), int))
        if not np.allclose(cur, one, atol=1e-9):
            raise SystemExit(f"STOP: per-group function with one group does not reproduce the current line for {name}")
        lines[name] = {"current": cur, "per-group": upper_bound_groups(p, y, gap, folds, grp)}
    delta, _ = pp.planted_shift(geo)
    scen = [(f"shift {s:.1f} mm", y + delta[:, j]) for j, s in enumerate(pp.SHIFTS)] + \
           [(f"+{e:.1f} Gy", y + e) for e in pp.EXCESS]

    L = [f"Planted-plan recheck, current vs per-group line (v2, n = {len(y)}). Groups: Near < {t1:.2f} mm (n "
         f"{(grp == 0).sum()}), Middle < {t2:.2f} (n {(grp == 1).sum()}), Far (n {(grp == 2).sum()}). "
         "Rule fixed before running (see docstring). Sanity: per-group code with one group = current line: OK", "",
         "== False alarms on the original 142 plans (planned > line)"]
    for name in preds:
        c, g = (int((y > lines[name][v]).sum()) for v in ("current", "per-group"))
        L.append(f"  {name:34s} current {c:3d} | per-group {g:3d}")
    L += ["", "== Detection of planted plans: share flagged, all | Near / Middle / Far | still <= 4 Gy"]
    det = {}
    for sname, yp in scen:
        u4 = yp <= 4
        L.append(f"-- {sname} (planted plans still <= 4 Gy: {u4.sum()})")
        for name in preds:
            for v in ("current", "per-group"):
                fl = yp > lines[name][v]
                gs = [fl[grp == k].mean() for k in range(3)]
                det[(sname, name, v)] = (fl.mean(), gs[0])
                L.append(f"   {name:34s} {v:10s} all {fl.mean():.2f} | {gs[0]:.2f} / {gs[1]:.2f} / {gs[2]:.2f} | "
                         f"<= 4 Gy {fl[u4].sum()}/{u4.sum()}")

    s0 = f"shift {PRIMARY_SHIFT:.1f} mm"
    (a_c, n_c), (a_g, n_g) = det[(s0, MAIN, "current")], det[(s0, MAIN, "per-group")]
    fa_c, fa_g = (int((y > lines[MAIN][v]).sum()) for v in ("current", "per-group"))
    near_ok = (n_c - n_g) < 0.10
    all_ok = (a_c - a_g) <= 0.05
    fa_ok = abs(fa_g - fa_c) <= 3
    keep = near_ok and all_ok and fa_ok
    L += ["", f"== Verdict (GCAG, {s0}): Near {n_c:.2f} -> {n_g:.2f} (drop {100 * (n_c - n_g):+.0f} pts, need < 10: "
              f"{'ok' if near_ok else 'NO'}); all {a_c:.2f} -> {a_g:.2f} (drop {100 * (a_c - a_g):+.0f} pts, need <= 5: "
              f"{'ok' if all_ok else 'NO'}); false alarms {fa_c} -> {fa_g} (need +/- 3: {'ok' if fa_ok else 'NO'})",
          "   -> " + ("KEEP the per-group line for the plan check" if keep else
                      "DON'T keep it as is: go back to the current line or choose fair flags vs catching Near")]
    text = "\n".join(L)
    print(text)
    Path(out).write_text(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "plan_check_planted_groups.txt")
