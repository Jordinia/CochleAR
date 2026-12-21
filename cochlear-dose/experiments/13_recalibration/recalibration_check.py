#!/usr/bin/env python3
"""Does a fold-safe linear recalibration fix GCAG's slight under-prediction at the top? (v2, n = 142, no retraining)

Why: grouped by what GCAG predicts, it is close to honest, except when it predicts >= 4 Gy (13 patients, plans
average 0.36 Gy higher). Over all patients: planned = -0.17 + 1.08 x predicted. A small linear correction might
fix the top without hurting the rest.

Method: for each test fold f, fit planned = a + b x predicted (ordinary least squares) on the out-of-fold GCAG
predictions of the OTHER 4 folds only, then apply it to fold f (negative results clipped to 0).
Known limit: those other-fold predictions came from models that saw fold f during training, so this is fold-safe
for the correction itself but not a fully nested refit (that needs retraining on the server).

Input: experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv, column pred_gcag_rerun_ens ("GCAG: points + 19 geo", job 105,
same as job 94, MAE 0.5723 Gy).

Pre-registered reading (written 2026-12-21, before running). diff = recalibrated minus plain (negative = better),
paired patient bootstrap, 10,000 draws, seed 42; groups All (142), Near (min_dist below the first tertile, 43),
above 4 Gy (26):
  - "Recalibration helps"  if the All 95% CI upper bound < 0.
  - "Subgroup win"         if Near or above-4-Gy CI upper bound < 0, while the All diff <= +0.01 Gy.
  - Otherwise "no detectable effect" (Q2: about 0.06 Gy overall, 0.16 to 0.20 Gy in the small groups is detectable).
Also reported: the a and b fitted per fold, and the bias by predicted-dose bin before and after.
Standard library only.
Correction after a first run (2026-12-21): Near was first computed as a tertile on this file's min_dist,
which gave 48 patients because of ties; fixed to min_dist < 1.83 mm = the 43-patient Near group of all v2
reports. A "hurts" verdict branch was added at the same time; the help/subgroup rules are unchanged.

Usage: python experiments/13_recalibration/recalibration_check.py [out.txt]
"""
import csv
import random
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OOF = HERE.parents[1] / "experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv"  # HERE.parents[1] = cochlear-dose/ folder
COL = "pred_gcag_rerun_ens"
N_BOOT = 10000
BOOT_SEED = 42
NEAR_CUT = 1.83   # the Near group of every v2 report (jobs 105-108): 43 patients
BINS = [("< 2.5", 0, 2.5), ("2.5 to 3.5", 2.5, 3.5), ("3.5 to 4", 3.5, 4.0), (">= 4", 4.0, 99.0)]


def ols(x, y):
    mx, my = st.mean(x), st.mean(y)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sum((a - mx) ** 2 for a in x)
    return my - b * mx, b


def bootstrap(diff, rng):
    n = len(diff)
    means = sorted(sum(diff[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    return st.mean(diff), means[int(0.025 * N_BOOT)], means[int(0.975 * N_BOOT) - 1]


def main(out):
    rows = list(csv.DictReader(open(OOF)))
    y = [float(r["co_dmean_gy"]) for r in rows]
    p = [float(r[COL]) for r in rows]
    fold = [int(r["fold"]) for r in rows]
    dist = [float(r["min_dist_mm"]) for r in rows]
    n = len(y)
    cut = NEAR_CUT
    groups = {"All": [True] * n, "Near": [d < cut for d in dist], "Above 4 Gy": [v > 4 for v in y]}

    q = [0.0] * n
    L = [f"Fold-safe linear recalibration of {COL} (v2, n = {n}). Near = min_dist < {cut:.2f} mm "
         f"(n = {sum(groups['Near'])}), above 4 Gy n = {sum(groups['Above 4 Gy'])}. Rule fixed before running.", "",
         "== Correction fitted on the other 4 folds: planned = a + b x predicted"]
    for f in sorted(set(fold)):
        tr = [i for i in range(n) if fold[i] != f]
        a, b = ols([p[i] for i in tr], [y[i] for i in tr])
        for i in range(n):
            if fold[i] == f:
                q[i] = max(0.0, a + b * p[i])
        L.append(f"  fold {f}: a = {a:+.3f}, b = {b:.3f}  (at predicted 4 Gy -> {a + 4 * b:.2f})")

    L += ["", "== MAE (Gy)", f"  {'':14s}" + "".join(f"{g:>12s}" for g in groups)]
    for name, pred in (("plain GCAG", p), ("recalibrated", q)):
        L.append(f"  {name:14s}" + "".join(
            f"{st.mean(abs(pred[i] - y[i]) for i in range(n) if m[i]):12.4f}" for m in groups.values()))

    L += ["", f"== Pre-registered test: recalibrated minus plain, 95% CI, paired bootstrap {N_BOOT}"]
    rng, res = random.Random(BOOT_SEED), {}
    for g, m in groups.items():
        diff = [abs(q[i] - y[i]) - abs(p[i] - y[i]) for i in range(n) if m[i]]
        res[g] = bootstrap(diff, rng)
        L.append(f"  {g:11s} {res[g][0]:+.4f} [{res[g][1]:+.4f}, {res[g][2]:+.4f}]")
    if res["All"][2] < 0:
        verdict = "Recalibration helps"
    elif res["All"][1] > 0:
        verdict = "Recalibration hurts overall (All 95% CI above 0; branch added after a first run, see docstring)"
    elif res["All"][0] <= 0.01 and (res["Near"][2] < 0 or res["Above 4 Gy"][2] < 0):
        verdict = "Subgroup win (" + ", ".join(g for g in ("Near", "Above 4 Gy") if res[g][2] < 0) + ")"
    else:
        verdict = "No detectable effect"
    L += ["", f"== Verdict: {verdict}", "",
          "== Bias (predicted - planned) by predicted-dose bin; bins use the plain prediction"]
    for lab, lo, hi in BINS:
        idx = [i for i in range(n) if lo <= p[i] < hi]
        L.append(f"  pred {lab:11s} n = {len(idx):3d}  plain {st.mean(p[i] - y[i] for i in idx):+.3f}  "
                 f"recalibrated {st.mean(q[i] - y[i] for i in idx):+.3f}")
    L.append("")
    L.append("== Bias by true dose")
    for lab, f in (("true < 2", lambda v: v < 2), ("true 2 to 4", lambda v: 2 <= v <= 4), ("true > 4", lambda v: v > 4)):
        idx = [i for i in range(n) if f(y[i])]
        L.append(f"  {lab:11s} n = {len(idx):3d}  plain {st.mean(p[i] - y[i] for i in idx):+.3f}  "
                 f"recalibrated {st.mean(q[i] - y[i] for i in idx):+.3f}")

    text = "\n".join(L)
    print(text)
    Path(out).write_text(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(HERE / "results" / "recalibration_check.txt"))
