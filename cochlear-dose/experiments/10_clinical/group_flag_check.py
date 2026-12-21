#!/usr/bin/env python3
"""Per-group flag check: does the CochleAR "hotter than usual" line hold its 80% coverage in every distance group,
and does calibrating it per group (Mondrian) make it fairer? (v2, n = 142, saved predictions only, no retraining)

Background: warning_conformal.py builds a normalised conformal 80% upper bound per patient (calibration = the other
4 folds; error scale sigma from a ridge fit of log|residual| on asinh(gap)). A plan is flagged when its planned dose is
above that bound (plan_check_flags.py). The 12-20 results already showed coverage of only 70 to 79% in Near patients
vs about 81% overall, i.e. the flag fires more often near the cochlea.

This script re-implements that bound in the standard library (1-feature ridge in closed form, same alpha = 1,
unpenalised intercept, same floor, same quantile) and adds a per-group (Mondrian) version: identical sigma model, but
the conformal quantile q is taken separately within each distance group of the calibration folds.

Pre-registered reading (written 2026-12-21, before running):
  Groups: distance thirds of min_dist_mm from the geometry file, cuts = numpy-style quantiles 1/3 and 2/3 over all
  142 (the same Near cut warning_conformal.py uses; gap only, no outcome).
  Sanity: the plain bound must reproduce warning_conformal_all.txt for GCAG: coverage 0.81 overall, 0.72 Near,
  20/26 caught with 40 flagged (bound > 4 Gy), within rounding, else stop.
  Primary measure: worst-group gap = max over Near / Middle / Far of |coverage - 0.80| (coverage = share of plans at
  or below the bound).
  Adopt the per-group bound if its worst-group gap is smaller for GCAG AND for at least 4 of the 5 models, AND the
  overall plan-check flag rate (planned > bound) stays between 15 and 25%.
  Note: about 47 patients a group, so one patient is about 2 points of coverage; gaps under about 10 points are
  within noise. Reported, not part of the rule: Wilson 95% intervals, plan-check flags per group, 4 Gy warning
  (bound > 4 Gy) caught/flagged for both versions.

Usage: python experiments/10_clinical/group_flag_check.py [out.txt]
"""
import csv
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LEVEL, THR, ALPHA = 0.80, 4.0, 1.0
SOURCES = {
    "Gaussian process (19 geo)": ("main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv", "pred_G3"),
    "Elastic Net, normalized (19 geo)": ("main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv", "pred_G2b"),
    "PointNet: points + 19 geo": ("main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv", "pred_B_rerun_ens"),
    "GCAG: points + 19 geo": ("experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv", "pred_gcag_rerun_ens"),
    "U-Net, full dose map": ("experiments/07_q5_dense_unet/results/q5_unet_oof.csv", "pred_dense_ens"),
}
MAIN = "GCAG: points + 19 geo"
GCAG_REF = {"cover": 0.81, "near": 0.72, "caught": 20, "flagged": 40}


def quantile(v, q):
    """numpy's default (linear) quantile."""
    s = sorted(v)
    h = (len(s) - 1) * q
    lo = math.floor(h)
    return s[lo] + (h - lo) * (s[min(lo + 1, len(s) - 1)] - s[lo])


def wilson(k, n):
    if n == 0:
        return float("nan"), float("nan")
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def load():
    rows = sorted(csv.DictReader(open(ROOT.parent / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")),
                  key=lambda r: r["patient"])
    pats = [r["patient"] for r in rows]
    y = [float(r["co_dmean_gy"]) for r in rows]
    gap = [float(r["min_dist_mm"]) for r in rows]
    fold = [int(r["fold"]) for r in rows]
    preds = {}
    for name, (f, col) in SOURCES.items():
        d = {r["patient"]: r for r in csv.DictReader(open(ROOT / f))}
        assert all(abs(float(d[p]["co_dmean_gy"]) - v) < 1e-6 for p, v in zip(pats, y)), name
        preds[name] = [float(d[p][col]) for p in pats]
    return pats, y, gap, fold, preds


def bounds(pred, y, gap, fold, group, per_group):
    n = len(y)
    x = [math.asinh(g) for g in gap]
    ub = [0.0] * n
    for f in sorted(set(fold)):
        cal = [i for i in range(n) if fold[i] != f]
        te = [i for i in range(n) if fold[i] == f]
        r = {i: y[i] - pred[i] for i in cal}
        t = {i: math.log(abs(r[i]) + 1e-6) for i in cal}
        mx, mt = st.mean(x[i] for i in cal), st.mean(t[i] for i in cal)
        b = sum((x[i] - mx) * (t[i] - mt) for i in cal) / (sum((x[i] - mx) ** 2 for i in cal) + ALPHA)
        a = mt - b * mx
        sig = lambda i: math.exp(a + b * x[i])
        floor = 0.25 * st.median(sig(i) for i in cal)
        s = {i: max(sig(i), floor) for i in range(n)}
        keys = sorted(set(group)) if per_group else [None]
        for g in keys:
            cg = [i for i in cal if per_group is False or group[i] == g]
            tg = [i for i in te if per_group is False or group[i] == g]
            scores = sorted(r[i] / s[i] for i in cg)
            k = min(math.ceil(LEVEL * (len(scores) + 1)) - 1, len(scores) - 1)
            q = scores[k]
            for i in tg:
                ub[i] = pred[i] + q * s[i]
    return ub


def main(out):
    pats, y, gap, fold, preds = load()
    n = len(y)
    c1, c2 = quantile(gap, 1 / 3), quantile(gap, 2 / 3)
    group = ["Near" if g < c1 else ("Middle" if g < c2 else "Far") for g in gap]
    names = ("Near", "Middle", "Far")
    L = [f"Per-group flag check (v2, n = {n}). Distance thirds of min_dist: Near < {c1:.2f} mm, Middle < {c2:.2f}, Far. "
         f"n = " + ", ".join(f"{g} {group.count(g)}" for g in names) + ". Rule fixed before running (see docstring).", ""]
    res = {}
    for name, p in preds.items():
        res[name] = {}
        for ver, pg in (("plain", False), ("per-group", True)):
            ub = bounds(p, y, gap, fold, group, pg)
            cov = {g: [i for i in range(n) if group[i] == g] for g in names}
            row = {"All": sum(y[i] <= ub[i] for i in range(n)) / n}
            for g, idx in cov.items():
                row[g] = sum(y[i] <= ub[i] for i in idx) / len(idx)
                row[g + "_k"] = sum(y[i] <= ub[i] for i in idx)
                row[g + "_flag"] = len(idx) - row[g + "_k"]
            row["worst"] = max(abs(row[g] - LEVEL) for g in names)
            row["planflag"] = sum(y[i] > ub[i] for i in range(n))
            row["caught"] = sum(ub[i] > THR and y[i] > THR for i in range(n))
            row["warned"] = sum(ub[i] > THR for i in range(n))
            res[name][ver] = row

    g0 = res[MAIN]["plain"]
    sane = (abs(g0["All"] - GCAG_REF["cover"]) < 0.006 and abs(g0["Near"] - GCAG_REF["near"]) < 0.006
            and g0["caught"] == GCAG_REF["caught"] and g0["warned"] == GCAG_REF["flagged"])
    L.append(f"Sanity (GCAG plain vs warning_conformal_all.txt): coverage {g0['All']:.2f} (ref 0.81), Near "
             f"{g0['Near']:.2f} (ref 0.72), 4 Gy warning {g0['caught']}/26 caught, {g0['warned']} flagged (ref 20, 40) "
             f"-> {'OK' if sane else 'MISMATCH, STOP'}")
    if not sane:
        text = "\n".join(L)
        print(text)
        Path(out).write_text(text + "\n")
        sys.exit(1)

    L += ["", "== Coverage of the 80% line (share of plans at or below it); target 0.80",
          f"  {'model':34s} {'version':10s} {'All':>5s} {'Near':>5s} {'Middle':>7s} {'Far':>5s} {'worst gap':>10s} "
          f"{'plan flags':>11s} {'4 Gy warn':>10s}"]
    wins = 0
    for name in preds:
        for ver in ("plain", "per-group"):
            r = res[name][ver]
            L.append(f"  {name:34s} {ver:10s} {r['All']:5.2f} {r['Near']:5.2f} {r['Middle']:7.2f} {r['Far']:5.2f} "
                     f"{r['worst']:10.3f} {r['planflag']:4d} ({100 * r['planflag'] / n:2.0f}%) "
                     f"{r['caught']:3d}/26 of {r['warned']}")
        wins += res[name]["per-group"]["worst"] < res[name]["plain"]["worst"]

    L += ["", "== Wilson 95% interval of coverage per group (GCAG)"]
    for ver in ("plain", "per-group"):
        r = res[MAIN][ver]
        L.append(f"  {ver:10s} " + " | ".join(
            f"{g} {r[g]:.2f} [{wilson(r[g + '_k'], group.count(g))[0]:.2f}, {wilson(r[g + '_k'], group.count(g))[1]:.2f}]"
            for g in names))
    L += ["", "== Plan-check flags per group (planned > line), GCAG"]
    for ver in ("plain", "per-group"):
        r = res[MAIN][ver]
        L.append(f"  {ver:10s} " + ", ".join(f"{g} {r[g + '_flag']}/{group.count(g)}" for g in names))

    g_main = res[MAIN]["per-group"]["worst"] < res[MAIN]["plain"]["worst"]
    rate = res[MAIN]["per-group"]["planflag"] / n
    ok = g_main and wins >= 4 and 0.15 <= rate <= 0.25
    L += ["", f"== Verdict: worst-group gap smaller for GCAG: {'yes' if g_main else 'no'}; models improved: {wins}/5; "
              f"GCAG per-group flag rate {100 * rate:.0f}% -> " + ("ADOPT the per-group line" if ok else "KEEP the plain line")]
    text = "\n".join(L)
    print(text)
    Path(out).write_text(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent / "group_flag_check.txt"))
