#!/usr/bin/env python3
"""4 Gy warning (before planning) with the per-group line vs the current line (v2, n = 142, saved predictions only).

Context: group_flag_check.py (2026-12-21 19:00) adopted the per-distance-group 80% line for the CochleAR plan check.
As a 4 Gy warning (warn when the line is above 4 Gy) it warned more patients, so it was parked for that use.

Pre-registered reading (written 2026-12-21, before running):
  Score: net benefit of "line > 4 Gy" as a warning for "planned dose > 4 Gy", averaged over threshold probabilities
  0.10, 0.11, ..., 0.30 (same as warning_conformal.py; perfect = 0.183).
  Use the per-group line for the warning only if its net benefit is at least as high for GCAG AND for at least 4 of
  the 5 models. Otherwise keep the current line for the warning.
  Reported, not part of the rule: caught / warned, sensitivity, specificity, and "cleared" (line <= 4 Gy) with misses
  (cleared but actually above 4 Gy).
Lines are built exactly as in group_flag_check.py (imported from it; its sanity check reproduces warning_conformal).

Usage: python experiments/10_clinical/warning_group_check.py [out.txt]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from group_flag_check import MAIN, THR, bounds, load, quantile  # noqa: E402

PTS = [round(0.10 + 0.01 * i, 2) for i in range(21)]


def net_benefit(flag, lab):
    n = len(lab)
    tp = sum(f and l for f, l in zip(flag, lab)) / n
    fp = sum(f and not l for f, l in zip(flag, lab)) / n
    return sum(tp - fp * t / (1 - t) for t in PTS) / len(PTS)


def main(out):
    pats, y, gap, fold, preds = load()
    n = len(y)
    c1, c2 = quantile(gap, 1 / 3), quantile(gap, 2 / 3)
    group = ["Near" if g < c1 else ("Middle" if g < c2 else "Far") for g in gap]
    lab = [v > THR for v in y]
    L = [f"4 Gy warning: current vs per-group 80% line (v2, n = {n}, above 4 Gy = {sum(lab)}). "
         f"Rule fixed before running (see docstring). Perfect net benefit = {net_benefit(lab, lab):.3f}", "",
         f"  {'model':34s} {'line':10s} {'net benefit':>11s} {'caught':>7s} {'warned':>7s} {'sens':>5s} {'spec':>5s} "
         f"{'cleared (missed)':>17s}"]
    wins, nb = 0, {}
    for name, p in preds.items():
        for ver, pg in (("current", False), ("per-group", True)):
            ub = bounds(p, y, gap, fold, group, pg)
            warn = [u > THR for u in ub]
            tp = sum(w and l for w, l in zip(warn, lab))
            fp = sum(w and not l for w, l in zip(warn, lab))
            cleared = n - sum(warn)
            missed = sum((not w) and l for w, l in zip(warn, lab))
            nb[(name, ver)] = net_benefit(warn, lab)
            L.append(f"  {name:34s} {ver:10s} {nb[(name, ver)]:11.3f} {tp:4d}/{sum(lab):<2d} {sum(warn):7d} "
                     f"{tp / sum(lab):5.2f} {1 - fp / (n - sum(lab)):5.2f} {cleared:9d} ({missed})")
        wins += nb[(name, "per-group")] >= nb[(name, "current")]
    g_ok = nb[(MAIN, "per-group")] >= nb[(MAIN, "current")]
    verdict = "USE the per-group line for the warning" if (g_ok and wins >= 4) else "KEEP the current line for the warning"
    L += ["", f"== Verdict: GCAG per-group >= current: {'yes' if g_ok else 'no'} "
              f"({nb[(MAIN, 'per-group')]:.3f} vs {nb[(MAIN, 'current')]:.3f}); models not worse: {wins}/5 -> {verdict}"]
    text = "\n".join(L)
    print(text)
    Path(out).write_text(text + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent / "warning_group_check.txt"))
