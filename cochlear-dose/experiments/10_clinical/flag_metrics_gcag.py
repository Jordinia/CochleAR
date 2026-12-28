"""Clinical >4 Gy flag metrics for GCAG L0 (job 94) vs B, G2b, G3 from OOF predictions (no retraining).

Usage: python flag_metrics_gcag.py <gcag_l0_oof_predictions.csv>
"""
import csv
import sys

import numpy as np

THR = 4.0
N_BOOT = 10000
rng = np.random.default_rng(42)

rows = list(csv.DictReader(open(sys.argv[1])))
y = np.array([float(r["co_dmean_gy"]) for r in rows])
lab = np.array([int(float(r["exceed_4gy"])) for r in rows])
fold = np.array([int(float(r["fold"])) for r in rows])
assert (lab == (y > THR)).all(), "exceed_4gy label disagrees with co_dmean_gy > 4"

cols = {r: None for r in rows[0].keys()}
want = {"G2b": "pred_G2b", "G3": "pred_G3", "B": "pred_B_job92_ens", "GCAG": "pred_GCAG_L0_FGEOM_ens"}
for k, c in list(want.items()):
    if c not in cols:
        cand = [x for x in cols if x.startswith(c.replace("_ens", "")) and x.endswith("_ens")]
        assert cand, f"missing column for {k}: {c}; have {list(cols)}"
        want[k] = cand[0]
P = {k: np.array([float(r[c]) for r in rows]) for k, c in want.items()}
print("columns used:", want)
print(f"n={len(y)}  >4 Gy={lab.sum()}  folds={sorted(set(fold))}\n")


def auc(score, l):
    pos, neg = score[l == 1], score[l == 0]
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return gt / (len(pos) * len(neg))


def boot_idx():
    return rng.integers(0, len(y), (N_BOOT, len(y)))


IDX = boot_idx()

# 1. AUC with CI and paired differences
print("== 1. AUC for >4 Gy (95% bootstrap CI) ==")
aucs_b = {}
for k, p in P.items():
    b = np.array([auc(p[i], lab[i]) for i in IDX])
    aucs_b[k] = b
    print(f"{k:4s} AUC={auc(p, lab):.3f} [{np.quantile(b, .025):.3f}, {np.quantile(b, .975):.3f}]")
for ref in ("G2b", "G3", "B"):
    d = aucs_b["GCAG"] - aucs_b[ref]
    print(f"GCAG - {ref}: {auc(P['GCAG'], lab) - auc(P[ref], lab):+.3f} [{np.quantile(d, .025):+.3f}, {np.quantile(d, .975):+.3f}]")


def confusion(flag, l):
    tp = int((flag & (l == 1)).sum()); fn = int((~flag & (l == 1)).sum())
    fp = int((flag & (l == 0)).sum()); tn = int((~flag & (l == 0)).sum())
    return tp, fn, fp, tn


# 2. Fixed 4 Gy cutoff vs cutoff tuned for >=90% sensitivity (chosen without the test fold's labels)
print("\n== 2. Flag rule: predicted dose >= cutoff ==")
print("   (tuned cutoff: per test fold, highest cutoff giving >=90% sensitivity on the other 4 folds' OOF predictions)")
for k, p in P.items():
    tp, fn, fp, tn = confusion(p > THR, lab)
    print(f"{k:4s} fixed 4.0 Gy : caught {tp}/{tp+fn}  sens={tp/(tp+fn):.2f} spec={tn/(tn+fp):.2f} flagged={tp+fp}")
    flag = np.zeros(len(y), bool); cuts = []
    for f in sorted(set(fold)):
        tr = fold != f
        pos = np.sort(p[tr & (lab == 1)])
        k90 = int(np.floor(0.10 * len(pos)))  # allow up to 10% of positives below cutoff
        cut = pos[k90]
        cuts.append(cut)
        flag[fold == f] = p[fold == f] >= cut
    tp, fn, fp, tn = confusion(flag, lab)
    print(f"{'':4s} tuned (cut {min(cuts):.2f}-{max(cuts):.2f} Gy): caught {tp}/{tp+fn}  sens={tp/(tp+fn):.2f} "
          f"spec={tn/(tn+fp):.2f} flagged={tp+fp}/{len(y)} PPV={tp/max(tp+fp,1):.2f}  missed={fn}")

# 3. Three-zone triage with split-conformal intervals (residuals from the other 4 folds)
print("\n== 3. Three-zone triage (split conformal, |residual| quantile from other folds) ==")
for alpha in (0.10, 0.20):
    print(f"-- {int((1-alpha)*100)}% intervals --")
    for k, p in P.items():
        lo = np.empty(len(y)); hi = np.empty(len(y)); qs = []
        for f in sorted(set(fold)):
            tr = fold != f
            r = np.sort(np.abs(y[tr] - p[tr]))
            n = len(r)
            q = r[min(int(np.ceil((n + 1) * (1 - alpha))) - 1, n - 1)]
            qs.append(q)
            lo[fold == f] = p[fold == f] - q
            hi[fold == f] = p[fold == f] + q
        cover = ((y >= lo) & (y <= hi)).mean()
        clear_lo = hi < THR; clear_hi = lo > THR; unc = ~clear_lo & ~clear_hi
        missed = int((clear_lo & (lab == 1)).sum())
        false_hi = int((clear_hi & (lab == 0)).sum())
        print(f"{k:4s} half-width {min(qs):.2f}-{max(qs):.2f} Gy, coverage {cover:.2f} | "
              f"clearly <4: {clear_lo.sum():3d} (missed >4 Gy: {missed}) | "
              f"uncertain: {unc.sum():3d} (of which >4 Gy: {int((unc & (lab==1)).sum())}) | "
              f"clearly >4: {clear_hi.sum():2d} (wrong: {false_hi})")

# 4. Calibration
print("\n== 4. Calibration: actual = a + b * predicted (ideal a=0, b=1) ==")
for k, p in P.items():
    b, a = np.polyfit(p, y, 1)
    print(f"{k:4s} intercept={a:+.2f} slope={b:.2f}  mean pred={p.mean():.2f} vs mean actual={y.mean():.2f}")
    bins = np.quantile(p, [0, .2, .4, .6, .8, 1.0])
    parts = []
    for i in range(5):
        m = (p >= bins[i]) & (p <= bins[i + 1]) if i == 4 else (p >= bins[i]) & (p < bins[i + 1])
        parts.append(f"{p[m].mean():.2f}->{y[m].mean():.2f}")
    print(f"{'':4s} quintiles (pred->actual): " + "  ".join(parts))
