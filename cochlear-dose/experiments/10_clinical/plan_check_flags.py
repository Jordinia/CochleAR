"""Plan-check framing (after planning): flag a finished plan when its planned cochlear mean dose is above the model's
per-patient normalised conformal 80% upper bound for that anatomy (same bound as warning_conformal.py).
No retraining; saved out-of-fold predictions only.

Usage: python experiments/10_clinical/plan_check_flags.py <out.txt>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import warning_conformal as w  # noqa: E402


def main(out):
    geo, preds = w.load()
    y, gap, folds = geo.co_dmean_gy.to_numpy(), geo.min_dist_mm.to_numpy(), geo.fold.to_numpy()
    hi, near = y > 4, gap < np.quantile(gap, 1 / 3)
    pats = geo.patient.to_numpy()
    L = ["Flag = planned cochlear mean dose above the 80% upper bound expected for this anatomy", ""]
    for n, p in preds.items():
        ub = w.upper_bound(p, y, gap, folds)[0]
        fl = y > ub
        L.append(f"{n:34s} flagged {fl.sum():3d}/142 | above 4 Gy among flagged {(fl & hi).sum():2d} (of 26) | "
                 f"near {(fl & near).sum():2d} | median excess {np.median((y - ub)[fl]):.2f} Gy")
        L.append(f"{'':34s} flagged plans: {', '.join(pats[fl])}")
    txt = "\n".join(L)
    Path(out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "plan_check_flags.txt")
