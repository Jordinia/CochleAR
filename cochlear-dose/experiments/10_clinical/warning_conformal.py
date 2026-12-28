"""4 Gy warning with a normalised conformal 80% upper bound (Lichun's selected rule), applied the same way to every
model's saved out-of-fold predictions. No retraining.

Rule (fixed before running, following Lichun's report, sections 4.1 and 4.5):
  - For each test fold, the calibration set is the other 4 folds' out-of-fold predictions (Lichun used nested inner
    folds; this is the simpler outer-fold version, so numbers can differ slightly from his).
  - Error scale sigma(x): ridge regression of log|residual| on asinh(tumour-cochlea gap) fitted on the calibration set,
    floored at 0.25 x its median. (asinh instead of log so overlapping tumours with gap <= 0 are allowed.)
  - Score s = (actual - predicted) / sigma. One-sided 80% upper bound = predicted + q * sigma(x), q = the
    ceil(0.8 * (n + 1))-th smallest calibration score.
  - Flag when the upper bound > 4 Gy.
  - Net benefit = TP/N - FP/N * pt / (1 - pt), averaged over threshold probabilities pt = 0.10, 0.11, ..., 0.30.
  - Also: P(dose > 4 Gy) from the conformal predictive distribution, and its net benefit when flagging P > pt.
Primary comparison (fixed before running): each deep learning model vs the Gaussian process (19 geo) on the
fixed-rule net benefit, paired bootstrap over patients (10,000 draws).

Usage: python warning_conformal.py <out.txt>   (run from the project folder; reads the saved OOF files)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[2]
THR, LEVEL, N_BOOT = 4.0, 0.80, 10000
PTS = np.round(np.arange(0.10, 0.3001, 0.01), 2)

SOURCES = {  # name: (file, column)
    "Gaussian process (19 geo)": ("main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv", "pred_G3"),
    "Elastic Net, normalized (19 geo)": ("main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv", "pred_G2b"),
    "PointNet: points + 19 geo": ("main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv", "pred_B_rerun_ens"),
    "GCAG: points + 19 geo": ("experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv", "pred_gcag_rerun_ens"),
    "U-Net, full dose map": ("experiments/07_q5_dense_unet/results/q5_unet_oof.csv", "pred_dense_ens"),
}
REF = "Gaussian process (19 geo)"


def load():
    geo = pd.read_csv(ROOT.parent / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")
    geo = geo.sort_values("patient").reset_index(drop=True)
    preds = {}
    for name, (f, col) in SOURCES.items():
        d = pd.read_csv(ROOT / f).set_index("patient").loc[geo["patient"]]
        assert np.allclose(d["co_dmean_gy"].to_numpy(float), geo["co_dmean_gy"].to_numpy(float), atol=1e-6), name
        preds[name] = d[col].to_numpy(float)
    return geo, preds


def upper_bound(pred, y, gap, folds):
    """Per-patient normalised conformal upper bound, P(>4 Gy), sigma; calibration = other folds."""
    n = len(y)
    ub, p4, sig = np.empty(n), np.empty(n), np.empty(n)
    x = np.arcsinh(gap)[:, None]
    for f in np.unique(folds):
        cal, te = folds != f, folds == f
        r = y[cal] - pred[cal]
        model = Ridge(alpha=1.0).fit(x[cal], np.log(np.abs(r) + 1e-6))
        s_cal = np.exp(model.predict(x[cal]))
        floor = 0.25 * np.median(s_cal)
        s_cal = np.maximum(s_cal, floor)
        s_te = np.maximum(np.exp(model.predict(x[te])), floor)
        scores = np.sort(r / s_cal)
        k = int(np.ceil(LEVEL * (len(scores) + 1))) - 1
        q = scores[min(k, len(scores) - 1)]
        ub[te] = pred[te] + q * s_te
        sig[te] = s_te
        need = (THR - pred[te]) / s_te                        # score needed to exceed 4 Gy
        p4[te] = ((scores[None, :] > need[:, None]).sum(axis=1) + 0.5) / (len(scores) + 1)
    return ub, p4, sig


def net_benefit(flag, lab, pts=PTS):
    n = len(lab)
    tp = (flag & lab).sum() / n
    fp = (flag & ~lab).sum() / n
    return float(np.mean(tp - fp * pts / (1 - pts)))


def nb_prob(p4, lab, pts=PTS):
    n = len(lab)
    return float(np.mean([((p4 > t) & lab).sum() / n - ((p4 > t) & ~lab).sum() / n * t / (1 - t) for t in pts]))


def auc(score, lab):
    pos, neg = score[lab], score[~lab]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def main(out_path):
    geo, preds = load()
    y = geo["co_dmean_gy"].to_numpy(float)
    gap = geo["min_dist_mm"].to_numpy(float)
    folds = geo["fold"].to_numpy(int)
    lab = y > THR
    near = gap < np.quantile(gap, 1 / 3)
    lines = [f"n={len(y)}  >4 Gy={lab.sum()}  rule: normalised conformal {int(LEVEL * 100)}% upper bound > 4 Gy; "
             f"net benefit averaged over pt {PTS[0]:.2f}-{PTS[-1]:.2f}", ""]
    res, flags = {}, {}
    hdr = f"{'model':34s} {'MAE':>6s} {'caught':>7s} {'flagged':>8s} {'sens':>5s} {'spec':>5s} {'PPV':>5s} " \
          f"{'cover':>6s} {'cov near':>8s} {'cov >4':>7s} {'NB rule':>8s} {'NB P>pt':>8s} {'AUC P':>6s}"
    lines.append(hdr)
    for name, p in preds.items():
        ub, p4, sig = upper_bound(p, y, gap, folds)
        fl = ub > THR
        flags[name] = (fl, p4)
        tp, fp = int((fl & lab).sum()), int((fl & ~lab).sum())
        r = {"mae": float(np.abs(p - y).mean()), "caught": tp, "flagged": int(fl.sum()), "sens": tp / lab.sum(),
             "spec": 1 - fp / (~lab).sum(), "ppv": tp / max(fl.sum(), 1), "cover": float((y <= ub).mean()),
             "cover_near": float((y[near] <= ub[near]).mean()), "cover_gt4": float((y[lab] <= ub[lab]).mean()),
             "nb_rule": net_benefit(fl, lab), "nb_prob": nb_prob(p4, lab), "auc_p": auc(p4, lab),
             "nb_raw": net_benefit(p > THR, lab)}
        res[name] = r
        lines.append(f"{name:34s} {r['mae']:6.3f} {tp:4d}/{lab.sum():<2d} {r['flagged']:4d} ({100 * r['flagged'] / len(y):2.0f}%)"
                     f" {r['sens']:5.2f} {r['spec']:5.2f} {r['ppv']:5.2f} {r['cover']:6.2f} {r['cover_near']:8.2f} "
                     f"{r['cover_gt4']:7.2f} {r['nb_rule']:8.3f} {r['nb_prob']:8.3f} {r['auc_p']:6.3f}")
    lines += ["", "raw prediction > 4 Gy, net benefit: " + ", ".join(f"{k} {v['nb_raw']:.3f}" for k, v in res.items()),
              "perfect classifier net benefit: %.3f" % net_benefit(lab, lab), ""]

    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(y), (N_BOOT, len(y)))
    lines.append(f"== Paired bootstrap vs {REF} (positive = better than the Gaussian process), {N_BOOT} draws")
    fr, _ = flags[REF]
    for name in preds:
        if name == REF:
            continue
        fm, _ = flags[name]
        d = np.array([net_benefit(fm[i], lab[i]) - net_benefit(fr[i], lab[i]) for i in idx])
        df = np.array([fm[i].sum() - fr[i].sum() for i in idx])
        dc = np.array([(fm[i] & lab[i]).sum() - (fr[i] & lab[i]).sum() for i in idx])
        lines.append(f"  {name:34s} net benefit {res[name]['nb_rule'] - res[REF]['nb_rule']:+.3f} "
                     f"[{np.quantile(d, .025):+.3f}, {np.quantile(d, .975):+.3f}] | flagged "
                     f"{res[name]['flagged'] - res[REF]['flagged']:+d} [{np.quantile(df, .025):+.0f}, {np.quantile(df, .975):+.0f}]"
                     f" | caught {res[name]['caught'] - res[REF]['caught']:+d} [{np.quantile(dc, .025):+.0f}, {np.quantile(dc, .975):+.0f}]")
    both = [n for n in preds if n != REF]
    lines += ["", "== Who gets flagged: high-dose patients missed by each rule"]
    pats = geo["patient"].to_numpy()
    for name in preds:
        fl, _ = flags[name]
        lines.append(f"  {name:34s} missed: {', '.join(pats[lab & ~fl]) or 'none'}")
    txt = "\n".join(lines)
    Path(out_path).write_text(txt + "\n")
    pd.DataFrame(res).T.to_csv(Path(out_path).with_suffix(".csv"))
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "warning_conformal.txt")
