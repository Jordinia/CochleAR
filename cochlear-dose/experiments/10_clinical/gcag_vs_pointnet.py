"""Head to head: every saved GCAG version vs PointNet (points + 19 geo), before and after planning.
(v2, saved out-of-fold predictions + saved 1 mm cubes, no training)

GCAG versions (all same folds and seeds; plain GCAG is identical in jobs 94, 105, 106/107, 108):
  plain (points + 19 geo), points only (job 94), improved and improved + MRI (job 105), + tumour summary only and
  + cochlea-point doses only (jobs 106/107), without geometric bias, distance-only edges, without 19 geo (job 108).

Rules fixed before running:
  Before planning (4 Gy warning): flag when the normalised conformal 80% upper bound > 4 Gy (warning_conformal.py).
    Primary: net benefit (pt 0.10-0.30) GCAG version - PointNet, paired bootstrap over patients (10,000 draws).
    Secondary: caught, flagged, AUC of P(>4 Gy).
  After planning (plan check with planted worse plans, plan_check_planted.py):
    Primary: AUC original vs planted at the 1.0 mm shift on all 142, score (planned - predicted)/sigma,
    GCAG version - PointNet, paired bootstrap (2000 draws).
    Secondary: every model cut at 27 false alarms on the original plans; caught overall and under 4 Gy.
  The main pair is plain GCAG vs PointNet. The other 8 versions are exploratory: with 8 comparisons per framing,
  about 0.4 "significant" results are expected by chance alone.

Usage: python experiments/10_clinical/gcag_vs_pointnet.py <out.txt>   (from the project folder)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import warning_conformal as w  # noqa: E402
import plan_check_planted as pp  # noqa: E402

SC = w.ROOT  # cochlear-dose/ folder (this was ROOT / "server_checks")
REF = "PointNet: points + 19 geo"
NFA = 27
VERSIONS = {  # name: (file, column)
    "GCAG plain (points + 19 geo)": ("experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv", "pred_gcag_rerun_ens"),
    "GCAG points only": ("main_method/results/gcag_l0_job94/gcag_l0_oof_predictions.csv", "pred_GCAG_L0_Rx_ens"),
    "GCAG improved": ("experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv", "pred_gcag_plus_ens"),
    "GCAG improved + MRI": ("experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv", "pred_gcag_plus_mri_ens"),
    "GCAG + tumour summary only": ("experiments/08_gcag_improved_mri/results/jobs106_107/gcag_v2_oof.csv", "pred_gcag_summary_only_ens"),
    "GCAG + cochlea-point doses only": ("experiments/08_gcag_improved_mri/results/jobs106_107/gcag_v2_oof.csv", "pred_gcag_pointdose_only_ens"),
    "GCAG without geometric bias": ("main_method/results/gcag_ablation_job108/gcag_v2_oof.csv", "pred_gcag_no_edge_bias_ens"),
    "GCAG distance-only edges": ("main_method/results/gcag_ablation_job108/gcag_v2_oof.csv", "pred_gcag_distance_only_ens"),
    "GCAG without 19 geo": ("main_method/results/gcag_ablation_job108/gcag_v2_oof.csv", "pred_gcag_no_geo_ens"),
}


def load():
    geo, base = w.load()
    preds = {REF: base[REF]}
    for name, (f, col) in VERSIONS.items():
        d = pd.read_csv(SC / f).set_index("patient").loc[geo.patient]
        assert np.allclose(d.co_dmean_gy.to_numpy(float), geo.co_dmean_gy.to_numpy(float), atol=1e-6), name
        preds[name] = d[col].to_numpy(float)
    assert np.allclose(preds["GCAG plain (points + 19 geo)"], base["GCAG: points + 19 geo"])
    return geo, preds


def ci(v):
    return f"[{np.quantile(v, .025):+.3f}, {np.quantile(v, .975):+.3f}]"


def main(out):
    geo, preds = load()
    y, gap, folds = geo.co_dmean_gy.to_numpy(float), geo.min_dist_mm.to_numpy(float), geo.fold.to_numpy(int)
    n = len(y)
    lab = y > w.THR
    B = {m: w.upper_bound(p, y, gap, folds) for m, p in preds.items()}   # (ub, p4, sigma)
    L = [f"n={n}  >4 Gy={lab.sum()}  reference: {REF}", "",
         "== MAE (Gy): " + " | ".join(f"{m} {np.abs(p - y).mean():.3f}" for m, p in preds.items()), ""]

    # ---------------- before planning
    rng = np.random.default_rng(42)
    idx = rng.integers(0, n, (10000, n))
    fl = {m: B[m][0] > w.THR for m in preds}
    nb = {m: w.net_benefit(fl[m], lab) for m in preds}
    L += ["== Before planning: 4 Gy warning (80% upper bound > 4 Gy)",
          f"{'model':34s} {'caught':>7s} {'flagged':>7s} {'NB':>6s} {'AUC P':>6s} | vs PointNet: net benefit (primary), caught, flagged, AUC P"]
    fr = fl[REF]
    nb_ref = np.array([w.net_benefit(fr[i], lab[i]) for i in idx])
    sub = idx[:2000]
    for m in preds:
        f = fl[m]
        row = f"{m:34s} {int((f & lab).sum()):4d}/26 {int(f.sum()):7d} {nb[m]:6.3f} {w.auc(B[m][1], lab):6.3f}"
        if m != REF:
            d_nb = np.array([w.net_benefit(f[i], lab[i]) for i in idx]) - nb_ref
            d_c = (f[idx] & lab[idx]).sum(1) - (fr[idx] & lab[idx]).sum(1)
            d_f = f[idx].sum(1) - fr[idx].sum(1)
            d_a = np.array([w.auc(B[m][1][i], lab[i]) - w.auc(B[REF][1][i], lab[i]) for i in sub if lab[i].any() and (~lab[i]).any()])
            row += (f" | {nb[m] - nb[REF]:+.3f} {ci(d_nb)} | {int((f & lab).sum() - (fr & lab).sum()):+d} "
                    f"[{np.quantile(d_c, .025):+.0f}, {np.quantile(d_c, .975):+.0f}] | {int(f.sum() - fr.sum()):+d} "
                    f"[{np.quantile(d_f, .025):+.0f}, {np.quantile(d_f, .975):+.0f}] | "
                    f"{w.auc(B[m][1], lab) - w.auc(B[REF][1], lab):+.3f} {ci(d_a)}")
        L.append(row)

    # ---------------- after planning
    delta, _ = pp.planted_shift(geo)
    j = pp.SHIFTS.index(1.0)
    yp = y + delta[:, j]
    u4 = yp <= 4

    def score(m, v, ii=slice(None)):
        return (v - preds[m][ii]) / B[m][2][ii]

    cut = {m: np.sort(score(m, y))[-NFA - 1] for m in preds}
    for m in preds:
        assert int((score(m, y) > cut[m]).sum()) == NFA, m
    boots = [rng.integers(0, n, n) for _ in range(2000)]
    aucs = {m: np.array([pp.auc(score(m, yp[i], i), score(m, y[i], i)) for i in boots]) for m in preds}
    catch = {m: score(m, yp) > cut[m] for m in preds}
    bidx = np.array(boots)
    L += ["", f"== After planning: planted worse plans, 1.0 mm shift ({u4.sum()} still <= 4 Gy); every model cut at {NFA} false alarms",
          f"{'model':34s} {'AUC':>6s} {'caught':>6s} {'under 4':>8s} | vs PointNet: AUC (primary), caught, caught under 4"]
    for m in preds:
        a = pp.auc(score(m, yp), score(m, y))
        c = catch[m]
        row = f"{m:34s} {a:6.3f} {int(c.sum()):6d} {int(c[u4].sum()):5d}/{u4.sum()}"
        if m != REF:
            cr = catch[REF]
            d_c = c[bidx].sum(1) - cr[bidx].sum(1)
            d_u = (c & u4)[bidx].sum(1) - (cr & u4)[bidx].sum(1)
            row += (f" | {a - pp.auc(score(REF, yp), score(REF, y)):+.3f} {ci(aucs[m] - aucs[REF])} | "
                    f"{int(c.sum() - cr.sum()):+d} [{np.quantile(d_c, .025):+.0f}, {np.quantile(d_c, .975):+.0f}] | "
                    f"{int((c & u4).sum() - (cr & u4).sum()):+d} [{np.quantile(d_u, .025):+.0f}, {np.quantile(d_u, .975):+.0f}]")
        L.append(row)

    txt = "\n".join(L)
    Path(out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gcag_vs_pointnet.txt")
