"""Before-planning framing: how solid is the 4 Gy warning? (v2, saved predictions + saved cubes, no training)

Warning = per-patient normalised conformal 80% upper bound > 4 Gy (same rule as warning_conformal.py). Flags stay
fixed; only the "truth" or the confidence signal changes.

Part 1, label robustness (is a miss real, or is the patient on the 4 Gy line within label noise?)
  - Outline effect per patient: d = cochlear mean on the T2-outline cube (job 98) - on the T1-outline cube (job 99),
    same 1 mm resampling, so d is only the outline difference. VS-SEG-037 (broken T2 dose) gets d = 0.
  - (a) Real second label: y_T2 = y + d. Recompute caught / sensitivity / specificity.
  - (b) Monte Carlo, 2000 draws: y + d*, where d* is drawn from the same distance group's d values (Near / middle /
    far tertiles of min distance) with a random sign. Report median and 95% range of caught, sensitivity, specificity.
  - Borderline = |y - 4| below the 95th percentile of |d| in the patient's distance group.

Part 2, confidence signals (does a signal from inside the model say when it is wrong?)
  Signals: PointNet 5-seed spread, GCAG 5-seed spread, GCAG attention entropy (256 tumour points, seed-averaged),
  and the conformal error scale sigma (distance-based, the reference).
  Rule fixed before running: a signal counts as a confidence measure only if its Spearman rho with |error| is
  positive with a 95% bootstrap CI above 0 overall AND positive within the Near group. Within-group rhos show whether
  it adds anything beyond distance.

Usage: python experiments/10_clinical/warning_robustness.py <out.txt>   (from the project folder)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import warning_conformal as w  # noqa: E402

ROOT = w.ROOT
SC = ROOT  # cochlear-dose/ folder (this was ROOT / "server_checks")
N_MC, N_BOOT = 2000, 2000


def outline_diff(pats):
    a2 = pd.read_csv(SC / "experiments/06_q5_dose_map_feasibility/results/t2_outlines_job98/q5_patient_audit.csv").set_index("patient").loc[pats, "cmean_cube"]
    a1 = pd.read_csv(SC / "experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_patient_audit.csv").set_index("patient").loc[pats, "cmean_cube"]
    d = (a2 - a1).to_numpy(float).copy()
    bad = ~np.isfinite(d)
    d[bad] = 0.0
    return d, list(np.asarray(pats)[bad])


def gcag_signals(pats):
    """GCAG seed spread and attention entropy, matched to patients through the saved predictions."""
    oof = pd.read_csv(SC / "experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv")
    order = oof["patient"].to_numpy()
    seeds = oof[[f"pred_gcag_rerun_s{i}" for i in range(5)]].to_numpy(float)
    attn = np.full((len(order), 256), np.nan)
    for f in range(5):
        z = np.load(SC / f"experiments/08_gcag_improved_mri/results/job105/gcag_v2_part_gcag_rerun_f{f}.npz")
        assert np.allclose(z["preds"], seeds[z["te"]], atol=1e-5), f"fold {f}: part file order != oof csv order"
        attn[z["te"]] = z["attn"]
    assert np.isfinite(attn).all()
    a = attn / attn.sum(1, keepdims=True)
    ent = -(a * np.log(a + 1e-12)).sum(1)
    s = pd.DataFrame({"spread": seeds.std(1, ddof=1), "entropy": ent}, index=order).loc[pats]
    return s["spread"].to_numpy(), s["entropy"].to_numpy()


def rates(flag, lab):
    tp = int((flag & lab).sum())
    return tp, tp / max(lab.sum(), 1), 1 - (flag & ~lab).sum() / max((~lab).sum(), 1)


def boot_rho(x, e, rng):
    n = len(x)
    r = [spearmanr(x[i], e[i])[0] for i in (rng.integers(0, n, n) for _ in range(N_BOOT))]
    return np.quantile(r, [0.025, 0.975])


def main(out):
    geo, preds = w.load()
    pats = geo.patient.to_numpy()
    y, gap, folds = geo.co_dmean_gy.to_numpy(float), geo.min_dist_mm.to_numpy(float), geo.fold.to_numpy(int)
    lab = y > w.THR
    t1, t2 = np.quantile(gap, [1 / 3, 2 / 3])
    grp = np.where(gap < t1, 0, np.where(gap < t2, 1, 2))
    gname = ["Near", "middle", "far"]
    rng = np.random.default_rng(7)

    ub, sig = {}, {}
    for n, p in preds.items():
        u, _, s = w.upper_bound(p, y, gap, folds)
        ub[n], sig[n] = u, s
    flags = {n: ub[n] > w.THR for n in preds}

    d, no_t2 = outline_diff(pats)
    L = [f"n={len(y)}  >4 Gy={lab.sum()}  warning = 80% upper bound > 4 Gy (flags fixed)",
         f"outline difference d = T2-cube - T1-cube cochlear mean; set to 0 for {no_t2}",
         "mean |d| by group: " + " | ".join(f"{gname[g]} {np.abs(d[grp == g]).mean():.2f}" for g in range(3)) + " Gy", ""]

    # ---- Part 1a: real second label
    yT2 = y + d
    labT2 = yT2 > w.THR
    flips = pats[lab != labT2]
    L.append(f"== Part 1a: T2-outline label. >4 Gy: {lab.sum()} (T1) vs {labT2.sum()} (T2); "
             f"status flips for {len(flips)}: {', '.join(f'{p} ({y[pats == p][0]:.2f}->{yT2[pats == p][0]:.2f})' for p in flips) or 'none'}")
    L.append(f"{'model':34s} {'caught T1':>10s} {'sens':>5s} {'spec':>5s} | {'caught T2':>10s} {'sens':>5s} {'spec':>5s}")
    for n in preds:
        a, b = rates(flags[n], lab), rates(flags[n], labT2)
        L.append(f"{n:34s} {a[0]:5d}/{lab.sum():<4d} {a[1]:5.2f} {a[2]:5.2f} | {b[0]:5d}/{labT2.sum():<4d} {b[1]:5.2f} {b[2]:5.2f}")

    # ---- Part 1b: Monte Carlo label noise
    pools = [d[grp == g] for g in range(3)]
    sims = {n: [] for n in preds}
    npos = []
    for _ in range(N_MC):
        noise = np.array([rng.choice(pools[g]) for g in grp]) * rng.choice([-1, 1], len(y))
        lb = (y + noise) > w.THR
        npos.append(lb.sum())
        for n in preds:
            sims[n].append(rates(flags[n], lb))
    q = lambda v: f"{np.median(v):.2f} [{np.quantile(v, .025):.2f}, {np.quantile(v, .975):.2f}]"
    L += ["", f"== Part 1b: label noise drawn from each distance group's outline differences ({N_MC} draws)",
          f"patients > 4 Gy per draw: median {np.median(npos):.0f} [{np.quantile(npos, .025):.0f}, {np.quantile(npos, .975):.0f}]",
          f"{'model':34s} {'caught':>16s} {'sensitivity':>20s} {'specificity':>20s}"]
    for n in preds:
        s = np.array(sims[n])
        L.append(f"{n:34s} {np.median(s[:, 0]):5.0f} [{np.quantile(s[:, 0], .025):.0f}, {np.quantile(s[:, 0], .975):.0f}]"
                 f"   {q(s[:, 1]):>20s} {q(s[:, 2]):>20s}")

    band = np.array([np.quantile(np.abs(pools[g]), 0.95) for g in range(3)])[grp]
    border = np.abs(y - w.THR) < band
    L += ["", f"borderline (|y - 4| < group 95th pct |d|: " + ", ".join(f"{gname[g]} {np.quantile(np.abs(pools[g]), .95):.2f}"
          for g in range(3)) + f" Gy): {border.sum()} patients, {(border & lab).sum()} of them > 4 Gy",
          "missed > 4 Gy patients per model (* = borderline):"]
    for n in preds:
        m = lab & ~flags[n]
        L.append(f"  {n:34s} " + ", ".join(f"{p} {v:.2f}{'*' if b else ''}" for p, v, b in zip(pats[m], y[m], border[m])))

    # ---- Part 2: confidence signals
    sp_pn = pd.read_csv(SC / "main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv").set_index("patient").loc[pats, "std_B_rerun_seeds"].to_numpy(float)
    sp_gc, ent = gcag_signals(pats)
    e_pn = np.abs(preds["PointNet: points + 19 geo"] - y)
    e_gc = np.abs(preds["GCAG: points + 19 geo"] - y)
    tests = [("PointNet seed spread", sp_pn, e_pn), ("PointNet conformal sigma (ref)", sig["PointNet: points + 19 geo"], e_pn),
             ("GCAG seed spread", sp_gc, e_gc), ("GCAG attention entropy", ent, e_gc),
             ("GCAG conformal sigma (ref)", sig["GCAG: points + 19 geo"], e_gc)]
    L += ["", "== Part 2: does the signal track |error|? Spearman rho, 95% bootstrap CI; rule: CI > 0 overall and rho > 0 in Near",
          f"{'signal':32s} {'all':>6s} {'95% CI':>17s} {'Near':>6s} {'middle':>7s} {'far':>6s}  verdict"]
    for name, x, e in tests:
        r = spearmanr(x, e)[0]
        lo, hi = boot_rho(x, e, rng)
        rg = [spearmanr(x[grp == g], e[grp == g])[0] for g in range(3)]
        ok = lo > 0 and rg[0] > 0
        L.append(f"{name:32s} {r:+6.2f} [{lo:+.2f}, {hi:+.2f}] {rg[0]:+6.2f} {rg[1]:+7.2f} {rg[2]:+6.2f}  "
                 f"{'counts' if ok else 'does not count'}")
    L.append(f"(reference: seed spread median PointNet {np.median(sp_pn):.3f} Gy, GCAG {np.median(sp_gc):.3f} Gy; "
             f"attention entropy median {np.median(ent):.2f} of max {np.log(256):.2f})")

    txt = "\n".join(L)
    Path(out).write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "warning_robustness.txt")
