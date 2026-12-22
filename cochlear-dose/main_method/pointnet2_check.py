#!/usr/bin/env python3
"""PointNet++ vs our PointNet: does a newer, hierarchical point network help? (v2, n = 142)

Why: a reviewer may ask why we use PointNet (2017) and not a newer point network. PointNet++ (Qi et al. 2017,
arXiv 1706.02413) adds what PointNet lacks: local neighbourhoods, learned in layers. This tests it on our data with
everything else held fixed.

Same as "PointNet: points + 19 geo" (job 93, pointnet_l0_check.train_one_fold_seed), only the network changes:
  inputs   job 92 point clouds (256 tumour surface points within 10 mm of the cochlea + 64 cochlea points, 8 features
           each: xyz, normal, curvature, tumour/cochlea flag) + the 19 geometry features incl. Rx
  training identical recipe and code path: L1 on dose / Rx, AdamW 1e-3 / wd 1e-3, batch 16, <= 300 epochs,
           patience 30 on a 20% inner split, +/-10 deg rotation + 0.2 mm jitter, scaling fitted on inner-train,
           5 seeds per fold with seed 100 * fold + s + 42 (the same seeds as PointNet), frozen v2 folds
  network  PointNet++ single-scale grouping (SSG), pure PyTorch:
             SA1: 64 centres by farthest-point sampling, 16 nearest neighbours each, relative xyz + 8 features
                  -> shared MLP (32, 64) -> max over the group
             SA2: 16 centres from those 64, 8 nearest neighbours, relative xyz + 64 -> MLP (64, 128) -> max
             SA3: all 16 centres, xyz + 128 -> MLP (128) -> max over the set
             head: identical to PointNet (128 + 19 -> 64 -> dropout 0.3 -> 1)
           k-nearest-neighbour grouping (the paper's alternative to ball query) keeps it independent of the mm scale.

Pre-registered reading (written 2026-12-21, before any run). diff = PointNet++ minus PointNet (job 93
pred_B_rerun_ens; negative = PointNet++ better), paired patient bootstrap 10,000 draws, seed 42; groups All (142),
Near (min_dist < 1.83 mm, 43), above 4 Gy (26):
  - "PointNet++ helps"  if the All 95% CI upper bound < 0.
  - "Subgroup win"      if Near or above-4-Gy upper bound < 0 while the All diff <= +0.01 Gy.
  - Otherwise "no detectable difference" (Q2: about 0.06 Gy overall is detectable).
  Also reported: the same against GCAG (job 105) and the Gaussian process (job 93), single-seed spread, parameters.

Usage (see pointnet2_check.slurm): --selftest; workers with --folds F --no-analyse; then --merge-only.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
import pointnet_l0_check as p0  # noqa: E402
from cochlear_dose.baselines import F_GEOM  # noqa: E402
from cochlear_dose.stats import paired_bootstrap_ci  # noqa: E402

N_SEEDS = 5
N_BOOT = 10000
BOOT_SEED = 42
NEAR_CUT = 1.83
POINTNET_REF = 0.57277   # job 93 pred_B_rerun_ens
from cochlear_dose.models.pointnet2 import GLOBAL_MLP, SA, make_pointnet2_class  # moved unchanged to cochlear_dose/models/pointnet2.py


def load_data(repo, clouds_npz, limit=0):
    import pandas as pd
    sys.path.insert(0, str(repo / "scripts"))
    import reproduce_geometry_baselines as rgb
    df = rgb.ensure_engineered_features(pd.read_csv(repo / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv"))
    df = df.sort_values("patient").reset_index(drop=True)
    cz = np.load(clouds_npz, allow_pickle=True)
    assert [str(p) for p in cz["patients"]] == list(df["patient"]), "patient order differs from the point clouds"
    n = limit or len(df)
    rx = df["rx_gy"].to_numpy(float)[:n]
    y = df["co_dmean_gy"].to_numpy(float)[:n]
    return {"patients": list(df["patient"])[:n], "folds": df["fold"].to_numpy(int)[:n],
            "points": cz["points"][:n].astype(np.float32), "glob": df[F_GEOM].to_numpy(np.float32)[:n],
            "y": y, "rx": rx, "y_norm": y / rx, "min_dist": df["min_dist_mm"].to_numpy(float)[:n], "n": n}


def run_folds(data, run_folds, n_seeds, device, max_epochs, patience, out):
    p0.make_pointnet_class = make_pointnet2_class          # same training code, PointNet++ network
    folds = data["folds"]
    for f in run_folds:
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        preds, log = np.full((len(te), n_seeds), np.nan), []
        for s in range(n_seeds):
            t0, seed = time.time(), 100 * f + s + 42
            r = p0.train_one_fold_seed(data["points"], data["glob"], data["y_norm"], data["rx"], tr, te,
                                       data["min_dist"], seed=seed, device=device, max_epochs=max_epochs,
                                       patience=patience)
            preds[:, s] = r["te_pred_gy"]
            if out is not None:
                p0.save_checkpoint(out / "weights", "pointnet2", f, s, r, F_GEOM)
            row = {"fold": f, "seed": seed, "best_epoch": r["best_epoch"], "n_params": r["n_params"],
                   "test_mae_gy": round(float(np.abs(r["te_pred_gy"] - data["y"][te]).mean()), 4),
                   "inner_val_mae_gy": round(r["inner_val_mae_gy"], 4), "sec": round(time.time() - t0, 1)}
            log.append(row)
            print(json.dumps(row), flush=True)
        if out is not None:
            np.savez(out / f"pointnet2_part_f{f}.npz", te=te, preds=preds, log=np.array(json.dumps(log)))
    print("Parts saved.", flush=True)


def analyse(data, out, baseline_csv, gcag_csv):
    import pandas as pd
    n, y = data["n"], data["y"]
    preds, logs = np.full((n, N_SEEDS), np.nan), []
    for f in range(5):
        fp = out / f"pointnet2_part_f{f}.npz"
        if not fp.exists():
            raise SystemExit(f"Cannot analyse: missing {fp.name}")
        z = np.load(fp)
        if z["preds"].shape[1] != N_SEEDS:
            raise SystemExit(f"Cannot analyse: {fp.name} has {z['preds'].shape[1]} seeds, expected {N_SEEDS}")
        preds[z["te"]] = z["preds"]
        logs += json.loads(str(z["log"]))
    assert np.isfinite(preds).all()
    ens = preds.mean(axis=1)
    pats = data["patients"]
    base = pd.read_csv(baseline_csv).set_index("patient").loc[pats]
    gc = pd.read_csv(gcag_csv).set_index("patient").loc[pats]
    assert np.allclose(base["co_dmean_gy"].to_numpy(float), y, atol=1e-6)
    refs = {"PointNet: points + 19 geo": base["pred_B_rerun_ens"].to_numpy(float),
            "GCAG: points + 19 geo": gc["pred_gcag_rerun_ens"].to_numpy(float),
            "Gaussian process (19 geo)": base["pred_G3"].to_numpy(float)}
    groups = {"All": np.ones(n, bool), "Near": data["min_dist"] < NEAR_CUT, "Above 4 Gy": y > 4.0}
    mae = lambda p, m: float(np.abs(p[m] - y[m]).mean())
    L = [f"PointNet++ vs PointNet (v2, n = {n}; Near n = {int(groups['Near'].sum())}, above 4 Gy n = "
         f"{int(groups['Above 4 Gy'].sum())}). Rule fixed 2026-12-21 before the run (see docstring).",
         f"Parameters: PointNet++ {logs[0]['n_params']}; mean best epoch {np.mean([r['best_epoch'] for r in logs]):.0f}; "
         f"PointNet reference MAE {mae(refs['PointNet: points + 19 geo'], groups['All']):.5f} (job 93 = {POINTNET_REF})", "",
         "== MAE (Gy)", f"  {'model':34s}" + "".join(f"{g:>12s}" for g in groups)]
    for name, p in [("PointNet++: points + 19 geo", ens)] + list(refs.items()):
        L.append(f"  {name:34s}" + "".join(f"{mae(p, m):12.4f}" for m in groups.values()))
    single = np.abs(preds - y[:, None]).mean(axis=0)
    L.append("  PointNet++ single seeds: " + ", ".join(f"{v:.3f}" for v in single))
    L += ["", f"== PointNet++ minus each model (negative = PointNet++ better), 95% CI, paired bootstrap {N_BOOT}"]
    res = {}
    for name, p in refs.items():
        rng = np.random.default_rng(BOOT_SEED)
        for g, m in groups.items():
            d = np.abs(ens[m] - y[m]) - np.abs(p[m] - y[m])
            res[(name, g)] = paired_bootstrap_ci(d, N_BOOT, rng)
            L.append(f"  vs {name:30s} {g:11s} {res[(name, g)][0]:+.4f} [{res[(name, g)][1]:+.4f}, {res[(name, g)][2]:+.4f}]")
    ref = "PointNet: points + 19 geo"
    a, nr, h = res[(ref, "All")], res[(ref, "Near")], res[(ref, "Above 4 Gy")]
    if a[2] < 0:
        verdict = "PointNet++ helps"
    elif a[0] <= 0.01 and (nr[2] < 0 or h[2] < 0):
        verdict = "Subgroup win for PointNet++"
    elif a[1] > 0:
        verdict = "PointNet++ is worse overall (All 95% CI above 0; reported, not a rule outcome)"
    else:
        verdict = "No detectable difference"
    L += ["", f"== Verdict (vs PointNet): {verdict}"]
    text = "\n".join(L)
    print(text)
    (out / "pointnet2_check.txt").write_text(text + "\n")
    oof = pd.DataFrame({"patient": pats, "fold": data["folds"], "co_dmean_gy": y, "pred_pointnet2_ens": ens})
    for s in range(N_SEEDS):
        oof[f"pred_pointnet2_s{s}"] = preds[:, s]
    oof.to_csv(out / "pointnet2_oof.csv", index=False)
    (out / "pointnet2_train_log.json").write_text(json.dumps(logs))


def selftest():
    import torch
    torch.manual_seed(0)
    Net = make_pointnet2_class()
    m = Net(point_dim=8, global_dim=len(F_GEOM)).eval()
    pts, glob = torch.randn(3, p0.N_TOTAL_PTS, 8), torch.randn(3, len(F_GEOM))
    out = m(pts, glob)
    assert out.shape == (3,) and torch.isfinite(out).all(), out
    # nearest-neighbour grouping must not depend on point order once the FPS start point is fixed
    perm = torch.cat([torch.zeros(1, dtype=torch.long), torch.randperm(p0.N_TOTAL_PTS - 1) + 1])
    assert torch.allclose(out, m(pts[:, perm], glob), atol=1e-4), "output changed when points were reordered"
    print(f"selftest ok: output {tuple(out.shape)}, params {sum(p.numel() for p in m.parameters())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, help="Jordhie's GammaKnife_Cochlear_Dose (commit e45ea5f)")
    ap.add_argument("--clouds-npz", type=Path, help="job 92 point_clouds_142.npz")
    ap.add_argument("--baseline-oof", type=Path, help="job 93 ablation_oof_predictions.csv")
    ap.add_argument("--gcag-oof", type=Path, help="job 105 gcag_v2_oof.csv")
    ap.add_argument("--out", type=Path, default=Path("main_method/results/pointnet2"))
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--max-epochs", type=int, default=p0.DEFAULT_MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=p0.DEFAULT_PATIENCE)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N patients, no analysis")
    ap.add_argument("--no-analyse", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_data(args.repo, args.clouds_npz, args.limit)
    if not args.merge_only:
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"PyTorch {torch.__version__} | device {device} | folds {args.folds} | n {data['n']}", flush=True)
        run_folds(data, [int(f) for f in args.folds.split(",")], args.seeds, device, args.max_epochs,
                  args.patience, None if args.limit else args.out)
    if args.limit:
        print("Smoke test done (no analysis).")
        return
    if args.no_analyse:
        return
    analyse(data, args.out, args.baseline_oof, args.gcag_oof)


if __name__ == "__main__":
    main()
