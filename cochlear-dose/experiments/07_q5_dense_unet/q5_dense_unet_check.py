#!/usr/bin/env python3
"""Q5 step 3: does learning from the full dose map beat learning from one number? (v2, T1 cubes, job 99)

Two arms, identical in everything except the loss:
  dense : voxel dose loss over the whole 64^3 cube (in Rx units, 5x weight within 5 mm of the cochlea)
          + cochlear-mean loss
  scalar: cochlear-mean loss only
Same 3D U-Net, same inputs, same prior, same folds, seeds, augmentation, epochs and early stopping.

Inputs (6 channels, 1 mm, 64^3 from q5_feasibility_t1/q5_cubes_142.npz): tumour fraction, cochlea fraction,
tumour and cochlea signed distance maps (mm / 15, clipped [-1, 3]), prior / Rx, Rx / 13 (constant).
Prior = Rx x Gaussian-blurred tumour (sigma 4 mm). Output map = prior / Rx + U-Net residual; the last layer
starts at zero, so both arms start exactly at the prior. Cubes are mirrored so the cochlea is always on the +x
side of the tumour. Cochlear mean = cochlea-fraction-weighted mean of the output map x Rx (Gy), scored against
the v2 label co_dmean_gy (T1 RTSTRUCT definition; the cube matches it to 0.047 Gy MAE, job 99).

Training: inner validation fold = (fold + 1) % 5, test fold = fold, rest = training (same as Jordhie's CNN).
AdamW lr 1e-3, weight decay 1e-4, cosine, 100 epochs, batch 4, best inner-val cochlear-mean MAE after epoch 20.
Augmentation: random flips along y and z, random shift up to 3 voxels. 5 seeds, predictions averaged.
Each arm x seed is saved as its own part file, so the 10 parts can train in parallel (q5_dense_unet_parallel.slurm)
and be merged with --merge-only; every fold x seed has its own fixed random seed, so the split doesn't change the design.

Pre-registered reading (written before the run):
  - Q5 "works" if dense beats the Gaussian process (19 geo) on All or Near with paired-bootstrap 95% CI upper < 0
    AND dense beats scalar on All or Near with 95% CI upper < 0. Otherwise "ties" or "worse".
  - Also reported: vs Elastic Net normalized, vs PointNet: points + 19 geo, vs prior only, the > 4 Gy group,
    single-seed results, and dose error within 10 mm of the cochlea (dense vs scalar vs prior).
  - Expectation: about a tie with PointNet: points + 19 geo overall; any gain shows up on Near or > 4 Gy.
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
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
from cochlear_dose.stats import paired_bootstrap_ci  # noqa: E402

ARMS = ("dense", "scalar")
EPOCHS = 100
MIN_BEST_EPOCH = 20
BATCH = 4
LR = 1e-3
WD = 1e-4
SHIFT = 3
NEAR_COCHLEA_W_MM = 5.0      # voxel-loss weight 5x within this distance of the cochlea
EVAL_RING_MM = 10.0          # voxel dose error reported within this distance of the cochlea
DEFAULT_SEEDS = "42,123,2026,7,99"
N_BOOT = 10000
BOOT_SEED = 42

# job 93 column -> name shown to Bobby
BASELINES = {"pred_G3": "Gaussian process (19 geo)",
             "pred_G2b": "Elastic Net, normalized (19 geo)",
             "pred_B_rerun_ens": "PointNet: points + 19 geo"}
NAMES = {"dense": "U-Net, full dose map", "scalar": "U-Net, cochlea average only", "prior": "Prior only (blur)"}


# ---------------------------------------------------------------- data
def signed_distance(mask):
    """Outside +, inside -, mm (1 mm voxels) / 15, clipped [-1, 3] (Jordhie's convention)."""
    from scipy.ndimage import distance_transform_edt
    if not mask.any():
        return np.full(mask.shape, 3.0, np.float32)
    d = distance_transform_edt(~mask) - distance_transform_edt(mask)
    return np.clip(d / 15.0, -1.0, 3.0).astype(np.float32)


def build_arrays(z, rx):
    """Inputs (N,6,64,64,64), target dose / Rx, voxel weights, ring masks, cochlea fraction; mirrored to +x."""
    from scipy.ndimage import distance_transform_edt
    n = len(rx)
    X = np.zeros((n, 6, 64, 64, 64), np.float16)
    T = np.zeros((n, 64, 64, 64), np.float16)
    W = np.zeros((n, 64, 64, 64), np.float16)
    ring = np.zeros((n, 64, 64, 64), bool)
    flipped = np.zeros(n, bool)
    idx = np.arange(64)
    for i in range(n):
        tv = z["tv"][i].astype(np.float32)
        co = z["co_frac"][i].astype(np.float32)
        dose = z["dose"][i].astype(np.float32)
        prior = z["prior4"][i].astype(np.float32)
        tx = (tv.sum(axis=(0, 1)) * idx).sum() / tv.sum()
        cx = (co.sum(axis=(0, 1)) * idx).sum() / co.sum()
        if cx < tx:                                    # mirror left/right so the cochlea is on +x
            tv, co, dose, prior = (a[:, :, ::-1].copy() for a in (tv, co, dose, prior))
            flipped[i] = True
        co_bin = co >= 0.5 if (co >= 0.5).any() else co > 0
        d_co = distance_transform_edt(~co_bin)
        X[i, 0], X[i, 1] = tv, co
        X[i, 2], X[i, 3] = signed_distance(tv >= 0.5), signed_distance(co_bin)
        X[i, 4] = prior / rx[i]
        X[i, 5] = rx[i] / 13.0
        T[i] = dose / rx[i]
        W[i] = np.where(d_co <= NEAR_COCHLEA_W_MM, 5.0, 1.0)
        ring[i] = d_co <= EVAL_RING_MM
    return X, T, W, ring, flipped


# ---------------------------------------------------------------- model
def make_model(torch):
    nn = torch.nn

    def block(cin, cout):
        return nn.Sequential(nn.Conv3d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.LeakyReLU(0.1, True),
                             nn.Conv3d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.LeakyReLU(0.1, True))

    class UNet3D(nn.Module):
        def __init__(self, cin=6, w=(16, 32, 64, 128)):
            super().__init__()
            self.enc = nn.ModuleList([block(cin, w[0])] + [block(w[k - 1], w[k]) for k in range(1, len(w))])
            self.up = nn.ModuleList([nn.ConvTranspose3d(w[k], w[k - 1], 2, stride=2) for k in range(len(w) - 1, 0, -1)])
            self.dec = nn.ModuleList([block(2 * w[k - 1], w[k - 1]) for k in range(len(w) - 1, 0, -1)])
            self.out = nn.Conv3d(w[0], 1, 1)
            nn.init.zeros_(self.out.weight)           # residual starts at 0 -> output starts at the prior
            nn.init.zeros_(self.out.bias)

        def forward(self, x):
            skips = []
            for k, e in enumerate(self.enc):
                x = e(x if k == 0 else torch.nn.functional.max_pool3d(x, 2))
                skips.append(x)
            for up, dec, s in zip(self.up, self.dec, reversed(skips[:-1])):
                x = dec(torch.cat([up(x), s], 1))
            return self.out(x)[:, 0]

    return UNet3D()


def cochlear_mean(pred_map, co):
    return (pred_map * co).sum(dim=(1, 2, 3)) / co.sum(dim=(1, 2, 3))


def augment(torch, x, t, w, gen):
    """Same random flips (y, z) and shift for inputs, target and weights."""
    for dim in (2, 3):                                 # x: (B, C, Z, Y, X) -> flip Z, Y; t, w: (B, Z, Y, X)
        if torch.rand(1, generator=gen).item() < 0.5:
            x, t, w = x.flip(dim), t.flip(dim - 1), w.flip(dim - 1)
    s = [int(v) for v in torch.randint(-SHIFT, SHIFT + 1, (3,), generator=gen)]
    x = torch.roll(x, s, dims=(2, 3, 4))
    t = torch.roll(t, s, dims=(1, 2, 3))
    w = torch.roll(w, s, dims=(1, 2, 3))
    return x, t, w


def train_one(torch, arm, Xd, Td, Wd, yd, folds, fold, seed, dev, epochs):
    torch.manual_seed(seed + fold * 100)
    np.random.seed(seed + fold * 100)
    gen = torch.Generator().manual_seed(seed + fold * 100)
    val_fold = (fold + 1) % 5
    tr = np.where((folds != fold) & (folds != val_fold))[0]
    va = np.where(folds == val_fold)[0]
    te = np.where(folds == fold)[0]
    model = make_model(torch).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=LR * 0.02)
    amp = dev.type == "cuda"

    def forward(idx):
        x = Xd[idx].float()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            r = model(x)
        return x[:, 4] + r.float(), x[:, 1]           # map (Rx units), cochlea fraction

    def predict(idx):
        model.eval()
        cms, maps = [], []
        with torch.no_grad():
            for k in range(0, len(idx), 8):
                b = torch.as_tensor(idx[k:k + 8], device=dev)
                m, co = forward(b)
                cms.append(cochlear_mean(m, co))
                maps.append(m.half())
        return torch.cat(cms), torch.cat(maps)

    best, best_ep, best_state = float("inf"), -1, None
    for ep in range(1, epochs + 1):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=gen).numpy()]
        for k in range(0, len(perm), BATCH):
            b = torch.as_tensor(perm[k:k + BATCH], device=dev)
            x, t, w = augment(torch, Xd[b].float(), Td[b].float(), Wd[b].float(), gen)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                r = model(x)
            m = x[:, 4] + r.float()
            loss = (cochlear_mean(m, x[:, 1]) - yd[b]).abs().mean()
            if arm == "dense":
                loss = loss + (w * (m - t).abs()).sum() / w.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        cm_va, _ = predict(va)
        va_mae = float((cm_va - yd[torch.as_tensor(va, device=dev)]).abs().mean())   # Rx units
        if (ep >= MIN_BEST_EPOCH or epochs < MIN_BEST_EPOCH) and va_mae < best:
            best, best_ep = va_mae, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    cm_te, maps_te = predict(te)
    return te, cm_te.float().cpu().numpy(), maps_te.float().cpu().numpy(), best_ep, best, best_state


# ---------------------------------------------------------------- analysis
def analyse(df, preds, maps, prior_cm, T, ring, rx, seeds, out_dir, baseline_oof):
    import pandas as pd
    y = df["co_dmean_gy"].to_numpy(float)
    d_min = df["min_dist_mm"].to_numpy(float)
    near_cut = float(np.quantile(d_min, 1.0 / 3.0))
    groups = {"All": np.ones(len(y), bool), "Near": d_min < near_cut, "gt4Gy": y > 4.0}
    ens = {a: preds[a].mean(axis=1) for a in ARMS}
    cand = {NAMES[a]: ens[a] for a in ARMS}
    cand[NAMES["prior"]] = prior_cm
    if baseline_oof is not None:
        b = pd.read_csv(baseline_oof).set_index("patient").loc[df["patient"]]
        assert np.allclose(b["co_dmean_gy"].to_numpy(float), y, atol=1e-6), "baseline OOF labels differ"
        for col, name in BASELINES.items():
            cand[name] = b[col].to_numpy(float)

    rows = []
    print(f"\n== Cochlear mean dose, MAE (Gy) | Near: min_dist < {near_cut:.3f} mm (n={int(groups['Near'].sum())}) | "
          f">4 Gy n={int(groups['gt4Gy'].sum())}")
    for name, p in cand.items():
        r = {"model": name, **{f"mae_{g}": float(np.abs(p[m] - y[m]).mean()) for g, m in groups.items()}}
        rows.append(r)
        print(f"  {name:36s} All {r['mae_All']:.4f} | Near {r['mae_Near']:.4f} | >4 Gy {r['mae_gt4Gy']:.4f}")
    for a in ARMS:
        s = [float(np.abs(preds[a][:, i] - y).mean()) for i in range(len(seeds))]
        print(f"  single seeds, {NAMES[a]}: " + ", ".join(f"{v:.4f}" for v in s))

    rng = np.random.default_rng(BOOT_SEED)
    pairs = [(NAMES["dense"], NAMES["scalar"]), (NAMES["dense"], NAMES["prior"]), (NAMES["scalar"], NAMES["prior"])]
    pairs += [(NAMES[a], name) for a in ARMS for name in BASELINES.values() if name in cand]
    comps = []
    print("\n== Paired bootstrap (diff < 0 = first model better), 10,000 draws")
    for a, bname in pairs:
        for g, m in groups.items():
            diff = np.abs(cand[a][m] - y[m]) - np.abs(cand[bname][m] - y[m])
            mean, lo, hi = paired_bootstrap_ci(diff, N_BOOT, rng)
            comps.append({"model": a, "vs": bname, "subgroup": g, "n": int(m.sum()), "diff_gy": mean,
                          "ci_lo": lo, "ci_hi": hi, "better": hi < 0})
            print(f"  {a:30s} vs {bname:34s} {g:6s}: {mean:+.3f} Gy [{lo:+.3f}, {hi:+.3f}]")
    for a in ARMS:
        if "Gaussian process (19 geo)" in cand:
            gp = float(np.abs(cand["Gaussian process (19 geo)"] - y).mean())
            wins = sum(float(np.abs(preds[a][:, i] - y).mean()) < gp for i in range(len(seeds)))
            print(f"  single seeds of {NAMES[a]} with lower All MAE than the Gaussian process: {wins}/{len(seeds)}")

    # dose error near the cochlea (Gy), per patient, on the seed-averaged maps
    vox = {}
    for a in ARMS:
        vox[a] = np.array([np.abs(maps[a][i] - T[i])[ring[i]].mean() * rx[i] for i in range(len(y))])
    print(f"\n== Dose error within {EVAL_RING_MM:g} mm of the cochlea (Gy, mean over voxels, then over patients)")
    for a in ARMS:
        print(f"  {NAMES[a]:30s} mean {vox[a].mean():.3f} | median {np.median(vox[a]):.3f}")
    d = vox["dense"] - vox["scalar"]
    mean, lo, hi = paired_bootstrap_ci(d, N_BOOT, rng)
    print(f"  dense - scalar: {mean:+.3f} Gy [{lo:+.3f}, {hi:+.3f}]")

    def hit(a, bname):
        return any(c["better"] for c in comps if c["model"] == a and c["vs"] == bname and c["subgroup"] in ("All", "Near"))
    have_gp = "Gaussian process (19 geo)" in cand
    beats_gp = hit(NAMES["dense"], "Gaussian process (19 geo)") if have_gp else None
    beats_scalar = hit(NAMES["dense"], NAMES["scalar"])
    decision = ("UNDECIDED (no Gaussian process predictions given)" if beats_gp is None
                else "WORKS" if (beats_gp and beats_scalar) else "DOES NOT MEET THE RULE")
    print(f"\n== DECISION: {decision} | dense beats Gaussian process (All/Near): {beats_gp} | "
          f"dense beats scalar (All/Near): {beats_scalar}")

    oof = df[["patient", "fold", "co_dmean_gy", "min_dist_mm"]].copy()
    for a in ARMS:
        oof[f"pred_{a}_ens"] = ens[a]
        for i, s in enumerate(seeds):
            oof[f"pred_{a}_s{s}"] = preds[a][:, i]
        oof[f"voxel_err_ring_{a}"] = vox[a]
    oof["pred_prior4"] = prior_cm
    oof.to_csv(out_dir / "q5_unet_oof.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "q5_unet_results.csv", index=False)
    pd.DataFrame(comps).to_csv(out_dir / "q5_unet_comparisons.csv", index=False)
    return {"decision": decision, "beats_gp": beats_gp, "beats_scalar": beats_scalar, "near_cut_mm": near_cut,
            "results": rows, "voxel_ring_dense_minus_scalar": [mean, lo, hi]}


# ---------------------------------------------------------------- parts (one arm x one seed) and merge
def part_path(out, arm, seed):
    return out / f"q5_unet_part_{arm}_s{seed}.npz"


def run_part(torch, arm, seed, Xd, Td, Wd, yd, y, rx, folds, run_folds, dev, epochs, out):
    """Train one arm x one seed over the given folds; save after every fold so a time-out keeps finished folds."""
    n = len(y)
    pred = np.full(n, np.nan)
    mp_sum = np.zeros((n, 64, 64, 64), np.float16)
    done, log = [], []
    for fold in run_folds:
        t1 = time.time()
        te, cm, mp, best_ep, best_va, best_state = train_one(torch, arm, Xd, Td, Wd, yd, folds, fold, seed, dev, epochs)
        pred[te] = cm * rx[te]
        (out / "weights").mkdir(exist_ok=True)
        torch.save({"model": f"unet_{arm}", "fold": fold, "seed": seed, "best_epoch": best_ep,
                    "state_dict": {k: v.cpu() for k, v in best_state.items()}},   # inputs: build_arrays (no fitted scaling)
                   out / "weights" / f"unet_{arm}_f{fold}_s{seed}.pt")
        mp_sum[te] = mp.astype(np.float16)
        done.append(fold)
        row = {"arm": arm, "seed": seed, "fold": fold, "best_epoch": best_ep,
               "inner_val_mae_gy": round(best_va * float(np.median(rx)), 4),
               "test_mae_gy": round(float(np.abs(cm * rx[te] - y[te]).mean()), 4),
               "sec": round(time.time() - t1, 1)}
        log.append(row)
        print(json.dumps(row), flush=True)
        np.savez(part_path(out, arm, seed), pred=pred, map=mp_sum, folds_done=np.array(done),
                 log=np.array(json.dumps(log)), epochs=epochs)
    print(f"{NAMES[arm]}, seed {seed}: OOF MAE = {np.nanmean(np.abs(pred - y)):.4f} Gy", flush=True)


def merge_parts(out, seeds, n):
    """Collect every arm x seed part; refuse if any is missing or unfinished."""
    preds = {a: np.full((n, len(seeds)), np.nan) for a in ARMS}
    maps = {a: np.zeros((n, 64, 64, 64), np.float32) for a in ARMS}
    log, problems, epochs = [], [], set()
    for a in ARMS:
        for si, s in enumerate(seeds):
            f = part_path(out, a, s)
            if not f.exists():
                problems.append(f"missing {f.name}")
                continue
            z = np.load(f)
            if sorted(z["folds_done"].tolist()) != [0, 1, 2, 3, 4] or np.isnan(z["pred"]).any():
                problems.append(f"unfinished {f.name} (folds done: {z['folds_done'].tolist()})")
                continue
            preds[a][:, si] = z["pred"]
            maps[a] += z["map"].astype(np.float32) / len(seeds)
            log += json.loads(str(z["log"]))
            epochs.add(int(z["epochs"]))
    if problems:
        raise SystemExit("Cannot merge: " + "; ".join(problems))
    if len(epochs) != 1:
        raise SystemExit(f"Cannot merge: parts trained with different epochs {sorted(epochs)}")
    return preds, maps, log, epochs.pop()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cubes", type=Path, required=True, help="q5_feasibility_t1/q5_cubes_142.npz (job 99)")
    ap.add_argument("--prior-oof", type=Path, required=True, help="q5_feasibility_t1/q5_prior_oof.csv (job 99)")
    ap.add_argument("--repo", type=Path, required=True, help="Jordhie's GammaKnife_Cochlear_Dose (commit e45ea5f)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--baseline-oof", type=Path, help="job 93 ablation_oof_predictions.csv (no refit)")
    ap.add_argument("--arms", default="dense,scalar", help="parallel worker: one arm, e.g. dense")
    ap.add_argument("--seeds", default=DEFAULT_SEEDS, help="parallel worker: one seed; merge: the full list")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--folds", default="0,1,2,3,4", help="smoke test: e.g. 0")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N patients only")
    ap.add_argument("--no-analyse", action="store_true", help="parallel worker: train and save the part only")
    ap.add_argument("--merge-only", action="store_true", help="no training: merge all parts in --out and analyse")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.baseline_oof is not None and not args.baseline_oof.exists():
        print(f"WARNING: {args.baseline_oof} not found; no comparison with the Gaussian process, decision undecided")
        args.baseline_oof = None

    import pandas as pd
    cols = ["patient", "fold", "rx_gy", "co_dmean_gy", "min_dist_mm"]
    df = pd.read_csv(args.repo / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")[cols]
    df = df.sort_values("patient").reset_index(drop=True)
    z = np.load(args.cubes, allow_pickle=True)
    assert [str(p) for p in z["patients"]] == list(df["patient"]), "cube patient order mismatch"
    pr = pd.read_csv(args.prior_oof).set_index("patient").loc[df["patient"]]
    prior_cm = pr["pred_prior4"].to_numpy(float)
    if args.limit:
        df = df.iloc[:args.limit].reset_index(drop=True)
        z = {k: z[k][:args.limit] for k in ("tv", "co_frac", "dose", "prior4")}
        prior_cm = prior_cm[:args.limit]
    rx = df["rx_gy"].to_numpy(float)
    y = df["co_dmean_gy"].to_numpy(float)
    folds = df["fold"].to_numpy(int)
    seeds = [int(s) for s in args.seeds.split(",")]
    arms = [a for a in args.arms.split(",")]
    assert set(arms) <= set(ARMS), f"unknown arm in {arms}"
    run_folds = [int(f) for f in args.folds.split(",")]

    t0 = time.time()
    X, T, W, ring, flipped = build_arrays(z, rx)
    print(f"Inputs built in {time.time() - t0:.0f} s | n={len(y)} | mirrored to +x: {int(flipped.sum())}", flush=True)

    if not args.merge_only:
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu = ""
        if dev.type == "cuda":
            prop = torch.cuda.get_device_properties(0)
            gpu = f" | GPU {prop.name}, {prop.total_memory / 1e9:.1f} GB"
        print(f"PyTorch {torch.__version__} | device={dev}{gpu} | "
              f"params={sum(p.numel() for p in make_model(torch).parameters()):,} | arms={arms} | seeds={seeds} | "
              f"epochs={args.epochs} | folds={run_folds}", flush=True)
        Xd = torch.as_tensor(X, device=dev)
        Td = torch.as_tensor(T, device=dev)
        Wd = torch.as_tensor(W, device=dev)
        yd = torch.as_tensor(y / rx, device=dev, dtype=torch.float32)
        for a in arms:
            for seed in seeds:
                run_part(torch, a, seed, Xd, Td, Wd, yd, y, rx, folds, run_folds, dev, args.epochs, args.out)
        if dev.type == "cuda":
            print(f"Peak GPU memory of this process: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)

    if args.limit or len(run_folds) < 5:
        print("Smoke test done (not all patients predicted, no analysis).")
        return
    if args.no_analyse:
        print("Part saved; run --merge-only when all parts are done.")
        return
    preds, maps, log, epochs = merge_parts(args.out, seeds, len(y))
    pd.DataFrame(log).to_csv(args.out / "q5_unet_per_fold.csv", index=False)
    summary = analyse(df, preds, maps, prior_cm, T, ring, rx, seeds, args.out, args.baseline_oof)
    summary.update({"seeds": seeds, "epochs": epochs, "minutes_this_process": round((time.time() - t0) / 60, 1),
                    "train_minutes_total": round(sum(r["sec"] for r in log) / 60, 1)})
    (args.out / "q5_unet_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    np.savez_compressed(args.out / "q5_unet_maps.npz", patients=np.array(list(df["patient"]), dtype=object),
                        flipped=flipped, **{f"map_{a}": maps[a].astype(np.float16) for a in ARMS})
    print(f"Done. Training time summed over all parts: {summary['train_minutes_total']} min")


if __name__ == "__main__":
    main()
