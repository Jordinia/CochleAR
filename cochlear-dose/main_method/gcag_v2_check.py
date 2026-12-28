#!/usr/bin/env python3
"""GCAG step 2: improved graph (whole-tumour summary + cochlea-point doses), then + MRI readings (v2, n = 142).

Arms (all: cached job 92 points + the 19 geometry features incl. Rx; same folds, seeds, training recipe and early
stopping as job 94: L1 on co_dmean_gy / Rx, AdamW 1e-3 / wd 1e-3, batch 16, <= 300 epochs, patience 30, inner 20 %
validation, +/-10 deg rotation + 0.2 mm jitter, seeds 100 * fold + s + 42):
  gcag_rerun     GCAG: points + 19 geo, job 94's exact code (must reproduce 0.5723 Gy within 0.002)
  gcag_plus      + whole-tumour summary: max-pooled tumour embedding added to every tumour and cochlea node
                 + cochlea-point doses: an extra head predicts the dose / Rx at each of the 64 cochlea points,
                   extra L1 loss with weight 1 (training patients only; VS-SEG-037 has none and is skipped)
  gcag_plus_mri  gcag_plus + MRI, entering through gates that start at 0 (tanh(alpha), alpha = 0) so the model
                 starts exactly as gcag_plus, plus modality dropout (all MRI of a training sample hidden with p = 0.6):
                   gap: fluid-scan (T2) value at 25 / 50 / 75 % along every cochlea -> tumour line, added to the
                        attention bias through a small MLP
                   tumour points: contrast scan (T1) and fluid scan (T2) at, 1 mm inside and 1 mm outside each point,
                        cyst score (T2 inside - T1 inside), edge sharpness (|T1 inside - T1 outside| / 2), flags
                        has_T1, has_T2, is_TSE; missing scans -> 0 with flag 0
Ablation arms for step 3 (same code, one part switched off): gcag_summary_only, gcag_pointdose_only,
gcag_plus_mri_gap_only, gcag_plus_mri_points_only.
Inside-GCAG ablation (each vs gcag_rerun; a part "matters" if removing it is worse on All or Near with the 95% CI
above 0): gcag_no_edge_bias (attention bias set to 0: plain attention), gcag_distance_only (the 3 direction terms of
the edge features set to 0), gcag_no_geo (Rx only instead of the 19 geometry features).

Pre-registered reading (written before the run; diff < 0 = first better, paired bootstrap 10,000 draws):
  - gcag_rerun must reproduce job 94 (0.5723 Gy) within 0.002 Gy, else stop and look.
  - "Improved GCAG helps" if gcag_plus beats gcag_rerun on All or Near with 95% CI upper < 0.
    It becomes the new main model only if it also beats PointNet: points + 19 geo (job 93) the same way.
  - "MRI helps" if gcag_plus_mri beats gcag_plus on All or Near with 95% CI upper < 0.
  - Also reported: > 4 Gy, single seeds, gate values, cochlea-point dose error, attention vs distance,
    and a shuffled-target control for gcag_plus (must be no better than predicting the mean).
Each arm x fold is saved as its own part file (run them in parallel with --arms X --folds F --no-analyse, then
--merge-only); every fold x seed has its own fixed seed, so splitting the work doesn't change the results.
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
import gcag_l0_check as g0  # noqa: E402
from pointnet_l0_check import (  # noqa: E402
    DEFAULT_BATCH_SIZE, DEFAULT_DROPOUT, DEFAULT_INNER_VAL_FRAC, DEFAULT_JITTER_MM, DEFAULT_LR, DEFAULT_MAX_EPOCHS,
    DEFAULT_PATIENCE, DEFAULT_ROT_DEG, DEFAULT_WEIGHT_DECAY, LEAKAGE_RATIO_LIMIT, N_COCHLEA_PTS, N_TUMOUR_PTS,
    SHUFFLE_SEED, augment_batch_mm, count_params, inner_split_indices, make_checkpoint, save_checkpoint, scale_points,
    seed_everything,
)
from cochlear_dose.baselines import F_GEOM  # noqa: E402
from cochlear_dose.stats import paired_bootstrap_ci  # noqa: E402

from cochlear_dose.models.gcag_variants import D_HEAD, D_MODEL, GAP_DIM, NODE_MRI_DIM, N_HEADS, make_v2_class  # moved unchanged to cochlear_dose/models/gcag_variants.py
NODE_DOSE_WEIGHT = 1.0
MODDROP_P = 0.6
JOB94_MAE = 0.5723
N_SEEDS = 5
N_BOOT = 10000
BOOT_SEED = 42

ARMS = {
    "gcag_rerun": {},
    "gcag_plus": {"summary": True, "point_dose": True},
    "gcag_plus_mri": {"summary": True, "point_dose": True, "mri_gap": True, "mri_points": True},
    "gcag_summary_only": {"summary": True},
    "gcag_pointdose_only": {"point_dose": True},
    "gcag_plus_mri_gap_only": {"summary": True, "point_dose": True, "mri_gap": True},
    "gcag_plus_mri_points_only": {"summary": True, "point_dose": True, "mri_points": True},
    "gcag_no_edge_bias": {"no_edge_bias": True},
    "gcag_distance_only": {"edge_distance_only": True},
    "gcag_no_geo": {"glob": "rx"},
}
MAIN_ARMS = ("gcag_rerun", "gcag_plus", "gcag_plus_mri")
NAMES = {"gcag_rerun": "GCAG: points + 19 geo (rerun)", "gcag_plus": "GCAG improved",
         "gcag_plus_mri": "GCAG improved + MRI", "gcag_summary_only": "GCAG + tumour summary only",
         "gcag_pointdose_only": "GCAG + cochlea-point doses only", "gcag_plus_mri_gap_only": "GCAG improved + gap MRI only",
         "gcag_plus_mri_points_only": "GCAG improved + point MRI only",
         "gcag_no_edge_bias": "GCAG without geometric bias", "gcag_distance_only": "GCAG distance-only edges",
         "gcag_no_geo": "GCAG without 19 geo (points + Rx)"}
BASELINES = {"pred_G3": "Gaussian process (19 geo)", "pred_G2b": "Elastic Net, normalized (19 geo)",
             "pred_B_rerun_ens": "PointNet: points + 19 geo"}


# ---------------------------------------------------------------- inputs
def node_mri_features(t1n, t2n, has_t1, has_t2, is_tse):
    """(n, 256, 11) tumour-point MRI vector; columns of t1n / t2n are (at point, 1 mm inside, 1 mm outside)."""
    t1 = np.nan_to_num(t1n[:, :N_TUMOUR_PTS].astype(np.float32))
    t2 = np.nan_to_num(t2n[:, :N_TUMOUR_PTS].astype(np.float32))
    cyst = t2[..., 1] - t1[..., 1]
    sharp = np.abs(t1[..., 1] - t1[..., 2]) / 2.0
    flags = np.broadcast_to(np.stack([has_t1, has_t2, is_tse], -1).astype(np.float32)[:, None, :],
                            (len(t1), N_TUMOUR_PTS, 3))
    f = np.concatenate([t1, t2, cyst[..., None], sharp[..., None], flags], axis=-1)
    f[~has_t1, :, 0:3] = 0.0
    f[~has_t2, :, 3:6] = 0.0
    f[~(has_t1 & has_t2), :, 6:8] = 0.0
    return np.clip(f, -5.0, 5.0).astype(np.float32)


# ---------------------------------------------------------------- model


# ---------------------------------------------------------------- training (job 94 recipe + extras)
def train_v2(cfg, points_all, glob_all, y_norm, rx_gy, node_norm, gap_all, nmri_all, tr_idx, te_idx, min_dist,
             seed, device, max_epochs=DEFAULT_MAX_EPOCHS, patience=DEFAULT_PATIENCE):
    import torch
    from sklearn.preprocessing import StandardScaler
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    in_tr, in_val = inner_split_indices(tr_idx, min_dist, DEFAULT_INNER_VAL_FRAC, rng)
    xyz_scale = float(np.std(points_all[in_tr, :, 0:3]))
    curv_mean, curv_std = float(np.mean(points_all[in_tr, :, 6])), float(np.std(points_all[in_tr, :, 6]))
    g_scaler = StandardScaler().fit(glob_all[in_tr])
    use_mri = cfg.get("mri_gap") or cfg.get("mri_points")

    def tens(a):
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)

    def batch(index, aug):
        pts_mm = augment_batch_mm(points_all[index], DEFAULT_ROT_DEG, DEFAULT_JITTER_MM, rng) if aug else points_all[index]
        edges = g0.compute_edge_features(tens(pts_mm))
        pts = tens(scale_points(pts_mm, xyz_scale, curv_mean, curv_std))
        glob = tens(g_scaler.transform(glob_all[index]))
        gap = tens(gap_all[index]) if cfg.get("mri_gap") else None
        nm = tens(nmri_all[index]) if cfg.get("mri_points") else None
        if aug and use_mri:                       # modality dropout: hide all MRI of a sample with p = 0.6
            keep = tens((rng.random(len(index)) >= MODDROP_P).astype(np.float32))
            gap = gap * keep[:, None, None, None] if gap is not None else None
            nm = nm * keep[:, None, None] if nm is not None else None
        return pts, edges, glob, gap, nm

    model = make_v2_class()(global_dim=glob_all.shape[1], **{k: v for k, v in cfg.items() if k != "glob"}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=DEFAULT_LR, weight_decay=DEFAULT_WEIGHT_DECAY)
    val = batch(in_val, False)
    y_val = tens(y_norm[in_val])
    best, best_ep, best_state, wait = float("inf"), 0, copy.deepcopy(model.state_dict()), 0
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(len(in_tr))
        for s in range(0, len(in_tr), DEFAULT_BATCH_SIZE):
            idx = in_tr[perm[s:s + DEFAULT_BATCH_SIZE]]
            pts, edges, glob, gap, nm = batch(idx, True)
            pred, node = model(pts, edges, glob, gap, nm)
            loss = (pred - tens(y_norm[idx])).abs().mean()
            if cfg.get("point_dose"):
                t = tens(node_norm[idx])
                ok = torch.isfinite(t)
                if ok.any():
                    loss = loss + NODE_DOSE_WEIGHT * (node[ok] - t[ok]).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float((model(*val)[0] - y_val).abs().mean().item())
        if vl < best - 1e-7:
            best, best_ep, best_state, wait = vl, ep, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred, node, attn = model(*batch(te_idx, False), return_extra=True)
    out = {"te_pred_gy": np.maximum(0.0, pred.cpu().numpy() * rx_gy[te_idx]), "te_attn": attn.cpu().numpy(),
           "best_epoch": best_ep, "inner_val_mae_gy": best * float(np.median(rx_gy)), "n_params": count_params(model)}
    out["te_node_gy"] = node.cpu().numpy() * rx_gy[te_idx, None] if node is not None else None
    out["gate_gap"] = float(torch.tanh(model.alpha_gap).item()) if cfg.get("mri_gap") else float("nan")
    out["gate_points"] = float(torch.tanh(model.alpha_points).item()) if cfg.get("mri_points") else float("nan")
    out["checkpoint"] = make_checkpoint(model, xyz_scale, curv_mean, curv_std, g_scaler, config=dict(cfg))
    return out


def run_arm(arm, data, folds, seeds, device, max_epochs, patience, out_dir, y_norm_override=None, node_override=None,
            run_folds=(0, 1, 2, 3, 4)):
    """Given folds x seeds for one arm; saves one part file per fold (gcag_v2_part_<arm>_f<fold>.npz)."""
    pts, glob, y_norm, rx = data["points"], data["glob"], data["y_norm"], data["rx"]
    y_norm = y_norm if y_norm_override is None else y_norm_override
    node = data["node_norm"] if node_override is None else node_override
    n = len(y_norm)
    preds = np.full((n, len(seeds)), np.nan)
    attn = np.zeros((n, N_TUMOUR_PTS), np.float32)
    nodes = np.full((n, N_COCHLEA_PTS), np.nan, np.float32)
    log = []
    for f in run_folds:
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        fold_log = []
        node_acc = np.zeros((len(te), N_COCHLEA_PTS), np.float32)
        for si, s in enumerate(seeds):
            t0 = time.time()
            seed = 100 * f + s + 42
            if arm == "gcag_rerun":
                r = g0.train_one_fold_seed(pts, glob, y_norm, rx, tr, te, data["min_dist"], seed=seed, device=device,
                                           max_epochs=max_epochs, patience=patience)
                r.update(te_node_gy=None, gate_gap=float("nan"), gate_points=float("nan"))
            else:
                g_arm = glob[:, :1] if ARMS[arm].get("glob") == "rx" else glob   # F_GEOM[0] is rx_gy
                r = train_v2(ARMS[arm], pts, g_arm, y_norm, rx, node, data["gap"], data["nmri"], tr, te,
                             data["min_dist"], seed, device, max_epochs, patience)
            preds[te, si] = r["te_pred_gy"]
            if out_dir is not None and arm != "gcag_rerun":   # gcag_rerun = job 94, saved by gcag_l0_check.py
                save_checkpoint(out_dir / "weights", arm, f, s, r, F_GEOM[:1] if ARMS[arm].get("glob") == "rx" else F_GEOM)
            attn[te] += r["te_attn"] / len(seeds)
            if r["te_node_gy"] is not None:
                node_acc += r["te_node_gy"] / len(seeds)
            row = {"arm": arm, "fold": f, "seed": s, "best_epoch": r["best_epoch"],
                   "inner_val_mae_gy": round(float(r["inner_val_mae_gy"]), 4),
                   "test_mae_gy": round(float(np.abs(r["te_pred_gy"] - data["y_gy"][te]).mean()), 4),
                   "gate_gap": round(r["gate_gap"], 4), "gate_points": round(r["gate_points"], 4),
                   "n_params": r["n_params"], "sec": round(time.time() - t0, 1)}
            log.append(row)
            fold_log.append(row)
            print(json.dumps(row), flush=True)
        if ARMS[arm].get("point_dose"):
            nodes[te] = node_acc
        if out_dir is not None:
            np.savez(out_dir / f"gcag_v2_part_{arm}_f{f}.npz", te=te, preds=preds[te], attn=attn[te], nodes=nodes[te],
                     n_seeds=len(seeds), log=np.array(json.dumps(fold_log)))
    done = np.isfinite(preds).all(axis=1)
    print(f"{NAMES[arm]} (folds {list(run_folds)}): MAE on these folds = "
          f"{np.abs(preds[done].mean(axis=1) - data['y_gy'][done]).mean():.5f} Gy", flush=True)
    return preds, attn, nodes, log


# ---------------------------------------------------------------- analysis
def load_arm(out_dir, arm, n):
    """Assemble one arm from its 5 fold parts; refuse if any fold is missing or seed counts differ."""
    preds, attn = None, np.zeros((n, N_TUMOUR_PTS), np.float32)
    nodes = np.full((n, N_COCHLEA_PTS), np.nan, np.float32)
    log, missing, n_seeds = [], [], set()
    for f in range(5):
        fp = out_dir / f"gcag_v2_part_{arm}_f{f}.npz"
        if not fp.exists():
            missing.append(fp.name)
            continue
        z = np.load(fp)
        n_seeds.add(int(z["n_seeds"]))
        if preds is None:
            preds = np.full((n, int(z["n_seeds"])), np.nan)
        te = z["te"]
        preds[te], attn[te], nodes[te] = z["preds"], z["attn"], z["nodes"]
        log += json.loads(str(z["log"]))
    if missing:
        raise SystemExit(f"Cannot analyse {arm}: missing {missing}")
    if len(n_seeds) != 1 or np.isnan(preds).any():
        raise SystemExit(f"Cannot analyse {arm}: folds have different seed counts {sorted(n_seeds)} or gaps")
    return {"preds": preds, "attn": attn, "nodes": nodes, "log": np.array(json.dumps(log))}


def analyse(data, arms, out_dir, baseline_oof, shuffle_res):
    import pandas as pd
    y, d = data["y_gy"], data["min_dist"]
    near_cut = float(np.quantile(d, 1.0 / 3.0))
    groups = {"All": np.ones(len(y), bool), "Near": d < near_cut, "gt4Gy": y > 4.0}
    parts = {a: load_arm(out_dir, a, len(y)) for a in arms}
    cand = {NAMES[a]: parts[a]["preds"].mean(axis=1) for a in arms}
    if baseline_oof is not None:
        b = pd.read_csv(baseline_oof).set_index("patient").loc[data["patients"]]
        assert np.allclose(b["co_dmean_gy"].to_numpy(float), y, atol=1e-6), "baseline labels differ"
        for col, name in BASELINES.items():
            cand[name] = b[col].to_numpy(float)

    print(f"\n== Cochlear mean dose, MAE (Gy) | Near < {near_cut:.3f} mm (n={int(groups['Near'].sum())}) | >4 Gy n={int(groups['gt4Gy'].sum())}")
    rows = []
    for name, p in cand.items():
        r = {"model": name, **{f"mae_{g}": float(np.abs(p[m] - y[m]).mean()) for g, m in groups.items()}}
        rows.append(r)
        print(f"  {name:34s} All {r['mae_All']:.4f} | Near {r['mae_Near']:.4f} | >4 Gy {r['mae_gt4Gy']:.4f}")
    for a in arms:
        s = [float(np.abs(parts[a]["preds"][:, i] - y).mean()) for i in range(parts[a]["preds"].shape[1])]
        print(f"  single seeds {NAMES[a]}: " + ", ".join(f"{v:.4f}" for v in s))
    if "gcag_rerun" in arms:
        mae = float(np.abs(cand[NAMES["gcag_rerun"]] - y).mean())
        print(f"  rerun check vs job 94 ({JOB94_MAE}): {mae:.4f} -> {'OK' if abs(mae - JOB94_MAE) <= 0.002 else 'MISMATCH, look before trusting'}")

    pairs = [("gcag_plus", "gcag_rerun"), ("gcag_plus_mri", "gcag_plus"),
             ("gcag_summary_only", "gcag_rerun"), ("gcag_pointdose_only", "gcag_rerun"),
             ("gcag_plus_mri_gap_only", "gcag_plus"), ("gcag_plus_mri_points_only", "gcag_plus"),
             ("gcag_no_edge_bias", "gcag_rerun"), ("gcag_distance_only", "gcag_rerun"), ("gcag_no_geo", "gcag_rerun")]
    pairs = [(NAMES[a], NAMES[b]) for a, b in pairs if a in arms and b in arms]
    pairs += [(NAMES[a], base) for a in arms for base in BASELINES.values() if base in cand]
    rng = np.random.default_rng(BOOT_SEED)
    comps = []
    print("\n== Paired bootstrap (diff < 0 = first better)")
    for a, b_ in pairs:
        for g, m in groups.items():
            diff = np.abs(cand[a][m] - y[m]) - np.abs(cand[b_][m] - y[m])
            mean, lo, hi = paired_bootstrap_ci(diff, N_BOOT, rng)
            comps.append({"model": a, "vs": b_, "subgroup": g, "diff_gy": mean, "ci_lo": lo, "ci_hi": hi, "better": hi < 0})
            print(f"  {a:30s} vs {b_:32s} {g:6s}: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    def hit(a, b_):
        return any(c["better"] for c in comps if c["model"] == a and c["vs"] == b_ and c["subgroup"] in ("All", "Near"))
    decisions = {}
    if {"gcag_plus", "gcag_rerun"} <= set(arms):
        decisions["improved_helps"] = hit(NAMES["gcag_plus"], NAMES["gcag_rerun"])
        if "PointNet: points + 19 geo" in cand:
            decisions["improved_new_main_model"] = decisions["improved_helps"] and hit(NAMES["gcag_plus"], "PointNet: points + 19 geo")
    if {"gcag_plus_mri", "gcag_plus"} <= set(arms):
        decisions["mri_helps"] = hit(NAMES["gcag_plus_mri"], NAMES["gcag_plus"])
    print(f"\n== DECISIONS: {decisions}")

    extra = {}
    for a in arms:
        lg = json.loads(str(parts[a]["log"]))
        for key in ("gate_gap", "gate_points"):
            v = [r[key] for r in lg if r[key] == r[key]]
            if v:
                extra[f"{a}_{key}"] = [float(np.mean(v)), float(np.std(v))]
                print(f"  {NAMES[a]} {key}: tanh(alpha) mean {np.mean(v):+.4f} +/- {np.std(v):.4f}")
        nd = parts[a]["nodes"]
        ok = np.isfinite(nd).all(axis=1) & np.isfinite(data["node_gy"]).all(axis=1)
        if ok.any():
            e = np.abs(nd[ok] - data["node_gy"][ok]).mean(axis=1)
            extra[f"{a}_point_dose_mae_gy"] = float(e.mean())
            print(f"  {NAMES[a]} cochlea-point dose error (test patients): mean {e.mean():.3f} Gy | median {np.median(e):.3f}")
        st, _ = g0.attention_distance_correlation(data["points"], parts[a]["attn"])
        extra[f"{a}_attention"] = st
        print(f"  {NAMES[a]} attention vs distance: mean rho {st['per_patient_mean_rho']:+.3f}, "
              f"negative in {100 * st['per_patient_fraction_negative']:.0f}% of patients")
    if shuffle_res is not None:
        print(f"  shuffled-target control (gcag_plus, 1 seed): MAE {shuffle_res[0]:.4f} vs predict-the-mean {shuffle_res[1]:.4f} "
              f"(ratio {shuffle_res[0] / shuffle_res[1]:.3f}, must be >= {LEAKAGE_RATIO_LIMIT})")

    oof = pd.DataFrame({"patient": data["patients"], "fold": data["folds"], "co_dmean_gy": y, "min_dist_mm": d,
                        "exceed_4gy": (y > 4).astype(int)})
    for a in arms:
        oof[f"pred_{a}_ens"] = parts[a]["preds"].mean(axis=1)
        for i in range(parts[a]["preds"].shape[1]):
            oof[f"pred_{a}_s{i}"] = parts[a]["preds"][:, i]
    oof.to_csv(out_dir / "gcag_v2_oof.csv", index=False)
    pd.DataFrame(rows).to_csv(out_dir / "gcag_v2_results.csv", index=False)
    pd.DataFrame(comps).to_csv(out_dir / "gcag_v2_comparisons.csv", index=False)
    (out_dir / "gcag_v2_summary.json").write_text(json.dumps(
        {"decisions": decisions, "near_cut_mm": near_cut, "results": rows, "extra": extra,
         "shuffle_control": shuffle_res}, indent=2, default=float))


# ---------------------------------------------------------------- self-test
def selftest():
    import torch
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    pts = rng.normal(0, 4, (3, 320, 8)).astype(np.float32)
    pts[..., 3:6] /= np.linalg.norm(pts[..., 3:6], axis=-1, keepdims=True)
    pt = torch.from_numpy(pts)
    edges = g0.compute_edge_features(pt)
    glob = torch.randn(3, len(F_GEOM))
    gap = torch.randn(3, N_COCHLEA_PTS, N_TUMOUR_PTS, GAP_DIM)
    nm = torch.randn(3, N_TUMOUR_PTS, NODE_MRI_DIM)
    V2 = make_v2_class()
    plus = V2(len(F_GEOM), summary=True, point_dose=True).eval()
    mri = V2(len(F_GEOM), summary=True, point_dose=True, mri_gap=True, mri_points=True).eval()
    missing = mri.load_state_dict(plus.state_dict(), strict=False)
    assert set(missing.missing_keys) == {k for k in mri.state_dict() if k.startswith(("gap_mlp", "alpha_gap", "point_mri", "alpha_points"))}
    with torch.no_grad():
        a, na = plus(pt, edges, glob)
        b, nb = mri(pt, edges, glob, gap, nm)
    d = max(float((a - b).abs().max()), float((na - nb).abs().max()))
    print(f"zero-gate check: max |improved+MRI - improved| at start = {d:.2e}")
    assert d < 1e-6
    mri.train()
    p, n = mri(pt, edges, glob, gap, nm)
    (p.sum() + n.sum()).backward()
    assert mri.alpha_gap.grad.abs() > 0 and mri.alpha_points.grad.abs() > 0, "gates get no gradient"
    print(f"shapes: pred {tuple(p.shape)}, point doses {tuple(n.shape)}; gate gradients non-zero")
    orig = g0.make_gcag_class()(global_dim=len(F_GEOM))
    base = V2(len(F_GEOM))
    print(f"params: job 94 GCAG {count_params(orig):,} | v2 no extras {count_params(base):,} | improved {count_params(plus):,} | "
          f"improved + MRI {count_params(mri):,}")
    assert count_params(orig) == count_params(base)
    f = node_mri_features(rng.normal(size=(2, 320, 3)), rng.normal(size=(2, 320, 3)), np.array([True, False]),
                          np.array([True, True]), np.array([0.0, 1.0]))
    assert f.shape == (2, 256, NODE_MRI_DIM) and (f[1, :, 0:3] == 0).all() and (f[1, :, 6:8] == 0).all() and (f[1, :, 8] == 0).all()
    print("SELFTEST PASSED")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, help="Jordhie's GammaKnife_Cochlear_Dose (commit e45ea5f)")
    ap.add_argument("--clouds-npz", type=Path, help="job 92 point_clouds_142.npz")
    ap.add_argument("--inputs-npz", type=Path, help="job 103 gcag_inputs_142.npz")
    ap.add_argument("--baseline-oof", type=Path, help="job 93 ablation_oof_predictions.csv (no refit)")
    ap.add_argument("--out", type=Path, default=Path("experiments/08_gcag_improved_mri/results/job105"))
    ap.add_argument("--arms", default=",".join(MAIN_ARMS))
    ap.add_argument("--folds", default="0,1,2,3,4", help="parallel worker: one fold, e.g. 2")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N patients, no analysis")
    ap.add_argument("--shuffle-control", action="store_true", help="also run the shuffled-target control (gcag_plus, 1 seed)")
    ap.add_argument("--shuffle-only", action="store_true", help="run only the shuffled-target control (no arm parts)")
    ap.add_argument("--no-analyse", action="store_true")
    ap.add_argument("--merge-only", action="store_true", help="no training: analyse the saved parts in --out")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    args.out.mkdir(parents=True, exist_ok=True)
    arms = args.arms.split(",")
    assert set(arms) <= set(ARMS), f"unknown arm in {arms}"

    import pandas as pd
    sys.path.insert(0, str(args.repo / "scripts"))
    import reproduce_geometry_baselines as rgb
    df = rgb.ensure_engineered_features(pd.read_csv(args.repo / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv"))
    df = df.sort_values("patient").reset_index(drop=True)
    cz = np.load(args.clouds_npz, allow_pickle=True)
    iz = np.load(args.inputs_npz, allow_pickle=True)
    assert [str(p) for p in cz["patients"]] == list(df["patient"]) == [str(p) for p in iz["patients"]], "patient order"
    n = args.limit or len(df)
    rx = df["rx_gy"].to_numpy(float)[:n]
    y = df["co_dmean_gy"].to_numpy(float)[:n]
    has_t1, has_t2 = iz["has_t1"][:n].astype(bool), iz["has_t2"][:n].astype(bool)
    data = {"patients": list(df["patient"])[:n], "folds": df["fold"].to_numpy(int)[:n],
            "points": cz["points"][:n].astype(np.float32), "glob": df[F_GEOM].to_numpy(np.float32)[:n],
            "y_gy": y, "rx": rx, "y_norm": y / rx, "min_dist": df["min_dist_mm"].to_numpy(float)[:n],
            "node_gy": iz["node_dose"][:n].astype(np.float32),
            "gap": np.nan_to_num(iz["gap_t2"][:n].astype(np.float32)) * has_t2[:, None, None, None],
            "nmri": node_mri_features(iz["t1_nodes"][:n], iz["t2_nodes"][:n], has_t1, has_t2, iz["is_tse"][:n])}
    assert F_GEOM[0] == "rx_gy", "gcag_no_geo relies on rx_gy being the first geometry feature"
    data["node_norm"] = data["node_gy"] / rx[:, None]
    data["gap"] = np.clip(data["gap"], -5.0, 5.0)
    folds = data["folds"]

    shuffle_res = None
    if not args.merge_only:
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"PyTorch {torch.__version__} | device={device} | arms={arms} | seeds={args.seeds} | n={n} | "
              f"T1 usable {int(has_t1.sum())}, T2 usable {int(has_t2.sum())}, point doses {int(np.isfinite(data['node_gy']).all(1).sum())}", flush=True)
        seeds = list(range(args.seeds))
        for a in ([] if args.shuffle_only else arms):
            print(f"\n== {NAMES[a]} ({ARMS[a]})", flush=True)
            run_arm(a, data, folds, seeds, device, args.max_epochs, args.patience, args.out,
                    run_folds=[int(f) for f in args.folds.split(",")])
        if args.shuffle_control or args.shuffle_only:
            perm = np.random.default_rng(SHUFFLE_SEED).permutation(n)
            ys, ns = data["y_norm"][perm], data["node_norm"][perm]
            p, _, _, _ = run_arm("gcag_plus", data, folds, [0], device, args.max_epochs, args.patience, None, ys, ns)
            yg = ys * rx
            mean_pred = np.array([yg[folds != f].mean() for f in folds])
            shuffle_res = [float(np.abs(p[:, 0] - yg).mean()), float(np.abs(mean_pred - yg).mean())]
            (args.out / "gcag_v2_shuffle_control.json").write_text(json.dumps(shuffle_res))
            print(f"shuffled control: {shuffle_res}", flush=True)
    if args.limit:
        print("Smoke test done (no analysis).")
        return
    if args.no_analyse:
        print("Parts saved; run --merge-only when all arms are done.")
        return
    sc = args.out / "gcag_v2_shuffle_control.json"
    if shuffle_res is None and sc.exists():
        shuffle_res = json.loads(sc.read_text())
    analyse(data, arms, args.out, args.baseline_oof, shuffle_res)


if __name__ == "__main__":
    main()
