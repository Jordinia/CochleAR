#!/usr/bin/env python3
"""Pre-registered Geometric Cross-Attention Graph (GCAG) L0 test (v2, n = 142, masks + Rx / F_GEOM only).

Question: does a bipartite cochlea-to-tumour cross-attention model with SE(3)-invariant geometric edge bias beat the
job 92 PointNet (A / B variants) and the geometry baselines (G2b 0.62627 Gy, G3 0.62413 Gy)
at predicting mean cochlear dose?

Strict input rule: tumour / cochlea surface point clouds (cached point_clouds_142.npz) plus
Rx (GCAG_L0_Rx) or F_GEOM 19 features (GCAG_L0_FGEOM). ZERO MRI inputs, ZERO dose maps or
dose-derived inputs.

Model (GeometricCrossAttentionDose, d_model=48, 4 heads, 1 cross-attention layer):
  - Nodes 0..255 are tumour, 256..319 are cochlea; per-node features are the first 7 columns
    [x, y, z, nx, ny, nz, mean_curv] (the node-type flag is implied by the bipartite split).
  - Cochlea nodes (queries) attend to tumour nodes (keys / values).
  - Attention logits get an additive learned bias from 6 SE(3)-invariant edge features
    computed in mm space after augmentation and before scaling.

Training and evaluation are in exact parity with job 92 / 93: frozen v2 5 folds, target
co_dmean_gy / rx_gy, L1 loss, AdamW(1e-3, wd 1e-3), batch 16, 300 epochs, patience 30,
inner 20% val split, 5 seeds (100 * f + s + 42), train-only augmentation, inner-train-only scalers.

Decision rule (fixed before seeing test results):
  adopt_gcag_for_l2 = True if GCAG_L0_FGEOM beats B_job92 (ensemble) with diff < 0 and 95% CI
  upper bound < 0 on All or Near (< 1.834 mm, n = 43); False otherwise; "unverified_no_job92_oof"
  when --job92-oof is not supplied. beats_geometry_best (vs G3) is recorded separately.

Outputs written to --out (default main_method/results/gcag_l0_job94/):
  gcag_l0_arm_summary.csv, gcag_l0_comparisons.csv, gcag_l0_per_fold.csv,
  gcag_l0_oof_predictions.csv, gcag_l0_summary.json, gcag_l0_attention_142.npz
"""
import argparse
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
from pointnet_ablation_check import gt4_metrics  # noqa: E402
from pointnet_l0_check import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    DEFAULT_BOOT_SEED,
    DEFAULT_DROPOUT,
    DEFAULT_INNER_VAL_FRAC,
    DEFAULT_JITTER_MM,
    DEFAULT_LR,
    DEFAULT_MAX_EPOCHS,
    DEFAULT_N_BOOT,
    DEFAULT_PATIENCE,
    DEFAULT_ROT_DEG,
    DEFAULT_SEEDS,
    DEFAULT_WEIGHT_DECAY,
    LEAKAGE_RATIO_LIMIT,
    N_COCHLEA_PTS,
    N_TUMOUR_PTS,
    SHUFFLE_SEED,
    augment_batch_mm,
    count_params,
    inner_split_indices,
    make_checkpoint,
    save_checkpoint,
    scale_points,
    seed_everything,
)
from cochlear_dose.baselines import CHECK_TOL_GY, F_GEOM, REPO_V2, run_oof  # noqa: E402
from cochlear_dose.stats import paired_bootstrap_ci  # noqa: E402

from cochlear_dose.models.gcag import DISTANCE_DECAY_MM, D_HEAD, D_MODEL, EDGE_FEATURE_DIM, EDGE_HIDDEN_DIM, NODE_FEATURE_DIM, N_HEADS, compute_edge_features, make_gcag_class  # moved unchanged to cochlear_dose/models/gcag.py
EXPECTED_PARAMS = {"GCAG_L0_Rx": 21781, "GCAG_L0_FGEOM": 22933}
ARM_GLOBAL_COLUMNS = {"GCAG_L0_Rx": ["rx_gy"], "GCAG_L0_FGEOM": F_GEOM}
ATTENTION_ARM = "GCAG_L0_FGEOM"


# ---------------------------------------------------------------- edge features and model


# ---------------------------------------------------------------- training
def train_one_fold_seed(
    points_all, glob_all, y_norm, rx_gy, tr_idx, te_idx, min_dist,
    seed, device, max_epochs=DEFAULT_MAX_EPOCHS, patience=DEFAULT_PATIENCE,
    batch_size=DEFAULT_BATCH_SIZE, lr=DEFAULT_LR, weight_decay=DEFAULT_WEIGHT_DECAY,
    rot_deg=DEFAULT_ROT_DEG, jitter_mm=DEFAULT_JITTER_MM,
):
    """Train one GCAG model with inner-val early stopping; return test predictions and diagnostics."""
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler

    seed_everything(seed)
    rng = np.random.default_rng(seed)

    in_tr, in_val = inner_split_indices(tr_idx, min_dist, DEFAULT_INNER_VAL_FRAC, rng)

    # Fit scaling strictly on inner-train
    xyz_scale = float(np.std(points_all[in_tr, :, 0:3]))
    curv_mean = float(np.mean(points_all[in_tr, :, 6]))
    curv_std = float(np.std(points_all[in_tr, :, 6]))
    g_scaler = StandardScaler().fit(glob_all[in_tr])

    def prepare_clean(index):
        pts_mm = points_all[index]
        pts_scaled = torch.from_numpy(scale_points(pts_mm, xyz_scale, curv_mean, curv_std)).to(device)
        edges = compute_edge_features(torch.from_numpy(np.ascontiguousarray(pts_mm)).to(device))
        return pts_scaled, edges

    pts_tr_clean_t, edge_tr_clean_t = prepare_clean(in_tr)
    pts_val_t, edge_val_t = prepare_clean(in_val)
    pts_te_t, edge_te_t = prepare_clean(te_idx)

    g_tr_t = torch.from_numpy(g_scaler.transform(glob_all[in_tr]).astype(np.float32)).to(device)
    g_val_t = torch.from_numpy(g_scaler.transform(glob_all[in_val]).astype(np.float32)).to(device)
    g_te_t = torch.from_numpy(g_scaler.transform(glob_all[te_idx]).astype(np.float32)).to(device)

    y_tr_np = y_norm[in_tr].astype(np.float32)
    y_val_t = torch.from_numpy(y_norm[in_val].astype(np.float32)).to(device)

    GeometricCrossAttentionDose = make_gcag_class()
    model = GeometricCrossAttentionDose(global_dim=glob_all.shape[1], dropout=DEFAULT_DROPOUT).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.L1Loss()

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    n_tr = len(in_tr)

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            b_rel = perm[start:start + batch_size]
            b_abs = in_tr[b_rel]
            b_pts_mm = augment_batch_mm(points_all[b_abs], rot_deg, jitter_mm, rng)
            b_edges = compute_edge_features(torch.from_numpy(np.ascontiguousarray(b_pts_mm)).to(device))
            b_pts = torch.from_numpy(scale_points(b_pts_mm, xyz_scale, curv_mean, curv_std)).to(device)
            b_g = g_tr_t[b_rel]
            b_y = torch.from_numpy(y_tr_np[b_rel]).to(device)

            opt.zero_grad()
            pred = model(b_pts, b_edges, b_g)
            loss = criterion(pred, b_y)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(pts_val_t, edge_val_t, g_val_t), y_val_t).item())

        if val_loss < best_val_loss - 1e-7:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tr_pred_norm = model(pts_tr_clean_t, edge_tr_clean_t, g_tr_t).cpu().numpy()
        val_pred_norm = model(pts_val_t, edge_val_t, g_val_t).cpu().numpy()
        te_pred_t, te_attn_t = model(pts_te_t, edge_te_t, g_te_t, return_attn=True)
        te_pred_norm = te_pred_t.cpu().numpy()
        te_attn = te_attn_t.cpu().numpy()

    tr_pred_gy = np.maximum(0.0, tr_pred_norm * rx_gy[in_tr])
    val_pred_gy = np.maximum(0.0, val_pred_norm * rx_gy[in_val])
    te_pred_gy = np.maximum(0.0, te_pred_norm * rx_gy[te_idx])
    tr_mae_gy = float(np.abs(tr_pred_gy - y_norm[in_tr] * rx_gy[in_tr]).mean())
    val_mae_gy = float(np.abs(val_pred_gy - y_norm[in_val] * rx_gy[in_val]).mean())

    return {
        "te_pred_gy": te_pred_gy,
        "te_attn": te_attn,
        "best_epoch": best_epoch,
        "best_val_l1_norm": best_val_loss,
        "train_mae_gy": tr_mae_gy,
        "inner_val_mae_gy": val_mae_gy,
        "n_params": count_params(model),
        "checkpoint": make_checkpoint(model, xyz_scale, curv_mean, curv_std, g_scaler),
    }


def run_gcag_cv(points_all, glob_all, y_norm, rx_gy, folds, min_dist, seeds, device, max_epochs, patience,
                weights_dir=None, weights_name=None, glob_columns=None):
    """5-fold CV x seeds; returns OOF seed matrix, per-fold stats, param count, and attention (n, seeds, 256)."""
    n = len(y_norm)
    seed_preds = np.full((n, len(seeds)), np.nan, dtype=np.float64)
    seed_attn = np.full((n, len(seeds), N_TUMOUR_PTS), np.nan, dtype=np.float32)
    fold_stats = []
    n_params = None

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        te_idx = np.where(folds == f)[0]
        f_tr_maes, f_val_maes, f_epochs = [], [], []
        for si, s in enumerate(seeds):
            res = train_one_fold_seed(
                points_all, glob_all, y_norm, rx_gy, tr_idx, te_idx, min_dist,
                seed=100 * f + s + 42, device=device, max_epochs=max_epochs, patience=patience,
            )
            seed_preds[te_idx, si] = res["te_pred_gy"]
            seed_attn[te_idx, si, :] = res["te_attn"]
            if weights_dir is not None:
                save_checkpoint(weights_dir, weights_name, f, s, res, glob_columns)
            f_tr_maes.append(res["train_mae_gy"])
            f_val_maes.append(res["inner_val_mae_gy"])
            f_epochs.append(res["best_epoch"])
            n_params = res["n_params"]
        fold_stats.append({
            "fold": f,
            "train_mae_mean": float(np.mean(f_tr_maes)),
            "inner_val_mae_mean": float(np.mean(f_val_maes)),
            "best_epoch_mean": float(np.mean(f_epochs)),
        })

    assert np.isfinite(seed_preds).all(), "non-finite GCAG OOF predictions"
    assert np.isfinite(seed_attn).all(), "non-finite GCAG attention"
    return seed_preds, fold_stats, n_params, seed_attn


# ---------------------------------------------------------------- selftest
def random_rotation_matrix(rng):
    """Uniform random 3D rotation matrix (float64) via QR of a Gaussian matrix."""
    q_matrix, r_matrix = np.linalg.qr(rng.normal(size=(3, 3)))
    q_matrix = q_matrix * np.sign(np.diag(r_matrix))
    if np.linalg.det(q_matrix) < 0:
        q_matrix[:, 0] *= -1.0
    return q_matrix


def run_selftest():
    import torch

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    GeometricCrossAttentionDose = make_gcag_class()
    batch = 3
    n_nodes = N_TUMOUR_PTS + N_COCHLEA_PTS

    pts_mm = rng.normal(0.0, 4.0, size=(batch, n_nodes, 8)).astype(np.float32)
    for part in (slice(0, N_TUMOUR_PTS), slice(N_TUMOUR_PTS, n_nodes)):
        normals = pts_mm[:, part, 3:6]
        pts_mm[:, part, 3:6] = normals / np.linalg.norm(normals, axis=-1, keepdims=True)
    pts_t = torch.from_numpy(pts_mm)

    # 1. Shapes
    edges = compute_edge_features(pts_t)
    assert tuple(edges.shape) == (batch, N_COCHLEA_PTS, N_TUMOUR_PTS, EDGE_FEATURE_DIM), edges.shape
    print(f"edge feature shape: {tuple(edges.shape)} OK")

    model_rx = GeometricCrossAttentionDose(global_dim=1)
    model_fg = GeometricCrossAttentionDose(global_dim=len(F_GEOM))
    model_fg.eval()
    glob = torch.randn(batch, len(F_GEOM))
    with torch.no_grad():
        pred, attn_mean = model_fg(pts_t, edges, glob, return_attn=True)
    assert tuple(pred.shape) == (batch,), pred.shape
    assert tuple(attn_mean.shape) == (batch, N_TUMOUR_PTS), attn_mean.shape
    assert torch.isfinite(pred).all() and torch.isfinite(attn_mean).all()
    print(f"prediction shape: {tuple(pred.shape)} | mean attention shape: {tuple(attn_mean.shape)} OK")

    # 2. SE(3) rotation invariance of edge features (xyz and normals rotated, plus translation)
    rotation = random_rotation_matrix(rng).astype(np.float32)
    translation = rng.normal(0.0, 5.0, size=(1, 1, 3)).astype(np.float32)
    rotated = pts_mm.copy()
    rotated[:, :, 0:3] = pts_mm[:, :, 0:3] @ rotation.T + translation
    rotated[:, :, 3:6] = pts_mm[:, :, 3:6] @ rotation.T
    edges_rot = compute_edge_features(torch.from_numpy(rotated))
    max_diff = float((edges - edges_rot).abs().max().item())
    print(f"SE(3) invariance: max |edge(x) - edge(Rx + t)| = {max_diff:.3e}")
    assert max_diff < 1e-5, f"edge features not SE(3) invariant (max diff {max_diff})"

    # 3. Zero-distance numerical stability (finite outputs and finite gradients)
    zero_pts = pts_mm.copy()
    zero_pts[:, N_TUMOUR_PTS:, 0:3] = zero_pts[:, :N_COCHLEA_PTS, 0:3]  # cochlea node i coincides with tumour node i
    zero_pts_t = torch.from_numpy(zero_pts).requires_grad_(True)
    zero_edges = compute_edge_features(zero_pts_t)
    assert torch.isfinite(zero_edges).all(), "non-finite edge features at d = 0"
    model_fg.train()
    zero_pred = model_fg(zero_pts_t, zero_edges, glob)
    assert torch.isfinite(zero_pred).all(), "non-finite output at d = 0"
    (zero_pred.sum() + zero_edges.sum()).backward()
    assert torch.isfinite(zero_pts_t.grad).all(), "non-finite gradient at d = 0"
    print("zero-distance stability: finite edge features, outputs, and input gradients OK")

    # 4. Attention rows sum to 1.0
    model_fg.eval()
    scaled = pts_t.clone()
    with torch.no_grad():
        tumour_h = model_fg.tumour_enc(scaled[:, :N_TUMOUR_PTS, :NODE_FEATURE_DIM])
        cochlea_h = model_fg.cochlea_enc(scaled[:, N_TUMOUR_PTS:, :NODE_FEATURE_DIM])
        query = model_fg.w_query(cochlea_h).view(batch, N_COCHLEA_PTS, N_HEADS, D_HEAD).permute(0, 2, 1, 3)
        key = model_fg.w_key(tumour_h).view(batch, N_TUMOUR_PTS, N_HEADS, D_HEAD).permute(0, 2, 1, 3)
        bias = model_fg.edge_bias_mlp(edges).permute(0, 3, 1, 2)
        attn = torch.softmax(torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(D_HEAD) + bias, dim=-1)
    row_sum_err = float((attn.sum(dim=-1) - 1.0).abs().max().item())
    print(f"attention row sums: max |sum - 1| = {row_sum_err:.3e} (shape {tuple(attn.shape)})")
    assert row_sum_err < 1e-5
    mean_row_sum = float(attn_mean.sum(dim=-1).mean().item())
    assert abs(mean_row_sum - 1.0) < 1e-5, f"mean attention over tumour nodes sums to {mean_row_sum}"

    # 5. Non-zero gradients on all submodules
    model_fg.train()
    model_fg.zero_grad()
    loss = model_fg(pts_t, edges, glob).abs().sum()
    loss.backward()
    submodules = ["tumour_enc", "cochlea_enc", "edge_bias_mlp", "w_query", "w_key", "w_value", "w_out",
                  "attn_norm", "ffn", "ffn_norm", "head"]
    for name in submodules:
        grad_total = sum(float(p.grad.abs().sum().item()) for p in getattr(model_fg, name).parameters())
        print(f"  grad |sum| {name:14s} = {grad_total:.4e}")
        assert grad_total > 0.0, f"zero gradient on {name}"
    print("non-zero gradients on all submodules OK")

    # 6. Parameter counts
    counts = {"GCAG_L0_Rx": count_params(model_rx), "GCAG_L0_FGEOM": count_params(model_fg)}
    for name, value in counts.items():
        print(f"params {name}: {value:,}")
        assert value == EXPECTED_PARAMS[name], f"{name}: expected {EXPECTED_PARAMS[name]}, got {value}"
    print("SELFTEST PASSED")


# ---------------------------------------------------------------- analysis helpers
def attention_distance_correlation(points, attention_mean):
    """Spearman correlation between tumour-node attention and distance to the cochlea (mm)."""
    from scipy.stats import spearmanr

    tumour_xyz = points[:, :N_TUMOUR_PTS, 0:3].astype(np.float64)
    cochlea_xyz = points[:, N_TUMOUR_PTS:N_TUMOUR_PTS + N_COCHLEA_PTS, 0:3].astype(np.float64)
    delta = tumour_xyz[:, :, None, :] - cochlea_xyz[:, None, :, :]
    min_distance = np.sqrt((delta ** 2).sum(axis=-1)).min(axis=2)  # (n, 256)

    per_patient = np.array([spearmanr(attention_mean[i], min_distance[i])[0] for i in range(len(points))], dtype=np.float64)
    pooled = float(spearmanr(attention_mean.ravel(), min_distance.ravel())[0])
    valid = np.isfinite(per_patient)
    stats = {
        "per_patient_mean_rho": float(np.mean(per_patient[valid])),
        "per_patient_median_rho": float(np.median(per_patient[valid])),
        "per_patient_fraction_negative": float(np.mean(per_patient[valid] < 0.0)),
        "pooled_rho": pooled,
        "expected_sign": "negative",
        "n_patients_valid": int(valid.sum()),
    }
    return stats, min_distance


def main():
    ap = argparse.ArgumentParser(description="Pre-registered GCAG L0 test (masks + Rx / F_GEOM only).")
    ap.add_argument("--repo", type=Path, help="Jordhie's GammaKnife_Cochlear_Dose checkout (commit e45ea5f)")
    ap.add_argument("--v2-csv", type=Path, help="Offline v2 CSV (alternative to --repo, e.g. surface_shape_merged_v2.csv)")
    ap.add_argument("--clouds-npz", type=Path, help="Cached point_clouds_142.npz from job 92")
    ap.add_argument("--job92-oof", type=Path, help="Optional job 92 pointnet_l0_oof_predictions.csv")
    ap.add_argument("--out", type=Path, default=Path("main_method/results/gcag_l0_job94"))
    ap.add_argument("--workers", type=int, default=4, help="Accepted for launcher parity; unused")
    ap.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    ap.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    ap.add_argument("--selftest", action="store_true", help="Run architecture self-tests and exit")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return

    if not args.clouds_npz:
        ap.error("--clouds-npz is required")
    if not args.repo and not args.v2_csv:
        ap.error("Provide either --repo or --v2-csv")

    import pandas as pd
    import torch
    from scipy.stats import wilcoxon

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"SLURM_JOB_ID: {os.environ.get('SLURM_JOB_ID', 'local')} | PyTorch {torch.__version__} | device={device}")

    repo_commit = "e45ea5f (via v2-csv)" if args.v2_csv else "unknown"
    if args.repo:
        sys.path.insert(0, str(args.repo / "scripts"))
        import reproduce_geometry_baselines as rgb
        inv = pd.read_csv(args.repo / "datasets/patient_feature_inventory_142.csv").sort_values("patient").reset_index(drop=True)
        df = rgb.ensure_engineered_features(
            pd.read_csv(args.repo / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")
        ).sort_values("patient").reset_index(drop=True)
        assert (df["patient"] == inv["patient"]).all() and (df["fold"] == inv["fold"]).all()
        assert list(rgb.F_GEOM) == F_GEOM
        if (args.repo / ".git").exists():
            try:
                repo_commit = subprocess.check_output(
                    ["git", "-C", str(args.repo), "rev-parse", "--short", "HEAD"], text=True
                ).strip()
            except Exception:
                pass
        print(f"repo commit: {repo_commit}")
    else:
        df = pd.read_csv(args.v2_csv).sort_values("patient").reset_index(drop=True)

    cdata = np.load(args.clouds_npz, allow_pickle=True)
    assert [str(p) for p in cdata["patients"]] == list(df["patient"]), "cached point_clouds_142.npz patient order mismatch"
    points = cdata["points"].astype(np.float32)
    assert points.shape[1] == N_TUMOUR_PTS + N_COCHLEA_PTS and points.shape[2] >= NODE_FEATURE_DIM, points.shape
    print(f"Loaded cached point clouds: {args.clouds_npz} | shape={points.shape}")

    assert F_GEOM[0] == "rx_gy", "expected rx_gy as F_GEOM[0]"
    y_gy = df["co_dmean_gy"].to_numpy(float)
    rx_gy = df["rx_gy"].to_numpy(float)
    y_norm = y_gy / rx_gy
    y_gt4 = df["exceed_4gy"].to_numpy(int)
    d_min = df["min_dist_mm"].to_numpy(float)
    folds = df["fold"].to_numpy(int)
    near_cut = float(np.quantile(d_min, 1.0 / 3.0))
    groups = {
        "All": np.ones(len(df), dtype=bool),
        "Near": d_min < near_cut,
        "gt4Gy": y_gt4 == 1,
    }
    print(f"Cohort n={len(df)} | Near: min_dist < {near_cut:.3f} mm (n={int(groups['Near'].sum())}) | "
          f">4 Gy: n={int(groups['gt4Gy'].sum())}")

    # 1. Mandatory baseline reproduction gate
    base_preds = {}
    for kind in ("G2b", "G3"):
        p0, _ = run_oof(df, F_GEOM, kind)
        mae0 = float(np.abs(p0 - y_gy).mean())
        ok = abs(mae0 - REPO_V2[kind]) <= CHECK_TOL_GY
        print(f"Baseline check {kind}: MAE = {mae0:.5f} Gy vs repo v2 {REPO_V2[kind]:.5f} Gy -> {'OK' if ok else 'MISMATCH'}")
        if not ok:
            raise RuntimeError(f"STOP: {kind} failed to reproduce repo v2 MAE")
        base_preds[kind] = p0

    glob_by_arm = {name: df[cols].to_numpy(np.float32) for name, cols in ARM_GLOBAL_COLUMNS.items()}
    print(f"Global dims: GCAG_L0_Rx = {glob_by_arm['GCAG_L0_Rx'].shape[1]}, GCAG_L0_FGEOM = {glob_by_arm['GCAG_L0_FGEOM'].shape[1]}")
    seeds = list(range(args.seeds))

    # 2. Mandatory shuffled-target leakage control (GCAG_L0_FGEOM, 1 seed/fold)
    shuf_rng = np.random.default_rng(SHUFFLE_SEED)
    y_norm_shuf = y_norm[shuf_rng.permutation(len(df))]
    y_gy_shuf = y_norm_shuf * rx_gy
    shuf_preds, _, _, _ = run_gcag_cv(
        points, glob_by_arm["GCAG_L0_FGEOM"], y_norm_shuf, rx_gy, folds, d_min,
        seeds=[0], device=device, max_epochs=args.max_epochs, patience=args.patience,
    )
    mean_pred_oof = np.array([y_gy_shuf[folds != f].mean() for f in folds], dtype=np.float64)
    shuf_mae = float(np.abs(shuf_preds[:, 0] - y_gy_shuf).mean())
    always_mean_mae = float(np.abs(mean_pred_oof - y_gy_shuf).mean())
    shuf_ratio = shuf_mae / max(always_mean_mae, 1e-8)
    print("\n== Shuffled-target leakage control (GCAG_L0_FGEOM, 1 seed/fold) ==")
    print(f"Shuffled OOF MAE = {shuf_mae:.4f} Gy vs always-predict-mean MAE = {always_mean_mae:.4f} Gy (ratio = {shuf_ratio:.3f})")
    if shuf_ratio < LEAKAGE_RATIO_LIMIT:
        raise RuntimeError(
            f"STOP: possible data leakage! Shuffled MAE ({shuf_mae:.4f}) < {LEAKAGE_RATIO_LIMIT:.2f} * mean MAE ({always_mean_mae:.4f})"
        )

    # 3. Optional job 92 OOF predictions (A and B, 5 seeds each)
    arm_preds = {}
    arm_params = {"G2b": 20, "G3": -1}
    if args.job92_oof and args.job92_oof.exists():
        j92 = pd.read_csv(args.job92_oof).sort_values("patient").reset_index(drop=True)
        assert list(j92["patient"]) == list(df["patient"]), "job92 OOF patient order mismatch"
        arm_preds["A_job92"] = np.column_stack([j92[f"pred_A_Points_Rx_s{si}"].to_numpy(float) for si in range(5)])
        arm_preds["B_job92"] = np.column_stack([j92[f"pred_B_Points_Rx_FGEOM_s{si}"].to_numpy(float) for si in range(5)])
        arm_params["A_job92"] = 17665
        arm_params["B_job92"] = 18817
        for name in ("A_job92", "B_job92"):
            print(f"Loaded job-92 {name}: ensemble MAE = {np.abs(arm_preds[name].mean(axis=1) - y_gy).mean():.5f} Gy")

    # 4. Pre-registered GCAG arms
    fold_rows = []
    for kind in ("G2b", "G3"):
        p0 = base_preds[kind]
        row_f = {"arm": f"{kind} (base)", "overall_mae": float(np.abs(p0 - y_gy).mean())}
        for f in range(5):
            mf = folds == f
            row_f[f"fold_{f}_mae"] = float(np.abs(p0[mf] - y_gy[mf]).mean())
            row_f[f"fold_{f}_train_mae"] = np.nan
            row_f[f"fold_{f}_inner_val_mae"] = np.nan
            row_f[f"fold_{f}_best_epoch"] = np.nan
        fold_rows.append(row_f)

    arm_attn = {}
    for arm_name in ("GCAG_L0_Rx", "GCAG_L0_FGEOM"):
        print(f"\n== {arm_name} ({len(seeds)} seeds x 5 folds) ==")
        smat, fstats, n_params, attn_seed = run_gcag_cv(
            points, glob_by_arm[arm_name], y_norm, rx_gy, folds, d_min,
            seeds=seeds, device=device, max_epochs=args.max_epochs, patience=args.patience,
            weights_dir=out_dir / "weights", weights_name="gcag" if arm_name == "GCAG_L0_FGEOM" else "gcag_points_only",
            glob_columns=ARM_GLOBAL_COLUMNS[arm_name],
        )
        arm_preds[arm_name] = smat
        arm_params[arm_name] = n_params
        arm_attn[arm_name] = attn_seed
        ens_mae = float(np.abs(smat.mean(axis=1) - y_gy).mean())
        print(f"{arm_name}: params={n_params} | ensemble MAE = {ens_mae:.5f} Gy")
        row_f = {"arm": arm_name, "overall_mae": ens_mae}
        for fs in fstats:
            f = fs["fold"]
            mf = folds == f
            row_f[f"fold_{f}_mae"] = float(np.abs(smat.mean(axis=1)[mf] - y_gy[mf]).mean())
            row_f[f"fold_{f}_train_mae"] = fs["train_mae_mean"]
            row_f[f"fold_{f}_inner_val_mae"] = fs["inner_val_mae_mean"]
            row_f[f"fold_{f}_best_epoch"] = fs["best_epoch_mean"]
        fold_rows.append(row_f)

    # 5. Arm summary (ensemble + single-seed + >4 Gy flagging)
    summary_rows = []
    for name in ("G2b", "G3"):
        p = base_preds[name]
        gm = gt4_metrics(y_gt4, p)
        summary_rows.append({
            "arm": name,
            "n_params": arm_params[name],
            "ens_mae_All": float(np.abs(p - y_gy).mean()),
            "ens_mae_Near": float(np.abs(p[groups["Near"]] - y_gy[groups["Near"]]).mean()),
            "ens_mae_gt4Gy": float(np.abs(p[groups["gt4Gy"]] - y_gy[groups["gt4Gy"]]).mean()),
            "seed_mae_All_mean": np.nan, "seed_mae_All_std": np.nan,
            "seed_mae_Near_mean": np.nan, "seed_mae_Near_std": np.nan,
            "seed_mae_gt4Gy_mean": np.nan, "seed_mae_gt4Gy_std": np.nan,
            "mean_patient_seed_std_gy": np.nan,
            "ens_gt4_sens": gm["sens"], "ens_gt4_spec": gm["spec"], "ens_gt4_auc": gm["auc"],
            "ens_gt4_tp": gm["tp"], "ens_gt4_fp": gm["fp"],
            "seed_gt4_sens_mean": np.nan, "seed_gt4_spec_mean": np.nan, "seed_gt4_auc_mean": np.nan,
            "s0_All": np.nan, "s1_All": np.nan, "s2_All": np.nan, "s3_All": np.nan, "s4_All": np.nan,
        })

    for name, smat in arm_preds.items():
        ens = smat.mean(axis=1)
        gm_ens = gt4_metrics(y_gt4, ens)
        n_cols = smat.shape[1]
        s_all = [float(np.abs(smat[:, i] - y_gy).mean()) for i in range(n_cols)]
        s_near = [float(np.abs(smat[groups["Near"], i] - y_gy[groups["Near"]]).mean()) for i in range(n_cols)]
        s_gt4 = [float(np.abs(smat[groups["gt4Gy"], i] - y_gy[groups["gt4Gy"]]).mean()) for i in range(n_cols)]
        gms = [gt4_metrics(y_gt4, smat[:, i]) for i in range(n_cols)]
        row_s = {
            "arm": name,
            "n_params": arm_params[name],
            "ens_mae_All": float(np.abs(ens - y_gy).mean()),
            "ens_mae_Near": float(np.abs(ens[groups["Near"]] - y_gy[groups["Near"]]).mean()),
            "ens_mae_gt4Gy": float(np.abs(ens[groups["gt4Gy"]] - y_gy[groups["gt4Gy"]]).mean()),
            "seed_mae_All_mean": float(np.mean(s_all)), "seed_mae_All_std": float(np.std(s_all, ddof=0)),
            "seed_mae_Near_mean": float(np.mean(s_near)), "seed_mae_Near_std": float(np.std(s_near, ddof=0)),
            "seed_mae_gt4Gy_mean": float(np.mean(s_gt4)), "seed_mae_gt4Gy_std": float(np.std(s_gt4, ddof=0)),
            "mean_patient_seed_std_gy": float(smat.std(axis=1, ddof=0).mean()),
            "ens_gt4_sens": gm_ens["sens"], "ens_gt4_spec": gm_ens["spec"], "ens_gt4_auc": gm_ens["auc"],
            "ens_gt4_tp": gm_ens["tp"], "ens_gt4_fp": gm_ens["fp"],
            "seed_gt4_sens_mean": float(np.mean([g["sens"] for g in gms])),
            "seed_gt4_spec_mean": float(np.mean([g["spec"] for g in gms])),
            "seed_gt4_auc_mean": float(np.mean([g["auc"] for g in gms])),
        }
        for si in range(5):
            row_s[f"s{si}_All"] = s_all[si] if si < len(s_all) else np.nan
        summary_rows.append(row_s)

    # 6. Paired bootstrap comparisons (ensemble AND each single seed)
    pairs = [
        ("GCAG_L0_FGEOM", "G3"),
        ("GCAG_L0_FGEOM", "G2b"),
        ("GCAG_L0_Rx", "G3"),
        ("GCAG_L0_Rx", "G2b"),
        ("GCAG_L0_FGEOM", "GCAG_L0_Rx"),
    ]
    if "B_job92" in arm_preds:
        pairs.insert(0, ("GCAG_L0_FGEOM", "B_job92"))
        pairs.insert(3, ("GCAG_L0_Rx", "A_job92"))

    boot_rng = np.random.default_rng(DEFAULT_BOOT_SEED)
    comp_rows = []

    def get_pred(name, mode):
        if name in base_preds:
            return base_preds[name]
        smat = arm_preds[name]
        if mode == "ensemble":
            return smat.mean(axis=1)
        return smat[:, int(mode[1:])]

    modes = ["ensemble"] + [f"s{si}" for si in range(len(seeds))]
    for a_new, a_ref in pairs:
        for mode in modes:
            p_new = get_pred(a_new, mode)
            p_ref = get_pred(a_ref, mode)
            for gname, mask in groups.items():
                e_ref = np.abs(p_ref[mask] - y_gy[mask])
                e_new = np.abs(p_new[mask] - y_gy[mask])
                diff = e_new - e_ref
                _, ci_lo, ci_hi = paired_bootstrap_ci(diff, args.n_boot, boot_rng)
                try:
                    wp = float(wilcoxon(e_new, e_ref).pvalue)
                except ValueError:
                    wp = np.nan
                comp_rows.append({
                    "comparison": f"{a_new} vs {a_ref}",
                    "arm_new": a_new,
                    "arm_ref": a_ref,
                    "mode": mode,
                    "subgroup": gname,
                    "n": int(mask.sum()),
                    "mae_ref": float(e_ref.mean()),
                    "mae_new": float(e_new.mean()),
                    "diff_new_minus_ref": float(diff.mean()),
                    "ci_lo": ci_lo,
                    "ci_hi": ci_hi,
                    "ci_excl_zero_better": bool(diff.mean() < 0.0 and ci_hi < 0.0),
                    "wilcoxon_p": wp,
                })

    sum_df = pd.DataFrame(summary_rows)
    comp_df = pd.DataFrame(comp_rows)
    fold_df = pd.DataFrame(fold_rows)

    oof_df = pd.DataFrame({
        "patient": df["patient"],
        "fold": folds,
        "co_dmean_gy": y_gy,
        "min_dist_mm": d_min,
        "exceed_4gy": y_gt4,
        "pred_G2b": base_preds["G2b"],
        "pred_G3": base_preds["G3"],
    })
    for name, smat in arm_preds.items():
        oof_df[f"pred_{name}_ens"] = smat.mean(axis=1)
        oof_df[f"std_{name}_seeds"] = smat.std(axis=1, ddof=0)
        for si in range(smat.shape[1]):
            oof_df[f"pred_{name}_s{si}"] = smat[:, si]

    sum_df.to_csv(out_dir / "gcag_l0_arm_summary.csv", index=False)
    comp_df.to_csv(out_dir / "gcag_l0_comparisons.csv", index=False)
    fold_df.to_csv(out_dir / "gcag_l0_per_fold.csv", index=False)
    oof_df.to_csv(out_dir / "gcag_l0_oof_predictions.csv", index=False)

    # 7. Attention export and attention-vs-distance Spearman correlation (GCAG_L0_FGEOM)
    attention_mean = arm_attn[ATTENTION_ARM].mean(axis=1).astype(np.float32)  # (142, 256), mean over seeds
    assert attention_mean.shape == (len(df), N_TUMOUR_PTS), attention_mean.shape
    attn_stats, min_distance_mm = attention_distance_correlation(points, attention_mean)
    np.savez_compressed(
        out_dir / "gcag_l0_attention_142.npz",
        patients=np.array(list(df["patient"]), dtype=object),
        attention_mean=attention_mean,
        tumour_xyz_mm=points[:, :N_TUMOUR_PTS, 0:3].astype(np.float32),
        min_dist_to_cochlea_mm=min_distance_mm.astype(np.float32),
        arm=np.array([ATTENTION_ARM], dtype=object),
    )

    # 8. Fixed pre-registered decision rule
    def hit_summary(arm_new, arm_ref):
        sub = comp_df[(comp_df["arm_new"] == arm_new) & (comp_df["arm_ref"] == arm_ref) & (comp_df["subgroup"].isin(["All", "Near"]))]
        ens_hits = sub[(sub["mode"] == "ensemble") & (sub["ci_excl_zero_better"])]
        seed_all = int(sub[(sub["mode"] != "ensemble") & (sub["subgroup"] == "All")]["ci_excl_zero_better"].sum())
        seed_near = int(sub[(sub["mode"] != "ensemble") & (sub["subgroup"] == "Near")]["ci_excl_zero_better"].sum())
        return {
            "ensemble_beats": bool(len(ens_hits) > 0),
            "ensemble_hit_subgroups": list(ens_hits["subgroup"]),
            "single_seeds_beat_All": f"{seed_all}/{len(seeds)}",
            "single_seeds_beat_Near": f"{seed_near}/{len(seeds)}",
        }

    if "B_job92" in arm_preds:
        vs_b_job92 = hit_summary("GCAG_L0_FGEOM", "B_job92")
        adopt_gcag_for_l2 = bool(vs_b_job92["ensemble_beats"])
    else:
        vs_b_job92 = None
        adopt_gcag_for_l2 = "unverified_no_job92_oof"

    interpretation = {
        "adopt_gcag_for_l2": adopt_gcag_for_l2,
        "fgeom_vs_B_job92": vs_b_job92 if vs_b_job92 is not None else "unverified_no_job92_oof",
        "rx_vs_A_job92": hit_summary("GCAG_L0_Rx", "A_job92") if "A_job92" in arm_preds else "unverified_no_job92_oof",
        "beats_geometry_best_G3": hit_summary("GCAG_L0_FGEOM", "G3"),
        "beats_geometry_G2b": hit_summary("GCAG_L0_FGEOM", "G2b"),
        "rx_arm_beats_G3": hit_summary("GCAG_L0_Rx", "G3"),
        "fgeom_beats_rx_arm": hit_summary("GCAG_L0_FGEOM", "GCAG_L0_Rx"),
    }

    job92_repro = None
    if "B_job92" in arm_preds:
        job92_repro = {
            "b_job92_mae_gy": float(np.abs(arm_preds["B_job92"].mean(axis=1) - y_gy).mean()),
            "gcag_fgeom_mae_gy": float(np.abs(arm_preds["GCAG_L0_FGEOM"].mean(axis=1) - y_gy).mean()),
        }

    summary = {
        "decision_rule": "adopt_gcag_for_l2 = GCAG_L0_FGEOM beats B_job92 (ensemble) with diff < 0 and 95% CI upper < 0 on All or Near",
        "interpretation": interpretation,
        "baseline_mae_gy": {k: float(np.abs(v - y_gy).mean()) for k, v in base_preds.items()},
        "job92_comparison": job92_repro,
        "shuffled_control": {
            "arm": ATTENTION_ARM,
            "shuffle_seed": SHUFFLE_SEED,
            "shuffled_oof_mae_gy": shuf_mae,
            "always_mean_mae_gy": always_mean_mae,
            "ratio": shuf_ratio,
            "limit": LEAKAGE_RATIO_LIMIT,
            "passed": bool(shuf_ratio >= LEAKAGE_RATIO_LIMIT),
        },
        "attention_distance_spearman": attn_stats,
        "param_counts": arm_params,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "repo_commit": repo_commit,
        "torch_version": torch.__version__,
        "device": str(device),
        "n_boot": args.n_boot,
        "boot_seed": DEFAULT_BOOT_SEED,
        "seeds": args.seeds,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "near_cut_mm": near_cut,
        "inputs": "masks (cached point clouds) + Rx / F_GEOM only; no MRI; no dose maps",
    }
    (out_dir / "gcag_l0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    print("\n== Arm Summary (Ensemble & Single-Seed MAE + >4 Gy Flagging) ==")
    cols_show = ["arm", "n_params", "ens_mae_All", "ens_mae_Near", "ens_mae_gt4Gy",
                 "seed_mae_All_mean", "seed_mae_All_std", "mean_patient_seed_std_gy",
                 "ens_gt4_sens", "ens_gt4_spec", "ens_gt4_auc", "ens_gt4_tp", "ens_gt4_fp"]
    print(sum_df[cols_show].round(4).to_string(index=False))

    print(f"\n== Ensemble Paired Bootstrap Comparisons (diff < 0 = new better, {args.n_boot} draws) ==")
    print(comp_df[comp_df["mode"] == "ensemble"][
        ["comparison", "subgroup", "n", "mae_ref", "mae_new", "diff_new_minus_ref", "ci_lo", "ci_hi", "ci_excl_zero_better", "wilcoxon_p"]
    ].round(4).to_string(index=False))

    print("\n== Single-Seed Summary (count of seeds with 95% CI upper bound < 0) ==")
    for a_new, a_ref in pairs:
        for sg in ("All", "Near", "gt4Gy"):
            sub = comp_df[(comp_df["arm_new"] == a_new) & (comp_df["arm_ref"] == a_ref) & (comp_df["mode"] != "ensemble") & (comp_df["subgroup"] == sg)]
            if len(sub):
                print(f"  {a_new:14s} vs {a_ref:14s} [{sg:5s}]: {int(sub['ci_excl_zero_better'].sum())}/{len(sub)} seeds beat ref | "
                      f"mean diff={sub['diff_new_minus_ref'].mean():+.4f} Gy")

    print("\n== Per-Fold MAE & Train vs Inner-Val Check ==")
    print(fold_df.round(4).to_string(index=False))

    print("\n== Attention vs distance to cochlea (GCAG_L0_FGEOM, expected negative) ==")
    print(json.dumps(attn_stats, indent=2))
    print("\n== FIXED INTERPRETATION ==")
    print(json.dumps(interpretation, indent=2))


if __name__ == "__main__":
    main()
