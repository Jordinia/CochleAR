#!/usr/bin/env python3
"""Pre-registered PointNet / DeepSets L0 test (v2, masks only, no MRI, no dose).

Question: can a small point-cloud model learn useful tumour/cochlea shape directly from
the masks that Jordhie's v2 tabular baselines (G2b Elastic Net, G3 GPR) cannot?

Inputs (reusing surface_shape_check.py exact 0.5 mm isotropic surface extraction):
  - Centered on the cochlea volume centroid (mm).
  - Mirrored along x (left-right) so the tumour centroid is always on +x (>= 0).
  - Tumour: 256 surface points within 10 mm of the cochlea (FPS starting at closest point;
    if fewer than 256 points lie in the 10 mm patch, take the 256 closest tumour surface points).
  - Cochlea: 64 surface points (FPS starting at closest point to tumour).
  - 8 per-point features: [x, y, z, nx, ny, nz, mean_curv, flag] (1=tumour, 0=cochlea).
  - Global input: Rx (Variant A) or F_GEOM 19 features incl. Rx (Variant B).
  - Target: co_dmean_gy / rx_gy (converted back to Gy and clipped at 0).

Model & training (fixed, zero tuning on test folds):
  - Shared MLP (64, 128) with LayerNorm + ReLU -> max pool -> head (64, 1) with Dropout(0.3).
  - AdamW (lr=1e-3, weight_decay=1e-3), L1 loss on dose/Rx, batch 16, max 300 epochs.
  - Early stopping (patience 30) on 20% inner-val split of the outer training fold.
  - Train augmentation (in mm before scaling): random 3D rotation +/-10 deg + 0.2 mm jitter.
  - 5 seeds per fold; ensemble mean + per-patient seed-to-seed std.
  - Shuffled-target control (Variant B, 1 seed/fold) to rule out leakage.

Decision rule (fixed before seeing test results):
  - CONTINUE_TO_GRAPH_L0 if A or B beats G2b with diff < 0 and 95% CI upper bound < 0
    on All or Near (< 1.834 mm, n = 43); otherwise DROP_GRAPH_APPROACH.
"""
import argparse
import collections
import copy
import json
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
from cochlear_dose.dicom_io import TUMOUR_NAMES, index_folder, rasterize_union, roi_contours  # noqa: E402
from cochlear_dose.baselines import CHECK_TOL_GY, F_GEOM, REPO_V2, run_oof  # noqa: E402
from cochlear_dose.geometry import COCH_SMOOTH_SIGMA_MM, ISO_SPACING_MM, PAD_MM, SMOOTH_SIGMA_MM, extract_surface, mask_centroid_xyz, pick_struct_mask_only  # noqa: E402
from cochlear_dose.stats import paired_bootstrap_ci  # noqa: E402

# ---------------------------------------------------------------- fixed constants
from cochlear_dose.models.pointnet import DEFAULT_DROPOUT, make_pointnet_class  # moved unchanged to cochlear_dose/models/pointnet.py
from cochlear_dose.points import N_COCHLEA_PTS, N_TUMOUR_PTS  # moved unchanged to cochlear_dose/points.py
N_TOTAL_PTS = N_TUMOUR_PTS + N_COCHLEA_PTS
PATCH_RADIUS_MM = 10.0

DEFAULT_MAX_EPOCHS = 300
DEFAULT_PATIENCE = 30
DEFAULT_BATCH_SIZE = 16
DEFAULT_LR = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-3
DEFAULT_ROT_DEG = 10.0
DEFAULT_JITTER_MM = 0.2
DEFAULT_SEEDS = 5
DEFAULT_INNER_VAL_FRAC = 0.2
DEFAULT_N_BOOT = 10000
DEFAULT_BOOT_SEED = 42
SHUFFLE_SEED = 999
LEAKAGE_RATIO_LIMIT = 0.88


# ---------------------------------------------------------------- point sampling
def fps_indices(pts, k, start_idx=0):
    """Deterministic farthest-point sampling returning k indices into pts."""
    n = len(pts)
    if n == 0:
        raise ValueError("cannot sample from empty point array")
    if n <= k:
        reps = int(math.ceil(k / n))
        return np.resize(np.arange(n, dtype=np.int64), k)

    selected = np.empty(k, dtype=np.int64)
    selected[0] = int(start_idx)
    min_d2 = np.sum((pts - pts[selected[0]]) ** 2, axis=1)
    for i in range(1, k):
        next_idx = int(np.argmax(min_d2))
        selected[i] = next_idx
        d2 = np.sum((pts - pts[next_idx]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)
    return selected


def build_point_cloud_from_masks(tum, coc, origin_xyz, spacing_mm=ISO_SPACING_MM, backend="auto"):
    """Extract centered, mirrored 320x8 point cloud from tumour and cochlea binary masks."""
    from scipy.spatial import cKDTree

    if not tum.any() or not coc.any():
        raise ValueError("empty tumour or cochlea mask")

    tv_pts, tv_areas, tv_normals, tv_curv, _, be_used = extract_surface(
        tum, origin_xyz, spacing_mm=spacing_mm, smooth_sigma_mm=SMOOTH_SIGMA_MM, backend=backend
    )
    coc_pts, coc_areas, coc_normals, coc_curv, _, _ = extract_surface(
        coc, origin_xyz, spacing_mm=spacing_mm, smooth_sigma_mm=COCH_SMOOTH_SIGMA_MM, backend=backend
    )

    keep_tv = tv_areas > 1e-12
    tv_pts, tv_normals, tv_curv = tv_pts[keep_tv], tv_normals[keep_tv], tv_curv[keep_tv]
    keep_co = coc_areas > 1e-12
    coc_pts, coc_normals, coc_curv = coc_pts[keep_co], coc_normals[keep_co], coc_curv[keep_co]

    c_coc = mask_centroid_xyz(coc, origin_xyz, spacing_mm=spacing_mm)
    c_tv = mask_centroid_xyz(tum, origin_xyz, spacing_mm=spacing_mm)

    # Center on cochlea centroid and mirror sagittal x so tumour centroid is always +x (>= 0).
    tv_c = tv_pts - c_coc
    coc_c = coc_pts - c_coc
    tv_n = tv_normals.copy()
    coc_n = coc_normals.copy()
    mirrored = bool((c_tv - c_coc)[0] < 0.0)
    if mirrored:
        tv_c[:, 0] *= -1.0
        coc_c[:, 0] *= -1.0
        tv_n[:, 0] *= -1.0
        coc_n[:, 0] *= -1.0

    # Tumour surface distances to cochlea surface
    d_tv_to_coc, _ = cKDTree(coc_c).query(tv_c, k=1)
    min_dist_mask_mm = float(d_tv_to_coc.min())
    patch_idx = np.where(d_tv_to_coc <= PATCH_RADIUS_MM)[0]
    n_patch10 = int(len(patch_idx))

    fallback_used = False
    if n_patch10 >= N_TUMOUR_PTS:
        sub_pts = tv_c[patch_idx]
        start_local = int(np.argmin(d_tv_to_coc[patch_idx]))
        sel_local = fps_indices(sub_pts, N_TUMOUR_PTS, start_idx=start_local)
        tv_sel = patch_idx[sel_local]
    elif len(tv_c) >= N_TUMOUR_PTS:
        tv_sel = np.argsort(d_tv_to_coc)[:N_TUMOUR_PTS]
        fallback_used = True
    else:
        order = np.argsort(d_tv_to_coc)
        tv_sel = np.resize(order, N_TUMOUR_PTS)
        fallback_used = True

    # Cochlea surface points (FPS starting at closest point to tumour)
    d_coc_to_tv, _ = cKDTree(tv_c).query(coc_c, k=1)
    coc_start = int(np.argmin(d_coc_to_tv))
    coc_sel = fps_indices(coc_c, N_COCHLEA_PTS, start_idx=coc_start)

    tv_feats = np.column_stack([
        tv_c[tv_sel],
        tv_n[tv_sel],
        tv_curv[tv_sel],
        np.ones(N_TUMOUR_PTS, dtype=np.float64),
    ])
    coc_feats = np.column_stack([
        coc_c[coc_sel],
        coc_n[coc_sel],
        coc_curv[coc_sel],
        np.zeros(N_COCHLEA_PTS, dtype=np.float64),
    ])
    points = np.vstack([tv_feats, coc_feats]).astype(np.float32)
    return {
        "points": points,
        "mirrored": mirrored,
        "n_patch10": n_patch10,
        "fallback_closest256": fallback_used,
        "min_dist_mask_mm": min_dist_mask_mm,
        "surface_backend": be_used,
        "n_tv_total": int(len(tv_c)),
        "n_coc_total": int(len(coc_c)),
    }


def process_patient_cloud(item):
    """Load RTSTRUCT masks only (no MR pixels, no RTDOSE) and extract 320x8 point cloud."""
    import pydicom

    patient, files = item
    out = {"patient": patient}
    try:
        seq, struct_path = pick_struct_mask_only(files)
        out["seq_used"] = seq
        rs = pydicom.dcmread(struct_path)
        tum_planes, tum_pts, _, _ = roi_contours(rs, lambda n: n in TUMOUR_NAMES)
        coc_planes, coc_pts, _, _ = roi_contours(rs, lambda n: n.startswith("cochlea"))
        if len(tum_pts) == 0 or len(coc_pts) == 0:
            raise ValueError("empty contour point array")

        all_pts = np.vstack([tum_pts, coc_pts])
        lo = all_pts.min(axis=0) - PAD_MM
        hi = all_pts.max(axis=0) + PAD_MM
        h = ISO_SPACING_MM
        nx = int(math.ceil((hi[0] - lo[0]) / h)) + 1
        ny = int(math.ceil((hi[1] - lo[1]) / h)) + 1
        z_coords = lo[2] + np.arange(int(math.ceil((hi[2] - lo[2]) / h)) + 1, dtype=np.float64) * h
        shape = (len(z_coords), ny, nx)
        grid = (float(lo[0]), float(lo[1]), z_coords, h, h, h, shape)

        tum = rasterize_union(tum_planes, *grid) >= 0.5
        coc_frac = rasterize_union(coc_planes, *grid)
        coc = coc_frac >= 0.5
        if not coc.any() and coc_frac.max() > 0:
            coc = coc_frac >= (coc_frac.max() / 2.0)

        res = build_point_cloud_from_masks(tum, coc, (float(lo[0]), float(lo[1]), float(lo[2])), spacing_mm=h)
        out.update(res)
    except Exception as exc:
        out["error"] = repr(exc)[:240]
    return out


# ---------------------------------------------------------------- PyTorch model
def seed_everything(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_rotation_matrices_np(batch_size, max_deg, rng):
    """Rodrigues random 3D rotation matrices (B, 3, 3) with angle uniform in [-max_deg, +max_deg]."""
    axes = rng.normal(0.0, 1.0, size=(batch_size, 3))
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-12)
    angles = np.deg2rad(rng.uniform(-max_deg, max_deg, size=(batch_size,)))
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    K = np.zeros((batch_size, 3, 3), dtype=np.float32)
    K[:, 0, 1] = -axes[:, 2]
    K[:, 0, 2] = axes[:, 1]
    K[:, 1, 0] = axes[:, 2]
    K[:, 1, 2] = -axes[:, 0]
    K[:, 2, 0] = -axes[:, 1]
    K[:, 2, 1] = axes[:, 0]

    I = np.broadcast_to(np.eye(3, dtype=np.float32), (batch_size, 3, 3)).copy()
    R = I + sin_a[:, None, None].astype(np.float32) * K + (1.0 - cos_a)[:, None, None].astype(np.float32) * (K @ K)
    return R


def augment_batch_mm(pts_mm, max_deg, jitter_mm, rng):
    """Apply +/-max_deg 3D rotation (to xyz & normals) and Gaussian jitter (to xyz) in mm space."""
    out = pts_mm.copy()
    B = out.shape[0]
    R = random_rotation_matrices_np(B, max_deg, rng)  # (B, 3, 3)
    # Row vectors: x' = x @ R^T
    out[:, :, 0:3] = np.einsum("bni,bji->bnj", out[:, :, 0:3], R)
    out[:, :, 3:6] = np.einsum("bni,bji->bnj", out[:, :, 3:6], R)
    if jitter_mm > 0:
        out[:, :, 0:3] += rng.normal(0.0, jitter_mm, size=out[:, :, 0:3].shape).astype(np.float32)
    return out


def scale_points(pts_mm, xyz_scale, curv_mean, curv_std):
    """Scale xyz isotropically and standardize curvature; leave normals and flag untouched."""
    out = pts_mm.copy()
    out[:, :, 0:3] = out[:, :, 0:3] / max(float(xyz_scale), 1e-6)
    out[:, :, 6] = (out[:, :, 6] - float(curv_mean)) / max(float(curv_std), 1e-6)
    return out




def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def inner_split_indices(tr_idx, min_dist, val_frac, rng):
    """80/20 inner split of outer training fold stratified by min_dist tertiles."""
    from sklearn.model_selection import StratifiedShuffleSplit, ShuffleSplit

    d_tr = min_dist[tr_idx]
    q1, q2 = np.quantile(d_tr, [1.0 / 3.0, 2.0 / 3.0])
    strata = np.digitize(d_tr, [q1, q2])
    counts = np.bincount(strata, minlength=3)
    seed_i = int(rng.integers(0, 1_000_000))
    if counts.min() >= 2:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed_i)
        in_tr_rel, in_val_rel = next(splitter.split(np.zeros(len(tr_idx)), strata))
    else:
        splitter = ShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed_i)
        in_tr_rel, in_val_rel = next(splitter.split(np.zeros(len(tr_idx))))
    return tr_idx[in_tr_rel], tr_idx[in_val_rel]


def make_checkpoint(model, xyz_scale, curv_mean, curv_std, g_scaler, **extra):
    """Best weights plus the inner-train scaling needed to use them (output = dose / Rx; multiply by Rx for Gy)."""
    import torch
    return {
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "xyz_scale": xyz_scale, "curv_mean": curv_mean, "curv_std": curv_std,
        "glob_mean": torch.tensor(g_scaler.mean_), "glob_scale": torch.tensor(g_scaler.scale_),
        **extra,
    }


def save_checkpoint(weights_dir, model_name, fold, seed_idx, res, glob_columns):
    """Save one fold x seed network as <model_name>_f<fold>_s<seed_idx>.pt (torch.load gives a plain dict)."""
    import torch
    weights_dir = Path(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model_name, "fold": fold, "seed": 100 * fold + seed_idx + 42, "glob_columns": list(glob_columns),
                "best_epoch": res["best_epoch"], **res["checkpoint"]},
               weights_dir / f"{model_name}_f{fold}_s{seed_idx}.pt")


def train_one_fold_seed(
    points_all, glob_all, y_norm, rx_gy, tr_idx, te_idx, min_dist,
    seed, device, max_epochs=DEFAULT_MAX_EPOCHS, patience=DEFAULT_PATIENCE,
    batch_size=DEFAULT_BATCH_SIZE, lr=DEFAULT_LR, weight_decay=DEFAULT_WEIGHT_DECAY,
    rot_deg=DEFAULT_ROT_DEG, jitter_mm=DEFAULT_JITTER_MM,
):
    """Train one PointNetDose model with inner-val early stopping and return diagnostics + test preds."""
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

    pts_val_t = torch.from_numpy(scale_points(points_all[in_val], xyz_scale, curv_mean, curv_std)).to(device)
    pts_tr_clean_t = torch.from_numpy(scale_points(points_all[in_tr], xyz_scale, curv_mean, curv_std)).to(device)
    pts_te_t = torch.from_numpy(scale_points(points_all[te_idx], xyz_scale, curv_mean, curv_std)).to(device)

    g_tr_t = torch.from_numpy(g_scaler.transform(glob_all[in_tr]).astype(np.float32)).to(device)
    g_val_t = torch.from_numpy(g_scaler.transform(glob_all[in_val]).astype(np.float32)).to(device)
    g_te_t = torch.from_numpy(g_scaler.transform(glob_all[te_idx]).astype(np.float32)).to(device)

    y_tr_np = y_norm[in_tr].astype(np.float32)
    y_val_t = torch.from_numpy(y_norm[in_val].astype(np.float32)).to(device)

    PointNetDose = make_pointnet_class()
    model = PointNetDose(point_dim=8, global_dim=glob_all.shape[1], dropout=DEFAULT_DROPOUT).to(device)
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
            b_pts = torch.from_numpy(scale_points(b_pts_mm, xyz_scale, curv_mean, curv_std)).to(device)
            b_g = g_tr_t[b_rel]
            b_y = torch.from_numpy(y_tr_np[b_rel]).to(device)

            opt.zero_grad()
            pred = model(b_pts, b_g)
            loss = criterion(pred, b_y)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(pts_val_t, g_val_t)
            val_loss = float(criterion(val_pred, y_val_t).item())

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
        tr_pred_norm = model(pts_tr_clean_t, g_tr_t).cpu().numpy()
        val_pred_norm = model(pts_val_t, g_val_t).cpu().numpy()
        te_pred_norm = model(pts_te_t, g_te_t).cpu().numpy()

    tr_pred_gy = np.maximum(0.0, tr_pred_norm * rx_gy[in_tr])
    val_pred_gy = np.maximum(0.0, val_pred_norm * rx_gy[in_val])
    te_pred_gy = np.maximum(0.0, te_pred_norm * rx_gy[te_idx])
    tr_mae_gy = float(np.abs(tr_pred_gy - y_norm[in_tr] * rx_gy[in_tr]).mean())
    val_mae_gy = float(np.abs(val_pred_gy - y_norm[in_val] * rx_gy[in_val]).mean())

    return {
        "te_pred_gy": te_pred_gy,
        "best_epoch": best_epoch,
        "best_val_l1_norm": best_val_loss,
        "train_mae_gy": tr_mae_gy,
        "inner_val_mae_gy": val_mae_gy,
        "n_params": count_params(model),
        "checkpoint": make_checkpoint(model, xyz_scale, curv_mean, curv_std, g_scaler),
    }


def run_variant_cv(
    points_all, glob_all, y_norm, rx_gy, folds, min_dist,
    seeds, device, max_epochs, patience, weights_dir=None, weights_name=None, glob_columns=None,
):
    """Run 5-fold CV x seeds for one variant, returning OOF seed matrix and per-fold diagnostics."""
    n = len(y_norm)
    seed_preds = np.full((n, len(seeds)), np.nan, dtype=np.float64)
    fold_stats = []
    n_params = None

    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        te_idx = np.where(folds == f)[0]
        f_tr_maes, f_val_maes, f_epochs = [], [], []
        for si, s in enumerate(seeds):
            run_seed = 100 * f + s + 42
            res = train_one_fold_seed(
                points_all, glob_all, y_norm, rx_gy, tr_idx, te_idx, min_dist,
                seed=run_seed, device=device, max_epochs=max_epochs, patience=patience,
            )
            seed_preds[te_idx, si] = res["te_pred_gy"]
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

    assert np.isfinite(seed_preds).all(), "non-finite PointNet OOF predictions"
    return seed_preds, fold_stats, n_params


def analyse(df, points, out_dir, args, cloud_meta=None):
    """Reproduce v2 baselines, run shuffled-target control, train Variants A & B, report & decide."""
    import pandas as pd
    import torch
    from scipy.stats import wilcoxon

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__} | device={device} | seeds={args.seeds} | max_epochs={args.max_epochs} | patience={args.patience}")

    df = df.sort_values("patient").reset_index(drop=True)
    assert len(df) == len(points), f"df ({len(df)}) vs points ({len(points)}) length mismatch"
    y_gy = df["co_dmean_gy"].to_numpy(float)
    rx_gy = df["rx_gy"].to_numpy(float)
    y_norm = y_gy / rx_gy
    d_min = df["min_dist_mm"].to_numpy(float)
    folds = df["fold"].to_numpy(int)

    near_cut = float(np.quantile(d_min, 1.0 / 3.0))
    groups = {
        "All": np.ones(len(df), dtype=bool),
        "Near": d_min < near_cut,
        "gt4Gy": df["exceed_4gy"].to_numpy(int) == 1,
    }
    print(f"Cohort n={len(df)} | Near: min_dist < {near_cut:.3f} mm (n={int(groups['Near'].sum())}) | "
          f">4 Gy: n={int(groups['gt4Gy'].sum())}")

    # 1. Mandatory baseline reproduction gate
    base_preds = {}
    base_ok = True
    for kind in ("G2b", "G3"):
        p0, _ = run_oof(df, F_GEOM, kind)
        mae0 = float(np.abs(p0 - y_gy).mean())
        good = abs(mae0 - REPO_V2[kind]) <= CHECK_TOL_GY
        base_ok &= good
        base_preds[kind] = p0
        print(f"Baseline check {kind}: MAE = {mae0:.5f} Gy vs repo v2 {REPO_V2[kind]:.5f} Gy -> {'OK' if good else 'MISMATCH'}")
    if not base_ok:
        raise RuntimeError("STOP: baseline G2b or G3 failed to reproduce repo v2 MAE within 0.002 Gy")

    # Global feature matrices (Variant B uses F_GEOM which already contains rx_gy at index 0)
    assert F_GEOM[0] == "rx_gy", "expected rx_gy as F_GEOM[0]"
    glob_A = df[["rx_gy"]].to_numpy(np.float32)
    glob_B = df[F_GEOM].to_numpy(np.float32)
    print(f"Global dims: Variant A = {glob_A.shape[1]} (rx_gy), Variant B = {glob_B.shape[1]} (F_GEOM incl. rx_gy once)")

    # 2. Shuffled-target leakage control (Variant B, 1 seed/fold)
    shuf_rng = np.random.default_rng(SHUFFLE_SEED)
    perm_idx = shuf_rng.permutation(len(df))
    y_norm_shuf = y_norm[perm_idx]
    y_gy_shuf = y_norm_shuf * rx_gy
    shuf_preds, _, _ = run_variant_cv(
        points, glob_B, y_norm_shuf, rx_gy, folds, d_min,
        seeds=[0], device=device, max_epochs=args.max_epochs, patience=args.patience,
    )
    shuf_oof = shuf_preds[:, 0]
    mean_pred_oof = np.array([y_gy_shuf[folds != f].mean() for f in folds], dtype=np.float64)
    shuf_mae = float(np.abs(shuf_oof - y_gy_shuf).mean())
    mean_pred_mae = float(np.abs(mean_pred_oof - y_gy_shuf).mean())
    shuf_ratio = shuf_mae / max(mean_pred_mae, 1e-8)
    print(f"\n== Shuffled-target leakage control (Variant B, 1 seed/fold) ==")
    print(f"Shuffled OOF MAE = {shuf_mae:.4f} Gy vs always-predict-mean MAE = {mean_pred_mae:.4f} Gy (ratio = {shuf_ratio:.3f})")
    if shuf_ratio < LEAKAGE_RATIO_LIMIT:
        raise RuntimeError(
            f"STOP: possible data leakage! Shuffled MAE ({shuf_mae:.4f}) < {LEAKAGE_RATIO_LIMIT:.2f} * mean MAE ({mean_pred_mae:.4f})"
        )

    # 3. Pre-registered Variants A and B (5 seeds/fold)
    seeds = list(range(args.seeds))
    variants = {"A_Points_Rx": glob_A, "B_Points_Rx_FGEOM": glob_B}
    oof_df = pd.DataFrame({
        "patient": df["patient"],
        "fold": folds,
        "co_dmean_gy": y_gy,
        "min_dist_mm": d_min,
        "exceed_4gy": df["exceed_4gy"].to_numpy(int),
        "pred_G2b": base_preds["G2b"],
        "pred_G3": base_preds["G3"],
    })

    result_rows = []
    fold_rows = []
    param_counts = {}
    seed_std_summary = {}

    for kind in ("G2b", "G3"):
        p0 = base_preds[kind]
        row_f = {"model": f"{kind} (base)", "overall_mae": float(np.abs(p0 - y_gy).mean()),
                 "single_seed_mae_mean": np.nan, "single_seed_mae_std": np.nan}
        for f in range(5):
            mf = folds == f
            row_f[f"fold_{f}_mae"] = float(np.abs(p0[mf] - y_gy[mf]).mean())
            row_f[f"fold_{f}_train_mae"] = np.nan
            row_f[f"fold_{f}_inner_val_mae"] = np.nan
            row_f[f"fold_{f}_best_epoch"] = np.nan
        fold_rows.append(row_f)

    boot_rng = np.random.default_rng(DEFAULT_BOOT_SEED)
    for vname, g_mat in variants.items():
        print(f"\n== Training {vname} ({len(seeds)} seeds x 5 folds) ==")
        seed_preds, fold_stats, n_params = run_variant_cv(
            points, g_mat, y_norm, rx_gy, folds, d_min,
            seeds=seeds, device=device, max_epochs=args.max_epochs, patience=args.patience,
            weights_dir=out_dir / "weights",
            weights_name="pointnet" if vname == "B_Points_Rx_FGEOM" else "pointnet_points_only",
            glob_columns=F_GEOM if vname == "B_Points_Rx_FGEOM" else ["rx_gy"],
        )
        ens_pred = seed_preds.mean(axis=1)
        pt_seed_std = seed_preds.std(axis=1, ddof=0)
        single_maes = [float(np.abs(seed_preds[:, si] - y_gy).mean()) for si in range(len(seeds))]
        param_counts[vname] = n_params
        seed_std_summary[vname] = {
            "mean_patient_seed_std_gy": float(pt_seed_std.mean()),
            "median_patient_seed_std_gy": float(np.median(pt_seed_std)),
            "single_seed_oof_maes_gy": single_maes,
            "single_seed_oof_mae_mean_gy": float(np.mean(single_maes)),
            "single_seed_oof_mae_std_gy": float(np.std(single_maes, ddof=0)),
        }
        print(f"{vname}: params={n_params} | ensemble MAE={np.abs(ens_pred - y_gy).mean():.5f} Gy | "
              f"single-seed MAE={np.mean(single_maes):.5f} +/- {np.std(single_maes):.5f} Gy | "
              f"mean patient seed std={pt_seed_std.mean():.4f} Gy")

        oof_df[f"pred_{vname}_ens"] = ens_pred
        oof_df[f"std_{vname}_seeds"] = pt_seed_std
        for si in range(len(seeds)):
            oof_df[f"pred_{vname}_s{si}"] = seed_preds[:, si]

        row_f = {
            "model": vname,
            "overall_mae": float(np.abs(ens_pred - y_gy).mean()),
            "single_seed_mae_mean": float(np.mean(single_maes)),
            "single_seed_mae_std": float(np.std(single_maes, ddof=0)),
        }
        for fs in fold_stats:
            f = fs["fold"]
            mf = folds == f
            row_f[f"fold_{f}_mae"] = float(np.abs(ens_pred[mf] - y_gy[mf]).mean())
            row_f[f"fold_{f}_train_mae"] = fs["train_mae_mean"]
            row_f[f"fold_{f}_inner_val_mae"] = fs["inner_val_mae_mean"]
            row_f[f"fold_{f}_best_epoch"] = fs["best_epoch_mean"]
        fold_rows.append(row_f)

        # Paired bootstrap vs G2b and vs G3 on All, Near, gt4Gy
        for base_name in ("G2b", "G3"):
            p0 = base_preds[base_name]
            for gname, mask in groups.items():
                e0 = np.abs(p0[mask] - y_gy[mask])
                e1 = np.abs(ens_pred[mask] - y_gy[mask])
                diff = e1 - e0
                _, ci_lo, ci_hi = paired_bootstrap_ci(diff, args.n_boot, boot_rng)
                try:
                    wp = float(wilcoxon(e1, e0).pvalue)
                except ValueError:
                    wp = np.nan
                r_out = {
                    "variant": vname,
                    "baseline": base_name,
                    "subgroup": gname,
                    "n": int(mask.sum()),
                    "mae_base": float(e0.mean()),
                    "mae_new": float(e1.mean()),
                    "diff_new_minus_base": float(diff.mean()),
                    "ci_lo": ci_lo,
                    "ci_hi": ci_hi,
                    "ci_excl_zero_better": bool(diff.mean() < 0.0 and ci_hi < 0.0),
                    "wilcoxon_p": wp,
                }
                if gname == "gt4Gy":
                    r_out["gt4_caught_base"] = int((p0[mask] > 4.0).sum())
                    r_out["gt4_caught_new"] = int((ens_pred[mask] > 4.0).sum())
                    r_out["gt4_caught_G2b"] = int((base_preds["G2b"][mask] > 4.0).sum())
                result_rows.append(r_out)

    res_df = pd.DataFrame(result_rows)
    fold_df = pd.DataFrame(fold_rows)

    res_df.to_csv(out_dir / "pointnet_l0_results.csv", index=False)
    fold_df.to_csv(out_dir / "pointnet_l0_per_fold.csv", index=False)
    oof_df.to_csv(out_dir / "pointnet_l0_oof_predictions.csv", index=False)

    # Pre-registered decision rule: vs G2b on All or Near only
    hits = res_df[
        (res_df["baseline"] == "G2b")
        & (res_df["subgroup"].isin(["All", "Near"]))
        & (res_df["ci_excl_zero_better"])
    ]
    decision = "CONTINUE_TO_GRAPH_L0" if len(hits) > 0 else "DROP_GRAPH_APPROACH"

    repo_commit = "unknown"
    if args.repo is not None and (args.repo / ".git").exists():
        try:
            repo_commit = subprocess.check_output(
                ["git", "-C", str(args.repo), "rev-parse", "--short", "HEAD"], text=True
            ).strip()
        except Exception:
            pass

    summary = {
        "decision": decision,
        "decision_rule": "CONTINUE_TO_GRAPH_L0 if A or B beats G2b with diff < 0 and 95% CI upper bound < 0 on All or Near; else DROP_GRAPH_APPROACH",
        "qualifying_hits": hits[["variant", "baseline", "subgroup", "diff_new_minus_base", "ci_lo", "ci_hi"]].to_dict(orient="records"),
        "param_counts": param_counts,
        "baseline_mae_gy": {k: float(np.abs(v - y_gy).mean()) for k, v in base_preds.items()},
        "seed_summary": seed_std_summary,
        "shuffled_control": {
            "variant": "B_Points_Rx_FGEOM",
            "shuffle_seed": SHUFFLE_SEED,
            "shuffled_oof_mae_gy": shuf_mae,
            "always_mean_mae_gy": mean_pred_mae,
            "ratio": shuf_ratio,
            "limit": LEAKAGE_RATIO_LIMIT,
            "passed": bool(shuf_ratio >= LEAKAGE_RATIO_LIMIT),
        },
        "near_cutoff_mm": near_cut,
        "n_boot": args.n_boot,
        "boot_seed": DEFAULT_BOOT_SEED,
        "hyperparams": {
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "batch_size": DEFAULT_BATCH_SIZE,
            "lr": DEFAULT_LR,
            "weight_decay": DEFAULT_WEIGHT_DECAY,
            "dropout": DEFAULT_DROPOUT,
            "rot_deg": DEFAULT_ROT_DEG,
            "jitter_mm": DEFAULT_JITTER_MM,
            "seeds": args.seeds,
            "inner_val_frac": DEFAULT_INNER_VAL_FRAC,
        },
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "repo_commit": repo_commit,
        "torch_version": torch.__version__,
        "device": str(device),
        "cloud_meta": cloud_meta or {},
    }
    (out_dir / "pointnet_l0_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n== Results vs G2b and G3 (diff < 0 = better, 10,000-draw paired bootstrap) ==")
    print(res_df.round(4).to_string(index=False))
    print("\n== Per-fold MAE & overfitting check (train vs inner-val Gy) ==")
    print(fold_df.round(4).to_string(index=False))
    print(f"\n== DECISION: {decision} (qualifying G2b All/Near hits: {len(hits)}) ==")
    return summary


# ---------------------------------------------------------------- selftest
def run_selftest(local_v2_csv=None, out_dir=None, n_boot=DEFAULT_N_BOOT, max_epochs=15, seeds=2):
    import pandas as pd

    print("== PointNet L0 Synthetic Geometry & Sampling Self-Test ==")
    h = ISO_SPACING_MM
    half = 16.0
    axis = np.arange(-half, half + 1e-6, h)
    gz, gy, gx = np.meshgrid(axis, axis, axis, indexing="ij")
    origin = (-half, -half, -half)

    # Place tumour on -x side to explicitly test mirroring to +x!
    tum = ((gx + 5.0) ** 2 + gy ** 2 + gz ** 2) <= 5.5 ** 2
    coc = ((gx - 3.0) ** 2 + gy ** 2 + gz ** 2) <= 2.0 ** 2
    res = build_point_cloud_from_masks(tum, coc, origin, spacing_mm=h, backend="auto")
    pts = res["points"]
    assert pts.shape == (N_TOTAL_PTS, 8), f"bad shape {pts.shape}"
    assert res["mirrored"] is True, "expected mirroring when tumour centroid is at -x"
    assert pts[:N_TUMOUR_PTS, 0].mean() > 0.0, "mirrored tumour points should have +x mean"
    assert np.allclose(pts[:N_TUMOUR_PTS, 7], 1.0) and np.allclose(pts[N_TUMOUR_PTS:, 7], 0.0)
    assert np.allclose(np.linalg.norm(pts[:, 3:6], axis=1), 1.0, atol=1e-3), "normals not unit length"
    assert np.isfinite(pts).all(), "non-finite values in synthetic point cloud"

    # Check augmentation rotation preserves normal unit length
    rng = np.random.default_rng(7)
    aug = augment_batch_mm(np.stack([pts, pts]), DEFAULT_ROT_DEG, DEFAULT_JITTER_MM, rng)
    assert np.allclose(np.linalg.norm(aug[:, :, 3:6], axis=2), 1.0, atol=1e-3), "rotation broke normal norms"
    print(
        f"Geometry OK: shape={pts.shape} | mirrored={res['mirrored']} | backend={res['surface_backend']} | "
        f"n_patch10={res['n_patch10']} | min_dist={res['min_dist_mask_mm']:.3f} mm | "
        f"tum_x_mean={pts[:N_TUMOUR_PTS, 0].mean():.2f} mm"
    )

    if local_v2_csv is not None:
        print(f"\n== Offline v2 Pipeline Smoke Test (max_epochs={max_epochs}, seeds={seeds}, synthetic clouds) ==")
        df = pd.read_csv(local_v2_csv).sort_values("patient").reset_index(drop=True)
        pts_all = rng.normal(0.0, 3.0, size=(len(df), N_TOTAL_PTS, 8)).astype(np.float32)
        nrm = pts_all[:, :, 3:6]
        pts_all[:, :, 3:6] = nrm / np.maximum(np.linalg.norm(nrm, axis=2, keepdims=True), 1e-6)
        pts_all[:, :N_TUMOUR_PTS, 7] = 1.0
        pts_all[:, N_TUMOUR_PTS:, 7] = 0.0

        fake_args = argparse.Namespace(
            repo=None, n_boot=n_boot, max_epochs=max_epochs,
            patience=DEFAULT_PATIENCE, seeds=seeds,
        )
        analyse(df, pts_all, out_dir, fake_args, cloud_meta={"mode": "offline_selftest_synthetic_clouds"})


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="Pre-registered PointNet / DeepSets L0 test (v2, masks only).")
    ap.add_argument("--data", type=Path, help="TCIA dataset root folder (server run)")
    ap.add_argument("--repo", type=Path, help="Jordhie's GammaKnife_Cochlear_Dose checkout (commit e45ea5f)")
    ap.add_argument("--clouds-npz", type=Path, help="Optional cached point_clouds_142.npz to skip DICOM extraction")
    ap.add_argument("--out", type=Path, default=Path("main_method/results/pointnet_l0_job92"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="Extract first N patients only (smoke test)")
    ap.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    ap.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--local-v2-csv", type=Path)
    args = ap.parse_args()

    if args.selftest:
        run_selftest(local_v2_csv=args.local_v2_csv, out_dir=args.out, n_boot=args.n_boot)
        return

    if not args.repo:
        ap.error("--repo is required unless --selftest is set")
    if not args.clouds_npz and not args.data:
        ap.error("Provide either --data or --clouds-npz")

    import pandas as pd

    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.repo / "scripts"))
    import reproduce_geometry_baselines as rgb

    inv = pd.read_csv(args.repo / "datasets/patient_feature_inventory_142.csv").sort_values("patient").reset_index(drop=True)
    v2 = rgb.ensure_engineered_features(
        pd.read_csv(args.repo / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")
    ).sort_values("patient").reset_index(drop=True)
    assert (v2["patient"] == inv["patient"]).all() and (v2["fold"] == inv["fold"]).all()
    assert list(rgb.F_GEOM) == F_GEOM, f"F_GEOM mismatch: {list(rgb.F_GEOM)}"

    if args.clouds_npz:
        print(f"Loading cached point clouds from {args.clouds_npz}")
        data = np.load(args.clouds_npz, allow_pickle=True)
        npz_patients = [str(p) for p in data["patients"]]
        assert npz_patients == list(v2["patient"]), "cached NPZ patient order mismatch"
        points = data["points"].astype(np.float32)
        cloud_meta = {
            "source": str(args.clouds_npz),
            "n_mirrored": int(np.sum(data["mirrored"])),
            "n_fallback_closest256": int(np.sum(data["fallback_closest256"])),
            "backends": list(sorted(set(str(b) for b in data["surface_backend"]))),
            "seq_used_counts": dict(collections.Counter(str(s) for s in data["seq_used"])),
        }
    else:
        cohort = list(inv["patient"])
        folders = [str(args.data / d) for d in sorted(os.listdir(args.data)) if (args.data / d).is_dir()]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            index = [i for i in ex.map(index_folder, folders, chunksize=32) if i]
        by_patient = collections.defaultdict(list)
        for item in index:
            by_patient[item["patient"]].append(item)
        print(f"== Index: {len(folders)} folders, {len(by_patient)} patients; cohort {len(cohort)}")

        if args.limit:
            cohort = cohort[:args.limit]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            rows = list(ex.map(process_patient_cloud, [(p, by_patient.get(p, [])) for p in cohort]))

        errs = [r for r in rows if "error" in r]
        print(f"Extracted {len(rows)} patients | errors={len(errs)}")
        for r in errs:
            print(f"  ERROR {r['patient']}: {r['error']}")
        if errs:
            raise RuntimeError(f"Stopping: {len(errs)} patients failed point-cloud extraction")

        points = np.stack([r["points"] for r in rows], axis=0).astype(np.float32)
        mirrored = np.array([r["mirrored"] for r in rows], dtype=bool)
        fallback = np.array([r["fallback_closest256"] for r in rows], dtype=bool)
        n_patch10 = np.array([r["n_patch10"] for r in rows], dtype=np.int32)
        min_d_mask = np.array([r["min_dist_mask_mm"] for r in rows], dtype=np.float32)
        seq_used = np.array([r["seq_used"] for r in rows], dtype=object)
        backends = np.array([r["surface_backend"] for r in rows], dtype=object)

        print(f"Mirrored to +x: {int(mirrored.sum())}/{len(rows)} | "
              f"patch10 < 256 (closest-256 fallback): {int(fallback.sum())}/{len(rows)} | "
              f"backends: {dict(collections.Counter(str(b) for b in backends))} | "
              f"frames: {dict(collections.Counter(str(s) for s in seq_used))}")

        if args.limit:
            print(f"Smoke test (--limit {args.limit}): point shape {points.shape}, skipping training.")
            return

        npz_path = args.out / "point_clouds_142.npz"
        np.savez_compressed(
            npz_path,
            patients=np.array(cohort, dtype=object),
            points=points,
            mirrored=mirrored,
            fallback_closest256=fallback,
            n_patch10=n_patch10,
            min_dist_mask_mm=min_d_mask,
            seq_used=seq_used,
            surface_backend=backends,
        )
        print(f"Saved cached point clouds: {npz_path}")
        cloud_meta = {
            "source": str(npz_path),
            "n_mirrored": int(mirrored.sum()),
            "n_fallback_closest256": int(fallback.sum()),
            "n_patch10_min": int(n_patch10.min()),
            "n_patch10_median": float(np.median(n_patch10)),
            "backends": list(sorted(set(str(b) for b in backends))),
            "seq_used_counts": dict(collections.Counter(str(s) for s in seq_used)),
        }

    analyse(v2, points, args.out, args, cloud_meta=cloud_meta)


if __name__ == "__main__":
    main()
