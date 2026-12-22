#!/usr/bin/env python3
"""Pre-registered PointNet ablation (follow-up to SLURM job 92, v2, n = 142).

Main question: does deep learning beat the geometry baselines (G2b 0.62627 Gy, G3 0.62413 Gy)
at predicting mean cochlear dose, and if so, why?

Arms:
  1. B_rerun      : exact job 92 Variant B (points + Rx + F_GEOM 19 features, 18,817 params).
  2. C0_HeadOnly  : head only without points (19 -> 64 -> 1, dropout 0.3, 1,345 params),
                    identical seeds, inner 20% val split, scaling, optimizer, and early stopping.
  3. C2_Points_MRI: optional (--run-c2). B + zero-gated N4-corrected T2 (and T1 if 142/142), scaled in a
                    fixed 40 mm cube at the cochlea, sampled at p, p - 1 mm * n, p + 1 mm * n + global
                    is_TSE flag, all multiplied by tanh(alpha) with alpha initialized at 0 so init matches B.
                    Series = the one the contours reference (else the only one of that type), same frame of
                    reference required; a patient with no usable T2 gets no MRI signal (logged in
                    mri_series_used.csv).

Outputs written to --out (default main_method/results/pointnet_ablation_job93/):
  - ablation_arm_summary.csv
  - ablation_comparisons.csv
  - ablation_per_fold.csv
  - ablation_oof_predictions.csv
  - ablation_summary.json
  - (if --run-c2 extracts MRI): mri_point_channels_142.npz
"""
import argparse
import collections
import csv
import copy
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
from cochlear_dose.dicom_io import TUMOUR_NAMES, index_folder, rasterize_union, roi_contours  # noqa: E402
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
    N_COCHLEA_PTS,
    N_TOTAL_PTS,
    N_TUMOUR_PTS,
    augment_batch_mm,
    build_point_cloud_from_masks,
    count_params,
    inner_split_indices,
    make_checkpoint,
    make_pointnet_class,
    run_variant_cv,
    save_checkpoint,
    scale_points,
    seed_everything,
)
from cochlear_dose.baselines import CHECK_TOL_GY, F_GEOM, REPO_V2, run_oof  # noqa: E402
from cochlear_dose.geometry import ISO_SPACING_MM, PAD_MM, mask_centroid_xyz, pick_struct_mask_only  # noqa: E402
from cochlear_dose.stats import paired_bootstrap_ci  # noqa: E402


# ---------------------------------------------------------------- models
from cochlear_dose.models.pointnet import make_head_only_class, make_pointnet_mri_class  # moved unchanged to cochlear_dose/models/pointnet.py


# ---------------------------------------------------------------- training loops (C0 & C2)
def train_c0_one_fold_seed(
    glob_all, y_norm, rx_gy, tr_idx, te_idx, min_dist,
    seed, device, max_epochs=DEFAULT_MAX_EPOCHS, patience=DEFAULT_PATIENCE,
    batch_size=DEFAULT_BATCH_SIZE, lr=DEFAULT_LR, weight_decay=DEFAULT_WEIGHT_DECAY,
):
    """Exact same training recipe as job 92 Variant B, without the point-cloud branch."""
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler

    seed_everything(seed)
    rng = np.random.default_rng(seed)

    in_tr, in_val = inner_split_indices(tr_idx, min_dist, DEFAULT_INNER_VAL_FRAC, rng)
    g_scaler = StandardScaler().fit(glob_all[in_tr])

    g_tr_t = torch.from_numpy(g_scaler.transform(glob_all[in_tr]).astype(np.float32)).to(device)
    g_val_t = torch.from_numpy(g_scaler.transform(glob_all[in_val]).astype(np.float32)).to(device)
    g_te_t = torch.from_numpy(g_scaler.transform(glob_all[te_idx]).astype(np.float32)).to(device)

    y_tr_np = y_norm[in_tr].astype(np.float32)
    y_val_t = torch.from_numpy(y_norm[in_val].astype(np.float32)).to(device)

    MLPHeadOnly = make_head_only_class()
    model = MLPHeadOnly(global_dim=glob_all.shape[1], dropout=DEFAULT_DROPOUT).to(device)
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
            b_g = g_tr_t[b_rel]
            b_y = torch.from_numpy(y_tr_np[b_rel]).to(device)
            opt.zero_grad()
            pred = model(b_g)
            loss = criterion(pred, b_y)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(g_val_t), y_val_t).item())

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
        tr_pred_norm = model(g_tr_t).cpu().numpy()
        val_pred_norm = model(g_val_t).cpu().numpy()
        te_pred_norm = model(g_te_t).cpu().numpy()

    tr_mae_gy = float(np.abs(np.maximum(0.0, tr_pred_norm * rx_gy[in_tr]) - y_norm[in_tr] * rx_gy[in_tr]).mean())
    val_mae_gy = float(np.abs(np.maximum(0.0, val_pred_norm * rx_gy[in_val]) - y_norm[in_val] * rx_gy[in_val]).mean())
    te_pred_gy = np.maximum(0.0, te_pred_norm * rx_gy[te_idx])
    return {
        "te_pred_gy": te_pred_gy,
        "best_epoch": best_epoch,
        "train_mae_gy": tr_mae_gy,
        "inner_val_mae_gy": val_mae_gy,
        "n_params": count_params(model),
        "checkpoint": make_checkpoint(model, None, None, None, g_scaler),
    }


def run_c0_cv(glob_all, y_norm, rx_gy, folds, min_dist, seeds, device, max_epochs, patience, weights_dir=None):
    n = len(y_norm)
    seed_preds = np.full((n, len(seeds)), np.nan, dtype=np.float64)
    fold_stats = []
    n_params = None
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        te_idx = np.where(folds == f)[0]
        f_tr, f_val, f_ep = [], [], []
        for si, s in enumerate(seeds):
            res = train_c0_one_fold_seed(
                glob_all, y_norm, rx_gy, tr_idx, te_idx, min_dist,
                seed=100 * f + s + 42, device=device, max_epochs=max_epochs, patience=patience,
            )
            seed_preds[te_idx, si] = res["te_pred_gy"]
            if weights_dir is not None:
                save_checkpoint(weights_dir, "network_19geo_only", f, s, res, F_GEOM)
            f_tr.append(res["train_mae_gy"])
            f_val.append(res["inner_val_mae_gy"])
            f_ep.append(res["best_epoch"])
            n_params = res["n_params"]
        fold_stats.append({
            "fold": f,
            "train_mae_mean": float(np.mean(f_tr)),
            "inner_val_mae_mean": float(np.mean(f_val)),
            "best_epoch_mean": float(np.mean(f_ep)),
        })
    assert np.isfinite(seed_preds).all()
    return seed_preds, fold_stats, n_params


def train_c2_one_fold_seed(
    points_all, glob_all, mri_all, is_tse_all, y_norm, rx_gy, tr_idx, te_idx, min_dist,
    seed, device, max_epochs=DEFAULT_MAX_EPOCHS, patience=DEFAULT_PATIENCE,
    batch_size=DEFAULT_BATCH_SIZE, lr=DEFAULT_LR, weight_decay=DEFAULT_WEIGHT_DECAY,
    rot_deg=DEFAULT_ROT_DEG, jitter_mm=DEFAULT_JITTER_MM,
):
    """Exact same recipe as Variant B, adding zero-gated MRI point channels + is_TSE flag."""
    import torch
    import torch.nn as nn
    from sklearn.preprocessing import StandardScaler

    seed_everything(seed)
    rng = np.random.default_rng(seed)

    in_tr, in_val = inner_split_indices(tr_idx, min_dist, DEFAULT_INNER_VAL_FRAC, rng)

    xyz_scale = float(np.std(points_all[in_tr, :, 0:3]))
    curv_mean = float(np.mean(points_all[in_tr, :, 6]))
    curv_std = float(np.std(points_all[in_tr, :, 6]))
    g_scaler = StandardScaler().fit(glob_all[in_tr])

    # Inner-train-only standardization of MRI point channels
    # (patients with no usable T2 are NaN: left out of the stats, then set to 0 = the inner-train mean,
    #  which gives exactly no MRI contribution because the MRI projections have no bias term)
    mri_tr_flat = mri_all[in_tr].reshape(-1, mri_all.shape[-1])
    mri_mean = np.nanmean(mri_tr_flat, axis=0).astype(np.float32)
    mri_std = np.maximum(np.nanstd(mri_tr_flat, axis=0).astype(np.float32), 1e-6)
    tse_scaler = StandardScaler().fit(is_tse_all[in_tr].reshape(-1, 1))

    def norm_mri(arr):
        z = (arr - mri_mean[None, None, :]) / mri_std[None, None, :]
        return np.nan_to_num(z, nan=0.0).astype(np.float32)

    pts_tr_clean_t = torch.from_numpy(scale_points(points_all[in_tr], xyz_scale, curv_mean, curv_std)).to(device)
    pts_val_t = torch.from_numpy(scale_points(points_all[in_val], xyz_scale, curv_mean, curv_std)).to(device)
    pts_te_t = torch.from_numpy(scale_points(points_all[te_idx], xyz_scale, curv_mean, curv_std)).to(device)

    g_tr_t = torch.from_numpy(g_scaler.transform(glob_all[in_tr]).astype(np.float32)).to(device)
    g_val_t = torch.from_numpy(g_scaler.transform(glob_all[in_val]).astype(np.float32)).to(device)
    g_te_t = torch.from_numpy(g_scaler.transform(glob_all[te_idx]).astype(np.float32)).to(device)

    m_tr_t = torch.from_numpy(norm_mri(mri_all[in_tr])).to(device)
    m_val_t = torch.from_numpy(norm_mri(mri_all[in_val])).to(device)
    m_te_t = torch.from_numpy(norm_mri(mri_all[te_idx])).to(device)

    t_tr_t = torch.from_numpy(tse_scaler.transform(is_tse_all[in_tr].reshape(-1, 1)).astype(np.float32)).to(device)
    t_val_t = torch.from_numpy(tse_scaler.transform(is_tse_all[in_val].reshape(-1, 1)).astype(np.float32)).to(device)
    t_te_t = torch.from_numpy(tse_scaler.transform(is_tse_all[te_idx].reshape(-1, 1)).astype(np.float32)).to(device)

    y_tr_np = y_norm[in_tr].astype(np.float32)
    y_val_t = torch.from_numpy(y_norm[in_val].astype(np.float32)).to(device)

    PointNetDoseMRI = make_pointnet_mri_class()
    model = PointNetDoseMRI(
        point_dim=8, global_dim=glob_all.shape[1], mri_dim=mri_all.shape[-1], dropout=DEFAULT_DROPOUT
    ).to(device)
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
            b_m = m_tr_t[b_rel]
            b_t = t_tr_t[b_rel]
            b_y = torch.from_numpy(y_tr_np[b_rel]).to(device)

            opt.zero_grad()
            pred = model(b_pts, b_g, b_m, b_t)
            loss = criterion(pred, b_y)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(pts_val_t, g_val_t, m_val_t, t_val_t), y_val_t).item())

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
        tr_pred_norm = model(pts_tr_clean_t, g_tr_t, m_tr_t, t_tr_t).cpu().numpy()
        val_pred_norm = model(pts_val_t, g_val_t, m_val_t, t_val_t).cpu().numpy()
        te_pred_norm = model(pts_te_t, g_te_t, m_te_t, t_te_t).cpu().numpy()
        learned_alpha = float(model.mri_alpha.item())

    tr_mae_gy = float(np.abs(np.maximum(0.0, tr_pred_norm * rx_gy[in_tr]) - y_norm[in_tr] * rx_gy[in_tr]).mean())
    val_mae_gy = float(np.abs(np.maximum(0.0, val_pred_norm * rx_gy[in_val]) - y_norm[in_val] * rx_gy[in_val]).mean())
    te_pred_gy = np.maximum(0.0, te_pred_norm * rx_gy[te_idx])
    return {
        "te_pred_gy": te_pred_gy,
        "best_epoch": best_epoch,
        "train_mae_gy": tr_mae_gy,
        "inner_val_mae_gy": val_mae_gy,
        "learned_alpha": learned_alpha,
        "learned_tanh_alpha": math.tanh(learned_alpha),
        "n_params": count_params(model),
        "checkpoint": make_checkpoint(model, xyz_scale, curv_mean, curv_std, g_scaler,
                                      mri_mean=torch.tensor(mri_mean), mri_std=torch.tensor(mri_std),
                                      tse_mean=torch.tensor(tse_scaler.mean_), tse_scale=torch.tensor(tse_scaler.scale_)),
    }


def run_c2_cv(points_all, glob_all, mri_all, is_tse_all, y_norm, rx_gy, folds, min_dist, seeds, device, max_epochs, patience,
              weights_dir=None):
    n = len(y_norm)
    seed_preds = np.full((n, len(seeds)), np.nan, dtype=np.float64)
    fold_stats = []
    alphas = []
    n_params = None
    for f in range(5):
        tr_idx = np.where(folds != f)[0]
        te_idx = np.where(folds == f)[0]
        f_tr, f_val, f_ep, f_al = [], [], [], []
        for si, s in enumerate(seeds):
            res = train_c2_one_fold_seed(
                points_all, glob_all, mri_all, is_tse_all, y_norm, rx_gy, tr_idx, te_idx, min_dist,
                seed=100 * f + s + 42, device=device, max_epochs=max_epochs, patience=patience,
            )
            seed_preds[te_idx, si] = res["te_pred_gy"]
            if weights_dir is not None:
                save_checkpoint(weights_dir, "pointnet_mri", f, s, res, F_GEOM)
            f_tr.append(res["train_mae_gy"])
            f_val.append(res["inner_val_mae_gy"])
            f_ep.append(res["best_epoch"])
            f_al.append(res["learned_tanh_alpha"])
            alphas.append(res["learned_tanh_alpha"])
            n_params = res["n_params"]
        fold_stats.append({
            "fold": f,
            "train_mae_mean": float(np.mean(f_tr)),
            "inner_val_mae_mean": float(np.mean(f_val)),
            "best_epoch_mean": float(np.mean(f_ep)),
            "tanh_alpha_mean": float(np.mean(f_al)),
        })
    assert np.isfinite(seed_preds).all()
    return seed_preds, fold_stats, n_params, alphas


# ---------------------------------------------------------------- C2 MRI extraction (SimpleITK)
NORM_BOX_MM = 40.0  # side of the cube around the cochlea centroid used for intensity scaling


def _box_index_bounds(sitk_img, center_lps, side_mm=NORM_BOX_MM):
    """Voxel index bounds (z, y, x slices) of a cube of side_mm centred on center_lps, clipped to the image."""
    half = side_mm / 2.0
    corners = [
        sitk_img.TransformPhysicalPointToContinuousIndex(
            (float(center_lps[0]) + sx * half, float(center_lps[1]) + sy * half, float(center_lps[2]) + sz * half)
        )
        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
    ]
    idx = np.array(corners)  # (8, 3) in (x, y, z) index order
    size = sitk_img.GetSize()  # (nx, ny, nz)
    lo = [max(int(np.floor(idx[:, a].min())), 0) for a in range(3)]
    hi = [min(int(np.ceil(idx[:, a].max())) + 1, size[a]) for a in range(3)]
    if any(h - l < 2 for l, h in zip(lo, hi)):
        raise ValueError("normalisation box around the cochlea falls outside the MR volume")
    return slice(lo[2], hi[2]), slice(lo[1], hi[1]), slice(lo[0], hi[0])


def _n4_correct_and_normalize(sitk_img, mode, center_lps):
    """N4 bias correction (Otsu foreground, shrink 4x, applied full-res), then intensity scaling from a fixed
    NORM_BOX_MM cube centred on the cochlea centroid, the same anatomical region for every patient:
    T1 robust z-score (median / IQR), T2 fluid-anchored scaling (p50 -> 0, p99 -> 1; p99 in this box is
    inner-ear / IAC fluid on CISS/TSE)."""
    import SimpleITK as sitk

    img_f = sitk.Cast(sitk_img, sitk.sitkFloat32)
    mask = sitk.OtsuThreshold(img_f, 0, 1, 200)
    shrink = sitk.Shrink(img_f, [4, 4, 2])
    mask_s = sitk.Shrink(mask, [4, 4, 2])
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([30, 20, 10])
    corrector.Execute(shrink, mask_s)
    log_bias = corrector.GetLogBiasFieldAsImage(img_f)
    img_corr = img_f / sitk.Exp(log_bias)

    arr = sitk.GetArrayFromImage(img_corr).astype(np.float32)
    vals = arr[_box_index_bounds(img_corr, center_lps)].ravel()
    if mode == "T1":
        mu = float(np.median(vals))
        q25, q75 = np.percentile(vals, [25.0, 75.0])
        sd = max(float(q75 - q25) / 1.349, 1e-6)  # IQR -> SD-equivalent for a normal distribution
        arr_n = (arr - mu) / sd
    else:
        p50 = float(np.percentile(vals, 50.0))
        p99 = float(np.percentile(vals, 99.0))
        arr_n = (arr - p50) / max(p99 - p50, 1e-6)
    out = sitk.GetImageFromArray(arr_n.astype(np.float32))
    out.CopyInformation(sitk_img)
    return out


def _sample_sitk_lps(sitk_img, pts_xyz):
    arr = sitk_img.GetSize()
    out = np.empty(len(pts_xyz), dtype=np.float32)
    import SimpleITK as sitk

    data = sitk.GetArrayFromImage(sitk_img).astype(np.float32)  # (z, y, x)
    nz, ny, nx = data.shape
    for i, p in enumerate(pts_xyz):
        cx, cy, cz = sitk_img.TransformPhysicalPointToContinuousIndex((float(p[0]), float(p[1]), float(p[2])))
        cx = min(max(cx, 0.0), nx - 1.0001)
        cy = min(max(cy, 0.0), ny - 1.0001)
        cz = min(max(cz, 0.0), nz - 1.0001)
        x0, y0, z0 = int(cx), int(cy), int(cz)
        xd, yd, zd = cx - x0, cy - y0, cz - z0
        c00 = data[z0, y0, x0] * (1 - xd) + data[z0, y0, x0 + 1] * xd
        c01 = data[z0 + 1, y0, x0] * (1 - xd) + data[z0 + 1, y0, x0 + 1] * xd
        c10 = data[z0, y0 + 1, x0] * (1 - xd) + data[z0, y0 + 1, x0 + 1] * xd
        c11 = data[z0 + 1, y0 + 1, x0] * (1 - xd) + data[z0 + 1, y0 + 1, x0 + 1] * xd
        c0 = c00 * (1 - yd) + c10 * yd
        c1 = c01 * (1 - yd) + c11 * yd
        out[i] = c0 * (1 - zd) + c1 * zd
    return out


def _extract_one_patient_mri(item):
    import pydicom
    import SimpleITK as sitk

    patient, files = item
    row = {"patient": patient}
    try:
        seq, struct_path = pick_struct_mask_only(files)
        rs = pydicom.dcmread(struct_path)
        ref_frame = rs.ReferencedFrameOfReferenceSequence[0]
        struct_frame_uid = str(ref_frame.FrameOfReferenceUID)
        ref_series_uid = str(ref_frame.RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].SeriesInstanceUID)

        # Pick the T2 / T1 series: the one the contours reference if it is that type, else the only one of
        # that type. It must share the contours' frame of reference, or the points would land in the wrong place.
        mr = [f for f in files if f["modality"] == "MR"]

        def pick_series(prefix):
            cands = [f for f in mr if f["desc"].lower().startswith(prefix)]
            ref = [f for f in cands if f["series_uid"] == ref_series_uid]
            if ref:
                chosen = ref[0]
            elif len(cands) == 1:
                chosen = cands[0]
            elif not cands:
                return None, f"no {prefix.upper()} series"
            else:
                raise ValueError(f"{len(cands)} {prefix.upper()} series and none referenced by the contours")
            frame = str(pydicom.dcmread(chosen["path"], stop_before_pixels=True).FrameOfReferenceUID)
            if frame != struct_frame_uid:
                return None, f"{prefix.upper()} series in a different frame of reference than the contours"
            return chosen, "ok"

        t2_sel, t2_status = pick_series("t2")
        t1_sel, t1_status = pick_series("t1")
        row["struct_seq"] = seq
        row["t2_status"] = t2_status
        row["t1_status"] = t1_status
        row["t2_series_uid"] = t2_sel["series_uid"] if t2_sel else ""
        row["t1_series_uid"] = t1_sel["series_uid"] if t1_sel else ""
        t2_desc = t2_sel["desc"] if t2_sel else ""
        tum_planes, tum_pts, _, _ = roi_contours(rs, lambda n: n in TUMOUR_NAMES)
        coc_planes, coc_pts, _, _ = roi_contours(rs, lambda n: n.startswith("cochlea"))
        all_pts = np.vstack([tum_pts, coc_pts])
        lo = all_pts.min(axis=0) - PAD_MM
        hi = all_pts.max(axis=0) + PAD_MM
        h = ISO_SPACING_MM
        nx = int(math.ceil((hi[0] - lo[0]) / h)) + 1
        ny = int(math.ceil((hi[1] - lo[1]) / h)) + 1
        z_coords = lo[2] + np.arange(int(math.ceil((hi[2] - lo[2]) / h)) + 1, dtype=np.float64) * h
        grid = (float(lo[0]), float(lo[1]), z_coords, h, h, h, (len(z_coords), ny, nx))
        tum = rasterize_union(tum_planes, *grid) >= 0.5
        coc_frac = rasterize_union(coc_planes, *grid)
        coc = coc_frac >= 0.5
        if not coc.any() and coc_frac.max() > 0:
            coc = coc_frac >= (coc_frac.max() / 2.0)

        cloud_res = build_point_cloud_from_masks(tum, coc, (float(lo[0]), float(lo[1]), float(lo[2])), spacing_mm=h)
        pts_c = cloud_res["points"][:, 0:3].astype(np.float64)
        nrm_c = cloud_res["points"][:, 3:6].astype(np.float64)
        c_coc = mask_centroid_xyz(coc, (float(lo[0]), float(lo[1]), float(lo[2])), spacing_mm=h)
        # Un-mirror back to original patient LPS space to sample the MR volume accurately
        pts_lps = pts_c.copy()
        nrm_lps = nrm_c.copy()
        if cloud_res["mirrored"]:
            pts_lps[:, 0] *= -1.0
            nrm_lps[:, 0] *= -1.0
        pts_lps = pts_lps + c_coc

        reader = sitk.ImageSeriesReader()
        row["t2_desc"] = str(t2_desc)
        row["is_tse"] = int("tse" in str(t2_desc).lower())
        row["mri_missing"] = t2_sel is None
        if t2_sel is not None:
            t2_files = reader.GetGDCMSeriesFileNames(os.path.dirname(t2_sel["path"]), t2_sel["series_uid"])
            reader.SetFileNames(t2_files)
            t2_img = _n4_correct_and_normalize(reader.Execute(), "T2", c_coc)
            row["t2_vals"] = np.column_stack([
                _sample_sitk_lps(t2_img, pts_lps),
                _sample_sitk_lps(t2_img, pts_lps - 1.0 * nrm_lps),
                _sample_sitk_lps(t2_img, pts_lps + 1.0 * nrm_lps),
            ])
        else:
            # No usable T2: NaN here, set to the training mean (0 after scaling) in training, so no MRI signal.
            row["t2_vals"] = np.full((len(pts_lps), 3), np.nan, dtype=np.float32)
        row["has_t1"] = t1_sel is not None
        if t1_sel is not None:
            t1_files = reader.GetGDCMSeriesFileNames(os.path.dirname(t1_sel["path"]), t1_sel["series_uid"])
            reader.SetFileNames(t1_files)
            t1_img = _n4_correct_and_normalize(reader.Execute(), "T1", c_coc)
            row["t1_vals"] = np.column_stack([
                _sample_sitk_lps(t1_img, pts_lps),
                _sample_sitk_lps(t1_img, pts_lps - 1.0 * nrm_lps),
                _sample_sitk_lps(t1_img, pts_lps + 1.0 * nrm_lps),
            ])
    except Exception as exc:
        row["error"] = repr(exc)[:240]
    return row


def extract_mri_point_channels(data_dir, cohort, out_npz, workers=4):
    try:
        import SimpleITK  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("SimpleITK is required for --run-c2 MRI extraction (N4 bias correction)") from exc

    folders = [str(Path(data_dir) / d) for d in sorted(os.listdir(data_dir)) if (Path(data_dir) / d).is_dir()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        index = [i for i in ex.map(index_folder, folders, chunksize=32) if i]
    by_patient = collections.defaultdict(list)
    for item in index:
        by_patient[item["patient"]].append(item)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_extract_one_patient_mri, [(p, by_patient.get(p, [])) for p in cohort]))

    errs = [r for r in rows if "error" in r]
    if errs:
        for e in errs:
            print(f"  MRI ERROR {e['patient']}: {e['error']}")
        raise RuntimeError(f"MRI extraction failed for {len(errs)} patients")

    sel_cols = ["patient", "struct_seq", "t2_status", "t2_series_uid", "t2_desc", "is_tse", "mri_missing",
                "t1_status", "t1_series_uid"]
    sel_path = Path(out_npz).with_name("mri_series_used.csv")
    with open(sel_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sel_cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in sel_cols})
    missing = [r["patient"] for r in rows if r.get("mri_missing")]
    print(f"MRI series used per patient: {sel_path} | T2 missing for {len(missing)}: {missing}")
    for r in rows:
        if r.get("t1_status", "ok") != "ok":
            print(f"  T1 not used for {r['patient']}: {r['t1_status']}")

    use_t1 = all(r.get("has_t1", False) for r in rows)
    modalities = "T2+T1" if use_t1 else "T2_only"
    print(f"MRI extraction complete ({len(rows)} pts) | modalities_used={modalities}")
    if use_t1:
        mri_arr = np.stack([np.hstack([r["t2_vals"], r["t1_vals"]]) for r in rows], axis=0).astype(np.float32)
    else:
        mri_arr = np.stack([r["t2_vals"] for r in rows], axis=0).astype(np.float32)
    is_tse = np.array([r["is_tse"] for r in rows], dtype=np.float32)
    np.savez_compressed(
        out_npz,
        patients=np.array(cohort, dtype=object),
        mri_channels=mri_arr,
        is_tse=is_tse,
        modalities_used=np.array([modalities], dtype=object),
    )
    print(f"Saved cached MRI channels: {out_npz} | shape={mri_arr.shape}")
    return mri_arr, is_tse, modalities


# ---------------------------------------------------------------- reporting helpers
def gt4_metrics(y_true_bin, pred_gy, thr=4.0):
    from sklearn.metrics import roc_auc_score

    y_pred_bin = (pred_gy > thr).astype(int)
    tp = int(((y_true_bin == 1) & (y_pred_bin == 1)).sum())
    fn = int(((y_true_bin == 1) & (y_pred_bin == 0)).sum())
    fp = int(((y_true_bin == 0) & (y_pred_bin == 1)).sum())
    tn = int(((y_true_bin == 0) & (y_pred_bin == 0)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    auc = float(roc_auc_score(y_true_bin, pred_gy))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "sens": sens, "spec": spec, "auc": auc}


def test_c2_zero_init():
    """Verify PointNetDoseMRI matches PointNetDose bit-for-bit at alpha=0."""
    import torch

    PointNetDose = make_pointnet_class()
    PointNetDoseMRI = make_pointnet_mri_class()
    torch.manual_seed(42)
    m_b = PointNetDose(point_dim=8, global_dim=19, dropout=0.0).eval()
    torch.manual_seed(42)
    m_c2 = PointNetDoseMRI(point_dim=8, global_dim=19, mri_dim=3, dropout=0.0).eval()

    pts = torch.randn(4, 320, 8)
    glob = torch.randn(4, 19)
    mri = torch.randn(4, 320, 3) * 10.0
    tse = torch.ones(4, 1)
    with torch.no_grad():
        out_b = m_b(pts, glob)
        out_c2 = m_c2(pts, glob, mri, tse)
    max_diff = float(torch.max(torch.abs(out_b - out_c2)).item())
    print(f"C2 zero-init check: max |B - C2(alpha=0)| = {max_diff:.3e}")
    assert max_diff < 1e-6, f"C2 did not match B at alpha=0 (diff={max_diff})"
    print("C2 zero-init check: OK (identical to B at initialization)")


def main():
    ap = argparse.ArgumentParser(description="Pre-registered PointNet ablation: B rerun, C0 head-only, optional C2 MRI.")
    ap.add_argument("--repo", type=Path, help="Jordhie's GammaKnife_Cochlear_Dose checkout (commit e45ea5f)")
    ap.add_argument("--v2-csv", type=Path, help="Offline v2 CSV (alternative to --repo, e.g. surface_shape_merged_v2.csv)")
    ap.add_argument("--clouds-npz", type=Path, required=False, help="Cached point_clouds_142.npz from job 92")
    ap.add_argument("--job92-oof", type=Path, help="Optional job 92 pointnet_l0_oof_predictions.csv")
    ap.add_argument("--run-c2", action="store_true", help="Also run optional Arm C2 (B + zero-gated MRI)")
    ap.add_argument("--data", type=Path, help="TCIA dataset root (required for --run-c2 without --mri-npz)")
    ap.add_argument("--mri-npz", type=Path, help="Optional cached mri_point_channels_142.npz for --run-c2")
    ap.add_argument("--out", type=Path, default=Path("main_method/results/pointnet_ablation_job93"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    ap.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    ap.add_argument("--test-c2-init", action="store_true", help="Verify C2 equals B bit-for-bit at alpha=0 and exit")
    args = ap.parse_args()

    if args.test_c2_init:
        test_c2_zero_init()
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
    t2_family = None
    if args.repo:
        sys.path.insert(0, str(args.repo / "scripts"))
        import reproduce_geometry_baselines as rgb
        inv = pd.read_csv(args.repo / "datasets/patient_feature_inventory_142.csv").sort_values("patient").reset_index(drop=True)
        df = rgb.ensure_engineered_features(
            pd.read_csv(args.repo / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")
        ).sort_values("patient").reset_index(drop=True)
        assert (df["patient"] == inv["patient"]).all() and (df["fold"] == inv["fold"]).all()
        assert list(rgb.F_GEOM) == F_GEOM
        t2_family = inv["t2_family"].astype(str).to_numpy()
        if (args.repo / ".git").exists():
            try:
                repo_commit = subprocess.check_output(
                    ["git", "-C", str(args.repo), "rev-parse", "--short", "HEAD"], text=True
                ).strip()
            except Exception:
                pass
    else:
        df = pd.read_csv(args.v2_csv).sort_values("patient").reset_index(drop=True)
        if "t2_family" in df.columns:
            t2_family = df["t2_family"].astype(str).to_numpy()
        elif "mr_desc" in df.columns:
            t2_family = df["mr_desc"].astype(str).to_numpy()

    # Load cached job-92 point clouds
    cdata = np.load(args.clouds_npz, allow_pickle=True)
    assert [str(p) for p in cdata["patients"]] == list(df["patient"]), "cached point_clouds_142.npz patient order mismatch"
    points = cdata["points"].astype(np.float32)
    print(f"Loaded cached point clouds: {args.clouds_npz} | shape={points.shape}")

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
    ciss_mask = None
    if t2_family is not None:
        ciss_mask = np.array(["ci" in s.lower() for s in t2_family], dtype=bool)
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

    glob_B = df[F_GEOM].to_numpy(np.float32)
    seeds = list(range(args.seeds))

    # Optional load of job-92 CUDA predictions for direct comparison
    arm_preds = {}
    arm_params = {"G2b": 20, "G3": -1}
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

    if args.job92_oof and args.job92_oof.exists():
        j92 = pd.read_csv(args.job92_oof).sort_values("patient").reset_index(drop=True)
        assert list(j92["patient"]) == list(df["patient"]), "job92 OOF patient order mismatch"
        j92_seeds = np.column_stack([j92[f"pred_B_Points_Rx_FGEOM_s{si}"].to_numpy(float) for si in range(5)])
        arm_preds["B_job92"] = j92_seeds
        arm_params["B_job92"] = 18817
        print(f"Loaded job-92 B OOF: ensemble MAE = {np.abs(j92_seeds.mean(axis=1) - y_gy).mean():.5f} Gy")

    # 2. Arm 1: B_rerun (exact job 92 Variant B)
    print(f"\n== Arm 1: B_rerun ({len(seeds)} seeds x 5 folds) ==")
    b_seeds, b_fstats, b_params = run_variant_cv(
        points, glob_B, y_norm, rx_gy, folds, d_min,
        seeds=seeds, device=device, max_epochs=args.max_epochs, patience=args.patience,
    )
    arm_preds["B_rerun"] = b_seeds
    arm_params["B_rerun"] = b_params
    b_ens_mae = float(np.abs(b_seeds.mean(axis=1) - y_gy).mean())
    print(f"B_rerun: params={b_params} | ensemble MAE = {b_ens_mae:.5f} Gy (job 92 ref: 0.57277 Gy)")
    row_f = {"arm": "B_rerun", "overall_mae": b_ens_mae}
    for fs in b_fstats:
        f = fs["fold"]
        mf = folds == f
        row_f[f"fold_{f}_mae"] = float(np.abs(b_seeds.mean(axis=1)[mf] - y_gy[mf]).mean())
        row_f[f"fold_{f}_train_mae"] = fs["train_mae_mean"]
        row_f[f"fold_{f}_inner_val_mae"] = fs["inner_val_mae_mean"]
        row_f[f"fold_{f}_best_epoch"] = fs["best_epoch_mean"]
    fold_rows.append(row_f)

    # 3. Arm 2: C0_HeadOnly (19 -> 64 -> 1, dropout 0.3, NO points)
    print(f"\n== Arm 2: C0_HeadOnly ({len(seeds)} seeds x 5 folds) ==")
    c0_seeds, c0_fstats, c0_params = run_c0_cv(
        glob_B, y_norm, rx_gy, folds, d_min,
        seeds=seeds, device=device, max_epochs=args.max_epochs, patience=args.patience,
        weights_dir=out_dir / "weights",
    )
    arm_preds["C0_HeadOnly"] = c0_seeds
    arm_params["C0_HeadOnly"] = c0_params
    c0_ens_mae = float(np.abs(c0_seeds.mean(axis=1) - y_gy).mean())
    print(f"C0_HeadOnly: params={c0_params} | ensemble MAE = {c0_ens_mae:.5f} Gy")
    row_f = {"arm": "C0_HeadOnly", "overall_mae": c0_ens_mae}
    for fs in c0_fstats:
        f = fs["fold"]
        mf = folds == f
        row_f[f"fold_{f}_mae"] = float(np.abs(c0_seeds.mean(axis=1)[mf] - y_gy[mf]).mean())
        row_f[f"fold_{f}_train_mae"] = fs["train_mae_mean"]
        row_f[f"fold_{f}_inner_val_mae"] = fs["inner_val_mae_mean"]
        row_f[f"fold_{f}_best_epoch"] = fs["best_epoch_mean"]
    fold_rows.append(row_f)

    # 4. Optional Arm 3: C2_Points_MRI
    c2_meta = {"status": "not_run_yet"}
    if args.run_c2:
        print(f"\n== Arm 3: C2_Points_MRI ({len(seeds)} seeds x 5 folds) ==")
        if args.mri_npz and args.mri_npz.exists():
            mdata = np.load(args.mri_npz, allow_pickle=True)
            assert [str(p) for p in mdata["patients"]] == list(df["patient"])
            mri_arr = mdata["mri_channels"].astype(np.float32)
            is_tse = mdata["is_tse"].astype(np.float32)
            modalities = str(mdata["modalities_used"][0])
        elif args.data:
            mri_out = out_dir / "mri_point_channels_142.npz"
            mri_arr, is_tse, modalities = extract_mri_point_channels(
                args.data, list(df["patient"]), mri_out, workers=args.workers
            )
        else:
            raise RuntimeError("--run-c2 requires either --mri-npz or --data")

        if ciss_mask is None:
            ciss_mask = (is_tse < 0.5)
        c2_seeds, c2_fstats, c2_params, c2_alphas = run_c2_cv(
            points, glob_B, mri_arr, is_tse, y_norm, rx_gy, folds, d_min,
            seeds=seeds, device=device, max_epochs=args.max_epochs, patience=args.patience,
            weights_dir=out_dir / "weights",
        )
        arm_preds["C2_Points_MRI"] = c2_seeds
        arm_params["C2_Points_MRI"] = c2_params
        c2_ens_mae = float(np.abs(c2_seeds.mean(axis=1) - y_gy).mean())
        print(f"C2_Points_MRI ({modalities}): params={c2_params} | ensemble MAE = {c2_ens_mae:.5f} Gy | "
              f"mean learned tanh(alpha) = {np.mean(c2_alphas):.4f} +/- {np.std(c2_alphas):.4f}")
        row_f = {"arm": "C2_Points_MRI", "overall_mae": c2_ens_mae}
        for fs in c2_fstats:
            f = fs["fold"]
            mf = folds == f
            row_f[f"fold_{f}_mae"] = float(np.abs(c2_seeds.mean(axis=1)[mf] - y_gy[mf]).mean())
            row_f[f"fold_{f}_train_mae"] = fs["train_mae_mean"]
            row_f[f"fold_{f}_inner_val_mae"] = fs["inner_val_mae_mean"]
            row_f[f"fold_{f}_best_epoch"] = fs["best_epoch_mean"]
        fold_rows.append(row_f)
        c2_meta = {
            "status": "completed",
            "modalities_used": modalities,
            "mri_dim": int(mri_arr.shape[-1]),
            "n_tse": int((is_tse > 0.5).sum()),
            "n_ciss": int(ciss_mask.sum()),
            "mean_learned_tanh_alpha": float(np.mean(c2_alphas)),
            "std_learned_tanh_alpha": float(np.std(c2_alphas)),
        }

    # 5. Build Arm Summary table (Ensemble + Single-Seed + >4 Gy sens/spec/AUC)
    summary_rows = []
    for name in ["G2b", "G3"]:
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
        s_all = [float(np.abs(smat[:, i] - y_gy).mean()) for i in range(smat.shape[1])]
        s_near = [float(np.abs(smat[groups["Near"], i] - y_gy[groups["Near"]]).mean()) for i in range(smat.shape[1])]
        s_gt4 = [float(np.abs(smat[groups["gt4Gy"], i] - y_gy[groups["gt4Gy"]]).mean()) for i in range(smat.shape[1])]
        gms = [gt4_metrics(y_gt4, smat[:, i]) for i in range(smat.shape[1])]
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
        ("B_rerun", "G3"),
        ("B_rerun", "G2b"),
        ("C0_HeadOnly", "G3"),
        ("C0_HeadOnly", "G2b"),
        ("B_rerun", "C0_HeadOnly"),
    ]
    if "B_job92" in arm_preds:
        pairs.extend([
            ("B_job92", "G3"),
            ("B_job92", "G2b"),
            ("B_job92", "C0_HeadOnly"),
        ])
    if "C2_Points_MRI" in arm_preds:
        pairs.append(("C2_Points_MRI", "B_rerun"))

    boot_rng = np.random.default_rng(DEFAULT_BOOT_SEED)
    comp_rows = []

    def get_pred(name, mode):
        if name in base_preds:
            return base_preds[name]
        smat = arm_preds[name]
        if mode == "ensemble":
            return smat.mean(axis=1)
        si = int(mode[1:])
        return smat[:, si]

    for a_new, a_ref in pairs:
        eval_groups = dict(groups)
        if a_new == "C2_Points_MRI" and ciss_mask is not None:
            eval_groups["CISS"] = ciss_mask
        modes = ["ensemble"] + [f"s{si}" for si in range(len(seeds))]
        for mode in modes:
            p_new = get_pred(a_new, mode)
            p_ref = get_pred(a_ref, mode)
            for gname, mask in eval_groups.items():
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

    sum_df.to_csv(out_dir / "ablation_arm_summary.csv", index=False)
    comp_df.to_csv(out_dir / "ablation_comparisons.csv", index=False)
    fold_df.to_csv(out_dir / "ablation_per_fold.csv", index=False)
    oof_df.to_csv(out_dir / "ablation_oof_predictions.csv", index=False)

    # 7. Exact fixed interpretation
    better_geom = "G3" if np.abs(base_preds["G3"] - y_gy).mean() <= np.abs(base_preds["G2b"] - y_gy).mean() else "G2b"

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

    b_vs_geom = hit_summary("B_rerun", better_geom)
    c0_vs_geom = hit_summary("C0_HeadOnly", better_geom)
    b_vs_c0 = hit_summary("B_rerun", "C0_HeadOnly")
    c2_vs_b = hit_summary("C2_Points_MRI", "B_rerun") if "C2_Points_MRI" in arm_preds else None

    job92_repro = None
    if "B_job92" in arm_preds:
        j92_ens = arm_preds["B_job92"].mean(axis=1)
        br_ens = arm_preds["B_rerun"].mean(axis=1)
        job92_repro = {
            "job92_mae_gy": float(np.abs(j92_ens - y_gy).mean()),
            "b_rerun_mae_gy": float(np.abs(br_ens - y_gy).mean()),
            "mae_diff_gy": float(np.abs(br_ens - y_gy).mean() - np.abs(j92_ens - y_gy).mean()),
            "max_abs_patient_diff_gy": float(np.max(np.abs(br_ens - j92_ens))),
            "mean_abs_patient_diff_gy": float(np.mean(np.abs(br_ens - j92_ens))),
        }

    summary = {
        "better_geometry_baseline": better_geom,
        "baseline_mae_gy": {k: float(np.abs(v - y_gy).mean()) for k, v in base_preds.items()},
        "job92_reproduction": job92_repro,
        "interpretation": {
            "dl_beats_geometry_B_vs_best": b_vs_geom,
            "dl_beats_geometry_C0_vs_best": c0_vs_geom,
            "shape_helps_B_vs_C0": b_vs_c0,
            "recommend_geometric_cross_attention_graph": bool(b_vs_c0["ensemble_beats"]),
            "mri_helps_C2_vs_B": c2_vs_b if c2_vs_b is not None else "not_run_yet",
        },
        "c2_meta": c2_meta,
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
    }
    (out_dir / "ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 40)
    print("\n== Arm Summary (Ensemble & Single-Seed MAE + >4 Gy Flagging) ==")
    cols_show = ["arm", "n_params", "ens_mae_All", "ens_mae_Near", "ens_mae_gt4Gy",
                 "seed_mae_All_mean", "seed_mae_All_std", "mean_patient_seed_std_gy",
                 "ens_gt4_sens", "ens_gt4_spec", "ens_gt4_auc", "ens_gt4_tp", "ens_gt4_fp"]
    print(sum_df[cols_show].round(4).to_string(index=False))

    print("\n== Ensemble Paired Bootstrap Comparisons (diff < 0 = new better, 10,000 draws) ==")
    print(comp_df[comp_df["mode"] == "ensemble"][
        ["comparison", "subgroup", "n", "mae_ref", "mae_new", "diff_new_minus_ref", "ci_lo", "ci_hi", "ci_excl_zero_better", "wilcoxon_p"]
    ].round(4).to_string(index=False))

    print("\n== Single-Seed Summary (count of seeds with 95% CI upper bound < 0) ==")
    for a_new, a_ref in pairs:
        for sg in (["All", "Near", "gt4Gy"] + (["CISS"] if a_new == "C2_Points_MRI" and ciss_mask is not None else [])):
            sub = comp_df[(comp_df["arm_new"] == a_new) & (comp_df["arm_ref"] == a_ref) & (comp_df["mode"] != "ensemble") & (comp_df["subgroup"] == sg)]
            if len(sub):
                print(f"  {a_new:14s} vs {a_ref:11s} [{sg:5s}]: {int(sub['ci_excl_zero_better'].sum())}/{len(sub)} seeds beat ref | "
                      f"mean diff={sub['diff_new_minus_ref'].mean():+.4f} Gy")

    print("\n== Per-Fold MAE & Train vs Inner-Val Check ==")
    print(fold_df.round(4).to_string(index=False))
    print("\n== FIXED INTERPRETATION ==")
    print(json.dumps(summary["interpretation"], indent=2))


if __name__ == "__main__":
    main()
