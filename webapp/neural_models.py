"""Exact GPU/CPU inference loaders, flux_faces point clouds, and 3D U-Net dose maps.

Definitions mirror cochlear-dose at commit 5387bb2:
  - cochlear_dose/dicom_io.py (roi_contours, rasterize, rasterize_union)
  - cochlear_dose/geometry.py (_compute_sdf_normals_curv, _extract_surface_flux_faces, mask_centroid_xyz)
  - main_method/pointnet_l0_check.py (fps_indices, build_point_cloud_from_masks, scale_points)
  - cochlear_dose/models/pointnet.py (PointNetDose)
  - cochlear_dose/models/gcag.py (compute_edge_features, GeometricCrossAttentionDose)
  - experiments/06_q5_dose_map_feasibility/q5_feasibility_check.py (64^3 1 mm cube builder)
  - experiments/07_q5_dense_unet/q5_dense_unet_check.py (UNet3D dense dose map model)
"""

from __future__ import annotations

import collections
import math
import os
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pydicom
from matplotlib.path import Path as MplPath
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

# Fixed preprocessing constants (commit 5387bb2)
TUMOUR_NAMES = {"tv", "an", "tumour", "rt an", "tvt1"}
SUBSAMPLES = 4
ISO_SPACING_MM = 0.5
PAD_MM = 4.0
SMOOTH_SIGMA_MM = 0.6
COCH_SMOOTH_SIGMA_MM = 0.25
N_TUMOUR_PTS = 256
N_COCHLEA_PTS = 64
N_TOTAL_PTS = N_TUMOUR_PTS + N_COCHLEA_PTS
PATCH_RADIUS_MM = 10.0

# Fixed architecture constants (commit 5387bb2)
DEFAULT_DROPOUT = 0.3
D_MODEL = 48
N_HEADS = 4
D_HEAD = D_MODEL // N_HEADS
EDGE_FEATURE_DIM = 6
EDGE_HIDDEN_DIM = 16
NODE_FEATURE_DIM = 7
DISTANCE_DECAY_MM = 3.0

# Fixed 3D U-Net constants (job 99 / job 101)
UNET_CUBE = 64
UNET_H1 = 1.0
UNET_SUPER = 2
UNET_SIGMA_MM = 4.0
UNET_SEEDS: tuple[int, ...] = (42, 123, 2026, 7, 99)

_TORCH_LOCK = threading.Lock()


def select_torch_device():
    import torch

    pref = os.environ.get("COCHLEAR_DEVICE", "auto").strip().lower()
    if pref != "cpu" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def device_summary(device) -> str:
    import torch

    if device.type == "cuda":
        name = torch.cuda.get_device_name(device).replace("NVIDIA GeForce ", "").replace("NVIDIA ", "")
        return f"GPU ({name})"
    return "CPU"


# ---------------------------------------------------------------------------
# Exact RTSTRUCT rasterization (cochlear_dose/dicom_io.py)
# ---------------------------------------------------------------------------

def roi_contours(rs: Any, wanted) -> tuple[dict, np.ndarray, float, list[str]]:
    """Per matching ROI: {plane_z: [Nx2 xy polygons]}; plus 3D pts, max z spread, sorted names."""
    num_to_name = {int(r.ROINumber): str(r.ROIName) for r in rs.StructureSetROISequence}
    per_roi: dict[str, dict] = {}
    pts: list[np.ndarray] = []
    z_spread: list[float] = []
    for rc in rs.ROIContourSequence:
        name = num_to_name.get(int(rc.ReferencedROINumber), "")
        if not wanted(name.lower()):
            continue
        planes = per_roi.setdefault(name, collections.defaultdict(list))
        for c in getattr(rc, "ContourSequence", None) or []:
            if str(getattr(c, "ContourGeometricType", "CLOSED_PLANAR")) == "POINT":
                continue
            xyz = np.array(c.ContourData, float).reshape(-1, 3)
            if len(xyz) < 3:
                continue
            planes[round(float(xyz[:, 2].mean()), 2)].append(xyz[:, :2])
            pts.append(xyz)
            z_spread.append(float(np.ptp(xyz[:, 2])))
    return per_roi, (np.vstack(pts) if pts else np.empty((0, 3))), max(z_spread, default=0.0), sorted(per_roi)


def rasterize(planes: dict, x0: float, y0: float, z: np.ndarray, dr: float, dc: float, dz: float, shape: tuple[int, int, int]) -> np.ndarray:
    """Fraction of each voxel inside the ROI (4x4 in-plane supersampling, nearest z contour plane)."""
    nz, ny, nx = shape
    frac = np.zeros(shape, np.float32)
    if not planes:
        return frac
    zp = np.array(sorted(planes))
    spacing = float(np.median(np.diff(zp))) if len(zp) > 1 else dz
    tol = max(spacing, dz) / 2 + 1e-6
    off = (np.arange(SUBSAMPLES) + 0.5) / SUBSAMPLES - 0.5
    plane_frac = {}
    for zk in zp:
        polys = planes[zk]
        allxy = np.vstack(polys)
        j0 = max(int(math.floor((allxy[:, 0].min() - x0) / dc)) - 1, 0)
        j1 = min(int(math.ceil((allxy[:, 0].max() - x0) / dc)) + 2, nx)
        i0 = max(int(math.floor((allxy[:, 1].min() - y0) / dr)) - 1, 0)
        i1 = min(int(math.ceil((allxy[:, 1].max() - y0) / dr)) + 2, ny)
        if j1 <= j0 or i1 <= i0:
            continue
        xs = x0 + (np.arange(j0, j1)[:, None] + off[None, :]).ravel() * dc
        ys = y0 + (np.arange(i0, i1)[:, None] + off[None, :]).ravel() * dr
        gx, gy = np.meshgrid(xs, ys)
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        inside = np.zeros(len(pts), bool)
        for poly in polys:
            inside ^= MplPath(poly).contains_points(pts)
        block = inside.reshape(i1 - i0, SUBSAMPLES, j1 - j0, SUBSAMPLES).mean(axis=(1, 3))
        plane_frac[zk] = (i0, i1, j0, j1, block)
    for k, zk in enumerate(z):
        nearest = zp[np.argmin(np.abs(zp - zk))]
        if abs(nearest - zk) <= tol and nearest in plane_frac:
            i0, i1, j0, j1, block = plane_frac[nearest]
            frac[k, i0:i1, j0:j1] = np.maximum(frac[k, i0:i1, j0:j1], block)
    return frac


def rasterize_union(per_roi: dict, *grid) -> np.ndarray:
    frac = np.zeros(grid[-1], np.float32)
    for planes in per_roi.values():
        frac = np.maximum(frac, rasterize(planes, *grid))
    return frac


# ---------------------------------------------------------------------------
# Exact flux_faces surface extraction (cochlear_dose/geometry.py)
# ---------------------------------------------------------------------------

def _compute_sdf_normals_curv(mask: np.ndarray, spacing_mm: float = ISO_SPACING_MM, smooth_sigma_mm: float = SMOOTH_SIGMA_MM):
    h = float(spacing_mm)
    sdf = distance_transform_edt(~mask, sampling=(h, h, h)) - distance_transform_edt(mask, sampling=(h, h, h))
    phi = gaussian_filter(sdf.astype(np.float64), sigma=smooth_sigma_mm / h)

    gz, gy, gx = np.gradient(phi, h, h, h)
    gmag = np.sqrt(gz * gz + gy * gy + gx * gx)
    valid = gmag > 1e-3
    denom = np.where(valid, gmag, 1.0)
    nz = np.where(valid, gz / denom, 0.0)
    ny = np.where(valid, gy / denom, 0.0)
    nx = np.where(valid, gx / denom, 0.0)

    dnz_dz = np.gradient(nz, h, axis=0)
    dny_dy = np.gradient(ny, h, axis=1)
    dnx_dx = np.gradient(nx, h, axis=2)
    mean_curv = 0.5 * (dnz_dz + dny_dy + dnx_dx)
    mean_curv = np.where(valid, mean_curv, 0.0)
    return phi, np.stack([nz, ny, nx], axis=-1), mean_curv


def _extract_surface_flux_faces(phi: np.ndarray, normals_grid: np.ndarray, curv_grid: np.ndarray, origin_xyz: tuple[float, float, float], spacing_mm: float):
    """Exact flux-weighted zero-crossing surface extraction pinned to match server runs."""
    h = float(spacing_mm)
    inside = phi <= 0.0
    pts_list: list[np.ndarray] = []
    axis_list: list[np.ndarray] = []

    for axis in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        s0, s1 = tuple(sl0), tuple(sl1)

        cross = inside[s0] != inside[s1]
        idx = np.argwhere(cross)
        if len(idx) == 0:
            continue
        p0 = phi[s0][cross]
        p1 = phi[s1][cross]
        denom = p1 - p0
        t = np.where(np.abs(denom) > 1e-12, -p0 / denom, 0.5)
        t = np.clip(t, 0.0, 1.0)

        coords = idx.astype(np.float64)
        coords[:, axis] += t
        pts_list.append(coords * h)
        axis_list.append(np.full(len(idx), axis, dtype=np.int32))

    if not pts_list:
        raise ValueError("no zero-crossing surface elements found")

    pts_zyx = np.vstack(pts_list)
    axes = np.concatenate(axis_list)

    z_ax = np.arange(phi.shape[0], dtype=np.float64) * h
    y_ax = np.arange(phi.shape[1], dtype=np.float64) * h
    x_ax = np.arange(phi.shape[2], dtype=np.float64) * h

    interp_n = RegularGridInterpolator((z_ax, y_ax, x_ax), normals_grid, bounds_error=False, fill_value=0.0)
    interp_h = RegularGridInterpolator((z_ax, y_ax, x_ax), curv_grid, bounds_error=False, fill_value=0.0)

    n_zyx = interp_n(pts_zyx)
    n_norm = np.linalg.norm(n_zyx, axis=1, keepdims=True)
    n_zyx = n_zyx / np.maximum(n_norm, 1e-8)
    h_vals = interp_h(pts_zyx)

    n_axis_abs = np.abs(n_zyx[np.arange(len(axes)), axes])
    areas = (h * h) * n_axis_abs

    x0, y0, z0 = origin_xyz
    pts_xyz = np.column_stack([x0 + pts_zyx[:, 2], y0 + pts_zyx[:, 1], z0 + pts_zyx[:, 0]])
    n_xyz = np.column_stack([n_zyx[:, 2], n_zyx[:, 1], n_zyx[:, 0]])
    return pts_xyz, areas, n_xyz, h_vals, "flux_faces"


def mask_centroid_xyz(mask: np.ndarray, origin_xyz: tuple[float, float, float], spacing_mm: float = ISO_SPACING_MM) -> np.ndarray:
    iz, iy, ix = np.nonzero(mask)
    if len(iz) == 0:
        raise ValueError("empty mask for centroid")
    h = float(spacing_mm)
    x0, y0, z0 = origin_xyz
    return np.array([x0 + ix.mean() * h, y0 + iy.mean() * h, z0 + iz.mean() * h], dtype=np.float64)


# ---------------------------------------------------------------------------
# Exact point-cloud sampling (main_method/pointnet_l0_check.py)
# ---------------------------------------------------------------------------

def fps_indices(pts: np.ndarray, k: int, start_idx: int = 0) -> np.ndarray:
    n = len(pts)
    if n == 0:
        raise ValueError("cannot sample from empty point array")
    if n <= k:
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


def build_point_cloud_from_masks(
    tum: np.ndarray,
    coc: np.ndarray,
    origin_xyz: tuple[float, float, float],
    spacing_mm: float = ISO_SPACING_MM,
) -> np.ndarray:
    """Build centered, mirrored (320, 8) float32 surface cloud pinned to flux_faces."""
    if not tum.any() or not coc.any():
        raise ValueError("empty tumour or cochlea mask")

    phi_tv, n_tv, c_tv_grid = _compute_sdf_normals_curv(tum, spacing_mm, SMOOTH_SIGMA_MM)
    tv_pts, tv_areas, tv_normals, tv_curv, _ = _extract_surface_flux_faces(phi_tv, n_tv, c_tv_grid, origin_xyz, spacing_mm)

    phi_co, n_co, c_co_grid = _compute_sdf_normals_curv(coc, spacing_mm, COCH_SMOOTH_SIGMA_MM)
    coc_pts, coc_areas, coc_normals, coc_curv, _ = _extract_surface_flux_faces(phi_co, n_co, c_co_grid, origin_xyz, spacing_mm)

    keep_tv = tv_areas > 1e-12
    tv_pts, tv_normals, tv_curv = tv_pts[keep_tv], tv_normals[keep_tv], tv_curv[keep_tv]
    keep_co = coc_areas > 1e-12
    coc_pts, coc_normals, coc_curv = coc_pts[keep_co], coc_normals[keep_co], coc_curv[keep_co]

    c_coc = mask_centroid_xyz(coc, origin_xyz, spacing_mm=spacing_mm)
    c_tv = mask_centroid_xyz(tum, origin_xyz, spacing_mm=spacing_mm)

    tv_c = tv_pts - c_coc
    coc_c = coc_pts - c_coc
    tv_n = tv_normals.copy()
    coc_n = coc_normals.copy()
    if (c_tv - c_coc)[0] < 0.0:
        tv_c[:, 0] *= -1.0
        coc_c[:, 0] *= -1.0
        tv_n[:, 0] *= -1.0
        coc_n[:, 0] *= -1.0

    d_tv_to_coc, _ = cKDTree(coc_c).query(tv_c, k=1)
    patch_idx = np.where(d_tv_to_coc <= PATCH_RADIUS_MM)[0]
    if len(patch_idx) >= N_TUMOUR_PTS:
        start_local = int(np.argmin(d_tv_to_coc[patch_idx]))
        sel_local = fps_indices(tv_c[patch_idx], N_TUMOUR_PTS, start_idx=start_local)
        tv_sel = patch_idx[sel_local]
    elif len(tv_c) >= N_TUMOUR_PTS:
        tv_sel = np.argsort(d_tv_to_coc)[:N_TUMOUR_PTS]
    else:
        tv_sel = np.resize(np.argsort(d_tv_to_coc), N_TUMOUR_PTS)

    d_coc_to_tv, _ = cKDTree(tv_c).query(coc_c, k=1)
    coc_sel = fps_indices(coc_c, N_COCHLEA_PTS, start_idx=int(np.argmin(d_coc_to_tv)))

    tv_feats = np.column_stack([tv_c[tv_sel], tv_n[tv_sel], tv_curv[tv_sel], np.ones(N_TUMOUR_PTS, dtype=np.float64)])
    coc_feats = np.column_stack([coc_c[coc_sel], coc_n[coc_sel], coc_curv[coc_sel], np.zeros(N_COCHLEA_PTS, dtype=np.float64)])
    points = np.vstack([tv_feats, coc_feats]).astype(np.float32)
    if points.shape != (N_TOTAL_PTS, 8) or not np.isfinite(points).all():
        raise ValueError(f"Invalid point cloud produced: shape={points.shape}")
    return points


def extract_point_cloud_from_rtstruct(rtss_path: Path) -> np.ndarray:
    """Extract (320, 8) float32 flux_faces point cloud directly from one RTSTRUCT file."""
    rs = pydicom.dcmread(str(rtss_path))
    tum_planes, tum_pts, _, _ = roi_contours(rs, lambda n: n in TUMOUR_NAMES)
    coc_planes, coc_pts, _, _ = roi_contours(rs, lambda n: n.startswith("cochlea"))
    if len(tum_pts) == 0 or len(coc_pts) == 0:
        raise ValueError(f"Empty tumor or cochlea contour array in {rtss_path.name}")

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

    return build_point_cloud_from_masks(tum, coc, (float(lo[0]), float(lo[1]), float(lo[2])), spacing_mm=h)


def _extract_worker(args: tuple[str, str, str]) -> tuple[str, str, np.ndarray]:
    pat, seq, rtss_str = args
    pts = extract_point_cloud_from_rtstruct(Path(rtss_str))
    return pat, seq, pts


def build_cohort_point_clouds(
    patient_ids: list[str],
    idc_root: Path,
    modmap_csv: Path,
    out_npz: Path,
    workers: int = 8,
) -> dict[str, Any]:
    """Extract and cache flux_faces (320, 8) point clouds for all cohort patients (prefer T2 RTSTRUCT)."""
    from scripts.audit_geometry_dose_validation import discover_patient_series_strict, load_modmap

    modmap = load_modmap(modmap_csv)
    tasks: list[tuple[str, str, str]] = []
    for pat in patient_ids:
        smap = discover_patient_series_strict(pat, idc_root, modmap)
        if "T2 RTSTRUCT" in smap:
            seq, rtss = "T2", smap["T2 RTSTRUCT"][1][0]
        else:
            seq, rtss = "T1", smap["T1 RTSTRUCT"][1][0]
        tasks.append((pat, seq, str(rtss)))

    results: dict[str, tuple[str, np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pat, seq, pts in pool.map(_extract_worker, tasks):
            results[pat] = (seq, pts)

    ordered_pats = list(patient_ids)
    points_arr = np.stack([results[p][1] for p in ordered_pats], axis=0).astype(np.float32)
    seq_arr = np.array([results[p][0] for p in ordered_pats])
    assert points_arr.shape == (len(ordered_pats), N_TOTAL_PTS, 8)
    assert np.isfinite(points_arr).all()

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        patients=np.array(ordered_pats),
        points=points_arr,
        seq_used=seq_arr,
        surface_backend="flux_faces",
    )
    return {
        "n_patients": len(ordered_pats),
        "shape": list(points_arr.shape),
        "surface_backend": "flux_faces",
        "t2_count": int((seq_arr == "T2").sum()),
        "t1_count": int((seq_arr == "T1").sum()),
    }


def load_point_clouds_npz(npz_path: Path) -> dict[str, np.ndarray]:
    if not npz_path.is_file():
        return {}
    with np.load(npz_path, allow_pickle=False) as data:
        pats = [str(p) for p in data["patients"].tolist()]
        pts = data["points"]
    return {p: pts[i].astype(np.float32) for i, p in enumerate(pats)}


def scale_points(pts_mm: np.ndarray, xyz_scale: float, curv_mean: float, curv_std: float) -> np.ndarray:
    """Scale xyz isotropically and standardize curvature; leave normals and flag untouched."""
    out = pts_mm.copy()
    out[:, :, 0:3] = out[:, :, 0:3] / max(float(xyz_scale), 1e-6)
    out[:, :, 6] = (out[:, :, 6] - float(curv_mean)) / max(float(curv_std), 1e-6)
    return out


# ---------------------------------------------------------------------------
# Exact 64^3 1 mm U-Net cube extraction (q5_feasibility_check.py / q5_dense_unet_check.py)
# ---------------------------------------------------------------------------

def _unet_super_axes(center: np.ndarray):
    n = UNET_CUBE * UNET_SUPER
    h = UNET_H1 / UNET_SUPER
    half = (n - 1) * 0.5 * h
    return [center[k] - half + np.arange(n) * h for k in range(3)], h


def _unet_pool(a: np.ndarray) -> np.ndarray:
    r = a.reshape(UNET_CUBE, UNET_SUPER, UNET_CUBE, UNET_SUPER, UNET_CUBE, UNET_SUPER)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(r, axis=(1, 3, 5)).astype(np.float32)


def _unet_signed_distance(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.full(mask.shape, 3.0, np.float32)
    d = distance_transform_edt(~mask) - distance_transform_edt(mask)
    return np.clip(d / 15.0, -1.0, 3.0).astype(np.float32)


def extract_unet_cube_from_rtstruct(rtss_path: Path) -> dict[str, np.ndarray]:
    """Extract 64^3 1 mm (tv, co_frac, prior4_unit, center) from one T1 RTSTRUCT."""
    rs = pydicom.dcmread(str(rtss_path))
    tum_planes, tum_pts, _, _ = roi_contours(rs, lambda n: n in TUMOUR_NAMES)
    coc_planes, coc_pts, _, _ = roi_contours(rs, lambda n: n.startswith("cochlea"))
    if len(tum_pts) == 0 or len(coc_pts) == 0:
        raise ValueError(f"Empty tumor or cochlea contour array in {rtss_path.name}")

    all_pts = np.vstack([tum_pts, coc_pts])
    center = 0.5 * (all_pts.min(axis=0) + all_pts.max(axis=0))
    (xs, ys, zq), h = _unet_super_axes(center)
    n = UNET_CUBE * UNET_SUPER
    tv = _unet_pool(rasterize_union(tum_planes, xs[0], ys[0], zq, h, h, h, (n, n, n)))
    co_frac = _unet_pool(rasterize_union(coc_planes, xs[0], ys[0], zq, h, h, h, (n, n, n)))
    if not (tv.sum() > 0 and co_frac.sum() > 0):
        raise ValueError(f"Empty tumor or cochlea cube rasterization in {rtss_path.name}")
    prior4_unit = gaussian_filter(tv, sigma=UNET_SIGMA_MM / UNET_H1, mode="constant").astype(np.float32)
    return {
        "tv": tv.astype(np.float16),
        "co_frac": co_frac.astype(np.float16),
        "prior4_unit": prior4_unit.astype(np.float16),
        "center": center.astype(np.float32),
    }


def _extract_unet_worker(args: tuple[str, str]) -> tuple[str, dict[str, np.ndarray]]:
    pat, rtss_str = args
    return pat, extract_unet_cube_from_rtstruct(Path(rtss_str))


def build_cohort_unet_cubes(
    patient_ids: list[str],
    idc_root: Path,
    modmap_csv: Path,
    out_npz: Path,
    workers: int = 8,
) -> dict[str, Any]:
    """Extract and cache 64^3 1 mm T1 cubes for all 142 cohort patients (job 99 convention)."""
    from scripts.audit_geometry_dose_validation import discover_patient_series_strict, load_modmap

    modmap = load_modmap(modmap_csv)
    tasks: list[tuple[str, str]] = []
    for pat in patient_ids:
        smap = discover_patient_series_strict(pat, idc_root, modmap)
        rtss = smap["T1 RTSTRUCT"][1][0]
        tasks.append((pat, str(rtss)))

    results: dict[str, dict[str, np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pat, cube in pool.map(_extract_unet_worker, tasks):
            results[pat] = cube

    ordered = list(patient_ids)
    tv_arr = np.stack([results[p]["tv"] for p in ordered], axis=0).astype(np.float16)
    co_arr = np.stack([results[p]["co_frac"] for p in ordered], axis=0).astype(np.float16)
    pr_arr = np.stack([results[p]["prior4_unit"] for p in ordered], axis=0).astype(np.float16)
    cen_arr = np.stack([results[p]["center"] for p in ordered], axis=0).astype(np.float32)
    assert tv_arr.shape == (len(ordered), UNET_CUBE, UNET_CUBE, UNET_CUBE)
    assert np.isfinite(tv_arr).all() and np.isfinite(co_arr).all() and np.isfinite(pr_arr).all()

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        patients=np.array(ordered),
        tv=tv_arr,
        co_frac=co_arr,
        prior4_unit=pr_arr,
        centers=cen_arr,
    )
    return {"n_patients": len(ordered), "shape": list(tv_arr.shape), "size_mb": round(out_npz.stat().st_size / 1e6, 2)}


def load_unet_cubes_npz(npz_path: Path) -> dict[str, dict[str, np.ndarray]]:
    if not npz_path.is_file():
        return {}
    with np.load(npz_path, allow_pickle=False) as data:
        pats = [str(p) for p in data["patients"].tolist()]
        tv_all = data["tv"]
        co_all = data["co_frac"]
        pr_all = data["prior4_unit"]
        cen_all = data["centers"]
    return {
        p: {
            "tv": tv_all[i],
            "co_frac": co_all[i],
            "prior4_unit": pr_all[i],
            "center": cen_all[i],
        }
        for i, p in enumerate(pats)
    }


def build_unet_input_tensor(cube: dict[str, np.ndarray], rx_gy: float) -> tuple[np.ndarray, bool]:
    """Build mirrored (1, 6, 64, 64, 64) float32 tensor matching q5_dense_unet_check.build_arrays."""
    tv = cube["tv"].astype(np.float32)
    co = cube["co_frac"].astype(np.float32)
    prior_unit = cube["prior4_unit"].astype(np.float32)
    idx = np.arange(UNET_CUBE, dtype=np.float32)
    tx = float((tv.sum(axis=(0, 1)) * idx).sum() / max(float(tv.sum()), 1e-8))
    cx = float((co.sum(axis=(0, 1)) * idx).sum() / max(float(co.sum()), 1e-8))
    flipped = cx < tx
    if flipped:
        tv = tv[:, :, ::-1].copy()
        co = co[:, :, ::-1].copy()
        prior_unit = prior_unit[:, :, ::-1].copy()

    co_bin = co >= 0.5 if (co >= 0.5).any() else co > 0
    x = np.zeros((1, 6, UNET_CUBE, UNET_CUBE, UNET_CUBE), dtype=np.float32)
    x[0, 0] = tv
    x[0, 1] = co
    x[0, 2] = _unet_signed_distance(tv >= 0.5)
    x[0, 3] = _unet_signed_distance(co_bin)
    # Match float16 storage precision used by q5_dense_unet_check.build_arrays
    x[0, 4] = prior_unit
    x[0, 5] = float(rx_gy) / 13.0
    return x.astype(np.float16).astype(np.float32), flipped


# ---------------------------------------------------------------------------
# Exact PyTorch architectures (GCAG, PointNet, 3D U-Net)
# ---------------------------------------------------------------------------

def compute_edge_features(points_mm):
    """SE(3)-invariant bipartite edge features (B, 64, 256, 6) computed in mm space BEFORE scaling."""
    import torch

    tumour_xyz = points_mm[:, :N_TUMOUR_PTS, 0:3]
    tumour_normal = points_mm[:, :N_TUMOUR_PTS, 3:6]
    cochlea_xyz = points_mm[:, N_TUMOUR_PTS:N_TUMOUR_PTS + N_COCHLEA_PTS, 0:3]
    cochlea_normal = points_mm[:, N_TUMOUR_PTS:N_TUMOUR_PTS + N_COCHLEA_PTS, 3:6]

    delta = tumour_xyz[:, None, :, :] - cochlea_xyz[:, :, None, :]
    distance = torch.sqrt((delta ** 2).sum(dim=-1) + 1e-12)
    unit = delta / (distance[..., None] + 1e-6)

    tumour_normal_b = tumour_normal[:, None, :, :]
    cochlea_normal_b = cochlea_normal[:, :, None, :]
    tumour_facing = (tumour_normal_b * (-unit)).sum(dim=-1)
    cochlea_facing = (cochlea_normal_b * unit).sum(dim=-1)
    normal_alignment = (tumour_normal_b * cochlea_normal_b).sum(dim=-1)

    return torch.stack([
        torch.log1p(distance),
        1.0 / (distance + 1.0),
        torch.exp(-distance / DISTANCE_DECAY_MM),
        tumour_facing,
        cochlea_facing,
        normal_alignment,
    ], dim=-1)


def _build_torch_model(model_kind: str, global_dim: int = 19):
    import torch
    import torch.nn as nn

    if model_kind == "gcag":
        class GeometricCrossAttentionDose(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.tumour_enc = nn.Sequential(nn.Linear(NODE_FEATURE_DIM, D_MODEL), nn.LayerNorm(D_MODEL), nn.ReLU())
                self.cochlea_enc = nn.Sequential(nn.Linear(NODE_FEATURE_DIM, D_MODEL), nn.LayerNorm(D_MODEL), nn.ReLU())
                self.edge_bias_mlp = nn.Sequential(
                    nn.Linear(EDGE_FEATURE_DIM, EDGE_HIDDEN_DIM), nn.ReLU(), nn.Linear(EDGE_HIDDEN_DIM, N_HEADS)
                )
                self.w_query = nn.Linear(D_MODEL, D_MODEL)
                self.w_key = nn.Linear(D_MODEL, D_MODEL)
                self.w_value = nn.Linear(D_MODEL, D_MODEL)
                self.w_out = nn.Linear(D_MODEL, D_MODEL)
                self.attn_dropout = nn.Dropout(DEFAULT_DROPOUT)
                self.attn_residual_dropout = nn.Dropout(DEFAULT_DROPOUT)
                self.attn_norm = nn.LayerNorm(D_MODEL)
                self.ffn = nn.Sequential(
                    nn.Linear(D_MODEL, D_MODEL), nn.ReLU(), nn.Dropout(DEFAULT_DROPOUT), nn.Linear(D_MODEL, D_MODEL)
                )
                self.ffn_residual_dropout = nn.Dropout(DEFAULT_DROPOUT)
                self.ffn_norm = nn.LayerNorm(D_MODEL)
                self.head = nn.Sequential(
                    nn.Linear(2 * D_MODEL + global_dim, 64), nn.ReLU(), nn.Dropout(DEFAULT_DROPOUT), nn.Linear(64, 1)
                )

            def forward(self, points, edge_features, glob, return_attn: bool = False):
                batch = points.shape[0]
                tumour_h = self.tumour_enc(points[:, :N_TUMOUR_PTS, :NODE_FEATURE_DIM])
                cochlea_h = self.cochlea_enc(points[:, N_TUMOUR_PTS:N_TUMOUR_PTS + N_COCHLEA_PTS, :NODE_FEATURE_DIM])

                query = self.w_query(cochlea_h).view(batch, N_COCHLEA_PTS, N_HEADS, D_HEAD).permute(0, 2, 1, 3)
                key = self.w_key(tumour_h).view(batch, N_TUMOUR_PTS, N_HEADS, D_HEAD).permute(0, 2, 1, 3)
                value = self.w_value(tumour_h).view(batch, N_TUMOUR_PTS, N_HEADS, D_HEAD).permute(0, 2, 1, 3)
                edge_bias = self.edge_bias_mlp(edge_features).permute(0, 3, 1, 2)

                logits = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(D_HEAD) + edge_bias
                attn = torch.softmax(logits, dim=-1)
                context = torch.matmul(self.attn_dropout(attn), value)
                context = context.permute(0, 2, 1, 3).reshape(batch, N_COCHLEA_PTS, D_MODEL)
                cochlea_h = self.attn_norm(cochlea_h + self.attn_residual_dropout(self.w_out(context)))
                cochlea_h = self.ffn_norm(cochlea_h + self.ffn_residual_dropout(self.ffn(cochlea_h)))

                pooled = torch.cat([cochlea_h.mean(dim=1), cochlea_h.max(dim=1).values], dim=-1)
                prediction = self.head(torch.cat([pooled, glob], dim=1)).squeeze(-1)
                if return_attn:
                    return prediction, attn.mean(dim=(1, 2))
                return prediction

        return GeometricCrossAttentionDose()

    if model_kind == "pointnet":
        class PointNetDose(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.point_mlp = nn.Sequential(
                    nn.Linear(8, 64),
                    nn.LayerNorm(64),
                    nn.ReLU(),
                    nn.Linear(64, 128),
                    nn.LayerNorm(128),
                    nn.ReLU(),
                )
                self.head = nn.Sequential(
                    nn.Linear(128 + global_dim, 64),
                    nn.ReLU(),
                    nn.Dropout(DEFAULT_DROPOUT),
                    nn.Linear(64, 1),
                )

            def forward(self, pts, glob):
                feat = self.point_mlp(pts)
                pooled = feat.max(dim=1).values
                return self.head(torch.cat([pooled, glob], dim=1)).squeeze(-1)

        return PointNetDose()

    if model_kind == "unet_dense":
        def block(cin: int, cout: int):
            return nn.Sequential(
                nn.Conv3d(cin, cout, 3, padding=1),
                nn.GroupNorm(8, cout),
                nn.LeakyReLU(0.1, True),
                nn.Conv3d(cout, cout, 3, padding=1),
                nn.GroupNorm(8, cout),
                nn.LeakyReLU(0.1, True),
            )

        class UNet3D(nn.Module):
            def __init__(self, cin: int = 6, w: tuple[int, ...] = (16, 32, 64, 128)) -> None:
                super().__init__()
                self.enc = nn.ModuleList([block(cin, w[0])] + [block(w[k - 1], w[k]) for k in range(1, len(w))])
                self.up = nn.ModuleList([nn.ConvTranspose3d(w[k], w[k - 1], 2, stride=2) for k in range(len(w) - 1, 0, -1)])
                self.dec = nn.ModuleList([block(2 * w[k - 1], w[k - 1]) for k in range(len(w) - 1, 0, -1)])
                self.out = nn.Conv3d(w[0], 1, 1)

            def forward(self, x):
                skips = []
                for k, e in enumerate(self.enc):
                    x = e(x if k == 0 else torch.nn.functional.max_pool3d(x, 2))
                    skips.append(x)
                for up, dec, s in zip(self.up, self.dec, reversed(skips[:-1])):
                    x = dec(torch.cat([up(x), s], 1))
                return self.out(x)[:, 0]

        return UNet3D()

    raise ValueError(f"Unsupported neural model kind: {model_kind!r}")


# ---------------------------------------------------------------------------
# Checkpoint discovery & GPU/CPU ensemble runners
# ---------------------------------------------------------------------------

def default_weights_dirs(webapp_dir: Path) -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get("COCHLEAR_WEIGHTS_DIR", "").strip()
    if env_dir:
        dirs.append(Path(env_dir))
    repo_root = webapp_dir.parent
    dirs.extend([
        webapp_dir / "artifacts" / "weights",
        repo_root / "cochlear-dose" / "verification" / "runs" / "job94_gcag" / "weights",
        repo_root / "cochlear-dose" / "verification" / "runs" / "job92_pointnet" / "weights",
        repo_root / "cochlear-dose" / "verification" / "runs" / "job101_q5_unet" / "weights",
    ])
    return dirs


def discover_checkpoint_files(
    model_kind: str,
    search_dirs: list[Path],
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict[int, list[Path]] | None:
    """Locate a complete 5-fold x len(seeds) set of <model_kind>_f<fold>_s<seed>.pt files."""
    found: dict[tuple[int, int], Path] = {}
    for root in search_dirs:
        if not root.is_dir():
            continue
        for f in range(5):
            for s in seeds:
                if (f, s) in found:
                    continue
                target = f"{model_kind}_f{f}_s{s}.pt"
                matches = sorted(root.rglob(target))
                if matches:
                    found[(f, s)] = matches[0]
    if len(found) < 5 * len(seeds):
        return None
    return {f: [found[(f, s)] for s in seeds] for f in range(5)}


class NeuralEnsembleRunner:
    """Loads 25 fold x seed GCAG or PointNet checkpoints on GPU (with CPU fallback)."""

    def __init__(self, model_kind: str, ckpt_paths_by_fold: dict[int, list[Path]], device=None) -> None:
        import torch

        self.model_kind = model_kind
        self.device = device if device is not None else select_torch_device()
        self.device_label = device_summary(self.device)
        self.entries_by_fold: dict[int, list[dict[str, Any]]] = {}
        for f in range(5):
            fold_entries: list[dict[str, Any]] = []
            for path in ckpt_paths_by_fold[f]:
                ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
                glob_cols = [str(c) for c in ckpt["glob_columns"]]
                model = _build_torch_model(model_kind, global_dim=len(glob_cols))
                model.load_state_dict(ckpt["state_dict"])
                model.to(self.device)
                model.eval()
                glob_mean = np.asarray(ckpt["glob_mean"], dtype=np.float64)
                glob_scale = np.asarray(ckpt["glob_scale"], dtype=np.float64)
                fold_entries.append({
                    "model": model,
                    "glob_columns": glob_cols,
                    "glob_mean": glob_mean,
                    "glob_scale": np.where(glob_scale == 0.0, 1.0, glob_scale),
                    "xyz_scale": float(ckpt["xyz_scale"]),
                    "curv_mean": float(ckpt["curv_mean"]),
                    "curv_std": float(ckpt["curv_std"]),
                    "path": str(path),
                })
            self.entries_by_fold[f] = fold_entries

    def predict_one(
        self,
        pts_mm: np.ndarray,
        features: dict[str, float],
        rx_gy: float,
        fold: int | None = None,
    ) -> float:
        """Predict mean cochlear dose (Gy) clamping each seed >= 0 before averaging."""
        import torch

        pts_b = np.ascontiguousarray(pts_mm[None, ...], dtype=np.float32)
        if pts_b.shape != (1, N_TOTAL_PTS, 8) or not np.isfinite(pts_b).all():
            raise ValueError(f"Expected finite point cloud (320, 8), got {pts_mm.shape}")

        entries = self.entries_by_fold[fold] if fold is not None else [
            e for f in range(5) for e in self.entries_by_fold[f]
        ]

        preds_gy: list[float] = []
        with _TORCH_LOCK, torch.inference_mode():
            edges_t = (
                compute_edge_features(torch.from_numpy(pts_b).to(self.device))
                if self.model_kind == "gcag"
                else None
            )
            for e in entries:
                pts_scaled = scale_points(pts_b, e["xyz_scale"], e["curv_mean"], e["curv_std"])
                pts_t = torch.from_numpy(np.ascontiguousarray(pts_scaled, dtype=np.float32)).to(self.device)
                g_raw = np.array([[float(features[c]) for c in e["glob_columns"]]], dtype=np.float64)
                g_std = ((g_raw - e["glob_mean"]) / e["glob_scale"]).astype(np.float32)
                g_t = torch.from_numpy(g_std).to(self.device)
                if self.model_kind == "gcag":
                    pred_norm = float(e["model"](pts_t, edges_t, g_t).item())
                else:
                    pred_norm = float(e["model"](pts_t, g_t).item())
                preds_gy.append(max(0.0, pred_norm * float(rx_gy)))
        return float(np.mean(preds_gy))

    def predict_oof_all(self, cohort_records: list[dict[str, Any]], point_clouds: dict[str, np.ndarray]) -> np.ndarray:
        """Compute out-of-fold 5-seed ensemble predictions for all 142 cohort records."""
        preds = np.empty(len(cohort_records), dtype=float)
        for i, rec in enumerate(cohort_records):
            pid = rec["patient_id"]
            if pid not in point_clouds:
                raise KeyError(f"Missing cached point cloud for {pid}")
            preds[i] = self.predict_one(point_clouds[pid], rec["features"], float(rec["rx_gy"]), fold=int(rec["fold"]))
        if not np.isfinite(preds).all():
            raise ValueError(f"Non-finite OOF predictions in {self.model_kind}")
        return preds


class UNetEnsembleRunner:
    """Loads 25 fold x seed 3D U-Net (unet_dense) checkpoints on GPU (with CPU fallback)."""

    def __init__(self, ckpt_paths_by_fold: dict[int, list[Path]], device=None) -> None:
        import torch

        self.model_kind = "unet_dense"
        self.device = device if device is not None else select_torch_device()
        self.device_label = device_summary(self.device)
        self.models_by_fold: dict[int, list[Any]] = {}
        for f in range(5):
            fold_models = []
            for path in ckpt_paths_by_fold[f]:
                ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
                model = _build_torch_model("unet_dense")
                model.load_state_dict(ckpt["state_dict"])
                model.to(self.device)
                model.eval()
                fold_models.append(model)
            self.models_by_fold[f] = fold_models

    def predict_one(
        self,
        cube: dict[str, np.ndarray],
        rx_gy: float,
        fold: int | None = None,
        return_map: bool = False,
    ) -> tuple[float, np.ndarray | None]:
        """Predict cochlear mean (Gy) and optional 64^3 patient-LPS dose map (Gy)."""
        import torch

        x_np, flipped = build_unet_input_tensor(cube, rx_gy)
        models = self.models_by_fold[fold] if fold is not None else [
            m for f in range(5) for m in self.models_by_fold[f]
        ]
        use_amp = self.device.type == "cuda"
        rx_f = float(rx_gy)

        cms_gy: list[float] = []
        map_acc: np.ndarray | None = np.zeros((UNET_CUBE, UNET_CUBE, UNET_CUBE), dtype=np.float32) if return_map else None

        with _TORCH_LOCK, torch.inference_mode():
            x_t = torch.from_numpy(x_np).to(self.device)
            prior_t = x_t[:, 4]
            co_t = x_t[:, 1]
            co_sum = co_t.sum(dim=(1, 2, 3))
            for model in models:
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                    r = model(x_t)
                m = prior_t + r.float()
                cm_norm = float(((m * co_t).sum(dim=(1, 2, 3)) / co_sum).item())
                cms_gy.append(max(0.0, cm_norm * rx_f))
                if return_map and map_acc is not None:
                    map_acc += np.maximum(0.0, m[0].float().cpu().numpy() * rx_f)

        mean_gy = float(np.mean(cms_gy))
        if not return_map or map_acc is None:
            return mean_gy, None
        dose_map = map_acc / float(len(models))
        if flipped:
            dose_map = dose_map[:, :, ::-1].copy()
        return mean_gy, dose_map

    def predict_oof_all(self, cohort_records: list[dict[str, Any]], unet_cubes: dict[str, dict[str, np.ndarray]]) -> np.ndarray:
        """Compute out-of-fold 5-seed predictions for all 142 cohort cases (batched per fold on GPU)."""
        import torch

        n = len(cohort_records)
        preds = np.full(n, np.nan, dtype=float)
        use_amp = self.device.type == "cuda"

        by_fold: dict[int, list[int]] = {f: [] for f in range(5)}
        for i, rec in enumerate(cohort_records):
            by_fold[int(rec["fold"])].append(i)

        with _TORCH_LOCK, torch.inference_mode():
            for f in range(5):
                idxs = by_fold[f]
                xs = []
                rxs = []
                for idx in idxs:
                    rec = cohort_records[idx]
                    x_np, _ = build_unet_input_tensor(unet_cubes[rec["patient_id"]], float(rec["rx_gy"]))
                    xs.append(x_np[0])
                    rxs.append(float(rec["rx_gy"]))
                X_f = np.stack(xs, axis=0)
                rx_arr = np.array(rxs, dtype=np.float64)
                seed_mat = np.zeros((len(idxs), len(self.models_by_fold[f])), dtype=np.float64)

                for si, model in enumerate(self.models_by_fold[f]):
                    for start in range(0, len(idxs), 8):
                        xb = torch.from_numpy(X_f[start:start + 8]).to(self.device)
                        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_amp):
                            r = model(xb)
                        m = xb[:, 4] + r.float()
                        co = xb[:, 1]
                        cm = ((m * co).sum(dim=(1, 2, 3)) / co.sum(dim=(1, 2, 3))).float().cpu().numpy()
                        seed_mat[start:start + 8, si] = np.maximum(0.0, cm * rx_arr[start:start + 8])

                ens = seed_mat.mean(axis=1)
                for k_i, idx in enumerate(idxs):
                    preds[idx] = float(ens[k_i])

        if not np.isfinite(preds).all():
            raise ValueError("Non-finite OOF predictions in unet_dense")
        return preds
