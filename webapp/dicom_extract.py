"""Strict DICOM ZIP geometry extractor and zoomed tumor-cochlea preview renderer.

Imports production v2 geometry and dose functions directly from
scripts/audit_geometry_dose_validation.py so live uploads match the benchmark table.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pydicom
from PIL import Image
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_geometry_dose_validation import (  # noqa: E402
    build_mr_affine_pydicom,
    compute_directional_features,
    discover_patient_series_strict,
    extract_rtstruct_rois_grouped,
    ibsi_mesh_features,
    is_cochlea_roi,
    is_tv_roi,
    load_modmap,
    load_rtdose_interpolator_pydicom,
    rasterize_rois_union_pydicom,
    signed_edt_geometry,
)

MAX_ZIP_FILES = 400
MAX_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
SKIP_EXTS = {".txt", ".md", ".csv", ".json", ".xml", ".png", ".jpg", ".jpeg", ".pdf"}
PREVIEW_PX = 440


def _downsample_loop(pts: np.ndarray, max_pts: int = 36) -> list[list[float]]:
    if len(pts) <= max_pts:
        chosen = pts
    else:
        idx = np.linspace(0, len(pts) - 1, max_pts, endpoint=False).round().astype(int)
        chosen = pts[idx]
    return [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in chosen]


def render_zoomed_mri_and_3d(
    t1_grid: dict[str, Any],
    tv_mask: np.ndarray,
    co_mask: np.ndarray,
    tv_polys: list[np.ndarray],
    co_polys: list[np.ndarray],
) -> dict[str, Any]:
    """Render an axial T1 crop with vector overlays and a 3D contour stack."""
    nz, ny, nx = tv_mask.shape
    dx, dy, _dz = t1_grid["spacing_xyz"]
    M_inv = t1_grid["M_inv"]
    M = t1_grid["M"]
    origin = t1_grid["origin"]

    co_counts = co_mask.sum(axis=(1, 2))
    tv_counts = tv_mask.sum(axis=(1, 2))
    # Prefer the largest cochlear cross-section that also contains tumor.
    shared = np.where(tv_counts > 0, co_counts, 0)
    if shared.any():
        z_best = int(np.argmax(shared))
    elif co_counts.any():
        z_best = int(np.argmax(co_counts))
    else:
        if int(tv_counts.max()) == 0:
            raise ValueError("Tumor and cochlea masks are empty after rasterization.")
        z_best = int(np.argmax(tv_counts))

    # Load only the single axial slice pixels needed for the preview
    ds = pydicom.dcmread(str(t1_grid["sorted_slice_files"][z_best]))
    img = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    img = img * slope + intercept
    nonzero = img[img > np.percentile(img, 5)]
    if nonzero.size > 10:
        lo, hi = np.percentile(nonzero, [2, 99])
    else:
        lo, hi = float(img.min()), float(img.max())
    if hi <= lo:
        hi = lo + 1.0
    img_u8 = np.clip((img - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)

    # Keep the anatomy centered unless a scan edge limits the available margin.
    z0, z1 = max(0, z_best - 2), min(nz, z_best + 3)
    slab = (co_mask | tv_mask)[z0:z1]
    if not slab.any():
        slab = co_mask | tv_mask
    _, ys, xs = np.where(slab)
    x_min_px, x_max_px = float(xs.min()), float(xs.max())
    y_min_px, y_max_px = float(ys.min()), float(ys.max())
    cx_px = 0.5 * (x_min_px + x_max_px)
    cy_px = 0.5 * (y_min_px + y_max_px)
    span_x_mm = (x_max_px - x_min_px + 1.0) * dx
    span_y_mm = (y_max_px - y_min_px + 1.0) * dy
    height_mm = max(span_x_mm, span_y_mm, 14.0) + 28.0
    crop_w = min(nx, max(1, round(1.4 * height_mm / dx)))
    crop_h = min(ny, max(1, round(height_mm / dy)))
    x0 = min(nx - crop_w, max(0, round(cx_px - (crop_w - 1) / 2)))
    y0 = min(ny - crop_h, max(0, round(cy_px - (crop_h - 1) / 2)))
    crop = img_u8[y0:y0 + crop_h, x0:x0 + crop_w]
    width_px = max(1, round(PREVIEW_PX * crop_w * dx / (crop_h * dy)))
    pil_img = Image.fromarray(crop).resize((width_px, PREVIEW_PX), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    image_data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _slice_outlines(polys: list[np.ndarray]) -> list[list[list[float]]]:
        out: list[list[list[float]]] = []
        for pts in polys:
            ijks = (M_inv @ (pts - origin).T).T
            k = int(round(float(ijks[:, 2].mean())))
            if k != z_best:
                continue
            coords = [
                [
                    round((float(p[0]) - x0 + 0.5) / crop_w * 100.0, 2),
                    round((float(p[1]) - y0 + 0.5) / crop_h * 100.0, 2),
                ]
                for p in ijks
            ]
            out.append(coords)
        return out

    # 3D contour stack centered on cochlea voxel centroid (LPS mm)
    co_z, co_y, co_x = np.where(co_mask)
    tv_z, tv_y, tv_x = np.where(tv_mask)
    co_lps = (M @ np.column_stack([co_x, co_y, co_z]).T).T + origin
    tv_lps = (M @ np.column_stack([tv_x, tv_y, tv_z]).T).T + origin
    co_center = co_lps.mean(axis=0)

    def _to_3d_loops(polys: list[np.ndarray], max_loops: int = 44) -> list[list[list[float]]]:
        if len(polys) <= max_loops:
            chosen = polys
        else:
            idx = np.linspace(0, len(polys) - 1, max_loops).round().astype(int)
            chosen = [polys[i] for i in idx]
        return [_downsample_loop(pts - co_center, max_pts=36) for pts in chosen]

    tree = cKDTree(tv_lps)
    dists, nn_idx = tree.query(co_lps)
    best_co = int(np.argmin(dists))
    best_tv = int(nn_idx[best_co])
    gap_seg = [
        [round(float(v), 3) for v in (co_lps[best_co] - co_center)],
        [round(float(v), 3) for v in (tv_lps[best_tv] - co_center)],
    ]

    return {
        "available": True,
        "slice_index": int(z_best),
        "slice_count": int(nz),
        "crop_width_mm": round(crop_w * dx, 2),
        "crop_plane": {
            "origin_lps": [
                round(float(v), 4)
                for v in (origin + M @ np.array([x0 - 0.5, y0 - 0.5, float(z_best)], dtype=np.float64))
            ],
            "u_lps": [round(float(v), 4) for v in (M @ np.array([float(crop_w), 0.0, 0.0], dtype=np.float64))],
            "v_lps": [round(float(v), 4) for v in (M @ np.array([0.0, float(crop_h), 0.0], dtype=np.float64))],
        },
        "image_data_url": image_data_url,
        "outlines": {
            "tumor": _slice_outlines(tv_polys),
            "cochlea": _slice_outlines(co_polys),
        },
        "paths_mm": {
            "tumor": _to_3d_loops(tv_polys),
            "cochlea": _to_3d_loops(co_polys),
        },
        "gap_segment_mm": gap_seg,
    }


def render_dose_overlay(
    dose_map_zyx: np.ndarray,
    cube_center_lps: np.ndarray,
    crop_plane: dict[str, list[float]],
    rx_gy: float,
    min_display_gy: float = 1.5,
) -> dict[str, Any]:
    """Project a 64^3 1 mm predicted dose cube onto the zoomed axial T1 crop plane."""
    from scipy.ndimage import map_coordinates
    from skimage.measure import find_contours

    orig = np.asarray(crop_plane["origin_lps"], dtype=np.float64)
    u_vec = np.asarray(crop_plane["u_lps"], dtype=np.float64)
    v_vec = np.asarray(crop_plane["v_lps"], dtype=np.float64)
    center = np.asarray(cube_center_lps, dtype=np.float64)

    u_len = float(np.linalg.norm(u_vec))
    v_len = float(np.linalg.norm(v_vec))
    grid_h = 220
    grid_w = max(80, int(round(grid_h * u_len / max(v_len, 1e-6))))

    a = (np.arange(grid_w, dtype=np.float64) + 0.5) / grid_w
    b = (np.arange(grid_h, dtype=np.float64) + 0.5) / grid_h
    aa, bb = np.meshgrid(a, b)
    lps = orig[None, None, :] + aa[..., None] * u_vec[None, None, :] + bb[..., None] * v_vec[None, None, :]
    idx = (lps - center[None, None, :]) + 31.5  # 1.0 mm voxels centered at center

    coords = np.array([idx[..., 2].ravel(), idx[..., 1].ravel(), idx[..., 0].ravel()], dtype=np.float64)
    slc = map_coordinates(dose_map_zyx.astype(np.float32), coords, order=1, mode="constant", cval=0.0).reshape(grid_h, grid_w)
    slc = np.maximum(0.0, slc)

    # Perceptually clear clinical colorwash: transparent < 1.5 Gy, teal -> amber -> coral-red
    stops_gy = np.array([min_display_gy, 4.0, max(7.0, 0.65 * float(rx_gy)), max(10.0, float(rx_gy))], dtype=np.float32)
    stops_rgb = np.array([
        [37, 150, 190],   # 1.5 Gy cool teal-blue
        [245, 190, 65],   # 4.0 Gy reference amber
        [235, 115, 45],   # mid-high orange
        [215, 45, 55],    # Rx coral-red
    ], dtype=np.float32)

    rgba = np.zeros((grid_h, grid_w, 4), dtype=np.uint8)
    vis = slc >= min_display_gy
    if vis.any():
        vals = slc[vis]
        for ch in range(3):
            rgba[..., ch][vis] = np.clip(np.interp(vals, stops_gy, stops_rgb[:, ch]), 0, 255).astype(np.uint8)
        alpha = np.interp(vals, [min_display_gy, 4.0, float(rx_gy)], [42.0, 96.0, 128.0])
        rgba[..., 3][vis] = np.clip(alpha, 0, 140).astype(np.uint8)

    pil_img = Image.fromarray(rgba, mode="RGBA")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _contours_pct(level_gy: float) -> list[list[list[float]]]:
        if float(slc.max()) <= level_gy:
            return []
        loops: list[list[list[float]]] = []
        for c in find_contours(slc, level=level_gy):
            if len(c) < 6:
                continue
            step = max(1, len(c) // 64)
            sub = c[::step]
            loops.append([
                [round(float((pt[1] + 0.5) / grid_w * 100.0), 2), round(float((pt[0] + 0.5) / grid_h * 100.0), 2)]
                for pt in sub
            ])
        return loops

    return {
        "available": True,
        "image_data_url": data_url,
        "isodoses": {
            "4gy": _contours_pct(4.0),
            "rx": _contours_pct(float(rx_gy)),
        },
        "min_display_gy": min_display_gy,
        "rx_gy": round(float(rx_gy), 2),
        "max_gy": round(float(slc.max()), 2),
        "note": "U-Net prediction",
    }


def extract_from_dicom_dir(
    t1_dir: Path,
    rtss_path: Path,
    rx_gy: float,
    rtdose_path: Path | None = None,
    include_point_cloud: bool = False,
    include_unet_cube: bool = False,
) -> dict[str, Any]:
    """Run exact v2 geometry pipeline on a validated T1 MR folder and RTSTRUCT."""
    rx_val = float(rx_gy)
    if not (np.isfinite(rx_val) and 4.0 <= rx_val <= 30.0):
        raise ValueError("Prescription Rx must be between 4 and 30 Gy.")

    t1_grid = build_mr_affine_pydicom(t1_dir)
    tv_rois, _ = extract_rtstruct_rois_grouped(rtss_path, is_tv_roi)
    co_rois, _ = extract_rtstruct_rois_grouped(rtss_path, is_cochlea_roi)
    if not tv_rois:
        raise ValueError("No vestibular schwannoma tumor ROI (TV/AN/Tumour) found in RTSTRUCT.")
    if not co_rois:
        raise ValueError("No cochlea ROI found in RTSTRUCT.")

    tv_mask = rasterize_rois_union_pydicom(tv_rois, t1_grid, combine_mode="xor")
    co_mask = rasterize_rois_union_pydicom(co_rois, t1_grid, combine_mode="xor")
    if int(tv_mask.sum()) == 0:
        raise ValueError("Tumor ROI rasterized to 0 voxels on the MR grid.")
    if int(co_mask.sum()) == 0:
        raise ValueError("Cochlea ROI rasterized to 0 voxels on the MR grid.")

    spacing_xyz = t1_grid["spacing_xyz"]
    edt = signed_edt_geometry(tv_mask, co_mask, spacing_xyz)
    mesh_tv = ibsi_mesh_features(tv_mask, spacing_xyz, cov_ddof=1)
    mesh_co = ibsi_mesh_features(co_mask, spacing_xyz, cov_ddof=1)

    tv_z, tv_y, tv_x = np.where(tv_mask)
    co_z, co_y, co_x = np.where(co_mask)
    tv_lps = (t1_grid["M"] @ np.column_stack([tv_x, tv_y, tv_z]).T).T + t1_grid["origin"]
    co_lps = (t1_grid["M"] @ np.column_stack([co_x, co_y, co_z]).T).T + t1_grid["origin"]
    dir_feats = compute_directional_features(tv_lps, co_lps)

    features: dict[str, float] = {
        "rx_gy": rx_val,
        "min_dist_mm": float(edt["edt_min_signed_mm"]),
        "log_min_dist_mm": float(np.arcsinh(edt["edt_min_signed_mm"])),
        "dth_mean_mm": float(edt["edt_mean_mm"]),
        "dth_p10_mm": float(edt["edt_p10_mm"]),
        "dth_p90_mm": float(edt["edt_p90_mm"]),
        "dth_std_mm": float(edt["edt_std_mm"]),
        "ovh_1mm": float(edt["edt_ovh_1mm"]),
        "ovh_2mm": float(edt["edt_ovh_2mm"]),
        "ovh_3mm": float(edt["edt_ovh_3mm"]),
        "ovh_5mm": float(edt["edt_ovh_5mm"]),
        "ovh_auc_10mm": float(edt["edt_ovh_auc_10mm"]),
        "log_tv_vol_cc": float(np.log1p(max(0.0, mesh_tv["vol_mesh_cc"]))),
        "cochlea_vol_cc": float(mesh_co["vol_mesh_cc"]),
        "tv_elongation": float(mesh_tv["elongation_ibsi"]),
        "tv_extent_toward_coch_mm": float(dir_feats["tv_extent_toward_coch_mm"]),
        "rel_ml_mm": float(dir_feats["rel_ml_mm"]),
        "rel_ap_mm": float(dir_feats["rel_ap_mm"]),
        "rel_si_mm": float(dir_feats["rel_si_mm"]),
    }

    planned_co_dmean: float | None = None
    if rtdose_path is not None:
        dose_itp = load_rtdose_interpolator_pydicom(rtdose_path)
        co_d, co_oob, co_bounds = dose_itp["eval_lps_with_oob"](co_lps)
        if co_oob > 0:
            raise ValueError(f"{co_oob} cochlea voxels fall outside RTDOSE bounds ({co_bounds}).")
        planned_co_dmean = float(co_d.mean())

    tv_polys = [p for _, ps in tv_rois for p in ps]
    co_polys = [p for _, ps in co_rois for p in ps]
    preview = render_zoomed_mri_and_3d(t1_grid, tv_mask, co_mask, tv_polys, co_polys)

    result: dict[str, Any] = {
        "features": features,
        "tv_vol_cc": float(mesh_tv["vol_mesh_cc"]),
        "laterality": str(dir_feats["laterality"]),
        "planned_cochlea_mean_gy": planned_co_dmean,
        "has_rtdose": rtdose_path is not None,
        "roi_names": {
            "tumor": [rn for rn, _ in tv_rois],
            "cochlea": [rn for rn, _ in co_rois],
        },
        "preview": preview,
    }
    if include_point_cloud:
        from webapp.neural_models import extract_point_cloud_from_rtstruct

        result["point_cloud_mm"] = extract_point_cloud_from_rtstruct(rtss_path)
    if include_unet_cube:
        from webapp.neural_models import extract_unet_cube_from_rtstruct

        result["unet_cube"] = extract_unet_cube_from_rtstruct(rtss_path)
    return result


def _rtstruct_ref_info(rtss_path: Path) -> tuple[set[str], set[str]]:
    ds = pydicom.dcmread(str(rtss_path), stop_before_pixels=True)
    ref_series: set[str] = set()
    ref_fors: set[str] = set()
    for rf in getattr(ds, "ReferencedFrameOfReferenceSequence", []):
        for_uid = str(getattr(rf, "FrameOfReferenceUID", "")).strip()
        if for_uid:
            ref_fors.add(for_uid)
        for st in getattr(rf, "RTReferencedStudySequence", []):
            for sr in getattr(st, "RTReferencedSeriesSequence", []):
                suid = str(getattr(sr, "SeriesInstanceUID", "")).strip()
                if suid:
                    ref_series.add(suid)
    return ref_series, ref_fors


def extract_from_dicom_zip(
    zip_bytes: bytes,
    rx_gy: float,
    include_point_cloud: bool = False,
    include_unet_cube: bool = False,
) -> dict[str, Any]:
    """Safely inspect an uploaded DICOM ZIP and run live v2 geometry extraction."""
    t0 = time.perf_counter()
    if not zip_bytes:
        raise ValueError("Uploaded ZIP file is empty.")

    with tempfile.TemporaryDirectory(prefix="cochlear_zip_") as tmp:
        tmp_root = Path(tmp)
        extract_root = tmp_root / "raw"
        extract_root.mkdir()
        try:
            zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        except zipfile.BadZipFile as exc:
            raise ValueError("Uploaded file is not a valid ZIP archive.") from exc

        with zf:
            infos = [i for i in zf.infolist() if not i.is_dir()]
            if len(infos) > MAX_ZIP_FILES:
                raise ValueError(f"ZIP exceeds maximum allowed file count ({MAX_ZIP_FILES}).")
            total_bytes = 0
            extracted_files: list[Path] = []
            for info in infos:
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise ValueError("ZIP archive must not contain symbolic links.")
                raw_name = info.filename.replace("\\", "/")
                if raw_name.startswith("/") or ":" in raw_name.split("/")[0]:
                    raise ValueError(f"Unsafe path in ZIP archive: {info.filename}")
                parts = PurePosixPath(raw_name).parts
                if any(p == ".." for p in parts):
                    raise ValueError(f"Unsafe parent traversal in ZIP archive: {info.filename}")
                if not parts or parts[-1].startswith(".") or parts[-1].startswith("__MACOSX"):
                    continue
                if ".." in raw_name.split("/"):
                    raise ValueError(f"Unsafe path in ZIP archive: {info.filename}")
                total_bytes += info.file_size
                if total_bytes > MAX_UNCOMPRESSED_BYTES:
                    raise ValueError("ZIP uncompressed size exceeds 200 MB limit.")
                dest = extract_root.joinpath(*parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted_files.append(dest)

        mr_series: dict[str, list[tuple[Path, str]]] = {}
        rtstructs: list[tuple[Path, set[str], set[str]]] = []
        rtdoses: list[tuple[Path, str]] = []
        patient_label = "UPLOADED-DICOM"

        for fpath in sorted(extracted_files):
            if fpath.suffix.lower() in SKIP_EXTS:
                continue
            try:
                hdr = pydicom.dcmread(str(fpath), stop_before_pixels=True)
            except Exception:
                continue
            mod = str(getattr(hdr, "Modality", "")).strip().upper()
            if patient_label == "UPLOADED-DICOM":
                pid = str(getattr(hdr, "PatientID", "")).strip()
                if pid:
                    patient_label = pid
            if mod == "MR":
                suid = str(getattr(hdr, "SeriesInstanceUID", "")).strip()
                for_uid = str(getattr(hdr, "FrameOfReferenceUID", "")).strip()
                if suid:
                    mr_series.setdefault(suid, []).append((fpath, for_uid))
            elif mod == "RTSTRUCT":
                ref_s, ref_f = _rtstruct_ref_info(fpath)
                rtstructs.append((fpath, ref_s, ref_f))
            elif mod == "RTDOSE":
                for_uid = str(getattr(hdr, "FrameOfReferenceUID", "")).strip()
                rtdoses.append((fpath, for_uid))

        if len(rtdoses) > 1:
            raise ValueError("Multiple RTDOSE files found. Include only one dose file for the selected plan.")
        if not rtstructs:
            raise ValueError("ZIP archive does not contain an RTSTRUCT DICOM file.")
        if not mr_series:
            raise ValueError("ZIP archive must include MR DICOM slices alongside RTSTRUCT.")

        chosen_rtss: Path | None = None
        chosen_mr_uid: str | None = None
        chosen_for_uid: str = ""

        # Prefer an RTSTRUCT with both ROIs that links directly to an MR SeriesInstanceUID in the ZIP
        valid_candidates: list[tuple[int, Path, str, str]] = []
        for rtss_path, ref_s, ref_f in rtstructs:
            try:
                tv_rois, _ = extract_rtstruct_rois_grouped(rtss_path, is_tv_roi)
                co_rois, _ = extract_rtstruct_rois_grouped(rtss_path, is_cochlea_roi)
            except Exception:
                continue
            if not (tv_rois and co_rois):
                continue
            direct = [suid for suid in ref_s if suid in mr_series]
            if direct:
                valid_candidates.append((2, rtss_path, direct[0], mr_series[direct[0]][0][1]))
                continue
            for_matches = [
                suid
                for suid, items in mr_series.items()
                if items[0][1] and items[0][1] in ref_f
            ]
            if len(for_matches) == 1:
                valid_candidates.append((1, rtss_path, for_matches[0], mr_series[for_matches[0]][0][1]))
            elif len(mr_series) == 1 and not ref_s:
                only_uid = next(iter(mr_series))
                valid_candidates.append((0, rtss_path, only_uid, mr_series[only_uid][0][1]))

        if not valid_candidates:
            raise ValueError(
                "Could not match an RTSTRUCT (with tumor + cochlea ROIs) to an MR series in the ZIP."
            )
        valid_candidates.sort(key=lambda item: item[0], reverse=True)
        _, chosen_rtss, chosen_mr_uid, chosen_for_uid = valid_candidates[0]

        # Copy chosen MR series slices into one clean directory for build_mr_affine_pydicom
        mr_clean_dir = tmp_root / "mr_series"
        mr_clean_dir.mkdir()
        for i, (src_dcm, _) in enumerate(mr_series[chosen_mr_uid]):
            dst_dcm = mr_clean_dir / f"{i:04d}.dcm"
            try:
                os.link(src_dcm, dst_dcm)
            except OSError:
                shutil.copy2(src_dcm, dst_dcm)

        chosen_rtdose: Path | None = None
        if rtdoses:
            chosen_rtdose, dose_frame = rtdoses[0]
            if not chosen_for_uid or dose_frame != chosen_for_uid:
                raise ValueError("The RTDOSE and MR series must share a frame of reference.")

        extracted = extract_from_dicom_dir(
            mr_clean_dir,
            chosen_rtss,
            rx_gy,
            chosen_rtdose,
            include_point_cloud=include_point_cloud,
            include_unet_cube=include_unet_cube,
        )
        extracted["patient_id"] = patient_label
        extracted["mr_slice_count"] = len(mr_series[chosen_mr_uid])
        extracted["extract_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return extracted


def get_or_build_cohort_preview(
    patient_id: str,
    cache_dir: Path,
    idc_root: Path,
    modmap_csv: Path,
) -> dict[str, Any]:
    """Return cached zoomed MRI + 3D preview JSON, building once from local IDC if available."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{patient_id}.v3.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    if not (idc_root / patient_id).is_dir() or not modmap_csv.is_file():
        for fallback in (f"{patient_id}.v2.json", f"{patient_id}.json"):
            old_cache = cache_dir / fallback
            if old_cache.exists():
                return json.loads(old_cache.read_text(encoding="utf-8"))
        return {"available": False}

    modmap = load_modmap(modmap_csv)
    smap = discover_patient_series_strict(patient_id, idc_root, modmap)
    t1_dir, _ = smap["T1 image"]
    rtss_t1 = smap["T1 RTSTRUCT"][1][0]
    t1_grid = build_mr_affine_pydicom(t1_dir)
    tv_rois, _ = extract_rtstruct_rois_grouped(rtss_t1, is_tv_roi)
    co_rois, _ = extract_rtstruct_rois_grouped(rtss_t1, is_cochlea_roi)
    tv_mask = rasterize_rois_union_pydicom(tv_rois, t1_grid, combine_mode="xor")
    co_mask = rasterize_rois_union_pydicom(co_rois, t1_grid, combine_mode="xor")
    tv_polys = [p for _, ps in tv_rois for p in ps]
    co_polys = [p for _, ps in co_rois for p in ps]
    preview = render_zoomed_mri_and_3d(t1_grid, tv_mask, co_mask, tv_polys, co_polys)
    cache_file.write_text(json.dumps(preview), encoding="utf-8")
    return preview
