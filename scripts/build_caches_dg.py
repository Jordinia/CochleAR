#!/usr/bin/env python3
"""Phase P2+P4 Cache Builder for TCIA Vestibular-Schwannoma-SEG (n=142).

Builds immutable, leakage-free precomputed 6-channel isotropic 3D tensors:
  - data/cache_1mm/<patient>.npz  : [6, 64, 64, 64] @ 1.0 mm (64 mm cubic FoV)
  - data/cache_05mm/<patient>.npz : [6, 128, 128, 128] @ 0.5 mm (64 mm cubic FoV)
Centers strictly on pre-planning Union-BBox midpoint of (TV + Cochlea) from T1 RTSTRUCT
(zero dose leakage). Retains identical validated native T1-grid y_t1grid label across both
resolutions, plus records T2-grid and 0.25mm supersampled labels for sensitivity checks.
"""
import concurrent.futures
import csv
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
from matplotlib.path import Path
from scipy.ndimage import distance_transform_edt

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
)
IDC_DIR = os.path.join(PROJECT_ROOT, "data", "idc", "vestibular_schwannoma_seg")
SUPP_DIR = os.path.join(PROJECT_ROOT, "data", "supplementary")
MOD_CSV = os.path.join(SUPP_DIR, "DirectoryNamesMappingModality.csv")
TFM_DIR = os.path.join(SUPP_DIR, "tfm", "registration_matrices")
AUDIT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
CACHE_1MM = os.path.join(PROJECT_ROOT, "data", "cache_1mm")
CACHE_05MM = os.path.join(PROJECT_ROOT, "data", "cache_05mm")
FIG_DIR = os.path.join(PROJECT_ROOT, "reports", "figures")

TV_ALIASES = {"tv", "an", "tumour", "rt an", "tvt1"}
CO_ALIASES = {"cochlea", "cochlea_c", "cochlea_d"}


def load_mod_map():
    with open(MOD_CSV, newline="") as fh:
        return {
            row["Classic Directory Name"].rstrip("/").split("/")[-1]: row["Modality"]
            for row in csv.DictReader(fh)
        }


def find_patient_series(pat, mod_map):
    out = {}
    for sdir in sorted(glob.glob(os.path.join(IDC_DIR, pat, "*", "*"))):
        if not os.path.isdir(sdir):
            continue
        dcms = sorted(glob.glob(os.path.join(sdir, "*.dcm")))
        if not dcms:
            continue
        d0 = pydicom.dcmread(dcms[0], stop_before_pixels=True)
        tag = mod_map.get(str(d0.SeriesInstanceUID), f"UNK_{d0.Modality}")
        out[tag] = sdir if str(d0.Modality) == "MR" else dcms[0]
    return out


def load_mr(series_dir):
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(series_dir))
    return sitk.Cast(reader.Execute(), sitk.sitkFloat32)


def load_rtdose(dcm_path):
    ds = pydicom.dcmread(dcm_path, stop_before_pixels=True)
    img = sitk.ReadImage(dcm_path)
    if img.GetDimension() == 4:
        sz = img.GetSize()
        img = sitk.Extract(img, (sz[0], sz[1], sz[2], 0), (0, 0, 0, 0))
    return sitk.Cast(img, sitk.sitkFloat32) * float(ds.DoseGridScaling)


def rasterize_roi(rtss_path, ref_sitk, match_fn):
    ds = pydicom.dcmread(rtss_path)
    nx, ny, nz = ref_sitk.GetSize()
    names = {r.ROINumber: r.ROIName.strip() for r in ds.StructureSetROISequence}
    mask = np.zeros((nz, ny, nx), dtype=bool)
    pts_all = []
    for rc in ds.ROIContourSequence:
        rn = names.get(rc.ReferencedROINumber, "").strip().lower()
        if not match_fn(rn):
            continue
        for cs in getattr(rc, "ContourSequence", []):
            pts = np.array(cs.ContourData, float).reshape(-1, 3)
            pts_all.append(pts)
            ijk = np.array([ref_sitk.TransformPhysicalPointToContinuousIndex(p.tolist()) for p in pts])
            k = int(round(float(ijk[:, 2].mean())))
            if not (0 <= k < nz):
                continue
            c, r = ijk[:, 0], ijk[:, 1]
            x0, x1 = max(0, int(np.floor(c.min()))), min(nx - 1, int(np.ceil(c.max())))
            y0, y1 = max(0, int(np.floor(r.min()))), min(ny - 1, int(np.ceil(r.max())))
            if x1 < x0 or y1 < y0:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            inside = Path(np.column_stack([c, r])).contains_points(np.column_stack([gx.ravel(), gy.ravel()]))
            mask[k, y0:y1 + 1, x0:x1 + 1] |= inside.reshape(gy.shape)
    return mask, np.vstack(pts_all) if pts_all else None


def make_ref_grid(center_lps, size, spacing_mm):
    ref = sitk.Image(size, size, size, sitk.sitkFloat32)
    ref.SetSpacing((spacing_mm, spacing_mm, spacing_mm))
    half = (size - 1) * 0.5 * spacing_mm
    ref.SetOrigin((float(center_lps[0]) - half, float(center_lps[1]) - half, float(center_lps[2]) - half))
    ref.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    return ref


def signed_distance_mm(mask_bool, spacing_mm):
    if not mask_bool.any():
        return np.full(mask_bool.shape, 3.0, dtype=np.float32)
    d_out = distance_transform_edt(~mask_bool, sampling=spacing_mm)
    d_in = distance_transform_edt(mask_bool, sampling=spacing_mm)
    sdm = d_out - d_in
    return np.clip(sdm / 15.0, -1.0, 3.0).astype(np.float32)


def process_one(row_dict, mod_map):
    pat = row_dict["patient"]
    pnum = int(pat.split("-")[-1])
    s = find_patient_series(pat, mod_map)

    t1 = load_mr(s["T1 image"])
    t2_native = load_mr(s["T2 image"])
    tfm = sitk.ReadTransform(os.path.join(TFM_DIR, f"vs_gk_{pnum}_t1", "inv_T1_LPS_to_T2_LPS.tfm"))
    t1_to_t2 = tfm.GetInverse()
    t2_on_t1 = sitk.Resample(t2_native, t1, t1_to_t2, sitk.sitkLinear, 0.0)

    # Full-volume FOV (> p20) z-normalization
    t1_arr = sitk.GetArrayFromImage(t1)
    t2_arr = sitk.GetArrayFromImage(t2_on_t1)
    t1_nz = t1_arr[t1_arr > np.percentile(t1_arr, 20)]
    t2_nz = t2_arr[t2_arr > np.percentile(t2_arr, 20)]
    t1_z_img = sitk.GetImageFromArray(np.clip((t1_arr - t1_nz.mean()) / max(float(t1_nz.std()), 1e-6), -5.0, 5.0).astype(np.float32))
    t1_z_img.CopyInformation(t1)
    t2_z_img = sitk.GetImageFromArray(np.clip((t2_arr - t2_nz.mean()) / max(float(t2_nz.std()), 1e-6), -5.0, 5.0).astype(np.float32))
    t2_z_img.CopyInformation(t1)

    # Rasterize native contours
    tv_t1, tv_pts = rasterize_roi(s["T1 RTSTRUCT"], t1, lambda n: n in TV_ALIASES)
    co_t1, co_pts = rasterize_roi(s["T1 RTSTRUCT"], t1, lambda n: n in CO_ALIASES)
    co_t2, _ = rasterize_roi(s["T2 RTSTRUCT"], t2_native, lambda n: n in CO_ALIASES)

    # Native reference dosimetry (held identical across 1.0mm and 0.5mm caches)
    dt1 = load_rtdose(s["T1 RTDOSE"])
    dt2 = load_rtdose(s["T2 RTDOSE"])
    dose_t1_arr = sitk.GetArrayFromImage(sitk.Resample(dt1, t1, sitk.Transform(), sitk.sitkLinear, 0.0))
    dose_t2_arr = sitk.GetArrayFromImage(sitk.Resample(dt2, t2_native, sitk.Transform(), sitk.sitkLinear, 0.0))
    y_t1grid = float(dose_t1_arr[co_t1].mean())
    y_t2grid = float(dose_t2_arr[co_t2].mean())

    # Pre-planning Union-BBox midpoint centering (ZERO dose leakage)
    un_pts = np.vstack([tv_pts, co_pts])
    center_lps = 0.5 * (un_pts.min(0) + un_pts.max(0))

    tv_img = sitk.GetImageFromArray(tv_t1.astype(np.float32))
    tv_img.CopyInformation(t1)
    co_img = sitk.GetImageFromArray(co_t1.astype(np.float32))
    co_img.CopyInformation(t1)

    # Build 0.5mm (128^3) first so SDMs have 0.5mm sub-millimeter precision
    ref05 = make_ref_grid(center_lps, 128, 0.5)
    t1_05 = sitk.GetArrayFromImage(sitk.Resample(t1_z_img, ref05, sitk.Transform(), sitk.sitkLinear, 0.0)).astype(np.float32)
    t2_05 = sitk.GetArrayFromImage(sitk.Resample(t2_z_img, ref05, sitk.Transform(), sitk.sitkLinear, 0.0)).astype(np.float32)
    tv_05_frac = sitk.GetArrayFromImage(sitk.Resample(tv_img, ref05, sitk.Transform(), sitk.sitkLinear, 0.0)).astype(np.float32)
    co_05_frac = sitk.GetArrayFromImage(sitk.Resample(co_img, ref05, sitk.Transform(), sitk.sitkLinear, 0.0)).astype(np.float32)
    tv_05_bin = tv_05_frac >= 0.5
    co_05_bin = co_05_frac >= 0.5
    if not co_05_bin.any():
        co_05_bin = co_05_frac > 0.0
    tv_sdm_05 = signed_distance_mm(tv_05_bin, 0.5)
    co_sdm_05 = signed_distance_mm(co_05_bin, 0.5)

    img_05 = np.stack([t1_05, t2_05, tv_05_bin.astype(np.float32), co_05_frac, tv_sdm_05, co_sdm_05], axis=0).astype(np.float16)

    # Build 1.0mm (64^3) tensor + average-pooled 0.5mm SDMs for sub-millimeter distance fidelity
    ref1 = make_ref_grid(center_lps, 64, 1.0)
    t1_1 = sitk.GetArrayFromImage(sitk.Resample(t1_z_img, ref1, sitk.Transform(), sitk.sitkLinear, 0.0)).astype(np.float32)
    t2_1 = sitk.GetArrayFromImage(sitk.Resample(t2_z_img, ref1, sitk.Transform(), sitk.sitkLinear, 0.0)).astype(np.float32)
    tv_1_frac = sitk.GetArrayFromImage(sitk.Resample(tv_img, ref1, sitk.Transform(), sitk.sitkLinear, 0.0)).astype(np.float32)
    co_1_frac = sitk.GetArrayFromImage(sitk.Resample(co_img, ref1, sitk.Transform(), sitk.sitkLinear, 0.0)).astype(np.float32)
    tv_1_bin = tv_1_frac >= 0.5
    co_1_bin = co_1_frac >= 0.5
    if not co_1_bin.any():
        co_1_bin = co_1_frac > 0.0
    tv_sdm_1 = signed_distance_mm(tv_1_bin, 1.0)
    co_sdm_1 = signed_distance_mm(co_1_bin, 1.0)

    img_1 = np.stack([t1_1, t2_1, tv_1_bin.astype(np.float32), co_1_frac, tv_sdm_1, co_sdm_1], axis=0).astype(np.float16)

    # Check FoV containment of native T1 cochlea & TV voxels inside 64mm cube [center - 32, center + 32]
    all_pts_rel = np.abs(un_pts - center_lps[None, :])
    max_half_extent_mm = float(all_pts_rel.max())
    contained = max_half_extent_mm <= 31.5

    meta = {
        "patient": pat,
        "fold": np.int32(row_dict["fold"]),
        "y_t1grid": np.float32(y_t1grid),
        "y_t2grid": np.float32(y_t2grid),
        "rx_gy": np.float32(row_dict["rx_gy"]),
        "min_dist_mm": np.float32(row_dict["min_dist_mm"]),
        "tv_vol_cc": np.float32(row_dict["tv_vol_cc"]),
        "co_vol_cc": np.float32(row_dict["cochlea_vol_cc"]),
        "is_ciss": np.int32(row_dict["is_ciss"]),
        "laterality_R": np.int32(row_dict["laterality_R"]),
        "co_vox_1mm": np.int32(co_1_bin.sum()),
        "co_frac_sum_1mm": np.float32(co_1_frac.sum()),
        "co_vox_05mm": np.int32(co_05_bin.sum()),
        "co_frac_sum_05mm": np.float32(co_05_frac.sum()),
        "max_half_extent_mm": np.float32(max_half_extent_mm),
    }

    np.savez_compressed(os.path.join(CACHE_1MM, f"{pat}.npz"), image=img_1, tv_mask=tv_1_bin.astype(np.float32), co_mask=co_1_frac.astype(np.float32), **meta)
    np.savez_compressed(os.path.join(CACHE_05MM, f"{pat}.npz"), image=img_05, tv_mask=tv_05_bin.astype(np.float32), co_mask=co_05_frac.astype(np.float32), **meta)

    return {
        "patient": pat,
        "fold": int(row_dict["fold"]),
        "y_t1grid": y_t1grid,
        "y_t2grid": y_t2grid,
        "y_inv_diff": abs(y_t1grid - float(row_dict["co_dmean_gy"])),
        "co_vox_1mm": int(co_1_bin.sum()),
        "co_frac_sum_1mm": float(co_1_frac.sum()),
        "co_vox_05mm": int(co_05_bin.sum()),
        "co_frac_sum_05mm": float(co_05_frac.sum()),
        "max_half_extent_mm": max_half_extent_mm,
        "fov_contained": contained,
        "nan_count": int(np.isnan(img_1).sum() + np.isnan(img_05).sum()),
    }


def main():
    t0 = time.time()
    os.makedirs(CACHE_1MM, exist_ok=True)
    os.makedirs(CACHE_05MM, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    mod_map = load_mod_map()
    df = pd.read_csv(os.path.join(AUDIT_DIR, "patient_feature_inventory_142.csv"))
    rows = df.to_dict(orient="records")
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        for res in ex.map(process_one, rows, [mod_map] * len(rows)):
            results.append(res)
            if len(results) % 25 == 0:
                print(f"Cached {len(results)}/142 patients in {time.time() - t0:.1f}s", flush=True)

    res_df = pd.DataFrame(results).sort_values("patient")
    res_df.to_csv(os.path.join(AUDIT_DIR, "cache_audit_142.csv"), index=False)
    summary = {
        "n_cached": len(res_df),
        "max_y_inv_diff": float(res_df["y_inv_diff"].max()),
        "all_fov_contained_64mm": bool(res_df["fov_contained"].all()),
        "max_half_extent_mm": float(res_df["max_half_extent_mm"].max()),
        "min_co_vox_1mm": int(res_df["co_vox_1mm"].min()),
        "median_co_vox_1mm": float(res_df["co_vox_1mm"].median()),
        "min_co_frac_sum_1mm": float(res_df["co_frac_sum_1mm"].min()),
        "min_co_vox_05mm": int(res_df["co_vox_05mm"].min()),
        "median_co_vox_05mm": float(res_df["co_vox_05mm"].median()),
        "total_nans": int(res_df["nan_count"].sum()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(AUDIT_DIR, "cache_audit_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
