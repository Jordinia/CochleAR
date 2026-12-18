#!/usr/bin/env python3
"""Independent DICOM audit, target resampling audit, and patient-level geometric/OVH
feature extraction for TCIA Vestibular-Schwannoma-SEG (n=242 -> n=142 clean cohort).

Writes:
  - data/audit/cohort_ledger_242.csv
  - data/audit/patient_feature_inventory_142.csv
  - data/audit/target_resampling_audit_142.csv
  - data/audit/audit_summary_20261215.json
"""
import csv
import json
import glob
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
from matplotlib.path import Path
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, mannwhitneyu, fisher_exact
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = "/home/jordinia/Documents/Projects/aiim-gamma-knife-research"
IDC_DIR = os.path.join(PROJECT_ROOT, "data", "idc", "vestibular_schwannoma_seg")
SUPP_DIR = os.path.join(PROJECT_ROOT, "data", "supplementary")
MOD_CSV = os.path.join(SUPP_DIR, "DirectoryNamesMappingModality.csv")
TFM_DIR = os.path.join(SUPP_DIR, "tfm", "registration_matrices")
CONTOURS_JSON_DIR = os.path.join(SUPP_DIR, "contours_json", "contours")
OUT_DIR = os.path.join(PROJECT_ROOT, "data", "audit")
os.makedirs(OUT_DIR, exist_ok=True)

VS_TUMOR_ALIASES = {"tv", "an", "tumour", "rt an", "tvt1"}
COCHLEA_ALIASES = {"cochlea", "cochlea_c", "cochlea_d"}


def load_mod_map():
    mod_by_uid = {}
    with open(MOD_CSV, newline="") as fh:
        for row in csv.DictReader(fh):
            uid = row["Classic Directory Name"].rstrip("/").split("/")[-1]
            mod_by_uid[uid] = row["Modality"]
    return mod_by_uid


def discover_patients(mod_by_uid):
    pat_dirs = sorted(glob.glob(os.path.join(IDC_DIR, "VS-SEG-*")))
    pat_series = {}
    for pdir in pat_dirs:
        pat = os.path.basename(pdir)
        pat_series[pat] = {}
        for sdir in sorted(glob.glob(os.path.join(pdir, "*", "*"))):
            if not os.path.isdir(sdir):
                continue
            dcms = sorted(glob.glob(os.path.join(sdir, "*.dcm")))
            if not dcms:
                continue
            d0 = pydicom.dcmread(dcms[0], stop_before_pixels=True)
            mod = str(getattr(d0, "Modality", "UNK"))
            uid = str(getattr(d0, "SeriesInstanceUID", ""))
            tag = mod_by_uid.get(uid, f"UNMAPPED_{mod}")
            pat_series[pat][tag] = dcms if mod == "MR" else dcms[0]
            if mod == "MR":
                pat_series[pat][f"{tag}_dir"] = sdir
    return sorted(pat_series.keys()), pat_series


def load_mr_sitk(series_dir):
    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(series_dir)
    reader.SetFileNames(files)
    return sitk.Cast(reader.Execute(), sitk.sitkFloat32)


def load_rtdose_sitk(rtdose_dcm):
    ds = pydicom.dcmread(rtdose_dcm, stop_before_pixels=True)
    scale = float(ds.DoseGridScaling)
    img = sitk.ReadImage(rtdose_dcm)
    if img.GetDimension() == 4:
        sz = img.GetSize()
        img = sitk.Extract(img, (sz[0], sz[1], sz[2], 0), (0, 0, 0, 0))
    return sitk.Cast(img, sitk.sitkFloat32) * scale


def load_t2_registered_to_t1(t2_dir, t1_sitk, pat_num):
    t2_sitk = load_mr_sitk(t2_dir)
    tfm_path = os.path.join(TFM_DIR, f"vs_gk_{pat_num}_t1", "inv_T1_LPS_to_T2_LPS.tfm")
    tfm = sitk.ReadTransform(tfm_path)
    t1_to_t2 = tfm.GetInverse()
    return sitk.Resample(t2_sitk, t1_sitk, t1_to_t2, sitk.sitkLinear, 0.0)


def densify_polygon_2d_pts(pts, step_mm=0.25):
    """Interpolate closed 3D planar contour perimeter densely for accurate surface distance."""
    if len(pts) < 2:
        return pts
    closed = np.vstack([pts, pts[0:1]])
    out = []
    for a, b in zip(closed[:-1], closed[1:]):
        dist = float(np.linalg.norm(b - a))
        n = max(1, int(np.ceil(dist / step_mm)))
        t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
        out.append(a[None, :] * (1.0 - t) + b[None, :] * t)
    return np.vstack(out)


def rasterize_rtstruct_on_sitk(rtss_dcm, ref_sitk, match_fn, return_dense=False):
    ds = pydicom.dcmread(rtss_dcm)
    nx, ny, nz = ref_sitk.GetSize()
    names = {r.ROINumber: r.ROIName.strip() for r in ds.StructureSetROISequence}
    mask = np.zeros((nz, ny, nx), dtype=bool)
    all_pts = []
    dense_pts = []
    matched_names = []
    for rc in ds.ROIContourSequence:
        rn_orig = names.get(rc.ReferencedROINumber, "").strip()
        rn = rn_orig.lower()
        if not match_fn(rn):
            continue
        matched_names.append(rn_orig)
        for cs in getattr(rc, "ContourSequence", []):
            pts = np.array(cs.ContourData, float).reshape(-1, 3)
            all_pts.append(pts)
            if return_dense:
                dense_pts.append(densify_polygon_2d_pts(pts, step_mm=0.25))
            ijk = np.array([ref_sitk.TransformPhysicalPointToContinuousIndex(p.tolist()) for p in pts])
            k = int(round(float(ijk[:, 2].mean())))
            if not (0 <= k < nz):
                continue
            col, row = ijk[:, 0], ijk[:, 1]
            x0, x1 = max(0, int(np.floor(col.min()))), min(nx - 1, int(np.ceil(col.max())))
            y0, y1 = max(0, int(np.floor(row.min()))), min(ny - 1, int(np.ceil(row.max())))
            if x1 < x0 or y1 < y0:
                continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            inside = Path(np.column_stack([col, row])).contains_points(np.column_stack([gx.ravel(), gy.ravel()]))
            mask[k, y0:y1 + 1, x0:x1 + 1] |= inside.reshape(gy.shape)
    pts_out = np.vstack(all_pts) if all_pts else None
    if return_dense:
        d_out = np.vstack(dense_pts) if dense_pts else None
        return mask, pts_out, d_out, sorted(set(matched_names))
    return mask, pts_out


def resample_mask_to_iso_crop(mask_zyx, src_sitk, center_lps, size=96, spacing_mm=1.0, linear_thresh=False):
    """Resample binary mask from src_sitk onto a tumor-centered isotropic cubic grid."""
    m_img = sitk.GetImageFromArray(mask_zyx.astype(np.float32 if linear_thresh else np.uint8))
    m_img.CopyInformation(src_sitk)
    ref = sitk.Image(size, size, size, sitk.sitkFloat32 if linear_thresh else sitk.sitkUInt8)
    ref.SetSpacing((spacing_mm, spacing_mm, spacing_mm))
    half = (size - 1) * 0.5 * spacing_mm
    ref.SetOrigin((float(center_lps[0]) - half, float(center_lps[1]) - half, float(center_lps[2]) - half))
    ref.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    interp = sitk.sitkLinear if linear_thresh else sitk.sitkNearestNeighbor
    out = sitk.GetArrayFromImage(sitk.Resample(m_img, ref, sitk.Transform(), interp, 0.0))
    return (out >= 0.5) if linear_thresh else (out > 0), ref


def make_centered_ref(center_lps, size=96, spacing_mm=1.0):
    ref = sitk.Image(size, size, size, sitk.sitkFloat32)
    ref.SetSpacing((spacing_mm, spacing_mm, spacing_mm))
    half = (size - 1) * 0.5 * spacing_mm
    ref.SetOrigin((float(center_lps[0]) - half, float(center_lps[1]) - half, float(center_lps[2]) - half))
    ref.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    return ref


def main():
    t0 = time.time()
    mod_by_uid = load_mod_map()
    pat_ids, pat_series = discover_patients(mod_by_uid)
    print(f"Discovered {len(pat_ids)} patients.")

    # Phase 1: Full 242-patient ledger
    ledger_rows = []
    for pat in pat_ids:
        s = pat_series[pat]
        d1 = pydicom.dcmread(s["T1 image"][0], stop_before_pixels=True)
        d2 = pydicom.dcmread(s["T2 image"][0], stop_before_pixels=True)
        dr1 = pydicom.dcmread(s["T1 RTSTRUCT"])
        dp1 = pydicom.dcmread(s["T1 RTPLAN"], stop_before_pixels=True)
        dd1 = pydicom.dcmread(s["T1 RTDOSE"])
        dd2 = pydicom.dcmread(s["T2 RTDOSE"])

        names1 = [r.ROIName.strip() for r in dr1.StructureSetROISequence]
        lows = [n.lower() for n in names1]
        has_vs_tv = any(n in VS_TUMOR_ALIASES for n in lows)
        has_cochlea = any(n in COCHLEA_ALIASES for n in lows)
        has_modiolus = any(n == "modiolus" for n in lows)
        has_men = any(n == "men" for n in lows)
        has_brainstem = any(n == "brainstem" for n in lows)

        t1_dmax = float(dd1.pixel_array.max() * float(dd1.DoseGridScaling))
        t2_dmax = float(dd2.pixel_array.max() * float(dd2.DoseGridScaling))
        dose_pair_gap = abs(t1_dmax - t2_dmax)

        drefs = getattr(dp1, "DoseReferenceSequence", [])
        rx_gy = float(drefs[0].TargetPrescriptionDose) if drefs and hasattr(drefs[0], "TargetPrescriptionDose") else np.nan
        n_shots = len(getattr(dp1, "BeamSequence", []))
        fseq = getattr(dp1, "FractionGroupSequence", [])
        total_bot_min = sum(float(getattr(rb, "BeamMeterset", 0.0)) for rb in getattr(fseq[0], "ReferencedBeamSequence", [])) if fseq else np.nan

        drs = [float(b.ControlPointSequence[0].DoseRateSet) for b in getattr(dp1, "BeamSequence", []) if getattr(b, "ControlPointSequence", []) and hasattr(b.ControlPointSequence[0], "DoseRateSet")]
        dose_rate_max = max(drs) if drs else np.nan

        tv_cc = piv_cc = inter_cc = gp_cov = gp_pci = gp_gi = gp_idl = np.nan
        if drefs:
            try:
                dr0 = drefs[0]
                tv_cc = float(dr0[(0x0009, 0x1021)].value.decode().strip())
                piv_cc = float(dr0[(0x0009, 0x1022)].value.decode().strip())
                inter_cc = float(dr0[(0x0009, 0x1023)].value.decode().strip())
                gp_pci = float(dr0[(0x0009, 0x1024)].value.decode().strip())
                gp_gi = float(dr0[(0x0009, 0x1025)].value.decode().strip())
                gp_idl = float(dr0[(0x0009, 0x1027)].value.decode().strip())
                if tv_cc > 0:
                    gp_cov = 100.0 * inter_cc / tv_cc
            except Exception:
                pass

        t2_desc = str(getattr(d2, "SeriesDescription", ""))
        t2_seq = str(getattr(d2, "SequenceName", ""))
        t2_family = "CISS" if ("ci3d" in t2_seq.lower() or "ciss" in t2_desc.lower()) else "TSE"
        field_T = float(getattr(d1, "MagneticFieldStrength", np.nan))
        t1_slice_mm = float(getattr(d1, "SliceThickness", np.nan))
        study_date = str(getattr(d1, "StudyDate", ""))
        study_year = int(study_date[:4]) if len(study_date) >= 4 else np.nan
        age_str = str(getattr(d1, "PatientAge", ""))
        age_yr = float(age_str[:-1]) if age_str.endswith("Y") else np.nan
        sex = str(getattr(d1, "PatientSex", ""))
        contrast = str(getattr(d1, "ContrastBolusAgent", "NONE"))

        excl_reasons = []
        if not has_cochlea and not has_modiolus:
            excl_reasons.append("no_cochlea_annotation")
        elif not has_cochlea and has_modiolus:
            excl_reasons.append("modiolus_only")
        if not has_vs_tv:
            excl_reasons.append("meningioma_only_no_vs_tv" if has_men else "no_vs_tumor_roi")
        if dose_pair_gap > 5.0:
            excl_reasons.append("t1_t2_rtdose_mismatch")
        if rx_gy >= 50.0:
            excl_reasons.append("rx_100_percent_scale_outlier")

        in_clean_142 = len(excl_reasons) == 0
        ledger_rows.append({
            "patient": pat,
            "in_clean_142": in_clean_142,
            "exclusion_reason": ";".join(excl_reasons) if excl_reasons else "included",
            "roi_names": ";".join(names1),
            "has_vs_tv": has_vs_tv,
            "has_cochlea": has_cochlea,
            "has_modiolus": has_modiolus,
            "has_men": has_men,
            "has_brainstem": has_brainstem,
            "rx_gy": rx_gy,
            "t1_dmax_gy": round(t1_dmax, 4),
            "t2_dmax_gy": round(t2_dmax, 4),
            "dose_pair_gap_gy": round(dose_pair_gap, 4),
            "t2_family": t2_family,
            "field_T": field_T,
            "t1_slice_mm": t1_slice_mm,
            "contrast_agent": contrast,
            "study_year": study_year,
            "age_yr": age_yr,
            "sex": sex,
            "n_shots": n_shots,
            "total_bot_min": round(total_bot_min, 3),
            "dose_rate_max": round(dose_rate_max, 4),
            "gp_tv_cc": tv_cc,
            "gp_cov_pct": round(gp_cov, 3) if not np.isnan(gp_cov) else np.nan,
            "gp_pci": gp_pci,
            "gp_gi": gp_gi,
            "gp_idl_pct": gp_idl,
        })

    df_ledger = pd.DataFrame(ledger_rows)
    df_ledger.to_csv(os.path.join(OUT_DIR, "cohort_ledger_242.csv"), index=False)
    print(f"Clean 142 count: {df_ledger['in_clean_142'].sum()} / {len(df_ledger)}")
    print("Exclusion breakdown:\n", df_ledger.loc[~df_ledger["in_clean_142"], ["patient", "exclusion_reason"]].groupby("exclusion_reason")["patient"].count())

    # Phase 2: Detailed Target Audit & Feature Extraction on clean 142
    clean_df = df_ledger[df_ledger["in_clean_142"]].copy().reset_index(drop=True)
    feat_rows = []
    target_rows = []
    laterality_mismatches = 0
    vs236_info = {}

    for idx_i, row in clean_df.iterrows():
        pat = row["patient"]
        pat_num = int(pat.split("-")[-1])
        s = pat_series[pat]

        t1_sitk = load_mr_sitk(s["T1 image_dir"])
        t2_reg_sitk = load_t2_registered_to_t1(s["T2 image_dir"], t1_sitk, pat_num)
        t2_native_sitk = load_mr_sitk(s["T2 image_dir"])

        dose_t1_sitk = load_rtdose_sitk(s["T1 RTDOSE"])
        dose_t2_sitk = load_rtdose_sitk(s["T2 RTDOSE"])

        dose_on_t1 = sitk.GetArrayFromImage(sitk.Resample(dose_t1_sitk, t1_sitk, sitk.Transform(), sitk.sitkLinear, 0.0))
        dose_on_t2 = sitk.GetArrayFromImage(sitk.Resample(dose_t2_sitk, t2_native_sitk, sitk.Transform(), sitk.sitkLinear, 0.0))
        dose_native_arr = sitk.GetArrayFromImage(dose_t1_sitk)

        tv_t1_m, tv_pts, tv_dense_pts, tv_matched = rasterize_rtstruct_on_sitk(
            s["T1 RTSTRUCT"], t1_sitk, lambda n: n in VS_TUMOR_ALIASES, return_dense=True
        )
        co_t1_m, co_pts, co_dense_pts, co_matched = rasterize_rtstruct_on_sitk(
            s["T1 RTSTRUCT"], t1_sitk, lambda n: n in COCHLEA_ALIASES, return_dense=True
        )

        # Native T2 cochlea rasterization (where clinicians originally drew cochlea!)
        co_t2_m, _ = rasterize_rtstruct_on_sitk(s["T2 RTSTRUCT"], t2_native_sitk, lambda n: n in COCHLEA_ALIASES)

        # Direct rasterization onto 1mm RTDOSE grid (checking planar slice snapping artifact!)
        co_dgrid_m, _ = rasterize_rtstruct_on_sitk(s["T1 RTSTRUCT"], dose_t1_sitk, lambda n: n in COCHLEA_ALIASES)

        # Physical LPS coordinates of TV & Cochlea centroids on T1 grid
        tv_idx = np.argwhere(tv_t1_m)
        co_idx = np.argwhere(co_t1_m)
        c_tv_ijk = tv_idx.mean(0)[::-1]
        c_co_ijk = co_idx.mean(0)[::-1]
        c_tv_lps = np.array(t1_sitk.TransformContinuousIndexToPhysicalPoint(c_tv_ijk.tolist()), float)
        c_co_lps = np.array(t1_sitk.TransformContinuousIndexToPhysicalPoint(c_co_ijk.tolist()), float)

        # Native alignment check (both T1 and T2 dose_on_t1)
        hot_m = dose_on_t1 >= 0.6 * dose_on_t1.max()
        c_hot_ijk = np.argwhere(hot_m).mean(0)[::-1]
        c_hot_lps = np.array(t1_sitk.TransformContinuousIndexToPhysicalPoint(c_hot_ijk.tolist()), float)
        hot_to_tv_mm = float(np.linalg.norm(c_tv_lps - c_hot_lps))

        # Check VS-SEG-236 duplicate cochlea labels specifically
        if pat == "VS-SEG-236":
            c_c_m, c_c_pts = rasterize_rtstruct_on_sitk(s["T1 RTSTRUCT"], t1_sitk, lambda n: n == "cochlea_c")
            c_d_m, c_d_pts = rasterize_rtstruct_on_sitk(s["T1 RTSTRUCT"], t1_sitk, lambda n: n == "cochlea_d")
            vs236_info = {
                "c_vox": int(c_c_m.sum()), "d_vox": int(c_d_m.sum()),
                "union_vox": int((c_c_m | c_d_m).sum()),
                "c_dmean": float(dose_on_t1[c_c_m].mean()),
                "d_dmean": float(dose_on_t1[c_d_m].mean()),
                "union_dmean": float(dose_on_t1[c_c_m | c_d_m].mean()),
                "centroid_dist_mm": float(np.linalg.norm(c_c_pts.mean(0) - c_d_pts.mean(0))),
                "min_dist_mm": float(cKDTree(c_c_pts).query(c_d_pts, k=1)[0].min()),
            }

        # Resampled 96^3 1.0mm crop targets
        crop_ref = make_centered_ref(c_tv_lps, size=96, spacing_mm=1.0)
        dose_crop96 = sitk.GetArrayFromImage(sitk.Resample(dose_t1_sitk, crop_ref, sitk.Transform(), sitk.sitkLinear, 0.0))
        co_crop96_nn, _ = resample_mask_to_iso_crop(co_t1_m, t1_sitk, c_tv_lps, size=96, spacing_mm=1.0, linear_thresh=False)
        co_crop96_lin, _ = resample_mask_to_iso_crop(co_t1_m, t1_sitk, c_tv_lps, size=96, spacing_mm=1.0, linear_thresh=True)

        # Sub-voxel 0.25 x 0.25 x 0.5 mm local supersampled T1 check inside cochlea bbox
        sp_t1 = t1_sitk.GetSpacing()
        co_img_f = sitk.GetImageFromArray(co_t1_m.astype(np.float32))
        co_img_f.CopyInformation(t1_sitk)
        sub_ref = sitk.Image(64, 64, 32, sitk.sitkFloat32)
        sub_ref.SetSpacing((0.25, 0.25, 0.5))
        sub_ref.SetOrigin((float(c_co_lps[0]) - 8.0, float(c_co_lps[1]) - 8.0, float(c_co_lps[2]) - 8.0))
        sub_ref.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        co_sub_m = sitk.GetArrayFromImage(sitk.Resample(co_img_f, sub_ref, sitk.Transform(), sitk.sitkLinear, 0.0)) >= 0.5
        dose_sub = sitk.GetArrayFromImage(sitk.Resample(dose_t1_sitk, sub_ref, sitk.Transform(), sitk.sitkLinear, 0.0))

        y_t1grid = float(dose_on_t1[co_t1_m].mean())
        y_t2grid = float(dose_on_t2[co_t2_m].mean()) if co_t2_m.any() else np.nan
        y_native_direct = float(dose_native_arr[co_dgrid_m].mean()) if co_dgrid_m.any() else np.nan
        y_crop96_nn = float(dose_crop96[co_crop96_nn].mean()) if co_crop96_nn.any() else np.nan
        y_crop96_lin = float(dose_crop96[co_crop96_lin].mean()) if co_crop96_lin.any() else np.nan
        y_sub_025 = float(dose_sub[co_sub_m].mean()) if co_sub_m.any() else np.nan

        sp_t2 = t2_native_sitk.GetSpacing()
        target_rows.append({
            "patient": pat,
            "co_vox_t1": int(co_t1_m.sum()),
            "co_vox_t2": int(co_t2_m.sum()),
            "co_vox_native1mm_direct": int(co_dgrid_m.sum()),
            "co_vox_crop96_nn": int(co_crop96_nn.sum()),
            "co_vox_crop96_lin": int(co_crop96_lin.sum()),
            "co_vol_t1_cc": float(co_t1_m.sum() * np.prod(sp_t1) / 1000.0),
            "co_vol_t2_cc": float(co_t2_m.sum() * np.prod(sp_t2) / 1000.0),
            "co_vol_crop96_nn_cc": float(co_crop96_nn.sum() / 1000.0),
            "y_t1grid": y_t1grid,
            "y_t2grid": y_t2grid,
            "y_native1mm_direct": y_native_direct,
            "y_crop96_nn": y_crop96_nn,
            "y_crop96_lin": y_crop96_lin,
            "y_sub_025mm": y_sub_025,
            "diff_t2_minus_t1": y_t2grid - y_t1grid,
            "diff_native_minus_t1": y_native_direct - y_t1grid,
            "diff_crop96nn_minus_t1": y_crop96_nn - y_t1grid,
            "diff_crop96lin_minus_t1": y_crop96_lin - y_t1grid,
            "diff_sub_minus_t1": y_sub_025 - y_t1grid,
        })

        # Physical coordinates of all TV and Cochlea voxels on T1 grid
        tv_vox_lps = np.array([t1_sitk.TransformIndexToPhysicalPoint((int(c), int(r), int(k))) for k, r, c in tv_idx], float)
        co_vox_lps = np.array([t1_sitk.TransformIndexToPhysicalPoint((int(c), int(r), int(k))) for k, r, c in co_idx], float)

        # Laterality consistency: DICOM LPS X > 0 = Left, X < 0 = Right
        tv_lat = "Left" if c_tv_lps[0] > 0 else "Right"
        co_lat = "Left" if c_co_lps[0] > 0 else "Right"
        if tv_lat != co_lat:
            laterality_mismatches += 1

        # Exact physical distances using dense contour surface points (and voxel min dist)
        min_dist_poly_mm = float(cKDTree(tv_pts).query(co_pts, k=1)[0].min())
        min_dist_dense_mm = float(cKDTree(tv_dense_pts).query(co_dense_pts, k=1)[0].min())
        centroid_dist_mm = float(np.linalg.norm(c_co_lps - c_tv_lps))
        # Distance from each cochlea voxel to dense tumor contour surface
        d_coch_vox_to_tv = cKDTree(tv_dense_pts).query(co_vox_lps, k=1)[0]
        # Inverse OVH: tumor voxels within 5 mm of dense cochlea contour
        d_tv_vox_to_coch = cKDTree(co_dense_pts).query(tv_vox_lps, k=1)[0]

        # Basic geometry & shape descriptors of TV
        vox_mm3_t1 = float(np.prod(sp_t1))
        tv_vol_cc = float(len(tv_idx) * vox_mm3_t1 / 1000.0)
        co_vol_cc = float(len(co_idx) * vox_mm3_t1 / 1000.0)
        equiv_diam_mm = float((6.0 * (tv_vol_cc * 1000.0) / np.pi) ** (1.0 / 3.0))

        # Surface area of TV using 6-neighbor physical face areas on T1 grid
        dx, dy, dz = sp_t1
        padded = np.pad(tv_t1_m, 1, mode="constant", constant_values=False)
        faces_z = int(np.abs(np.diff(padded.astype(np.int8), axis=0)).sum())
        faces_y = int(np.abs(np.diff(padded.astype(np.int8), axis=1)).sum())
        faces_x = int(np.abs(np.diff(padded.astype(np.int8), axis=2)).sum())
        # Note: voxel-face area sums over-estimate curved surfaces slightly (~1.1-1.3x) vs Marching Cubes,
        # so let's also compute Crofton / Marching Cubes or note definition clearly! Let's use skimage/marching_cubes if available, else face-area/Crofton.
        tv_surf_face_mm2 = float(faces_z * (dx * dy) + faces_y * (dx * dz) + faces_x * (dy * dz))
        # Crofton-adjusted ~2/3 approx or keep exact marching_cubes? Let's check skimage below; use exact face area & sphericity
        # Actually, scipy/skimage check: let's compute exact 3D PCA shape descriptors from tv_vox_lps
        tv_centered = tv_vox_lps - tv_vox_lps.mean(0)
        cov = np.cov(tv_centered.T) if len(tv_centered) > 3 else np.eye(3)
        evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-9))[::-1]  # lam1 >= lam2 >= lam3
        tv_elongation = float(np.sqrt(evals[1] / evals[0]))
        tv_flatness = float(np.sqrt(evals[2] / evals[0]))
        tv_bbox = tv_pts.max(0) - tv_pts.min(0)
        tv_max_diam_mm = float(np.linalg.norm(tv_bbox))

        # Directional geometry (laterality-standardized LPS: sign_x makes +X ALWAYS lateral toward cochlea)
        sign_x = 1.0 if tv_lat == "Left" else -1.0
        rel_vec = c_co_lps - c_tv_lps
        rel_ml_mm = float(rel_vec[0] * sign_x)     # + = cochlea is lateral to TV centroid
        rel_ap_mm = float(rel_vec[1])              # + = cochlea is posterior to TV centroid
        rel_si_mm = float(rel_vec[2])              # + = cochlea is superior to TV centroid
        u_dir = rel_vec / max(centroid_dist_mm, 1e-6)
        proj_tv = tv_centered @ u_dir
        tv_extent_toward_coch_mm = float(proj_tv.max())
        tv_proj_span_mm = float(proj_tv.max() - proj_tv.min())
        tv_lateral_lobe_frac = float(((tv_centered[:, 0] * sign_x) > 0).mean())

        # OVH & DTH features
        ovh_vals = {f"ovh_{r}mm": float((d_coch_vox_to_tv <= r).mean()) for r in (1, 2, 3, 4, 5, 7, 10)}
        ovh_auc_10mm = float(np.mean(1.0 - np.clip(d_coch_vox_to_tv, 0.0, 10.0) / 10.0))

        # MRI intensity summary (FOV / nonzero z-score normalization within head)
        t1_arr = sitk.GetArrayFromImage(t1_sitk)
        t2_arr = sitk.GetArrayFromImage(t2_reg_sitk)
        t1_nz = t1_arr[t1_arr > np.percentile(t1_arr, 20)]
        t2_nz = t2_arr[t2_arr > np.percentile(t2_arr, 20)]
        t1_mu, t1_sd = float(t1_nz.mean()), max(float(t1_nz.std()), 1e-6)
        t2_mu, t2_sd = float(t2_nz.mean()), max(float(t2_nz.std()), 1e-6)
        t1_z = (t1_arr - t1_mu) / t1_sd
        t2_z = (t2_arr - t2_mu) / t2_sd

        # Eval-only target dosimetry
        td = dose_on_t1[tv_t1_m]
        cd = dose_on_t1[co_t1_m]
        rx = float(row["rx_gy"])

        feat_rows.append({
            "patient": pat,
            "rx_gy": rx,
            "co_dmean_gy": y_t1grid,
            "co_dmax_gy": float(cd.max()),
            "co_dmin_gy": float(cd.min()),
            "co_v4gy_pct": float((cd >= 4.0).mean() * 100.0),
            "exceed_4gy": int(y_t1grid > 4.0),
            "co_dmean_norm_rx": float(y_t1grid / rx),
            "hot_to_tv_mm": round(hot_to_tv_mm, 4),
            # Basic geometry
            "min_dist_mm": min_dist_poly_mm,
            "min_dist_dense_mm": min_dist_dense_mm,
            "centroid_dist_mm": centroid_dist_mm,
            "tv_vol_cc": tv_vol_cc,
            "cochlea_vol_cc": co_vol_cc,
            "tv_surf_face_mm2": tv_surf_face_mm2,
            "tv_bbox_dx_mm": float(tv_bbox[0]),
            "tv_bbox_dy_mm": float(tv_bbox[1]),
            "tv_bbox_dz_mm": float(tv_bbox[2]),
            "tv_max_diam_mm": tv_max_diam_mm,
            "tv_equiv_diam_mm": equiv_diam_mm,
            "tv_elongation": tv_elongation,
            "tv_flatness": tv_flatness,
            "tv_pca1_mm": float(np.sqrt(evals[0])),
            "tv_pca2_mm": float(np.sqrt(evals[1])),
            "tv_pca3_mm": float(np.sqrt(evals[2])),
            "anat_overlap_vox": int((tv_t1_m & co_t1_m).sum()),
            "laterality": tv_lat,
            "laterality_R": 1 if tv_lat == "Right" else 0,
            # DTH (cochlea voxels -> tumor surface)
            "dth_min_mm": float(d_coch_vox_to_tv.min()),
            "dth_p10_mm": float(np.percentile(d_coch_vox_to_tv, 10)),
            "dth_p25_mm": float(np.percentile(d_coch_vox_to_tv, 25)),
            "dth_p50_mm": float(np.percentile(d_coch_vox_to_tv, 50)),
            "dth_mean_mm": float(d_coch_vox_to_tv.mean()),
            "dth_p75_mm": float(np.percentile(d_coch_vox_to_tv, 75)),
            "dth_p90_mm": float(np.percentile(d_coch_vox_to_tv, 90)),
            "dth_max_mm": float(d_coch_vox_to_tv.max()),
            "dth_std_mm": float(d_coch_vox_to_tv.std()),
            # OVH
            **ovh_vals,
            "ovh_auc_10mm": ovh_auc_10mm,
            # Directional geometry
            "rel_ml_mm": rel_ml_mm,
            "rel_ap_mm": rel_ap_mm,
            "rel_si_mm": rel_si_mm,
            "tv_extent_toward_coch_mm": tv_extent_toward_coch_mm,
            "tv_proj_span_mm": tv_proj_span_mm,
            "tv_lateral_lobe_frac": tv_lateral_lobe_frac,
            "inv_ovh_5mm": float((d_tv_vox_to_coch <= 5.0).mean()),
            # MRI metadata & normalized intensity features
            "t2_family": row["t2_family"],
            "is_ciss": 1 if row["t2_family"] == "CISS" else 0,
            "field_T": row["field_T"],
            "is_3T": 1 if row["field_T"] > 2.0 else 0,
            "t1_slice_mm": row["t1_slice_mm"],
            "has_contrast_tag": 0 if row["contrast_agent"] == "NONE" else 1,
            "t1_tv_zmean": float(t1_z[tv_t1_m].mean()),
            "t1_tv_zstd": float(t1_z[tv_t1_m].std()),
            "t1_tv_zp90": float(np.percentile(t1_z[tv_t1_m], 90)),
            "t2_tv_zmean": float(t2_z[tv_t1_m].mean()),
            "t2_tv_zstd": float(t2_z[tv_t1_m].std()),
            "t1_co_zmean": float(t1_z[co_t1_m].mean()),
            "t2_co_zmean": float(t2_z[co_t1_m].mean()),
            "t2_co_zstd": float(t2_z[co_t1_m].std()),
            # Eval-only historical plan variables (NEVER model inputs)
            "eval_only_n_shots": int(row["n_shots"]),
            "eval_only_total_bot_min": float(row["total_bot_min"]),
            "eval_only_dose_rate_max": float(row["dose_rate_max"]),
            "eval_only_gp_cov_pct": float(row["gp_cov_pct"]),
            "eval_only_gp_pci": float(row["gp_pci"]),
            "eval_only_gp_gi": float(row["gp_gi"]),
            "eval_only_gp_idl_pct": float(row["gp_idl_pct"]),
            "eval_only_tv_cov_pct": float((td >= rx).mean() * 100.0),
            "eval_only_tv_d95_gy": float(np.percentile(td, 5)),
            "eval_only_tv_dmean_gy": float(td.mean()),
        })

        if (idx_i + 1) % 35 == 0:
            print(f"  processed {idx_i + 1}/142 clean patients ({time.time() - t0:.1f}s)")

    df_feat = pd.DataFrame(feat_rows)
    df_targ = pd.DataFrame(target_rows)

    # Same leakage-free 5-fold stratified CV logic as Notebook 01 (features only, NO target labels!)
    dist_tertile = pd.qcut(df_feat["min_dist_mm"], 3, labels=["Near", "Mid", "Far"])
    tv_half = np.where(df_feat["tv_vol_cc"] >= df_feat["tv_vol_cc"].median(), "Large", "Small")
    strat_key = np.where(df_feat["t2_family"] == "TSE", "TSE", dist_tertile.astype(str) + "_" + tv_half)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    df_feat["fold"] = -1
    for f_idx, (_, va_idx) in enumerate(skf.split(df_feat, strat_key)):
        df_feat.loc[va_idx, "fold"] = f_idx

    df_feat.to_csv(os.path.join(OUT_DIR, "patient_feature_inventory_142.csv"), index=False)
    df_targ.to_csv(os.path.join(OUT_DIR, "target_resampling_audit_142.csv"), index=False)

    # Summary JSON
    summary = {
        "n_total": len(df_ledger),
        "n_clean": len(df_feat),
        "laterality_mismatches": laterality_mismatches,
        "laterality_counts": df_feat["laterality"].value_counts().to_dict(),
        "vs236_cochlea_cd": vs236_info,
        "hot_to_tv_mm": {
            "median": float(df_feat["hot_to_tv_mm"].median()),
            "p90": float(df_feat["hot_to_tv_mm"].quantile(0.90)),
            "p95": float(df_feat["hot_to_tv_mm"].quantile(0.95)),
            "max": float(df_feat["hot_to_tv_mm"].max()),
        },
        "target_co_dmean_gy": {
            "mean": float(df_feat["co_dmean_gy"].mean()),
            "sd": float(df_feat["co_dmean_gy"].std()),
            "median": float(df_feat["co_dmean_gy"].median()),
            "iqr": [float(df_feat["co_dmean_gy"].quantile(0.25)), float(df_feat["co_dmean_gy"].quantile(0.75))],
            "min": float(df_feat["co_dmean_gy"].min()),
            "max": float(df_feat["co_dmean_gy"].max()),
            "skew": float(df_feat["co_dmean_gy"].skew()),
            "n_gt_4gy": int(df_feat["exceed_4gy"].sum()),
        },
        "resampling_target_mae_vs_t1grid_gy": {
            "t2grid": float(df_targ["diff_t2_minus_t1"].abs().mean()),
            "t2grid_bias": float(df_targ["diff_t2_minus_t1"].mean()),
            "t2grid_max_abs": float(df_targ["diff_t2_minus_t1"].abs().max()),
            "native1mm_direct": float(df_targ["diff_native_minus_t1"].abs().mean()),
            "native1mm_direct_bias": float(df_targ["diff_native_minus_t1"].mean()),
            "native1mm_direct_max_abs": float(df_targ["diff_native_minus_t1"].abs().max()),
            "crop96_nn": float(df_targ["diff_crop96nn_minus_t1"].abs().mean()),
            "crop96_nn_max_abs": float(df_targ["diff_crop96nn_minus_t1"].abs().max()),
            "crop96_lin": float(df_targ["diff_crop96lin_minus_t1"].abs().mean()),
            "crop96_lin_max_abs": float(df_targ["diff_crop96lin_minus_t1"].abs().max()),
            "sub_025mm": float(df_targ["diff_sub_minus_t1"].abs().mean()),
            "sub_025mm_max_abs": float(df_targ["diff_sub_minus_t1"].abs().max()),
            "n_missing_native1mm_direct": int(df_targ["y_native1mm_direct"].isna().sum()),
            "n_missing_crop96_nn": int(df_targ["y_crop96_nn"].isna().sum()),
        },
        "fold_balance": df_feat.groupby("fold").agg(
            n=("patient", "count"),
            med_dist_mm=("min_dist_mm", "median"),
            med_co_dmean=("co_dmean_gy", "median"),
            n_gt_4gy=("exceed_4gy", "sum"),
            pct_ciss=("is_ciss", lambda s: float(s.mean() * 100.0)),
        ).round(3).to_dict(orient="index"),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "audit_summary_20261215.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
