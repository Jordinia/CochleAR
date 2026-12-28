#!/usr/bin/env python3
"""GCAG step 1: extra inputs for the improved graph, for the exact cached points (v2, no training, CPU).

For every patient, at the 320 cached points (pointnet/pointnet_l0/point_clouds_142.npz: 256 tumour + 64 cochlea,
centred on the cochlea and mirrored), this samples:
  1. node_dose  : planned dose (Gy) at each of the 64 cochlea points, from the RTDOSE of the same structure set the
                  points come from (T2 frame first). Used to teach the graph the dose at every cochlea point.
  2. gap_t2     : fluid-scan (T2) value at 25 / 50 / 75 % along every cochlea-point -> tumour-point line
                  (64 x 256 x 3). Tells the graph whether fluid, bone or tumour sits in the gap.
  3. t2_nodes   : T2 at each point, 1 mm inside, 1 mm outside (same as job 96; used as a check).
  4. t1_nodes   : contrast-scan (T1) at each point, 1 mm inside, 1 mm outside (for the in-tumour readings).
MRI preprocessing is job 96's, unchanged: the series the contours reference (else the only one of that type), same
frame of reference required, N4 bias correction, scaling in a 40 mm cube at the cochlea (T2: median -> 0,
p99 -> 1; T1: median / IQR z-score). Missing series -> NaN plus a flag (the gate ignores them in training).

Checks printed (they must pass before training):
  - rebuilt point clouds match the cache (max |diff| in mm), and the mirror flag matches
  - vectorised MRI sampling equals job 96's per-point sampler on a subset
  - T2 at the points matches job 96's cached values (--mri96-npz)
  - mean of the 64 cochlea-point doses tracks the native cochlear mean dose of the same plan

Output in --out: gcag_inputs_142.npz, gcag_inputs_audit.csv
"""
import argparse
import collections
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
import pointnet_ablation_check as pac  # noqa: E402
from cochlear_dose.dicom_io import TUMOUR_NAMES, dose_grid, index_folder, rasterize_union, resolve_bundles, roi_contours  # noqa: E402
from pointnet_l0_check import N_COCHLEA_PTS, N_TUMOUR_PTS, build_point_cloud_from_masks  # noqa: E402
from cochlear_dose.geometry import mask_centroid_xyz, pick_struct_mask_only  # noqa: E402

GAP_FRACTIONS = (0.25, 0.50, 0.75)


# ---------------------------------------------------------------- sampling
def sample_volume_lps(arr, origin, spacing, direction, pts):
    """Trilinear value of arr (z, y, x) at LPS points; index clamped to the volume like job 96's sampler."""
    from scipy.ndimage import map_coordinates
    D = np.asarray(direction, float).reshape(3, 3)
    idx = np.linalg.solve(D, (np.asarray(pts, float) - np.asarray(origin, float)).T).T / np.asarray(spacing, float)
    nz, ny, nx = arr.shape
    ix = np.clip(idx[:, 0], 0.0, nx - 1.0001)
    iy = np.clip(idx[:, 1], 0.0, ny - 1.0001)
    iz = np.clip(idx[:, 2], 0.0, nz - 1.0001)
    return map_coordinates(arr, [iz, iy, ix], order=1, mode="nearest").astype(np.float32)


def sample_dose_lps(D, x0, y0, zs, dr, dc, pts):
    """Trilinear dose (Gy) at LPS points on an axial RTDOSE grid; NaN outside the grid."""
    from scipy.ndimage import map_coordinates
    pts = np.asarray(pts, float)
    iz = np.interp(pts[:, 2], zs, np.arange(len(zs), dtype=float), left=np.nan, right=np.nan)
    iy = (pts[:, 1] - y0) / dr
    ix = (pts[:, 0] - x0) / dc
    ok = np.isfinite(iz) & (iy >= 0) & (iy <= D.shape[1] - 1) & (ix >= 0) & (ix <= D.shape[2] - 1)
    out = map_coordinates(D, [np.nan_to_num(iz), iy, ix], order=1, mode="nearest").astype(np.float32)
    out[~ok] = np.nan
    return out


def gap_points(pts_lps):
    """(64, 256, 3 fractions, 3 xyz): points along every cochlea-point -> tumour-point line."""
    tum = pts_lps[:N_TUMOUR_PTS]
    coc = pts_lps[N_TUMOUR_PTS:N_TUMOUR_PTS + N_COCHLEA_PTS]
    t = np.asarray(GAP_FRACTIONS)[None, None, :, None]
    return coc[:, None, None, :] + t * (tum[None, :, None, :] - coc[:, None, None, :])


# ---------------------------------------------------------------- one patient
def process_patient(item):
    import pydicom
    import SimpleITK as sitk
    patient, files, cached_pts, cached_mirror = item
    row = {"patient": patient}
    try:
        seq, struct_path = pick_struct_mask_only(files)
        rs = pydicom.dcmread(struct_path)
        ref_frame = rs.ReferencedFrameOfReferenceSequence[0]
        struct_frame_uid = str(ref_frame.FrameOfReferenceUID)
        ref_series_uid = str(ref_frame.RTReferencedStudySequence[0].RTReferencedSeriesSequence[0].SeriesInstanceUID)
        row["struct_seq"] = seq

        # rebuild the cloud exactly as job 96 did, to get the cochlea centroid and check against the cache
        tum_planes, tum_pts, _, _ = roi_contours(rs, lambda n: n in TUMOUR_NAMES)
        coc_planes, coc_pts, _, _ = roi_contours(rs, lambda n: n.startswith("cochlea"))
        all_pts = np.vstack([tum_pts, coc_pts])
        lo = all_pts.min(axis=0) - pac.PAD_MM
        hi = all_pts.max(axis=0) + pac.PAD_MM
        h = pac.ISO_SPACING_MM
        nx = int(math.ceil((hi[0] - lo[0]) / h)) + 1
        ny = int(math.ceil((hi[1] - lo[1]) / h)) + 1
        z_coords = lo[2] + np.arange(int(math.ceil((hi[2] - lo[2]) / h)) + 1, dtype=np.float64) * h
        grid = (float(lo[0]), float(lo[1]), z_coords, h, h, h, (len(z_coords), ny, nx))
        tum = rasterize_union(tum_planes, *grid) >= 0.5
        coc_frac = rasterize_union(coc_planes, *grid)
        coc = coc_frac >= 0.5
        if not coc.any() and coc_frac.max() > 0:
            coc = coc_frac >= (coc_frac.max() / 2.0)
        origin = (float(lo[0]), float(lo[1]), float(lo[2]))
        cloud = build_point_cloud_from_masks(tum, coc, origin, spacing_mm=h)
        c_coc = mask_centroid_xyz(coc, origin, spacing_mm=h)
        row["cloud_max_diff_mm"] = float(np.abs(cloud["points"][:, :3] - cached_pts[:, :3]).max())
        row["mirror_matches"] = bool(cloud["mirrored"] == cached_mirror)

        # cached points (what the models train on) back to patient LPS space
        pts = cached_pts[:, 0:3].astype(np.float64).copy()
        nrm = cached_pts[:, 3:6].astype(np.float64).copy()
        if cached_mirror:
            pts[:, 0] *= -1.0
            nrm[:, 0] *= -1.0
        pts_lps = pts + c_coc

        # 1. dose at the cochlea points, from the plan of the same structure set
        row["node_dose"] = np.full(N_COCHLEA_PTS, np.nan, np.float32)
        try:
            b = next(b for b in resolve_bundles(files) if b.get("struct") == struct_path and b.get("dose"))
            D, x0, y0, zs, dr, dc, dz = dose_grid(pydicom.dcmread(b["dose"]))
            row["node_dose"] = sample_dose_lps(D, x0, y0, zs, dr, dc, pts_lps[N_TUMOUR_PTS:])
            coc_native = rasterize_union(coc_planes, x0, y0, zs, dr, dc, dz, D.shape)
            row["cmean_native_same_plan"] = float((coc_native * D).sum() / coc_native.sum())
        except Exception as exc:  # noqa: BLE001  (e.g. a truncated dose file)
            row["dose_error"] = repr(exc)[:160]

        # MRI series: job 96's choice rule
        mr = [f for f in files if f["modality"] == "MR"]

        def pick_series(prefix):
            cands = [f for f in mr if f["desc"].lower().startswith(prefix)]
            ref = [f for f in cands if f["series_uid"] == ref_series_uid]
            chosen = ref[0] if ref else (cands[0] if len(cands) == 1 else None)
            if chosen is None:
                return None, f"no single {prefix.upper()} series" if cands else f"no {prefix.upper()} series"
            frame = str(pydicom.dcmread(chosen["path"], stop_before_pixels=True).FrameOfReferenceUID)
            if frame != struct_frame_uid:
                return None, f"{prefix.upper()} in a different frame of reference"
            return chosen, "ok"

        reader = sitk.ImageSeriesReader()
        offsets = (pts_lps, pts_lps - nrm, pts_lps + nrm)
        for prefix in ("t2", "t1"):
            sel, status = pick_series(prefix)
            row[f"{prefix}_status"] = status
            row[f"has_{prefix}"] = sel is not None
            row[f"{prefix}_nodes"] = np.full((len(pts_lps), 3), np.nan, np.float32)
            if prefix == "t2":
                row["is_tse"] = int(sel is not None and "tse" in sel["desc"].lower())
                row["gap_t2"] = np.full((N_COCHLEA_PTS, N_TUMOUR_PTS, len(GAP_FRACTIONS)), np.nan, np.float32)
            if sel is None:
                continue
            reader.SetFileNames(reader.GetGDCMSeriesFileNames(os.path.dirname(sel["path"]), sel["series_uid"]))
            img = pac._n4_correct_and_normalize(reader.Execute(), prefix.upper(), c_coc)
            arr = sitk.GetArrayFromImage(img).astype(np.float32)
            geo = (img.GetOrigin(), img.GetSpacing(), img.GetDirection())
            row[f"{prefix}_nodes"] = np.column_stack([sample_volume_lps(arr, *geo, p) for p in offsets])
            if prefix == "t2":
                chk = pac._sample_sitk_lps(img, pts_lps[:40])
                row["sampler_max_diff"] = float(np.abs(chk - row["t2_nodes"][:40, 0]).max())
                g = gap_points(pts_lps)
                row["gap_t2"] = sample_volume_lps(arr, *geo, g.reshape(-1, 3)).reshape(g.shape[:3])
    except Exception as exc:  # noqa: BLE001
        row["error"] = repr(exc)[:300]
    return row


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="DICOM folder (same as the PointNet runs)")
    ap.add_argument("--repo", type=Path, required=True, help="Jordhie's GammaKnife_Cochlear_Dose (commit e45ea5f)")
    ap.add_argument("--cloud-npz", type=Path, required=True, help="pointnet_l0/point_clouds_142.npz (job 92 cache)")
    ap.add_argument("--mri96-npz", type=Path, help="job 96 mri_point_channels_142.npz, to check the T2 values")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N patients")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    df = pd.read_csv(args.repo / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")[
        ["patient", "fold", "co_dmean_gy", "min_dist_mm"]].sort_values("patient").reset_index(drop=True)
    cz = np.load(args.cloud_npz, allow_pickle=True)
    patients = [str(p) for p in cz["patients"]]
    assert patients == list(df["patient"]), "cloud cache patient order differs from the v2 cohort"
    n = args.limit or len(patients)

    folders = [str(args.data / d) for d in sorted(os.listdir(args.data)) if (args.data / d).is_dir()]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        index = [i for i in ex.map(index_folder, folders, chunksize=32) if i]
    by_patient = collections.defaultdict(list)
    for it in index:
        by_patient[it["patient"]].append(it)
    print(f"== Index: {len(folders)} folders, {len(by_patient)} patients; processing {n}", flush=True)
    items = [(patients[i], by_patient.get(patients[i], []), cz["points"][i], bool(cz["mirrored"][i])) for i in range(n)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(process_patient, items))

    errs = [r for r in rows if "error" in r]
    for r in errs:
        print(f"  ERROR {r['patient']}: {r['error']}")
    arrays = ("node_dose", "gap_t2", "t2_nodes", "t1_nodes")
    audit = pd.DataFrame([{k: v for k, v in r.items() if k not in arrays} for r in rows])
    audit.to_csv(args.out / "gcag_inputs_audit.csv", index=False)
    if errs:
        raise SystemExit(f"Stopping: {len(errs)} patients failed")

    print("\n== Checks")
    print(f"  rebuilt clouds vs cache: max |diff| {audit['cloud_max_diff_mm'].max():.4f} mm | "
          f"mirror flag matches: {int(audit['mirror_matches'].sum())}/{n}")
    print(f"  vectorised vs job 96 sampler (40 points/patient): max |diff| {audit['sampler_max_diff'].max(skipna=True):.2e}")
    t2n = np.stack([r["t2_nodes"] for r in rows])
    if args.mri96_npz is not None and args.mri96_npz.exists():
        m = np.load(args.mri96_npz, allow_pickle=True)["mri_channels"][:n, :, :3]
        ok = np.isfinite(t2n) & np.isfinite(m)
        print(f"  T2 at the points vs job 96 cache: max |diff| {np.abs(t2n[ok] - m[ok]).max():.2e} "
              f"(over {int(ok.sum())} values)")
    nd = np.stack([r["node_dose"] for r in rows])
    good = np.isfinite(nd).all(axis=1)
    node_mean = np.nanmean(nd, axis=1)
    lab = df["co_dmean_gy"].to_numpy()[:n]
    nat = audit.get("cmean_native_same_plan", pd.Series(np.nan, index=audit.index)).to_numpy(float)
    print(f"  cochlea-point doses complete for {int(good.sum())}/{n}; missing: {list(audit.loc[~good, 'patient'])}")
    if good.sum() > 2:
        r_nat = np.corrcoef(node_mean[good & np.isfinite(nat)], nat[good & np.isfinite(nat)])[0, 1]
        print(f"  mean of the 64 point doses vs native cochlear mean (same plan): r = {r_nat:.3f}, "
              f"mean diff {np.nanmean(node_mean[good] - nat[good]):+.3f} Gy | vs v2 label: r = "
              f"{np.corrcoef(node_mean[good], lab[good])[0, 1]:.3f}")
        print(f"  spread of dose within the cochlea (max - min of the 64 points): median "
              f"{np.median(np.ptp(nd[good], axis=1)):.2f} Gy")
    print(f"  T2 usable: {int(audit['has_t2'].sum())}/{n} | T1 usable: {int(audit['has_t1'].sum())}/{n}")
    for col in ("t2_status", "t1_status"):
        bad = audit[audit[col] != "ok"]
        for _, r in bad.iterrows():
            print(f"    {col[:2].upper()} not used for {r['patient']}: {r[col]}")
    g = np.stack([r["gap_t2"] for r in rows])
    near = df["min_dist_mm"].to_numpy()[:n] < np.quantile(df["min_dist_mm"], 1 / 3)
    mid = np.nanmedian(g[..., 1], axis=(1, 2))
    print(f"  T2 at the middle of the gap lines, median per patient: Near {np.nanmedian(mid[near]):.3f} | "
          f"rest {np.nanmedian(mid[~near]):.3f} (scale: 0 = typical tissue, 1 = inner-ear fluid)")

    np.savez_compressed(
        args.out / "gcag_inputs_142.npz", patients=np.array(patients[:n], dtype=object),
        node_dose=nd.astype(np.float32), gap_t2=g.astype(np.float16),
        t2_nodes=t2n.astype(np.float32), t1_nodes=np.stack([r["t1_nodes"] for r in rows]).astype(np.float32),
        has_t2=audit["has_t2"].to_numpy(bool), has_t1=audit["has_t1"].to_numpy(bool),
        is_tse=audit["is_tse"].to_numpy(np.float32), gap_fractions=np.array(GAP_FRACTIONS))
    print(f"\nSaved {args.out / 'gcag_inputs_142.npz'}")


if __name__ == "__main__":
    main()
