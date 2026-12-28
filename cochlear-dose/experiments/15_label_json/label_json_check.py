#!/usr/bin/env python3
"""Cleaner labels, step 1: cochlear mean dose from the ORIGINAL outlines (TCIA supplementary contours.json) vs the
official label (v2, n = 142, no training).

Why: the official label (co_dmean_gy, Jordhie's build_caches_dg.py: y_t1grid) is the mean T1-frame dose inside the
cochlea from the T1-space RTSTRUCT. That RTSTRUCT is GammaPlan's interpolated copy, and the cochlea was mostly drawn
on the T2 scan. The supplementary contours.json files hold the original, non-interpolated outlines
(GammaKnife_Cochlear_Dose/datasets/tcia-vestibular-schwannoma.md). The T1 vs T2 outline label differs by 0.115 Gy
on average (error_sources.txt), and that ambiguity tracks the models' errors (rho about 0.35).

Labels per patient, all with the SAME slice-by-slice fill as the official label (build_caches_dg.rasterize_roi) on
the MR grid the outline belongs to, and the RTDOSE linked to that outline's structure set (dose -> plan -> structure set; trilinear at voxel centres):
  rtss_t1   cochlea from the T1-space RTSTRUCT  -> must reproduce the official label (sanity)
  rtss_t2   cochlea from the T2-space RTSTRUCT  (job 98 computed this on a cube; reported against cmean_native)
  json_t1   original outline, T1 file
  json_t2   original outline, T2 file           <- main candidate for the "cleaner" label
Cochlea = union of structures whose name starts with "cochlea" (case-insensitive), as everywhere else.

Pre-registered reading (written 2026-12-21, before running):
  SANITY: mean |rtss_t1 - official| <= 0.05 Gy over patients with both, else the pipeline is not trusted: stop.
  Reported (no pass/fail, this step only measures): mean and mean |json_t2 - official|, by Near / Middle / Far
  (min_dist thirds, cuts 1.83 / 3.02 mm), patients moving > 0.3 Gy, status flips at 4 Gy, Spearman of
  |json_t2 - official| with GCAG's |error| (gcag_v2_oof.csv); the same for rtss_t2 and json_t1; Dice JSON vs RTSTRUCT
  per frame (published: 99.9% T1, 97.6% T2, Shapey et al. 2021).
  Step 2 (local, saved predictions) and step 3 (retraining) are decided after this.

Fix after the first run (2026-12-21, before any label comparison was read): the first version used the 3D surface
rasterizer from src/rasterize.py. The sanity check failed (rtss_t1 vs official mean |diff| 0.238 Gy, Dice JSON vs
RTSTRUCT 52% T1 / 87% T2, about 75-185 cochlea voxels where about 250 are expected): with outlines lying exactly on
the slices it drops end slices, which matters for a 3-5 slice cochlea. Switched to the official slice-by-slice fill.
The rule and tolerance are unchanged.

Usage: see the run command in the 2026-12-21 log; smoke test with --limit 3.
"""
import argparse
import collections
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
from cochlear_dose.dicom_io import dose_grid, index_folder  # noqa: E402

TOL_GY = 0.05
NEAR, MID = 1.83, 3.02
_REPO_SRC = None


def mr_refgrid(folder):
    """RefGrid (Jordhie's convention: corner origin) for the MR series in `folder`, plus its FrameOfReferenceUID."""
    import pydicom
    from rasterize import RefGrid
    hdrs = []
    for f in sorted(os.listdir(folder)):
        p = os.path.join(folder, f)
        if not os.path.isfile(p) or f == "LICENSE":
            continue
        try:
            d = pydicom.dcmread(p, stop_before_pixels=True)
        except Exception:
            continue
        if hasattr(d, "ImagePositionPatient"):
            hdrs.append(d)
    d = hdrs[0]
    ps = np.array(d.PixelSpacing, float)
    dirn = np.array(d.ImageOrientationPatient, float)
    r, c = dirn[:3], dirn[3:]
    n = np.cross(r, c)
    ipps = np.array([np.array(h.ImagePositionPatient, float) for h in hdrs])
    proj = (ipps - ipps.mean(0)) @ n
    order = np.argsort(proj)
    st = float(np.median(np.diff(proj[order])))
    o = ipps[order[0]]
    M = np.stack([r * ps[1], c * ps[0], n * st], 1)
    A = np.eye(4)
    A[:3, :3] = M
    A[:3, 3] = o - 0.5 * (r * ps[1] + c * ps[0] + n * st)
    return RefGrid((int(d.Columns), int(d.Rows), len(hdrs)), A), str(getattr(d, "FrameOfReferenceUID", ""))


def plane_fill(polys, grid):
    """Slice-by-slice fill, the same method as the official label (Jordhie's build_caches_dg.rasterize_roi): each
    polygon goes on the slice nearest its mean height; a voxel is in if its centre is inside the polygon; polygons are
    OR-ed (no holes). Returns a (ni, nj, nk) uint8 mask on `grid` plus the share of polygons that sat off-slice."""
    from matplotlib.path import Path as MplPath
    Minv = np.linalg.inv(grid.M.T)
    mask = np.zeros(grid.shape, np.uint8)
    off_slice = 0
    for p in polys:
        ijk = (p - grid.off) @ Minv - grid.c0          # continuous index, integers = voxel centres
        kf = float(ijk[:, 2].mean())
        k = int(round(kf))
        off_slice += (abs(kf - k) > 0.25) or (np.ptp(ijk[:, 2]) > 0.5)
        if not 0 <= k < grid.shape[2]:
            continue
        i, j = ijk[:, 0], ijk[:, 1]
        i0, i1 = max(0, int(np.floor(i.min()))), min(grid.shape[0] - 1, int(np.ceil(i.max())))
        j0, j1 = max(0, int(np.floor(j.min()))), min(grid.shape[1] - 1, int(np.ceil(j.max())))
        if i1 < i0 or j1 < j0:
            continue
        gi, gj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
        inside = MplPath(np.column_stack([i, j])).contains_points(np.column_stack([gi.ravel(), gj.ravel()]))
        mask[i0:i1 + 1, j0:j1 + 1, k] |= inside.reshape(gi.shape).astype(np.uint8)
    return mask, off_slice / max(len(polys), 1)


def mask_dose(mask, grid, dose_ds):
    """Mean dose (Gy) at the centres of mask voxels, trilinear in the dose grid."""
    from scipy.ndimage import map_coordinates
    arr, x0, y0, z, dr, dc, dz = dose_grid(dose_ds)
    ijk = np.argwhere(mask > 0).astype(float) + grid.c0
    lps = ijk @ grid.M.T + grid.off
    coords = np.stack([(lps[:, 2] - z[0]) / dz, (lps[:, 1] - y0) / dr, (lps[:, 0] - x0) / dc])
    return float(map_coordinates(arr, coords, order=1, mode="nearest").mean())


def process_patient(item):
    import pydicom
    patient, files, json_root = item
    num = int(patient.split("-")[-1])
    row = {"patient": patient}
    try:
        mr = {f["series_uid"]: f for f in files if f["modality"] == "MR"}
        rtss, plans, dose_list = {}, {}, []
        for f in files:
            if f["modality"] == "RTSTRUCT":
                ds = pydicom.dcmread(f["path"])
                rtss[str(ds.SOPInstanceUID)] = ds
            elif f["modality"] == "RTPLAN":
                ds = pydicom.dcmread(f["path"], stop_before_pixels=True)
                plans[str(ds.SOPInstanceUID)] = ds
            elif f["modality"] == "RTDOSE":
                dose_list.append(pydicom.dcmread(f["path"]))
        # dose -> plan -> structure set (same chain as cochlea_check.bundles)
        dose_for_rs = {}
        for ds in dose_list:
            try:
                plan = plans[str(ds.ReferencedRTPlanSequence[0].ReferencedSOPInstanceUID)]
                dose_for_rs[str(plan.ReferencedStructureSetSequence[0].ReferencedSOPInstanceUID)] = ds
            except (AttributeError, IndexError, KeyError):
                continue
        for mod in ("t1", "t2"):
            jf = Path(json_root) / f"vs_gk_{num}_{mod}" / "contours.json"
            if not jf.exists():
                row[f"note_{mod}"] = "no json"
                continue
            recs = [r for r in json.load(open(jf)) if str(r["structure_name"]).lower().startswith("cochlea")]
            if not recs:
                row[f"note_{mod}"] = "no cochlea in json"
                continue
            ser = recs[0]["MR_SeriesInstanceUID"]
            rs_uid = recs[0]["RTSTRUCT_SOPInstanceUID"]
            if ser not in mr:
                row[f"note_{mod}"] = "MR series of the json not found"
                continue
            grid, _ = mr_refgrid(os.path.dirname(mr[ser]["path"]))
            dose = dose_for_rs.get(rs_uid)
            if dose is None:
                row[f"note_{mod}"] = "no RTDOSE linked to this structure set"
                continue
            jc = [np.array(p, float).reshape(-1, 3) for r in recs for p in r["LPS_contour_points"] if len(p) >= 3]
            mj, offj = plane_fill(jc, grid)
            row[f"offslice_json_{mod}"] = offj
            row[f"json_{mod}"] = mask_dose(mj, grid, dose)
            row[f"vox_json_{mod}"] = int(mj.sum())
            rs = rtss.get(rs_uid)
            if rs is None:
                row[f"note_{mod}"] = "RTSTRUCT of the json not found"
                continue
            names = {r.ROINumber: str(getattr(r, "ROIName", "")) for r in rs.StructureSetROISequence}
            rc = []
            for roi in rs.ROIContourSequence:
                if not names.get(roi.ReferencedROINumber, "").strip().lower().startswith("cochlea"):
                    continue
                for cs in getattr(roi, "ContourSequence", []):
                    if getattr(cs, "ContourGeometricType", "CLOSED_PLANAR") == "CLOSED_PLANAR":
                        rc.append(np.array(cs.ContourData, float).reshape(-1, 3))
            if not rc:
                row[f"note_{mod}"] = "no cochlea in RTSTRUCT"
                continue
            mr_, _ = plane_fill(rc, grid)
            row[f"vox_rtss_{mod}"] = int(mr_.sum())
            row[f"rtss_{mod}"] = mask_dose(mr_, grid, dose)
            a, b = mj.astype(bool), mr_.astype(bool)
            row[f"dice_{mod}"] = 2.0 * (a & b).sum() / max(a.sum() + b.sum(), 1)
    except Exception as e:
        row["error"] = repr(e)[:200]
    return row


def init_worker(src):
    sys.path.insert(0, src)


def analyse(df, geo_csv, oof_csv, audit_csv, out):
    import pandas as pd
    from scipy.stats import spearmanr
    geo = pd.read_csv(geo_csv)[["patient", "co_dmean_gy", "min_dist_mm"]]
    d = df.merge(geo, on="patient", how="inner")
    g = pd.read_csv(oof_csv)[["patient", "pred_gcag_rerun_ens"]]
    d = d.merge(g, on="patient", how="left")
    d["gcag_abs_err"] = (d["pred_gcag_rerun_ens"] - d["co_dmean_gy"]).abs()
    d["group"] = np.where(d["min_dist_mm"] < NEAR, "Near", np.where(d["min_dist_mm"] < MID, "Middle", "Far"))
    L = [f"Cleaner labels, step 1 (v2). Patients {len(d)}; rule fixed 2026-12-21 before running (see docstring).", ""]
    if "error" in d:
        L.append(f"errors: {int(d['error'].notna().sum())} " + "; ".join(
            f"{p}: {e}" for p, e in d.loc[d["error"].notna(), ["patient", "error"]].values[:6]))
    for c in [c for c in d.columns if c.startswith("note_")]:
        L.append(f"{c}: " + str(d[c].value_counts().to_dict()))
    s = d.dropna(subset=["rtss_t1"])
    gap = (s["rtss_t1"] - s["co_dmean_gy"]).abs()
    sane = len(s) > 0 and gap.mean() <= TOL_GY
    L += [f"SANITY rtss_t1 vs official: n {len(s)}, mean |diff| {gap.mean():.4f} Gy, max {gap.max():.3f} "
          f"(need <= {TOL_GY}) -> {'OK' if sane else 'FAILED: pipeline not trusted, stop'}"]
    if audit_csv and Path(audit_csv).exists():
        a = pd.read_csv(audit_csv)[["patient", "cmean_native"]]
        m = d.merge(a, on="patient").dropna(subset=["rtss_t2", "cmean_native"])
        L.append(f"check rtss_t2 vs job 98 cmean_native: n {len(m)}, mean |diff| "
                 f"{(m['rtss_t2'] - m['cmean_native']).abs().mean():.4f} Gy")
    for mod in ("t1", "t2"):
        if f"dice_{mod}" in d:
            L.append(f"Dice JSON vs RTSTRUCT, {mod.upper()}: mean {100 * d[f'dice_{mod}'].mean():.1f}%, "
                     f"min {100 * d[f'dice_{mod}'].min():.1f}% (published {'99.9' if mod == 't1' else '97.6'}%)")
    for mod in ("t1", "t2"):
        if f"offslice_json_{mod}" in d:
            L.append(f"JSON {mod.upper()} outlines not lying on a slice: mean share {d[f'offslice_json_{mod}'].mean():.2f}; "
                     f"cochlea voxels json / rtss median {d[f'vox_json_{mod}'].median():.0f} / "
                     f"{d.get(f'vox_rtss_{mod}', d[f'vox_json_{mod}']).median():.0f}")
    if not sane:
        L.append("\nStopped after the sanity check.")
    else:
        L += ["", "== Each label minus the official label (Gy)",
              f"  {'label':8s} {'n':>4s} {'mean':>7s} {'mean|d|':>8s} {'Near':>6s} {'Middle':>7s} {'Far':>6s} "
              f"{'>0.3 Gy':>8s} {'4 Gy flips':>11s} {'rho with GCAG |err|':>20s}"]
        for lab in ("rtss_t2", "json_t1", "json_t2"):
            if lab not in d:
                continue
            s = d.dropna(subset=[lab])
            diff = s[lab] - s["co_dmean_gy"]
            byg = [diff[s["group"] == gname].abs().mean() for gname in ("Near", "Middle", "Far")]
            flips = int(((s[lab] > 4) != (s["co_dmean_gy"] > 4)).sum())
            ss = s.dropna(subset=["gcag_abs_err"])
            r, p = spearmanr((ss[lab] - ss["co_dmean_gy"]).abs(), ss["gcag_abs_err"])
            L.append(f"  {lab:8s} {len(s):4d} {diff.mean():+7.3f} {diff.abs().mean():8.3f} {byg[0]:6.3f} {byg[1]:7.3f} "
                     f"{byg[2]:6.3f} {int((diff.abs() > 0.3).sum()):8d} {flips:11d}   {r:+.2f} (p {p:.3g})")
        big = d.dropna(subset=["json_t2"]).assign(diff=lambda x: x["json_t2"] - x["co_dmean_gy"])
        big = big.reindex(big["diff"].abs().sort_values(ascending=False).index).head(10)
        L += ["", "== 10 largest json_t2 - official", "  " + ", ".join(
            f"{p} {v:+.2f} ({gname})" for p, v, gname in big[["patient", "diff", "group"]].values)]
    text = "\n".join(L)
    print(text)
    (out / "label_json_check.txt").write_text(text + "\n")
    d.to_csv(out / "label_json_labels.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="DICOM dataset folder (as for aperture_check.py)")
    ap.add_argument("--json-root", required=True, type=Path, help="folder holding vs_gk_<N>_{t1,t2}/contours.json")
    ap.add_argument("--repo", required=True, type=Path, help="Jordhie's GammaKnife_Cochlear_Dose (src/rasterize.py)")
    ap.add_argument("--oof", type=Path, default=Path("experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv"))
    ap.add_argument("--audit", type=Path, default=Path("experiments/06_q5_dose_map_feasibility/results/t2_outlines_job98/q5_patient_audit.csv"))
    ap.add_argument("--out", type=Path, default=Path("experiments/15_label_json/results"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    src = str(args.repo / "src")
    sys.path.insert(0, src)
    n_json = len(glob.glob(str(args.json_root / "vs_gk_*" / "contours.json")))
    print(f"contours.json files found: {n_json}", flush=True)
    if n_json == 0:
        raise SystemExit(f"No vs_gk_*/contours.json under {args.json_root}")
    geo_csv = args.repo / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv"
    cohort = sorted(pd.read_csv(geo_csv)["patient"])
    folders = [str(args.data / f) for f in sorted(os.listdir(args.data)) if (args.data / f).is_dir()]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        index = [i for i in ex.map(index_folder, folders, chunksize=32) if i]
    by_patient = collections.defaultdict(list)
    for i in index:
        by_patient[i["patient"]].append(i)
    if args.limit:
        cohort = cohort[:args.limit]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(src,)) as ex:
        rows = list(ex.map(process_patient, [(p, by_patient.get(p, []), str(args.json_root)) for p in cohort]))
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "label_json_raw.csv", index=False)
    cols = [c for c in ("rtss_t1", "rtss_t2", "json_t1", "json_t2", "dice_t1", "dice_t2") if c in df]
    print(df[cols].describe().round(3).to_string())
    analyse(df, geo_csv, args.oof, args.audit, args.out)


if __name__ == "__main__":
    main()
