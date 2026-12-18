#!/usr/bin/env python3
"""P0-3 real-patient QC: JSON contours vs RTSTRUCT, rasterised on the same
MR reference grid with the SAME stand-in rasterizer, then Dice.

Published reference (Shapey et al. 2021, Sci Data 8:277, technical
validation): JSON-vs-RTSS labelmap Dice 99.9 +/- 0.2 % (T1),
97.6 +/- 2.2 % (T2, min 88 %). A faithful re-implementation should land in
the same distribution. Deviations here are THIS pipeline's error budget
(stand-in triangulation/parity + our grid), not a replication of SlicerRT.

Usage: python3 scripts/qc_json_vs_rtss.py [patient ...]   (default small set)
Output: JSON lines to data/audit/json_vs_rtss.jsonl + table on stdout.
"""
import json, os, sys, time, glob
import numpy as np
import pydicom

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from rasterize import ContourSurface, RefGrid

IDC = "data/idc/vestibular_schwannoma_seg"
JROOT = "data/supplementary/contours_json/contours"
OUT = "data/audit/json_vs_rtss.jsonl"

# ---------------------------------------------------------------- DICOM idx
def index_rtstruct():
    """SOP InstanceUID -> file path, across all patients."""
    idx = {}
    for f in glob.glob(IDC + "/**/RTSTRUCT_*/**/*.dcm", recursive=True):
        d = pydicom.dcmread(f, stop_before_pixels=True)
        idx[d.SOPInstanceUID] = f
    return idx


_mrgeo_cache = {}
def mr_grid(patient, series_uid):
    """RefGrid of the MR series (corner-origin affine, half-voxel centres)."""
    key = (patient, series_uid)
    if key in _mrgeo_cache:
        return _mrgeo_cache[key]
    files = glob.glob(f"{IDC}/{patient}/**/*.dcm", recursive=True)
    smp = pydicom.dcmread(files[0], stop_before_pixels=True)
    match = []
    for f in files:
        try:
            if pydicom.dcmread(f, stop_before_pixels=True).SeriesInstanceUID == series_uid:
                match.append(f)
        except AttributeError:
            pass
    if not match:
        raise KeyError(f"{patient}: series {series_uid} not found")
    d = pydicom.dcmread(match[0], stop_before_pixels=True)
    ps = np.array(d.PixelSpacing, float)              # row, col (mm)
    dirn = np.array(d.ImageOrientationPatient, float)
    r, c = dirn[:3], dirn[3:]
    n = np.cross(r, c)
    ipps = []
    for f in match:
        dd = pydicom.dcmread(f, stop_before_pixels=True)
        ipps.append(np.array(dd.ImagePositionPatient, float))
    ipps = np.array(ipps)
    # slice spacing from projections on slice normal (handles non-axial)
    proj = (ipps - ipps.mean(0)) @ n
    order = np.argsort(proj)
    st = float(np.median(np.diff(proj[order])))
    o = ipps[order[0]]                               # first slice corner
    M = np.stack([r * ps[1], c * ps[0], n * st], 1)   # col, row, slice
    # DICOM IPP = centre of first voxel; RefGrid half_voxel adds +0.5 voxel,
    # so store the CORNER origin.
    corner = o - 0.5 * (r * ps[1] + c * ps[0] + n * st)
    A = np.eye(4)
    A[:3, :3] = M
    A[:3, 3] = corner
    grid = RefGrid((int(d.Columns), int(d.Rows), len(match)), A)
    _mrgeo_cache[key] = grid
    return grid


def rtss_structure(ds, name):
    """List of contour arrays (N,3 LPS) for ROIName == name (case-insens.).
    ROIName may live only in StructureSetROISequence (linked by ROINumber)."""
    names = {r.ROINumber: getattr(r, "ROIName", "")
             for r in getattr(ds, "StructureSetROISequence", [])}
    out = []
    for rc in ds.ROIContourSequence:
        rn = getattr(rc, "ROIName", None) or names.get(rc.ReferencedROINumber, "")
        if rn.strip().lower() != name.strip().lower():
            continue
        for cs in rc.ContourSequence:
            if getattr(cs, "ContourGeometricType", "CLOSED_PLANAR") != "CLOSED_PLANAR":
                continue
            pts = np.array(cs.ContourData, float).reshape(-1, 3)
            out.append(pts)
    return out


def json_structure(rec):
    return [np.array(p, float).reshape(-1, 3)
            for p in rec["LPS_contour_points"] if len(p) >= 3]


def dice(a, b):
    sa, sb = int(a.sum()), int(b.sum())
    if sa + sb == 0:
        return None
    return 2.0 * int((a & b).sum()) / (sa + sb)


def main(pats):
    t0 = time.time()
    print("indexing RTSTRUCT ...", flush=True)
    ridx = index_rtstruct()
    print(f"{len(ridx)} RTSTRUCT SOPs", flush=True)
    rows = []
    with open(OUT, "a") as fout:
        for pat in pats:
            num = int(pat.split("-")[-1])
            for mod in ("t1", "t2"):
                jf = f"{JROOT}/vs_gk_{num}_{mod}/contours.json"
                if not os.path.exists(jf):
                    print(f"{pat} {mod}: no JSON dir"); continue
                for rec in json.load(open(jf)):
                    if rec["structure_name"] not in ("Cochlea", "TV"):
                        continue
                    try:
                        rf = ridx[rec["RTSTRUCT_SOPInstanceUID"]]
                    except KeyError:
                        print(f"{pat} {mod} {rec['structure_name']}: RTSS missing")
                        continue
                    grid = mr_grid(pat, rec["MR_SeriesInstanceUID"])
                    rds = pydicom.dcmread(rf)
                    rc = rtss_structure(rds, rec["structure_name"])
                    jc = json_structure(rec)
                    if not rc or not jc:
                        print(f"{pat} {mod} {rec['structure_name']}: "
                              f"empty (rtss {len(rc)} json {len(jc)})")
                        continue
                    s_j = ContourSurface.from_contours(jc)
                    s_r = ContourSurface.from_contours(rc)
                    mj, ij_ = grid.rasterize(s_j)
                    mr, _ = grid.rasterize(s_r)
                    d = dice(mj.astype(bool), mr.astype(bool))
                    pj = mj.sum((0, 1)).astype(int)
                    pr = mr.sum((0, 1)).astype(int)
                    planes = [[int(k), int(pj[k]), int(pr[k])]
                              for k in range(mj.shape[2]) if pj[k] or pr[k]]
                    row = dict(patient=pat, mod=mod,
                               structure=rec["structure_name"],
                               n_json_polys=len(jc), n_rtss_polys=len(rc),
                               vox_json=int(mj.sum()), vox_rtss=int(mr.sum()),
                               dice=d, planes=planes,
                               flags=s_j.flags + s_r.flags,
                               secs=round(time.time() - t0, 1))
                    rows.append(row)
                    fout.write(json.dumps(row) + "\n"); fout.flush()
                    print(json.dumps(row), flush=True)
    ds = [r["dice"] for r in rows if r["dice"] is not None]
    if ds:
        print(f"\nN={len(ds)} dice min {min(ds):.4f} "
              f"mean {np.mean(ds):.4f} sd {np.std(ds):.4f}")
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    pats = sys.argv[1:] or [f"VS-SEG-{n:03d}" for n in (5, 63, 100, 177, 222)]
    main(pats)
