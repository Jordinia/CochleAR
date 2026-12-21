"""Moved unchanged from experiments/01_cochlea_sparing/cochlea_check.py.

The code below is a character-for-character copy of the original definitions; only imports were added."""

import collections
import math
import numpy as np
import os


TUMOUR_NAMES = {"tv", "an", "tumour", "rt an", "tvt1"}   # aliases seen in this dataset


SUBSAMPLES = 4                # in-plane supersampling for partial-volume cochlea voxels


def first_dicom(folder):
    for f in sorted(os.listdir(folder)):
        p = os.path.join(folder, f)
        if os.path.isfile(p) and f != "LICENSE":
            with open(p, "rb") as fh:
                fh.seek(128)
                if fh.read(4) == b"DICM":
                    return p
    return None


def index_folder(folder):
    import pydicom
    p = first_dicom(folder)
    if p is None:
        return None
    ds = pydicom.dcmread(p, stop_before_pixels=True)
    return {"patient": str(ds.PatientID), "modality": str(ds.Modality), "path": p,
            "series_uid": str(ds.SeriesInstanceUID), "desc": str(getattr(ds, "SeriesDescription", ""))}


def dose_grid(ds):
    """Dose in Gy as (z, y, x) with z ascending, plus voxel-centre coordinates."""
    iop = np.array(ds.ImageOrientationPatient, float)
    if np.abs(iop - [1, 0, 0, 0, 1, 0]).max() > 1e-3:
        raise ValueError(f"non-axial dose grid {iop}")
    arr = ds.pixel_array.astype(np.float32) * float(ds.DoseGridScaling)
    if arr.ndim == 2:
        arr = arr[None]
    x0, y0, z0 = (float(v) for v in ds.ImagePositionPatient)
    dr, dc = (float(v) for v in ds.PixelSpacing)          # row spacing (y), column spacing (x)
    off = np.array(ds.GridFrameOffsetVector, float)
    z = z0 + off if off[0] == 0 else off                  # relative or absolute offsets
    order = np.argsort(z)
    arr, z = arr[order], z[order]
    dz = float(np.median(np.diff(z))) if len(z) > 1 else 1.0
    return arr, x0, y0, z, dr, dc, dz


def roi_contours(rs, wanted):
    """Per matching ROI: {plane_z: [Nx2 xy polygons]}; plus all 3D points, max in-contour z spread, names.
    ROIs are kept apart so overlapping duplicates (e.g. Cochlea_c / Cochlea_d) are merged by union, not XOR."""
    num_to_name = {int(r.ROINumber): str(r.ROIName) for r in rs.StructureSetROISequence}
    per_roi, pts, z_spread = {}, [], []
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


def rasterize_union(per_roi, *grid):
    frac = np.zeros(grid[-1], np.float32)
    for planes in per_roi.values():
        frac = np.maximum(frac, rasterize(planes, *grid))
    return frac


def rasterize(planes, x0, y0, z, dr, dc, dz, shape):
    """Fraction of each dose voxel inside the ROI (supersampled in-plane, nearest contour plane in z)."""
    from matplotlib.path import Path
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
        for poly in polys:                      # XOR handles holes; separate islands just add
            inside ^= Path(poly).contains_points(pts)
        block = inside.reshape(i1 - i0, SUBSAMPLES, j1 - j0, SUBSAMPLES).mean(axis=(1, 3))
        plane_frac[zk] = (i0, i1, j0, j1, block)
    for k, zk in enumerate(z):
        nearest = zp[np.argmin(np.abs(zp - zk))]
        if abs(nearest - zk) <= tol and nearest in plane_frac:
            i0, i1, j0, j1, block = plane_frac[nearest]
            frac[k, i0:i1, j0:j1] = np.maximum(frac[k, i0:i1, j0:j1], block)
    return frac


def resolve_bundles(files):
    """Follow dose -> plan -> structure set -> MR series, and label each bundle T1 or T2."""
    import pydicom
    by_uid, mr_desc = {}, {}
    for f in files:
        if f["modality"] == "MR":
            mr_desc[f["series_uid"]] = f["desc"].lower()
        else:
            ds = pydicom.dcmread(f["path"], stop_before_pixels=True)
            by_uid[str(ds.SOPInstanceUID)] = (f["modality"], f["path"], ds)
    bundles = []
    for uid, (mod, path, ds) in by_uid.items():
        if mod != "RTDOSE":
            continue
        b = {"dose": path, "plan": None, "struct": None, "mr": "?"}
        try:
            plan_uid = str(ds.ReferencedRTPlanSequence[0].ReferencedSOPInstanceUID)
            b["plan"] = by_uid[plan_uid][1]
            plan = by_uid[plan_uid][2]
            rs_uid = str(plan.ReferencedStructureSetSequence[0].ReferencedSOPInstanceUID)
            b["struct"] = by_uid[rs_uid][1]
            rs = by_uid[rs_uid][2]
            ser = str(rs.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
                      .RTReferencedSeriesSequence[0].SeriesInstanceUID)
            desc = mr_desc.get(ser)
            b["mr"] = "missing" if desc is None else ("T1" if desc.startswith("t1") else "T2" if desc.startswith("t2") else desc)
        except (AttributeError, IndexError, KeyError) as e:
            b["error"] = f"reference chain broken: {e!r}"[:160]
        bundles.append(b)
    labels = [b["mr"] for b in bundles]
    for b in bundles:                           # one MR series missing: label it by elimination
        if b["mr"] == "missing" and len(bundles) == 2:
            other = [l for l in labels if l != "missing"]
            if other in (["T1"], ["T2"]):
                b["mr"] = ("T2" if other[0] == "T1" else "T1") + "*"
    return bundles
