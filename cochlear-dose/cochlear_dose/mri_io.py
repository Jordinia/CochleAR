"""Moved unchanged from experiments/03_aperture_fluid/aperture_check.py.

The code below is a character-for-character copy of the original definitions; only imports were added."""

import math
import numpy as np
import os
from cochlear_dose.dicom_io import TUMOUR_NAMES


CROP_MARGIN_MM = 20.0      # crop around the cochlea; all features live within ~10 mm of it


FLUID_PERCENTILE = 99.0    # patient's fluid level = this percentile of T2 in the crop


def load_mr(folder):
    """MR series as (z, y, x) float32 with z ascending, plus x0, y0, z, dr, dc, dz. Axial only."""
    import pydicom
    slices = []
    for f in sorted(os.listdir(folder)):
        p = os.path.join(folder, f)
        if not os.path.isfile(p) or f == "LICENSE":
            continue
        try:
            ds = pydicom.dcmread(p)
        except Exception:
            continue
        if hasattr(ds, "ImagePositionPatient") and hasattr(ds, "pixel_array"):
            slices.append(ds)
    if not slices:
        raise ValueError(f"no image slices in {folder}")
    iop = np.array(slices[0].ImageOrientationPatient, float)
    if np.abs(iop - [1, 0, 0, 0, 1, 0]).max() > 1e-3:
        raise ValueError(f"non-axial MR {iop}")
    slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))
    z = np.array([float(s.ImagePositionPatient[2]) for s in slices])
    arr = np.stack([s.pixel_array.astype(np.float32) * float(getattr(s, "RescaleSlope", 1) or 1)
                    + float(getattr(s, "RescaleIntercept", 0) or 0) for s in slices])
    x0, y0 = (float(v) for v in slices[0].ImagePositionPatient[:2])
    dr, dc = (float(v) for v in slices[0].PixelSpacing)
    dz = float(np.median(np.diff(z))) if len(z) > 1 else float(getattr(slices[0], "SliceThickness", 1.0))
    return arr, x0, y0, z, dr, dc, dz


def crop(arr, x0, y0, z, dr, dc, pts, margin):
    """Crop the volume to the bounding box of `pts` (N x 3, mm) plus a margin."""
    lo, hi = pts.min(axis=0) - margin, pts.max(axis=0) + margin
    j0 = max(int(math.floor((lo[0] - x0) / dc)), 0)
    j1 = min(int(math.ceil((hi[0] - x0) / dc)) + 1, arr.shape[2])
    i0 = max(int(math.floor((lo[1] - y0) / dr)), 0)
    i1 = min(int(math.ceil((hi[1] - y0) / dr)) + 1, arr.shape[1])
    k = np.where((z >= lo[2]) & (z <= hi[2]))[0]
    if j1 <= j0 or i1 <= i0 or len(k) == 0:
        raise ValueError("cochlea outside the MR volume")
    k0, k1 = k.min(), k.max() + 1
    return arr[k0:k1, i0:i1, j0:j1], x0 + j0 * dc, y0 + i0 * dr, z[k0:k1]


def pick_struct(files):
    """T2-frame structure set with tumour + cochlea contours, and the folder of its MR series.
    Falls back to the T1 frame (then fluid features are left empty)."""
    import pydicom
    mr = {f["series_uid"]: f for f in files if f["modality"] == "MR"}
    found = {}
    for f in files:
        if f["modality"] != "RTSTRUCT":
            continue
        rs = pydicom.dcmread(f["path"], stop_before_pixels=True)
        try:
            ser = str(rs.ReferencedFrameOfReferenceSequence[0].RTReferencedStudySequence[0]
                      .RTReferencedSeriesSequence[0].SeriesInstanceUID)
        except (AttributeError, IndexError):
            continue
        if ser not in mr:
            continue
        names = {str(r.ROIName).lower() for r in rs.StructureSetROISequence}
        if not (names & TUMOUR_NAMES and any(n.startswith("cochlea") for n in names)):
            continue
        seq = "T2" if mr[ser]["desc"].lower().startswith("t2") else "T1"
        found.setdefault(seq, (f["path"], os.path.dirname(mr[ser]["path"]), mr[ser]["desc"]))
    if "T2" in found:
        return ("T2",) + found["T2"]
    if "T1" in found:
        return ("T1",) + found["T1"]
    raise ValueError("no structure set with tumour + cochlea that points to an MR series here")
