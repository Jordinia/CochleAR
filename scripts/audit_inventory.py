#!/usr/bin/env python3
"""WS5 patient-level completeness audit for TCIA vestibular_schwannoma_seg (IDC mirror).
Read-only. Writes inventory.json + inventory.csv to data/audit/.
"""
import json, os, sys, collections
import pydicom
from pydicom.uid import UID

ROOT = "data/idc/vestibular_schwannoma_seg"
OUT = "data/audit"
os.makedirs(OUT, exist_ok=True)

def safe(ds, kw, default=None):
    try:
        v = getattr(ds, kw, default)
        if isinstance(v, pydicom.multival.MultiValue):
            v = [str(x) for x in v]
        elif isinstance(v, (float, int, str, bytes, UID)):
            v = v.decode() if isinstance(v, bytes) else v
        else:
            v = str(v)
        return v
    except Exception:
        return default

inv = {}
roi_names_global = collections.Counter()
errors = []

for pat in sorted(os.listdir(ROOT)):
    pdir = os.path.join(ROOT, pat)
    if not os.path.isdir(pdir):
        continue
    rec = {
        "patient": pat,
        "mr_series": {},     # uid -> info
        "rtstruct": [],      # list of dicts
        "rtdose": [],
        "rtplan": [],
    }
    for dirpath, _, files in os.walk(pdir):
        for f in files:
            if not f.endswith(".dcm"):
                continue
            path = os.path.join(dirpath, f)
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True, force=True)
            except Exception as e:
                errors.append((pat, path, repr(e)))
                continue
            mod = safe(ds, "Modality", "?")
            suid = safe(ds, "SeriesInstanceUID", "?")
            if mod == "MR":
                s = rec["mr_series"].setdefault(suid, {
                    "desc": safe(ds, "SeriesDescription"),
                    "seq": safe(ds, "SequenceName"),
                    "n_slices": 0,
                    "rows": safe(ds, "Rows"), "cols": safe(ds, "Columns"),
                    "pixspacing": safe(ds, "PixelSpacing"),
                    "slice thick": safe(ds, "SliceThickness"),
                    "contrast": safe(ds, "ContrastBolusAgent"),
                    "manuf": safe(ds, "Manufacturer"), "model": safe(ds, "ManufacturersModelName"),
                    "study_desc": safe(ds, "StudyDescription"),
                })
                s["n_slices"] += 1
            elif mod == "RTSTRUCT":
                rois = []
                try:
                    for r in ds.StructureSetROISequence:
                        rois.append(r.ROIName)
                except Exception:
                    pass
                ngeom = 0
                try:
                    ngeom = len(ds.ROIContourSequence)
                except Exception:
                    pass
                rec["rtstruct"].append({"series": suid, "label": safe(ds, "StructureSetLabel"),
                                        "study": safe(ds, "StructureSetStudy"), "rois": rois, "n_roi_geom": ngeom,
                                        "frame_ref": safe(ds, "FrameOfReferenceUID")})
                roi_names_global.update(rois)
            elif mod == "RTDOSE":
                rec["rtdose"].append({"series": suid, "label": safe(ds, "DoseLabel"),
                                      "sumtype": safe(ds, "DoseSummationType"),
                                      "units": safe(ds, "DoseUnits"),
                                      "scaling": safe(ds, "DoseGridScaling"),
                                      "grid": safe(ds, "NumberOfGridPoints"),
                                      "grid_off": safe(ds, "GridFrameOffsetVector"),
                                      "orientation": safe(ds, "ImageOrientationPatient"),
                                      "pos": safe(ds, "ImagePositionPatient"),
                                      "frame_ref": safe(ds, "FrameOfReferenceUID")})
            elif mod == "RTPLAN":
                nbeams = niso = 0
                try:
                    nbeams = len(ds.BeamSequence)
                except Exception:
                    pass
                try:
                    niso = len(ds.FractionGroupSequence[0].ReferencedBeamSequence)
                except Exception:
                    pass
                fx = None
                try:
                    fx = safe(ds.FractionGroupSequence[0], "FractionGroupNumber")
                except Exception:
                    pass
                rx = safe(ds, "PlanLabel")
                rec["rtplan"].append({"series": suid, "label": rx, "n_beams": nbeams,
                                      "n_fractions": len(ds.FractionGroupSequence) if "FractionGroupSequence" in ds else fx,
                                      "frame_ref": safe(ds, "FrameOfReferenceUID")})
    inv[pat] = rec

with open(os.path.join(OUT, "inventory.json"), "w") as fh:
    json.dump(inv, fh, indent=1, default=str)
with open(os.path.join(OUT, "roi_names_global.json"), "w") as fh:
    json.dump(dict(roi_names_global), fh, indent=1)
with open(os.path.join(OUT, "read_errors.json"), "w") as fh:
    json.dump(errors[:200], fh, indent=1)

print("patients:", len(inv), "| read errors:", len(errors))
print("global ROI names:", dict(roi_names_global))
