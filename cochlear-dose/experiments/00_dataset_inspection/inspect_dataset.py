#!/usr/bin/env python3
"""Inventory of the VS-SEG download, before any analysis.

Reads DICOM headers only (no pixel data) and answers:
  - how the patient folders are laid out
  - which series each patient has (MR, RTSTRUCT, RTPLAN, RTDOSE) and how they pair up
  - which ROI names exist (tumour and cochlea aliases)
  - what the dose grids look like
  - which Python packages are installed

Writes series.csv (one row per series) and prints a short summary to paste back.
"""
import argparse
import collections
import csv
import importlib
import json
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor

PACKAGES = ["pydicom", "numpy", "scipy", "SimpleITK", "skimage", "matplotlib", "pandas", "nibabel"]


def is_dicom(path):
    try:
        with open(path, "rb") as f:
            f.seek(128)
            return f.read(4) == b"DICM"
    except OSError:
        return False


def read_header(path):
    import pydicom

    row = {"path": path}
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
    except Exception as e:  # report unreadable files instead of stopping the job
        row["error"] = repr(e)[:200]
        return row

    def g(key):
        return str(getattr(ds, key, ""))

    row.update(
        modality=g("Modality"),
        patient_id=g("PatientID"),
        series_uid=g("SeriesInstanceUID"),
        series_desc=g("SeriesDescription"),
        frame_uid=g("FrameOfReferenceUID"),
    )
    mod = row["modality"]
    if mod == "RTSTRUCT":
        roi_by_num = {int(r.ROINumber): str(r.ROIName) for r in getattr(ds, "StructureSetROISequence", [])}
        n_contours = {}
        for rc in getattr(ds, "ROIContourSequence", []):
            name = roi_by_num.get(int(rc.ReferencedROINumber), "?")
            n_contours[name] = len(getattr(rc, "ContourSequence", None) or [])
        row["roi_contours"] = json.dumps(n_contours)
        refs = [str(f.FrameOfReferenceUID) for f in getattr(ds, "ReferencedFrameOfReferenceSequence", [])]
        row["frame_uid"] = row["frame_uid"] or "|".join(refs)
    elif mod == "RTDOSE":
        gfov = getattr(ds, "GridFrameOffsetVector", None)
        step = f"{float(gfov[1]) - float(gfov[0]):.3f}" if gfov is not None and len(gfov) > 1 else ""
        row.update(
            grid=f"{g('Columns')}x{g('Rows')}x{g('NumberOfFrames')}",
            spacing=f"{g('PixelSpacing')} step {step}",
            orientation=g("ImageOrientationPatient"),
            dose_units=g("DoseUnits"),
            dose_sum=g("DoseSummationType"),
            dose_scaling=g("DoseGridScaling"),
        )
    elif mod == "RTPLAN":
        rx = []
        for dr in getattr(ds, "DoseReferenceSequence", None) or []:
            for key in ("TargetPrescriptionDose", "DeliveryMaximumDose", "TargetMinimumDose"):
                v = getattr(dr, key, None)
                if v is not None:
                    rx.append(f"{key}={v}")
        row["rx"] = "|".join(rx)
    elif mod == "MR":
        row.update(
            grid=f"{g('Columns')}x{g('Rows')}",
            spacing=f"{g('PixelSpacing')} thick {g('SliceThickness')}",
        )
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder holding one sub-folder per patient")
    ap.add_argument("--out", required=True, help="folder for series.csv")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("== Environment")
    print("python", platform.python_version(), sys.executable)
    for name in PACKAGES:
        try:
            m = importlib.import_module(name)
            print(f"  {name:11s} {getattr(m, '__version__', 'installed')}")
        except Exception:
            print(f"  {name:11s} MISSING")

    patients = sorted(d for d in os.listdir(args.data) if os.path.isdir(os.path.join(args.data, d)))
    print(f"\n== Layout\npatient folders: {len(patients)}  (first: {patients[:3]}, last: {patients[-2:]})")
    top_files = sorted(f for f in os.listdir(args.data) if os.path.isfile(os.path.join(args.data, f)))
    print("files directly in dataset folder:", top_files[:20])

    dicom_paths, other = [], collections.Counter()
    other_examples = collections.defaultdict(list)
    for p in patients:
        for root, _, files in os.walk(os.path.join(args.data, p)):
            for f in files:
                full = os.path.join(root, f)
                if is_dicom(full):
                    dicom_paths.append(full)
                else:
                    ext = os.path.splitext(f)[1].lower() or "(none)"
                    other[ext] += 1
                    if len(other_examples[ext]) < 3:
                        other_examples[ext].append(os.path.relpath(full, args.data))
    print(f"DICOM files: {len(dicom_paths)}")
    print("non-DICOM files by extension:", dict(other))
    for ext, ex in other_examples.items():
        print(f"  {ext} e.g. {ex}")

    # folder tree of the first patient, with file counts per folder
    first = os.path.join(args.data, patients[0])
    print(f"\n== Folder tree of {patients[0]} (files per folder)")
    for root, dirs, files in sorted(os.walk(first)):
        depth = os.path.relpath(root, first).count(os.sep) + (0 if root == first else 1)
        print(f"{'  ' * depth}{os.path.basename(root) or root}/  [{len(files)} files] {sorted(files)[:2]}")

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(read_header, dicom_paths, chunksize=200))

    errors = [r for r in rows if "error" in r]
    print(f"\nunreadable DICOM files: {len(errors)}", [os.path.relpath(r['path'], args.data) for r in errors[:5]])

    # one row per series
    series = {}
    for r in rows:
        if "error" in r:
            continue
        patient = os.path.relpath(r["path"], args.data).split(os.sep)[0]
        key = (patient, r["series_uid"])
        if key not in series:
            s = dict(r)
            s["patient_folder"] = patient
            s["n_files"] = 0
            s["folder"] = os.path.relpath(os.path.dirname(r["path"]), args.data)
            series[key] = s
        series[key]["n_files"] += 1
    fields = ["patient_folder", "patient_id", "modality", "series_desc", "n_files", "folder", "path",
              "series_uid", "frame_uid", "grid", "spacing", "orientation", "dose_units", "dose_sum",
              "dose_scaling", "rx", "roi_contours"]
    out_csv = os.path.join(args.out, "series.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in sorted(series.values(), key=lambda s: (s["patient_folder"], s["modality"], s["series_desc"])):
            w.writerow(s)
    print("wrote", out_csv)

    by_patient = collections.defaultdict(list)
    for s in series.values():
        by_patient[s["patient_folder"]].append(s)

    print("\n== Series per patient (modality counts -> number of patients)")
    combo = collections.Counter(
        json.dumps(dict(sorted(collections.Counter(s["modality"] for s in v).items()))) for v in by_patient.values())
    for k, n in combo.most_common():
        print(f"  {k}: {n}")

    print("\n== Series descriptions by modality (top 8 each)")
    for mod in ("MR", "RTSTRUCT", "RTPLAN", "RTDOSE"):
        c = collections.Counter(s["series_desc"] for s in series.values() if s["modality"] == mod)
        print(f"  {mod}: {c.most_common(8)}")

    print("\n== ROI names (number of patients with each, top 40)")
    roi_pat = collections.Counter()
    for v in by_patient.values():
        names = set()
        for s in v:
            if s["modality"] == "RTSTRUCT" and s.get("roi_contours"):
                names.update(json.loads(s["roi_contours"]).keys())
        roi_pat.update(names)
    print("  ", roi_pat.most_common(40))

    print("\n== RTDOSE grids")
    for key in ("grid", "spacing", "orientation", "dose_units", "dose_sum"):
        c = collections.Counter(s.get(key, "") for s in series.values() if s["modality"] == "RTDOSE")
        print(f"  {key}: {c.most_common(6)}")

    print("\n== RTPLAN prescription fields (top 8)")
    c = collections.Counter(s.get("rx", "") for s in series.values() if s["modality"] == "RTPLAN")
    print("  ", c.most_common(8))

    print("\n== Frame-of-reference pairing: does each RTDOSE share a frame with an RTSTRUCT and an MR?")
    pairing = collections.Counter()
    for v in by_patient.values():
        for d in (s for s in v if s["modality"] == "RTDOSE"):
            has_struct = any(s["modality"] == "RTSTRUCT" and d["frame_uid"] in s["frame_uid"].split("|") for s in v)
            mr = [s["series_desc"] for s in v if s["modality"] == "MR" and s["frame_uid"] == d["frame_uid"]]
            pairing[(has_struct, len(mr))] += 1
    for (has_struct, n_mr), n in sorted(pairing.items()):
        print(f"  RTDOSE with matching RTSTRUCT={has_struct}, matching MR series={n_mr}: {n}")

    example = by_patient[patients[0]] if patients[0] in by_patient else next(iter(by_patient.values()))
    print(f"\n== Example patient {example[0]['patient_folder']}")
    for s in sorted(example, key=lambda s: s["modality"]):
        extra = s.get("roi_contours") or s.get("rx") or s.get("grid") or ""
        print(f"  {s['modality']:8s} {s['series_desc'][:40]:40s} files={s['n_files']:4d} "
              f"frame=..{s['frame_uid'][-8:]} {extra[:160]}")


if __name__ == "__main__":
    main()
