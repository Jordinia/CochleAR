"""Full coordinate/reference-frame chain trace for representative patients.

Prints, for MR(T1)/MR(T2)/RTSTRUCT/RTDOSE(/RTPLAN):
  SOP/Series/FrameOfReference UIDs, ImagePositionPatient,
  ImageOrientationPatient, PixelSpacing, slice spacing, GridFrameOffsetVector,
  NumberOfFrames, DimensionIndexSequence, ReferencedRTPlanSequence,
  ReferencedStructureSetSequence, RTSTRUCT frame-of-reference + referenced
  series, registration .tfm contents.
Also dumps the complete ROI-name ledger across the whole dataset.
"""
import glob
import os
import sys
import json
import numpy as np
import pydicom

import sys as _s
_s.path.insert(0, 'scripts')
import preprocess_v1 as _pp
DAT = _pp.IDC
PATS = sys.argv[1:] or ['VS-SEG-038', 'VS-SEG-005', 'VS-SEG-100', 'VS-SEG-177', 'VS-SEG-063']

def dump(pat):
    print(f"\n{'='*72}\n{pat}\n{'='*72}")
    for f in sorted(glob.glob(f'{DAT}/{pat}/**/*.dcm', recursive=True)):
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        m = ds.get('Modality', '?')
        if m == 'MR':
            ipp = ds.get('ImagePositionPatient')
            iop = ds.get('ImageOrientationPatient')
            ps = ds.get('PixelSpacing')
            sp = ds.get('SpacingBetweenSlices') or ds.get('SliceThickness')
            print(f"[MR ] sop={ds.SOPInstanceUID[:20]}.. series={ds.SeriesInstanceUID[:20]}.. "
                  f"ser-desc={ds.get('SeriesDescription','')!r}")
            print(f"      IPP={[round(float(v),2) for v in ipp]} IOP={[round(float(v),3) for v in iop]} "
                  f"PS={[round(float(v),3) for v in ps]} slice-sp={float(sp):.2f} "
                  f"rows={ds.Rows} cols={ds.Columns} ird={ds.get('ImageRotationDirection','absent')} "
                  f"vox-orient={ds.get('VolumeVolumeRelationshipDirection','absent')}")
            print(f"      FOV={ds.FrameOfReferenceUID[:20]}..")
        elif m == 'RTSTRUCT':
            print(f"[RTSS] sop={ds.SOPInstanceUID[:20]}.. FOV={ds.FrameOfReferenceUID[:20]}..")
            for frs in ds.get('StructureSetRTPauseFrameSequence', []) or []:
                pass
            for rf in ds.get('ReferencedFrameOfReferenceSequence', []):
                print(f"      refFOV={rf.FrameOfReferenceUID[:20]}..")
                for rs in rf.get('RTReferencedFrameOfReferenceSequence', []):
                    for rstudy in rs.get('RTReferencedStudySequence', []):
                        for rser in rstudy.get('RTReferencedSeriesSequence', []):
                            print(f"        refSeries={rser.SeriesInstanceUID[:20]}.. "
                                  f"contours-ref-ipp={[len(c.ContourData) // 3 for c in getattr(rser, 'ContourSequence', [])]}")
            names = [(r.ROINumber, getattr(r, "ROIName", "?"),
                      len([c for c in ds.ROIContourSequence if c.ReferencedROINumber == r.ROINumber]))
                     for r in ds.StructureSetROISequence]
            print(f"      ROIs: {names}")
        elif m == 'RTDOSE':
            gfo = ds.get('GridFrameOffsetVector', [])
            print(f"[RTDOSE] sop={ds.SOPInstanceUID[:20]}.. FOV={ds.FrameOfReferenceUID[:20]}..")
            print(f"      flat RTIMAGE: Rows={ds.get('Rows')} Cols={ds.get('Columns')} "
                  f"NumberOfFrames={ds.get('NumberOfFrames')} "
                  f"IOP={[round(float(v),2) for v in ds.get('ImageOrientationPatient', [])]}")
            print(f"      IPP={[round(float(v),2) for v in ds.get('ImagePositionPatient', [])]} "
                  f"PixelSpacing={[round(float(v),3) for v in ds.get('PixelSpacing', [])]}")
            if len(gfo):
                gfo = [float(v) for v in gfo]
                print(f"      GridFrameOffsetVector(3004,000C) n={len(gfo)} first={gfo[0]:.2f} "
                      f"last={gfo[-1]:.2f} spacing={gfo[1]-gfo[0]:.2f}")
            print(f"      RowDirectionCosines={ds.get('RowDirectionCosines','absent(default 1)')} "
                  f"ColumnDirectionCosines={ds.get('ColumnDirectionCosines','absent(default 1)')} "
                  f"PatientPosition={ds.get('PatientPosition','absent')}")
            print(f"      DoseUnits={ds.DoseUnits} DoseSummationType={ds.DoseSummationType} "
                  f"DoseType={ds.get('DoseType','?')} DoseGridScaling={ds.DoseGridScaling}")
            for p in ds.get('ReferencedRTPlanSequence', []):
                rp = p.ReferencedSOPInstanceUID
                print(f"      ReferencedRTPlan SOP={rp[:20]}..")
            try:
                for tdr in ds.RTPlanSequence:
                    for t in tdr.DoseReferenceSequence:
                        print(f"      embedded RTPlan DoseRef: target={t.get('TargetPrescriptionDose','?')} "
                              f"struct={t.get('ReferencedStructureSetSequence',[None])[0].ReferencedSOPInstanceUID[:16] if t.get('ReferencedStructureSetSequence') else '?'}")
            except Exception:
                pass
        elif m == 'RTPLAN':
            print(f"[RTPLAN] sop={ds.SOPInstanceUID[:20]}.. FOV={ds.FrameOfReferenceUID[:20]}..")
            for t in ds.get('TreatmentSequence', []):
                print(f"      PlanLabel={t.get('PlanLabel','')!r} "
                      f"Tolerance={t.get('ToleranceSet','')}")
                for dr in t.get('DoseReferenceSequence', []):
                    print(f"        DoseRef DoseType={dr.get('DoseReferenceType','')} "
                          f"Dose={dr.get('PrescribedDose','?')} "
                          f"targets={[getattr(x, 'ReferencedROINumber', '?') for x in dr.get('DoseReferenceTargetCoordinatesSequence', [])][:3]}")
                frac = t.get('FractionGroupSequence', [])
                for fg in frac:
                    print(f"        FractionGroup pattern={fg.get('FractionPatternSequence',[None])[0].get('NumberOfFractions','?')}x"
                          f"{fg.get('FractionPatternSequence',[None])[0].get('FractionTime','?')}Gy")
    for t in sorted(glob.glob(f'{DAT}/{pat}/**/*.tfm', recursive=True)) + sorted(glob.glob(f'/workspace/vs-seg-dataset/{pat}/*.tfm')):
        print(f"[TFM] {os.path.basename(t)}")
        print('  ' + open(t).read().strip().replace('\n', '\n  ')[:600])

for p in PATS:
    dump(p)

# ---- ROI name ledger over the whole dataset
print("\n" + "=" * 72 + "\nROI NAME LEDGER (all patients)\n" + "=" * 72)
ledger = {}
for pat in sorted(os.listdir(DAT)):
    fs = glob.glob(f'{DAT}/{pat}/**/*.dcm', recursive=True)
    for f in fs:
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except Exception:
            continue
        if ds.get('Modality') != 'RTSTRUCT':
            continue
        for r in ds.StructureSetROISequence:
            nm = getattr(r, "ROIName", "?").strip()
            ledger.setdefault(nm, []).append(pat)
for nm, pats in sorted(ledger.items(), key=lambda kv: -len(kv[1])):
    print(f"{len(pats):4d}  {nm!r}")
