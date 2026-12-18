"""Shin et al. 2026 (Front Oncol, VS-SEG n=142) reproduction check.

Their pipeline: voxel DVH on NATIVE DICOM coordinates, no registration;
targets = ROI labeled TV *or* AN; Rx 12-13 Gy from RTPLAN; 1.0 mm dose grid.
Reported (their Table 2, n=142):
  target D95   mean 12.67 med 12.89 range 8.43-13.86 Gy
  target Dmean mean 11.29 med 11.51 range 6.04-12.98 Gy
  cochlea max  mean  5.12 med  4.38 range 1.72-12.74 Gy
  cochlea mean mean  3.10 med  2.83 range 1.11- 6.78 Gy

Variant A: masks exactly as delivered (RTSS native coords on dose grid,
           from validated post-fix v1 dose.npz).
Variant B: same masks after rigidly shifting DOSE by the measured per-patient
           dose->TV offset from the fixed-geometry probe (hypothetical
           alignment). One of the two must match their table.
"""
import glob
import json
import os

import numpy as np
import pydicom
from scipy import ndimage

DAT = '/workspace/vs-seg-dataset'
V1 = 'data/preprocessed/v1'

probe = {}
for line in open('data/audit/dose_offset_probe_fixfix.jsonl'):
    r = json.loads(line)
    probe[r['patient']] = r

# Rx from RTPLAN (embedded RTPlanSequence in RTDOSE), per patient
rx_map = {}
for f in glob.glob(DAT + '/*/DICOM/*'):
    ds = pydicom.dcmread(f, stop_before_pixels=True)
    if ds.get('Modality') != 'RTDOSE':
        continue
    pat = f.split('/')[-2]
    try:
        rx_map[pat] = float(ds.RTPlanSequence[0].DoseReferenceSequence[0]
                            .TargetPrescriptionDose)
    except Exception:
        pass

def dvh_stats(dv, tv, co):
    if tv is None or tv.sum() == 0:
        return None
    d_tv = dv[tv]
    out = dict(ntv=int(tv.sum()),
               d95=round(float(np.percentile(d_tv, 5)), 2),
               dmean=round(float(d_tv.mean()), 2))
    if co is not None and co.any():
        out['comax'] = round(float(dv[co].max()), 2)
        out['comean'] = round(float(dv[co].mean()), 2)
    else:
        out['comax'] = out['comean'] = None
    return out

A, B = [], []
for pat in sorted(os.listdir(V1)):
    f = f'{V1}/{pat}/dose.npz'
    if not os.path.exists(f):
        continue
    if 'rx' in probe.get(pat, {}):
        pass
    z = np.load(f)
    dv, tv, co = z['dose'], z['tv'].astype(bool), z['coch'].astype(bool)
    a = dvh_stats(dv, tv, co)
    if a is None:
        continue
    a['patient'] = pat
    a['rx'] = rx_map.get(pat)
    A.append(a)
    pr = probe.get(pat)
    if pr and pr.get('measurable'):
        # shift dose array so hot centroid lands on TV centroid:
        # probe gives dose-centroid minus tv-centroid in physical mm [x,y,z]
        # grid is RAS-oriented (z=slab axis? dose grid k-axis); array index
        # order of dose.npz: (k, iy, ix) with physical (x=-I -> col?, ...)
        # probe offsets are physical LPS->RAS; use known mapping from
        # dose_grid: i->x(col? ) — we reuse grid spacing and shift in k,j,i.
        dx, dy, dz = (float(pr['offset_mm'][k]) for k in range(3))
        sp = z['spacing'] if 'spacing' in z else (1.0, 1.0, 1.0)
        sh = (int(round(-dz / sp[0])), int(round(-dy / sp[1])), int(round(-dx / sp[2])))
        dvb = np.roll(dv, shift=sh, axis=(0, 1, 2))
        b = dvh_stats(dvb, tv, co)
        b['patient'] = pat
        b['rx'] = a['rx']
        B.append(b)

json.dump({'A_native': A, 'B_shifted': B},
          open('data/audit/shin_repro_native.json', 'w'), indent=0)

def summ(rows, key):
    v = np.array([r[key] for r in rows if r[key] is not None], float)
    return (len(v), v.mean(), np.median(v), v.min(), v.max())

for tag, rows in (('A native', A), ('B shifted', B)):
    print(f"\n== {tag} (n={len(rows)}) ==")
    for key, shin in (('d95', '12.67/12.89/8.43-13.86'),
                      ('dmean', '11.29/11.51/6.04-12.98'),
                      ('comax', '5.12/4.38/1.72-12.74'),
                      ('comean', '3.10/2.83/1.11-6.78')):
        n, m, md, lo, hi = summ(rows, key)
        print(f"{key:7s} n={n:3d} mean {m:6.2f} med {md:6.2f} range {lo:6.2f}-{hi:6.2f}   (Shin: {shin})")
    d95 = np.array([r['d95'] for r in rows])
    print(f"frac D95>=10: {(d95 >= 10).mean():.2f}")
