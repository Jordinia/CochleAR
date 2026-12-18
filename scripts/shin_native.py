"""Shin-native reproduction on the NATIVE dose grid (no resampling).

Replicates Shin et al. 2026's stated method: RTSTRUCT contours rasterized in
native DICOM coordinates directly onto the RTDOSE grid, voxel DVH, no
registration. Targets = TV or AN (their paper: 'labeled as tumor volume or
acoustic neuroma'). Two variants:
  A native  : as delivered
  B shifted : dose rolled by the measured per-patient dose->TV offset
              (fixed-geometry probe, T1 frame; applied to native grid)
Plus cohort-level TV alias audit (item 4): which alias each patient needs.
"""
import glob
import json
import os
import sys

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, 'scripts')
import preprocess_v1 as pp


def load_native(pat):
    rtss_f = pp.rt_files_by_mod(pat, 'RTSTRUCT', 'T1')
    dose_f = pp.rt_files_by_mod(pat, 'RTDOSE', 'T1')
    if not rtss_f or not dose_f:
        return None
    ds_d = pydicom.dcmread(dose_f[0])
    g = pp.dose_grid(ds_d)
    dv = pp.dose_array(ds_d, g)
    rx = pp.rtplan_rx(dose_f[0]) if False else None
    return ds_d, g, dv


def dvh(dv, mask):
    v = dv[mask]
    if v.size == 0:
        return None
    return dict(n=int(v.size), d95=round(float(np.percentile(v, 5)), 2),
                dmean=round(float(v.mean()), 2), dmax=round(float(v.max()), 2))


probe = {}
for line in open('data/audit/dose_offset_probe_fixfix.jsonl'):
    r = json.loads(line)
    probe[r['patient']] = r

A, B, aliases = [], [], []
pats = sorted(json.load(open('data/audit/core_cohort_v1_1_strict.json'))['patients']
              if isinstance(json.load(open('data/audit/core_cohort_v1_1_strict.json')), dict)
              else json.load(open('data/audit/core_cohort_v1_1_strict.json')))
for pat in pats:
    try:
        loaded = load_native(pat)
        if loaded is None:
            continue
        ds_d, g, dv = loaded
        rtss = pydicom.dcmread(pp.rt_files_by_mod(pat, 'RTSTRUCT', 'T1')[0])
        names = {r.ROINumber: getattr(r, 'ROIName', '').strip()
                 for r in rtss.StructureSetROISequence}
        alias = 'tv' if any(n.lower() == 'tv' for n in names.values()) else \
                ('an' if any(n.lower() == 'an' for n in names.values()) else
                 ('vol 2y' if any(n.lower() == 'vol 2y' for n in names.values()) else 'none'))
        aliases.append((pat, alias, sorted({n for n in names.values()})))
        roi_map = {'tv': 1, 'an': 1, 'vol 2y': 1, 'cochlea': 2}
        lab, stat = pp.rasterize_rtstruct(rtss, roi_map, g)
        tv, co = lab == 1, lab == 2
        a = dvh(dv, tv)
        if a is None:
            continue
        ac = dvh(dv, co)
        a.update(patient=pat, alias=alias,
                 comax=(ac or {}).get('dmax'), comean=(ac or {}).get('dmean'))
        A.append(a)
        pr = probe.get(pat)
        if pr and pr.get('offset_norm_mm') is not None:
            off = np.array(pr['offset_mm'], float)   # LPS mm, TV - iso
            Minv = np.linalg.inv(g['M'])
            sh = np.rint(Minv @ off).astype(int)      # index shift for dose
            dvb = np.roll(dv, shift=tuple(sh), axis=(0, 1, 2))
            b = dvh(dvb, tv)
            bc = dvh(dvb, co)
            b.update(patient=pat, alias=alias,
                     comax=(bc or {}).get('dmax'), comean=(bc or {}).get('dmean'))
            B.append(b)
    except Exception as e:
        print('ERR', pat, str(e)[:80], flush=True)
        continue

json.dump(aliases, open('data/audit/tv_alias_ledger.json', 'w'), indent=1)
json.dump({'A_native': A, 'B_shifted': B},
          open('data/audit/shin_repro_native.json', 'w'), indent=0)

from collections import Counter
print('alias counts:', Counter(a for _, a, _ in aliases))
for tag, rows in (('A native', A), ('B shifted', B)):
    print(f"\n== {tag} (n={len(rows)}) ==")
    for key, shin in (('d95', '12.67/12.89/8.43-13.86'),
                      ('dmean', '11.29/11.51/6.04-12.98'),
                      ('comax', '5.12/4.38/1.72-12.74'),
                      ('comean', '3.10/2.83/1.11-6.78')):
        v = np.array([r[key] for r in rows if r.get(key) is not None], float)
        if len(v) == 0:
            print(key, 'none'); continue
        print(f"{key:7s} n={len(v):3d} mean {v.mean():6.2f} med {np.median(v):6.2f} "
              f"range {v.min():6.2f}-{v.max():6.2f}   (Shin: {shin})")
    d95 = np.array([r['d95'] for r in rows])
    print(f"frac D95>=10: {(d95 >= 10).mean():.2f}")
