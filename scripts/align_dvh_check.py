#!/usr/bin/env python3
"""Verified centroid-alignment DVH test (independent plastimatch pipeline).
Roll dose so that the 0.6*Dmax hot-region centroid coincides with the tumour
centroid (SimpleITK TranslationTransform in physical space — no hand-rolled
index mappings), VERIFY residual centroid distance, then compute TV
D95/Dmean + cochlea Dmean. Compare against Shin et al. reported values.
Usage: align_dvh_check.py [PATIENT ...]  (default: all fixfix-measurable)"""
import json
import statistics as st
import sys

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, 'scripts')
import viewer_overlays as vo

AUD = 'data/audit'
probe = {}
for line in open(f'{AUD}/dose_offset_probe_fixfix.jsonl'):
    r = json.loads(line)
    if r.get('offset_norm_mm') is not None:
        probe[r['patient']] = r
pats = sys.argv[1:] or sorted(probe)


def centroid_phys(mask, grid):
    idx = np.argwhere(mask)
    if not len(idx):
        return None
    c = idx.mean(0)[::-1]          # array (z,y,x) -> index (x,y,z)
    return np.array(grid.TransformIndexToPhysicalPoint(
        [int(round(v)) for v in c]), float)


out = []
for pat in pats:
    try:
        t1n, dn, masks = vo.build(pat)
    except Exception as e:
        print('SKIP', pat, str(e)[:70], flush=True)
        continue
    t1 = sitk.ReadImage(t1n)
    dv = sitk.GetArrayFromImage(sitk.Resample(
        sitk.ReadImage(dn), t1, sitk.Transform(), sitk.sitkLinear, 0.0))

    def load(key):
        if key not in masks:
            return None
        m = sitk.ReadImage(masks[key])
        return sitk.GetArrayFromImage(sitk.Resample(
            m, t1, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0

    tv = None
    for key in ('TV', 'AN', 'tv', 'an', 'Vol 2y'):
        m = load(key)
        if m is not None and m.any():
            tv = m if tv is None else (tv | m)
    co = load('Cochlea')
    if tv is None:
        co = load('cochlea')
    if tv is None or not tv.any() or dv.max() <= 0:
        print('SKIP', pat, 'no tv or dose', flush=True)
        continue
    dmax = dv.max()
    off = centroid_phys(tv, t1) - centroid_phys(dv >= 0.6 * dmax, t1)
    d2 = sitk.GetImageFromArray(dv)
    d2.CopyInformation(t1)
    dvr = sitk.GetArrayFromImage(sitk.Resample(
        d2, t1, sitk.TranslationTransform(3, [float(v) for v in off]),
        sitk.sitkLinear, 0.0))
    resid = float(np.linalg.norm(centroid_phys(tv, t1)
                                 - centroid_phys(dvr >= 0.6 * dvr.max(), t1)))
    v = np.sort(dvr[tv])[::-1]
    d95 = float(v[int(0.95 * len(v)) - 1])
    row = dict(patient=pat, pre_off=round(float(probe.get(pat, {}).get(
                   'offset_norm_mm', np.linalg.norm(off))), 1),
               resid_mm=round(resid, 2), d95=round(d95, 2),
               dmean=round(float(dvr[tv].mean()), 2),
               dmax=round(float(dvr.max()), 1))
    if co is not None and co.any():
        row.update(co_mean=round(float(dvr[co].mean()), 2),
                   co_max=round(float(dvr[co].max()), 2))
    out.append(row)
    print(json.dumps(row), flush=True)

json.dump(out, open(f'{AUD}/align_dvh_verified.json', 'w'), indent=1)
print(f'\n== centroid-aligned DVH (verified residual) n={len(out)} ==')
for k in ('pre_off', 'resid_mm', 'd95', 'dmean', 'co_mean', 'co_max'):
    v = [r[k] for r in out if k in r]
    if v:
        print(f'{k}: n={len(v)} med={st.median(v):.2f} mean={st.fmean(v):.2f} '
              f'min={min(v):.2f} max={max(v):.2f}')
print('frac D95>=10:', round(sum(1 for r in out if r['d95'] >= 10)
                              / max(1, len(out)), 3))
print('Shin 2026:      D95 med 12.89 (8.43-13.86) | cochlea mean med 2.83 '
      '(1.11-6.78)')
