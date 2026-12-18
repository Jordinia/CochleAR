#!/usr/bin/env python3
"""A2 pre-checks (three open items from the 2026-12-01 alignment findings).

1. ROTATION: after the verified per-patient translation, search small
   rotations about each physical axis and ask whether any rotation reduces
   the mean distance from hot voxels (>=0.6*Dmax) to the tumour surface by
   >1 mm over the translation-only alignment. If not, the dose field is
   rotation-consistent with MR and a single translation is sufficient.
2. TRIAGE: for the single-shift failures (resid >= 3 mm) collect diagnostics
   (hot-cluster count, dmax/Rx, tumour volume, hot-to-tv distance).
3. COCHLEAR SENSITIVITY: perturb the aligned dose by residual-scale random
   translations (1/2/3 mm, 12 draws each) and measure |delta cochlea mean|.

Uses the independent plastimatch pipeline (viewer_overlays.build), same as
align_dvh_check.py. Usage: a2_prechecks.py [N]   (N = first N measurable)
Output: data/audit/a2_prechecks.jsonl (+ summary on stdout).
"""
import json
import sys
import statistics as st

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, 'scripts')
import viewer_overlays as vo

AUD = 'data/audit'
rng = np.random.default_rng(20261201)
probe = {}
for line in open(f'{AUD}/dose_offset_probe_fixfix.jsonl'):
    r = json.loads(line)
    if r.get('offset_norm_mm') is not None:
        probe[r['patient']] = r
rx = {}
for r in json.load(open(f'{AUD}/rtplan_rx_private_full.json')):
    rx[r['pid']] = r['rx']
pats = sys.argv[1:] or sorted(probe)


def centroid_phys(mask, grid):
    idx = np.argwhere(mask)
    if not len(idx):
        return None
    c = idx.mean(0)[::-1]
    return np.array(grid.TransformIndexToPhysicalPoint(
        [int(round(v)) for v in c]), float)


def resample(img, ref, transform):
    return sitk.GetArrayFromImage(sitk.Resample(
        img, ref, transform, sitk.sitkLinear, 0.0))


def load_mask(sitk_masks, t1):
    return [sitk.GetArrayFromImage(sitk.Resample(
        m, t1, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0
        for m in sitk_masks]


out = open(f'{AUD}/a2_prechecks.jsonl', 'w')
rows = []
for pat in pats:
    try:
        t1n, dn, mask_paths = vo.build(pat)
    except Exception as e:
        print('SKIP', pat, str(e)[:70], flush=True)
        continue
    t1 = sitk.ReadImage(t1n)
    dose = sitk.ReadImage(dn)
    dv = resample(dose, t1, sitk.Transform())
    ms = [sitk.ReadImage(p) for p in mask_paths.values()]
    keys = list(mask_paths)
    arrs = load_mask(ms, t1)
    tv = None
    for k, a in zip(keys, arrs):
        if k in ('TV', 'AN', 'tv', 'an', 'Vol 2y') and a.any():
            tv = a if tv is None else (tv | a)
    co = None
    for k, a in zip(keys, arrs):
        if 'cochlea' in k.lower() and a.any():
            co = a if co is None else (co | a)
    if tv is None or co is None or dv.max() <= 0:
        print('SKIP', pat, 'missing tv/cochlea/dose', flush=True)
        continue
    dmax = float(dv.max())
    off = centroid_phys(tv, t1) - centroid_phys(dv >= 0.6 * dmax, t1)

    d2 = sitk.GetImageFromArray(dv)
    d2.CopyInformation(t1)
    ctr = np.array(t1.TransformContinuousIndexToPhysicalPoint(
        [(s - 1) / 2.0 for s in reversed(t1.GetSize())]), float)

    def apply(transform):
        return resample(d2, t1, transform)

    tv_img = sitk.GetImageFromArray(tv.astype(np.uint8))
    tv_img.CopyInformation(t1)
    sd = sitk.GetArrayFromImage(sitk.SignedMaurerDistanceMap(
        tv_img, False, False, True))         # mm, 0 on surface

    # --- translation baseline -------------------------------------------
    dvr = apply(sitk.TranslationTransform(3, [float(v) for v in off]))
    hot = dvr >= 0.6 * dvr.max()
    resid = float(np.linalg.norm(centroid_phys(tv, t1)
                                 - centroid_phys(hot, t1)))
    hot_surf = float(sd[hot].mean())
    # hot cluster count in the *shifted* dose (numpy 6-connectivity BFS)
    def clusters(m):
        lab, cur = np.zeros(m.shape, np.int32), 0
        from collections import deque
        for i in np.argwhere(m):
            t = tuple(i)
            if lab[t]:
                continue
            cur += 1
            q = deque([t])
            lab[t] = cur
            while q:
                z, y, x = q.popleft()
                for dz in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            n = (z + dz, y + dy, x + dx)
                            if (0 <= n[0] < m.shape[0] and
                                    0 <= n[1] < m.shape[1] and
                                    0 <= n[2] < m.shape[2] and
                                    not lab[n] and m[n]):
                                lab[n] = cur
                                q.append(n)
        return cur

    nh = clusters(dvr >= 0.6 * dvr.max())
    rxx = rx.get(pat)

    # --- rotation search: +-15 deg about x/y/z in 5 deg steps -----------
    rot_best = {}
    for ax in range(3):
        best = (hot_surf, 0.0)
        for ang in (-15, -10, -5, 5, 10, 15):
            t = sitk.Euler3DTransform()
            t.SetCenter([float(c) for c in ctr])
            e = [0.0, 0.0, 0.0]
            e[ax] = np.deg2rad(ang)
            t.SetRotation(*e)
            t.SetTranslation([float(v) for v in off])
            dr = apply(t)
            hm = dr >= 0.6 * dr.max()
            m = sd[hm].mean()
            if m < best[0]:
                best = (float(m), float(ang))
        rot_best['x' if ax == 0 else 'y' if ax == 1 else 'z'] = dict(
            best_deg=best[1], mean_surf_mm=round(best[0], 2))
    row = dict(patient=pat, resid_mm=round(resid, 2),
               hot_surf_mm=round(hot_surf, 2), hot_clusters=nh,
               dmax=round(dmax, 1), rx=rxx,
               dmax_rx=round(dmax / rxx, 2) if rxx else None,
               tv_vol_mm3=int(tv.sum() * np.prod(t1.GetSpacing())),
               rot=rot_best)

    # --- cochlear sensitivity: residual-scale perturbations --------------
    if co is not None:
        com0 = float(dvr[co].mean())
        sens = {}
        for eps in (1.0, 2.0, 3.0):
            dels = []
            for _ in range(12):
                d = rng.normal(size=3)
                d /= np.linalg.norm(d)
                d *= eps
                da = apply(sitk.TranslationTransform(
                    3, [float(v) for v in off - d]))
                dels.append(abs(float(da[co].mean()) - com0))
            sens[f'eps{eps:g}'] = dict(med=round(st.median(dels), 3),
                                       p95=round(float(np.percentile(dels, 95)), 3))
        row.update(co_mean0=round(com0, 2), co_sens=sens)
    rows.append(row)
    out.write(json.dumps(row) + '\n')
    out.flush()
    print(json.dumps({k: row[k] for k in
                      ('patient', 'resid_mm', 'hot_surf_mm', 'hot_clusters')}),
          flush=True)
out.close()

# ---------------- summary -------------------------------------------------
if rows:
    print(f'\n== A2 pre-checks n={len(rows)} ==')
    ok = [r for r in rows if r['resid_mm'] < 3]
    fail = [r for r in rows if r['resid_mm'] >= 3]
    print(f'single-shift ok={len(ok)} fail={len(fail)}')
    print('FAILURES:')
    for r in fail:
        print(' ', r['patient'], 'resid', r['resid_mm'], 'clusters',
              r['hot_clusters'], 'dmax/Rx', r['dmax_rx'], 'dmax', r['dmax'])
    best = [abs(v['best_deg']) for r in rows for v in r['rot'].values()]
    gain = [(r['rot'][a]['mean_surf_mm'], r['hot_surf_mm'])
            for r in rows for a in 'xyz']
    impr = [g[1] - g[0] for g in gain]
    big = [(r['patient'], a, r['rot'][a])
           for r in rows for a in 'xyz'
           if r['hot_surf_mm'] - r['rot'][a]['mean_surf_mm'] > 1.0]
    print(f'rotation: max |best angle| over all = {max(best)} deg; '
          f'mean surface gain med {st.median(impr):.2f} mm '
          f'(noise floor), {len(big)} axis-patient cases gain >1 mm')
    for b in big[:12]:
        print('  ROT?', b)
    for eps in ('eps1', 'eps2', 'eps3'):
        m = [r['co_sens'][eps]['med'] for r in rows if 'co_sens' in r]
        p = [r['co_sens'][eps]['p95'] for r in rows if 'co_sens' in r]
        print(f'cochlea |dMean| @{eps[-1]}mm: med {st.median(m):.3f} Gy, '
              f'p95 {st.median(p):.3f} Gy (per-pt med then cohort med)')
