#!/usr/bin/env python3
"""Render axial/coronal/sagittal overlays for one patient using ONLY
plastimatch (RTSTRUCT+RTDOSE+MR) + SimpleITK resampling + matplotlib.
Usage: viewer_render1.py PATIENT"""
import glob
import os
import subprocess
import sys

import numpy as np
import SimpleITK as sitk
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PM = '/opt/data/home/.local/bin/plastimatch'
IDC = 'data/idc/vestibular_schwannoma_seg'
OUT = 'data/audit/viewer_overlays'
pat = sys.argv[1]
o = f'{OUT}/{pat}'
os.makedirs(o, exist_ok=True)

import csv as _csv
MODMAP = {}
for row in _csv.DictReader(open('data/supplementary/DirectoryNamesMappingModality.csv')):
    uid = row['Classic Directory Name'].rstrip('/').split('/')[-1]
    MODMAP[uid] = row['Modality']


def sdir(modality, tag='T1'):
    out = []
    for d in glob.glob(f'{IDC}/{pat}/**/{modality}_*', recursive=True):
        uid = os.path.basename(d).split('_')[-1]
        if MODMAP.get(uid, '').startswith(tag):
            out.append(d)
    return out


t1d = sdir('MR')[0]
dose_f = glob.glob((sdir('RTDOSE') or glob.glob(f'{IDC}/{pat}/**/RTDOSE_*'))[0] + '/*.dcm')[0]
rtss_f = glob.glob((sdir('RTSTRUCT') or glob.glob(f'{IDC}/{pat}/**/RTSTRUCT_*'))[0] + '/*.dcm')[0]

t1n, dn = f'{o}/t1.nii.gz', f'{o}/dose_pm.nii.gz'
for cmd in ([PM, 'convert', '--input', t1d, '--output-img', t1n],
            [PM, 'convert', '--input', dose_f, '--output-dose-img', dn]):
    if not os.path.exists(cmd[-1]):
        subprocess.run(cmd, check=True, capture_output=True)
sdir_out = f'{o}/structs'
if not glob.glob(sdir_out + '/*.mha'):
    os.makedirs(sdir_out, exist_ok=True)
    subprocess.run([PM, 'convert', '--input', rtss_f, '--output-prefix', sdir_out],
                   check=True, capture_output=True)

t1 = sitk.ReadImage(t1n)
dose = sitk.ReadImage(dn)
dd = sitk.GetArrayFromImage(sitk.Resample(dose, t1, sitk.Transform(), sitk.sitkLinear, 0.0))
a = sitk.GetArrayFromImage(t1).astype(float)
dmax = dd.max()


def getmask(key):
    f = f'{sdir_out}/{key}.mha'
    if not os.path.exists(f):
        return None
    m = sitk.ReadImage(f)
    return sitk.GetArrayFromImage(
        sitk.Resample(m, t1, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0


tv = None
for key in ('TV', 'AN', 'tv', 'an', 'Vol 2y'):
    m = getmask(key)
    if m is not None and m.any():
        tv = m if tv is None else (tv | m)
co = None
for key in ('Cochlea', 'cochlea'):
    m = getmask(key)
    if m is not None:
        co = m
dmask = dd > 0.5   # >0.5 Gy anatomical extent of dose cloud
print(f'{pat}: T1 {a.shape} dmax={dmax:.1f}Gy  tv={"yes" if tv is not None else "NO"} '
      f'dose>0.5Gy vox={int(dmask.sum())}')
if tv is not None:
    nz = np.argwhere(tv)
elif co is not None and co.any():
    nz = np.argwhere(co)
else:
    nz = np.argwhere(dmask) if dmask.any() else np.array([[a.shape[0]//2, a.shape[1]//2, a.shape[2]//2]])
cz, cy, cx = nz.mean(0).astype(int)
# also view through dose max so dose cloud is visible even if far away
iz = np.unravel_index(dd.argmax(), dd.shape)
print(f'{pat}: tumour centroid z,y,x=({cz},{cy},{cx})  dose-max z,y,x=({iz[0]},{iz[1]},{iz[2]})')

fig, axes = plt.subplots(2, 3, figsize=(17, 11))
for col, (sl, name) in enumerate([((cz, slice(None), slice(None)), 'axial'),
                                  ((slice(None), cy, slice(None)), 'coronal'),
                                  ((slice(None), slice(None), cx), 'sagittal')]):
    for row, (zzyyxx, tag) in enumerate([(sl, f'through tumour {name}'),
                                         (None, f'dose-max {name}')]):
        if tag.startswith('dose-max'):
            sl2 = list(sl)
            if isinstance(sl2[col], int):
                sl2[col] = iz[col]
            else:
                sl2[col] = slice(None)
                other = 0 if col == 2 else 2
                sl2[other] = iz[other] if isinstance(sl2[other], int) else iz[other]
            sl2 = tuple(sl2)
        else:
            sl2 = sl
        ax = axes[row][col]
        ax.imshow(np.flipud(a[sl2]), cmap='gray', origin='lower')
        ext = np.flipud(dmask[sl2].astype(float))
        ax.contour(ext, levels=[0.5], colors=['orange'], linewidths=1.0)
        ax.contour(np.flipud(dd[sl2]) / dmax, levels=[0.9], colors=['red'], linewidths=1.0)
        if tv is not None:
            ax.contour(np.flipud(tv[sl2].astype(float)), levels=[0.5], colors=['lime'])
        if co is not None:
            ax.contour(np.flipud(co[sl2].astype(float)), levels=[0.5], colors=['yellow'], linewidths=0.8)
        ax.set_title(f'{name} {tag}', fontsize=8)
fig.suptitle(f'{pat} — 100% INDEPENDENT: plastimatch RTSTRUCT(green=tumour, yellow=cochlea) '
             f'+ RTDOSE(orange >0.5Gy extent, red 90% iso) on plastimatch T1. No custom code.',
             fontsize=9)
plt.tight_layout()
out_png = f'{OUT}/{pat}_indep.png'
plt.savefig(out_png, dpi=100)
print(out_png)
