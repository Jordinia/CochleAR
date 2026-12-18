#!/usr/bin/env python3
"""Independent-viewer overlays: plastimatch (NIH-validated DICOM-RT) parses
RTDOSE + RTSTRUCT and rasterizes contours; SimpleITK/GDCM builds the T1
volume. Zero imports from our production code. Renders axial/coronal/sagittal
T1 + dose isodoses + RTSTRUCT contours for eyeball QC."""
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
os.makedirs(OUT, exist_ok=True)

PATS = sys.argv[1:] or ['VS-SEG-038', 'VS-SEG-023', 'VS-SEG-091',
                        'VS-SEG-243', 'VS-SEG-201']

csv = open('data/supplementary/DirectoryNamesMappingModality.csv').read()

import csv as _csv
MODMAP = {}
for row in _csv.DictReader(open('data/supplementary/DirectoryNamesMappingModality.csv')):
    uid = row['Classic Directory Name'].rstrip('/').split('/')[-1]
    MODMAP[uid] = row['Modality']


def series_dir(pat, modality, tag):
    """classic RT/MR dir for `modality` whose series UID has T1/T2 tag"""
    out = []
    for d in glob.glob(f'{IDC}/{pat}/**/{modality}_*', recursive=True):
        uid = os.path.basename(d).split('_')[-1]
        if MODMAP.get(uid, '').startswith(tag):
            out.append(d)
    return out


def build(pat):
    o = f'{OUT}/{pat}'
    os.makedirs(o, exist_ok=True)
    t1 = series_dir(pat, 'MR', 'T1')
    assert t1, f'{pat}: no T1 dir'
    t1d = t1[0]
    dose_d = series_dir(pat, 'RTDOSE', 'T1') or \
        glob.glob(f'{IDC}/{pat}/**/RTDOSE_*', recursive=True)
    rtss_d = series_dir(pat, 'RTSTRUCT', 'T1') or \
        glob.glob(f'{IDC}/{pat}/**/RTSTRUCT_*', recursive=True)
    assert dose_d and rtss_d, f'{pat}: missing RT files'
    dose_f = glob.glob(f'{dose_d[0]}/*.dcm')[0]
    rtss_f = glob.glob(f'{rtss_d[0]}/*.dcm')[0]

    t1n = f'{o}/t1.nii.gz'
    if not os.path.exists(t1n):
        subprocess.run([PM, 'convert', '--input', t1d, '--output-img', t1n],
                       check=True, capture_output=True)
    dn = f'{o}/dose_pm.nii.gz'
    if not os.path.exists(dn):
        subprocess.run([PM, 'convert', '--input', dose_f, '--output-dose-img', dn],
                       check=True, capture_output=True)
    sdir = f'{o}/structs'
    if not os.path.isdir(sdir):
        subprocess.run([PM, 'convert', '--input', rtss_f, '--output-prefix', sdir],
                       check=True, capture_output=True)
    masks = {os.path.basename(m)[:-4]: m
             for m in glob.glob(sdir + '/*.mha')}
    return t1n, dn, masks


def render(pat, t1n, dn, masks):
    t1 = sitk.ReadImage(t1n)
    dd_t1 = sitk.GetArrayFromImage(
        sitk.Resample(sitk.ReadImage(dn), t1, sitk.Transform(),
                      sitk.sitkLinear, 0.0))
    tv = None
    for key in ('TV', 'AN', 'tv', 'an', 'Vol 2y'):
        if key in masks:
            m = sitk.ReadImage(masks[key])
            mv = sitk.GetArrayFromImage(
                sitk.Resample(m, t1, sitk.Transform(), sitk.sitkNearestNeighbor, 0))
            if mv.any():
                print(f'   tumor mask from plastimatch ROI "{key}": {int(mv.sum())} vox '
                      f'({mv.sum() * float(np.prod(t1.GetSpacing())) / 1000:.1f} mm3)')
                tv = mv if tv is None else (tv | mv)
    co = None
    for key in ('Cochlea', 'cochlea'):
        if key in masks:
            co = sitk.GetArrayFromImage(
                sitk.Resample(sitk.ReadImage(masks[key]), t1, sitk.Transform(),
                              sitk.sitkNearestNeighbor, 0))
    a = sitk.GetArrayFromImage(t1).astype(float)
    dmax = dd_t1.max()
    print(f'{pat}: T1 {a.shape} dmax={dmax:.1f}Gy ROIs={sorted(masks)}')
    if tv is not None and tv.any():
        nz = np.argwhere(tv > 0)
    elif co is not None and co.any():
        nz = np.argwhere(co > 0)
    else:
        nz = np.array([[a.shape[0] // 2, a.shape[1] // 2, a.shape[2] // 2]])
    cz, cy, cx = nz.mean(0).astype(int)
    levels_dose = [0.5, 0.9]
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    for ax, (sl, title) in zip(axes, [
            ((cz, slice(None), slice(None)), f'axial z={cz}'),
            ((slice(None), cy, slice(None)), f'coronal y={cy}'),
            ((slice(None), slice(None), cx), f'sagittal x={cx}')]):
        img2d = np.flipud(a[sl])
        ax.imshow(img2d, cmap='gray', origin='lower')
        ax.contour(np.flipud(dd_t1[sl]) / dmax, levels=levels_dose,
                   colors=['cyan', 'red'])
        if tv is not None:
            ax.contour(np.flipud(tv[sl].astype(float)), levels=[0.5], colors=['lime'])
        if co is not None and co[sl].any():
            ax.contour(np.flipud(co[sl].astype(float)), levels=[0.5], colors=['yellow'])
        ax.set_title(title)
    fig.suptitle(f'{pat} — plastimatch RTDOSE(iso 50%,90% cyan/red) + RTSTRUCT '
                 f'(tumour green, cochlea yellow) on plastimatch T1 | NO custom code', fontsize=9)
    plt.tight_layout()
    plt.savefig(f'{OUT}/{pat}_overlay.png', dpi=110)
    plt.close()
    print(f'{OUT}/{pat}_overlay.png written')


for p in PATS:
    try:
        render(p, *build(p))
    except Exception as e:
        print('FAIL', p, repr(e)[:200])
