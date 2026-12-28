#!/usr/bin/env python3
"""Pictures of what aperture_check.py measured, for a few patients.

For each patient: the axial T2 slice with the most corridor voxels, zoomed on the cochlea.
Red = tumour contour, yellow = cochlea contour, cyan = corridor (between tumour and cochlea,
outside both), green = corridor voxels counted as fluid. Same code and thresholds as job 88.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
from cochlear_dose.dicom_io import TUMOUR_NAMES, index_folder, rasterize_union, roi_contours  # noqa: E402
from aperture_check import (CORRIDOR_EXTRA_MM, CROP_MARGIN_MM, FLUID_PERCENTILE, crop,  # noqa: E402
                            features_from_masks, load_mr, pick_struct)

ZOOM_MM = 14.0


def one(patient, folders):
    import pydicom
    from scipy.ndimage import distance_transform_edt
    files = [i for i in (index_folder(f) for f in folders) if i]
    seq, struct_path, mr_folder, desc = pick_struct(files)
    rs = pydicom.dcmread(struct_path)
    tum_planes, _, _, _ = roi_contours(rs, lambda n: n in TUMOUR_NAMES)
    coc_planes, coc_pts, _, _ = roi_contours(rs, lambda n: n.startswith("cochlea"))
    arr, x0, y0, z, dr, dc, dz = load_mr(mr_folder)
    img, cx0, cy0, cz = crop(arr, x0, y0, z, dr, dc, coc_pts, CROP_MARGIN_MM)
    grid = (cx0, cy0, cz, dr, dc, dz, img.shape)
    tum = rasterize_union(tum_planes, *grid) >= 0.5
    coc = rasterize_union(coc_planes, *grid)
    f = features_from_masks(img, tum, coc, (dz, dr, dc))
    samp = (dz, dr, dc)
    d_tum = distance_transform_edt(~tum, sampling=samp)
    d_coc = distance_transform_edt(~(coc > 0), sampling=samp)
    region = ~tum & ~(coc > 0) & (d_tum + d_coc <= f["gap_mask_mm"] + CORRIDOR_EXTRA_MM)
    fluid = region & (img > (f["t2_tumour_median"] + f["t2_fluid_level"]) / 2)
    k = int(np.argmax(region.sum(axis=(1, 2)))) if region.any() else int(np.argmax((coc > 0).sum(axis=(1, 2))))
    cy, cx = np.argwhere(coc[k] > 0).mean(axis=0) if (coc[k] > 0).any() else np.array(img.shape[1:]) / 2
    hy, hx = int(ZOOM_MM / dr), int(ZOOM_MM / dc)
    sl = (slice(max(int(cy) - hy, 0), int(cy) + hy), slice(max(int(cx) - hx, 0), int(cx) + hx))
    return dict(patient=patient, desc=desc, img=img[k][sl], tum=tum[k][sl], coc=coc[k][sl] > 0,
                region=region[k][sl], fluid=fluid[k][sl], f=f, dr=dr, dc=dc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True, type=Path, help="experiments/00_dataset_inspection/series.csv")
    ap.add_argument("--patients", required=True, help="comma separated, e.g. VS-SEG-017,VS-SEG-008")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    want = args.patients.split(",")
    folders = {p: set() for p in want}
    with open(args.series) as fh:
        for r in csv.DictReader(fh):
            if r["patient_id"] in folders:
                folders[r["patient_id"]].add(os.path.dirname(r["path"]))
    panels = [one(p, sorted(folders[p])) for p in want]

    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.8))
    for ax, P in zip(np.atleast_1d(axes), panels):
        im = P["img"]
        lo, hi = np.percentile(im, [1, 99.5])
        ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
        ov = np.zeros(im.shape + (4,))
        ov[P["region"]] = (0, 0.8, 1, 0.35)
        ov[P["fluid"]] = (0, 1, 0, 0.75)
        ax.imshow(ov)
        ax.contour(P["tum"], levels=[0.5], colors="red", linewidths=1.2)
        ax.contour(P["coc"], levels=[0.5], colors="yellow", linewidths=1.2)
        f = P["f"]
        proto = "CISS" if P["desc"].lower().startswith("t2_ci") else "TSE" if "tse" in P["desc"].lower() else P["desc"]
        ax.set_title(f"{P['patient']} ({proto})\nfluid share {f['gap_fluid_frac']:.2f}, gap {f['gap_mask_mm']:.1f} mm", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("red = tumour, yellow = cochlea, cyan = measured corridor, green = counted as fluid", fontsize=10)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print("wrote", args.out)
    for P in panels:
        f = P["f"]
        print(P["patient"], P["desc"], {k: round(f[k], 3) if isinstance(f[k], float) else f[k]
                                        for k in ("gap_fluid_frac", "gap_mask_mm", "region_voxels", "t2_tumour_median",
                                                  "t2_fluid_level", "t2_cochlea_median")})


if __name__ == "__main__":
    main()
