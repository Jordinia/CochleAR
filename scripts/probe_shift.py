"""probe_shift — per-patient: rigid shift between >=0.5*max isodose and TV
(centroids), plus best integer-shift Dice via FFT correlation. Determines
whether RTDOSE can be aligned to labels by a single (theta=0) translation."""
import sys
sys.path.insert(0, "scripts")
import numpy as np, pydicom
from scipy import ndimage
from preprocess_v1 import (rt_files_by_mod, mr_grid, dose_grid, dose_array,
                           grid_affine, lps_to_ijk)


def run(pat):
    lab = np.load(f"data/preprocessed/v1/{pat}/label_t1.npy")
    tv = (lab == 1).astype(np.float32)
    if tv.sum() == 0:
        print(pat, "no TV")
        return
    g1 = mr_grid(sorted(set(rt_files_by_mod(pat, "MR", "T1"))))
    ds = pydicom.dcmread(sorted(set(rt_files_by_mod(pat, "RTDOSE", "T1")))[0])
    dg = dose_grid(ds)
    arr = dose_array(ds, dg)
    thr = 0.5 * arr.max()
    hot = np.argwhere(arr >= thr) + 0.5
    Ad = grid_affine(dg)
    lps = (np.c_[hot, np.ones(len(hot))] @ Ad.T)[:, :3]
    j = lps_to_ijk(g1, lps)
    sh = np.array(g1["shape"])
    ok = ((j >= 0) & (j < sh)).all(1)
    iso = np.zeros(g1["shape"], np.float32)
    ii = j[ok].astype(int)
    iso[ii[:, 0], ii[:, 1], ii[:, 2]] = 1.0
    if iso.sum() == 0:
        print(pat, "no iso in T1 grid")
        return
    c_iso = np.array(ndimage.center_of_mass(iso))
    c_tv = np.array(ndimage.center_of_mass(tv))
    step = np.abs(np.diag(g1["M"])) if np.allclose(g1["M"], np.diag(np.diag(g1["M"]))) else None
    step = np.sqrt((g1["M"] ** 2).sum(0))
    d_ijk = c_tv - c_iso
    # FFT correlation over +-30 voxel window for best shift
    best = (-1, None)
    R = 30
    tvf = ndimage.shift(tv, d_ijk, order=0)
    def dice(a, b):
        s = a.sum() + b.sum()
        return 2.0 * (a * b).sum() / s
    d0 = dice(ndimage.shift(iso, d_ijk, order=0), tv)
    for di in range(-6, 7, 2):
        for dj in range(-6, 7, 2):
            for dk in range(-3, 4, 2):
                d = dice(iso, ndimage.shift(tv, d_ijk + np.array([di, dj, dk]), order=0))
                if d > best[0]:
                    best = (d, (di, dj, dk))
    print(f"{pat}: iso={int(iso.sum())} tv={int(tv.sum())} "
          f"shift_mm={np.round(d_ijk * step, 1)} raw-Dice={dice(iso, tv):.3f} "
          f"shifted-Dice={d0:.3f} refined-Dice={best[0]:.3f} at {best[1]}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(p)
