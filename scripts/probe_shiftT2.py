"""probe_shiftT2 — same centroid/Dice probe on the T2-tagged pair:
T2-space RTSTRUCT TV vs T2-tagged RTDOSE sampled on the T2 grid."""
import sys
sys.path.insert(0, "scripts")
import numpy as np, pydicom
from scipy import ndimage
from preprocess_v1 import (rt_files_by_mod, mr_grid, dose_grid, dose_array,
                           grid_affine, lps_to_ijk, rasterize_rtstruct)


def run(pat):
    g2 = mr_grid(sorted(set(rt_files_by_mod(pat, "MR", "T2"))))
    dss = pydicom.dcmread(sorted(set(rt_files_by_mod(pat, "RTSTRUCT", "T2")))[0])
    lab, stat = rasterize_rtstruct(dss, {"tv": 1, "vol 2y": 1}, g2)
    tv = lab == 1
    ds = pydicom.dcmread(sorted(set(rt_files_by_mod(pat, "RTDOSE", "T2")))[0])
    dg = dose_grid(ds)
    arr = dose_array(ds, dg)
    thr = 0.5 * arr.max()
    hot = np.argwhere(arr >= thr) + 0.5
    # dose grid is PATIENT frame; TV label is in T2 grid — compare in T2 ijk
    j = lps_to_ijk(g2, (np.c_[hot, np.ones(len(hot))] @ grid_affine(dg).T)[:, :3])
    sh = np.array(g2["shape"])
    ok = ((j >= 0) & (j < sh)).all(1)
    iso = np.zeros(sh, bool)
    ii = j[ok].astype(int)
    iso[ii[:, 0], ii[:, 1], ii[:, 2]] = True
    if not tv.any() or not iso.any():
        print(pat, "T2 tv/iso empty", tv.sum(), iso.sum(), stat)
        return
    c_i, c_t = (ndimage.center_of_mass(iso), ndimage.center_of_mass(tv))
    step = np.sqrt((g2["M"] ** 2).sum(0))
    d = 2.0 * (iso & tv).sum() / (iso.sum() + tv.sum())
    print(f"{pat} T2-pair: iso={int(iso.sum())} tv={int(tv.sum())} "
          f"raw-Dice={d:.3f} shift_mm={np.round((np.array(c_t) - np.array(c_i)) * step, 1)}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(p)
