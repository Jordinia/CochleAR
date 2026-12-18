"""probe_rotz — test hypothesis: RTDOSE frame differs from MR frame by a
rotation about the LPS z-axis and/or an in-plane translation. Grid-search
(theta, dx, dy) maximizing Dice between the >=thr Gy isodose resampled into
T1 space and the TV label. Fast path: hot-surface LPS points precomputed
once; each candidate = rotate/translate + boolean stamp + intersection."""
import sys
sys.path.insert(0, "scripts")
import numpy as np, pydicom
from preprocess_v1 import (rt_files_by_mod, mr_grid, dose_grid, dose_array,
                           grid_affine, lps_to_ijk, rasterize_rtstruct)


def surface_lps(arr, dg, thr):
    """LPS points of the isodose boundary voxels (subset for speed)."""
    iso = arr >= thr
    # boundary = iso voxels with a non-iso neighbour along any axis
    b = iso.copy()
    for ax in range(3):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[ax] = slice(1, None)
        sl1[ax] = slice(None, -1)
        d = iso[tuple(sl0)] ^ iso[tuple(sl1)]
        pad = [slice(None)] * 3
        pad[ax] = slice(1, None)
        b[tuple(pad)] |= d
        pad[ax] = slice(None, -1)
        b[tuple(pad)] |= d
    pts = np.argwhere(b) + 0.5
    if len(pts) > 60000:
        pts = pts[:: len(pts) // 60000 + 1]
    return (np.c_[pts, np.ones(len(pts))] @ grid_affine(dg).T)[:, :3]


def run(pat, step_mm=2.0, range_mm=40.0):
    import os
    pth = f"data/preprocessed/v1/{pat}/label_t1.npy"
    if os.path.exists(pth):
        lab = np.load(pth)
    else:
        g1x = mr_grid(sorted(set(rt_files_by_mod(pat, "MR", "T1"))))
        dsx = pydicom.dcmread(sorted(set(rt_files_by_mod(pat, "RTSTRUCT", "T1")))[0])
        lab, _ = rasterize_rtstruct(dsx, {"tv": 1, "vol 2y": 1}, g1x)
        lab = (lab > 0).astype(np.uint8)
        print(pat, "rasterized TV voxels:", int(lab.sum()), flush=True)
    tv = np.argwhere(lab == 1)
    if not len(tv):
        print(pat, "no TV")
        return
    tvset = np.ravel_multi_index((tv[:, 0], tv[:, 1], tv[:, 2]), lab.shape)
    tvset = np.sort(tvset)
    g1 = mr_grid(sorted(set(rt_files_by_mod(pat, "MR", "T1"))))
    sh = np.array(g1["shape"])
    ds = pydicom.dcmread(sorted(set(rt_files_by_mod(pat, "RTDOSE", "T1")))[0])
    dg = dose_grid(ds)
    arr = dose_array(ds, dg)
    thr = 0.6 * arr.max()
    lps0 = surface_lps(arr, dg, thr)
    lin = np.ravel_multi_index

    def dice(theta_deg, dxy):
        th = np.deg2rad(theta_deg)
        c, s = np.cos(th), np.sin(th)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        p = lps0 @ Rz.T + np.array([dxy[0], dxy[1], 0.0])
        j = lps_to_ijk(g1, p)
        ok = ((j >= 0) & (j < sh)).all(1)
        if not ok.any():
            return 0.0, 0
        idx = lin((j[ok, 0].astype(np.int64), j[ok, 1].astype(np.int64),
                   j[ok, 2].astype(np.int64)), lab.shape)
        hits = np.intersect1d(np.unique(idx), tvset).size
        denom = idx.size + tvset.size
        # surface-vs-volume Dice proxy: fraction of iso surface inside TV
        return 2.0 * hits / (idx.size + tvset.size), hits

    base = dice(0.0, (0.0, 0.0))
    best = (base[0], 0.0, (0.0, 0.0))
    grid = np.arange(-range_mm, range_mm + 1e-9, step_mm)
    for th in np.arange(-12, 12.01, 0.5):
        for dx in grid:
            for dy in grid:
                d, _ = dice(th, (dx, dy))
                if d > best[0]:
                    best = (d, float(th), (float(dx), float(dy)))
    print(f"{pat}: identity={base[0]:.3f} best={best[0]:.3f} at "
          f"theta={best[1]:+.1f} dxy=({best[2][0]:+.0f},{best[2][1]:+.0f}) "
          f"thr={thr:.1f}Gy surface_pts={len(lps0)}", flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(p)
