"""P0-4: image-only field-of-view selection for inference.

Rule (frozen proposal, all arms M0-M5 share it):
  1. Median-filter the reference image (3x3x3, one pass) to kill isolated
     spikes.
  2. Otsu threshold on the intensity histogram (256 bins, int voxels).
  3. Largest connected foreground component (6-neighbour) = head.
  4. Bounding box of that component, expanded by `margin_mm` (default 4 mm)
     and clipped to the volume.

No ground-truth TV/cochlea mask is an input to this function. The same box
is applied to every channel and every arm, so inference crops cannot leak
annotation information. Anatomical-prior (mask-centred) patch sampling is a
TRAINING-ONLY mechanism and is declared separately in
methods/proposed-methods.md; it must not call this module.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage


def _otsu_threshold(x: np.ndarray, nbins: int = 256) -> float:
    v = x.ravel()
    lo, hi = float(v.min()), float(v.max())
    if hi <= lo:
        return lo
    hist, edges = np.histogram(v, bins=nbins, range=(lo, hi))
    p = hist.astype(float) / max(hist.sum(), 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    denom[denom == 0] = np.nan
    sigma_b2 = (mu_t * omega - mu) ** 2 / denom
    k = int(np.nanargmax(sigma_b2))
    return float(centers[k])


def image_only_fov(volume: np.ndarray, spacing_xyz=(1., 1., 1.),
                   margin_mm: float = 4.0) -> tuple[tuple[slice, ...], int]:
    """Return (slices, foreground_voxels) for an image-only head FOV."""
    v = np.asarray(volume, float)
    if v.ndim != 3:
        raise ValueError("expected 3-D volume")
    sm = ndimage.median_filter(v, size=3, mode="nearest")
    thr = _otsu_threshold(sm)
    fg = sm > thr
    lab, n = ndimage.label(fg, structure=np.ones((3, 3, 3), int))
    if n == 0:
        raise ValueError("empty foreground (threshold >= every voxel)")
    if n > 1:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        fg = lab == int(sizes.argmax())
    marg = [int(np.ceil(margin_mm / s)) for s in spacing_xyz]
    sl = []
    for ax in range(3):
        idx = np.any(fg, axis=tuple(a for a in range(3) if a != ax))
        nz = np.flatnonzero(idx)
        lo = max(0, int(nz[0]) - marg[ax])
        hi = min(v.shape[ax], int(nz[-1]) + 1 + marg[ax])
        sl.append(slice(lo, hi))
    return tuple(sl), int(fg.sum())


def apply_fov(volume: np.ndarray, sl: tuple[slice, ...]) -> np.ndarray:
    return np.asarray(volume)[sl]
