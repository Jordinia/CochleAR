"""3D global gamma index (exhaustive KD-tree search; exact pass/fail decision).

Protocol (declared; see vault metrics-suite note + amendment A1):
  - physical mm axes on BOTH grids (no index-space anywhere)
  - global normalisation with explicitly supplied normalisation_dose
    (never derived from the test/predicted dose)
  - DD criterion absolute: dose_percent/100 * normalisation_dose
    (same convention as pymedphys 0.41 Options.global_dose_threshold:
     dose_percent/100 * global_normalisation, default global_normalisation
     = max(reference dose) — verified against shell.py L230-237, 2026-11-30)
  - reference points below lower_dose_cutoff_percent of normalisation_dose
    are excluded (NaN) and never enter the pass-rate denominator
  - exact decision: a point can pass only if its distance to the nearest test
    point is <= distance_mm, so searching ball(P_i, dmin_i + delta) contains
    every test point within delta — the pass/fail decision is exact.

Cross-validated against pymedphys 0.41 `pymedphys.gamma` (improved shell,
10.1118/1.2721657) on synthetic analytic cases (tests/test_gamma.py).
Known, expected parity behaviour: on smooth radial phantoms pymedphys can be
a hair more permissive near gamma ~= 1 boundaries (1D max-gradient line scan
vs our exhaustive discrete-neighborhood min); agreement tolerance <=1.5 pp.
"""
from __future__ import annotations
import numpy as np


def _physical_points(shape, spacing_mm, origin_mm):
    zz, yy, xx = np.meshgrid(
        np.arange(shape[0]) * spacing_mm[0] + origin_mm[0],
        np.arange(shape[1]) * spacing_mm[1] + origin_mm[1],
        np.arange(shape[2]) * spacing_mm[2] + origin_mm[2],
        indexing="ij",
    )
    return np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)


def gamma_3d(ref, ref_spacing, ref_origin, test, test_spacing, test_origin,
             dose_percent=4.0, distance_mm=2.0, normalisation_dose=None,
             lower_dose_cutoff_percent=10.0, max_batch=50_000):
    """Gamma array on the REFERENCE grid; NaN at excluded reference points.

    ref/test: 3D dose arrays [Gy] already in one physical frame.
    spacings/origins: (dz,dy,dx) mm and physical mm coordinate of voxel (0,0,0).
    Returns min over test points within distance_mm of
        sqrt( (dd/dd_abs)^2 + (d/distance_mm)^2 )
    (points farther than distance_mm from every candidate are excluded from
    the min only when their distance is <= dmin + distance_mm; the pass/fail
    decision itself is exact for any configuration).
    """
    from scipy.spatial import cKDTree
    ref = np.asarray(ref, np.float64)
    test = np.asarray(test, np.float64)
    if normalisation_dose is None:
        normalisation_dose = float(ref.max())
    dd_abs = dose_percent / 100.0 * float(normalisation_dose)
    cutoff = lower_dose_cutoff_percent / 100.0 * float(normalisation_dose)

    keep = (ref >= cutoff) & np.isfinite(ref)
    g = np.full(ref.shape, np.nan, np.float64)
    if not keep.any():
        return g

    P = _physical_points(ref.shape, ref_spacing, ref_origin)[keep.ravel()]
    pref = ref.ravel()[keep.ravel()]
    T = _physical_points(test.shape, test_spacing, test_origin)
    tvals = test.ravel()
    tree = cKDTree(T)
    dmin, _ = tree.query(P, k=1)

    # Global search radius = superset of every per-point ball(P_i, dmin_i+delta).
    # The within-delta mask below makes the min exact despite the superset.
    R = float(distance_mm) + float(dmin.max())

    delta2 = float(distance_mm) ** 2
    idx_keep = np.flatnonzero(keep.ravel())
    for start in range(0, len(P), max_batch):
        stop = min(start + max_batch, len(P))
        pb = P[start:stop]
        # vectorised neighbourhood retrieval via padded pairs
        lengths = tree.query_ball_point(pb, r=R, return_length=True)
        lengths = np.atleast_1d(lengths)
        maxn = int(lengths.max())
        if maxn == 0:
            continue
        idx = np.full((len(pb), maxn), -1, np.int64)
        # fill padded index matrix (cKDTree returns lists; fill vectorised-ish)
        balls = tree.query_ball_point(pb, r=R)
        for j, cand in enumerate(balls):
            if cand:
                idx[j, :len(cand)] = cand
        valid = idx >= 0
        Tc = T[np.clip(idx, 0, None)]                       # (n, m, 3)
        d2 = ((Tc - pb[:, None, :]) ** 2).sum(-1)           # (n, m)
        dd = (tvals[np.clip(idx, 0, None)] - pref[start:stop, None]) / dd_abs
        gi = d2 / delta2 + dd ** 2
        gi = np.where(valid & (d2 <= delta2 * 1.0001), gi, np.inf)
        gm = np.sqrt(gi.min(axis=1))
        # points whose whole ball missed the delta-sphere: fall back to nearest
        none_within = ~np.isfinite(gm)
        if none_within.any():
            d_near, i_near = tree.query(pb[none_within], k=1)
            dd_near = (tvals[i_near] - pref[start:stop][none_within]) / dd_abs
            gm[none_within] = np.sqrt(d_near ** 2 / delta2 + dd_near ** 2)
        g.ravel()[idx_keep[start:stop]] = gm
    return g


def gamma_pass_rate(g, pass_threshold=1.0):
    fin = np.isfinite(g)
    if not fin.any():
        return float("nan"), 0
    return float((g[fin] <= pass_threshold).mean()), int(fin.sum())
