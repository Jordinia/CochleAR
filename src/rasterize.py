#!/usr/bin/env python3
"""P0-3 rasterizer: JSON (original, uninterpolated) LPS contours -> binary
labelmap on a reference geometry, mirroring the official VS_Seg semantics.

Authoritative basis (verified 2026-12-01, exa):
  - Shapey et al. 2021 Sci Data 8:277 (VS_Seg paper): JSON contours = original
    uninterpolated contours, possibly OFF the target grid planes; RTSS =
    GammaPlan-interpolated slice-aligned contours; official discretisation =
    SlicerRT implementation of Sunderland et al. contour interpolation
    (keyhole split -> bbox-overlap correspondence + contour ordering along
    the stack -> DP triangulation between adjacent contours -> Delaunay/
    polygon sealing of top+bottom caps), voxelized as a closed surface.
    Published cross-check: Dice(JSON-raster, RTSS-raster) = 99.9+-0.2% (T1),
    97.6+-2.2% (T2), min 88%.
  - KCL-BMEIS/VS_Seg preprocessing/data_conversion.py (local copy
    data/audit/vs_seg_data_conversion.py): contours -> vtkPolyData polylines
    (closed) -> segment "Planar contour" -> ExportSegmentsToLabelmapNode on
    the reference geometry.

Implementation here is a STAND-IN for SlicerRT (no Slicer on this host) with
declared equivalence + declared deviations, for P0-3 validation:
  * per-contour polygon (always planar by construction) gets an ear-clipping
    triangulated cap (handles concave/keyhole-ish shapes better than fan);
  * lateral wall triangles between ADJACENT contours (adjacency = consecutive
    along the source stack after the official transform, per connected group
    whose x-y bounding boxes overlap);
  * inside test = exact ray/closed-surface intersection parity along +x
    (Moller-Trumbore, no bounding-box prefilter);
  * surface topology heuristic (adjacency pairing) is a DEVIATION from
    Sunderland's dynamic-programming correspondence and can mis-connect on
    BRANCHING structures -> detection only here, full handling deferred;
  * keyhole pre-split NOT implemented (Sunderland 2.1); contours with
    near-coincident non-adjacent vertices are flagged.

Tests: tests/test_rasterize.py (synthetic, analytic volumes, ONPLANE +
OFFPLANE + tilted + two-lobe) and scripts/compare_json_rtss_dice.py
(real patients, reproduce the published Dice distribution).
"""
from __future__ import annotations
import numpy as np


# ---------- geometry ----------

def _basis_from_stack_normal(n):
    """Right-handed in-plane basis (u, v) for unit stack normal n."""
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    tmp = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, tmp); u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return n, u, v


def ear_clip(poly2d: np.ndarray) -> list[tuple[int, int, int]]:
    """Simple ear-clipping triangulation of a (possibly concave) simple
    polygon in 2D. Returns index triples into poly2d. O(n^2), fine for
    contours (<500 pts). Assumes CCW-positive orientation; self-fixes by
    signed area. No hole handling here (keyhole split is TODO + flagged)."""
    P = [np.array(p, float) for p in poly2d]
    def area2(ps):
        s = 0.0
        for i in range(len(ps)):
            x1, y1 = ps[i]; x2, y2 = ps[(i + 1) % len(ps)]
            s += x1 * y2 - x2 * y1
        return s
    if area2(P) < 0:
        P = P[::-1]
        remap = {old: len(poly2d) - 1 - old for old in range(len(poly2d))}
    else:
        remap = {i: i for i in range(len(poly2d))}
    idx = list(range(len(P)))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def point_in_tri(p, a, b, c):
        d1 = cross(a, b, p); d2 = cross(b, c, p); d3 = cross(c, a, p)
        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        return not (has_neg and has_pos)

    guard = 0
    while len(idx) > 3:
        guard += 1
        if guard > 10 * len(P):
            raise ValueError("ear clipping failed to converge (self-intersecting contour?)")
        ear_found = False
        for i in range(len(idx)):
            a, b, c = P[idx[i - 1]], P[idx[i]], P[idx[(i + 1) % len(idx)]]
            if cross(a, b, c) <= 0:            # reflex
                continue
            if any(point_in_tri(P[idx[j]], a, b, c)
                   for j in range(len(idx)) if j not in (i - 1, i, i + 1, len(idx), len(idx) - 1)):
                continue
            tris.append((remap[idx[i - 1]], remap[idx[i]], remap[idx[(i + 1) % len(idx)]]))
            idx.pop(i)
            ear_found = True
            break
        if not ear_found:
            raise ValueError("no ear found (self-intersecting contour?)")
    tris.append(tuple(remap[j] for j in idx))
    return tris


def _seg_tri_x(o, d, a, b, c, eps=1e-12):
    """Moller-Trumbore unbounded-line x-parameter t for ray o+t*d, triangle
    abc. No t>=0 constraint applied here (that's the caller's)."""
    e1 = b - a; e2 = c - a
    p = np.cross(d, e2)
    det = np.dot(e1, p)
    if abs(det) < eps:
        return None                              # parallel or coplanar
    inv = 1.0 / det
    s = o - a
    u = np.dot(s, p) * inv
    if u < -1e-9 or u > 1 + 1e-9:
        return None
    q = np.cross(s, e1)
    v = np.dot(d, q) * inv
    if v < -1e-9 or u + v > 1 + 1e-9:
        return None
    t = np.dot(e2, q) * inv
    return t


class ContourSurface:
    """Closed surface from planar contours + adjacency walls, with an exact
    parity inside-test at arbitrary 3D query points."""

    def __init__(self):
        self.pts = None                # (N,3)
        self.tris = []                 # list of (i,j,k)
        self.flags = []

    @classmethod
    def from_contours(cls, contours: list[np.ndarray], stack_axis="auto"):
        """contours: list of (m_i,3) LPS point arrays (closed polygons, not
        repeated first point). stack_axis='auto' -> dominant normal direction
        of the contour cloud (dataset case: original stack normal ~= a world
        axis, near-rigid reg only)."""
        obj = cls()
        cs = [np.asarray(c, float) for c in contours if len(c) >= 3]
        if not cs:
            return obj
        per_poly = []
        normals, centers, stack = [], [], []
        for k, c in enumerate(cs):
            n = _poly_normal(c)
            normals.append(n); centers.append(c.mean(0))
            stack.append(c @ n)
        # adjacency: group contours by (x,y) bbox-overlap connectivity
        # (Sunderland correspondence proxy), order each group along the stack,
        # wall consecutive members within the group.
        worldb = [(c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max()) for c in cs]
        m = len(cs)
        parent = list(range(m))
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        def ov(a, b):
            a0, a1, a2, a3 = worldb[a]; b0, b1, b2, b3 = worldb[b]
            return not (a0 > b1 or b0 > a1 or a2 > b3 or b2 > a3)
        for a in range(m):
            for b in range(a + 1, m):
                if ov(a, b):
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[ra] = rb
        groups = {}
        for k in range(m):
            groups.setdefault(find(k), []).append(k)
        # Real adjacent contours often have DIFFERENT point counts (the
        # official pipeline keyholes or resamples these; SlicerRT's DP
        # correspondence handles it natively). Declared stand-in deviation:
        # arc-length resample every contour in a group to the group's max
        # count before walling; flag ratio > 1.5 as suspected branching.
        def _resample_closed(P, N):
            seg = np.linalg.norm(np.diff(np.concatenate([P, P[:1]]), axis=0), axis=1)
            L = seg.sum()
            c = np.concatenate([[0.0], np.cumsum(seg)])
            s = np.linspace(0.0, L, N, endpoint=False)
            idx = np.clip(np.searchsorted(c, s, side="right") - 1, 0, len(P) - 1)
            t = (s - c[idx]) / np.maximum(seg[idx], 1e-12)
            nxt = P[(idx + 1) % len(P)]
            return P[idx] + t[:, None] * (nxt - P[idx])
        for g in groups.values():
            N = max(len(cs[k]) for k in g)
            for k in g:
                if len(cs[k]) != N:
                    if N > 1.5 * len(cs[k]):
                        obj.flags.append(f"contour {k}: point-count mismatch "
                                         f"{len(cs[k])}->{N} (branching?)")
                    cs[k] = _resample_closed(cs[k], N)
        obj.pts = np.vstack(cs)
        obj.polys = [len(c) for c in cs]
        offs = [0]
        for c in cs:
            offs.append(offs[-1] + len(c))
        pairs = []
        for g in groups.values():
            g.sort(key=lambda k: float(np.mean(stack[k])))
            for ka, kb in zip(g, g[1:]):
                pairs.append((ka, kb))
        has_prev = {kb for _, kb in pairs}
        has_next = {ka for ka, _ in pairs}
        # caps: ONLY on group-end contours (no predecessor or no successor).
        # Capping interior contours would insert internal discs and break ray
        # parity (mesh must be the closed OUTER surface only).
        for k, c in enumerate(cs):
            if k in has_prev and k in has_next:
                continue
            n_k = normals[k]
            _, u, w = _basis_from_stack_normal(n_k)
            d2 = c - c[0]
            p2 = np.stack([d2 @ u, d2 @ w], 1)
            try:
                tris2 = ear_clip(p2)
            except ValueError as e:
                obj.flags.append(f"contour {k}: {e}")
                tris2 = [(0, i, i + 1) for i in range(1, len(p2) - 1)]  # fan fallback
            base = offs[k]
            for a, b, cc in tris2:
                obj.tris.append((base + a, base + b, base + cc))
        for ka, kb in pairs:
            obj._wall(cs[ka], cs[kb], offs[ka], offs[kb])
        return obj

    def _wall(self, ca, cb, oa, ob):
        # rotate b to minimize total wall length (coarse rotation search —
        # declared deviation from Sunderland's DP correspondence)
        n = len(cb)
        bestd, start = None, 0
        for rot in range(0, n, max(1, n // 32)):
            d = np.abs(np.roll(cb, rot, axis=0) - ca).sum()
            if bestd is None or d < bestd:
                bestd, start = d, rot
        m = len(ca)
        for i in range(m):
            j0 = (i + start) % n; j1 = (i + 1 + start) % n
            i1 = (i + 1) % m
            self.tris.append((oa + i, ob + j0, ob + j1))
            self.tris.append((oa + i, oa + i1, ob + j1))

    def inside(self, q: np.ndarray) -> np.ndarray:
        """Vectorized parity test: rays q + t*(+x), t>0, crossings counted
        against ALL surface triangles (Moller-Trumbore, unbounded line, then
        keep t>eps); odd parity = inside. Deterministic jitter for rays with
        near-degenerate double hits (through shared vertex/edge)."""
        q = np.atleast_2d(np.asarray(q, float))
        P = self.pts
        T = np.asarray(self.tris)
        A = P[T[:, 0]]; B = P[T[:, 1]]; C = P[T[:, 2]]
        e1 = B - A; e2 = C - A
        d = np.array([1.0, 0.0, 0.0])
        pv = np.cross(d[None, :], e2)                 # (T,3)
        det = np.einsum('ij,ij->i', e1, pv)           # (T,)
        parallel = np.abs(det) < 1e-12
        sgn = np.where(det >= 0, 1.0, -1.0)
        out = np.zeros(len(q), bool)
        RAYC = 2048
        for s in range(0, len(q), RAYC):
            Q = q[s:s + RAYC]                         # (R,3)
            Sv = Q[:, None, :] - A[None, :, :]        # (R,T,3)
            # winding-agnostic barycentric tests (caps and wall quads are
            # emitted with mixed orientation). With sv = o - A (standard
            # Moller-Trumbore): u' = sv.(d x e2), v' = d.(sv x e1),
            # u = u'/det, v = v'/det, w = 1-u-v; hit iff det*u', det*v',
            # det*w' all >= 0 (same-side) and crossing distance
            # t = (e2.(sv x e1))/det > 1e-9.
            uP = np.einsum('rtj,tj->rt', Sv, pv)              # (R,T)
            qv = np.cross(Sv, e1[None, :, :])         # (R,T,3)
            vP = qv @ d                                         # (R,T)
            tP = np.einsum('rtj,tj->rt', qv, e2)               # = t*det
            wP = det[None, :] - uP - vP
            uU = uP * sgn; vV = vP * sgn; wW = wP * sgn
            ok = ((~parallel[None, :]) & (uU >= -1e-9) & (vV >= -1e-9) &
                  (wW >= -1e-9) & (np.abs(uU - wW) > 1e-9) &
                  (np.abs(vV - wW) > 1e-9) & (tP * sgn > 1e-9))
            # crossing distance along +x ray (positive on every accepted hit)
            with np.errstate(divide="ignore", invalid="ignore"):
                tx = np.where(parallel[None, :], np.inf,
                              tP * sgn / np.abs(det)[None, :])
            cnt = ok.sum(1)
            # degeneracy guard: rays whose two nearest crossings sit at
            # (nearly) identical x -> recount those rays with a jitter.
            big = np.where(ok, tx, np.inf)
            m1 = big.min(1)
            m2 = np.where(ok & (tx > m1[:, None] + 1e-12), tx, np.inf).min(1)
            with np.errstate(invalid="ignore"):
                dd = np.where(np.isfinite(m1) & np.isfinite(m2),
                              np.abs(m2 - m1), np.inf)
            susp = np.nonzero((cnt > 0) & (dd < 1e-7))[0]
            for ri in susp:
                rng = np.random.default_rng(s + ri)
                o = q[s + ri] + rng.normal(0, 1e-6, 3)
                S2 = o - A
                uP2 = S2 @ pv
                q2 = np.cross(S2, e1)
                vP2 = q2 @ d
                tP2 = q2 @ e2
                wP2 = det - uP2 - vP2
                ok2 = ((~parallel) & (uP2 * sgn >= -1e-9) &
                       (vP2 * sgn >= -1e-9) & (wP2 * sgn >= -1e-9) &
                       (np.abs(uP2 * sgn - wP2 * sgn) > 1e-9) &
                       (np.abs(vP2 * sgn - wP2 * sgn) > 1e-9) &
                       (tP2 * sgn > 1e-9))
                cnt[ri] = ok2.sum()
            out[s:s + RAYC] = (cnt % 2) == 1
        return out


def _poly_normal(c: np.ndarray) -> np.ndarray:
    # Newell's method (robust for slightly non-planar float contours)
    n = np.zeros(3)
    m = len(c)
    for i in range(m):
        x1, y1, z1 = c[i]; x2, y2, z2 = c[(i + 1) % m]
        n[0] += (y1 - y2) * (z1 + z2)
        n[1] += (z1 - z2) * (x1 + x2)
        n[2] += (x1 - x2) * (y1 + y2)
    nn = np.linalg.norm(n)
    if nn < 1e-12:
        raise ValueError("degenerate contour")
    return n / nn


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Monotone-chain convex hull, CCW. (points,2) -> hull vertices."""
    P = sorted(map(tuple, np.unique(np.round(points, 9), axis=0)))
    if len(P) <= 2:
        return np.array(P)

    def half(pts):
        h = []
        for p in pts:
            while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                                   - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    lo = half(P); up = half(P[::-1])
    return np.array(lo[:-1] + up[:-1])


def _outside_all_hulls(pts2d: np.ndarray, hulls: np.ndarray) -> np.ndarray:
    """True where pts2d is OUTSIDE the convex hull of EVERY contour polygon
    (padded NaN rows in hulls are skipped). Convex-hull union is a
    conservative superset of the union of the polygons themselves, so this
    only prunes pixels that can never be inside. Vectorized over pixels:
    for each hull, CCW edges -> all-crossings test. Memory O(P x V); caller
    chunks pixels."""
    out = np.ones(len(pts2d), bool)
    for H in hulls:
        H = H[~np.isnan(H[:, 0])]
        if len(H) < 3:
            continue
        # ensure CCW
        if np.sum((H[:, 0] * np.roll(H[:, 1], -1) - np.roll(H[:, 0], -1) * H[:, 1])) < 0:
            H = H[::-1]
        e0 = H; e1 = np.roll(H, -1, axis=0)
        ex = e1[:, 0] - e0[:, 0]; ey = e1[:, 1] - e0[:, 1]
        inside = np.ones(len(pts2d), bool)
        CH = 200_000
        for s in range(0, len(pts2d), CH):
            P = pts2d[s:s + CH]
            cr = ex[None, :] * (P[:, None, 1] - e0[None, :, 1]) - \
                 ey[None, :] * (P[:, None, 0] - e0[None, :, 0])
            inside[s:s + CH] = np.all(cr >= -1e-9, axis=1)
        out &= ~inside
    return out


# ---------- grid ----------

class RefGrid:
    """Reference voxel grid from IJK->LPS affine (Slicer/KCL convention:
    physical = IJK @ R.T + offset, rows of R = direction cosines)."""

    def __init__(self, shape_ijk, affine4x4, half_voxel=True):
        self.shape = tuple(shape_ijk)              # (ni, nj, nk)
        A = np.asarray(affine4x4, float)
        self.M = A[:3, :3].T                        # ijk -> lps (3x3)
        self.off = A[:3, 3]                         # lps of ijk origin
        self.spacing = np.linalg.norm(self.M, axis=0)
        # Slicer ExportSegmentsToLabelmapNode semantics: voxel value is the
        # segment at the voxel CENTRE, i.e. physical = (ijk+0.5)@M.T + off
        # when `affine4x4` maps corner 0 (KCL/ITK origin convention).
        self.c0 = 0.5 if half_voxel else 0.0

    def centers(self, inside_box=None, ij=None):
        """Yield (k, ijk, lps) over voxels. ij=(i,j) grid of ijk pairs (fast
        path, restricted window); else full planes. inside_box restricts k."""
        ni, nj, nk = self.shape
        k0, k1 = (0, nk) if inside_box is None else inside_box[2]
        if ij is None:
            ii, jj = np.meshgrid(np.arange(ni), np.arange(nj), indexing="ij")
            ij = np.stack([ii.ravel(), jj.ravel()], 1)
        ij = np.asarray(ij, float)
        for k in range(k0, k1):
            ijk = np.concatenate([ij, np.full((len(ij), 1), k)], 1) + self.c0
            # +1e-6 breaks exact coplanarity of voxel centres with contour
            # planes (grazing-edge degeneracy in the parity test; magnitude
            # ~2e-6 mm, above the 1e-9 barycentric tolerance, far below the
            # 1e-6 jitter used for degeneracies)
            lps = ijk @ self.M.T + self.off + 1e-6
            yield k, (ijk - self.c0).astype(np.int32), lps

    def rasterize(self, surface: ContourSurface, margin_vox=3, chunk=1_000_000):
        """Labelmap (ni,nj,nk) uint8. Per reference plane k: convex-hull
        union prefilter of voxel centres (conservative superset), then exact
        parity inside test on surviving pixels only."""
        F3 = self.M.T                                   # row-vector fwd: lps = ijk@F3 + off
        N = np.block([[F3, np.zeros((3, 1))],
                      [self.off[None, :], np.ones((1, 1))]])   # row-vec homog: [ijk,1] = [lps,1]@Ninv
        Ainv = np.linalg.inv(N)
        P = surface.pts
        if P is None:
            return np.zeros(self.shape, np.uint8), {}
        lps_min, lps_max = P.min(0), P.max(0)
        corners = np.array([[x, y, z, 1.0] for x in (lps_min[0], lps_max[0])
                            for y in (lps_min[1], lps_max[1]) for z in (lps_min[2], lps_max[2])])
        ijkc = corners[:, :3] @ Ainv[:3, :3] + Ainv[3, :3]
        lo = np.maximum(np.floor(ijkc.min(0)).astype(int) - margin_vox, 0)
        hi = np.minimum(np.ceil(ijkc.max(0)).astype(int) + margin_vox,
                        np.array(self.shape))
        if np.any(hi <= lo):
            return np.zeros(self.shape, np.uint8), {"planes": 0, "empty": True}
        # 2D hulls of each contour polygon's (x,y) projection
        offs = np.concatenate([[0], np.cumsum(surface.polys)]).astype(int)
        hulls = [_convex_hull_2d(P[offs[k]:offs[k + 1], :2])
                 for k in range(len(surface.polys))]
        mask = np.zeros(self.shape, np.uint8)
        ii, jj = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]),
                             indexing="ij")
        ijwin = np.stack([ii.ravel(), jj.ravel()], 1)
        done = 0
        for k, ijk, lps in self.centers(inside_box=(lo, hi, (lo[2], hi[2])), ij=ijwin):
            dj = hi[1] - lo[1]
            block = mask[lo[0]:hi[0], lo[1]:hi[1], k]        # 2D view (strided)
            cand = ~_outside_all_hulls(lps[:, :2], hulls)
            idx = np.nonzero(cand)[0]
            for s in range(0, len(idx), chunk):
                sub = idx[s:s + chunk]
                block[sub // dj, sub % dj] = surface.inside(lps[sub]).astype(np.uint8)
            done += 1
        return mask, {"planes": done, "ijk_window": [lo.tolist(), hi.tolist()]}
