"""Synthetic regression tests for slab_resample (preprocess_v1).

Guards two 2026-11-30 bugs:
  1. slab-local z indices made every output slab a copy of slab 0;
  2. map_coordinates sampled at (ijk + 0.5), i.e. half-voxel off-centre,
     because lps_to_ijk returns centre coordinates in the ijk+0.5 space.
Run: python3 tests/test_resample.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from preprocess_v1 import slab_resample  # noqa: E402


def _grid(spacing, shape, off=(0.0, 0.0, 0.0)):
    M = np.diag(np.asarray(spacing, float))
    return dict(M=M, off=np.asarray(off, float), shape=tuple(shape),
                spacing=tuple(spacing))


def test_identity_roundtrip_and_locality():
    g = _grid((1.0, 2.0, 0.7), (9, 7, 20))
    rng = np.random.default_rng(0)
    src = rng.random(g["shape"]).astype(np.float32)
    out, _ = slab_resample(g, src, g, slab=4)
    assert np.allclose(out, src, atol=1e-5), "identity resample must be exact"
    # locality: a single hot voxel at slab-interior z must land exactly there
    src2 = np.zeros(g["shape"], np.float32)
    src2[4, 3, 17] = 5.0  # z=17 is in the 5th slab (slab=4 -> [16,20))
    out2, _ = slab_resample(g, src2, g, slab=4)
    assert out2[4, 3, 17] > 4.9
    assert out2[:, :, :16].max() < 1e-6, "hot voxel leaked to lower slabs"


def test_known_translation():
    srcg = _grid((1.0, 1.0, 1.0), (6, 6, 12))
    # dst grid shifted +3 mm in LPS z and +1 mm in x relative to src
    dstg = _grid((1.0, 1.0, 1.0), (6, 6, 12), off=(1.0, 0.0, 3.0))
    src = np.zeros(srcg["shape"], np.float32)
    src[2, 4, 8] = 10.0  # centre LPS = (2.5, 4.5, 8.5)
    out, _ = slab_resample(dstg, src, srcg, slab=4)
    # dst voxel (i,j,k) centre LPS = (i+0.5+1, j+0.5, k+0.5+3);
    # hot src centre LPS (2.5, 4.5, 8.5) -> dst ijk (1, 4, 5)
    assert abs(out[1, 4, 5] - 10.0) < 1e-4, (
        f"expected 10 Gy at translated voxel, got {out[1, 4, 5]}")
    assert out.max() < 10.0 + 1e-4 and (out > 1e-3).sum() <= 8


def test_anisotropic_halfvoxel():
    # spacing != 1 with a sub-voxel relative offset: catches a missing
    # (ijk+0.5) shift, which leaves a half-voxel smear even at identity
    srcg = _grid((1.0, 1.0, 2.0), (7, 7, 10))
    dstg = _grid((1.0, 1.0, 2.0), (7, 7, 10), off=(0.0, 0.0, 1.0))  # +half z
    src = np.zeros(srcg["shape"], np.float32)
    src[3, 3, 5] = 4.0   # centre LPS (3.5, 3.5, 2*5.5 = 11.0)
    out, _ = slab_resample(dstg, src, srcg, slab=4)
    # dst centre z = 1 + 2(k+0.5) = 11 -> k = 4.5 -> split k=4/5
    assert out[3, 3, 4] == 2.0 and out[3, 3, 5] == 2.0, \
        f"half-voxel split wrong: {out[3, 3, 4]}, {out[3, 3, 5]}"
    assert out[3, 3, 3] == 0.0 and out[3, 3, 6] == 0.0


def test_slab_invariance():
    g = _grid((1.3, 0.8, 1.1), (11, 9, 23))
    rng = np.random.default_rng(1)
    src = rng.random(g["shape"]).astype(np.float32)
    a, _ = slab_resample(g, src, g, slab=4)
    b, _ = slab_resample(g, src, g, slab=7)
    c, _ = slab_resample(g, src, g, slab=1000)
    assert np.allclose(a, b, atol=1e-5) and np.allclose(a, c, atol=1e-5), \
        "output must not depend on slab size"


def test_lps_map_translation():
    srcg = _grid((1.0, 1.0, 1.0), (5, 5, 10))
    dstg = _grid((1.0, 1.0, 1.0), (5, 5, 10))
    src = np.zeros(srcg["shape"], np.float32)
    src[2, 2, 6] = 8.0  # centre (2.5, 2.5, 6.5)
    # lps_map shifts sampling point by z-2 => dst k=8 samples z=6.5
    out, _ = slab_resample(dstg, src, srcg, slab=4,
                           lps_map=lambda l: l + np.array([0, 0, -2.0]))
    assert abs(out[2, 2, 8] - 8.0) < 1e-4


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
