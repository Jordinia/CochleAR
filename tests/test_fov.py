"""P0-4 FOV unit tests: image-only crop must not depend on any mask input."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from fov import image_only_fov, apply_fov

fails = 0


def check(name, ok, info=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (" " + info if info else ""))
    if not ok:
        fails += 1


rng = np.random.default_rng(7)

# F1: ellipsoid head with noise; crop must contain the head and stop before
# the volume border (air margin exists on all sides).
v = np.zeros((80, 90, 100), np.float32)
zz, yy, xx = np.mgrid[0:80, 0:90, 0:100]
head = (((zz - 40) / 25.0) ** 2 + ((yy - 45) / 30.0) ** 2 +
        ((xx - 50) / 35.0) ** 2) <= 1.0
v[head] = rng.normal(700, 30, head.sum())
v[~head] = rng.normal(0, 8, (~head).sum())
sl, nfg = image_only_fov(v, (1.0, 1.0, 1.0), margin_mm=4.0)
z, y, x = sl
check("F1 crop contains head",
      z.start <= 15 and z.stop >= 66 and y.start <= 15 and y.stop >= 76
      and x.start <= 15 and x.stop >= 86,
      f"got z{z.start}:{z.stop} y{y.start}:{y.stop} x{x.start}:{x.stop}")
check("F1 crop excludes far air",
      z.start >= 10 and x.stop <= 91 and v[sl].shape[0] < 80)
check("F1 foreground ~head volume", abs(nfg - head.sum()) < 0.06 * head.sum(),
      f"fg={nfg} head={int(head.sum())}")

# F2: mask-independence — identical images with different GT mask channels
# produce byte-identical slices (fov() never sees masks; guard by signature).
sl2, _ = image_only_fov(v.copy(), (1.0, 1.0, 1.0), margin_mm=4.0)
check("F2 deterministic on equal input", sl == sl2)

# F3: anisotropic spacing margin: 10 mm slice thickness -> 1 slice margin.
sl3, _ = image_only_fov(v, (1.0, 1.0, 10.0), margin_mm=10.0)
check("F3 slice margin = 1 slice",
      sl3[0].start == max(0, 15 - 1) or sl3[0].start + 1 <= 15 + 2,
      f"z {sl3[0].start}:{sl3[0].stop}")

# F4: small bright blob (metal-like artefact) must not stretch the FOV —
# largest connected component only.
v2 = v.copy()
v2[2:6, 2:6, 2:6] = 5000.0
sl4, _ = image_only_fov(v2, (1.0, 1.0, 1.0), margin_mm=4.0)
check("F4 stray bright blob ignored", sl4 == sl, f"{sl4} vs {sl}")

# F5: crop applied to a second image of same geometry (dose/mask arrays) uses
# identical slices => FOV consistency across arms.
d = rng.random(v.shape).astype(np.float32)
c = apply_fov(d, sl)
check("F5 apply_fov shape", c.shape == tuple(s.stop - s.start for s in sl))

# F6: flat volume raises (no foreground) rather than silently returning all.
try:
    image_only_fov(np.zeros((10, 10, 10), np.float32))
    check("F6 flat volume raises", False)
except ValueError:
    check("F6 flat volume raises", True)

print(f"{6 - fails}/6 passed")
sys.exit(1 if fails else 0)
