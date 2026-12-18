import json, os, sys
import numpy as np

def load(path):
    """Return {structure_name: Nx3 LPS points} from one contours.json (list of one item here)."""
    out = {}
    for item in json.load(open(path)):
        polys = item["LPS_contour_points"]
        pts = np.concatenate([np.asarray(c, float).reshape(-1, 3) for c in polys], axis=0)
        out[item["structure_name"].strip().lower()] = pts
    return out

def read_tfm(path):
    lines = [l for l in open(path) if not l.startswith("#")]
    params = fixed = None
    for i, l in enumerate(lines):
        if l.startswith("Parameters:"):
            params = list(map(float, l.split(":", 1)[1].split()))
            fixed = list(map(float, lines[i + 1].split(":", 1)[1].split()))
    p, f = np.array(params), np.array(fixed)
    M, t = np.array(p[:9]).reshape(3, 3), np.array(p[9:12])
    c = f[0] if len(f) and f[0] != 0 else 0.0
    center = np.array([c, c, c]) if np.any(f[:3]) else np.zeros(3)
    def fwd(x):  return (M @ (x - center).T).T + center + t
    Minv = np.linalg.inv(M)
    def inv(x):  return (Minv @ ((x - center) - t).T).T + center
    return fwd, inv

def nn(A, B):
    """mean nearest-neighbour distance A->B, pure numpy"""
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1))
    return float(d.min(axis=1).mean())

for n in sys.argv[1:]:
    p1 = f"data/supplementary/contours_json/contours/vs_gk_{n}_t1/contours.json"
    p2 = f"data/supplementary/contours_json/contours/vs_gk_{n}_t2/contours.json"
    tf1 = f"data/supplementary/tfm/registration_matrices/vs_gk_{n}_t1/inv_T1_LPS_to_T2_LPS.tfm"
    tf2 = f"data/supplementary/tfm/registration_matrices/vs_gk_{n}_t2/inv_T2_LPS_to_T1_LPS.tfm"
    if not all(os.path.exists(p) for p in (p1, p2, tf1, tf2)):
        print(n, "MISSING", [p for p in (p1, p2, tf1, tf2) if not os.path.exists(p)]); continue
    c1, c2 = load(p1), load(p2)
    fwd, inv = read_tfm(tf1)
    fwd2, inv2 = read_tfm(tf2)
    common = sorted(set(c1) & set(c2))
    print(f"--- vs_gk_{n} (VS-SEG-{int(n):03d}) common: {common}")
    for k in common:
        A, B = c1[k], c2[k]
        print(f"  {k:9s} raw={nn(A,B):7.2f}  tfm1fwd={nn(fwd(A),B):7.2f}  tfm1inv={nn(inv(A),B):7.2f}"
              f"  tfm2fwd={nn(fwd2(A),B):7.2f}  tfm2inv={nn(inv2(A),B):7.2f}   |A|={len(A)} |B|={len(B)}")
