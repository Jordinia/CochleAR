# P0-5 gate: gamma-index sanity on REAL patient dose pairs (not synthetic only).
# For each patient: ref = RTDOSE native grid (series A), test = RTDOSE native
# grid (series B) -- two per-space copies of the same plan, each kept in its
# ORIGINAL physical coordinates (LPS mm); no registration applied.
# Controls: identity (ref vs itself) and two negatives (+4 mm shift along
# storage axis 0, +5 % dose scale on the test grid).
# Normalization = per-patient Rx from RTPLAN (rtplan_rx_private_full.json);
# 3 %/2 mm, low-dose cutoff 10 % of norm. VS-SEG-222 (Rx=100) and VS-SEG-001
# (known RTDOSE pair mismatch) are expected special cases, reported not hidden.
import glob
import json
import sys

import numpy as np
import pydicom

ROOT = "/workspace/aiim-gamma-knife-research"
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, f"{ROOT}/scripts")
from gamma3d import gamma_3d, gamma_pass_rate  # noqa: E402
from preprocess_v1 import dose_grid, dose_array  # noqa: E402

OUT = f"{ROOT}/data/audit/gamma_realpairs.jsonl"
PIDS = [f"VS-SEG-{i:03d}" for i in
        (1, 2, 5, 11, 20, 36, 38, 63, 91, 174, 222, 236)]


def load_rx():
    best = {}
    for r in json.load(open(f"{ROOT}/data/audit/rtplan_rx_private_full.json")):
        p = r["pid"]
        if r.get("rx") and (p not in best or r["rx"] > best[p]):
            best[p] = r["rx"]
    return best


def flat_rtdose(dirpath):
    """Legacy flat RTIMAGE RTDOSE: one multi-frame file per series
    (InstanceNumber may be absent -- do not rely on it)."""
    for f in sorted(glob.glob(f"{dirpath}/*.dcm")):
        d = pydicom.dcmread(f, stop_before_pixels=True)
        if "DoseGridScaling" in d:
            full = pydicom.dcmread(f)
            g = dose_grid(full)
            return g, dose_array(full, g)
    raise RuntimeError(f"no RTDOSE in {dirpath}")


def to_zyx(arr_xyz, g):
    """Production (x,y,z) array + corner-origin grid -> gamma3d's (z,y,x),
    ascending positive spacing via axis reflections (isometries, applied
    identically to ref and test)."""
    M = np.array(g["M"], float)
    off = np.array(g["off"], float)
    a = np.asarray(arr_xyz, np.float64).transpose(2, 1, 0)
    S = np.abs(M).sum(0)
    origin = off.copy()
    for k in range(3):
        if M[k, k] < 0:
            a = np.flip(a, k)
            origin[k] = off[k] + M[k, k] * (g["shape"][k] - 1)
    return np.ascontiguousarray(a), tuple(S[::-1]), tuple(origin[::-1])


rows = []
rx_map = load_rx()
for pid in PIDS:
    pdir = f"{ROOT}/data/idc/vestibular_schwannoma_seg/{pid}"
    dirs = sorted(glob.glob(f"{pdir}/*/RTDOSE_*"))
    if len(dirs) < 2:
        rows.append(dict(pid=pid, status="single_rtdose"))
        continue
    try:
        ga, va = flat_rtdose(dirs[0])
        gb, vb = flat_rtdose(dirs[1])
    except Exception as e:  # noqa: BLE001
        rows.append(dict(pid=pid, status=f"load_error:{e}"))
        continue
    va_z, va_sp, va_or = to_zyx(va, ga)
    vb_z, vb_sp, vb_or = to_zyx(vb, gb)
    rx = rx_map.get(pid)
    norm = rx if rx else max(va.max(), vb.max())
    kw = dict(dose_percent=3.0, distance_mm=2.0, normalisation_dose=norm)
    cases = {}
    g = gamma_3d(va_z, va_sp, va_or, va_z, va_sp, va_or, **kw)
    cases["identity"] = dict(pr=round(gamma_pass_rate(g)[0], 4),
                             mean=round(float(np.nanmean(g)), 4))
    g = gamma_3d(va_z, va_sp, va_or, vb_z, vb_sp, vb_or, **kw)
    cases["pair_native"] = dict(pr=round(gamma_pass_rate(g)[0], 4),
                                mean=round(float(np.nanmean(g)), 4),
                                max=round(float(np.nanmax(g)), 3),
                                analysed=int(np.isfinite(g).sum()))
    g2 = gamma_3d(va_z, va_sp, va_or, vb_z, vb_sp,
                  tuple(np.array(vb_or) + np.array([4.0, 0.0, 0.0])), **kw)
    cases["pair_shift4mm"] = dict(pr=round(gamma_pass_rate(g2)[0], 4),
                                  mean=round(float(np.nanmean(g2)), 4))
    g3 = gamma_3d(va_z, va_sp, va_or, vb_z * 1.05, vb_sp, vb_or, **kw)
    cases["pair_scale105"] = dict(pr=round(gamma_pass_rate(g3)[0], 4),
                                  mean=round(float(np.nanmean(g3)), 4))
    rows.append(dict(pid=pid, status="ok", rx=rx, norm=round(float(norm), 2),
                     shape=list(va.shape), dmax_a=round(float(va.max()), 2),
                     dmax_b=round(float(vb.max()), 2), cases=cases))
    print(pid, rows[-1]["cases"]["pair_native"], flush=True)

with open(OUT, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
ok = [r for r in rows if r["status"] == "ok"]
if ok:
    pr = np.array([r["cases"]["pair_native"]["pr"] for r in ok])
    idp = np.array([r["cases"]["identity"]["pr"] for r in ok])
    s4 = np.array([r["cases"]["pair_shift4mm"]["pr"] for r in ok])
    s5 = np.array([r["cases"]["pair_scale105"]["pr"] for r in ok])
    print(f"n={len(ok)} identity PR med {np.median(idp):.4f}; native pair PR "
          f"min {pr.min():.4f} med {np.median(pr):.4f}; shift4 PR med "
          f"{np.median(s4):.4f}; scale105 PR med {np.median(s5):.4f}")
else:
    print("NO OK PATIENTS")
