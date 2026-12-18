# P0-6 resampling fidelity: production dose_t1.npy (MR grid, 0.41/0.41/1.5)
# evaluated AT NATIVE RTDOSE grid points (1x1x2 mm) with gamma3d 3%/2 mm,
# norm = Rx from RTPLAN. Also cohort aggregation of the per-patient
# dose_roundtrip MAE recorded in preprocess v1 meta.json. Negative control:
# production dose shifted +4 mm along x must degrade pass rate.
import glob
import json
import os
import sys

import numpy as np
import pydicom

ROOT = "/workspace/aiim-gamma-knife-research"
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, f"{ROOT}/scripts")
from gamma3d import gamma_3d, gamma_pass_rate  # noqa: E402
from preprocess_v1 import dose_grid, dose_array, slab_resample  # noqa: E402


def to_zyx(arr_xyz, g):
    """Convert production (x,y,z) array + corner-origin grid to gamma3d's
    (z,y,x) + ascending-positive-spacing convention via axis reflections.
    Reflections are isometries and identical for ref/test on the same grid."""
    M = np.array(g["M"], float)
    off = np.array(g["off"], float)
    a = np.asarray(arr_xyz, np.float64).transpose(2, 1, 0)
    S = np.abs(M).sum(0)  # per-axis mm (axis-aligned dose/MR grids)
    origin = off.copy()
    for k in range(3):
        if M[k, k] < 0:
            a = np.flip(a, k)
            origin[k] = off[k] + M[k, k] * (g["shape"][k] - 1)
    return np.ascontiguousarray(a), tuple(S[::-1]), tuple(origin[::-1])


def g_from_meta(meta):
    g = meta["grid"]
    return dict(M=np.array(g["M"], float), off=np.array(g["off"], float),
                shape=tuple(g["shape"]), spacing=tuple(g["spacing"]))


rows = []
metas = sorted(glob.glob(f"{ROOT}/data/preprocessed/v1/*/meta.json"))
mae_all, ratio_all = [], []
for mp in metas:
    pid = os.path.basename(os.path.dirname(mp))
    try:
        meta = json.load(open(mp))
    except Exception:  # noqa: BLE001
        skipped.append(pid)  # truncated meta.json from an interrupted run
        continue
    rt = meta.get("dose_roundtrip")
    if not rt or meta.get("status") != "ok":
        continue
    mae_all.append(rt["mae"])
    nat = [r for r in json.load(open(f"{ROOT}/data/audit/dose_range.json"))
           if r["pid"] == pid]
    if nat:
        dnat = max(r["dmax"] for r in nat)
        ratio_all.append(meta["dose_max_gy"] / dnat if dnat else np.nan)
    rows.append(dict(pid=pid, mae=rt["mae"], p95=rt["p95"], mx=rt["max"],
                     dose_max=meta["dose_max_gy"]))

# gamma detail on a subset (full 145 is KD-tree heavy; subset chosen to span
# Rx 12/13/15 and known flags)
GAMMA_PIDS = ["VS-SEG-002", "VS-SEG-005", "VS-SEG-011", "VS-SEG-020",
              "VS-SEG-036", "VS-SEG-038"]
rx_map = {}
for r in json.load(open(f"{ROOT}/data/audit/rtplan_rx_private_full.json")):
    if r.get("rx"):
        rx_map[r["pid"]] = max(r["rx"], rx_map.get(r["pid"], 0))

grows = []
for pid in GAMMA_PIDS:
    mpath = f"{ROOT}/data/preprocessed/v1/{pid}/meta.json"
    if not os.path.exists(mpath):
        continue
    meta = json.load(open(mpath))
    prod = np.load(f"{ROOT}/data/preprocessed/v1/{pid}/dose_t1.npy")
    gmr = g_from_meta(meta)
    from preprocess_v1 import rt_files_by_mod
    fs_dose = sorted(set(rt_files_by_mod(pid, "RTDOSE", "T1")))
    ds = pydicom.dcmread(fs_dose[0])
    gs = dose_grid(ds)
    nat = dose_array(ds, gs)
    out, _ = slab_resample(gs, prod, gmr, slab=16)
    norm = rx_map.get(pid, float(nat.max()))
    kw = dict(dose_percent=3.0, distance_mm=2.0, normalisation_dose=norm)
    nat_z, nat_sp, nat_or = to_zyx(nat, gs)
    out_z, out_sp, out_or = to_zyx(out, gs)
    g_id = gamma_3d(nat_z, nat_sp, nat_or, out_z, out_sp, out_or, **kw)
    sh = tuple(np.array(out_or) + np.array([0.0, 0.0, 4.0]))  # z axis storage
    g_sh = gamma_3d(nat_z, nat_sp, nat_or, out_z, out_sp, sh, **kw)
    grows.append(dict(pid=pid, norm=round(norm, 1),
                      pr_native_vs_prod=round(gamma_pass_rate(g_id)[0], 4),
                      mean_gamma=round(float(np.nanmean(g_id)), 4),
                      pr_shift4mm=round(gamma_pass_rate(g_sh)[0], 4),
                      analysed=int(np.isfinite(g_id).sum())))
    print(pid, grows[-1], flush=True)

out = dict(
    n_roundtrip=len(mae_all),
    roundtrip_mae=dict(med=float(np.median(mae_all)),
                       p95=float(np.percentile(mae_all, 95)),
                       max=float(np.max(mae_all)), unit="Gy"),
    dmax_ratio=dict(med=float(np.nanmedian(ratio_all)),
                    min=float(np.nanmin(ratio_all)),
                    max=float(np.nanmax(ratio_all)),
                    n=int(np.sum(np.isfinite(ratio_all)))),
    gamma_detail=grows)
json.dump(out, open(f"{ROOT}/data/audit/resample_fidelity.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "gamma_detail"}))
