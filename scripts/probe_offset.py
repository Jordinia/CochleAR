"""probe_offset — batch: per protocol patient, T1-frame RTDOSE vs rasterized TV.
Records: Rx (T1 RTPLAN), dose max, isodose(0.6*max) surface points, TV voxels,
TV centroid, iso centroid, offset_mm (TV - iso in LPS), Dice(iso, TV) at zero
shift. Output JSONL for the audit ledger. No grid search; documentation only.
"""
import sys, json, os
sys.path.insert(0, "scripts")
import numpy as np, pydicom
from scipy import ndimage
from preprocess_v1 import (rt_files_by_mod, mr_grid, dose_grid, dose_array,
                           grid_affine, lps_to_ijk, rasterize_rtstruct)

COHORT = json.load(open("data/audit/core_cohort_v1_1_strict.json"))
pats = sorted(COHORT["patients"] if isinstance(COHORT, dict) else COHORT)

# audit-only ROI-name extensions (TV/volume variants beyond production map)
AUDIT_ROIS = {"tv": 1, "vol 2y": 1, "tumour": 1, "tvt1": 1, "vol2y": 1,
              "vol 1y": 1, "vol1y": 1, "vol 3y": 1, "vol3y": 1, "vol 2.5y": 1,
              "vol2.5y": 1, "vol 2.5": 1, "vol2.5": 1, "vol2014": 1,
              "vol2015": 1, "vol2016": 1, "vol2017": 1, "vol2018": 1,
              "vol16": 1, "vol20mo": 1, "vol3m": 1, "vol1": 1,
              "vol t2 2y": 1, "vol2018_ciss": 1, "vol2016ciss": 1}

out = open(sys.argv[1] if len(sys.argv) > 2 else "data/audit/dose_offset_probe.jsonl", "w")
for pat in (sys.argv[2:] or pats):
    rec = {"patient": pat}
    try:
        g1 = mr_grid(sorted(set(rt_files_by_mod(pat, "MR", "T1"))))
        ds = pydicom.dcmread(sorted(set(rt_files_by_mod(pat, "RTSTRUCT", "T1")))[0])
        lab, stat = rasterize_rtstruct(ds, AUDIT_ROIS, g1)
        tv = lab == 1
        dd = pydicom.dcmread(sorted(set(rt_files_by_mod(pat, "RTDOSE", "T1")))[0])
        dg = dose_grid(dd)
        arr = dose_array(dd, dg)
        thr = 0.6 * arr.max()
        hot = np.argwhere(arr >= thr) + 0.5
        lps = (np.c_[hot, np.ones(len(hot))] @ grid_affine(dg).T)[:, :3]
        j = lps_to_ijk(g1, lps)
        sh = np.array(g1["shape"])
        ok = ((j >= 0) & (j < sh)).all(1)
        iso = np.zeros(g1["shape"], bool)
        ii = j[ok].astype(int)
        iso[ii[:, 0], ii[:, 1], ii[:, 2]] = True
        step = np.sqrt((g1["M"] ** 2).sum(0))
        c_iso = np.array(ndimage.center_of_mass(iso)) * step if iso.any() else None
        c_tv = np.array(ndimage.center_of_mass(tv)) * step if tv.any() else None
        off = (c_tv - c_iso) if (c_iso is not None and c_tv is not None) else None
        dice = (2.0 * (iso & tv).sum() / (iso.sum() + tv.sum())
                if iso.any() and tv.any() else 0.0)
        rx = None
        try:
            rp = pydicom.dcmread(sorted(set(rt_files_by_mod(pat, "RTPLAN", "T1")))[0])
            rx = [float(dr.TargetPrescriptionDose)
                  for dr in rp.DoseReferenceSequence
                  if hasattr(dr, "TargetPrescriptionDose")]
        except Exception as e:
            rec["rx_err"] = str(e)
        rec.update(dict(
            tv_vox=int(tv.sum()), iso_vox=int(iso.sum()),
            dose_max_gy=round(float(arr.max()), 2), thr_gy=round(float(thr), 2),
            rx=rx, dice_zero_shift=round(float(dice), 4),
            offset_mm=[round(float(x), 1) for x in off] if off is not None else None,
            offset_norm_mm=round(float(np.linalg.norm(off)), 1) if off is not None else None,
        ))
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    out.write(json.dumps(rec) + "\n")
    out.flush()
out.close()
print("wrote data/audit/dose_offset_probe.jsonl", len(pats), "patients")
