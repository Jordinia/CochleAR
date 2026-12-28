#!/usr/bin/env python3
"""Did the planners steer dose away from the cochlea?

For each patient in the 142-case cohort, and for each of its two DICOM bundles
(the T1-frame copy and the T2-frame copy of structure set + plan + dose):

  observed  = mean dose inside the cochlea contour
  expected  = mean dose at the same distance from the tumour surface,
              in all other directions (voxels > 10 mm from the cochlea)
  percentile = where the cochlea dose falls among those same-distance doses
               (0.5 = no different from other directions, < 0.5 = lower)

If dose fell off with distance alone, observed ~ expected and percentile ~ 0.5.
Clearly lower values mean the plans shaped dose away from the cochlea.

The script also recomputes the audit's cohort numbers (cochlea mean dose,
share over 4 Gy, tumour-cochlea gap, tumour coverage, D95) as a sanity check.
Reads only the dataset; writes per_bundle.csv and prints a summary.
"""
import argparse
import collections
import csv
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
from cochlear_dose.dicom_io import SUBSAMPLES, TUMOUR_NAMES, dose_grid, first_dicom, index_folder, rasterize, rasterize_union, resolve_bundles, roi_contours  # moved unchanged to cochlear_dose/dicom_io.py
AUDIT_DOSE_EXCLUSIONS = {"VS-SEG-001": "T1 dose displaced (audit)", "VS-SEG-222": "Rx exported as 100 (audit)"}
SHELL_HALF_WIDTH_MM = 0.5     # same distance = within +/- 0.5 mm
FAR_FROM_COCHLEA_MM = 10.0    # reference voxels must be this far from the cochlea
CONTROL_SIGMAS_MM = (2.0, 3.0, 4.0)   # blur widths for the no-planning control dose
PROFILE_MM = (1, 2, 3, 4, 5, 6)       # shells used to compare control vs real dose fall-off


# ---------------------------------------------------------------- indexing
# ---------------------------------------------------------------- geometry
# ---------------------------------------------------------------- one patient


def analyse_bundle(b):
    import pydicom
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree

    rd = pydicom.dcmread(b["dose"])
    rs = pydicom.dcmread(b["struct"])
    plan = pydicom.dcmread(b["plan"], stop_before_pixels=True)
    rx = float(plan.DoseReferenceSequence[0].TargetPrescriptionDose)

    D, x0, y0, z, dr, dc, dz = dose_grid(rd)
    tum_planes, tum_pts, tum_spread, tum_names = roi_contours(rs, lambda n: n in TUMOUR_NAMES)
    coc_planes, coc_pts, coc_spread, coc_names = roi_contours(rs, lambda n: n.startswith("cochlea"))
    tum = rasterize_union(tum_planes, x0, y0, z, dr, dc, dz, D.shape) >= 0.5
    coc = rasterize_union(coc_planes, x0, y0, z, dr, dc, dz, D.shape)
    if not tum.any() or not (coc > 0).any():
        raise ValueError("empty tumour or cochlea mask on the dose grid")

    sampling = (dz, dr, dc)
    dist = distance_transform_edt(~tum, sampling=sampling) - distance_transform_edt(tum, sampling=sampling)
    far = distance_transform_edt(coc <= 0, sampling=sampling) > FAR_FROM_COCHLEA_MM

    in_coc = coc > 0
    w = coc[in_coc].astype(float)
    d_c, D_c = dist[in_coc], D[in_coc]
    lo, hi = d_c.min() - SHELL_HALF_WIDTH_MM, d_c.max() + SHELL_HALF_WIDTH_MM
    cand = far & (dist >= lo) & (dist <= hi)

    real = shell_stats(D, in_coc, w, d_c, dist, cand)
    gap = float(cKDTree(tum_pts).query(coc_pts)[0].min()) if len(tum_pts) and len(coc_pts) else np.nan
    D_t = D[tum]

    # No-planning control: tumour mask blurred the same way in every direction.
    # It depends on tumour shape only, so any cochlea "sparing" it shows is geometry, not planning.
    from scipy.ndimage import gaussian_filter
    control = {}
    prof_real = falloff_profile(D, dist, far)
    for s in CONTROL_SIGMAS_MM:
        S = gaussian_filter(tum.astype(np.float32), sigma=(s / dz, s / dr, s / dc))
        st = shell_stats(S, in_coc, w, d_c, dist, cand)
        control[f"ctrl{s:g}_percentile"] = st["percentile"]
        control[f"ctrl{s:g}_ratio"] = st["observed"] / st["expected"] if st["expected"] else np.nan
        control[f"ctrl{s:g}_falloff_rms"] = float(np.sqrt(np.nanmean((falloff_profile(S, dist, far) - prof_real) ** 2)))

    return {
        "rx": rx,
        "tumour_rois": "|".join(tum_names), "cochlea_rois": "|".join(coc_names),
        "tumour_cc": tum.sum() * dz * dr * dc / 1000,
        "coverage_pct": 100 * (D_t >= rx).mean(),
        "tumour_d95": float(np.percentile(D_t, 5)),
        "cochlea_voxels": float(w.sum()),
        "cochlea_mean": float((w * D_c).sum() / w.sum()),
        "cochlea_max": float(D_c.max()),
        "gap_mm": gap,
        "cochlea_dist_mm": float((w * d_c).sum() / w.sum()),
        "expected_mean": real["expected"],
        "percentile": real["percentile"],
        "ref_voxels_min": real["ref_voxels_min"],
        "voxels_without_ref": real["voxels_without_ref"],
        "contour_z_spread_mm": max(tum_spread, coc_spread),
        "dose_grid": "x".join(map(str, D.shape)),
        **control,
    }


def shell_stats(vol, in_coc, w, d_c, dist, cand):
    """Cochlea value of `vol` vs the same-distance shell elsewhere: weighted observed, expected, percentile."""
    V_c = vol[in_coc]
    ref_d, ref_V = dist[cand], vol[cand]
    exp_v, pct_v, n_ref = [], [], []
    for dv, Vv in zip(d_c, V_c):
        sel = ref_V[np.abs(ref_d - dv) <= SHELL_HALF_WIDTH_MM]
        n_ref.append(len(sel))
        if len(sel) < 50:
            exp_v.append(np.nan); pct_v.append(np.nan); continue
        exp_v.append(sel.mean())
        pct_v.append((sel < Vv).mean() + 0.5 * (sel == Vv).mean())
    exp_v, pct_v = np.array(exp_v), np.array(pct_v)
    ok = ~np.isnan(exp_v)
    wavg = lambda a: float((w[ok] * a[ok]).sum() / w[ok].sum()) if ok.any() else np.nan
    return {"observed": float((w * V_c).sum() / w.sum()), "expected": wavg(exp_v), "percentile": wavg(pct_v),
            "ref_voxels_min": int(min(n_ref)), "voxels_without_ref": int((~ok).sum())}


def falloff_profile(vol, dist, far):
    """Mean value in shells 2..6 mm outside the tumour (away from the cochlea), relative to the 1 mm shell."""
    # Voxel-centre distances are never within 0.5 mm of the surface, so the 1 mm shell is the reference.
    vals = []
    for r in PROFILE_MM:
        shell = vol[far & (np.abs(dist - r) <= SHELL_HALF_WIDTH_MM)]
        vals.append(shell.mean() if shell.size else np.nan)
    vals = np.array(vals)
    return vals[1:] / vals[0]


def process_patient(item):
    patient, files = item
    rows = []
    try:
        bundles = resolve_bundles(files)
    except Exception as e:
        return [{"patient": patient, "error": f"bundle resolution: {e!r}"[:200]}]
    for b in bundles:
        row = {"patient": patient, "bundle": b["mr"]}
        if "error" in b:
            row["error"] = b["error"]
        else:
            try:
                row.update(analyse_bundle(b))
            except Exception as e:
                row["error"] = repr(e)[:200]
        rows.append(row)
    return rows


# ---------------------------------------------------------------- cohort + summary
def cohort(files_by_patient):
    import pydicom
    keep, funnel = [], collections.Counter()
    for p, files in sorted(files_by_patient.items()):
        names = set()
        for f in files:
            if f["modality"] == "RTSTRUCT":
                rs = pydicom.dcmread(f["path"], stop_before_pixels=True)
                names |= {str(r.ROIName).lower() for r in rs.StructureSetROISequence}
        if not any(n.startswith("cochlea") for n in names):
            funnel["no whole-cochlea contour"] += 1
        elif not names & TUMOUR_NAMES:
            funnel["no VS target (meningioma only)"] += 1
        elif p in AUDIT_DOSE_EXCLUSIONS:
            funnel[f"{p}: {AUDIT_DOSE_EXCLUSIONS[p]}"] += 1
        else:
            keep.append(p)
    return keep, funnel


def describe(x):
    x = np.asarray([v for v in x if v == v], float)
    if len(x) == 0:
        return "n=0"
    return (f"n={len(x)} mean={x.mean():.2f} sd={x.std(ddof=1) if len(x) > 1 else 0:.2f} "
            f"median={np.median(x):.2f} [{np.percentile(x, 25):.2f}, {np.percentile(x, 75):.2f}]")


def summarise(rows):
    from scipy.stats import wilcoxon
    good = [r for r in rows if "error" not in r]
    bad = [r for r in rows if "error" in r]
    print(f"\n== Bundles analysed: {len(good)} ok, {len(bad)} failed")
    for r in bad[:10]:
        print("  FAIL", r["patient"], r.get("bundle", ""), r["error"])
    print("  bundle labels:", dict(collections.Counter(r.get("bundle", "?") for r in rows)))

    def pick(label):
        out = {}
        for r in good:
            if r["bundle"].rstrip("*") == label:
                out[r["patient"]] = r
        return out

    t1, t2 = pick("T1"), pick("T2")
    common = sorted(set(t1) & set(t2))
    if common:
        diff = [abs(t1[p]["cochlea_mean"] - t2[p]["cochlea_mean"]) for p in common]
        print(f"\n== T1 vs T2 copy, cochlea mean dose |difference| (Gy): {describe(diff)}  max={max(diff):.2f}")

    for label, sel in (("T1", t1), ("T2", t2)):
        rs = list(sel.values())
        if not rs:
            continue
        cm = [r["cochlea_mean"] for r in rs]
        gap = [r["gap_mm"] for r in rs]
        print(f"\n== {label} copy: cohort numbers (audit values in brackets)")
        print(f"  patients: {len(rs)}  [142]")
        print(f"  cochlea mean dose Gy: {describe(cm)}  [3.13 +/- 1.07, median 2.86]")
        print(f"  over 4 Gy: {sum(c > 4 for c in cm)} = {100 * np.mean([c > 4 for c in cm]):.1f}%  [18.3%]")
        print(f"  gap mm: {describe(gap)}  [median 2.06]")
        print(f"  gap < 3 mm: {100 * np.mean([g < 3 for g in gap]):.1f}%  [73.2%]")
        print(f"  gap tertile cut points: {np.percentile(gap, 33.33):.2f}, {np.percentile(gap, 66.67):.2f}  [1.61, 2.70]")
        print(f"  tumour coverage %: {describe([r['coverage_pct'] for r in rs])}  [93.32 +/- 2.75]")
        print(f"  tumour D95 Gy: {describe([r['tumour_d95'] for r in rs])}  [12.57]")
        print(f"  cochlea voxels: {describe([r['cochlea_voxels'] for r in rs])}  [~40]")
        print(f"  max contour z-spread mm (0 = planar): {max(r['contour_z_spread_mm'] for r in rs):.2f}")

        obs = np.array([r["cochlea_mean"] for r in rs])
        exp = np.array([r["expected_mean"] for r in rs])
        pct = np.array([r["percentile"] for r in rs])
        ok = ~np.isnan(exp) & ~np.isnan(pct)
        print(f"\n== {label} copy: is the cochlea dose lower than the same-distance dose?")
        print(f"  patients with a reference shell: {ok.sum()}")
        print(f"  observed Gy: {describe(obs[ok])}")
        print(f"  expected Gy: {describe(exp[ok])}")
        print(f"  observed - expected Gy: {describe(obs[ok] - exp[ok])}")
        print(f"  ratio observed / expected: {describe(obs[ok] / exp[ok])}")
        if ok.sum() > 5:
            print(f"  Wilcoxon observed vs expected: p = {wilcoxon(obs[ok], exp[ok]).pvalue:.2e}")
            print(f"  percentile (0.5 = no sparing): {describe(pct[ok])}; "
                  f"below 0.5 in {100 * np.mean(pct[ok] < 0.5):.0f}% of patients; "
                  f"Wilcoxon vs 0.5: p = {wilcoxon(pct[ok] - 0.5).pvalue:.2e}")
        gaps = np.array([r["gap_mm"] for r in rs])
        for name, m in (("gap < 1.61", gaps < 1.61), ("1.61-2.70", (gaps >= 1.61) & (gaps <= 2.70)), ("gap > 2.70", gaps > 2.70)):
            m = m & ok
            if m.sum():
                print(f"  {name:11s} n={m.sum():3d}  median obs-exp={np.median(obs[m] - exp[m]):+.2f} Gy  "
                      f"median percentile={np.median(pct[m]):.2f}")

        print(f"\n== {label} copy: no-planning control (tumour shape blurred equally in every direction)")
        print("  falloff_rms: how far the control's dose fall-off (2-6 mm, relative to 1 mm) is from the real one; lower = closer")
        print(f"  real dose: median percentile={np.median(pct[ok]):.2f}  median ratio={np.median(obs[ok] / exp[ok]):.2f}")
        tert = (("<1.61", gaps < 1.61), ("1.61-2.70", (gaps >= 1.61) & (gaps <= 2.70)), (">2.70", gaps > 2.70))
        for s in CONTROL_SIGMAS_MM:
            cp = np.array([r.get(f"ctrl{s:g}_percentile", np.nan) for r in rs], float)
            cr = np.array([r.get(f"ctrl{s:g}_ratio", np.nan) for r in rs], float)
            fr = np.array([r.get(f"ctrl{s:g}_falloff_rms", np.nan) for r in rs], float)
            m = ok & ~np.isnan(cp)
            if m.sum() < 6:
                continue
            by_t = "  ".join(f"{n}:{np.median(cp[t & m]):.2f}" for n, t in tert if (t & m).any())
            print(f"  blur {s:g} mm: falloff_rms={np.nanmedian(fr):.3f}  control percentile median={np.median(cp[m]):.2f} "
                  f"ratio={np.median(cr[m]):.2f}  | real minus control median={np.median(pct[m] - cp[m]):+.2f}, "
                  f"real lower in {100 * np.mean(pct[m] < cp[m]):.0f}%, Wilcoxon p={wilcoxon(pct[m], cp[m]).pvalue:.2e}"
                  f"  | control by gap {by_t}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N cohort patients (smoke test)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    folders = [os.path.join(args.data, d) for d in sorted(os.listdir(args.data))
               if os.path.isdir(os.path.join(args.data, d))]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        index = [i for i in ex.map(index_folder, folders, chunksize=32) if i]
    files_by_patient = collections.defaultdict(list)
    for i in index:
        files_by_patient[i["patient"]].append(i)
    print(f"== Index: {len(folders)} folders, {len(files_by_patient)} patients")

    keep, funnel = cohort(files_by_patient)
    print(f"== Cohort: {len(keep)} kept  [audit: 142]")
    for k, n in funnel.items():
        print(f"  excluded {n:3d}  {k}")
    if args.limit:
        keep = keep[:args.limit]
        print(f"  smoke test: first {len(keep)} patients only")

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = [r for rs in ex.map(process_patient, [(p, files_by_patient[p]) for p in keep]) for r in rs]

    fields = ["patient", "bundle", "error", "rx", "tumour_rois", "cochlea_rois", "tumour_cc", "coverage_pct",
              "tumour_d95", "cochlea_voxels", "cochlea_mean", "cochlea_max", "gap_mm", "cochlea_dist_mm",
              "expected_mean", "percentile", "ref_voxels_min", "voxels_without_ref", "contour_z_spread_mm",
              "dose_grid"] + [f"ctrl{s:g}_{k}" for s in CONTROL_SIGMAS_MM for k in ("percentile", "ratio", "falloff_rms")]
    out_csv = os.path.join(args.out, "per_bundle.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print("wrote", out_csv)
    summarise(rows)


if __name__ == "__main__":
    main()
