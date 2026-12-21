#!/usr/bin/env python3
"""Fundus proxy probe: does fluid at the cochlear end of the tumour line up with GCAG's errors? (v2, n = 142)

Why: the literature says cochlear dose is much higher when the tumour fills the end of the internal auditory canal
(fundus / cochlear aperture) than when a fluid cap separates them. Our 12-19 aperture test (aperture_check.py,
jobs 86-88) measured fluid on the STRAIGHT tumour-to-cochlea corridor, which turned out to be mostly bone. Nobody
on the team can read the fundus by eye, and no pretrained model labels it, so this is an automatic proxy.
It is a probe only: no model is refit. If it passes, adding it to GCAG is a separate, later job.

Proxy (fixed 2026-12-21 before any run), on the T2 image with the T2-frame structure set, crop 20 mm around the
cochlea (same loaders as aperture_check.py), no dose read:
  fluid voxels  T2 brighter than halfway between the tumour's median T2 and the patient's fluid level
                (99th percentile of T2 in the crop); same threshold as aperture_check.py
  tip           the tumour voxel closest to the cochlea
  cap region    fluid voxels, outside tumour and cochlea, within CAP_RADIUS_MM of the tip, and no farther from the
                cochlea than the tip is plus CAP_SIDE_MM (keeps the cochlea side, drops the brain-side cistern)
  cap_mm3       PRIMARY. Volume of the cap-region fluid that is connected (26-neighbour) to fluid touching the
                tumour (within SEED_MM of it). Follows the canal instead of a straight line. 0 = no fluid cap.
  tip_fluid_frac  secondary. Share of non-tumour, non-cochlea voxels within TIP_SHELL_MM of the tip that are fluid
                (is the tip bathed in fluid or against bone/tissue?)

Pre-registered reading (written 2026-12-21, before any run):
  residual = GCAG prediction - planned dose (pred_gcag_rerun_ens in gcag_v2/gcag_v2_oof.csv, job 105, MAE 0.5723).
  Expected direction: more fluid cap -> the plan is cooler than GCAG expects -> residual > 0, so rho > 0.
  PRIMARY test: Spearman rho(cap_mm3, residual) in Near (min_dist < 1.83 mm, the 43-patient Near group of all v2
  reports) AND CISS T2 (TSE fluid contrast differs about 9x, aperture_check.py). PASS if rho > 0 and p < 0.05.
  Everything else is reported, not part of the rule: tip_fluid_frac the same way; all CISS patients; cap present
  (cap_mm3 >= CAP_MIN_MM3) vs absent, mean residual in Near CISS; rho of each feature with min_dist (is it just
  distance?); rho with the planned dose after removing min_dist ranks (partial).
  Power note: with about 40 Near CISS patients only rho of about 0.4 or more is reliably detectable.
  PASS -> next job adds cap features to GCAG (judged by the usual paired bootstrap). FAIL -> stop the fundus idea.
QA: one PNG per patient for 12 patients (the 6 largest caps and 6 with none, Near CISS first), an axial slice
through the tip with T2, tumour outline (red), cochlea outline (cyan) and cap fluid (yellow). Only to check the proxy
looks at the right place; nobody here reads them clinically.

Usage: see fundus_proxy_check.slurm. Smoke test: --limit 3 (features only). Then --blind-qa (all patients,
features + QA sheet, residuals not read) to check the geometry BEFORE the test; any fix to the proxy after the
blind QA is written here with its reason, and the test is run only after that.
"""
import argparse
import collections
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
from cochlear_dose.mri_io import CROP_MARGIN_MM, FLUID_PERCENTILE, crop, load_mr, pick_struct  # noqa: E402
from cochlear_dose.dicom_io import TUMOUR_NAMES, index_folder, rasterize_union, roi_contours  # noqa: E402

CAP_RADIUS_MM = 6.0
CAP_SIDE_MM = 2.0
SEED_MM = 1.0
TIP_SHELL_MM = 1.5
CAP_MIN_MM3 = 2.0
NEAR_CUT = 1.83
N_QA = 6
FEATS = ["cap_mm3", "tip_fluid_frac"]


def cap_features(img, tum, coc_frac, sampling):
    """Fundus proxy features + a 2D QA slice through the tip."""
    from scipy.ndimage import distance_transform_edt, generate_binary_structure, label
    coc_any = coc_frac > 0
    coc_core = coc_frac >= 0.5
    if not coc_core.any():
        coc_core = coc_frac >= coc_frac.max() / 2
    d_tum = distance_transform_edt(~tum, sampling=sampling)
    d_coc = distance_transform_edt(~coc_any, sampling=sampling)
    gap = float(d_tum[coc_core].min())

    tum_idx = np.argwhere(tum)
    tip = tum_idx[int(np.argmin(d_coc[tum]))]
    grid = np.indices(img.shape).astype(np.float32)
    d_tip = np.sqrt(sum(((grid[a] - tip[a]) * sampling[a]) ** 2 for a in range(3)))

    i_tum = float(np.median(img[tum]))
    i_fluid = float(np.percentile(img, FLUID_PERCENTILE))
    out = {"gap_mask_mm": gap, "tip_to_cochlea_mm": float(d_coc[tuple(tip)]), "t2_tumour_median": i_tum,
           "t2_fluid_level": i_fluid}
    if i_fluid <= i_tum:
        out.update(cap_mm3=np.nan, tip_fluid_frac=np.nan, cap_note="fluid level not brighter than tumour")
        return out, None
    fluid = (img > (i_tum + i_fluid) / 2) & ~tum & ~coc_any
    region = fluid & (d_tip <= CAP_RADIUS_MM) & (d_coc <= out["tip_to_cochlea_mm"] + CAP_SIDE_MM)
    lab, _ = label(region, structure=generate_binary_structure(3, 3))
    seeds = np.unique(lab[region & (d_tum <= SEED_MM)])
    cap = np.isin(lab, seeds[seeds > 0])
    out["cap_mm3"] = float(cap.sum() * np.prod(sampling))
    shell = ~tum & ~coc_any & (d_tip <= TIP_SHELL_MM)
    out["tip_fluid_frac"] = float(fluid[shell].mean()) if shell.any() else np.nan
    out["cap_note"] = ""
    k = int(tip[0])
    qa = {"img": img[k], "tum": tum[k], "coc": coc_any[k], "cap": cap[k], "tip": tip[1:]}
    return out, qa


def process_patient(item):
    import pydicom
    patient, files, qa_dir = item
    row = {"patient": patient}
    try:
        seq, struct_path, mr_folder, desc = pick_struct(files)
        row.update(seq_used=seq, mr_desc=desc)
        if seq != "T2":
            raise ValueError("T1 frame only, fluid not measured")
        rs = pydicom.dcmread(struct_path)
        tum_planes, _, _, _ = roi_contours(rs, lambda n: n in TUMOUR_NAMES)
        coc_planes, coc_pts, _, _ = roi_contours(rs, lambda n: n.startswith("cochlea"))
        arr, x0, y0, z, dr, dc, dz = load_mr(mr_folder)
        img, cx0, cy0, cz = crop(arr, x0, y0, z, dr, dc, coc_pts, CROP_MARGIN_MM)
        g = (cx0, cy0, cz, dr, dc, dz, img.shape)
        tum = rasterize_union(tum_planes, *g) >= 0.5
        coc = rasterize_union(coc_planes, *g)
        if not tum.any() or not (coc > 0).any():
            raise ValueError("empty tumour or cochlea mask in the crop")
        feats, qa = cap_features(img, tum, coc, (dz, dr, dc))
        row.update(feats)
        row["voxel_mm"] = f"{dc:.3f}x{dr:.3f}x{dz:.2f}"
        if qa is not None:
            np.savez_compressed(Path(qa_dir) / f"{patient}.npz", **qa, spacing=np.array([dr, dc]))
    except Exception as e:
        row["error"] = repr(e)[:200]
    return row


def partial_rank(a, b, c):
    """Spearman of a and b after removing the rank-linear effect of c."""
    from scipy.stats import rankdata, spearmanr
    ra, rb, rc = rankdata(a), rankdata(b), rankdata(c)
    res = lambda r: r - np.polyval(np.polyfit(rc, r, 1), rc)
    return spearmanr(res(ra), res(rb))


def qa_sheet(df, qa_dir, out_png, show_residual=True):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: no QA sheet")
        return []
    ok = df[df["cap_mm3"].notna()].copy()
    ok["pri"] = ~(ok["near"] & ok["ciss"])
    big = ok.sort_values(["pri", "cap_mm3"], ascending=[True, False]).head(N_QA)
    none = ok[ok["cap_mm3"] == 0].sort_values("pri").head(N_QA)
    pick = list(big["patient"]) + list(none["patient"])
    fig, axes = plt.subplots(2, N_QA, figsize=(3.2 * N_QA, 7))
    for ax, p in zip(axes.ravel(), pick):
        fp = Path(qa_dir) / f"{p}.npz"
        ax.axis("off")
        if not fp.exists():
            continue
        z = np.load(fp)
        r0, c0 = (int(v) for v in z["tip"])
        h = int(round(15 / float(z["spacing"][0])))
        sl = (slice(max(r0 - h, 0), r0 + h), slice(max(c0 - h, 0), c0 + h))
        ax.imshow(z["img"][sl], cmap="gray")
        for m, col in (("tum", "red"), ("coc", "cyan")):
            if z[m][sl].any():
                ax.contour(z[m][sl], levels=[0.5], colors=col, linewidths=0.8)
        cap = np.ma.masked_where(~z["cap"][sl], z["cap"][sl])
        ax.imshow(cap, cmap="autumn_r", alpha=0.7)
        r = df.set_index("patient").loc[p]
        res = f", res {r.residual:+.2f}" if show_residual else ""
        ax.set_title(f"{p}\ncap {r.cap_mm3:.1f} mm3, gap {r.gap_mask_mm:.1f} mm{res}", fontsize=8)
    fig.suptitle("Fundus proxy QA: top = largest caps, bottom = no cap (Near CISS first). "
                 "red tumour, cyan cochlea, yellow cap fluid; slice through the tip", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    return pick


def blind_qa(feats, oof_path, out, qa_dir):
    """Proxy distribution + QA sheet for all patients, WITHOUT GCAG's errors (only min_dist is read), so the
    proxy's geometry can be checked and fixed before the pre-registered test is run."""
    import pandas as pd
    oof = pd.read_csv(oof_path)[["patient", "min_dist_mm"]]
    df = feats.merge(oof, on="patient", how="inner", validate="one_to_one")
    df["near"] = df["min_dist_mm"] < NEAR_CUT
    df["ciss"] = df["mr_desc"].astype(str).str.lower().str.startswith("t2_ci")
    L = [f"Blind QA (no residuals read). n {len(df)}, usable cap_mm3 {int(df['cap_mm3'].notna().sum())}, "
         f"Near CISS usable {int((df['near'] & df['ciss'] & df['cap_mm3'].notna()).sum())}"]
    if "error" in df:
        L.append(f"errors: {int(df['error'].notna().sum())} " + "; ".join(
            f"{p}: {e}" for p, e in df.loc[df['error'].notna(), ['patient', 'error']].values[:8]))
    for name, m in (("All", pd.Series(True, index=df.index)), ("CISS", df["ciss"]), ("Near CISS", df["near"] & df["ciss"]),
                    ("TSE", ~df["ciss"])):
        s = df[m]
        L.append(f"  {name:10s} n {len(s):3d} | cap_mm3 median {s['cap_mm3'].median():.2f}, "
                 f"75th pct {s['cap_mm3'].quantile(0.75):.2f}, max {s['cap_mm3'].max():.1f}, "
                 f"cap >= {CAP_MIN_MM3} mm3: {int((s['cap_mm3'] >= CAP_MIN_MM3).sum())} | tip_fluid_frac median "
                 f"{s['tip_fluid_frac'].median():.3f}, max {s['tip_fluid_frac'].max():.3f}")
    pick = qa_sheet(df, qa_dir, out / "fundus_proxy_qa_blind.png", show_residual=False)
    if pick:
        L.append(f"QA sheet: fundus_proxy_qa_blind.png ({', '.join(pick)})")
    text = "\n".join(L)
    print(text)
    (out / "fundus_proxy_blind_qa.txt").write_text(text + "\n")


def analyse(feats, oof_path, out, qa_dir):
    import pandas as pd
    from scipy.stats import mannwhitneyu, spearmanr
    oof = pd.read_csv(oof_path)[["patient", "co_dmean_gy", "min_dist_mm", "pred_gcag_rerun_ens"]]
    df = feats.merge(oof, on="patient", how="inner", validate="one_to_one")
    df["residual"] = df["pred_gcag_rerun_ens"] - df["co_dmean_gy"]
    df["near"] = df["min_dist_mm"] < NEAR_CUT
    df["ciss"] = df["mr_desc"].astype(str).str.lower().str.startswith("t2_ci")
    L = [f"Fundus proxy probe (v2). Merged {len(df)} patients; Near = min_dist < {NEAR_CUT} mm "
         f"(n = {int(df['near'].sum())}); CISS n = {int(df['ciss'].sum())}; usable cap_mm3 n = "
         f"{int(df['cap_mm3'].notna().sum())}. Rule fixed 2026-12-21 before the run (see docstring).", ""]
    if "error" in df:
        L.append(f"errors: {int(df['error'].notna().sum())} " + "; ".join(
            f"{p}: {e}" for p, e in df.loc[df['error'].notna(), ['patient', 'error']].values[:8]))
    L.append(f"cap present (>= {CAP_MIN_MM3} mm3): {int((df['cap_mm3'] >= CAP_MIN_MM3).sum())} of "
             f"{int(df['cap_mm3'].notna().sum())}; median cap {df['cap_mm3'].median():.1f} mm3")

    groups = {"Near CISS (PRIMARY)": df["near"] & df["ciss"], "All CISS": df["ciss"], "Near all scans": df["near"],
              "All": pd.Series(True, index=df.index)}
    L += ["", "== Spearman rho with GCAG residual (pred - planned); expected rho > 0"]
    res = {}
    for g, m in groups.items():
        for f in FEATS:
            s = df[m & df[f].notna()]
            if len(s) < 8:
                L.append(f"  {g:22s} {f:15s} n = {len(s)} (too few)")
                continue
            r, p = spearmanr(s[f], s["residual"])
            res[(g, f)] = (r, p, len(s))
            L.append(f"  {g:22s} {f:15s} rho {r:+.3f}  p {p:.3f}  n {len(s)}")
    prim = res.get(("Near CISS (PRIMARY)", "cap_mm3"))
    if prim is None:
        verdict = "NOT TESTABLE (too few usable Near CISS patients)"
    elif prim[0] > 0 and prim[1] < 0.05:
        verdict = f"PASS: rho {prim[0]:+.3f}, p {prim[1]:.3f} -> next job adds the cap features to GCAG"
    else:
        verdict = f"FAIL: rho {prim[0]:+.3f}, p {prim[1]:.3f} -> stop the fundus idea"
    L += ["", f"== Verdict (primary): {verdict}", "", "== Reported, not part of the rule"]
    s = df[df["near"] & df["ciss"] & df["cap_mm3"].notna()]
    if len(s) >= 8:
        a, b = s[s["cap_mm3"] >= CAP_MIN_MM3]["residual"], s[s["cap_mm3"] < CAP_MIN_MM3]["residual"]
        if len(a) >= 3 and len(b) >= 3:
            L.append(f"  Near CISS mean residual: cap present {a.mean():+.3f} (n {len(a)}) vs absent {b.mean():+.3f} "
                     f"(n {len(b)}), Mann-Whitney p {mannwhitneyu(a, b).pvalue:.3f}")
    for f in FEATS:
        s = df[df["ciss"] & df[f].notna()]
        r1, p1 = spearmanr(s[f], s["min_dist_mm"])
        r2, p2 = partial_rank(s[f].to_numpy(), s["co_dmean_gy"].to_numpy(), s["min_dist_mm"].to_numpy())
        L.append(f"  CISS {f:15s} vs min_dist rho {r1:+.3f} (p {p1:.3f}); vs planned dose after min_dist "
                 f"rho {r2:+.3f} (p {p2:.3f}), n {len(s)}")
    pick = qa_sheet(df, qa_dir, out / "fundus_proxy_qa.png")
    if pick:
        L.append(f"  QA sheet: fundus_proxy_qa.png ({', '.join(pick)})")
    text = "\n".join(L)
    print(text)
    (out / "fundus_proxy_check.txt").write_text(text + "\n")
    df.to_csv(out / "fundus_proxy_features_with_residuals.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--repo", required=True, type=Path, help="Jordhie's GammaKnife_Cochlear_Dose checkout")
    ap.add_argument("--oof", required=True, type=Path, help="gcag_v2/gcag_v2_oof.csv (job 105)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N patients only, features only (smoke test)")
    ap.add_argument("--blind-qa", action="store_true", help="all patients: features + QA sheet, no residuals, no test")
    args = ap.parse_args()
    qa_dir = args.out / "qa_slices"
    qa_dir.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    cohort = sorted(pd.read_csv(args.repo / "datasets/patient_feature_inventory_142.csv")["patient"])
    folders = [str(args.data / d) for d in sorted(os.listdir(args.data)) if (args.data / d).is_dir()]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        index = [i for i in ex.map(index_folder, folders, chunksize=32) if i]
    by_patient = collections.defaultdict(list)
    for i in index:
        by_patient[i["patient"]].append(i)
    print(f"== Index: {len(folders)} folders, {len(by_patient)} patients; cohort {len(cohort)}")
    if args.limit:
        cohort = cohort[:args.limit]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(process_patient, [(p, by_patient.get(p, []), str(qa_dir)) for p in cohort]))
    feats = pd.DataFrame(rows)
    feats.to_csv(args.out / "fundus_proxy_features.csv", index=False)
    print(f"wrote {args.out / 'fundus_proxy_features.csv'}")
    cols = [c for c in ["gap_mask_mm", "tip_to_cochlea_mm", "cap_mm3", "tip_fluid_frac"] if c in feats]
    print(feats[cols].describe().round(3).to_string())
    if "error" in feats:
        print("errors:", int(feats["error"].notna().sum()))
    if args.limit:
        print("smoke test: no analysis")
        return
    if args.blind_qa:
        blind_qa(feats, args.oof, args.out, qa_dir)
        return
    analyse(feats, args.oof, args.out, qa_dir)


if __name__ == "__main__":
    main()
