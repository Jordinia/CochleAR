#!/usr/bin/env python3
"""Cochlear aperture features vs G2b (v2).

Question: does "the tumour fills the end of the canal" tell us anything about cochlear
mean dose that G2b's geometry features don't already have? Literature lead: Toulemonde
2024 (J Clin Med, 41 intracanalicular VS): mean cochlear dose 6.42 vs 3.73 Gy with vs
without aperture involvement. Plain contact (min distance) already adds nothing
(experiment_notes/2026-12-19.md, 17:25).

Features, fixed before looking at any result. Computed on the T2 image grid with the
T2-frame structure set. No dose is read.
  gap_fluid_frac    main MRI feature. The corridor between tumour and cochlea (voxels outside
                    both masks with d_tumour + d_cochlea <= gap + 1 mm): share that are
                    fluid-bright, i.e. brighter than halfway between the tumour's median T2
                    and the patient's fluid level (99th percentile of T2 in the crop: CSF and
                    inner-ear fluid). High = fluid cushion (fundal cap), low = tumour or bone
                    fills it. No corridor (tumour at the cochlea) = 0.
  tv_near2_cc       tumour volume within 2 mm of the cochlea (mask only)
  coc_contact_frac  share of cochlea voxels within 1 mm of the tumour (mask only)
Also written but not refit: gap_fluid_index = (mean T2 in the corridor - tumour median) /
(fluid level - tumour median).

Definition v2 (2026-12-19), changed after seeing feature distributions from the first run,
before any refit or error correlation: v1 used the cochlea's median T2 as the fluid level
(cochlea was not brighter than tumour in 40/142, partial volume with bone) and a ring
around the cochlea as the region (mostly petrous bone, fluid share about 0.05 for all).

Analysis
  1. Spearman of each feature with G2b's v2 signed error (pred - true), all / near / CISS.
  2. G2b refit with the features on the same frozen folds, using Jordhie's own
     run_core_ladder_on_df (repo private; its source is printed to the log so we can
     check how features are passed). Variants: +fluid, +mask, +all.
     Paired |error| difference vs plain G2b: all, near tertile, > 4 Gy.
"""
import argparse
import collections
import inspect
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
from cochlear_dose.dicom_io import TUMOUR_NAMES, index_folder, rasterize_union, roi_contours  # noqa: E402

from cochlear_dose.mri_io import CROP_MARGIN_MM, FLUID_PERCENTILE, crop, load_mr, pick_struct  # moved unchanged to cochlear_dose/mri_io.py
CORRIDOR_EXTRA_MM = 1.0    # corridor: d_tumour + d_cochlea <= gap + this
NEAR_TUMOUR_MM = 2.0       # tv_near2_cc
CONTACT_MM = 1.0           # coc_contact_frac
MIN_REGION_VOXELS = 5
FEATS_FLUID = ["gap_fluid_frac"]
FEATS_MASK = ["tv_near2_cc", "coc_contact_frac"]
VARIANTS = {"fluid": FEATS_FLUID, "mask": FEATS_MASK, "all": FEATS_FLUID + FEATS_MASK}
REF = "G2b_ElasticNet_NormRx"
REF_V2_MAE = 0.62627
CHECK_TOL_GY = 0.002


# ---------------------------------------------------------------- image
# ---------------------------------------------------------------- features
def features_from_masks(img, tum, coc_frac, sampling):
    """All aperture features from one image + rasterized masks on the same grid."""
    from scipy.ndimage import distance_transform_edt
    coc_any = coc_frac > 0
    coc_core = coc_frac >= 0.5
    if not coc_core.any():
        coc_core = coc_frac >= coc_frac.max() / 2
    d_tum = distance_transform_edt(~tum, sampling=sampling)
    d_coc = distance_transform_edt(~coc_any, sampling=sampling)
    vox_cc = float(np.prod(sampling)) / 1000.0

    gap = float(d_tum[coc_core].min())
    out = {
        "gap_mask_mm": gap,
        "tv_near2_cc": float((tum & (d_coc <= NEAR_TUMOUR_MM)).sum() * vox_cc),
        "coc_contact_frac": float((d_tum[coc_core] <= CONTACT_MM).mean()),
        "coc_voxels": int(coc_core.sum()),
    }
    region = ~tum & ~coc_any & (d_tum + d_coc <= gap + CORRIDOR_EXTRA_MM)
    out["region_voxels"] = int(region.sum())
    i_tum = float(np.median(img[tum]))
    i_fluid = float(np.percentile(img, FLUID_PERCENTILE))
    out["t2_tumour_median"], out["t2_fluid_level"] = i_tum, i_fluid
    out["t2_cochlea_median"] = float(np.median(img[coc_core]))
    if i_fluid <= i_tum:
        out["gap_fluid_frac"] = out["gap_fluid_index"] = np.nan
        out["fluid_note"] = "fluid level not brighter than tumour"
    elif out["region_voxels"] < MIN_REGION_VOXELS:
        out["gap_fluid_frac"], out["gap_fluid_index"] = 0.0, np.nan   # no room for a fluid cushion
        out["fluid_note"] = "no corridor (tumour at cochlea)"
    else:
        r = img[region]
        out["gap_fluid_frac"] = float((r > (i_tum + i_fluid) / 2).mean())
        out["gap_fluid_index"] = float((r.mean() - i_tum) / (i_fluid - i_tum))
        out["fluid_note"] = ""
    return out




def process_patient(item):
    import pydicom
    patient, files = item
    row = {"patient": patient}
    try:
        seq, struct_path, mr_folder, desc = pick_struct(files)
        row.update(seq_used=seq, mr_desc=desc)
        rs = pydicom.dcmread(struct_path)
        tum_planes, tum_pts, _, _ = roi_contours(rs, lambda n: n in TUMOUR_NAMES)
        coc_planes, coc_pts, _, _ = roi_contours(rs, lambda n: n.startswith("cochlea"))
        arr, x0, y0, z, dr, dc, dz = load_mr(mr_folder)
        img, cx0, cy0, cz = crop(arr, x0, y0, z, dr, dc, coc_pts, CROP_MARGIN_MM)
        grid = (cx0, cy0, cz, dr, dc, dz, img.shape)
        tum = rasterize_union(tum_planes, *grid) >= 0.5
        coc = rasterize_union(coc_planes, *grid)
        if not tum.any() or not (coc > 0).any():
            raise ValueError("empty tumour or cochlea mask in the crop")
        row.update(features_from_masks(img, tum, coc, (dz, dr, dc)))
        row["voxel_mm"] = f"{dc:.3f}x{dr:.3f}x{dz:.2f}"
        if seq != "T2":
            row["gap_fluid_frac"] = row["gap_fluid_index"] = np.nan
            row["fluid_note"] = "T1 frame only, fluid not measured"
    except Exception as e:
        row["error"] = repr(e)[:200]
    return row


# ---------------------------------------------------------------- analysis
def boot_ci(v, n_boot, rng):
    v = np.asarray(v, float)
    m = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def spearman_table(df, feats, groups):
    from scipy.stats import spearmanr
    rows = []
    for g, m in groups.items():
        for f in feats + ["min_dist_mm"]:
            ok = m & df[f].notna().to_numpy()
            if ok.sum() < 8:
                continue
            r_err = spearmanr(df.loc[ok, f], df.loc[ok, "g2b_err"])
            r_dose = spearmanr(df.loc[ok, f], df.loc[ok, "co_dmean_gy"])
            r_dist = spearmanr(df.loc[ok, f], df.loc[ok, "min_dist_mm"]) if f != "min_dist_mm" else None
            rows.append({"group": g, "feature": f, "n": int(ok.sum()),
                         "rho_vs_G2b_err": float(r_err[0]), "p_err": float(r_err[1]),
                         "rho_vs_dose": float(r_dose[0]),
                         "rho_vs_min_dist": float(r_dist[0]) if r_dist is not None else np.nan})
    return rows


def feature_lists(repo, orig):
    """Every list/tuple in Jordhie's loaded modules whose contents equal F_GEOM."""
    hits, seen = [], set()
    for mod in list(sys.modules.values()):
        fpath = getattr(mod, "__file__", None) or ""
        if not fpath.startswith(str(repo)):
            continue
        for name, val in list(vars(mod).items()):
            if isinstance(val, (list, tuple)) and list(val) == orig:
                hits.append((mod, name, val))
                seen.add(id(val))
    return hits


def run_with_features(run, df, repo, orig, extra):
    """Run the ladder with `extra` appended to every F_GEOM copy, then put everything back."""
    hits = feature_lists(repo, orig)
    for mod, name, val in hits:
        if isinstance(val, list):
            val.extend(f for f in extra if f not in val)
        else:
            setattr(mod, name, tuple(val) + tuple(extra))
    try:
        return run(df), [f"{m.__name__}.{n}" for m, n, _ in hits]
    finally:
        for mod, name, val in hits:
            if isinstance(val, list):
                del val[len(orig):]
            setattr(mod, name, val)


def analyse(args, feats_df):
    import pandas as pd
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(args.seed)
    sys.path.insert(0, str(args.repo / "scripts"))
    import reproduce_geometry_baselines as rgb
    from run_geometry_literature_extensions import run_core_ladder_on_df

    print("\n== Jordhie's run_core_ladder_on_df (to check how features are passed) ==")
    try:
        print(inspect.getsource(run_core_ladder_on_df))
    except (OSError, TypeError) as e:
        print("could not print source:", e)

    def load(rel):
        return pd.read_csv(args.repo / rel).sort_values("patient").reset_index(drop=True)

    v2 = rgb.ensure_engineered_features(load("datasets/geometry_features_v2_coherent_edt_ibsi_142.csv"))
    inv = load("datasets/patient_feature_inventory_142.csv")
    assert (v2["patient"] == inv["patient"]).all() and (v2["fold"] == inv["fold"]).all()
    orig = list(rgb.F_GEOM)
    print(f"\nF_GEOM ({len(orig)}): {orig}")

    df = v2.merge(feats_df, on="patient", how="left", suffixes=("", "_ap"))
    assert len(df) == len(v2) and (df["patient"] == v2["patient"]).all()
    all_new = FEATS_FLUID + FEATS_MASK
    n_missing = {f: int(df[f].isna().sum()) for f in all_new}
    print(f"\nmissing per feature (filled with the cohort median, label-free): {n_missing}")
    for f in all_new:
        df[f + "_raw"] = df[f]
        df[f] = df[f].fillna(df[f].median())
    print("check: gap_mask_mm vs repo min_dist_mm, Spearman "
          f"{df[['gap_mask_mm', 'min_dist_mm']].corr(method='spearman').iloc[0, 1]:.3f} (should be high)")

    y = df["co_dmean_gy"].to_numpy(float)
    d = df["min_dist_mm"].to_numpy(float)
    d1 = float(np.quantile(d, 1 / 3))
    groups = {"all": np.ones(len(df), bool), "near": d < d1, "gt4": df["exceed_4gy"].to_numpy() == 1,
              "ciss": (inv["t2_family"].astype(str).str.lower().str.contains("ciss")).to_numpy()}
    print(f"near = min_dist < {d1:.2f} mm (n={groups['near'].sum()}), gt4 n={groups['gt4'].sum()}, "
          f"CISS n={groups['ciss'].sum()}  (t2_family values: {sorted(inv['t2_family'].astype(str).unique())})")

    base = run_core_ladder_on_df(v2)
    p0 = np.asarray(base[REF], float)
    mae0 = float(np.abs(p0 - y).mean())
    ok = abs(mae0 - REF_V2_MAE) <= CHECK_TOL_GY
    print(f"\n== Check: plain G2b v2 MAE {mae0:.4f} vs repo {REF_V2_MAE} -> {'OK' if ok else 'MISMATCH, stop'}")
    if not ok:
        return
    df["g2b_err"] = p0 - y

    # 1. correlations (raw features, missing left out)
    sp_df = df.copy()
    for f in all_new:
        sp_df[f] = sp_df[f + "_raw"]
    sp = pd.DataFrame(spearman_table(sp_df, all_new + ["gap_fluid_index"], groups))
    sp.to_csv(args.out / "aperture_spearman.csv", index=False)

    # 2. refit (input = Jordhie's v2 columns + the new features only, nothing label-derived)
    fit_df = df[list(v2.columns) + all_new].copy()
    rows, used = [], {}
    for vname, extra in VARIANTS.items():
        preds, patched = run_with_features(run_core_ladder_on_df, fit_df, args.repo, orig, extra)
        p1 = np.asarray(preds[REF], float)
        changed = not np.allclose(p1, p0)
        used[vname] = {"patched_lists": patched, "predictions_changed": changed}
        df[f"pred_G2b_plus_{vname}"] = p1
        for g, m in groups.items():
            if g == "ciss":
                continue
            diff = np.abs(p1 - y)[m] - np.abs(p0 - y)[m]
            lo, hi = boot_ci(diff, args.n_boot, rng)
            try:
                pw = float(wilcoxon(np.abs(p1 - y)[m], np.abs(p0 - y)[m]).pvalue) if changed else np.nan
            except ValueError:
                pw = np.nan
            rows.append({"variant": vname, "features": "+".join(extra), "group": g, "n": int(m.sum()),
                         "mae_G2b": float(np.abs(p0 - y)[m].mean()), "mae_new": float(np.abs(p1 - y)[m].mean()),
                         "diff_new_minus_G2b": float(diff.mean()), "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": pw,
                         "features_used": changed})
        gt4 = groups["gt4"]
        rows[-1]["flag_gt4_caught_G2b"] = int((p0[gt4] > 4).sum())
        rows[-1]["flag_gt4_caught_new"] = int((p1[gt4] > 4).sum())
    comp = pd.DataFrame(rows)
    comp.to_csv(args.out / "aperture_g2b_refit.csv", index=False)
    df.to_csv(args.out / "aperture_features_with_preds.csv", index=False)
    (args.out / "aperture_summary.json").write_text(json.dumps(
        {"g2b_check_ok": ok, "g2b_mae_regenerated": mae0, "near_cut_mm": d1, "missing": n_missing,
         "patching": used, "seed": args.seed, "n_boot": args.n_boot}, indent=2, default=float))

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n== Patching check (each variant must change G2b's predictions, else the feature was not used)")
    for k, v in used.items():
        print(f"  {k:5s} changed={v['predictions_changed']}  lists={v['patched_lists']}")
    print("\n== 1. Spearman: feature vs G2b signed error (pred - true), dose, min distance")
    print(sp.round(3).to_string(index=False))
    print("\n== 2. G2b + features vs plain G2b (diff < 0 = better), same v2 folds")
    print(comp.round(4).to_string(index=False))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--repo", required=True, type=Path, help="Jordhie's GammaKnife_Cochlear_Dose checkout")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N patients only, features only (smoke test)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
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
        rows = list(ex.map(process_patient, [(p, by_patient.get(p, [])) for p in cohort]))
    feats = pd.DataFrame(rows)
    feats.to_csv(args.out / "aperture_features.csv", index=False)
    print(f"wrote {args.out / 'aperture_features.csv'}")
    err = feats[feats["error"].notna()] if "error" in feats else feats.iloc[0:0]
    print(f"errors: {len(err)}")
    if len(err):
        print(err[["patient", "error"]].to_string(index=False))
    if "seq_used" in feats:
        print("frame used:", feats["seq_used"].value_counts(dropna=False).to_dict())
    if "fluid_note" in feats:
        print("fluid notes:", feats["fluid_note"].fillna("").value_counts().to_dict())
    cols = [c for c in ["gap_mask_mm", "gap_fluid_frac", "gap_fluid_index", "tv_near2_cc", "coc_contact_frac",
                        "region_voxels", "coc_voxels"] if c in feats]
    print(feats[cols].describe().round(3).to_string())
    if "mr_desc" in feats and "gap_fluid_frac" in feats:
        fam = feats["mr_desc"].astype(str).str.lower().str.slice(0, 6)
        print("\ngap_fluid_frac by MR protocol:")
        print(feats.groupby(fam)["gap_fluid_frac"].describe().round(3).to_string())

    if args.limit:
        print("smoke test: skipping the G2b refit")
        return
    analyse(args, feats)


if __name__ == "__main__":
    main()
