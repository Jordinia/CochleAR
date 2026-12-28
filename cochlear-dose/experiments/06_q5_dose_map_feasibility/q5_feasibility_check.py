#!/usr/bin/env python3
"""Q5 step 1: can the planned 3D dose be a dense training target, and how far does a simple prior get? (v2)

No training, CPU only. Frozen v2 cohort (142) and folds from Jordhie's repo.

Per patient:
  - Bundle (--frame): T2 = the RTSTRUCT PointNet uses (T2 frame first, else T1); T1 = the T1 RTSTRUCT, which is
    how the v2 label co_dmean_gy is defined (RTDOSE + T1 RTSTRUCT, Jordhie's feature dictionary). Plus the RTDOSE
    whose plan references it. If that dose file can't be read, the other bundle is tried and the fallback is recorded.
    Job 98 (T2) gave cube vs label MAE 0.115 Gy; expectation for T1 (written before the run): < 0.05 Gy.
  - RTDOSE grid: spacing, size, extent.
  - Cube: 64^3 at 1 mm, centred on the tumour + cochlea box (Jordhie's CNN rule). Masks and dose are both
    sampled on a 0.5 mm grid and averaged into 1 mm voxels. Records how much of the cube the dose grid covers.
  - Target check: cochlear mean dose on the cube vs the v2 label (co_dmean_gy). Also the mean on the native
    dose grid, to separate "label definition" from "cube resampling" differences.
  - Cube size check: highest dose on the cube faces, as a fraction of Rx.
  - Prior: Rx x Gaussian-blurred tumour mask. sigma 4 mm is pre-registered (best falloff match in the
    2026-12-13 cochlea check); 2, 3, 5 mm are sensitivity only.

Prior-only arm (pre-registered): y = a + b * prior cochlear mean, fitted on the 4 training folds, predicted on
the test fold. Compared with saved job 93 OOF predictions (Gaussian process, Elastic Net normalized,
PointNet: points + 19 geo), no refit. Paired bootstrap 10,000 draws on All / Near (first distance tertile) / >4 Gy.
Expectation written before the run: worse than the Gaussian process. It is the floor the dense model must beat.

Outputs in --out: q5_patient_audit.csv, q5_prior_oof.csv, q5_prior_results.csv, q5_summary.json,
q5_cubes_142.npz (tumour fraction, cochlea fraction, dose, dose_valid, prior sigma 4 mm) for the training step.
"""
import argparse
import collections
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir)))  # cochlear-dose/ folder (cochlear_dose package)
from cochlear_dose.dicom_io import TUMOUR_NAMES, dose_grid, index_folder, rasterize_union, resolve_bundles, roi_contours  # noqa: E402
from cochlear_dose.stats import paired_bootstrap_ci  # noqa: E402
from cochlear_dose.geometry import pick_struct_mask_only  # noqa: E402

CUBE = 64            # voxels per side (same as Jordhie's CNN cache)
H1 = 1.0             # mm
SUPER = 2            # sample at 0.5 mm, average 2x2x2 -> 1 mm
FOV_HALF_MM = 31.5
SIGMAS_MM = (2.0, 3.0, 4.0, 5.0)
MAIN_SIGMA_MM = 4.0
N_BOOT = 10000
BOOT_SEED = 42

# job 93 column -> name shown to Bobby
BASELINES = {"pred_G3": "Gaussian process (19 geo)",
             "pred_G2b": "Elastic Net, normalized (19 geo)",
             "pred_B_rerun_ens": "PointNet: points + 19 geo"}


# ---------------------------------------------------------------- cube geometry
def super_axes(center):
    """0.5 mm sample positions (x, y, z) of the cube; 1 mm voxel i covers samples 2i and 2i+1."""
    n = CUBE * SUPER
    h = H1 / SUPER
    half = (n - 1) * 0.5 * h
    return [center[k] - half + np.arange(n) * h for k in range(3)], h


def pool(a):
    """(128,128,128) -> (64,64,64) mean; NaN-aware."""
    import warnings
    r = a.reshape(CUBE, SUPER, CUBE, SUPER, CUBE, SUPER)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # voxels fully outside the dose grid stay NaN
        return np.nanmean(r, axis=(1, 3, 5)).astype(np.float32)


def sample_dose(D, x0, y0, zs, dr, dc, xq, yq, zq):
    """Trilinear dose (z, y, x) at the sample positions; NaN outside the dose grid."""
    from scipy.ndimage import map_coordinates
    if len(zs) > 1:
        iz = np.interp(zq, zs, np.arange(len(zs), dtype=float), left=np.nan, right=np.nan)
    else:
        iz = np.where(np.abs(zq - zs[0]) < 1e-6, 0.0, np.nan)
    iy = (yq - y0) / dr
    ix = (xq - x0) / dc
    ok_y = (iy >= 0) & (iy <= D.shape[1] - 1)
    ok_x = (ix >= 0) & (ix <= D.shape[2] - 1)
    Z, Y, X = np.meshgrid(iz, iy, ix, indexing="ij")
    inside = np.isfinite(Z) & ok_y[None, :, None] & ok_x[None, None, :]
    out = map_coordinates(D, [np.nan_to_num(Z), Y, X], order=1, mode="nearest").astype(np.float32)
    out[~inside] = np.nan
    return out


def weighted_mean(vol, w):
    m = (w > 0) & np.isfinite(vol)
    return float((w[m] * vol[m]).sum() / w[m].sum()) if m.any() else float("nan")


# ---------------------------------------------------------------- one patient
def try_bundle(b, struct_path):
    import pydicom
    rd = pydicom.dcmread(b["dose"])
    D, x0, y0, zs, dr, dc, dz = dose_grid(rd)
    plan = pydicom.dcmread(b["plan"], stop_before_pixels=True)
    rx_plan = float(plan.DoseReferenceSequence[0].TargetPrescriptionDose)
    rs = pydicom.dcmread(struct_path)
    tum_planes, tum_pts, _, _ = roi_contours(rs, lambda n: n in TUMOUR_NAMES)
    coc_planes, coc_pts, _, _ = roi_contours(rs, lambda n: n.startswith("cochlea"))
    if len(tum_pts) == 0 or len(coc_pts) == 0:
        raise ValueError("empty tumour or cochlea contours")
    return D, x0, y0, zs, dr, dc, dz, rx_plan, tum_planes, tum_pts, coc_planes, coc_pts


def process_patient(item):
    from scipy.ndimage import gaussian_filter
    patient, files, rx_label, frame = item
    out = {"patient": patient}
    try:
        seq, struct_path = pick_struct_mask_only(files)
        bundles = [b for b in resolve_bundles(files) if b.get("dose") and b.get("plan") and b.get("struct")]
        if frame == "T1":   # label definition: RTDOSE + T1 RTSTRUCT
            bundles.sort(key=lambda b: not str(b["mr"]).startswith("T1"))
        else:               # the PointNet structure set first
            bundles.sort(key=lambda b: b["struct"] != struct_path)
        if not bundles:
            raise ValueError("no complete RTDOSE -> RTPLAN -> RTSTRUCT bundle")
        errs, got = [], None
        for b in bundles:
            try:
                got = try_bundle(b, b["struct"])
                break
            except Exception as exc:  # noqa: BLE001
                errs.append(f"{b['mr']}: {exc!r}"[:120])
        if got is None:
            raise ValueError("all bundles failed: " + " | ".join(errs))
        D, x0, y0, zs, dr, dc, dz, rx_plan, tum_planes, tum_pts, coc_planes, coc_pts = got
        fallback = (not str(b["mr"]).startswith("T1")) if frame == "T1" else (b["struct"] != struct_path)
        out.update({"struct_seq": seq, "bundle_mr": b["mr"], "fallback_bundle": fallback,
                    "bundle_errors": " | ".join(errs), "rx_plan": rx_plan,
                    "dose_dr": dr, "dose_dc": dc, "dose_dz": dz, "dose_shape": "x".join(map(str, D.shape)),
                    "dose_extent_mm": "x".join(f"{v:.0f}" for v in (D.shape[2] * dc, D.shape[1] * dr, np.ptp(zs) + dz)),
                    "dose_max_over_rx": float(np.nanmax(D) / rx_label)})

        # native-grid cochlear mean (as in the 2026-12-13 cochlea check)
        coc_native = rasterize_union(coc_planes, x0, y0, zs, dr, dc, dz, D.shape)
        out["cmean_native"] = weighted_mean(D, coc_native)

        # cube: masks + dose on the same 0.5 mm samples, averaged to 1 mm
        all_pts = np.vstack([tum_pts, coc_pts])
        center = 0.5 * (all_pts.min(0) + all_pts.max(0))
        (xs, ys, zq), h = super_axes(center)
        n = CUBE * SUPER
        tum = pool(rasterize_union(tum_planes, xs[0], ys[0], zq, h, h, h, (n, n, n)))
        coc = pool(rasterize_union(coc_planes, xs[0], ys[0], zq, h, h, h, (n, n, n)))
        dose_s = sample_dose(D, x0, y0, zs, dr, dc, xs, ys, zq)
        dose = pool(dose_s)
        valid = np.isfinite(dose)
        faces = np.concatenate([dose[0].ravel(), dose[-1].ravel(), dose[:, 0].ravel(), dose[:, -1].ravel(),
                                dose[:, :, 0].ravel(), dose[:, :, -1].ravel()])
        out.update({
            "max_half_extent_mm": float(np.abs(all_pts - center[None]).max()),
            "cube_covered_frac": float(valid.mean()),
            "cochlea_covered_frac": float(valid[coc > 0].mean()) if (coc > 0).any() else float("nan"),
            "tumour_vox": float(tum.sum()), "cochlea_vox": float(coc.sum()),
            "cmean_cube": weighted_mean(dose, coc),
            "tumour_median_over_rx": float(np.nanmedian(dose[tum >= 0.5]) / rx_label) if (tum >= 0.5).any() else float("nan"),
            "edge_max_over_rx": float(np.nanmax(faces) / rx_label) if np.isfinite(faces).any() else float("nan"),
        })
        out["fov_contained"] = out["max_half_extent_mm"] <= FOV_HALF_MM

        for s in SIGMAS_MM:
            prior = rx_label * gaussian_filter(tum, sigma=s / H1, mode="constant")
            out[f"prior{s:g}_cmean"] = weighted_mean(prior, coc)
            if s == MAIN_SIGMA_MM:
                prior_main = prior
        out["_cubes"] = {"tv": tum.astype(np.float16), "co_frac": coc.astype(np.float16),
                         "dose": np.nan_to_num(dose).astype(np.float16), "dose_valid": valid,
                         "prior4": prior_main.astype(np.float16), "center": center.astype(np.float32)}
    except Exception as exc:  # noqa: BLE001
        out["error"] = repr(exc)[:300]
    return out


# ---------------------------------------------------------------- prior-only arm
def oof_linear(x, y, folds):
    pred = np.full(len(y), np.nan)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        b, a = np.polyfit(x[tr], y[tr], 1)
        pred[te] = a + b * x[te]
    return np.maximum(pred, 0.0)


def analyse_prior(df, out_dir, baseline_oof):
    import pandas as pd
    y = df["co_dmean_gy"].to_numpy(float)
    folds = df["fold"].to_numpy(int)
    d_min = df["min_dist_mm"].to_numpy(float)
    near_cut = float(np.quantile(d_min, 1.0 / 3.0))
    groups = {"All": np.ones(len(y), bool), "Near": d_min < near_cut, "gt4Gy": y > 4.0}
    print(f"\n== Prior-only arm | Near: min_dist < {near_cut:.3f} mm (n={int(groups['Near'].sum())}) | "
          f">4 Gy n={int(groups['gt4Gy'].sum())}")

    oof = df[["patient", "fold", "co_dmean_gy", "min_dist_mm"]].copy()
    rows = []
    for s in SIGMAS_MM:
        p = oof_linear(df[f"prior{s:g}_cmean"].to_numpy(float), y, folds)
        oof[f"pred_prior{s:g}"] = p
        r = {"model": f"Prior (Rx x blurred tumour, sigma {s:g} mm)", "role": "main" if s == MAIN_SIGMA_MM else "sensitivity"}
        for g, m in groups.items():
            r[f"mae_{g}"] = float(np.abs(p[m] - y[m]).mean())
        rows.append(r)
        print(f"  sigma {s:g} mm ({r['role']}): MAE All {r['mae_All']:.4f} | Near {r['mae_Near']:.4f} | >4 Gy {r['mae_gt4Gy']:.4f} Gy")

    comps = []
    if baseline_oof is not None:
        b = pd.read_csv(baseline_oof).set_index("patient").loc[df["patient"]]
        assert np.allclose(b["co_dmean_gy"].to_numpy(float), y, atol=1e-6), "baseline OOF labels differ"
        p_main = oof[f"pred_prior{MAIN_SIGMA_MM:g}"].to_numpy(float)
        rng = np.random.default_rng(BOOT_SEED)
        print(f"\n== Prior (sigma {MAIN_SIGMA_MM:g} mm) vs saved job 93 predictions (diff < 0 = prior better)")
        for col, name in BASELINES.items():
            pb = b[col].to_numpy(float)
            r = {"model": name}
            for g, m in groups.items():
                r[f"mae_{g}"] = float(np.abs(pb[m] - y[m]).mean())
            rows.append(r)
            for g, m in groups.items():
                diff = np.abs(p_main[m] - y[m]) - np.abs(pb[m] - y[m])
                mean, lo, hi = paired_bootstrap_ci(diff, N_BOOT, rng)
                comps.append({"vs": name, "subgroup": g, "n": int(m.sum()), "diff_gy": mean, "ci_lo": lo, "ci_hi": hi})
                print(f"  vs {name:34s} {g:6s}: {mean:+.3f} Gy [{lo:+.3f}, {hi:+.3f}]")
    pd.DataFrame(rows).to_csv(out_dir / "q5_prior_results.csv", index=False)
    pd.DataFrame(comps).to_csv(out_dir / "q5_prior_comparisons.csv", index=False)
    oof.to_csv(out_dir / "q5_prior_oof.csv", index=False)
    return rows, comps, near_cut


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True, help="DICOM folder (same as the PointNet runs)")
    ap.add_argument("--repo", type=Path, required=True, help="Jordhie's GammaKnife_Cochlear_Dose (commit e45ea5f)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--baseline-oof", type=Path, help="job 93 ablation_oof_predictions.csv (no refit)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--frame", choices=("T2", "T1"), default="T2",
                    help="T2 = PointNet's structure set (job 98); T1 = the label's definition")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N patients, no analysis")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.baseline_oof is not None and not args.baseline_oof.exists():
        print(f"WARNING: {args.baseline_oof} not found, prior arm runs without the baseline comparison")
        args.baseline_oof = None

    import pandas as pd
    cols = ["patient", "fold", "rx_gy", "co_dmean_gy", "min_dist_mm"]
    df = pd.read_csv(args.repo / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")[cols]
    df = df.sort_values("patient").reset_index(drop=True)
    inv = pd.read_csv(args.repo / "datasets/patient_feature_inventory_142.csv").sort_values("patient").reset_index(drop=True)
    assert (df["patient"] == inv["patient"]).all() and (df["fold"] == inv["fold"]).all(), "fold/patient mismatch"
    if args.limit:
        df = df.iloc[:args.limit].reset_index(drop=True)

    folders = [str(args.data / d) for d in sorted(os.listdir(args.data)) if (args.data / d).is_dir()]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        index = [i for i in ex.map(index_folder, folders, chunksize=32) if i]
    by_patient = collections.defaultdict(list)
    for it in index:
        by_patient[it["patient"]].append(it)
    print(f"== Index: {len(folders)} folders, {len(by_patient)} patients; processing {len(df)}", flush=True)
    print(f"== Frame: {args.frame}", flush=True)
    items = [(p, by_patient.get(p, []), rx, args.frame) for p, rx in zip(df["patient"], df["rx_gy"])]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(process_patient, items))

    errs = [r for r in rows if "error" in r]
    for r in errs:
        print(f"  ERROR {r['patient']}: {r['error']}")
    audit = pd.DataFrame([{k: v for k, v in r.items() if k != "_cubes"} for r in rows])
    audit = df.merge(audit, on="patient", how="left")
    audit.to_csv(args.out / "q5_patient_audit.csv", index=False)
    ok = audit[audit.get("error", pd.Series(np.nan, index=audit.index)).isna()]

    print("\n== Dose grid")
    spacing = collections.Counter(zip(ok["dose_dc"].round(3), ok["dose_dr"].round(3), ok["dose_dz"].round(3)))
    for (sx, sy, sz), c in spacing.most_common():
        print(f"  spacing x {sx} / y {sy} / z {sz} mm: {c} patients")
    print(f"  grid sizes (top 5): {dict(collections.Counter(ok['dose_shape']).most_common(5))}")
    print(f"  bundles used: {dict(collections.Counter(ok['bundle_mr']))} | fallback bundle: {int(ok['fallback_bundle'].sum())}")
    print(f"  Rx plan vs CSV: max |diff| {np.abs(ok['rx_plan'] - ok['rx_gy']).max():.3f} Gy")

    print("\n== Cube (64^3, 1 mm)")
    print(f"  all contours inside cube: {bool(ok['fov_contained'].all())} (max half-extent {ok['max_half_extent_mm'].max():.1f} mm)")
    print(f"  cube covered by dose grid: min {ok['cube_covered_frac'].min():.3f}, median {ok['cube_covered_frac'].median():.3f}")
    print(f"  cochlea covered by dose grid: min {ok['cochlea_covered_frac'].min():.3f}")
    print(f"  highest dose on cube faces / Rx: median {ok['edge_max_over_rx'].median():.3f}, max {ok['edge_max_over_rx'].max():.3f}")
    print(f"  tumour median dose / Rx: median {ok['tumour_median_over_rx'].median():.3f} (sanity, expect >= 1)")

    print("\n== Target check: cochlear mean vs v2 label (co_dmean_gy)")
    for col, name in (("cmean_native", "native dose grid"), ("cmean_cube", "1 mm cube")):
        d = ok[col] - ok["co_dmean_gy"]
        print(f"  {name:16s}: mean diff {d.mean():+.4f} Gy | MAE {d.abs().mean():.4f} | max |diff| {d.abs().max():.4f} "
              f"| worst {ok.loc[d.abs().idxmax(), 'patient']}")

    summary = {"n_ok": int(len(ok)), "n_error": len(errs), "errors": {r["patient"]: r["error"] for r in errs},
               "spacing_counts": {f"{k[0]}x{k[1]}x{k[2]}": v for k, v in spacing.items()},
               "fov_contained_all": bool(ok["fov_contained"].all()),
               "cube_covered_min": float(ok["cube_covered_frac"].min()),
               "edge_max_over_rx_max": float(ok["edge_max_over_rx"].max()),
               "cube_vs_label_mae_gy": float((ok["cmean_cube"] - ok["co_dmean_gy"]).abs().mean()),
               "native_vs_label_mae_gy": float((ok["cmean_native"] - ok["co_dmean_gy"]).abs().mean())}

    if args.limit:
        print("\nSmoke test done (no prior analysis, no cube file).")
    elif errs:
        print(f"\nStopping before the prior arm: {len(errs)} patients failed (see above).")
    else:
        prior_rows, comps, near_cut = analyse_prior(audit, args.out, args.baseline_oof)
        summary.update({"near_cut_mm": near_cut, "prior_results": prior_rows, "prior_comparisons": comps})
        cubes = [r["_cubes"] for r in rows]
        np.savez_compressed(args.out / "q5_cubes_142.npz", patients=np.array(list(df["patient"]), dtype=object),
                            **{k: np.stack([c[k] for c in cubes]) for k in cubes[0]})
        print(f"\nSaved {args.out / 'q5_cubes_142.npz'}")
    (args.out / "q5_summary.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
