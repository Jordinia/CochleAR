#!/usr/bin/env python3
"""Pre-registered cochlea-facing tumour surface shape test (v2, masks only, no MRI, no dose).

Question: does cochlea-facing tumour surface shape add predictive value beyond Jordhie's
v2 tabular geometry baselines (G2b Elastic Net, G3 Gaussian Process, 19 features)?

Pre-registered feature groups (8 features total, patient space in mm, masks only):
  1. area_near    : tv_surf_area_2mm_mm2, tv_surf_area_5mm_mm2, tv_surf_area_10mm_mm2
  2. curv_near5   : tv_patch5_mean_curv, tv_patch5_max_curv  (NaN if patch empty)
  3. normal_align : tv_closest_normal_align
  4. protrusion   : tv_protrusion_mm
  5. solidity     : tv_solidity

Runs:
  (a) G2b + all (8 new features)
  (b) G3  + all (8 new features)
  (c) G2b + each single feature group alone (5 runs)

Strict rules:
  - No MRI pixel arrays and no RTDOSE files are read.
  - All imputation and scaling are fit strictly inside each training fold.
  - Plain G2b and G3 must reproduce Jordhie's v2 MAEs (0.62627, 0.62413 Gy) within 0.002 Gy
    before any new feature run executes.
  - Paired bootstrap uses 10,000 resamples of patients (seed 42).
  - Decision rule: RECOMMEND_POINT_CLOUD if any run has diff < 0 and 95% CI upper bound < 0
    on All or Near (< 1.83 mm); otherwise DROP_GRAPH_APPROACH.
"""
import argparse
import collections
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

# ---------------------------------------------------------------- constants
from cochlear_dose.baselines import CHECK_TOL_GY, ENET_ALPHA_GRID, ENET_L1_GRID, F_GEOM, REPO_V2, make_pipelines, run_oof  # moved unchanged to cochlear_dose/baselines.py
from cochlear_dose.geometry import COCH_SMOOTH_SIGMA_MM, ISO_SPACING_MM, PAD_MM, SMOOTH_SIGMA_MM, _compute_sdf_normals_curv, _extract_surface_flux_faces, _extract_surface_marching_cubes, extract_surface, mask_centroid_xyz, pick_struct_mask_only  # moved unchanged to cochlear_dose/geometry.py
from cochlear_dose.stats import paired_bootstrap_ci  # moved unchanged to cochlear_dose/stats.py
AREA_RADII_MM = (2.0, 5.0, 10.0)
CURV_PATCH_MM = 5.0

FEATURE_GROUPS = {
    "area_near": [
        "tv_surf_area_2mm_mm2",
        "tv_surf_area_5mm_mm2",
        "tv_surf_area_10mm_mm2",
    ],
    "curv_near5": [
        "tv_patch5_mean_curv",
        "tv_patch5_max_curv",
    ],
    "normal_align": [
        "tv_closest_normal_align",
    ],
    "protrusion": [
        "tv_protrusion_mm",
    ],
    "solidity": [
        "tv_solidity",
    ],
}
ALL_NEW_FEATS = [f for feats in FEATURE_GROUPS.values() for f in feats]

# ---------------------------------------------------------------- surface extraction
# ---------------------------------------------------------------- features
def compute_surface_shape_features(tum, coc, origin_xyz, spacing_mm=ISO_SPACING_MM, backend="auto"):
    """Compute the 8 pre-registered surface-shape features from tumour and cochlea binary masks."""
    from scipy.spatial import ConvexHull, cKDTree

    h = float(spacing_mm)
    vox_mm3 = h * h * h
    if not tum.any() or not coc.any():
        raise ValueError("empty tumour or cochlea mask")

    tv_pts, tv_areas, tv_normals, tv_curv, tv_phi_vol_mm3, backend_used = extract_surface(
        tum, origin_xyz, spacing_mm=h, smooth_sigma_mm=SMOOTH_SIGMA_MM, backend=backend
    )
    # Cochlea surface points (light smoothing to preserve small rice-grain shape without shrinkage)
    coc_pts, _, _, _, _, _ = extract_surface(
        coc, origin_xyz, spacing_mm=h, smooth_sigma_mm=COCH_SMOOTH_SIGMA_MM, backend=backend
    )

    # Filter out zero-area degenerate elements
    keep = tv_areas > 1e-12
    tv_pts = tv_pts[keep]
    tv_areas = tv_areas[keep]
    tv_normals = tv_normals[keep]
    tv_curv = tv_curv[keep]

    # Distances from each tumour surface element to nearest cochlea surface point
    tree = cKDTree(coc_pts)
    d_to_coc, _ = tree.query(tv_pts, k=1)

    closest_idx = int(np.argmin(d_to_coc))
    p_closest = tv_pts[closest_idx]
    n_closest = tv_normals[closest_idx]
    n_closest = n_closest / max(float(np.linalg.norm(n_closest)), 1e-8)

    c_tv = mask_centroid_xyz(tum, origin_xyz, spacing_mm=h)
    c_coc = mask_centroid_xyz(coc, origin_xyz, spacing_mm=h)

    # 1. Tumour surface area within 2, 5, 10 mm of cochlea surface
    area_2 = float(tv_areas[d_to_coc <= AREA_RADII_MM[0]].sum())
    area_5 = float(tv_areas[d_to_coc <= AREA_RADII_MM[1]].sum())
    area_10 = float(tv_areas[d_to_coc <= AREA_RADII_MM[2]].sum())

    # 2. Mean (area-weighted) and max curvature of tumour surface patch within 5 mm
    patch5 = d_to_coc <= CURV_PATCH_MM
    n_patch5 = int(patch5.sum())
    if n_patch5 > 0 and tv_areas[patch5].sum() > 0:
        w5 = tv_areas[patch5]
        curv5_mean = float(np.sum(w5 * tv_curv[patch5]) / np.sum(w5))
        curv5_max = float(np.max(tv_curv[patch5]))
    else:
        curv5_mean = np.nan
        curv5_max = np.nan

    # 3. Normal alignment at closest tumour point toward cochlea centroid
    dir_vec = c_coc - p_closest
    dir_len = float(np.linalg.norm(dir_vec))
    normal_align = float(np.dot(n_closest, dir_vec / max(dir_len, 1e-8)))

    # 4. Protrusion toward cochlea: ||p_closest - c_tv|| - mean_radius_tv
    dists_from_c = np.linalg.norm(tv_pts - c_tv, axis=1)
    mean_radius_tv = float(np.sum(tv_areas * dists_from_c) / np.sum(tv_areas))
    protrusion_mm = float(np.linalg.norm(p_closest - c_tv) - mean_radius_tv)

    # 5. Tumour solidity: closed-surface volume (divergence theorem, centered at c_tv) / convex hull volume
    tum_vol_mm3 = float(tum.sum()) * vox_mm3
    surf_vol_mm3 = float(np.sum(np.sum((tv_pts - c_tv) * tv_normals, axis=1) * tv_areas) / 3.0)
    hull = ConvexHull(tv_pts)
    hull_vol_mm3 = float(hull.volume)
    solidity = float(np.clip(surf_vol_mm3 / max(hull_vol_mm3, 1e-8), 0.0, 1.0))

    return {
        "tv_surf_area_2mm_mm2": area_2,
        "tv_surf_area_5mm_mm2": area_5,
        "tv_surf_area_10mm_mm2": area_10,
        "tv_patch5_mean_curv": curv5_mean,
        "tv_patch5_max_curv": curv5_max,
        "tv_closest_normal_align": normal_align,
        "tv_protrusion_mm": protrusion_mm,
        "tv_solidity": solidity,
        # Diagnostic-only fields (never passed to models)
        "min_dist_mask_mm": float(d_to_coc[closest_idx]),
        "tv_total_surf_area_mm2": float(tv_areas.sum()),
        "tv_vol_mm3": tum_vol_mm3,
        "tv_mean_radius_mm": mean_radius_tv,
        "n_patch5_elems": n_patch5,
        "surface_backend": backend_used,
    }


# ---------------------------------------------------------------- DICOM mask-only loader
def process_patient(item):
    """Rasterize tumour + cochlea masks onto isotropic 0.5 mm LPS grid and extract shape features."""
    import pydicom

    patient, files = item
    row = {"patient": patient}
    try:
        seq, struct_path = pick_struct_mask_only(files)
        row["seq_used"] = seq
        rs = pydicom.dcmread(struct_path)
        tum_planes, tum_pts, _, _ = roi_contours(rs, lambda n: n in TUMOUR_NAMES)
        coc_planes, coc_pts, _, _ = roi_contours(rs, lambda n: n.startswith("cochlea"))
        if len(tum_pts) == 0 or len(coc_pts) == 0:
            raise ValueError("empty contour point array")

        all_pts = np.vstack([tum_pts, coc_pts])
        lo = all_pts.min(axis=0) - PAD_MM
        hi = all_pts.max(axis=0) + PAD_MM
        h = ISO_SPACING_MM
        nx = int(math.ceil((hi[0] - lo[0]) / h)) + 1
        ny = int(math.ceil((hi[1] - lo[1]) / h)) + 1
        z_coords = lo[2] + np.arange(int(math.ceil((hi[2] - lo[2]) / h)) + 1, dtype=np.float64) * h
        nz = len(z_coords)
        shape = (nz, ny, nx)

        grid = (float(lo[0]), float(lo[1]), z_coords, h, h, h, shape)
        tum = rasterize_union(tum_planes, *grid) >= 0.5
        coc_frac = rasterize_union(coc_planes, *grid)
        coc = coc_frac >= 0.5
        if not coc.any() and coc_frac.max() > 0:
            coc = coc_frac >= (coc_frac.max() / 2.0)

        feats = compute_surface_shape_features(tum, coc, (float(lo[0]), float(lo[1]), float(lo[2])), spacing_mm=h)
        row.update(feats)
    except Exception as exc:
        row["error"] = repr(exc)[:240]
    return row


# ---------------------------------------------------------------- modeling & stats


def make_sanity_figure(df, feats, out_path):
    """8x2 scatter figure: each new feature vs mean cochlear dose and vs min tumour-cochlea distance."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    n_f = len(feats)
    fig, axes = plt.subplots(n_f, 2, figsize=(9.5, 2.35 * n_f), constrained_layout=True)
    if n_f == 1:
        axes = axes[None, :]
    d_min = df["min_dist_mm"].to_numpy(float)
    y_dose = df["co_dmean_gy"].to_numpy(float)
    near_cut = float(np.quantile(d_min, 1.0 / 3.0))

    for i, feat in enumerate(feats):
        x = df[feat].to_numpy(float)
        ok = np.isfinite(x)
        # Left: vs mean cochlear dose
        ax0 = axes[i, 0]
        ax0.scatter(x[ok], y_dose[ok], s=18, alpha=0.72, color="#1f77b4", edgecolors="none")
        ax0.axhline(4.0, color="#c0392b", linestyle="--", linewidth=0.9, alpha=0.7)
        r_d = spearmanr(x[ok], y_dose[ok])[0] if ok.sum() >= 3 else np.nan
        ax0.set_xlabel(feat, fontsize=9)
        ax0.set_ylabel("Cochlea Dmean (Gy)", fontsize=9)
        ax0.set_title(f"{feat} vs Dmean (rho={r_d:.3f}, n={int(ok.sum())})", fontsize=9)
        ax0.grid(alpha=0.25)

        # Right: vs min tumour-cochlea distance
        ax1 = axes[i, 1]
        ax1.scatter(x[ok], d_min[ok], s=18, alpha=0.72, color="#2ca02c", edgecolors="none")
        ax1.axhline(near_cut, color="#e67e22", linestyle="--", linewidth=0.9, alpha=0.7)
        r_g = spearmanr(x[ok], d_min[ok])[0] if ok.sum() >= 3 else np.nan
        ax1.set_xlabel(feat, fontsize=9)
        ax1.set_ylabel("min_dist_mm", fontsize=9)
        ax1.set_title(f"{feat} vs min_dist (rho={r_g:.3f}, n={int(ok.sum())})", fontsize=9)
        ax1.grid(alpha=0.25)

    fig.suptitle("Surface Shape Sanity Check (raw unimputed values; red=4 Gy, orange=near cutoff)", fontsize=11)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def analyse(df, out_dir, n_boot=10000, seed=42, run_new_features=True, extra_meta=None):
    """Reproduce v2 G2b & G3, run all pre-registered evaluations, save CSV/JSON/PNG, apply decision rule."""
    import pandas as pd
    from scipy.stats import pearsonr, spearmanr, wilcoxon

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    df = df.sort_values("patient").reset_index(drop=True)
    y = df["co_dmean_gy"].to_numpy(float)
    d = df["min_dist_mm"].to_numpy(float)
    folds = df["fold"].to_numpy(int)
    near_cut = float(np.quantile(d, 1.0 / 3.0))
    groups = {
        "All": np.ones(len(df), dtype=bool),
        "Near": d < near_cut,
        "gt4Gy": df["exceed_4gy"].to_numpy(int) == 1,
    }
    print(f"Cohort n={len(df)} | Near: min_dist < {near_cut:.3f} mm (n={int(groups['Near'].sum())}) | "
          f">4 Gy: n={int(groups['gt4Gy'].sum())}")

    # 1. Mandatory baseline reproduction gate
    base_preds = {}
    base_ok = True
    for kind in ("G2b", "G3"):
        p0, _ = run_oof(df, F_GEOM, kind)
        mae0 = float(np.abs(p0 - y).mean())
        good = abs(mae0 - REPO_V2[kind]) <= CHECK_TOL_GY
        base_ok &= good
        base_preds[kind] = p0
        print(f"Baseline check {kind}: MAE = {mae0:.5f} Gy vs repo v2 {REPO_V2[kind]:.5f} Gy -> {'OK' if good else 'MISMATCH'}")

    if not base_ok:
        raise RuntimeError("STOP: baseline G2b or G3 failed to reproduce repo v2 MAE within 0.002 Gy")

    if not run_new_features:
        return {"baseline_check_ok": True, "g2b_mae": float(np.abs(base_preds["G2b"] - y).mean()),
                "g3_mae": float(np.abs(base_preds["G3"] - y).mean())}

    # Diagnostic check: mask-derived min distance vs repo min_dist_mm
    if "min_dist_mask_mm" in df.columns:
        ok_d = df["min_dist_mask_mm"].notna()
        r_check = spearmanr(df.loc[ok_d, "min_dist_mask_mm"], df.loc[ok_d, "min_dist_mm"])[0]
        print(f"Diagnostic check: min_dist_mask_mm vs repo min_dist_mm Spearman rho = {r_check:.4f} (n={int(ok_d.sum())})")

    # 2. Sanity check correlations (raw unimputed features)
    corr_rows = []
    for feat in ALL_NEW_FEATS:
        x = df[feat].to_numpy(float)
        ok = np.isfinite(x)
        n_ok = int(ok.sum())
        n_miss = int((~ok).sum())
        if n_ok >= 3 and np.std(x[ok]) > 0:
            rho_y, p_y = spearmanr(x[ok], y[ok])
            r_y, _ = pearsonr(x[ok], y[ok])
            rho_d, p_d = spearmanr(x[ok], d[ok])
            r_d, _ = pearsonr(x[ok], d[ok])
        else:
            rho_y = p_y = r_y = rho_d = p_d = r_d = np.nan
        corr_rows.append({
            "feature": feat,
            "n_valid": n_ok,
            "n_missing": n_miss,
            "mean": float(np.nanmean(x)) if n_ok else np.nan,
            "std": float(np.nanstd(x)) if n_ok else np.nan,
            "spearman_vs_dmean": float(rho_y),
            "spearman_p_dmean": float(p_y),
            "pearson_vs_dmean": float(r_y),
            "spearman_vs_min_dist": float(rho_d),
            "spearman_p_min_dist": float(p_d),
            "pearson_vs_min_dist": float(r_d),
        })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(out_dir / "surface_shape_sanity_corr.csv", index=False)
    make_sanity_figure(df, ALL_NEW_FEATS, out_dir / "surface_shape_sanity.png")

    # 3. Pre-registered 7 runs
    runs = [("G2b + all", "G2b", ALL_NEW_FEATS), ("G3 + all", "G3", ALL_NEW_FEATS)]
    for gname, gfeats in FEATURE_GROUPS.items():
        runs.append((f"G2b + {gname}", "G2b", gfeats))

    result_rows = []
    fold_rows = []
    coef_rows = []

    for kind in ("G2b", "G3"):
        p0 = base_preds[kind]
        row_f = {"run": f"{kind} (base)", "baseline": kind, "overall_mae": float(np.abs(p0 - y).mean())}
        for f in range(5):
            mf = folds == f
            row_f[f"fold_{f}_mae"] = float(np.abs(p0[mf] - y[mf]).mean())
        fold_rows.append(row_f)

    for run_name, kind, extra_feats in runs:
        feats_used = F_GEOM + extra_feats
        p1, coefs = run_oof(df, feats_used, kind)
        p0 = base_preds[kind]
        changed = not np.allclose(p1, p0)

        # Save per-fold MAE
        row_f = {"run": run_name, "baseline": kind, "overall_mae": float(np.abs(p1 - y).mean())}
        for f in range(5):
            mf = folds == f
            row_f[f"fold_{f}_mae"] = float(np.abs(p1[mf] - y[mf]).mean())
        fold_rows.append(row_f)

        # Save Elastic Net standardized coefficients for new features
        if coefs is not None:
            coef_mat = np.vstack(coefs)  # (5, n_feats)
            for fname in extra_feats:
                j = feats_used.index(fname)
                vals = coef_mat[:, j]
                c_row = {
                    "run": run_name,
                    "feature": fname,
                    "coef_mean": float(vals.mean()),
                    "coef_std": float(vals.std(ddof=0)),
                    "n_nonzero_folds": int(np.sum(np.abs(vals) > 1e-12)),
                }
                for f in range(5):
                    c_row[f"fold_{f}"] = float(vals[f])
                coef_rows.append(c_row)

        # Subgroup metrics + 10,000-draw paired bootstrap
        for gname, mask in groups.items():
            e0 = np.abs(p0[mask] - y[mask])
            e1 = np.abs(p1[mask] - y[mask])
            diff = e1 - e0
            _, ci_lo, ci_hi = paired_bootstrap_ci(diff, n_boot, rng)
            try:
                wp = float(wilcoxon(e1, e0).pvalue) if changed else np.nan
            except ValueError:
                wp = np.nan
            r_out = {
                "run": run_name,
                "baseline": kind,
                "subgroup": gname,
                "n": int(mask.sum()),
                "mae_base": float(e0.mean()),
                "mae_new": float(e1.mean()),
                "diff_new_minus_base": float(diff.mean()),
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "ci_excl_zero_better": bool(diff.mean() < 0.0 and ci_hi < 0.0),
                "wilcoxon_p": wp,
                "predictions_changed": changed,
            }
            if gname == "gt4Gy":
                r_out["gt4_caught_base"] = int((p0[mask] > 4.0).sum())
                r_out["gt4_caught_new"] = int((p1[mask] > 4.0).sum())
            result_rows.append(r_out)

    res_df = pd.DataFrame(result_rows)
    fold_df = pd.DataFrame(fold_rows)
    coef_df = pd.DataFrame(coef_rows)

    res_df.to_csv(out_dir / "surface_shape_results.csv", index=False)
    fold_df.to_csv(out_dir / "surface_shape_per_fold.csv", index=False)
    coef_df.to_csv(out_dir / "surface_shape_enet_coefs.csv", index=False)

    # 4. Pre-registered decision rule (All or Near only)
    hits = res_df[(res_df["subgroup"].isin(["All", "Near"])) & (res_df["ci_excl_zero_better"])]
    decision = "RECOMMEND_POINT_CLOUD" if len(hits) > 0 else "DROP_GRAPH_APPROACH"
    summary = {
        "decision": decision,
        "decision_rule": "RECOMMEND_POINT_CLOUD if any run has diff < 0 and 95% CI upper bound < 0 on All or Near; else DROP_GRAPH_APPROACH",
        "qualifying_hits": hits[["run", "subgroup", "diff_new_minus_base", "ci_lo", "ci_hi"]].to_dict(orient="records"),
        "baseline_mae": {k: float(np.abs(v - y).mean()) for k, v in base_preds.items()},
        "near_cutoff_mm": near_cut,
        "n_boot": n_boot,
        "seed": seed,
        "meta": extra_meta or {},
    }
    (out_dir / "surface_shape_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n== Sanity correlations (raw unimputed features) ==")
    print(corr_df[["feature", "n_valid", "n_missing", "spearman_vs_dmean", "spearman_vs_min_dist"]].round(4).to_string(index=False))
    print("\n== Results vs baseline (diff < 0 = better, 10,000-draw paired bootstrap) ==")
    print(res_df.round(4).to_string(index=False))
    print("\n== Per-fold MAE (Gy) ==")
    print(fold_df.round(4).to_string(index=False))
    print("\n== Elastic Net standardized coefficients for new features ==")
    print(coef_df[["run", "feature", "coef_mean", "coef_std", "n_nonzero_folds"]].round(4).to_string(index=False))
    print(f"\n== DECISION: {decision} (qualifying All/Near hits: {len(hits)}) ==")
    return summary


# ---------------------------------------------------------------- synthetic selftest
def run_selftest(local_v2_csv=None, out_dir=None, n_boot=10000, seed=42):
    """Verify exact analytical geometry on synthetic sphere & bumped sphere for available backends."""
    import pandas as pd

    print("== Synthetic Geometry Self-Test ==")
    h = ISO_SPACING_MM
    R = 8.0
    half = 16.0
    axis = np.arange(-half, half + 1e-6, h)
    gz, gy, gx = np.meshgrid(axis, axis, axis, indexing="ij")
    origin = (-half, -half, -half)

    # Sphere of radius R=8 mm centered at origin; small cochlea sphere centered at (11, 0, 0) with r=2 mm
    tum_sphere = (gx * gx + gy * gy + gz * gz) <= R * R
    coc_sphere = ((gx - 11.0) ** 2 + gy * gy + gz * gz) <= 2.0 ** 2
    true_area = 4.0 * math.pi * R * R
    true_curv = 1.0 / R

    backends = ["flux_faces"]
    try:
        import skimage.measure  # noqa: F401
        backends.insert(0, "marching_cubes")
    except ImportError:
        print("Note: scikit-image not installed locally; testing flux_faces fallback only.")

    for be in backends:
        f_sph = compute_surface_shape_features(tum_sphere, coc_sphere, origin, spacing_mm=h, backend=be)
        area_err = abs(f_sph["tv_total_surf_area_mm2"] - true_area) / true_area
        curv_err = abs(f_sph["tv_patch5_mean_curv"] - true_curv) / true_curv
        print(
            f"[{be}] sphere area={f_sph['tv_total_surf_area_mm2']:.2f} vs {true_area:.2f} "
            f"(err={100*area_err:.2f}%) | patch5_mean_curv={f_sph['tv_patch5_mean_curv']:.4f} vs {true_curv:.4f} "
            f"(err={100*curv_err:.2f}%) | align={f_sph['tv_closest_normal_align']:.4f} | "
            f"solidity={f_sph['tv_solidity']:.4f} | protrusion={f_sph['tv_protrusion_mm']:.3f} mm | "
            f"min_dist={f_sph['min_dist_mask_mm']:.3f} mm (true 1.000)"
        )
        assert area_err <= 0.02, f"{be}: sphere area error {area_err:.4f} > 2%"
        assert curv_err <= 0.05, f"{be}: sphere curvature error {curv_err:.4f} > 5%"
        assert f_sph["tv_closest_normal_align"] > 0.98, f"{be}: alignment too low"
        assert 0.95 <= f_sph["tv_solidity"] <= 1.0, f"{be}: solidity out of bounds"
        assert abs(f_sph["tv_protrusion_mm"]) < 0.25, f"{be}: sphere protrusion not near 0"

        # Bumped sphere: add a small protruding lobe pointing directly at cochlea along +x
        bump = ((gx - 7.5) ** 2 + gy * gy + gz * gz) <= 3.0 ** 2
        tum_bump = tum_sphere | bump
        coc_bump = ((gx - 13.5) ** 2 + gy * gy + gz * gz) <= 2.0 ** 2
        f_bump = compute_surface_shape_features(tum_bump, coc_bump, origin, spacing_mm=h, backend=be)
        print(
            f"[{be}] bumped protrusion={f_bump['tv_protrusion_mm']:.3f} mm (>0) | "
            f"solidity={f_bump['tv_solidity']:.4f} (< sphere) | "
            f"patch5_max_curv={f_bump['tv_patch5_max_curv']:.4f} (> sphere {f_sph['tv_patch5_max_curv']:.4f}) | "
            f"align={f_bump['tv_closest_normal_align']:.4f}"
        )
        assert f_bump["tv_protrusion_mm"] > 1.0, f"{be}: bump protrusion should be > 1.0 mm"
        assert f_bump["tv_solidity"] < f_sph["tv_solidity"], f"{be}: bump solidity should drop below sphere"

    if local_v2_csv is not None:
        print(f"\n== Offline v2 Baseline + Pipeline Smoke Test ({local_v2_csv}) ==")
        df = pd.read_csv(local_v2_csv).sort_values("patient").reset_index(drop=True)
        # Synthesize deterministic dummy shape columns ONLY to exercise pipeline/bootstrap/plot code.
        rng = np.random.default_rng(123)
        for feat in ALL_NEW_FEATS:
            df[feat] = rng.normal(0.0, 1.0, size=len(df))
        df.loc[df["min_dist_mm"] > 5.0, ["tv_patch5_mean_curv", "tv_patch5_max_curv"]] = np.nan
        if out_dir is None:
            raise ValueError("--out is required when --local-v2-csv is provided")
        analyse(df, out_dir, n_boot=n_boot, seed=seed, run_new_features=True,
                extra_meta={"mode": "offline_selftest_synthetic_shape_cols_only"})


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="Pre-registered cochlea-facing tumour surface shape check (v2).")
    ap.add_argument("--data", type=Path, help="TCIA dataset root folder (server run)")
    ap.add_argument("--repo", type=Path, help="Jordhie's GammaKnife_Cochlear_Dose checkout (commit e45ea5f)")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="Extract first N patients only (smoke test, no refit)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selftest", action="store_true", help="Run synthetic geometry self-test")
    ap.add_argument("--local-v2-csv", type=Path, help="Optional local v2 CSV for offline pipeline smoke test")
    args = ap.parse_args()

    if args.selftest:
        run_selftest(local_v2_csv=args.local_v2_csv, out_dir=args.out, n_boot=args.n_boot, seed=args.seed)
        return

    if not args.data or not args.repo:
        ap.error("--data and --repo are required unless --selftest is set")

    import pandas as pd

    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.repo / "scripts"))
    import reproduce_geometry_baselines as rgb

    inv = pd.read_csv(args.repo / "datasets/patient_feature_inventory_142.csv").sort_values("patient").reset_index(drop=True)
    v2 = rgb.ensure_engineered_features(
        pd.read_csv(args.repo / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv")
    ).sort_values("patient").reset_index(drop=True)
    assert (v2["patient"] == inv["patient"]).all() and (v2["fold"] == inv["fold"]).all()
    assert list(rgb.F_GEOM) == F_GEOM, f"F_GEOM mismatch: {list(rgb.F_GEOM)}"

    cohort = list(inv["patient"])
    folders = [str(args.data / d) for d in sorted(os.listdir(args.data)) if (args.data / d).is_dir()]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        index = [i for i in ex.map(index_folder, folders, chunksize=32) if i]
    by_patient = collections.defaultdict(list)
    for item in index:
        by_patient[item["patient"]].append(item)
    print(f"== Index: {len(folders)} folders, {len(by_patient)} patients; cohort {len(cohort)}")

    if args.limit:
        cohort = cohort[:args.limit]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(process_patient, [(p, by_patient.get(p, [])) for p in cohort]))

    feats_df = pd.DataFrame(rows)
    feats_df.to_csv(args.out / "surface_shape_features.csv", index=False)
    print(f"Wrote {args.out / 'surface_shape_features.csv'}")
    errs = feats_df[feats_df["error"].notna()] if "error" in feats_df else feats_df.iloc[0:0]
    print(f"Extraction errors: {len(errs)}")
    if len(errs):
        print(errs[["patient", "error"]].to_string(index=False))
    if "seq_used" in feats_df:
        print("RTSTRUCT frame used:", feats_df["seq_used"].value_counts(dropna=False).to_dict())
    if "surface_backend" in feats_df:
        print("Surface backend used:", feats_df["surface_backend"].value_counts(dropna=False).to_dict())

    if args.limit:
        print("Smoke test (--limit): skipping baseline refit.")
        return
    if len(errs):
        raise RuntimeError(f"Stopping: {len(errs)} patients failed surface feature extraction")

    merged = v2.merge(feats_df, on="patient", how="left")
    assert len(merged) == len(v2) and (merged["patient"] == v2["patient"]).all()
    merged.to_csv(args.out / "surface_shape_merged_v2.csv", index=False)
    analyse(
        merged,
        args.out,
        n_boot=args.n_boot,
        seed=args.seed,
        run_new_features=True,
        extra_meta={"mode": "server_full_142", "repo": str(args.repo), "data": str(args.data)},
    )


if __name__ == "__main__":
    main()
