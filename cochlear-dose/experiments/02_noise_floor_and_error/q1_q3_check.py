#!/usr/bin/env python3
"""Q1 (noise floor) and Q3 (where the error lives), v2 only.

Reads only CSVs from Jordhie's repo (GammaKnife_Cochlear_Dose, commit e45ea5f).
No DICOM, no GPU.

Q1a  Label noise. Same plan, two measurements of cochlea mean dose:
     T1-frame vs T2-frame contour, and 0.25 mm subvoxel vs stored label.
     If two labels of one plan differ by d, a perfect model still scores
     about mean|d|/sqrt(2). Lower bound on the floor.
Q1b  Geometry twins. All patient pairs: geometry distance vs |dose difference|
     (Rx-normalized, back in Gy). The |dose diff| extrapolated to zero geometry
     distance, divided by sqrt(2), is the floor for models using these features
     (planner choice + label noise + geometry the features miss).
     Not a floor for image models.
Q3   Regenerates the v2 per-patient predictions with Jordhie's own
     run_core_ladder_on_df (the repo stores only the v2 MAEs), checks them against
     geometry-audit-v2-coherent-comparison.csv, then reports error per subgroup.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AUDIT_FLAGGED = ["VS-SEG-001", "VS-SEG-222"]  # known dose-export problems (audit)
TWIN_FEATS = ["min_dist_mm", "dth_p50_mm", "log_tv_vol_cc", "tv_extent_toward_coch_mm"]
Q3_MODELS = ["B0_Median", "B1_Linear_Dist_Rx", "G2b_ElasticNet_NormRx", "G3_GPR_Geom",
             "H_Hybrid_Falloff_ElasticNet_CrossFit"]
REF = "G2b_ElasticNet_NormRx"
CHECK_TOL_GY = 0.002


def boot_mean_ci(v, n_boot, rng):
    v = np.asarray(v, float)
    if len(v) < 2:
        return np.nan, np.nan
    m = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


# ------------------------------------------------------------------ Q1a
def q1a_label_noise(dv, groups):
    flagged = dv["patient"].isin(AUDIT_FLAGGED).to_numpy()
    rows = []
    for col in ["diff_t2_minus_t1", "diff_subvoxel_minus_stored", "diff_t2_dose_minus_t1_dose_same_pts"]:
        for excl in [False, True]:
            for g in ["all", "near", "mid", "far"]:
                m = np.ones(len(dv), bool) if g == "all" else (groups["dist_tertile"] == g).to_numpy()
                if excl:
                    m = m & ~flagged  # new array: pandas 3 to_numpy() can return a read-only view
                a = dv.loc[m, col].abs().to_numpy(float)
                rows.append({"measure": col, "excl_audit_flagged": excl, "group": g, "n": len(a),
                             "mean_abs_gy": a.mean(), "median_abs_gy": np.median(a),
                             "p90_abs_gy": np.quantile(a, 0.9), "max_abs_gy": a.max(),
                             "floor_mae_est_gy": a.mean() / np.sqrt(2)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Q1b
def pairs(X, y_norm, rx):
    i, j = np.triu_indices(len(X), k=1)
    dist = np.linalg.norm(X[i] - X[j], axis=1)
    dgy = np.abs(y_norm[i] - y_norm[j]) * (rx[i] + rx[j]) / 2
    return dist, dgy


def intercept_fit(X, y_norm, rx, close_q):
    dist, dgy = pairs(X, y_norm, rx)
    keep = dist <= np.quantile(dist, close_q)
    slope, intercept = np.polyfit(dist[keep], dgy[keep], 1)
    return intercept, slope, int(keep.sum())


def q1b_twins(v2, feats, close_q, n_boot, rng):
    X = v2[feats].to_numpy(float)
    X = (X - X.mean(0)) / X.std(0)
    rx = v2["rx_gy"].to_numpy(float)
    y_norm = v2["co_dmean_gy"].to_numpy(float) / rx

    dist, dgy = pairs(X, y_norm, rx)
    edges = np.quantile(dist, [0, .01, .02, .05, .10, .25, .50, 1])
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dist >= lo) & (dist <= hi)
        bins.append({"dist_lo_sd": lo, "dist_hi_sd": hi, "n_pairs": int(m.sum()),
                     "mean_abs_dose_diff_gy": dgy[m].mean(), "median_abs_dose_diff_gy": np.median(dgy[m])})

    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    nn_diff = np.abs(y_norm - y_norm[nn]) * (rx + rx[nn]) / 2

    intercept, slope, n_close = intercept_fit(X, y_norm, rx, close_q)
    boots = []
    for _ in range(n_boot):  # resample patients, not pairs (pairs share patients)
        idx = np.unique(rng.integers(0, len(X), len(X)))
        boots.append(intercept_fit(X[idx], y_norm[idx], rx[idx], close_q)[0])
    lo, hi = np.quantile(boots, [0.025, 0.975])
    summary = {
        "features": feats, "close_pair_quantile": close_q, "n_close_pairs": n_close,
        "intercept_abs_diff_gy": intercept, "intercept_ci95_gy": [lo, hi], "slope_gy_per_sd": slope,
        "floor_mae_est_gy": intercept / np.sqrt(2), "floor_mae_ci95_gy": [lo / np.sqrt(2), hi / np.sqrt(2)],
        "nn_mean_abs_diff_gy": nn_diff.mean(), "nn_floor_mae_est_gy": nn_diff.mean() / np.sqrt(2),
        "nn_median_geom_dist_sd": float(np.median(D.min(1))),
    }
    return pd.DataFrame(bins), summary


# ------------------------------------------------------------------ Q3
def make_groups(v2, inv):
    d = v2["min_dist_mm"].to_numpy(float)
    d1, d2 = np.quantile(d, [1 / 3, 2 / 3])  # same tertile rule as Jordhie's scripts
    vol = v2["tv_vol_cc"].to_numpy(float)
    v1, v2_ = np.quantile(vol, [1 / 3, 2 / 3])
    groups = pd.DataFrame({
        "all": "all",
        "dist_tertile": np.where(d < d1, "near", np.where(d <= d2, "mid", "far")),
        "label_4gy": np.where(v2["exceed_4gy"].to_numpy() == 1, "gt4", "le4"),
        "rx": v2["rx_gy"].map(lambda r: f"{r:g}Gy").to_numpy(),
        "t2_family": inv["t2_family"].to_numpy(),
        "tv_vol_tertile": np.where(vol < v1, "small", np.where(vol <= v2_, "medium", "large")),
    })
    return groups, {"dist_tertile_mm": [d1, d2], "tv_vol_tertile_cc": [v1, v2_]}


def q3_subgroups(y, preds, groups, n_boot, rng):
    err_ref = np.abs(preds[REF] - y)
    rows = []
    for gcol in groups.columns:
        for g in sorted(groups[gcol].unique(), key=str):
            m = (groups[gcol] == g).to_numpy()
            for name, p in preds.items():
                e = np.abs(p - y)
                lo, hi = boot_mean_ci(e[m], n_boot, rng)
                delta = e[m] - err_ref[m]
                dlo, dhi = boot_mean_ci(delta, n_boot, rng)
                rows.append({"grouping": gcol, "group": g, "n": int(m.sum()), "model": name,
                             "mae_gy": e[m].mean(), "mae_ci95_lo": lo, "mae_ci95_hi": hi,
                             "bias_gy": (p - y)[m].mean(), "share_of_model_total_error": e[m].sum() / e.sum(),
                             "delta_vs_G2b_gy": delta.mean(), "delta_ci95_lo": dlo, "delta_ci95_hi": dhi})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True, help="Jordhie's GammaKnife_Cochlear_Dose checkout")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--close-q", type=float, default=0.05, help="fraction of closest pairs for the twin fit")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    sys.path.insert(0, str(args.repo / "scripts"))
    from reproduce_geometry_baselines import F_GEOM, ensure_engineered_features
    from run_geometry_literature_extensions import run_core_ladder_on_df

    def load(rel):
        return pd.read_csv(args.repo / rel).sort_values("patient").reset_index(drop=True)

    v2 = ensure_engineered_features(load("datasets/geometry_features_v2_coherent_edt_ibsi_142.csv"))
    dv = load("evaluation/geometry-audit-v2-dose-validation-142.csv")
    inv = load("datasets/patient_feature_inventory_142.csv")
    coh = pd.read_csv(args.repo / "evaluation/geometry-audit-v2-coherent-comparison.csv").set_index("model")

    # step 0: sanity
    for name, other in [("dose_validation", dv), ("inventory", inv)]:
        assert (v2["patient"] == other["patient"]).all(), f"patient order mismatch: {name}"
        assert (v2["fold"] == other["fold"]).all(), f"fold mismatch: {name}"
    assert np.allclose(v2["co_dmean_gy"], inv["co_dmean_gy"], atol=1e-6), "label differs: inventory"
    assert np.allclose(v2["co_dmean_gy"], dv["stored_co_dmean_gy"], atol=1e-6), "label differs: dose_validation"
    y = v2["co_dmean_gy"].to_numpy(float)
    groups, cuts = make_groups(v2, inv)

    # step 1: Q1a
    q1a = q1a_label_noise(dv, groups)
    q1a.to_csv(args.out / "q1a_label_noise.csv", index=False)

    # step 2: Q1b (compact features, plus F_GEOM without Rx as sensitivity)
    bins_c, twin_c = q1b_twins(v2, TWIN_FEATS, args.close_q, args.n_boot, rng)
    bins_f, twin_f = q1b_twins(v2, [f for f in F_GEOM if f != "rx_gy"], args.close_q, args.n_boot, rng)
    pd.concat([bins_c.assign(features="compact"), bins_f.assign(features="F_GEOM_noRx")]) \
        .to_csv(args.out / "q1b_twin_bins.csv", index=False)

    # step 3: regenerate v2 per-patient predictions
    print("Regenerating v2 core ladder with Jordhie's run_core_ladder_on_df ...", flush=True)
    preds = run_core_ladder_on_df(v2)
    oof = v2[["patient", "fold", "rx_gy", "co_dmean_gy", "exceed_4gy", "min_dist_mm", "tv_vol_cc"]].copy()
    check = {}
    for m, p in preds.items():
        oof[f"pred_{m}"] = p
        mae = float(np.abs(p - y).mean())
        repo = float(coh.loc[m, "v2_mae_142"]) if m in coh.index else float("nan")
        check[m] = {"mae_regenerated": mae, "mae_repo_v2": repo, "abs_diff": abs(mae - repo)}
    oof.to_csv(args.out / "v2_oof_core_ladder_142.csv", index=False)
    ref_ok = check[REF]["abs_diff"] <= CHECK_TOL_GY

    # step 4: Q3
    q3 = q3_subgroups(y, {m: preds[m] for m in Q3_MODELS}, groups, args.n_boot, rng)
    q3.to_csv(args.out / "q3_subgroups.csv", index=False)
    e_ref = np.abs(preds[REF] - y)
    feat_cols = ["patient", "fold", "rx_gy", "co_dmean_gy", "min_dist_mm", "dth_p50_mm", "tv_vol_cc",
                 "tv_extent_toward_coch_mm"]
    worst = v2[feat_cols].assign(
        pred_G2b=preds[REF], abs_err_gy=e_ref, signed_err_gy=preds[REF] - y,
        dist_tertile=groups["dist_tertile"], t2_family=groups["t2_family"],
        label_t2_minus_t1_gy=dv["diff_t2_minus_t1"],
    ).sort_values("abs_err_gy", ascending=False).head(15)
    worst.to_csv(args.out / "q3_worst15_G2b_v2.csv", index=False)

    # step 5: summary
    summary = {"repo_check_ok": ref_ok, "check_tolerance_gy": CHECK_TOL_GY, "v2_regeneration_check": check,
               "subgroup_cutoffs": cuts, "q1b_compact": twin_c, "q1b_F_GEOM_noRx": twin_f,
               "n_boot": args.n_boot, "close_q": args.close_q, "seed": args.seed}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    g2b = check[REF]["mae_regenerated"]
    print(f"\n=== Check: regenerated v2 G2b MAE {g2b:.4f} Gy vs repo {check[REF]['mae_repo_v2']:.4f} "
          f"-> {'OK' if ref_ok else 'MISMATCH, do not interpret Q3'}")
    print(pd.DataFrame(check).T.round(4).to_string())

    ctrl = q1a[(q1a.measure == "diff_t2_dose_minus_t1_dose_same_pts") & (q1a.group == "all") & q1a.excl_audit_flagged]
    print(f"\n=== Control: |T2 dose - T1 dose| at same points, mean {ctrl.mean_abs_gy.iloc[0]:.4f} Gy (should be ~0)")
    print("\n=== Q1a label noise (Gy)")
    print(q1a.round(4).to_string(index=False))

    print("\n=== Q1b geometry twins")
    for k, s in [("compact", twin_c), ("F_GEOM_noRx", twin_f)]:
        print(f"[{k}] floor MAE {s['floor_mae_est_gy']:.3f} Gy (95% CI {s['floor_mae_ci95_gy'][0]:.3f} to "
              f"{s['floor_mae_ci95_gy'][1]:.3f}), nearest-neighbour version {s['nn_floor_mae_est_gy']:.3f} Gy, "
              f"close pairs {s['n_close_pairs']}. Compare G2b v2 MAE {g2b:.3f} Gy")
    print(pd.concat([bins_c.assign(features="compact"), bins_f.assign(features="F_GEOM_noRx")]).round(3).to_string(index=False))

    print(f"\n=== Q3 subgroups (cutoffs: dist {np.round(cuts['dist_tertile_mm'], 2)} mm, "
          f"volume {np.round(cuts['tv_vol_tertile_cc'], 2)} cc)")
    print(q3.round(3).to_string(index=False))
    print("\n=== Q3 worst 15 patients for G2b (v2)")
    print(worst.round(3).to_string(index=False))
    print(f"\nWrote outputs to {args.out}")


if __name__ == "__main__":
    main()
