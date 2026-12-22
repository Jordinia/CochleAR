#!/usr/bin/env python3
"""Rerun every job of the project from the raw dataset and check that ALL saved values come out the same.

Run on the server (GPU + the real dataset), from a fresh pull of the repo:

    python verification/reproduce_all.py                 # everything, in dependency order
    python verification/reproduce_all.py --dry-run       # print the commands only
    python verification/reproduce_all.py --steps job92_pointnet,job93_pointnet_ablation
    python verification/reproduce_all.py --compare-only  # re-check outputs already in verification/runs/

Each job writes to verification/runs/<step>/ (never into the committed results). Later jobs read the files that
earlier REruns produced (point clouds, inputs, predictions), so the whole chain is reproduced, not only the last link.
Then every file the rerun produced that also exists in the committed results folder is compared:
  - CSV: same rows (aligned on `patient`) and columns; every number must be identical (all seeds s0..s4, the
    5-seed ensembles, baselines, features). For every prediction column the MAE is reported on both sides.
  - JSON: every number and string must be identical (keys about timing, paths, versions are skipped).
  - TXT: identical after dropping lines with absolute paths or run times.
The CPU analyses (experiments 03, 09 to 13, 10_clinical) are rerun last, on the committed predictions.

Outputs: verification/runs/REPORT.md, report_files.csv, report_columns.csv. Exit code 1 if anything fails.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # this repo folder (cochlear_dose package, main_method/, experiments/)
JR = ROOT.parent                        # Jordhie's repo (datasets/, scripts/, src/)
RUNS = HERE / "runs"
ONE_THREAD = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}   # what the GCAG v2 and PointNet++ launchers set

# The MRI bias correction (N4, SimpleITK) gives slightly different values (about 1e-6) for different thread counts, and
# that is enough to change a trained model. Pin the thread count each original job had: job 96 ran with 8 CPUs, job 103 with 16.
ITK_8 = {"ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "8"}
ITK_16 = {"ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS": "16"}

# the 9 files of Jordhie's repo our code reads; our results were made at his commit e45ea5f
JR_INPUTS = ["datasets/geometry_features_v2_coherent_edt_ibsi_142.csv", "datasets/patient_feature_inventory_142.csv",
             "evaluation/geometry-audit-v2-coherent-comparison.csv", "evaluation/geometry-audit-v2-dose-validation-142.csv",
             "scripts/reproduce_geometry_baselines.py", "scripts/run_geometry_literature_extensions.py",
             "scripts/train_3d_cnn.py", "scripts/train_phase2_variants.py", "src/rasterize.py"]


def steps(data, workers):
    """(name, list of commands, committed results folder, extra env). {out} = this step's run folder, {run:X} = step X's."""
    D, R, W = str(data), str(JR), str(workers)
    c92 = "{run:job92_pointnet}/point_clouds_142.npz"
    o92 = "{run:job92_pointnet}/pointnet_l0_oof_predictions.csv"
    o93 = "{run:job93_pointnet_ablation}/ablation_oof_predictions.csv"
    i103 = "{run:job103_gcag_inputs}/gcag_inputs_142.npz"
    o105 = "{run:job105_gcag_improved_mri}/gcag_v2_oof.csv"
    gv2 = ["main_method/gcag_v2_check.py", "--repo", R, "--clouds-npz", c92, "--inputs-npz", i103, "--baseline-oof", o93, "--out", "{out}"]
    S = [
        # ---- main method
        ("job92_pointnet", [["main_method/pointnet_l0_check.py", "--data", D, "--repo", R, "--out", "{out}", "--workers", W]],
         "main_method/results/pointnet_l0_job92", {}),
        ("job93_pointnet_ablation", [["main_method/pointnet_ablation_check.py", "--repo", R, "--clouds-npz", c92, "--job92-oof", o92,
                                      "--out", "{out}", "--workers", W]], "main_method/results/pointnet_ablation_job93", {}),
        ("job94_gcag", [["main_method/gcag_l0_check.py", "--repo", R, "--clouds-npz", c92, "--job92-oof", o92, "--out", "{out}"]],
         "main_method/results/gcag_l0_job94", {}),
        ("job96_pointnet_mri", [["main_method/pointnet_ablation_check.py", "--repo", R, "--clouds-npz", c92, "--job92-oof", o92,
                                 "--run-c2", "--data", D, "--out", "{out}", "--workers", W]], "experiments/05_mri_pointnet/results", ITK_8),
        ("job103_gcag_inputs", [["main_method/gcag_inputs_check.py", "--data", D, "--repo", R, "--cloud-npz", c92,
                                 "--mri96-npz", "{run:job96_pointnet_mri}/mri_point_channels_142.npz", "--out", "{out}", "--workers", W]],
         "main_method/results/gcag_inputs_job103", ITK_16),
        ("job105_gcag_improved_mri", [gv2 + ["--arms", "gcag_rerun,gcag_plus,gcag_plus_mri", "--shuffle-control"]],  # only job 105 ran the control
         "experiments/08_gcag_improved_mri/results/job105", ONE_THREAD),
        ("jobs106_107_gcag_parts", [gv2 + ["--arms", "gcag_rerun,gcag_summary_only,gcag_pointdose_only"]],
         "experiments/08_gcag_improved_mri/results/jobs106_107", ONE_THREAD),
        ("job108_gcag_ablation", [gv2 + ["--arms", "gcag_rerun,gcag_no_edge_bias,gcag_distance_only,gcag_no_geo"]],
         "main_method/results/gcag_ablation_job108", ONE_THREAD),
        ("pointnet2", [["main_method/pointnet2_check.py", "--repo", R, "--clouds-npz", c92, "--baseline-oof", o93, "--gcag-oof", o105,
                        "--out", "{out}"]], "main_method/results/pointnet2", ONE_THREAD),
        # ---- Q5 dose maps (job 99 ran without the baseline file, so no --baseline-oof, as originally)
        ("job98_q5_t2", [["experiments/06_q5_dose_map_feasibility/q5_feasibility_check.py", "--data", D, "--repo", R, "--frame", "T2",
                          "--out", "{out}", "--baseline-oof", o93, "--workers", W]],
         "experiments/06_q5_dose_map_feasibility/results/t2_outlines_job98", {}),
        ("job99_q5_t1", [["experiments/06_q5_dose_map_feasibility/q5_feasibility_check.py", "--data", D, "--repo", R, "--frame", "T1",
                          "--out", "{out}", "--workers", W]], "experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99", {}),
        ("job101_q5_unet", [["experiments/07_q5_dense_unet/q5_dense_unet_check.py", "--cubes", "{run:job99_q5_t1}/q5_cubes_142.npz",
                             "--prior-oof", "{run:job99_q5_t1}/q5_prior_oof.csv", "--repo", R, "--out", "{out}", "--baseline-oof", o93]],
         "experiments/07_q5_dense_unet/results", {}),
        # ---- experiments that read the DICOM data
        ("jobs73_76_cochlea_sparing", [["experiments/01_cochlea_sparing/cochlea_check.py", "--data", D, "--out", "{out}", "--workers", W]],
         "experiments/01_cochlea_sparing/results", {}),
        ("job85_q1_q3", [["experiments/02_noise_floor_and_error/q1_q3_check.py", "--repo", R, "--out", "{out}"]],
         "experiments/02_noise_floor_and_error/results", {}),
        ("job88_aperture", [["experiments/03_aperture_fluid/aperture_check.py", "--data", D, "--repo", R, "--out", "{out}", "--workers", W]],
         "experiments/03_aperture_fluid/results", {}),
        ("aperture_nonlinear", [["experiments/03_aperture_fluid/aperture_nonlinear_check.py", "--inp",
                                 "{run:job88_aperture}/aperture_features_with_preds.csv", "--out", "{out}"]],
         "experiments/03_aperture_fluid/results", {}),
        ("job90_surface_shape", [["experiments/04_surface_shape_features/surface_shape_check.py", "--data", D, "--repo", R,
                                  "--out", "{out}", "--workers", W]], "experiments/04_surface_shape_features/results", {}),
        ("jobs109_111_fundus", [["experiments/14_fundus_proxy/fundus_proxy_check.py", "--data", D, "--repo", R, "--oof", o105,
                                 "--out", "{out}", "--workers", W, "--blind-qa"],
                                ["experiments/14_fundus_proxy/fundus_proxy_check.py", "--data", D, "--repo", R, "--oof", o105,
                                 "--out", "{out}", "--workers", W]], "experiments/14_fundus_proxy/results", {}),
        ("label_json", [["experiments/15_label_json/label_json_check.py", "--data", D, "--json-root", str(Path(D) / "contours"),
                         "--repo", R, "--oof", o105, "--audit", "{run:job98_q5_t2}/q5_patient_audit.csv", "--out", "{out}", "--workers", W]],
         "experiments/15_label_json/results", {}),
    ]
    # ---- CPU analyses of the committed predictions (each writes one text file)
    an = [("experiments/12_q2_power/q2_power_check.py", "experiments/12_q2_power/results/q2_power_check.txt"),
          ("experiments/13_recalibration/recalibration_check.py", "experiments/13_recalibration/results/recalibration_check.txt"),
          ("experiments/11_near_cochlea_floor/near_floor_check.py", "experiments/11_near_cochlea_floor/results/near_floor_check.txt"),
          ("experiments/09_error_sources/error_sources.py", "experiments/09_error_sources/results/error_sources.txt")]
    an += [(f"experiments/10_clinical/{s}.py", f"experiments/10_clinical/{o}") for s, o in [
        ("warning_conformal", "warning_conformal_all.txt"), ("group_flag_check", "group_flag_check.txt"),
        ("warning_group_check", "warning_group_check.txt"), ("plan_check_flags", "plan_check_flags.txt"),
        ("plan_check_planted", "plan_check_planted.txt"), ("plan_check_planted_groups", "plan_check_planted_groups.txt"),
        ("plan_check_cross4", "plan_check_cross4.txt"), ("gcag_vs_pointnet", "gcag_vs_pointnet.txt"),
        ("warning_robustness", "warning_robustness.txt")]]
    for script, saved in an:
        S.append((f"analysis_{Path(script).stem}", [[script, "{out}/" + Path(saved).name]], str(Path(saved).parent), {}))
    j93 = "main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv"
    for script, args, saved in [
            ("flag_metrics", [j93], "flag_metrics_job93.txt"),
            ("flag_metrics_gcag", ["main_method/results/gcag_l0_job94/gcag_l0_oof_predictions.csv"], "flag_metrics_gcag_job94.txt"),
            ("flag_metrics_gcag_v2", [j93, "experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv"], "flag_metrics_gcag_v2_job105.txt"),
            ("flag_metrics_q5", [j93, "experiments/07_q5_dense_unet/results/q5_unet_oof.csv"], "flag_metrics_q5_job101.txt")]:
        S.append((f"analysis_{script}", [[f"experiments/10_clinical/{script}.py"] + args + [">{out}/" + saved]], "experiments/10_clinical", {}))
    return S


# arrays the CPU analyses read from the committed results folders (they are not in git): link them from the reruns
ARRAY_LINKS = [("job99_q5_t1", "q5_cubes_142.npz", "experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99"),
               ("job98_q5_t2", "q5_cubes_142.npz", "experiments/06_q5_dose_map_feasibility/results/t2_outlines_job98"),
               ("job103_gcag_inputs", "gcag_inputs_142.npz", "main_method/results/gcag_inputs_job103"),
               ("job105_gcag_improved_mri", "gcag_v2_part_*.npz", "experiments/08_gcag_improved_mri/results/job105")]


def link_arrays():
    for step, pattern, dst in ARRAY_LINKS:
        for f in (RUNS / step).glob(pattern):
            target = ROOT / dst / f.name
            if not target.exists():
                target.symlink_to(f)


def expand(cmd, step):
    out, redirect = [], None
    for a in cmd:
        a = a.replace("{out}", str(RUNS / step))
        a = re.sub(r"\{run:(\w+)\}", lambda m: str(RUNS / m.group(1)), a)
        if a.startswith(">"):
            redirect = a[1:]
        else:
            out.append(a)
    return out, redirect


def run_step(name, cmds, env_extra, dry):
    d = RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    log = d / "run.log"
    for cmd in cmds:
        args, redirect = expand(cmd, name)
        print(f"[{name}] python {' '.join(args)}" + (f" > {redirect}" if redirect else ""), flush=True)
        if dry:
            continue
        env = dict(os.environ, PYTHONHASHSEED="0", MPLBACKEND="Agg", **env_extra)
        t0 = time.time()
        with open(log, "a") as lg, (open(redirect, "w") if redirect else open(os.devnull, "w")) as so:
            r = subprocess.run([sys.executable] + args, cwd=ROOT, env=env, stdout=so if redirect else lg, stderr=lg)
        print(f"[{name}] exit {r.returncode} after {(time.time() - t0) / 60:.1f} min (log: {log.relative_to(ROOT)})", flush=True)
        if r.returncode:
            return False
    if not dry:
        (d / ".done").write_text("ok\n")
    return True


# ------------------------------------------------------------------ comparison
# columns / JSON keys that hold run times, paths or software versions (not results): not compared
SKIP_COL = re.compile(r"(^|_)(sec|secs|seconds|time|elapsed|runtime|path|file|folder|dir)$", re.I)
SKIP_KEY = re.compile(r"((^|_)(sec|secs|path|file|folder|dir|host|node|date|commit|python|torch|cuda|device|version|md5|"
                      r"workers)$|job_id|minutes|seconds|elapsed|runtime|(^|_)time(_|$))", re.I)
# differences this small are floating-point noise between machines (some saved files were made on a laptop)
FLOAT_NOISE = 1e-9

# One run is known not to be bit-exact on GPU: it changed in each of two server reruns (2026-12-22, HANDOFF.md section 7).
# step -> (prediction columns allowed to drift, reason). Everything else in these steps must still be exact,
# and the 5-seed ensemble MAE of the drifting model must stay within KNOWN_MAE_TOL of the committed one.
KNOWN_NONEXACT = {
    "pointnet2": ("pred_pointnet2", "PointNet++ is not bit-exact on GPU (likely torch.gather in training)"),
}
KNOWN_MAE_TOL = 0.02   # Gy; a third of the smallest gain 142 patients can detect (0.06 Gy)


def apply_known(name, rows, cols):
    """Relabel FAIL rows of a known non-exact step as KNOWN DIFF if only the expected model drifted, and only a little."""
    if name not in KNOWN_NONEXACT:
        return
    prefix, reason = KNOWN_NONEXACT[name]
    step_cols = [c for c in cols if c["step"] == name]
    others_exact = all(c["identical"] for c in step_cols if not c["column"].startswith(prefix))
    ens = [c for c in step_cols if c["column"] == prefix + "_ens"]
    small = bool(ens) and all(abs(c["MAE rerun (Gy)"] - c["MAE committed (Gy)"]) <= KNOWN_MAE_TOL for c in ens)
    for r in rows:
        if r["step"] == name and r["result"] == "FAIL":
            if others_exact and small:
                d = ens[0]
                r["result"] = "KNOWN DIFF"
                r["detail"] = (f"{r['detail']}; {reason}; ensemble MAE {d['MAE committed (Gy)']:.4f} -> {d['MAE rerun (Gy)']:.4f} Gy "
                               f"(within {KNOWN_MAE_TOL} Gy)")
            else:
                r["detail"] += f"; known non-exact step, but the drift is larger than expected or other columns changed"
SKIP_LINE = re.compile(r"(/home/|/Users/|/private/|/tmp/|/scratch/|\b\d+(\.\d+)? ?(sec|s|min)\b|elapsed|took|SLURM_JOB_ID|pid )", re.I)


def compare_csv(a, b, tol):
    if Path(a).read_text().strip() == "" and Path(b).read_text().strip() == "":
        return True, "both files empty (no comparison was run, as in the original)", []
    x, y = pd.read_csv(a), pd.read_csv(b)
    cols = []
    if list(x.columns) != list(y.columns):
        return False, f"columns differ: {sorted(set(x.columns) ^ set(y.columns))[:6]}", cols
    if "patient" in x.columns and x["patient"].is_unique and y["patient"].is_unique:
        if set(x["patient"]) != set(y["patient"]):
            return False, "different patients", cols
        x, y = x.set_index("patient").sort_index(), y.set_index("patient").sort_index()
    elif len(x) != len(y):
        return False, f"rows {len(x)} vs {len(y)}", cols
    ok, worst = True, 0.0
    label = x["co_dmean_gy"] if "co_dmean_gy" in x.columns else None
    for c in x.columns:
        if SKIP_COL.search(c) and not c.startswith("pred_"):
            continue
        u, v = x[c], y[c]
        if pd.api.types.is_numeric_dtype(u) and pd.api.types.is_numeric_dtype(v):
            uu, vv = u.to_numpy(float), v.to_numpy(float)
            same = np.array_equal(uu, vv, equal_nan=True)
            diff = float(np.nanmax(np.abs(uu - vv))) if len(uu) and not same else 0.0
            same = same or diff <= tol
            worst = max(worst, diff)
            if c.startswith("pred_") and label is not None:
                cols.append({"column": c, "identical": same, "max |diff|": diff,
                             "MAE committed (Gy)": float(np.nanmean(np.abs(vv - y["co_dmean_gy"].to_numpy(float)))),
                             "MAE rerun (Gy)": float(np.nanmean(np.abs(uu - label.to_numpy(float))))})
        else:
            same = u.fillna("<NA>").astype(str).tolist() == v.fillna("<NA>").astype(str).tolist()
        ok &= bool(same)
    if not ok and worst <= FLOAT_NOISE and all(c["max |diff|"] <= FLOAT_NOISE for c in cols):
        return "NOISE", f"max |diff| {worst:.3g} (float noise between machines)", cols
    return ok, f"max |diff| {worst:.3g}", cols


def flatten(o, p=""):
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            if not SKIP_KEY.search(str(k)) and not (isinstance(v, str) and "/" in v):
                out.update(flatten(v, f"{p}{k}."))
        return out
    if isinstance(o, list):
        out = {}
        for i, v in enumerate(o):
            out.update(flatten(v, f"{p}{i}."))
        return out
    return {p[:-1]: o}


def compare_json(a, b, tol):
    x, y = flatten(json.loads(Path(a).read_text())), flatten(json.loads(Path(b).read_text()))
    bad = [k for k in set(x) | set(y)
           if not (x.get(k) == y.get(k) or (isinstance(x.get(k), (int, float)) and isinstance(y.get(k), (int, float))
                                             and abs(x[k] - y[k]) <= tol))]
    return not bad, (f"{len(bad)} values differ, e.g. {sorted(bad)[:3]}" if bad else f"{len(x)} values identical"), []


def compare_txt(a, b, tol):
    keep = lambda p: [l for l in Path(p).read_text().splitlines() if not SKIP_LINE.search(l)]
    x, y = keep(a), keep(b)
    bad = sum(1 for u, v in zip(x, y) if u != v) + abs(len(x) - len(y))
    return bad == 0, (f"{bad} lines differ" if bad else f"{len(x)} lines identical"), []


def compare_step(name, committed, report_files, report_cols, tol):
    run, ref = RUNS / name, ROOT / committed
    produced = {p.name for p in run.iterdir() if p.is_file() and p.suffix in (".csv", ".json", ".txt") and p.name != "run.log"} if run.exists() else set()
    for fname in sorted(produced & {p.name for p in ref.iterdir() if p.is_file()}):
        fn = {".csv": compare_csv, ".json": compare_json, ".txt": compare_txt}[Path(fname).suffix]
        try:
            ok, note, cols = fn(run / fname, ref / fname, tol)
        except Exception as e:  # noqa: BLE001
            ok, note, cols = False, f"could not compare: {type(e).__name__}: {e}", []
        result = "PASS (float noise)" if ok == "NOISE" else ("PASS" if ok else "FAIL")
        report_files.append({"step": name, "file": f"{committed}/{fname}", "result": result, "detail": note})
        for c in cols:
            report_cols.append({"step": name, "file": fname, **c})


def precheck():
    print(f"repo folder: {ROOT}\nJordhie's repo: {JR}")
    try:
        head = subprocess.run(["git", "-C", str(JR), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        changed = subprocess.run(["git", "-C", str(JR), "diff", "--name-only", "e45ea5f", "HEAD", "--"] + JR_INPUTS,
                                 capture_output=True, text=True).stdout.split()
        print(f"Jordhie's repo at {head}; input files changed since e45ea5f: {changed or 'none'}")
        if changed:
            print("WARNING: inputs changed since the commit our results were made with; differences are expected.")
    except FileNotFoundError:
        print("git not found; skipping the input-file check")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "dataset", help="DICOM dataset folder (default: dataset/ in this folder)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    ap.add_argument("--steps", default="", help="comma-separated step names (default: all); see --list")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    ap.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    ap.add_argument("--compare-only", action="store_true", help="do not run, only compare what is in verification/runs/")
    ap.add_argument("--rerun", action="store_true", help="rerun steps that already finished (default: skip them)")
    ap.add_argument("--tol", type=float, default=0.0, help="allowed absolute difference (default 0 = exact)")
    args = ap.parse_args()
    S = steps(args.data, args.workers)
    if args.list:
        for name, cmds, committed, _ in S:
            print(f"{name:34s} -> compares with {committed}")
        return
    chosen = [s for s in S if not args.steps or s[0] in args.steps.split(",")]
    precheck()
    RUNS.mkdir(exist_ok=True)
    if not args.compare_only:
        for name, cmds, committed, env in chosen:
            if name.startswith("analysis_") and not args.dry_run:
                link_arrays()
            if (RUNS / name / ".done").exists() and not args.rerun:
                print(f"[{name}] already done, skipping (use --rerun to redo)")
                continue
            if not run_step(name, cmds, env, args.dry_run):
                print(f"[{name}] FAILED; later steps that need it will fail too. See its run.log.")
    if args.dry_run:
        return
    rf, rc = [], []
    for name, cmds, committed, _ in chosen:
        if not (RUNS / name / ".done").exists():
            rf.append({"step": name, "file": "", "result": "FAIL", "detail": "step did not finish"})
            continue
        n = len(rf)
        compare_step(name, committed, rf, rc, args.tol)
        apply_known(name, rf, rc)
        if len(rf) == n:
            rf.append({"step": name, "file": "", "result": "FAIL", "detail": "no output file to compare"})
    files, cols = pd.DataFrame(rf), pd.DataFrame(rc)
    files.to_csv(RUNS / "report_files.csv", index=False)
    cols.to_csv(RUNS / "report_columns.csv", index=False)
    n_fail = int((files["result"] == "FAIL").sum())
    n_noise = int((files["result"] == "PASS (float noise)").sum())
    n_known = int((files["result"] == "KNOWN DIFF").sum())
    lines = ["# Reproduction report", "", f"Compared {len(files)} files ({len(cols)} prediction columns): "
             f"{len(files) - n_fail - n_noise - n_known} PASS (exact), {n_noise} PASS (float noise below {FLOAT_NOISE:g}), "
             f"{n_known} KNOWN DIFF (runs known not to be bit-exact, within {KNOWN_MAE_TOL} Gy), {n_fail} FAIL. "
             f"Tolerance {args.tol}.", "",
             "| step | file | result | detail |", "|---|---|---|---|"]
    lines += [f"| {r.step} | {r.file} | {r.result} | {r.detail} |" for r in files.itertuples()]
    (RUNS / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
