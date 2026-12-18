#!/usr/bin/env python3
"""Phase 2 4-GPU Async Queue on dg-threadripper (AMD Radeon AI PRO R9700 × 4):
  1. Matched Official MedicalNet Controls:
       - M1_1mm_matched_geom (seeds 42, 123, 2026 × 5 folds = 15)
       - M2_1mm_med3d_official_frozen (seeds 42, 123, 2026 × 5 folds = 15)
       - M3_1mm_med3d_rand_frozen (seeds 42, 123, 2026 × 5 folds = 15)
  2. Complete H1 Geometry Hybrid Multi-Seed:
       - H1_1mm_geom_hybrid (seeds 123, 2026 × 5 folds = 10)
  3. Proper CNN Split Conformal Calibration:
       - U4_D1_splitcal (seed 42 × 5 folds = 5)
  4. Controlled SDM Ablation (P0-E):
       - D1_masks_only_s42 (seed 42 × 5 folds = 5)
       - D1_masks_tvsdm_s42 (seed 42 × 5 folds = 5)
  5. Full Outer-Training D1 Refit (P1-D, fixed 60-epoch budget):
       - D1_refit114_s42 (seed 42 × 5 folds = 5)
"""
import concurrent.futures
import json
import os
import queue
import subprocess
import time

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
)
PYTHON = "/home/digilab/miniconda3/envs/ai/bin/python"
SCRIPTS = os.path.join(PROJECT_ROOT, "scripts")
HYBRID_CSV = os.path.join(PROJECT_ROOT, "data", "audit", "hybrid_enet_base_142.csv")


def run_job(gpu_id, job):
    out_dir = os.path.join(PROJECT_ROOT, "outputs", job["exp_name"], f"seed{job['seed']}_fold{job['fold']}")
    mpath = os.path.join(out_dir, "metrics.json")
    ppath = os.path.join(out_dir, "test_preds.csv")
    if os.path.exists(mpath) and os.path.exists(ppath):
        m = json.load(open(mpath))["meta"]
        return f"[GPU {gpu_id} SKIP] {job['exp_name']} s{job['seed']} f{job['fold']} test_mae={m['test_mae_gy']}"

    cmd = [PYTHON, os.path.join(SCRIPTS, job["script"]), "--gpu", str(gpu_id), "--project_root", PROJECT_ROOT]
    for k, v in job["args"].items():
        if isinstance(v, bool):
            if v:
                cmd.append(f"--{k}")
        else:
            cmd.extend([f"--{k}", str(v)])

    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Job failed on GPU {gpu_id}: {job}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    last = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "{}"
    return f"[GPU {gpu_id} DONE {time.time()-t0:.1f}s] {last}"


def build_jobs():
    jobs = []
    # Stage 1 priority: seed 42 of M1, M2, H1 seeds 123/2026
    for fold in range(5):
        jobs.append({"script": "train_med3d_phase2.py", "exp_name": "M1_1mm_matched_geom", "seed": 42, "fold": fold,
                     "args": {"exp_name": "M1_1mm_matched_geom", "mode": "m1_geom", "fold": fold, "seed": 42, "epochs": 80, "batch_size": 8, "lr": 4e-4}})
        jobs.append({"script": "train_med3d_phase2.py", "exp_name": "M2_1mm_med3d_official_frozen", "seed": 42, "fold": fold,
                     "args": {"exp_name": "M2_1mm_med3d_official_frozen", "mode": "m2_med3d_official_frozen", "fold": fold, "seed": 42, "epochs": 80, "batch_size": 8, "lr": 4e-4}})
    for seed in (123, 2026):
        for fold in range(5):
            jobs.append({"script": "train_3d_cnn.py", "exp_name": "H1_1mm_geom_hybrid", "seed": seed, "fold": fold,
                         "args": {"exp_name": "H1_1mm_geom_hybrid", "res": "1mm", "modality": "geom", "fold": fold, "seed": seed, "epochs": 80, "batch_size": 8, "lr": 3e-4, "hybrid_csv": HYBRID_CSV}})

    # Stage 2 priority: M3 seed 42 + M1/M2/M3 seeds 123 & 2026
    for fold in range(5):
        jobs.append({"script": "train_med3d_phase2.py", "exp_name": "M3_1mm_med3d_rand_frozen", "seed": 42, "fold": fold,
                     "args": {"exp_name": "M3_1mm_med3d_rand_frozen", "mode": "m3_med3d_rand_frozen", "fold": fold, "seed": 42, "epochs": 80, "batch_size": 8, "lr": 4e-4}})
    for seed in (123, 2026):
        for exp, mode in [
            ("M1_1mm_matched_geom", "m1_geom"),
            ("M2_1mm_med3d_official_frozen", "m2_med3d_official_frozen"),
            ("M3_1mm_med3d_rand_frozen", "m3_med3d_rand_frozen"),
        ]:
            for fold in range(5):
                jobs.append({"script": "train_med3d_phase2.py", "exp_name": exp, "seed": seed, "fold": fold,
                             "args": {"exp_name": exp, "mode": mode, "fold": fold, "seed": seed, "epochs": 80, "batch_size": 8, "lr": 4e-4}})

    # Stage 3 targeted extensions: U4 Split-Cal D1, SDM ablation (P0-E), Full outer-train D1 refit (P1-D)
    for fold in range(5):
        jobs.append({"script": "train_phase2_variants.py", "exp_name": "U4_D1_splitcal", "seed": 42, "fold": fold,
                     "args": {"exp_name": "U4_D1_splitcal", "variant": "split_cal", "sdm_mode": "all", "fold": fold, "seed": 42, "epochs": 90, "batch_size": 8, "lr": 4e-4}})
        jobs.append({"script": "train_phase2_variants.py", "exp_name": "D1_masks_only_s42", "seed": 42, "fold": fold,
                     "args": {"exp_name": "D1_masks_only_s42", "variant": "sdm_ablation", "sdm_mode": "none", "fold": fold, "seed": 42, "epochs": 90, "batch_size": 8, "lr": 4e-4}})
        jobs.append({"script": "train_phase2_variants.py", "exp_name": "D1_masks_tvsdm_s42", "seed": 42, "fold": fold,
                     "args": {"exp_name": "D1_masks_tvsdm_s42", "variant": "sdm_ablation", "sdm_mode": "tv_only", "fold": fold, "seed": 42, "epochs": 90, "batch_size": 8, "lr": 4e-4}})
        jobs.append({"script": "train_phase2_variants.py", "exp_name": "D1_refit114_s42", "seed": 42, "fold": fold,
                     "args": {"exp_name": "D1_refit114_s42", "variant": "refit_full", "sdm_mode": "all", "fold": fold, "seed": 42, "fixed_epochs": 60, "batch_size": 8, "lr": 4e-4}})
    return jobs


def main():
    jobs = build_jobs()
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    print(f"Phase 2 Queue starting: {len(jobs)} jobs across 4 R9700 GPUs...", flush=True)

    def worker(gpu_id):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                print(run_job(gpu_id, j), flush=True)
            finally:
                q.task_done()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(worker, g) for g in range(4)]
        for fut in futs:
            fut.result()
    print("ALL PHASE 2 QUEUE JOBS COMPLETED!", flush=True)


if __name__ == "__main__":
    main()
