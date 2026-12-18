#!/usr/bin/env python3
"""4-GPU asynchronous job scheduler for AIIM Cochlear Mean-Dose 3D CNN experiments
on 4x AMD Radeon AI PRO R9700 (dg-threadripper). Runs Gates A-E first, then saturates
all 4 GPUs concurrently (one job per ROCR_VISIBLE_DEVICES worker).
"""
import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import pandas as pd

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
)
PYTHON = "/home/digilab/miniconda3/envs/ai/bin/python"
TRAIN_PY = os.path.join(PROJECT_ROOT, "scripts", "train_3d_cnn.py")
HYBRID_CSV = os.path.join(PROJECT_ROOT, "data", "audit", "hybrid_enet_base_142.csv")


def run_job(gpu_id, job):
    out_dir = os.path.join(PROJECT_ROOT, "outputs", job["exp_name"], f"seed{job['seed']}_fold{job['fold']}")
    metrics_path = os.path.join(out_dir, "metrics.json")
    preds_path = os.path.join(out_dir, "test_preds.csv")
    if not job.get("force", False) and os.path.exists(metrics_path) and os.path.exists(preds_path):
        with open(metrics_path) as f:
            m = json.load(f)["meta"]
        return f"[GPU {gpu_id} SKIP] {job['exp_name']} s{job['seed']} f{job['fold']} test_mae={m['test_mae_gy']}"

    cmd = [
        PYTHON, TRAIN_PY,
        "--gpu", str(gpu_id),
        "--project_root", PROJECT_ROOT,
        "--exp_name", job["exp_name"],
        "--res", job["res"],
        "--modality", job["modality"],
        "--fold", str(job["fold"]),
        "--seed", str(job["seed"]),
        "--epochs", str(job["epochs"]),
        "--batch_size", str(job["batch_size"]),
        "--lr", str(job["lr"]),
        "--weight_decay", str(job.get("weight_decay", 1e-3)),
        "--dropout", str(job.get("dropout", 0.25)),
        "--gate", job.get("gate", "none"),
    ]
    if job.get("hybrid"):
        cmd.extend(["--hybrid_csv", HYBRID_CSV])

    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Job failed on GPU {gpu_id}: {job}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    last_line = p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "{}"
    return f"[GPU {gpu_id} DONE {time.time()-t0:.1f}s] {last_line}"


def run_gates():
    print("=== Running Mandatory Gates A-E ===", flush=True)
    # Gate A/B: single 16-patient overfit on 1mm and finite forward/backward check on 0.5mm
    jobs_gate_ab = [
        {"exp_name": "_gate_single_1mm", "res": "1mm", "modality": "mri_geom", "fold": 0, "seed": 42, "epochs": 100, "batch_size": 4, "lr": 1e-3, "dropout": 0.0, "weight_decay": 0.0, "gate": "single", "force": True},
        {"exp_name": "_gate_single_05mm", "res": "05mm", "modality": "mri_geom", "fold": 0, "seed": 42, "epochs": 20, "batch_size": 4, "lr": 1e-3, "dropout": 0.0, "weight_decay": 0.0, "gate": "single", "force": True},
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_job, g, j) for g, j in enumerate(jobs_gate_ab)]
        for fut in futs:
            print(fut.result(), flush=True)

    with open(os.path.join(PROJECT_ROOT, "outputs", "_gate_single_1mm", "seed42_fold0", "metrics.json")) as f:
        mae_single = json.load(f)["meta"]["test_mae_gy"]
    assert mae_single < 0.15, f"Gate A/B fail: 1mm 16-pt overfit MAE={mae_single} >= 0.15 Gy!"
    print(f"Gate A/B PASSED: 1mm 16-pt overfit MAE={mae_single:.4f} Gy (< 0.15)", flush=True)

    # Gate C/D/E: 4-GPU simultaneous real-patient dev run (1mm geom, 1mm mri, 0.5mm geom, 0.5mm mri)
    jobs_gate_cde = [
        {"exp_name": "_gate_dev_1mm_geom", "res": "1mm", "modality": "geom", "fold": 0, "seed": 42, "epochs": 25, "batch_size": 8, "lr": 4e-4, "gate": "dev", "force": True},
        {"exp_name": "_gate_dev_1mm_mri", "res": "1mm", "modality": "mri_geom", "fold": 0, "seed": 42, "epochs": 25, "batch_size": 8, "lr": 4e-4, "gate": "dev", "force": True},
        {"exp_name": "_gate_dev_05mm_geom", "res": "05mm", "modality": "geom", "fold": 0, "seed": 42, "epochs": 20, "batch_size": 4, "lr": 3e-4, "gate": "dev", "force": True},
        {"exp_name": "_gate_dev_05mm_mri", "res": "05mm", "modality": "mri_geom", "fold": 0, "seed": 42, "epochs": 20, "batch_size": 4, "lr": 3e-4, "gate": "dev", "force": True},
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_job, g, j) for g, j in enumerate(jobs_gate_cde)]
        for fut in futs:
            print(fut.result(), flush=True)
    print("Gates C/D/E PASSED: all 4 GPUs concurrently trained and saved parity-checked dev runs!", flush=True)


def build_queue(include_multiseed=True):
    q = []
    # Core 5-fold ablations (seed 42)
    core_specs = [
        ("D1_1mm_geom", "1mm", "geom", 8, 90, 4e-4, False),
        ("D2_1mm_mri_geom", "1mm", "mri_geom", 8, 90, 4e-4, False),
        ("D5_1mm_t2_geom", "1mm", "t2_geom", 8, 90, 4e-4, False),
        ("D6_1mm_t1_geom", "1mm", "t1_geom", 8, 90, 4e-4, False),
        ("H1_1mm_geom_hybrid", "1mm", "geom", 8, 80, 3e-4, True),
        ("H2_1mm_mri_hybrid", "1mm", "mri_geom", 8, 80, 3e-4, True),
        ("D3_05mm_geom", "05mm", "geom", 4, 70, 3e-4, False),
        ("D4_05mm_mri_geom", "05mm", "mri_geom", 4, 70, 3e-4, False),
        ("H3_05mm_mri_hybrid", "05mm", "mri_geom", 4, 70, 2.5e-4, True),
    ]
    for name, res, mod, bs, ep, lr, hyb in core_specs:
        for fold in range(5):
            q.append({"exp_name": name, "res": res, "modality": mod, "fold": fold, "seed": 42, "epochs": ep, "batch_size": bs, "lr": lr, "hybrid": hyb})

    if include_multiseed:
        seed_specs = [
            ("D1_1mm_geom", "1mm", "geom", 8, 90, 4e-4, False),
            ("D2_1mm_mri_geom", "1mm", "mri_geom", 8, 90, 4e-4, False),
            ("H2_1mm_mri_hybrid", "1mm", "mri_geom", 8, 80, 3e-4, True),
            ("D3_05mm_geom", "05mm", "geom", 4, 70, 3e-4, False),
            ("D4_05mm_mri_geom", "05mm", "mri_geom", 4, 70, 3e-4, False),
        ]
        for seed in (123, 2026):
            for name, res, mod, bs, ep, lr, hyb in seed_specs:
                for fold in range(5):
                    q.append({"exp_name": name, "res": res, "modality": mod, "fold": fold, "seed": seed, "epochs": ep, "batch_size": bs, "lr": lr, "hybrid": hyb})
    return q


def run_queue(jobs):
    import queue
    job_q = queue.Queue()
    for j in jobs:
        job_q.put(j)
    print(f"Launching 4-GPU queue with {len(jobs)} jobs...", flush=True)

    def worker(gpu_id):
        logs = []
        while True:
            try:
                j = job_q.get_nowait()
            except queue.Empty:
                return logs
            try:
                msg = run_job(gpu_id, j)
                print(msg, flush=True)
                logs.append(msg)
            finally:
                job_q.task_done()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(worker, g) for g in range(4)]
        for fut in futs:
            fut.result()
    print("ALL QUEUE JOBS FINISHED!", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip_gates", action="store_true")
    p.add_argument("--no_multiseed", action="store_true")
    args = p.parse_args()
    if not args.skip_gates:
        run_gates()
    jobs = build_queue(include_multiseed=not args.no_multiseed)
    run_queue(jobs)


if __name__ == "__main__":
    main()
