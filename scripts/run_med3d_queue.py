#!/usr/bin/env python3
"""Run 5-fold Med3D ResNet-10 pretrained 3D MRI backbone comparisons (E1 frozen, E2 fine-tuned)
concurrently across the 4 AMD R9700 GPUs after pre-fetching weights cleanly once.
"""
import concurrent.futures
import json
import os
import queue
import subprocess
import time
import urllib.request

PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    "/home/digilab/Documents/testing/aiim-cochlear-dose-regression",
)
PYTHON = "/home/digilab/miniconda3/envs/ai/bin/python"
TRAIN_MED = os.path.join(PROJECT_ROOT, "scripts", "train_med3d_cnn.py")
MED3D_URL = "https://huggingface.co/TencentMedicalNet/MedicalNet-Resnet10/resolve/main/resnet_10_23dataset.pth"


def main():
    wdir = os.path.join(PROJECT_ROOT, "pretrained")
    os.makedirs(wdir, exist_ok=True)
    wpath = os.path.join(wdir, "resnet_10_23dataset.pth")
    if not os.path.exists(wpath):
        print("Downloading MedicalNet resnet_10_23dataset.pth (57.5 MB)...", flush=True)
        urllib.request.urlretrieve(MED3D_URL, wpath)
        print("Downloaded:", os.path.getsize(wpath), "bytes", flush=True)

    jobs = []
    for exp_name, unfreeze in [("E1_1mm_med3d_frozen", False), ("E2_1mm_med3d_finetune", True)]:
        for fold in range(5):
            jobs.append({"exp_name": exp_name, "fold": fold, "seed": 42, "unfreeze": unfreeze})

    q = queue.Queue()
    for j in jobs:
        q.put(j)

    def worker(gpu_id):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                out_dir = os.path.join(PROJECT_ROOT, "outputs", j["exp_name"], f"seed{j['seed']}_fold{j['fold']}")
                if os.path.exists(os.path.join(out_dir, "metrics.json")):
                    continue
                cmd = [
                    PYTHON, TRAIN_MED, "--gpu", str(gpu_id), "--project_root", PROJECT_ROOT,
                    "--exp_name", j["exp_name"], "--fold", str(j["fold"]), "--seed", str(j["seed"]),
                    "--epochs", "80", "--batch_size", "8", "--lr", ("2e-4" if j["unfreeze"] else "4e-4"),
                ]
                if j["unfreeze"]:
                    cmd.append("--unfreeze")
                p = subprocess.run(cmd, capture_output=True, text=True)
                if p.returncode != 0:
                    raise RuntimeError(f"Med3D failed on GPU {gpu_id}: {j}\n{p.stderr}")
                print(f"[GPU {gpu_id}] {p.stdout.strip().splitlines()[-1]}", flush=True)
            finally:
                q.task_done()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(worker, g) for g in range(4)]
        for fut in futs:
            fut.result()
    print("Med3D experiments finished!", flush=True)


if __name__ == "__main__":
    main()
