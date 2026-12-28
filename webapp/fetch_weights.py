"""Download ONLY the 75 needed .pt checkpoints (GCAG, PointNet, 3D U-Net) from GitHub commit 5387bb2.

Writes directly into gitignored webapp/artifacts/weights/{gcag,pointnet,unet_dense}/ so
304 MB of checkpoints are never fetched into .git.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_SLUG = "Jordinia/GammaKnife_Cochlear_Dose"
COMMIT_SHA = "5387bb2ac9750de28ccaed31cbf0dfff14114a5d"
WEIGHTS_ROOT = Path(__file__).resolve().parent / "artifacts" / "weights"

TARGETS: list[tuple[str, str, str]] = [
    ("gcag", "cochlear-dose/verification/runs/job94_gcag/weights/gcag_f", ".pt"),
    ("pointnet", "cochlear-dose/verification/runs/job92_pointnet/weights/pointnet_f", ".pt"),
    ("unet_dense", "cochlear-dose/verification/runs/job101_q5_unet/weights/unet_dense_f", ".pt"),
]


def _download_blob(item: tuple[str, str, int, Path]) -> tuple[str, int]:
    kind, sha, expected_size, dest = item
    if dest.is_file() and dest.stat().st_size == expected_size:
        return kind, expected_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["gh", "api", "-H", "Accept: application/vnd.github.raw", f"repos/{REPO_SLUG}/git/blobs/{sha}"],
        check=True,
        capture_output=True,
    )
    if len(proc.stdout) != expected_size:
        raise RuntimeError(f"Size mismatch for {dest.name}: got {len(proc.stdout)}, expected {expected_size}")
    tmp = dest.with_suffix(".pt.tmp")
    tmp.write_bytes(proc.stdout)
    tmp.replace(dest)
    return kind, expected_size


def main() -> None:
    t0 = time.perf_counter()
    tree_raw = subprocess.check_output(
        ["gh", "api", f"repos/{REPO_SLUG}/git/trees/{COMMIT_SHA}?recursive=1"],
        text=True,
    )
    tree = json.loads(tree_raw)["tree"]

    jobs: list[tuple[str, str, int, Path]] = []
    for entry in tree:
        if entry.get("type") != "blob":
            continue
        p = entry["path"]
        for kind, prefix, suffix in TARGETS:
            if p.startswith(prefix) and p.endswith(suffix):
                fname = Path(p).name
                jobs.append((kind, entry["sha"], int(entry["size"]), WEIGHTS_ROOT / kind / fname))
                break

    counts: dict[str, int] = {}
    for kind, _, _, _ in jobs:
        counts[kind] = counts.get(kind, 0) + 1
    print(f"Found {len(jobs)} checkpoints in {COMMIT_SHA[:7]}: {counts}")
    assert counts == {"gcag": 25, "pointnet": 25, "unet_dense": 25}, f"Unexpected counts: {counts}"

    total_bytes = 0
    done_by_kind: dict[str, int] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_download_blob, j) for j in jobs]
        for fut in as_completed(futs):
            kind, sz = fut.result()
            total_bytes += sz
            done_by_kind[kind] = done_by_kind.get(kind, 0) + 1

    elapsed = time.perf_counter() - t0
    print(f"Downloaded/verified {len(jobs)} files ({total_bytes / 1e6:.1f} MB) in {elapsed:.1f}s -> {WEIGHTS_ROOT}")
    print(f"Counts: {done_by_kind}")


if __name__ == "__main__":
    main()
