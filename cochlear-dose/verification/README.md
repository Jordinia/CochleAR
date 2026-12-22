# verification/

Checks that the tidied code reproduces every committed result.

| File | What it does | Where to run |
|---|---|---|
| `verify_results.ipynb` | Recomputes every reported MAE from the committed predictions; shows that repeated GPU training was bit-exact (all 5 seeds); shows the server report once it exists. | anywhere (needs numpy and pandas) |
| `reproduce_all.py` | Reruns every job from the raw dataset, in dependency order, into `verification/runs/`, then compares every value with the committed results: all CSV numbers (each seed `s0` to `s4`, the ensembles, baselines, features), all JSON values, all analysis texts. Prints PASS or FAIL per file and exits 1 if anything fails. | the server (GPU + `dataset/`) |
| `reproduce_all.slurm` | SLURM launcher for `reproduce_all.py`. | the server |

## On the server

```bash
git pull
cd <this folder>                     # the one with HANDOFF.md
mkdir -p logs                        # SLURM writes its log there
sbatch verification/reproduce_all.slurm
```

- It expects the DICOM data in `dataset/` (or `DATA=/path/to/dataset`) and the PyTorch env in `env-pointnet/` (or `ENV_PATH=...`). It stops if scikit-image is installed (see `HANDOFF.md`).
- Each step writes to `verification/runs/<step>/` with its own `run.log`. Later steps use the files that earlier reruns produced (point clouds, inputs, predictions), so the whole chain is reproduced.
- Finished steps are skipped when you resubmit; `EXTRA_ARGS="--rerun"` redoes them. `python verification/reproduce_all.py --list` shows the steps; `--dry-run` prints the commands.
- Results: `verification/runs/REPORT.md` (one line per file), `report_files.csv`, `report_columns.csv` (every prediction column with its MAE on both sides). Then open `verify_results.ipynb` and run all cells to see them in tables.
- Each file gets one of: **PASS** (identical to the last digit), **PASS (float noise)** (differs by less than 1e-9, for files first made on a laptop), **KNOWN DIFF** (PointNet++, within limits, see below) or **FAIL**. Only FAIL makes the script exit with an error.

## Known differences

Two full server reruns on 2026-12-22 gave the same picture: 88 of 98 files identical, 2 within float noise, 8 different (3 from PointNet++, 5 from the PointNet + MRI arm).

- **PointNet++ is not bit-exact on the GPU.** It changed in both reruns, by different amounts (largest change for one patient 1.2 Gy, then 3.2 Gy). First rerun: ensemble MAE 0.5952 Gy against 0.5959 committed. Likely cause (not verified): `torch.gather` in GPU training. The checker calls this KNOWN DIFF only if no other column changed and the ensemble MAE stays within 0.02 Gy (`KNOWN_NONEXACT` in `reproduce_all.py`); otherwise it is FAIL.
- **PointNet + T2 MRI (job 96) depends on the CPU thread count.** The MRI bias correction (N4) gives slightly different values for 8 and 16 threads (about 1e-6), and always the same values for the same thread count. Job 96 ran with 8 CPUs, the reruns with 16: ensemble MAE 0.5792 Gy instead of 0.5884, while plain PointNet and the 19-geo-only network in the same run stayed exact. `reproduce_all.py` now pins the original thread counts (8 for job 96, 16 for job 103), so this step should pass; not verified on the server yet. It is not on the known list, so a remaining difference shows as FAIL.

Neither changes a conclusion: PointNet++ is no better than PointNet (0.573 Gy), and MRI adds nothing.
