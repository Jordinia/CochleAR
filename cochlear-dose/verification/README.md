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
- Results: `verification/runs/REPORT.md` (PASS / FAIL per file), `report_files.csv`, `report_columns.csv` (every prediction column with its MAE on both sides). Then open `verify_results.ipynb` and run all cells to see them in tables.
- The comparison is exact by default. Reruns on the same server and environment have matched exactly before (see the notebook). On another machine, last-digit float differences are normal (up to 0.0000007 Gy seen for the Q1/Q3 baselines on a laptop); check them with `EXTRA_ARGS="--tol 1e-6"`.
- `verification/runs/` is not committed (`.gitignore`).
