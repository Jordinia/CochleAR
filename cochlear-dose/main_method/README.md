# Main method: GCAG, with PointNet and PointNet++ as related models

This folder trains the models that answer the main research question, plus their ablations.
The model definitions live in `cochlear_dose/models/`; the scripts here hold data loading, training loops and analysis.

Run everything from the `cochlear-dose/` folder. SLURM launchers read `PROJECT` (default: the folder you submit from), `ENV_PATH` (Python env with PyTorch) and `REPO` (default: the folder above `cochlear-dose/`, which is Jordhie's repo).

## The models and the numbers a rerun must reproduce

Mean absolute error (MAE) of the cochlear mean dose, out of fold, 142 patients, average of 5 seeds.
"19 geo" = the 19 geometry features (`F_GEOM` in `cochlear_dose/baselines.py`); every model also gets Rx (prescription dose).

| Role | Model | Code name in files | Job | Results folder | MAE (Gy) |
|---|---|---|---|---|---|
| Main | GCAG: points + 19 geo | `GCAG_L0_FGEOM`, `gcag_rerun` | 94 (rerun in 105 to 108) | `results/gcag_l0_job94` | 0.5723 |
| GCAG ablation | without geometric bias | `gcag_no_edge_bias` | 108 | `results/gcag_ablation_job108` | 0.602 |
| GCAG ablation | distance-only edges | `gcag_distance_only` | 108 | `results/gcag_ablation_job108` | 0.587 |
| GCAG ablation | without 19 geo (points + Rx) | `gcag_no_geo`, `GCAG_L0_Rx` | 108, 94 | `results/gcag_ablation_job108` | 0.696 |
| Related model | PointNet: points + 19 geo | `B_Points_Rx_FGEOM`, `B_rerun` | 92, 93 | `results/pointnet_l0_job92` | 0.57277 |
| PointNet ablation | points only | `A_Points_Rx` | 92 | `results/pointnet_l0_job92` | 0.706 |
| PointNet ablation | 19 geo only, no points | `C0_HeadOnly` | 93 | `results/pointnet_ablation_job93` | 0.67046 |
| Related model | PointNet++: points + 19 geo | `pointnet2` | 121 (120 = quick test) | `results/pointnet2` | 0.596 (not bit-exact on rerun, see below) |

Earlier reruns of PointNet (job 93) and GCAG (jobs 105 to 108) matched these numbers exactly, so an exact match is the pass test after any change.
Baselines for comparison (same folds): Gaussian process (19 geo) 0.624, Elastic Net, normalized (19 geo) 0.626, median guess 0.758; their predictions are in `results/pointnet_ablation_job93/ablation_oof_predictions.csv`.

What the ablations show (research log 2026-12-20, 01:22 and 23:35):
- Without the 19 geo, both networks lose about 0.12 to 0.13 Gy overall and over 0.5 Gy on high-dose plans.
- Without the surface points, both lose about 0.10 Gy overall, mostly on Near patients.
- GCAG's geometric attention bias helps (+0.030 Gy without it, 95% CI +0.010 to +0.051); the direction terms do not clearly matter.
- PointNet++ is no better than PointNet (+0.023, CI -0.006 to +0.054) and worse on high-dose plans.

## Pipeline (run in this order)

| Step | Command | Makes | Needs |
|---|---|---|---|
| 1 | `ENV_PATH=$PWD/env-pointnet sbatch main_method/pointnet_l0_check.slurm` (its default env has no PyTorch) | point clouds `point_clouds_142.npz` (from `dataset/`), PointNet points only and points + 19 geo | `dataset/`, Jordhie's repo |
| 2 | `sbatch main_method/pointnet_ablation_check.slurm` | PointNet rerun, 19 geo only, baseline predictions | step 1 |
| 3 | `sbatch main_method/gcag_l0_check.slurm` | GCAG points + 19 geo and points only, attention maps | step 1 |
| 4 | `sbatch main_method/gcag_inputs_check.slurm` | `gcag_inputs_142.npz` (dose and MRI readings at the points; read by step 5 for every arm) | step 1, `dataset/` |
| 5 | `ARMS=gcag_rerun,gcag_no_edge_bias,gcag_distance_only,gcag_no_geo OUT=$PWD/main_method/results/gcag_ablation_job108 sbatch main_method/gcag_v2_check.slurm` | GCAG ablation | steps 1, 2, 4 |
| 6 | `sbatch main_method/pointnet2_check.slurm` | PointNet++ | steps 1, 2 and the GCAG predictions of step 5 or job 105 |
| 7 | `python main_method/error_ablation_figures.py` | the two ablation figures in `results/gcag_ablation_job108/` | steps 1, 2, 5 |

Notes:
- Each launcher runs a self-test first and prints the git commit of Jordhie's repo.
- `gcag_v2_check.slurm` runs every arm x fold as its own process on one GPU; `USE_MPS=1` lets them share the GPU at the same time. Job 105 (3 arms) took 41 seconds of GPU time with MPS.
- Quick test of any launcher: `EXTRA_ARGS="--max-epochs 2 --seeds 1 --limit 40"` (no analysis is run).
- Rerunning writes into the `results/` folder named above. Use `git diff` to compare with the committed results, or pass `OUT=` to write elsewhere.
- Large arrays (`*.npz`) are not in git. Steps 1 and 4 regenerate them from `dataset/`; the originals are on the server.

## Evaluation protocol (same for every model)

- Frozen 5-fold split from Jordhie's `datasets/patient_feature_inventory_142.csv`; label `co_dmean_gy` from `datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`.
- 5 seeds per fold, each fold x seed with its own fixed seed; the reported prediction is the 5-seed average.
- Comparisons: paired bootstrap over patients (10,000 draws), overall, Near (tumour within 1.83 mm of the cochlea, 43 patients) and high dose (above 4 Gy, 26 patients).
- The decision rule for each run is written in the script's docstring before the run.
- Shuffled-label controls check for leakage (PointNet job 92, GCAG job 105).

## Things to know before changing code

- PointNet++ is not bit-exact on the GPU (likely `torch.gather`; not verified): its predictions changed in each of two full reruns. The first gave an ensemble MAE of 0.5952 Gy instead of 0.5959 Gy. Every other model in this folder reproduces exactly. See `verification/README.md`.

- Do not install scikit-image. Surfaces are built by `cochlear_dose/geometry.py` `extract_surface(backend="auto")`, which uses marching cubes when scikit-image is installed and the "flux_faces" method otherwise. Every server run used flux_faces (job 92 log: `backends: {'flux_faces': 142}`); with scikit-image the point clouds, and so every result, change.

- `pointnet2_check.py` reuses PointNet's training loop by replacing `make_pointnet_class` inside `pointnet_l0_check` at runtime (`p0.make_pointnet_class = make_pointnet2_class`). That only works because `train_one_fold_seed` stays in `pointnet_l0_check.py`. Do not move that function into the package, or PointNet++ will silently train PointNet.
- `cochlear_dose/models/gcag_variants.py` (`make_v2_class`) is GCAG with switches; with all switches off it is the same network as `cochlear_dose/models/gcag.py` (`make_gcag_class`), which is why the rerun arm reproduces job 94 exactly.
- `gcag_v2_check.py` also holds the "improved" and MRI arms; their results are in `experiments/08_gcag_improved_mri`. The PointNet + MRI arm (`pointnet_ablation_check.py --run-c2`) is in `experiments/05_mri_pointnet`.
