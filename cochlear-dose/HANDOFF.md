# Handoff: cochlear dose prediction for Gamma Knife (AIIM Group 4)

This document is for a teammate who wants to rerun or extend the work without asking Bobby.
Start here, then read `main_method/README.md`.

## 1. What the project answers

Research question: how accurately can the mean cochlear dose be predicted from the patient's anatomy, and does MRI intensity add predictive value beyond geometry from the anatomical masks?

| | Answer |
|---|---|
| How accurately? | About 0.57 Gy mean absolute error (GCAG 0.572, PointNet 0.573, both on surface points + 19 geometry features). Gaussian process baseline 0.624, median guess 0.758. Our floor estimate is about 0.5 Gy. |
| Where is the error? | Half of it in Near patients (tumour within 1.83 mm of the cochlea). Every model guesses high-dose plans about 1.1 Gy too low. The remaining error is shared by all models and looks like planner choices that the anatomy cannot show. |
| Does MRI add value? | No. Tested in PointNet (`experiments/05`), GCAG (`experiments/08`) and as targeted features (`experiments/03`, `14`). The dose engine (TMR10) treats tissue as water. |
| Use before planning (pre-planning) | CochleAR reads the outlines and prescription and gives the cochlear dose plans usually reach for this anatomy, with a per-patient 80% upper range. If the range is above 4 Gy, the planner gets a heads-up that the 4 Gy objective is at risk: this caught 18 to 22 of the 26 plans above 4 Gy while warning 26 to 35% of patients. A 90% range cleared up to 43 patients as clearly below 4 Gy without a miss (full-map U-Net). The expected dose is not a target: high-dose plans are predicted about 1.1 Gy too low. |
| Use after planning (post-planning plan check) | The same range is compared with the finished plan's cochlear dose; plans above it are flagged for review. This flags about 1 in 5 plans (26 to 30 of 142), including 17 to 19 of the 26 above 4 Gy and 8 to 11 that already meet 4 Gy. It caught 46% of deliberately worsened plans still under 4 Gy, which a 4 Gy rule cannot see, at the same alarm rate (27 vs 26). A flag means "unusual for this anatomy", not "bad plan". This is the use our results support best. |
| Where to read more | `reports/CochleAR_report.pdf`, section 8 "Two ways to use CochleAR: before and after planning"; scripts and numbers in `experiments/10_clinical`. |

The full write-up is `reports/CochleAR_report.tex` (PDF next to it). The day-by-day research log is `docs/research_log/`.

## 2. Repo map

All paths are relative to `cochlear-dose/`; `..` is the rest of Jordhie's repo.

| Path | What |
|---|---|
| `main_method/` | GCAG (main model), PointNet and PointNet++ (related models), their ablations. Start with its README. |
| `experiments/NN_name/` | One folder per experiment: code, `README.md` (question, method, result, how to run), `results/`. |
| `cochlear_dose/` | Shared code: DICOM reading, masks and surfaces, baselines, bootstrap, MRI reading, model definitions. Moved unchanged from the original scripts. |
| `..` (the repo around `cochlear-dose/`) | Jordhie's code and tables: geometry features, folds, labels, baseline code. Our scripts read `../datasets/`, `../scripts/` and `../src/`. |
| `dataset/` | The VS-SEG DICOM data. Not in git; see `dataset/README.md`. |
| `reports/` | Final report (LaTeX + PDF), figure scripts, research notes. |
| `docs/research_log/` | Research log, 2026-12-18 to 2026-12-21. Paths there are the old ones; see section 7. |
| `environment/` | Python requirements. |

## 3. Setup

1. Clone Jordhie's repo (private, you need access) and `cd cochlear-dose`:
   ```bash
   git clone https://github.com/Jordinia/GammaKnife_Cochlear_Dose.git && cd GammaKnife_Cochlear_Dose/cochlear-dose
   ```
   Our experiments ran on Jordhie's commit `e45ea5f`. Up to `b90a8f1` (the commit `cochlear-dose/` was added on top of) none of the 9 files our code reads changed, so the results are identical. If those files change later, the numbers can change; check with
   `git diff e45ea5f HEAD --stat -- datasets/geometry_features_v2_coherent_edt_ibsi_142.csv datasets/patient_feature_inventory_142.csv evaluation/geometry-audit-v2-coherent-comparison.csv evaluation/geometry-audit-v2-dose-validation-142.csv scripts/reproduce_geometry_baselines.py scripts/run_geometry_literature_extensions.py scripts/train_3d_cnn.py scripts/train_phase2_variants.py src/rasterize.py`
2. Put the dataset in `cochlear-dose/dataset/` (see `dataset/README.md`).
3. Make a Python 3.11 environment from `environment/requirements.txt` (it mirrors the server env `env-pointnet`: torch 2.16.0 with CUDA 13.2, scikit-learn 1.9.1, SimpleITK 2.6.0). Do not install scikit-image (see section 7). The exact server package lists are in `environment/server/`. On the server, `env-q1q3` (no torch, no SimpleITK) ran the CPU-only jobs and `env-pointnet` everything with PyTorch. The launchers look for them inside `cochlear-dose/`; pass `ENV_PATH=/path/to/env` otherwise (`main_method/pointnet_l0_check.slurm` defaults to `env-q1q3`, so give it `ENV_PATH=$PWD/env-pointnet`).
4. Submit SLURM jobs from `cochlear-dose/` (`sbatch main_method/...slurm`). Uncomment the partition, account and GPU lines in the `.slurm` file if your cluster needs them.

## 4. Reproduce the main results

Follow the pipeline table in `main_method/README.md` (7 steps). Each model must reproduce its MAE exactly (for example PointNet 0.57277 Gy, GCAG 0.5723 Gy).

The CPU-only analyses (`experiments/09` to `13`, most of `10_clinical`) need no GPU and no training: they read the saved predictions in `results/` folders. Some also read the dose cubes from `experiments/06` (`q5_cubes_142.npz`), which are not in git.

## 5. Experiment index

| Folder | Question | Verdict | Log |
|---|---|---|---|
| `00_dataset_inspection` | What is in the download? | inventory (`series.csv`) | n/a |
| `01_cochlea_sparing` | Do planners spare the cochlea? | No; tumour shape explains the lower dose | report |
| `02_noise_floor_and_error` | Q1 floor, Q3 where the error is | floor about 0.5 Gy; Near holds half the error | 12-19 |
| `03_aperture_fluid` | Fluid at the cochlear aperture | null (4 ways) | 12-19 |
| `04_surface_shape_features` | Hand-made shape features | null | 12-20 |
| `main_method` (PointNet) | Learned surface shape | 0.573 Gy, beats baselines (5-seed average) | 12-20 |
| `main_method` (GCAG) | Cross-attention graph | 0.572 Gy, ties PointNet | 12-20 |
| `05_mri_pointnet` | MRI beyond the masks (PointNet) | null, gate stayed shut | 12-20 |
| `06_q5_dose_map_feasibility` | Dose map as a target | usable with T1 outlines | 12-20 |
| `07_q5_dense_unet` | Learn from the full dose map | ties on the number, gives a dose map | 12-20 |
| `08_gcag_improved_mri` | GCAG improvements, GCAG + MRI | worse; MRI null | 12-20 |
| `main_method` (GCAG ablation) | What GCAG relies on | 19 geo and distance bias matter | 12-20 |
| `09_error_sources` | Where the error comes from | shared by all models, planner choices | 12-20 |
| `10_clinical` | Rule-out, 4 Gy warning, plan check | plan check works (46% vs 0) | 12-20, 12-21 |
| `11_near_cochlea_floor` | Anything left to win near the cochlea? | no | 12-21 |
| `12_q2_power` | Smallest detectable gain | 0.06 Gy overall, 0.16 to 0.20 in small groups | 12-21 |
| `13_recalibration` | Bump predictions up? | no, worse | 12-21 |
| `14_fundus_proxy` | Fluid cap at the canal end | fail | 12-21 |
| `15_label_json` | Cleaner label from original outlines | slightly cleaner, no change; keep official | 12-21 |
| `main_method` (PointNet++) | Newer point network | no better | 12-21 |

## 6. Conventions

- Model names: the log, report and READMEs use descriptive names; files and columns keep old codes.

  | Name | Code in files |
  |---|---|
  | GCAG: points + 19 geo | `GCAG_L0_FGEOM`, `gcag_rerun` |
  | GCAG: points only | `GCAG_L0_Rx`, `gcag_no_geo` |
  | PointNet: points + 19 geo | `B`, `B_Points_Rx_FGEOM`, `B_rerun` |
  | PointNet: points only | `A`, `A_Points_Rx` |
  | Network: 19 geo only, no points | `C0`, `C0_HeadOnly` |
  | PointNet: points + 19 geo + T2 MRI | `C2`, `C2_Points_MRI` |
  | PointNet++: points + 19 geo | `pointnet2` |
  | Gaussian process (19 geo) | `G3` |
  | Elastic Net, normalized (19 geo) | `G2b` |
  | Elastic Net (19 geo) | `G2` |
  | Median guess | `B0` |

- Data version: everything uses Jordhie's corrected ("v2") geometry feature table.
- Near = minimum tumour-cochlea distance below 1.83 mm (43 patients). High dose = label above 4 Gy (26 patients).
- Label = mean dose in the cochlea outline copied to the T1 scan (`co_dmean_gy`).
- A rule (what counts as a win) is written in each script's docstring before its run. Read it before changing the analysis.

## 7. Known issues and gotchas

- VS-SEG-037's dose file is broken (no point doses). VS-SEG-133 has no T2 scan. T1 is usable for 134 patients.
- T2 scans are CISS for 124 patients and TSE for 18; TSE shows much more "fluid" (scanner effect).
- scikit-learn 1.9.1 was used for every baseline; other versions may change the Elastic Net and Gaussian process numbers.
- Do not install scikit-image: `extract_surface(backend="auto")` then switches from the "flux_faces" surface method (used by every server run) to marching cubes, which changes the point clouds and all model results.
- Reruns on a different machine can differ in the 7th decimal (checked: at most 0.0000007 Gy for experiment 02).
- PointNet++ is not bit-exact on the GPU. Two full server reruns (2026-12-22) each gave different predictions from the committed ones and from each other (largest change for one patient: 1.2 Gy, then 3.2 Gy). In the first rerun the 5-seed ensemble MAE was 0.5952 Gy against 0.5959 committed, so the conclusion holds: no better than PointNet (0.573 Gy). Likely cause (not verified): `torch.gather` in GPU training. `verification/reproduce_all.py` reports it as KNOWN DIFF as long as only that model changes and its ensemble MAE stays within 0.02 Gy.
- The MRI bias correction (N4 in SimpleITK) depends on the number of CPU threads: the same thread count always gives the same values, but 8 and 16 threads differ by about 1e-6 (checked on a synthetic image). That is enough to change a trained model. Job 96 (PointNet + T2 MRI) ran with 8 CPUs; both reruns used 16 and gave the same largest differences from the committed files, with an ensemble MAE of 0.5792 Gy instead of 0.5884. MRI adds nothing either way. `reproduce_all.py` now pins 8 threads for job 96 and 16 for job 103; that this makes job 96 match exactly is not verified on the server yet.
- Large arrays are not in git (`*.npz`, DICOM). Where they live on the server: point clouds (job 92), MRI point values (job 96), dose cubes (jobs 98, 99), U-Net maps (job 101), GCAG inputs (job 103), per-fold model parts (jobs 105 to 108, PointNet++), fundus QA slices.
- Old to new paths (the research log and old run logs use the old ones):

  | Old (`server_checks/...`) | New |
  |---|---|
  | `pointnet/pointnet_l0` | `main_method/results/pointnet_l0_job92` |
  | `pointnet_ablation/pointnet_ablation_check` | `main_method/results/pointnet_ablation_job93` |
  | `gcag_l0` | `main_method/results/gcag_l0_job94` |
  | `gcag_inputs` | `main_method/results/gcag_inputs_job103` |
  | `gcag_v2_inside` | `main_method/results/gcag_ablation_job108` |
  | `pointnet2` | `main_method/results/pointnet2` |
  | `q1_q3`, `logs/q1-q3-*` | `experiments/02_noise_floor_and_error/results` |
  | `aperture`, `logs/aperture-*` | `experiments/03_aperture_fluid/results` |
  | `surface_shape` | `experiments/04_surface_shape_features/results` |
  | `pointnet_ablation_mri` | `experiments/05_mri_pointnet/results` |
  | `q5_feasibility`, `q5_feasibility_t1` | `experiments/06_q5_dose_map_feasibility/results/t2_outlines_job98`, `.../t1_outlines_job99` |
  | `q5_dense_unet` | `experiments/07_q5_dense_unet/results` |
  | `gcag_v2`, `gcag_v2_ablation` | `experiments/08_gcag_improved_mri/results/job105`, `.../jobs106_107` |
  | `clinical_flag` | `experiments/10_clinical` |
  | `fundus_proxy` | `experiments/14_fundus_proxy/results` |
  | `label_json` | `experiments/15_label_json/results` |
  | `GammaKnife_Cochlear_Dose` (next to `server_checks/`) | `..` (the repo around `cochlear-dose/`) |

## 8. How the move from `server_checks/` was checked

- Every definition moved into `cochlear_dose/` is a character-for-character copy of the original, and each script imports it back, so every script keeps all of its old names.
- Old and new code compile to the same bytecode; the only difference is the line number Python stores for each class.
- No undefined names in any file.
- All 18 CPU-only outputs (`experiments/02`, `03`, `09` to `13`, every script in `10_clinical`) were rerun from the new layout and match the saved results byte for byte (02 to within 0.0000007 Gy).
- To check everything on the server, including all GPU jobs and every seed: `sbatch verification/reproduce_all.slurm` (see `verification/README.md`). `verification/verify_results.ipynb` recomputes every reported MAE from the committed predictions and shows that repeated GPU training was bit-exact.
- Server rerun of everything after the move (2026-12-22, twice, 98 files compared): 88 identical to the last digit, 2 within float noise (files first made on a laptop), 8 different: 3 from PointNet++ and 5 from the PointNet + MRI arm, both explained in section 7. The main method (GCAG, its ablation, PointNet) and every other experiment reproduced exactly both times.

## 9. Who to ask

- Bobby: everything in this repo.
- Jordhie: the geometry features, folds and baseline code (the rest of this repo).
- Lichun: the first-guess physics dose and tissue maps (separate work, not in this repo).
