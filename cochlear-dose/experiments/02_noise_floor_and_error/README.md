# 02 Q1 noise floor and Q3 where the error is

**Questions.** Q1: how low can the error of a geometry model go? Q3: which patients does the baseline (Elastic Net, normalized, 19 geo) get wrong?

**Log.** `docs/research_log/2026-12-19.md`, 16:21.

**Method.**
- Rebuild the per-patient predictions of Jordhie's geometry baselines with his own training code (`run_core_ladder_on_df`, same frozen 5 folds). Check: all 11 models match his reported numbers (Elastic Net, normalized = 0.6263 Gy).
- Q1a: label precision from the T1 vs T2 cochlea outline. Q1b: "geometry twins", pairs of patients with nearly the same geometry, extrapolated to identical geometry.
- Q3: error by subgroup (distance to cochlea, above or below 4 Gy, Rx, scan type, tumour size), plus the 15 worst patients.

**Result.**
- Labels are precise to about 0.07 Gy (0.10 near the cochlea).
- Patients with almost the same geometry still differ by about 0.5 Gy; extrapolated floor 0.32 to 0.41 Gy (95% interval 0.05 to 0.85).
- Near patients (tumour within 1.83 mm of the cochlea) are 30% of the cohort but 49% of the error (MAE 1.00 vs 0.40 Gy for far tumours).
- Plans above 4 Gy are predicted about 1 Gy too low; only 12 of 26 caught.

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`.

```bash
sbatch experiments/02_noise_floor_and_error/q1_q3_check.slurm
python experiments/02_noise_floor_and_error/q1_q3_figures.py --res experiments/02_noise_floor_and_error/results
```

**Outputs (`results/`).** `v2_oof_core_ladder_142.csv` (baseline predictions per patient, used by later experiments), `q1a_label_noise.csv`, `q1b_twin_bins.csv`, `q3_subgroups.csv`, `q3_worst15_G2b_v2.csv`, `summary.json`, `figures/`, SLURM logs 83 to 85 (85 is the final run).

**Checked during the cleanup.** Rerunning on a laptop gives the saved numbers to within 0.000001 Gy.
