# 05 Does MRI add anything beyond the masks? (PointNet + T2)

**Question.** Prof. Lin's question: does MRI intensity add predictive value beyond the anatomical masks?

**Log.** `docs/research_log/2026-12-20.md`, 02:32, 03:04 and 03:07 (job 96; job 95 crashed on a missing import, fixed before 96).

**Method.** "PointNet: points + 19 geo + T2 MRI": the main-method PointNet plus T2 intensity at each surface point (1 mm inside and outside, scaled in a 40 mm cube at the cochlea) and a TSE flag, behind a gate that starts at zero (so it starts as plain PointNet). Same folds and seeds.

**Result.** MRI adds nothing. (To reproduce it exactly, run with 8 CPU threads, `ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=8`: the N4 bias correction depends on the thread count. With 16 threads the MRI arm gives 0.579 Gy instead of 0.588, still no better than PointNet. See `verification/README.md`.)
- 0.588 Gy vs PointNet 0.573: +0.016 (95% CI -0.008 to +0.041); Near +0.041 (-0.019 to +0.112).
- The model kept the MRI gate shut: tanh(alpha) = -0.004 +/- 0.030.
- T2 usable for 141 of 142 (VS-SEG-133 has none); T1 unusable for 8, so T2 only.

**Code.** This experiment has no script of its own: it is the `--run-c2` option of `main_method/pointnet_ablation_check.py`.

```bash
EXTRA_ARGS="--run-c2 --data $PWD/dataset --out $PWD/experiments/05_mri_pointnet/results" sbatch main_method/pointnet_ablation_check.slurm
```

**Outputs (`results/`).** Predictions, comparisons, `mri_series_used.csv`, SLURM log 96. `mri_point_channels_142.npz` (the sampled MRI values) is on the server only.
