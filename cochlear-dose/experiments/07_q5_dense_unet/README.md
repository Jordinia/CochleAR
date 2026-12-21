# 07 Q5: learning from the full dose map (3D U-Net)

**Question.** Does a model that learns from the whole dose map predict the cochlear dose better than one that learns only the cochlea's average?

**Log.** `docs/research_log/2026-12-20.md`, 19:40 and 20:01 (job 101).

**Method.** One 3D U-Net trained two ways: "U-Net, full dose map" (error at every voxel of the box plus the cochlea average) and "U-Net, cochlea average only". Both start from the blur guess. Rule fixed before the run: the full-map version must beat the Gaussian process and its twin, overall or on Near.

**Result.**
- Rule not met: 0.599 Gy vs 0.602 (twin) and 0.624 (Gaussian process), all within chance.
- It does give a usable dose map: near the cochlea it is off by 0.8 Gy vs 1.4 for the twin and 2.8 for the blur guess.
- High-dose plans: 0.24 Gy better than the twin (secondary, not in the rule).
- Clinical: AUC 0.871 for above 4 Gy; clears 43 patients as "clearly under 4 Gy" with no misses.

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`.

```bash
sbatch experiments/07_q5_dense_unet/q5_dense_unet_parallel.slurm   # parallel launcher used for job 101
python experiments/07_q5_dense_unet/q5_dose_map_figure.py            # results/q5_dose_map_examples.png
```

Needs `06`'s T1 cubes and the job 93 predictions.

**Outputs (`results/`).** Predictions, per-fold and summary files, `q5_dose_map_examples.png`, SLURM log 101. `q5_unet_maps.npz` is on the server only.
