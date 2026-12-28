# 04 Hand-made tumour surface-shape features

**Question.** Before building a learned shape model: does tumour shape facing the cochlea help when given as hand-made numbers?

**Log.** `docs/research_log/2026-12-20.md`, 00:20 (job 90).

**Method.** Eight features from the masks only (tumour surface area within 2, 5 and 10 mm of the cochlea, mean and max curvature of the 5 mm patch, normal alignment, protrusion toward the cochlea, solidity), added to the Elastic Net and the Gaussian process. Paired bootstrap, 10,000 draws.

**Result.** No run had a 95% CI excluding 0 overall or for Near patients. Best: Gaussian process + all, Near -0.105 Gy (-0.27 to +0.063). The area features are mostly distance in disguise (Spearman -0.85 to -0.91 with minimum distance).

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`.

```bash
sbatch experiments/04_surface_shape_features/surface_shape_check.slurm
```

**Note.** The geometry helpers (surface extraction, mask choice), the baseline set-up (`F_GEOM` = the 19 geometry features, `run_oof`) and the paired bootstrap were moved unchanged to `cochlear_dose/geometry.py`, `cochlear_dose/baselines.py` and `cochlear_dose/stats.py`.
