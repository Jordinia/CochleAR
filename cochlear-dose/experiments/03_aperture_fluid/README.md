# 03 Fluid at the cochlear aperture

**Question.** Does fluid between the tumour and the cochlea on T2 (an open aperture) predict cochlear dose beyond geometry?

**Log.** `docs/research_log/2026-12-19.md`, 17:25, 18:09 and 18:28.

**Method.**
- First check: "tumour touches the cochlea" (minimum distance under a cut-off) against the baseline's errors.
- Job 88: three features from T2 and the T2 outlines (fluid share of the tumour-to-cochlea corridor, tumour volume within 2 mm, share of cochlea within 1 mm of tumour), refit into the Elastic Net on the same folds, paired test.
- Then the same fluid feature in the Gaussian process, and an Elastic Net with a fluid x near term.
- Jobs 86 and 87 used an earlier fluid reference (the cochlea itself, too small and blurred with bone); the definition was changed before any refit or error check. Job 88 is the real run.

**Result.** No gain in any form.
- Touching the cochlea is the same as distance, which the model already has.
- Elastic Net + fluid: -0.006 Gy (95% CI -0.028 to +0.014). Mask features made it worse (+0.015).
- Gaussian process + fluid: -0.002. Interaction term: -0.002.
- The corridor is mostly bone (median fluid share 0.009 on CISS), so this proxy does not measure a real fundal cap.

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`.

```bash
sbatch experiments/03_aperture_fluid/aperture_check.slurm
python experiments/03_aperture_fluid/aperture_nonlinear_check.py --inp experiments/03_aperture_fluid/results/aperture_features_with_preds.csv --out <output folder>
```

**Outputs (`results/`).** Features, refits, `aperture_nonlinear.csv`, example figure, SLURM logs 86 to 88.

**Note.** The MRI helpers reused by `14_fundus_proxy` (`load_mr`, `crop`, `pick_struct`, ...) were moved unchanged to `cochlear_dose/mri_io.py`.

**Checked during the cleanup.** `aperture_nonlinear_check.py` reproduces `results/aperture_nonlinear.csv` byte for byte.
