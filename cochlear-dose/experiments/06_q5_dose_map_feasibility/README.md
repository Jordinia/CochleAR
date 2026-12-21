# 06 Q5 step 1: can the full dose map be a training target?

**Question.** Every model learned from one number per patient. Is the full 3D dose map usable as a richer target?

**Log.** `docs/research_log/2026-12-20.md`, 18:31 (job 98 with T2 outlines, job 99 with T1 outlines).

**Method.** Cut a 6.4 cm, 1 mm box around tumour and cochlea, resample the dose into it, and check that the cochlear mean dose in the box matches the label. Also try a no-learning guess: blur the tumour's dose evenly.

**Result.**
- T2 outlines: 0.12 Gy off the label on average. T1 outlines (the label's own definition): 0.05 Gy. So the maps are usable, with T1 outlines.
- The blur guess: 0.70 Gy, about as good as the geometry baselines, worse than PointNet.

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`.

```bash
sbatch experiments/06_q5_dose_map_feasibility/q5_feasibility_check.slurm             # T2 outlines -> results/t2_outlines_job98
FRAME=T1 sbatch experiments/06_q5_dose_map_feasibility/q5_feasibility_check.slurm    # T1 outlines -> results/t1_outlines_job99
```

**Outputs.** Per frame: `q5_patient_audit.csv`, `q5_prior_*.csv`, `q5_summary.json`, and the SLURM log (`q5-feasibility-98.out`, `q5-feasibility-99.out`). Job 99 could not find the job 93 predictions at the time, so its log has no baseline comparison; job 98's has one. The dose cubes `q5_cubes_142.npz` (80 MB each) are on the server only; `07`, `09`, `10` and `11` read the T1 cubes.
