# 13 Hot vs cold plans, and a recalibration test

**Question.** How many plans are hot or cold, do our models really under-predict high-dose plans, and should predictions be bumped up?

**Log.** `docs/research_log/2026-12-21.md`, 18:23.

**Result.**
- 18.3% of plans are above 4 Gy, 74.6% between 2 and 4 Gy, 7.0% below 2 Gy.
- Grouped by its own prediction GCAG is close to honest; grouped by the true dose it looks low at the top: regression to the mean.
- A straight-line recalibration (learned on the other folds) made it worse: +0.021 Gy (95% CI +0.001 to +0.041). No bump.

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`.

```bash
python experiments/13_recalibration/recalibration_check.py   # writes results/recalibration_check.txt
```

**Checked during the cleanup.** Reproduces the saved output byte for byte.
