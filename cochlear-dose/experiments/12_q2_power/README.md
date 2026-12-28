# 12 Q2: the smallest improvement 142 patients can detect

**Question.** With only 142 patients, how big a gain can our paired test actually see?

**Log.** `docs/research_log/2026-12-21.md`, 00:11.

**Result.**
- Overall: about 0.06 Gy (0.03 to 0.07 depending on the pair), about 9% of the Gaussian process error.
- Near (43 patients): about 0.16 Gy. High dose (26): about 0.20 Gy. So ties there mean "no detectable difference".
- Simulation of our actual test: a true 0.06 Gy gain is found 76% of the time, 0.08 Gy 94%.

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`.

```bash
python experiments/12_q2_power/q2_power_check.py experiments/12_q2_power/results/q2_power_check.txt
```

**Checked during the cleanup.** Reproduces the saved output byte for byte.
