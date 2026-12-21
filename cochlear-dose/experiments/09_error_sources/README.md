# 09 Where does the error come from?

**Question.** Where does the remaining error of the best models come from?

**Log.** `docs/research_log/2026-12-20.md`, 23:35.

**Result.**
- Every model makes almost the same mistakes (error correlation 0.84 to 0.95). 15 patients, where every model is off by more than 1 Gy, hold 30% of all error.
- About half of all error comes from Near patients; far patients are off by about 0.35 Gy.
- High-dose plans are guessed 1.1 to 1.2 Gy too low by every model.
- Overall plan style (spill outside the tumour, tumour hotness) explains 0 to 1% of the errors.
- T1 vs T2 outline shifts the label by 0.115 Gy on average.

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`. No training; reads saved predictions and the T1 cubes from `06`.

```bash
python experiments/09_error_sources/error_sources.py experiments/09_error_sources/results/error_sources.txt
```

**Checked during the cleanup.** Reproduces `results/error_sources.txt` byte for byte.
