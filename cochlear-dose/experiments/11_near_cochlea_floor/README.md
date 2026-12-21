# 11 Near-cochlea error: is there anything left to win?

**Question.** Half of the error comes from Near patients. Is cutting that error the way to a lower overall error?

**Log.** `docs/research_log/2026-12-21.md`, 00:05.

**Result.**
- Near the cochlea the dose changes fast: 1.3 Gy per mm for Near patients vs 0.45 for far ones.
- Two Near patients that look alike still get doses about 1.0 Gy apart; PointNet's Near error (0.87 Gy) is already at or below that.
- Conclusion: the Near error is mostly steep falloff plus planner choices; report it as the limit.

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`. No training; reads saved predictions and the cubes from `06`.

```bash
python experiments/11_near_cochlea_floor/near_floor_check.py experiments/11_near_cochlea_floor/results/near_floor_check.txt
```

**Checked during the cleanup.** Reproduces the saved output byte for byte.
