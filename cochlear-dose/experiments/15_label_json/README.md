# 15 A cleaner label from the original outlines

**Question.** Our label uses the cochlea outline copied into the T1 scan, but the cochlea was mostly drawn on T2. Which label is the cleanest "truth"?

**Log.** `docs/research_log/2026-12-21.md`, 20:36.

**Method.** Cochlear dose from four outlines (smoothed T1 copy = official, smoothed T2 copy, original T1, original T2 from `contours.json`), all filled slice by slice like the official label. Rule fixed before the run: recomputing the official label must land within 0.05 Gy (it landed at 0.0000 Gy after switching to the official slice-by-slice fill).

**Result.** The T2-outline label is 0.097 Gy from the official one on average and a bit cleaner, but no result changes (GCAG 0.577 to 0.571 Gy, within noise). Decision: keep the official label; report T2 as a sensitivity check.

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`. Needs the original outlines (`contours.json` per patient, from the dataset's extra download; on the server in `dataset/contours`).

```bash
python experiments/15_label_json/label_json_check.py --data dataset --json-root dataset/contours --repo ..
```
