# 01 Do planners spare the cochlea?

**Question.** Did the planners steer dose away from the cochlea, or is the cochlear dose just what the distance from the tumour gives?

**When.** 13 December, before the research log. Summary in `reports/CochleAR_report.tex` (section "Do planners spare the cochlea?").

**Method.** For each patient, compare the mean dose inside the cochlea with the dose at the same distance from the tumour in all other directions, and report where the cochlea sits among those doses (percentile; 0.5 = no different).

**Result.**
- Cohort mean cochlear dose 3.12 Gy; percentile 0.23 (lower than other directions).
- A shape-only control (the tumour mask blurred equally in every direction) gives an even lower percentile (0.01 at 4 mm blur).
- So the lower cochlear dose is explained by the tumour's shape near the canal tip, not by deliberate sparing.

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`.

```bash
sbatch experiments/01_cochlea_sparing/cochlea_check.slurm
```

**Outputs (`results/`).** `per_bundle.csv`: one row per patient and DICOM bundle (142 x 2 = 284 rows: cochlea mean dose, expected dose at the same distance, percentile, shape-only controls), copied from the server's `checks/cochlea/` (written by the last of these runs). `vsseg-cochlea-73..76.out`: SLURM logs, jobs 73 to 76.

**Note.** The DICOM helpers that every later experiment uses (`index_folder`, `roi_contours`, `rasterize_union`, `dose_grid`, ...) were moved unchanged from `cochlea_check.py` to `cochlear_dose/dicom_io.py`. `cochlea_check.py` imports them back.
