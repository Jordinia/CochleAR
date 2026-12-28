# 00 Dataset inspection

**Question.** What is in the VS-SEG download: which DICOM series each patient has (MR, RTSTRUCT, RTPLAN, RTDOSE), the ROI names, and the dose grids?

**When.** Before the research log started.

**How to run.** Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`.

```bash
sbatch experiments/00_dataset_inspection/inspect.slurm
```

Reads DICOM headers only (no pixel data) from `dataset/`.

**Outputs.**
- `series.csv`, `series_metadata.csv`: one row per series. They hold scan UIDs and file paths, so they are kept out of git (`.gitignore`). Regenerate them with the command above.
- `results/vsseg-inspect-72.out`: SLURM log, job 72.

**Used by.** The MRI series choice in `05_mri_pointnet` and `03_aperture_fluid/aperture_figures.py --series`.
