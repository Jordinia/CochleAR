# dataset/

Put the VS-SEG data (TCIA "Vestibular-Schwannoma-SEG", the Gamma Knife cohort with MR, RTSTRUCT, RTPLAN and RTDOSE) here. Nothing in this folder except this README goes into git.

Expected layout (what the scripts' `--data dataset` expects):
- one sub-folder per patient, holding that patient's DICOM series (MR, RTSTRUCT, RTPLAN, RTDOSE);
- `contours/`: the original outlines from the dataset's extra download (`vs_gk_<N>_t1/contours.json`, `vs_gk_<N>_t2/contours.json`), used only by `experiments/15_label_json`.

The 142-patient cohort, the frozen folds and the labels come from Jordhie's repo (`../datasets/`, the repo this folder sits in); `../datasets/tcia-vestibular-schwannoma.md` describes the download.
To check a fresh download, run `experiments/00_dataset_inspection` (DICOM headers only).
