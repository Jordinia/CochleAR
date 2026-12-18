---
id: GK-DS-TCIA-2026-11-30
type: dataset-note
course: Artificial Intelligence and Intelligent Medicine
created: 2026-11-30
status: active
tags: [aiim, gamma-knife, dataset]
---

# TCIA Vestibular Schwannoma Segmentation — full specification

**Collection:** `vestibular_schwannoma_seg` — "Vestibular Schwannoma Segmentation — The Cancer Imaging Archive" | DOI `10.7937/TCIA.9YTJ-5Q73` | data descriptor S01 (Shapey et al., *Sci. Data* 2021, full text inspected 2026-11-30) | license **CC BY 4.0** `[Verified — S01, S02]`

## What it is

Planning MRI + complete RT records for **242 consecutive patients** (M:F 95:147, age 24–84, median 56) treated with GammaKnife SRS at the National Hospital, Queen Square, London, 2012–2018. 484 MR image sets: contrast-enhanced T1 (MPRAGE) + high-res T2 (CISS), single scanner (Siemens Avanto 3T — protocol listed as 1.5 T in the descriptor header vs Avanto; verify per-file `MagneticFieldStrength` in inventory `[Verified field present in audit script; value check pending]`), acquired pre-/same-day as treatment. 51 of the patients had prior surgery (included per metadata). 2 candidates excluded for tumor outside FOV. `[Verified — S01]`

## Per-patient contents (counts verified locally, see [[dataset-completeness-audit]])

| Artifact | Count per patient | Notes |
|---|---|---|
| MR series | 2 (ceT1 MPRAGE, hrT2 CISS) | face-obscured; in-plane 0.4 mm, slice 1.0–1.5 mm |
| RTSTRUCT | ≥1 (T1-space + T2-space variants) | GammaPlan export; interpolated slice-aligned contours |
| RTDOSE | ≥1 | GammaPlan TMR10 grid dose |
| RTPLAN | ≥1 | beam/isocenter structure |
| contours.json ×2 | yes — verified in local supplementary | **original, non-interpolated** contour points in LPS, `structure_name` per structure; keys: PatientID, MR_SeriesInstanceUID, RTSTRUCT_SOPInstanceUID, original/reference geometry names |
| inv_T1_LPS_to_T2_LPS.tfm + inv_T2→T1 | yes — 484 each, verified | ITK affine from GammaPlan fiducial co-registration (indicator box) |
| DirectoryNamesMappingModality.csv | global | series UID ↔ "T1 image"/"T2 image" `[Verified local — fetched 2026-11-30]` |

ID conventions: DICOM side `VS-SEG-NNN`; supplementary zips `vs_gk_NN_{t1,t2}` with `PatientID: VS-SEG-NNN` inside the JSON — **numeric ids identical, mapping verified from file contents** `[Verified]`.

## Annotation provenance (critical for our framing)

Contoured in consensus by treating neurosurgeon + neuroradiologist + physicist, **on the planning images, inside GammaPlan 11.1, in the treatment session** — these are the masks the clinical plan was actually built on, not research re-delineations. Tumor mostly on ceT1, cochlea mostly on hrT2; brainstem contoured as OAR "in some cases". `[Verified — S01]` JSON↔RTSS agreement: Dice 99.9±0.2% (T1), 97.6±2.2% (T2), worst 88% — differences are GammaPlan's contour interpolation, documented with worst-case example (subject 182). `[Verified — S01 Fig. 2]`

## Known gotchas (each mapped to a pipeline decision in [[dicom-rt-and-preprocessing]])

1. Two RTSTRUCT versions (T1-space, T2-space), interpolated; JSON = originals. → rasterize JSON with Sunderland algorithm (SlicerRT) or equivalent; don't trust RTSS top/bottom slices.
2. RTDOSE grid may not share MR voxel geometry (coarse 2.5 mm grids typical for GK) → resample dose to MR grid with linear interpolation, or MR→dose grid with spline; document choice.
3. T1/T2 slices do not coincide; .tfm (fiducial-derived) is the only transform; no boundary-based refinement needed (stereotactic).
4. Face masking alters scalp intensities → crop brain.
5. Post-op cavities (51 patients) → covariate, not exclusion.
6. OAR naming/multiplicity varies per patient — **this is the project's cohort-defining constraint**; resolved by the audit, see [[dataset-completeness-audit]].
7. No prescription-dose field audit yet: RTPLAN normalization, dose per fraction=1 — verify from RTDOSE+RTPLAN tags `[pending audit values]`.

## License & citation obligations

CC BY 4.0: attribution to Shapey et al. + TCIA/IDC, indicate changes, share-alike not required but citation expected; IDC mirror requires IDC citation too. For our report: cite S01 + TCIA DOI + IDC. Data used unmodified apart from documented preprocessing. `[Verified — S02 license fields]`

## Downloaded local state

- IDC v25 mirror: 242 patient dirs, 48,582 `.dcm` (27 GB), complete per idc-index EXIT:0 — no supplementary inside. `[Verified]`
- TCIA supplementary fetched manually: contours.zip (484 json), matrices.zip (484 tfm), modality CSV. `[Verified]`
- KCL `VS_Seg` repo cloned (97 MB) — Slicer-based conversion scripts studied; our pipeline will re-implement conversion in pydicom/SimpleITK (no Slicer dependency), using the repo only as reference semantics. `[Proposed]`

Related: [[dataset-completeness-audit]] · [[dicom-rt-and-preprocessing]] · [[related-datasets]]
