---
id: GK-DS-DICOM-2026-11-30
type: dataset-note
course: Artificial Intelligence and Intelligent Medicine
created: 2026-11-30
status: active
tags: [aiim, gamma-knife, dicom, preprocessing]
---

# DICOM-RT → aligned tensors: format mechanics and our pipeline

## Format map (what each object gives us)

| Object | Tags we read | Gotcha |
|---|---|---|
| MR series | `PixelSpacing`, `SliceThickness`, `ImagePosition/OrientationPatient`, `Rows/Columns`, series UID | slices ordered by IOP/IP; LPS patient frame throughout TCIA |
| RTSTRUCT | `StructureSetROISequence` (names), `ROIContourSequence`→`ContourSequence` (`ContourImageSequence` links each contour polygon to an MR slice; `ContourData` = LPS xyz flats) | contours reference a *series*; two RTSTRUCTs (T1/T2 space) differ by GammaPlan interpolation |
| RTDOSE | `FrameOfReferenceUID`, `GridFrameOffsetVector`, `ImagePosition/OrientationPatient`, `ImageOrientation` (direction cosines), `NumberOfGridPoints`, `DoseGridScaling`, `DoseUnits` (=GRAY), `DoseSummationType` (=PLAN) | GK grids are coarse (order 1.25–2.5 mm) and **not** aligned to MR voxels; grid origin can sit at corner vs center — compute from IOP/IP + orientation + offset, never assume |
| RTPLAN | `BeamSequence` (GK: per-beam/isocenter structure), `FractionGroupSequence` (1 fraction), `PlanLabel` | GammaPlan exports GK shots as pseudo-beams; prescription often absent as explicit tag — recover as dose on TV surface from RTDOSE+RTSTRUCT |

Coordinate rule for everything: build 4×4 LPS affine per volume (MR, dose grid) from DICOM, convert to a **single common grid via physical coordinates** (`sitk.Resample`), never by index arithmetic. LPS→RAS flip only at visualization time; keep LPS end-to-end (ITK/SimpleITK native). `[Verified mechanics — DICOM PS3.3; S01 conventions]`

## Pipeline (proposed; re-implements `VS_Seg` repo semantics without Slicer)

```
per patient NNN:
 1. read MR series → sitk image (T1, T2)                [pydicom→SimpleITK via ImageSeriesReader + UID list from modality CSV]
 2. read contours.json → LPS polygons per structure_name (original, uninterpolated)
 3. rasterize contours → binary mask on target grid:
      Sunderland even-odd polygon fill handling off-slice contours
      (SimpleITK: polygon→mask via per-slice path fill is WRONG for off-plane contours;
       use 3D polydata/stitch approach — SlicerRT reference semantics)
 4. read .tfm (ITK TransformFileReader) → apply to register T2→T1 (or choose T2 as common space;
    decision below)
 5. read RTDOSE → dose image on its own grid (scaling × pixel) → resample (linear) to common grid
 6. QC: dose max sanity 15–35 Gy; mask voxel counts ≥ 0.05 cm³; mask-vs-dose support IoU(D>0.2·Dmax, TV) per patient
 outputs (common grid = T1 space, original 0.4×0.4×1.0–1.5 mm, padded to bbox+20 mm):
   t1.nii.gz, t2_reg.nii.gz, tv.nii.gz, coch_*.nii.gz, brainstem.nii.gz (as present), dose_Gy.nii.gz, meta.json
```

Library choice: pydicom (read), SimpleITK (grid math, resample, tfm), numpy/nibabel (tensors), optionally `pyradprj`-free — no heavy framework needed; MONAI only for dataloading later. TorchIO augmentation later, not in conversion. `[Proposed]`

**Common-space decision `[Proposed, evidence]`**: register into **T1 space** rather than T2: (a) RTDOSE/RTSTRUCT exist in both but T1 was GammaPlan's co-registration reference for face masking and is the space where the tumor was drawn; (b) 0.4 mm in-plane best preserves cochlea-shell evaluation voxels; (c) registration moves hrT2 once (CISS→MPRAGE contrast change acceptable for a *regression input*, unlike segmentation QC). Counter-option: T2 space if audit shows cochlea contours are T2-native and dose-in-T1 requires extra transform hops. Decision to be finalized with audit geometry stats.

## Interpolation policy

- MRI: linear (or higher-order BSpline) on resample. Masks: rasterize natively in target space from polygons (no mask resampling at all — avoids the classic nearest-neighbour erosion artifact). Dose: linear; dose is smooth in water-head GK (per-kernel falloff C∞ away from hot edges) — error bound check: resample identity test vs 2.5→2.0 mm grids, report MAE (expect <0.1 Gy interior). `[Verified rationale — S32/S33 smoothness; Proposed checks]`
- **Physical-space distance maps computed AFTER everything is on the common grid** (PSDM lesson — S15 Table: voxel-space maps break under anisotropy; our 0.4:0.4:1.5 is exactly their worst case).

## Alignment failure modes and guards (from S01 Fig.2 lesson + DICOM traps)

| Failure | Guard |
|---|---|
| dose grid off by half-voxel (corner vs center origin) | assert dose-extreme voxel adjacent-to-TV before/after: D(TV shell) ≈ prescription within 1 Gy |
| contour linked to wrong series UID (T1 vs T2 RTSTRUCT) | `ContourImageSequence` cross-check + modality CSV |
| slice order flipped (z) | sort slices by IP·normal before building array |
| tfm direction inverted | apply both directions on fiducial-equivalent test; TV centroid ↔ cochlea distance plausible (3–12 mm), else swap — encode as unit test |
| mask empty because structure not contoured | missing ≠ zero: absent channels excluded per [[../research-question]] scope lock 4 |
| face-mask dark rim polluting normalization | crop to brain via Otsu+largest-component before z-scoring |

## QC gate before any training (dataset-level)

Per-patient JSON report from `scripts/audit_inventory.py` (running) + a second geometric pass (`scripts/qc_geometry.py`, to write after audit): grid spacings, dose max, TV volume, cochlea present, TV↔cochlea surface distance, TV↔dose support IoU. Cohort = pass all gates. Numbers land in [[dataset-completeness-audit]].

Related: [[tcia-vestibular-schwannoma]] · [[../methods/proposed-methods]]
