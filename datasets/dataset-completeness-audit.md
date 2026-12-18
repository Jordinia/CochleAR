---
id: GK-DS-AUDIT-2026-11-30
type: dataset-audit
course: Artificial Intelligence and Intelligent Medicine
created: 2026-11-30
status: complete
tags: [aiim, gamma-knife, dataset, audit]
---

# Dataset completeness audit — patient-level, verified on local files

Method: read-only DICOM header scan of all 48,582 files under `data/idc/vestibular_schwannoma_seg/` with `scripts/audit_inventory.py` → `data/audit/inventory.json` (+ `audit_rollup.py`, `audit_detail.py`). **242/242 patients parsed, 0 read errors**, run 2026-11-30. All counts below are `[Verified — local files]`, distinct from descriptor metadata counts in [[tcia-vestibular-schwannoma]].

## Headline table

| Artifact / criterion | Patients | % |
|---|---:|---:|
| ≥2 MR series (one named T1-type, one T2-type) | 242 | 100 |
| Exactly (2 RTSTRUCT, 2 RTDOSE, 2 RTPLAN) — universal pattern | 242 | 100 |
| Any tumour structure (TV / AN / tumour / TvT1 / Rt AN) | **241** | 99.6 |
| Any cochlea-region structure (Cochlea / cochlea / Cochlea_c+d / Modiolus) | **148** | 61.2 |
| Brainstem structure | **1** | 0.4 |
| Cochlea-region: **whole cochlea** (Cochlea*, any naming variant) | 146 | 60.3 |
| Cochlea-region: **Modiolus-only** (VS-SEG-177/181 — central core, different structure) | 2 | 0.8 |
| Core cohort: tumour + whole-cochlea + 2 MR (strict) | **145** | 59.9 |
| RTDOSE units = GY, DoseSummationType = PLAN (all 484 files) | 242 | 100 |

Cohort lists: `data/audit/core_cohort.json` (146 cochlea-region ids) → strict list `audit-code/data/core_cohort_v1_1_strict.json` (**145**; excludes Modiolus-only 177/181; VS-SEG-073 has no tumour so was already out; **VS-SEG-063 kept with `vol 2y` tumour-alias flag — keep-vs-exclude → 144 pending Jordhie**). Per-patient rationale: `data/audit/exclusion_ledger.csv`. Reconciled 2026-12-01 per amendment A1-3; the VS-SEG annotation audit supersedes the original 146 headline.

## What each finding forces in the experimental design

1. **Tumour naming is uncontrolled:** `TV` 155 pts, `AN` 82, plus `tumour`/`Rt AN`/`TvT1` singletons; many patients additionally carry follow-up volume ROIs (`Vol 2y`, `Vol2016`, `6m`, `1y`, …) that are *previous-year tumour outlines*, not OARs — must not be treated as anatomical channels. Pipeline normalizes via alias table, never via free-text assumption. `[Verified]`
2. **One patient has no tumour ROI:** VS-SEG-073 (only `*Skull`, `Cochlea`, `Men`) → exclude or reconstruct target from dose high-gradient region; default exclude. `[Verified]`
3. **Cochlea missing in 94 patients is annotation practice, not anatomy** (descriptor: cochlea "contoured on T2 in most but not all"). The 94 are not systematically screened out by anything documented; they are an **annotation-naming set, not the excluded cohort** — the excluded patients are itemized in `exclusion_ledger.csv`. **Missing mask ≠ empty structure** — OAR-conditioned arms run on the 145 strict-cohort; MRI-only arms may use all 241. `[Verified + Reported S01]`
4. **Brainstem conditioning is not viable** (1 patient: VS-SEG-032). Any earlier draft promising "brainstem and other OARs" is cut; the only broadly available OAR is the cochlea region. This *sharpens* the research question to cochlea-awareness specifically — it does not weaken it ([[../research-question]]). `[Verified]`
5. `*Skull` present in all 484 RTSTRUCT (GammaPlan auto surface) — ignore. `Men` = meniscus in 3 pts. VS-SEG-236 has `Cochlea_c`+`Cochlea_d` (left/right both contoured) + junk ROI `Test` — keep, map to ipsi/contralateral by side check against TV centroid at rasterization. **VS-SEG-177/181 use `Modiolus` (central cochlear core, not whole cochlea) — excluded from the strict 145 cohort as a distinct structure class; available for a sensitivity re-run only. VS-SEG-063's tumour ROI is named `vol 2y` — kept in the 145 with a label-semantics flag (A1-3).** **New 2026-12-01b evidence:** the parallel `contours.json` structure names are themselves non-standard (`vs_gk_63_*` = `Men`/lowercase `cochlea`/`vol 2y`; `vs_gk_100_*` = `AN` only, no `TV`/`Cochlea` at all), so JSON names are treated as audit metadata only and production label naming comes strictly from RTSTRUCT `StructureSetROISequence` `[Verified: qc_json_vs_rtss run]`.
6. **Both RTSTRUCTs of a patient carry identical ROI name sets** (0/242 differ): the T1-space and T2-space structure sets are paired by construction → use JSON contours with `reference_geometry_image_name` to pick native-space structures, no cross-space mask fusion needed for conditioning channels. `[Verified]`
7. **Sequences are heterogeneous despite the descriptor's single-protocol story:** T1 is predominantly `t1_fl3d` (FLASH 3D GRE, 219 pts) — *not* MPRAGE as the descriptor abstract states; T2 = `ci3d` CISS 192 pts vs `tse3d` TSE 384 49 pts; slice thickness 1.5 mm ×446 / 1.0 mm ×38; a few `_GAD`-suffixed T2; 3 patients (`VS-SEG-115/116/117`) have `…_3T` series names — field strength deviates from the stated single 1.5 T Avanto. All recorded per-patient; scanner/protocol enters the subgroup covariates. `[Verified — series descriptions; conflicts with S01 abstract, note as data-quality finding]`
8. **Dose geometry:** per-patient two RTDOSE (one per reference space), per-file unique `DoseGridScaling` (~1e-4 Gy/LSB → ~16-bit grid), origins differ between the T1- and T2-space dose grids (~0.3 mm) → never mix dose files across spaces; T1-space dose is our target. `[Verified]`

## Cohort decisions locked by this audit

- **Primary controlled cohort: 145 patients provisional, strict** (tumour + **whole** cochlea + dual MRI + full RT pair) for the M1-vs-M2/M4/M5 conditioning comparison — reconciled 2026-12-01 (A1-3); supersedes the initial 146 headline (Modiolus-only 177/181 split out; 063 flag open).
- 241 (all with tumour) for MRI-only baseline family and "does adding cochlea mask help" evaluated *on the intersection*, per [[../planning/experiment-matrix]] leakage rules.
- Anatomical distance conditioning uses cochlea only (plus tumour itself); brainstem excluded.
- Follow-up `Vol*` ROIs excluded from conditioning by alias rule.

Residual unknowns before training (not blocking notes): per-patient dose max/prescription recovery, TV volumes, TV–cochlea distances — computed in the rasterization QC pass (`scripts/qc_geometry.py`, task 14).

Related: [[tcia-vestibular-schwannoma]] · [[dicom-rt-and-preprocessing]] · [[../research-question]]
