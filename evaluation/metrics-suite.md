---
id: GK-EVAL-2026-11-30
type: evaluation
course: Artificial Intelligence and Intelligent Medicine
created: 2026-11-30
status: active
tags: [aiim, gamma-knife, evaluation, metrics]
---

# Evaluation suite — primary/secondary metrics with definitions and pitfalls

No DoseRAD2026 thresholds are inherited; every threshold below carries its source or is declared a descriptive target. DoseRAD reuse limited to: γ-index code structure, DVH computation utilities, patient-level split discipline (see [[../../doserad/doserad-project-proposal-and-implementation-plan-20261023|DoseRAD historical work]] history).

## Primary endpoint (exactly one — amendment A1-2)

**Cochlea voxel-wise MAE (Gy)** — mean absolute error inside the cochlea mask; H2 is a **local** claim and global MAE hides a 0.5 cm³ organ (≈300 voxels of ≈10⁷). Confirmed by patient-level paired Wilcoxon + bootstrap CI ([[statistical-analysis]]); whole-brain/TV MAE always reported alongside for context.

## Secondary endpoints (cochlea Dmean error first; exploratory tests only)

| Metric | Definition (units) | Note | Pitfall/control |
|---|---|---|---|
| Cochlea Dmean / Dmax error (Gy) | abs diff of structure-level DVH endpoints — **first-named secondary** | A1-2 ordering | Dmax on 1 voxel is noise-sensitive → use D0.05cm³ as "near-max" (ICRU-style) `[Verified convention — S21 practice]` |
| TV / TV+3 mm MAE, whole-brain MAE | mean abs error (Gy) | context metrics | report together with primary, always |
| γ passing rate 4%/2 mm, global-normalized, 10% dose threshold | fraction voxels passing; reference = planned dose, 3D distance | comparability to S04 (84.9±15.3% GAN / 83.1±17.2% U-Net) | low-dose voxels inflate pass rates → fix 10%·Rx threshold; report 2%/1mm too (stricter, S04 used 1%/1mm ≈25% — GK is hard at tight γ) `[Verified numbers — S04]`; normalization per [[../planning/amendments/2026-12-01-protocol-amendment-A1|A1-4]] Rx policy; literature γ numbers comparable **only** when normalization + threshold match — check per paper |
| Distance-to-agreement of DVH curves (Gy), cochlea & TV | max over volume bins of abs[D̂(v) − D(v)] | none material at n>100 | bootstrap CI over patients |

**γ implementation convention (P0-5, validated 2026-12-01).** Ours (`audit-code/src/gamma3d.py`): physical-mm KD-tree search, exact min over test **grid neighbourhoods** (discrete γ), global normalisation = explicit pre-treatment prescription dose (never derived from the predicted dose), 10 %-of-normalisation reference cutoff, excluded reference points NaN and out of the denominator. Cross-check = pymedphys 0.41 improved shell (continuous 1-D max-gradient scan, Low's algorithm; its default global normalisation = max(reference), verified in shell.py — ours is stricter-by-design in *what* it normalises by, same formula). Declared parity bounds (measured, `data/audit/gamma_tests.log`): **≤1.5 pp on protocol-like anisotropic grids, ≤4 pp worst-case on coarse 1 mm cubes; direction consistently ours ≤ pymedphys pass rate** (discrete min cannot beat continuous scan). Cutoff denominators asserted exact. Suite: `tests/test_gamma.py` (identity, shift>DTA sensitivity, sharp-phantom scale sensitivity, combined, mixed-resolution, explicit-normalisation, worst-case bound).

## Descriptive quality of the predicted plan

- **CI / Paddick** on Rx isodose vs TV; **GI** (Paddick R50/Rx-vol style — declare variant used; definitions differ across papers `[Verified caution — multiple CI definitions in S04/S11/S35 texts]`). These measure plan *quality* of the prediction, computed with our own code (no commercial tool available) — label "research-side metrics".
- Isodose-surface Dice at 50%/80%/100% Rx — visual/clinical legibility for slides.
- Voxelwise Pearson r, RMSE (Gy) — legacy comparison to S04 tables.
- Gradient-index error and **falloff-region MAE** (TV+3–6 mm shell) — the region S16's 2D models failed and S17 weighted their loss for; expected to be the discriminating zone between M2 and M4.

## What we do NOT report, and why

- Gamma-index vs *measured* dose (no delivery here — prediction vs plan only).
- Clinical outcome claims (local control, hearing loss): dose-prediction fidelity ≠ benefit; mandatory disclaimer sentence pattern per S42, reinforced by S40 reporting guideline.
- Absolute tolerance pass/fail counts (e.g., "cochlea stayed under 4.2 Gy") as a *model quality* metric — constraint violation rates of *predicted* doses describe historical practice patterns, not safety.

## Implementation

numpy/SimpleITK only: γ via KD-tree nearest-3D-distance + ΔD on downsampled 2 mm grid (memory), DVH from sorted dose×voxel-volume within masks, CI/GI from binary isodose volumes ×  physical voxel volume (mm³→cm³). Unit tests: analytic-sphere phantom (known CI/GI/DVH) + one identity test (prediction=truth ⇒ γ=100%, MAE=0, Dice=1). Threshold summary: γ 4%/2mm with ≥90% "acceptable" is a *fractionated-IMRT convention* — **do not import**; S04's 84.9% on GK is our reality anchor for what good looks like.

Interpretation rules: every metric reported as mean±SD over patients with 95 % bootstrap CI (patient resampling, 10k draws), test arm vs control arm paired per patient; see [[statistical-analysis]]. Reporting per [[../references/source-registry]] S40 checklist items where applicable to a course artifact.

Related: [[statistical-analysis]] · [[interpretability-plan]] · [[../methods/proposed-methods]]
