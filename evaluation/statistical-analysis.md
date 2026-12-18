---
id: GK-EVAL-STATS-2026-11-30
type: evaluation
course: Artificial Intelligence and Intelligent Medicine
created: 2026-11-30
status: active
tags: [aiim, gamma-knife, statistics, experimental-design]
---

# Statistical protocol — splits, paired tests, proximity stratification (H5)

Fixed before any test-set number is seen (this note is the lock; timestamped 2026-11-30, git-committed same day).

## Splits

- Unit of splitting: **patient**. Both T1/T2 of a patient, both dose files, all ROIs — always together. Slices/voxels are never independent samples.
- Cohort 145 provisional, strict whole-cochlea (amendment [[../planning/amendments/2026-12-01-protocol-amendment-A1]] A1-3; supersedes "146"): stratified 70/15/15 → ~101/22/22. Stratifiers: tumour volume tertile × cochlea present-side laterality × T2 sequence family (CISS vs TSE) — captures the dominant geometric + acquisition axes found in [[../datasets/dataset-completeness-audit]].
- 94 cochlea-unannotated patients: held out of training entirely (not MRI-only filler — keeps every arm's training distribution identical and the M1→M2 comparison strictly cohort-fixed).
- External validation: **none claimed** (crossMoDA London = same patients — leakage wall in [[../datasets/related-datasets]]). Say so in the talk.
- Primary vs extension arms never mix patients mid-comparison; cohort membership table ships with the repo.

## Model selection discipline

Seeds **2** — single seed standard across matrix and scopes (amendment A1-1; was 3 here / 2 in matrix / 1 in MVP); report mean±SD, seed spread as error bars only. Hyperparameters (λ grid, crop bias, LR) chosen on validation only; **single** test-set evaluation per arm after lock. If the λ-sweep is flat, take the pre-declared default (λ_t=λ_o=1) rather than the argmax. Rationale: n≈22 test patients cannot survive selection noise — the standard failure of small-cohort imaging DL.

## Tests

- **One primary endpoint (amendment A1-2): cochlea voxel-wise MAE (Gy).** Confirmatory test = patient-level paired Δ = arm_A − arm_B per patient, **Wilcoxon signed-rank** (n≈22, two-sided α=0.05) with 95 % bootstrap CI. Effect size: matched-pair rank-biserial + Hodges–Lehmann shift with bootstrap CI.
- **Secondary endpoints** — cochlea Dmean error, TV+3 mm MAE, γ(4 %/2 mm), DVH distance-to-agreement: reported with patient bootstrap CIs; any hypothesis tests among them are exploratory, Holm within that secondary family only; no claim hierarchy beyond the primary.
- n=22 gives ~80 % power at medium effect (d_z≈0.6, two-sided α=0.05, power≈0.78) — declare this honestly in limitations; report the raw Δ distribution plot, not just the p-value.
- Multiple secondary metrics are descriptive-only (no hypothesis stars).
- Seed-vs-patient variance separated: patient bootstrap CIs; seed spread shown as error bars only, never as significance.

## H5 stratification (the enrichment analysis)

Distance d = min surface-to-surface TV↔cochlea (mm), from native-space contours → common grid (measured per patient in QC pass, before model training — it is a *pre-treatment anatomical* variable, no dose information leaks in). Strata: d < 3 mm / 3–6 mm / > 6 mm (≈ tertiles of expected distribution 2–12 mm; finalize by measured tertiles at QC time, declared then).

Analysis (amendment A1-2; replaces the earlier "Spearman ρ over all 146 test patients", which wrongly sized the test set — n≈22, not 146): **exploratory correlation on continuous d vs patient-level Δ(cochlea MAE), M2−M1, via Spearman ρ over the ~22 test patients**, scatter with CI shown. The <3/3–6/>6 mm strata (n≈7 each) are **descriptive/exploratory only** — no confirmatory subgroup claims. Predicted pattern under H5: Δ most negative (conditioning helps most) at small d. Pre-declared null statement: flat Δ(d) ⇒ conditioning acts as generic regularization, reportable negative result.

Mental shortcut for the team: we are not asking "is the big number smaller"; we are asking "does the model care about the cochlea *because* it was told where the cochlea is, and does that caring concentrate where it should anatomically".

## Missing-data & robustness rules

Missing cochlea ⇒ patient excluded from all arms (never zero-filled). Koos grade (crossMoDA 2022 CSV, London rows) available as descriptive covariate only. Any protocol deviation discovered **after** test evaluation is reported verbatim, never silently re-run.

Related: [[metrics-suite]] · [[../planning/experiment-matrix]] · [[interpretability-plan]]
