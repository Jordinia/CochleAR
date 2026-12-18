---
id: GK-EVAL-XAI-2026-11-30
type: evaluation
course: Artificial Intelligence and Intelligent Medicine
created: 2026-11-30
status: active
tags: [aiim, gamma-knife, interpretability]
---

# Interpretability & enrichment plan (rubric axis IN, graded explicitly)

Three analyses, ordered by evidential strength per patient-hour. Method sources: S38 (taxonomy), S39 (IG on continuous outputs + baseline sensitivity), S42 (disclaimer pattern). All outputs are **model-behaviour** statements — no wording may imply an alternative real anatomy or a treatable plan (S42 phrasing adopted verbatim in slides/caption).

## 1. Counterfactual mask ablation (primary, cheap, decisive for H2's mechanism)

For each test patient with a trained OAR-conditioned model (M2/M4/M5):

- **Zero** the cochlea channel(s) (mask→∅; SDM→constant large) at inference, keep everything else.
- Readouts: Δ cochlea Dmean, Δ D0.05cm³, Δ MAE in cochlea+3 mm shell, and control readout Δ MAE in *contralateral* temporal lobe (negative control region — should stay ~0 if the channel is being used locally, not globally).
- Report distribution of Δ across patients, stratified by TV–cochlea distance (same strata as H5 in [[statistical-analysis]] — H5 is this analysis done on *natural* variation; ablation is the interventional version).

Expectation logic: if the model genuinely routes cochlea information, removal must change cochlear dose prediction measurably while leaving distant regions untouched. Both outcomes are informative and reportable.

## 2. Moving-the-cochlea probe (secondary, slide-friendly)

Rigidly translate the cochlea mask 3/6/10 mm along the TV-directed axis (toward tumour) at inference only. Track predicted dose field's isodose reorientation: does dose redistribute relative to the *new* cochlea position (model reads anatomy) or stay anatomy-locked to image features (model ignores channel)? Quantify via sign/correlation of Δ dose in a probe voxel set around moved vs original mask. This is the experiment the brief's H-list implies; nobody in the GK literature performed it (search log Q013) — cheap novelty with zero training cost.

## 3. Integrated Gradients attribution (tertiary)

IG of output dose w.r.t. each input channel (T1, T2, TV, cochlea, SDMs), baseline = all-zeros MRI-with-mask-baseline (declare; run offset-baseline sensitivity check à la S39 — report cosine similarity between attributions across baselines, they got 97.4±1.6 % @0.005; ours reported as measured). Visualize per-channel attribution volumes on 2 test patients (near/far cochlea). Purely qualitative; goes on one slide max.

## Error-anatomy subgroup table (enrichment, not XAI strictly)

MAE/γ per patient vs: TV volume, d(TV–cochlea), d(TV–brainstem where measurable — 1 patient only, drop), Rx, T2 family, surgeon-side naming variant. Two-sided: find which covariate predicts residual error (Spearman + partial residual plots). Feeds limitations ("model is X Gy worse when Y") — the concrete honesty graders reward.

## Explicitly skipped

Grad-CAM family (classification-oriented, weak on regression — S38 taxonomy), SHAP (cost at 3D volumes), attention-weight inspection (we keep the backbone attention-free). Skips logged as decisions with reasons, matching the anti-slop/no-architecture-inflation stance in [[../literature/research-gap-analysis]].

Related: [[metrics-suite]] · [[statistical-analysis]] · [[../research-question]]
