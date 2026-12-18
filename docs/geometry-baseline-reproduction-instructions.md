# Geometry Baseline Reproduction & Team Handoff Instructions

Concise protocol for reproducing the frozen `n = 142` geometry baseline suite and comparing neural network experiments against it without data leakage or silent benchmark drift.

---

## 1. Frozen Benchmark Contract

| Item | Canonical Artifact / Specification |
| :--- | :--- |
| **Input feature & split table** | [datasets/patient_feature_inventory_142.csv](../datasets/patient_feature_inventory_142.csv) (`SHA-256` in [evaluation/geometry-benchmark-manifest.json](../evaluation/geometry-benchmark-manifest.json)) |
| **Sample size & endpoint** | `n = 142` clean TCIA `Vestibular-Schwannoma-SEG` cases; scalar regression target `co_dmean_gy` (`Gy`) |
| **Cross-validation splits** | Column `fold` (`0..4`, `29/29/28/28/28` patients/fold), stratified by `min_dist_mm` tertile, median `tv_vol_cc`, and `TSE` sequence stratum (`n = 18`) (`random_state=42`) |
| **Canonical baseline outputs** | [evaluation/geometry-baseline-oof-142.csv](../evaluation/geometry-baseline-oof-142.csv), [evaluation/geometry-baseline-comparison.csv](../evaluation/geometry-baseline-comparison.csv), [evaluation/geometry-baseline-fold-parameters.csv](../evaluation/geometry-baseline-fold-parameters.csv), [evaluation/geometry-baseline-fold-parameters-full.json](../evaluation/geometry-baseline-fold-parameters-full.json), [evaluation/geometry-baseline-reproduction-comparison.csv](../evaluation/geometry-baseline-reproduction-comparison.csv) |
| **5-patient smoke fixture** | [evaluation/geometry-baseline-smoke-5patients.csv](../evaluation/geometry-baseline-smoke-5patients.csv) (`SMOKE_EXAMPLE_5_FROM_FROZEN_142`, spanning folds `0..4`) |
| **Audit & extended outputs** | [geometry-baseline-independent-audit-and-acceptance.md](geometry-baseline-independent-audit-and-acceptance.md), [datasets/geometry_features_v2_coherent_edt_ibsi_142.csv](../datasets/geometry_features_v2_coherent_edt_ibsi_142.csv), [evaluation/geometry-audit-v2-dicom-lineage-242.csv](../evaluation/geometry-audit-v2-dicom-lineage-242.csv), [evaluation/geometry-audit-v2-measurement-validation.csv](../evaluation/geometry-audit-v2-measurement-validation.csv), [evaluation/geometry-audit-v2-solver-diagnostics.csv](../evaluation/geometry-audit-v2-solver-diagnostics.csv), [evaluation/geometry-audit-v2-coherent-comparison.csv](../evaluation/geometry-audit-v2-coherent-comparison.csv), [evaluation/geometry-baseline-extended-oof-142.csv](../evaluation/geometry-baseline-extended-oof-142.csv) |
| **Feature dictionary & exclusions** | [datasets/geometry-feature-dictionary-validated.csv](../datasets/geometry-feature-dictionary-validated.csv) (`eval_only_*` columns strictly excluded from inputs) |
| **Pinned CPU environment** | Python `3.11.17`, NumPy `2.3.0`, pandas `3.0.6`, SciPy `1.17.1`, scikit-learn `1.9.1`, LightGBM `4.7.0`, pydicom `3.0.2`, SimpleITK `2.5.6`, scikit-image `0.26.0`, matplotlib `3.11.2`, Plastimatch `1.10.0` |

Full methodology, literature provenance, and worked examples are documented in [geometry-baseline-methodology-and-validation.md](geometry-baseline-methodology-and-validation.md), and the 5-gate independent adversarial audit is in [geometry-baseline-independent-audit-and-acceptance.md](geometry-baseline-independent-audit-and-acceptance.md). Historical benchmark reference commit: `9fbc3f49aceb18c04866cdb15043738222a94678`. Do not overwrite `patient_feature_inventory_142.csv` or alter `fold` when comparing against the Dec 16 deep learning results.

- **What `v1` vs `v2` means:** `v1` (`patient_feature_inventory_142.csv`) is the **original frozen table** used by all existing Dec 16 classical and 3D CNN/fusion runs; `v2` (`geometry_features_v2_coherent_edt_ibsi_142.csv`) is the **audit-fixed table** using one consistent 3D rasterized `Signed-EDT` + `IBSI-1` pipeline (which fixes `VS-SEG-009`'s stray zero-voxel polygon `0.0420 -> 2.3916 mm`).
- **Which one to use:** Use **`v2`** for any new geometry-based model or clean scientific reporting; keep **`v1`** only for direct apples-to-apples comparisons against the already-trained Dec 16 CNN and fusion results.

---

## 2. Exact Commands to Reproduce Locally (Track A Tabular vs Track B Full Pipeline)

Run from the Gamma Knife research directory (`research/gamma-knife/`) using the `aiim` Python environment (`/home/jordinia/miniconda3/envs/aiim/bin/python`). Every script accepts configurable `--base-dir`, `--out-dir`, `--data-dir`, and `--cache-dir` flags:

```bash
PY=/home/jordinia/miniconda3/envs/aiim/bin/python

# Track A — Standalone Tabular Reproduction (no raw DICOM or NPZ cache required; ~90s):
# Reproduces 10 core + 6 appendix + 5 audit-sensitivity models, runs shuffled-row invariance
# & pure-NumPy/SciPy JSON reconstruction (<1e-10 Gy), and writes solver diagnostics.
"$PY" audit-code/scripts/reproduce_geometry_baselines.py --base-dir . --out-dir evaluation

# Track B — Full End-to-End Raw DICOM + Literature Extensions Pipeline (run in order!):
# B1. Generate synthetic/IBSI/negative controls, 242-lineage, C++/ITK Plastimatch 1.10.0
#     & pydicom dose audit, coherent v2 feature table, and hashed NPZ cache (~145s; pass --skip-plastimatch if absent):
"$PY" audit-code/scripts/audit_geometry_dose_validation.py --base-dir . --cache-dir /path/to/cache --out-dir .

# B2. Run Petit/Vaniqui/Landers population curves, Wu/Wang + Nested-K retrieval, 24+ ablations,
#     coherent v2 ladder, matched-target subvoxel sensitivity & Holm-adjusted stats (~140s):
"$PY" audit-code/scripts/run_geometry_literature_extensions.py --base-dir . --cache-dir /path/to/cache --out-dir evaluation

# B3. Re-extract VS-SEG-236 Union/c/d from raw DICOM across v1 & v2 and export VS-SEG-050 walkthrough (~40s):
"$PY" audit-code/scripts/build_representative_cases_and_audit.py --base-dir . --out-dir evaluation

# B4. Re-render all 6 publication figures (~8s; requires raw TCIA DICOMs for Figs 2 & 6A):
"$PY" audit-code/scripts/generate_geometry_baseline_figures.py --base-dir . --out-dir visualization/figures_geometry_baseline
```

Interactive verification notebook: [notebooks/geometry_baseline_reproduction.ipynb](../notebooks/geometry_baseline_reproduction.ipynb) runs **LIVE fits** for `B0..G3`, leak-free `H_Hybrid_Falloff_ElasticNet_CrossFit`, `Nested_Cum_Selector_ENet`, `Cum_4 vs Cum_5 (+Vol)`, and standalone JSON reconstruction alongside clearly labeled **`[LOADED AUDIT ARTIFACT]`** summaries from `evaluation/` and `datasets/`. Execute cleanly via `nbclient` on the `aiim` kernel with `0` errors.

---

## 3. Rules for Neural Network & Multimodal Comparisons (Bobby & Lee)

1. **Match patients and folds identically.** Join your out-of-fold (`OOF`) predictions on `patient` against `evaluation/geometry-baseline-oof-142.csv` (`fold` `0..4`). Any model trained with a different split or subset cannot compare directly on pooled `MAE`.
2. **Enforce inner-fold tuning only.** If you scale tabular features, tune learning rates, pick early-stopping checkpoints, or select hyperparameters, do so strictly inside the ~113 training patients of each outer fold (`StandardScaler` inside `GridSearchCV`, never fitted across all 142 patients).
3. **Compare paired OOF errors directly against the right baseline rung:**
   - **Does deep learning learn more than simple proximity?** Compare paired OOF `|y - y_hat|` against `B1_Linear_Dist_Rx` (`0.7908 Gy`) and `B3_Falloff_Curve` (`0.7202 Gy`).
   - **Does deep learning extract signal beyond engineered tabular geometry?** Compare paired two-sided Wilcoxon signed-rank tests (plus bootstrap 95% CIs on `MAE`) against frozen `G2_ElasticNet_Geom` (`0.6167 Gy`), `G3_GPR_Geom` (`0.6211 Gy`), and strictly nested feature selection `Nested_Cum_Selector_ENet` (`0.6350 Gy`). Treat fixed-subset `Cum_5` (`0.6002 Gy`) as a mechanistic ablation showing the volume jump rather than an independently selected out-of-fold reference.
   - **Does MRI intensity add information?** Compare MRI-containing models against pure-geometry models under the identical loss, architecture, seeds, and folds before claiming MRI intensity benefit.
4. **Never train downstream stackers on held-out `OOF` columns incorrectly.** When combining deep representations with tabular features (`G2`), generate inner cross-fitted out-of-fold CNN features inside each outer training split (`4`-fold inner CV within the ~113 training patients), or train the linear residual head directly inside the outer training fold. Feeding outer test `OOF` predictions into another cross-validated model over the full `n = 142` cohort leaks fold boundaries.
5. **Report full clinical & subgroup diagnostics.** Alongside overall pooled `MAE`, report `RMSE`, `R^2`, `Near (<2 mm)` / `Mid (2–4 mm)` / `Far (>=4 mm)` `MAE`, and `>4 Gy` ranking (`AUROC`, `AUPRC`) vs operating sensitivity/specificity strictly using `p > 4.0 Gy` (matching `gt4 = (y > 4.0)`). Never drop or clip `VS-SEG-009` (`0.0083 mm^2` stray polygon), `VS-SEG-128` (`0.032 mm`), or `VS-SEG-236` silently; if running a cleaned geometry/label sensitivity (`datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`, `Cochlea_c` vs `Cochlea_d`, or sub-voxel `0.25 mm` target), label it as a versioned sensitivity run alongside the frozen benchmark (`see Section 7` in [geometry-baseline-independent-audit-and-acceptance.md](geometry-baseline-independent-audit-and-acceptance.md) for runnable Python snippets).
