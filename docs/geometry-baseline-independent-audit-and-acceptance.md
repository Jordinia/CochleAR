---
id: GK-AUDIT-GEO-BASELINES-2026-12-17
type: audit-report
course: Artificial Intelligence and Intelligent Medicine
course_number: CommE5064
semester: 2026-fall
created: 2026-12-17
status: accepted-with-caveats
audited_commit: c0f56e3ff889205dd9f5c67a3bf53614ffcb31e9
historical_reference_commit: 9fbc3f49aceb18c04866cdb15043738222a94678
benchmark_version: frozen_v1_clean142_20261216
audit_version: audit_v2_20261217
tags:
  - aiim
  - gamma-knife
  - vestibular-schwannoma
  - geometry-baselines
  - independent-audit
---

# Independent Adversarial Audit and Acceptance of the AIIM Geometry Benchmark

**Project:** NTU AIIM (CommE5064) Group 4 — anatomy-conditioned mean cochlear dose prediction in Gamma Knife radiosurgery for vestibular schwannoma (`TCIA Vestibular-Schwannoma-SEG`, `n = 142`).  
**Audited Baseline Pin:** Immutable commit `c0f56e3ff889205dd9f5c67a3bf53614ffcb31e9` (`2026-12-16 23:07:30 +0800`), evaluated against the frozen Dec 16 CNN/classical benchmark commit `9fbc3f49aceb18c04866cdb15043738222a94678` and initial geometry release `854686bde143c41d519ca27a014282895e28875c`.

---

## 1. Executive Acceptance Verdict (Five Separated Levels)

Passing checks at one methodological level does not validate other levels. The benchmark is therefore judged across five separate acceptance gates after remediating reproducible implementation defects without altering the frozen `v1` historical baseline CSVs:

| Acceptance Level | Verdict | Summary of Empirical Basis | Mandatory Qualification / Caveat |
| :--- | :--- | :--- | :--- |
| **1. Source & Label Integrity (Gate A)** | **PASS** | `242/242` DICOM subjects reconciled with zero fallback series and `0` frame-of-reference or SOP-chain failures; `0` out-of-bounds dose queries across `142` clean cases; `0` `OR`-vs-`XOR` or Matplotlib-vs-`skimage` rasterization discrepancies; fresh `plastimatch 1.10.0` `MAE = 0.000003 Gy` (`max 0.000021 Gy`, cochlea Dice `1.000000`); pure `pydicom` PS3.3 `MAE = 0.000000 Gy` (`max 0.000001 Gy`); deduplicated `VS-SEG-236` `0.25 mm` sub-voxel overlap (`1,664` pts, `2.3454 Gy`) and raw-DICOM dual-ROI sensitivity `<= 0.00128 Gy`. | Two zero-voxel stray `RTSTRUCT` polygons exist in `v1`: `VS-SEG-009` (`0.0083 mm^2` `tv poly[6]`) and `VS-SEG-020` (`0.228 mm^2` `Cochlea poly[0]`). `VS-SEG-236` carries dual ROIs (`Cochlea_c \| Cochlea_d`). |
| **2. Geometry Measurement Accuracy (Gate B)** | **PASS WITH `v1`-vs-`v2` CAVEAT** | `50/51` synthetic analytical, `IBSI-1` phantom (`10/10` after `ddof=1` covariance fix), DICOM PS3.3 (`S8a–e`), and negative-control (`N1–N6`, `S9a–c`) tests pass. Sample covariance (`ddof=1`) makes `TDIC / tv_pca1_mm` exact (`4.0000`). Full coherent spacing-aware `v2` Signed-EDT + IBSI feature extraction resolves `VS-SEG-009` (`min_dist_mm` `0.0420 -> 2.3916 mm`). | Un-widened coarse `0.5 x 0.5 x 1.0 mm` `S2_overlapping_spheres ovh_0mm` misses continuous lens tolerance by `-0.0204` (`0.1588` vs `0.1793`, passing at `0.25 mm` resolution). `YEKZ` voxel counting inflates small cochleas by `+7.09%`. Compare `v1` models only against `v1`, and `v2` against `v2`. |
| **3. Numerical Reproducibility (Gate C)** | **PASS** | Live refits match `30/30` saved arrays in `classical_v2_oof_142.csv` and `phase2_master_oof_142.csv` within `1.537e-13 Gy`. Row-shuffled invariance is `0.000e+00 Gy`. Standalone NumPy/SciPy reconstruction from [geometry-baseline-fold-parameters-full.json](../evaluation/geometry-baseline-fold-parameters-full.json) reproduces all linear, `B2`, `B3`, and `G3_GPR` OOF predictions within `7.949e-14 Gy`. Clean-room Track A (`0.000e+00 Gy`) and Track B (`0.000e+00` across non-Plastimatch CSVs) match bit-exactly. | Two Fold-1 `ElasticNet` convergence warnings (`tol=1e-4`) shift `G2` by `0.000027 Gy` and vanish at `tol=1e-6, max_iter=50000`. Legacy `H_Hybrid_Falloff_ElasticNet` (`0.6163 Gy`) leaks in-sample `B3` residuals; use fold-contained `H_Hybrid_Falloff_ElasticNet_CrossFit` (`0.6132 Gy`). Classification uses strict `p > 4.0 Gy` (`0` boundary ties). |
| **4. Unbiased Internal Evaluation (Gate D)** | **PASS WITH FINITE-SAMPLE CAVEATS** | Held-out Fold-0 `+100 Gy` target perturbation yields `0.000 Gy` diff across population curves and retrieval, verifying strict fold isolation. Inner-LOO tuned `Wu Nested-K` (`0.6570 Gy`), `Landers 1D SVDL` (`0.7303 Gy`), `Compact_4Feat` (`0.6468 Gy`), `Cum_5 vs Cum_4` (`0.6002` vs `0.7498 Gy`, `p = 0.000051`), and 7-test Holm-corrected LOGO (`Vol` drop `+0.0747 Gy`, `p_holm = 0.00267`) quantify mechanism rigorously. | On `n = 142` 5-fold CV, correlated training overlap yields wide `±0.095 Gy` 95% CIs (`Varoquaux 2018`). Under Holm correction, top tabular geometry models (`G2`, `G2b`, `G3`, `H_CrossFit`, `Nested_Cum_Selector_ENet`), `Wu Nested-K`, and the 3D CNN / fusion models are statistically indistinguishable. Fixed-subset `Cum_5` (`0.6002 Gy`) is mechanistic evidence rather than an unbiased outer benchmark (`Nested_Cum_Selector_ENet = 0.6350 Gy`). |
| **5. Clinical Interpretability & Packaging (Gate E)** | **PASS WITH SCOPE BOUNDARIES** | Repaired 15 malformed CSV lines and 9 citation/field errors in [geometry-baseline-literature-matrix.csv](../evaluation/geometry-baseline-literature-matrix.csv) (`38 x 19`, `0` NaN cells), fixed 4 dictionary entries, regenerated all 6 figures visually clean, and executed [notebooks/geometry_baseline_reproduction.ipynb](../notebooks/geometry_baseline_reproduction.ipynb) with `0` errors on `aiim`. | Models estimate historical institutional planned `Dmean` (`2012–2018` Leksell GammaPlan PFX practice). Predictions establish neither deliverable shot parameters nor minimum physically achievable sparing or clinical hearing outcomes. |

---

## 2. Audited Baseline Pin, Frozen Checksums & Software Environment

All four historical reference artifacts remain bit-for-bit identical to immutable commit `c0f56e3ff889205dd9f5c67a3bf53614ffcb31e9`. Audit corrections and expanded diagnostics live strictly in versioned `geometry-audit-v2-*` CSVs, [datasets/geometry_features_v2_coherent_edt_ibsi_142.csv](../datasets/geometry_features_v2_coherent_edt_ibsi_142.csv), [evaluation/geometry-baseline-comparison.csv](../evaluation/geometry-baseline-comparison.csv) (retaining original columns alongside leak-free/strict-tolerance rows), and [evaluation/geometry-benchmark-manifest.json](../evaluation/geometry-benchmark-manifest.json).

### 2.1 Immutable Checksums

| Artifact | Role | Exact SHA-256 Digest | Status vs `c0f56e3` |
| :--- | :--- | :--- | :--- |
| [datasets/patient_feature_inventory_142.csv](../datasets/patient_feature_inventory_142.csv) | Frozen `v1` 142-pt feature & split table | `e5887d4b85564409feb1678fe6d1345559fe2ca402c6950d496c92c2f1c06ee9` | Unchanged (frozen) |
| [datasets/cohort_ledger_242.csv](../datasets/cohort_ledger_242.csv) | Frozen 242-pt inclusion/exclusion ledger | `4da858b0e885b3f4eba09f5f08c3867f0c1efc14c04bb76c3882375306362581` | Unchanged (frozen) |
| [evaluation/classical_v2_oof_142.csv](../evaluation/classical_v2_oof_142.csv) | Frozen Dec 16 classical OOF predictions | `db0e45d8aafa16c88c985c29f257b5db5582e08677c2dc5fc11e563019cd0494` | Unchanged (frozen) |
| [evaluation/phase2/phase2_master_oof_142.csv](../evaluation/phase2/phase2_master_oof_142.csv) | Frozen 50-model CNN & classical benchmark OOF predictions | `6710320e433584dddf3ca1b56cdf35957a738f13ffdb11a7a22966883cc60a2f` | Unchanged (frozen) |
| `cochlea_voxel_pairs_142.npz` (external local cache) | Hash-verified 3D voxel `d(v)` + `dose(v)` cache | `f404f804bd1d130ed402b0d8625f129385a247bd5af2c80f05cdaeb995c9a025` | Regenerated & SHA-checked |

### 2.2 Pinned Environment & Clean-Room Reproduction

Executed with `/home/jordinia/miniconda3/envs/aiim/bin/python`:

- **Runtime versions:** Python `3.11.17`, NumPy `2.3.0`, pandas `3.0.6`, SciPy `1.17.1`, scikit-learn `1.9.1`, LightGBM `4.7.0`, pydicom `3.0.2`, SimpleITK `2.5.6`, scikit-image `0.26.0`, matplotlib `3.11.2`, Plastimatch `1.10.0`.
- **Clean-room Track A (isolated temp `--out-dir`):** Standalone tabular reproduction of `reproduce_geometry_baselines.py` matched all `30` columns across `classical_v2_oof_142.csv` and `phase2_master_oof_142.csv` plus all extended columns in `geometry-baseline-oof-142.csv` with `max_diff = 0.000e+00 Gy`.
- **Clean-room Track B (isolated cache + `--skip-plastimatch`):** Full pipeline (`audit_geometry_dose_validation.py` -> `reproduce_geometry_baselines.py` -> `run_geometry_literature_extensions.py`) reproduced both feature tables (`geometry_features_validated_142.csv` and `geometry_features_v2_coherent_edt_ibsi_142.csv`) and all `10` deterministic evaluation CSVs across all non-Plastimatch columns with `max_diff = 0.000e+00`.

---

## 3. Severity-Ranked Findings Ledger

Findings below explicitly separate verified defects discovered in the audited `c0f56e3` code/artifacts from latent structural risks and prose/citation errors. Line numbers cite immutable `c0f56e3` sources prior to `audit-v2` remediation.

### 3.1 Verified Defects (Remediated in `audit-v2`)

| ID | Sev | `c0f56e3` Location & Function | Empirical Evidence & Mechanism | Impact on Metrics / Cohort | Remediation & Verification |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **D1** | **P0** | [evaluation/geometry-baseline-literature-matrix.csv](../evaluation/geometry-baseline-literature-matrix.csv) (`L1–39`) | `15` lines failed CSV quoting rules (`csv.reader` field count `17` or `50` vs header `18`); an unclosed quote in `ZouHastie2005_JRSSB` swallowed rows `36–37` into one record. | Broke standard pandas/CSV parsing unless using ad-hoc string heuristics. | Rebuilt strict RFC-4180 quoting (`19` columns incl. `verification_status`), filled explicit `"Not applicable"` strings; verified `pd.read_csv` reads `(38, 19)` with `0` NaN cells. |
| **D2** | **P0** | [patient_feature_inventory_142.csv](../datasets/patient_feature_inventory_142.csv) (`VS-SEG-009` `min_dist_mm`) & raw `RTSTRUCT` | Zero-voxel stray polygon scan across all `142` cases found `18` sub-`1 mm^2` polygons, two producing `0` mask voxels: `VS-SEG-009` (`tv poly[6]`, `10` pts, `0.0083 mm^2` inside cochlea at `z = -30.643 mm`) and `VS-SEG-020` (`Cochlea poly[0]`, `0.228 mm^2`). | Collapsed `VS-SEG-009` `v1` vertex `min_dist_mm` to `0.0420 mm` vs coherent EDT `2.3916 mm` (`2.0508 mm` exact mesh), inflating `v1 G2` OOF prediction (`4.3865` vs `3.0543 Gy` in `v2`; abs error `0.7937 -> 0.5385 Gy`). | Preserved frozen `v1`; built [geometry_features_v2_coherent_edt_ibsi_142.csv](../datasets/geometry_features_v2_coherent_edt_ibsi_142.csv) from rasterized spacing-aware Signed-EDT (`v1` excl. `VS-SEG-009` reported alongside `v2`). |
| **D3** | **P0** | [reproduce_geometry_baselines.py](../scripts/reproduce_geometry_baselines.py) (`H_Hybrid_Falloff_ElasticNet`, `L322–342`) | `B3_Falloff_Curve` fitted on all `tr` (`~113` pts) generated in-sample training residuals `y[tr] - b3(tr)`, leaking `B3` in-sample optimism into ElasticNet selection inside Fold `tr`. | Minor leakage distorted internal feature weights (`H_Hybrid` `MAE = 0.6163 Gy`). | Preserved `H_Hybrid` for reproduction; added fold-contained `H_Hybrid_Falloff_ElasticNet_CrossFit` (`4`-fold inner `B3` OOF residuals, `0.6132 Gy`, `R^2 = 0.3900`) and `H_InnerOOFResid` (`0.6142 Gy`). |
| **D4** | **P1** | [audit_geometry_dose_validation.py](../scripts/audit_geometry_dose_validation.py) (`subvoxel_cochlea_lps_points`, `L249–256`) & [build_representative_cases_and_audit.py](../scripts/build_representative_cases_and_audit.py) (`L216–220`) | Multi-ROI sub-voxel `np.vstack` double-counted `1,664` overlapping `0.25 mm` grid points in `VS-SEG-236` (`Cochlea_c \| Cochlea_d`); representative sensitivity script hard-coded `2.2602/2.5283 Gy` and skipped non-volume features. | Double-counted `1,664` overlapping `0.25 mm` points (`5,286 -> 3,622` unique pts; `13,381` removed from `28,123` unique at `0.125 mm`) and misstated full feature invariance. | Deduplicated `subvoxel_cochlea_lps_points` over physical voxel tuple (`VS-SEG-236 = 2.3454 Gy`, `S9b` unit check passes); re-extracted all `19` features from raw DICOM for `Union`, `Cochlea_c`, and `Cochlea_d` across `v1`/`v2` (`max \|delta\| = 0.00128 Gy`). |
| **D5** | **P1** | [audit_geometry_dose_validation.py](../scripts/audit_geometry_dose_validation.py) (`ibsi_mesh_features`, `L361`) | Computed `np.cov(centered.T, ddof=0)` instead of IBSI sample covariance (`ddof=1`). | Systematic downward bias on small meshes (`TDIC / tv_pca1_mm = 3.9993`). | Changed to `ddof=1`; verified all `10/10` IBSI-1 digital phantom checks (`S0`) pass within consensus tolerances and `TDIC / tv_pca1_mm = 4.0000`. |
| **D6** | **P1** | [reproduce_geometry_baselines.py](../scripts/reproduce_geometry_baselines.py) (`L393`) & [run_geometry_literature_extensions.py](../scripts/run_geometry_literature_extensions.py) (`L73`) | Used `p >= 4.0` to compute sensitivity/specificity against `gt4 = (y > 4.0)`. | Inconsistent operator at threshold `4.0 Gy` (zero actual predictions fell on `4.0` here, but latent bug). | Standardized both scripts and [geometry-benchmark-manifest.json](../evaluation/geometry-benchmark-manifest.json) to strict `p > 4.0 Gy`. |
| **D7** | **P1** | [reproduce_geometry_baselines.py](../scripts/reproduce_geometry_baselines.py) (`enet_pipe`, `L277–284`) | `ElasticNet(tol=1e-4, max_iter=10000)` emitted `2` `ConvergenceWarning`s in Fold 1 (`G2` dual gap `1.03e-4`, `H_Hybrid`); `G2b` optimized `r^2`/normalized-Rx loss without logging Gy-space scorer equivalence; JSON saved only rounded linear coefs without `StandardScaler` means/stds or `G3_GPR` kernel params. | Raised solver ambiguity and prevented standalone `GPR` / `G1` / `G2` reconstruction from JSON. | Logged solver diagnostics in [geometry-audit-v2-solver-diagnostics.csv](../evaluation/geometry-audit-v2-solver-diagnostics.csv); verified `StrictTol` (`tol=1e-6, max_iter=50000`, `0` warnings, `0.000027 Gy` MAE delta) and `GyScorer` (`0.0000 Gy` diff); exported full-precision JSON reproducing all models `<= 7.949e-14 Gy`. |
| **D8** | **P1** | [run_geometry_literature_extensions.py](../scripts/run_geometry_literature_extensions.py) (`L261–283`) & [generate_geometry_baseline_figures.py](../scripts/generate_geometry_baseline_figures.py) (`L542–543`) | Mixed spacing-aware Signed-EDT (`dth_mean_mm`, `ovh_1..5`) with `v1` vertex `min_dist_mm`, `tv_max_diam_mm` bbox diag, and negative-clipping `np.log(1 + max(x, 0))`; Fig 6B concatenated `edt_signed_ovh_0mm` with `v1` polygon `ovh_1..10mm`. | Created `ovh_0mm > ovh_1mm` curve discontinuity on overlapped contours (`VS-SEG-128`) and confounded `v1` vs `v2` sensitivity MAE (`0.6208` mixed vs `0.6327 Gy` coherent `v2`). | Separated `Legacy_Partial` (`0.6208 Gy`) from pure coherent `v2` (`datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`, `G2 = 0.6327`, `G2b = 0.6263`, `G3 = 0.6241 Gy`); switched Fig 6B to pure `v2` Signed-EDT OVH (`0..10 mm`). |
| **D9** | **P1** | [audit_geometry_dose_validation.py](../scripts/audit_geometry_dose_validation.py) (`L73–156`, `build_mr_affine_pydicom`, `load_rtdose_interpolator_pydicom`, `series_dirs_by_tag`) | Silent fallback to first sorted `RTSTRUCT`/`RTDOSE`, median slice spacing without linearity residual checks, single Option-A `GFOV` assumption, and silent `fill_value=0.0` on out-of-bounds dose samples. | Could silently select wrong series, accept non-uniform `GFOV`, or mask out-of-grid points as `0 Gy`. | Replaced with strict `242`-subject UID/FOR/SOP verification (`0` fallbacks), PS3.3 Option A / Option B / non-uniform `GFOV` support, max slice residual logging (`0.0 mm`), and explicit `co_oob_count` / `tv_oob_count` assertions (`0 / 0`), verified by synthetic `S8a–e`, `N4`, `N6`. |
| **D10** | **P2** | [run_geometry_literature_extensions.py](../scripts/run_geometry_literature_extensions.py) (`L34, 175, 370, 399–400`) & [generate_geometry_baseline_figures.py](../scripts/generate_geometry_baseline_figures.py) (`L211, 512, 444`) & [reproduce_geometry_baselines.py](../scripts/reproduce_geometry_baselines.py) (`L36–38, 192–193, 470`) | Hard-coded scratch cache path; unguarded `df.iloc` merge without patient assert; `0.5 mm` SVDL plotted Fold-0 only without bin support counts; logged `2/10` Wu neighbors; `oof` initialized to `0.0` instead of `NaN`; silent `LGBMRegressor=None`; Fig 2/6A assumed axis-aligned MR + half-pixel-shifted `imshow` extents + unweighted polygon centroids; Fig 5C hard-coded `6.404`; stale `geometry-baseline-extended-oof-142.csv`. | Fragile non-portable execution, silent partial-fit masking risk, visual `~0.2 mm` MRI contour offset in figures, and incomplete retrieval audit trail. | Parameterized CLI flags (`--cache-dir`, `--out-dir`), added exact patient/fold merge asserts, `NaN` OOF initialization + completeness assertions, required `LightGBM`, logged all `k=10` neighbors and all-fold bin support counts, fixed half-pixel `[xc[0]-dx/2, ...]` extents, dynamic Fig 5C title, and regenerated unified `geometry-baseline-extended-oof-142.csv`. |

### 3.2 Latent & Structural Risks (Documented, Inherent to Problem or Cohort)

1. **Small-ROI staircase and lens discretization (`S2_overlapping_spheres ovh_0mm`, `YEKZ`):** On `0.5 x 0.5 x 1.0 mm` grids (`277` voxels), voxelized `ovh_0mm` underestimates the exact analytical sphere-lens overlap by `-0.0204` (`0.1588` vs `0.1793`), passing only at `0.25 mm` resolution (`0.1744`, `S2_overlapping_spheres_fine025`). Across `142` clinical cochleas (`mean 58` voxels on T1), voxel summation `YEKZ` (`0.0458 cc`) exceeds `IBSI RNU0` surface mesh volume (`0.0431 cc`) by `+7.09%`.
2. **Parametric curve boundary saturation (`B3_Falloff_Curve`):** Across all `5` outer folds, the lower asymptote/amplitude bound `a <= 1.15` (`ub=[0]`) activates in `solver-diagnostics.csv`, capping asymptotic normalized dose at `1.15 * Rx`.
3. **Finite-sample variance across `n = 142` 5-fold CV (`Varoquaux 2018`):** Fold-to-fold standard deviation across `28–29`-patient test splits (`~0.03–0.08 Gy`) underestimates true out-of-sample error bars (`~±0.095 Gy` 95% bootstrap CI), and `Wu Nested-K` (`0.6570 Gy`) confirms fixed `k = 10` (`0.6441 Gy`) had `0.0129 Gy` post-hoc selection optimism.

### 3.3 Unsupported Prose, Dictionary & Citation Claims (Verified & Fixed)

- **Dictionary & prose inaccuracies corrected:** Updated [geometry-feature-dictionary-validated.csv](../datasets/geometry-feature-dictionary-validated.csv) where `anat_overlap_vox` falsely claimed `"always 0"` (`VS-SEG-128 = 1`), `fold` omitted the `TSE` stratum (`n = 18`), `tv_max_diam_mm` (`bbox_diag`) was conflated with `IBSI L0JK`, `tv_extent_toward_coch_mm` listed an inverted unit vector `c_tv - c_co` (actual code uses `c_co - c_tv`), and `tv_lateral_lobe_frac` referenced cochlea rather than tumour centroid. Corrected `TDIC/tv_pca1` (`4.0000` with `ddof=1`), subvoxel bias/MAE (`+0.0062 / 0.0281 Gy`), and qualified `plastimatch` as C++/ITK contour-to-labelmap/`RTDOSE` conversion with SimpleITK voxel aggregation rather than a completely SimpleITK-free stack. Clarified that `Shin et al. (2026)`'s closed-source `dgi.oncosoft.io` volume shift (`0.881` vs `1.342 cc`) matches both `native_snap` and `shoelace_dz1mm` (`median 0.897 cc`, `VS-SEG-234 = 7.185–7.190 cc`) numerically without direct web-app source inspection.
- **Bibliographic errors repaired (`9` fixes verified via primary abstracts/full texts in `Q050–Q053`):** In [geometry-baseline-literature-matrix.csv](../evaluation/geometry-baseline-literature-matrix.csv), removed misattributed TCIA correlation `r = -0.130` (`Bojrab 2021` own clinical series), corrected `Petit 2012` OARs (`Rectum/Bladder` -> `Rectum`), `Vaniqui 2020` target/modality (`Cervix HDR brachytherapy` -> `Oropharyngeal VMAT/SIB`, `n = 80`), `Zhang 2024` scope (`20` vs `349` IO pts), `Sumer 2022` cochlea stats (`Dmax` median `5.60 Gy` across `234` VS plans), `Liu 2022` cohort (`26` vs `20`), and aligned columns across `Zhu 2011`, `Yuan 2012`, `Landers 2018`, `Saraiva 2020`, `Shiraishi 2015/2016`, and `Appenzoller 2012`.

---

## 4. Gate-by-Gate Quantitative Audit Evidence

### 4.1 Gate A — DICOM Lineage & Multi-Engine Target Dose Verification (`n = 242` / `n = 142`)

1. **242-subject cohort lineage ([geometry-audit-v2-dicom-lineage-242.csv](../evaluation/geometry-audit-v2-dicom-lineage-242.csv)):** `included = 142`, `no_cochlea_annotation = 94`, `meningioma_only_no_vs_tv = 2`, `modiolus_only = 2`, `t1_t2_rtdose_mismatch = 1` (`VS-SEG-001`), `rx_100_percent_scale_outlier = 1` (`VS-SEG-222`). All `242/242` pass Frame-of-Reference (`for_all_match=True`) and SOP-chain validation (`sop_chain_ok=True`). Across `142` clean cases: `dose_units = GY`, `dose_sum_type = PLAN`, `gfov_t1_mode = relative_opt_a`, `n_dose_refs = 1`, `max slice spacing residual = 0.0 mm`, `rx_gy` `{13.0: 120, 12.0: 22}`, `co_dmean_gy = 3.129 ± 1.072 Gy` (`26/142` strictly `> 4.0 Gy`), and `T1/T2` contours match raw `co_roi_names` (`Cochlea: 93`, `cochlea: 48`, `Cochlea_c;Cochlea_d: 1`) and `tv_roi_names` (`TV: 90`, `AN: 43`, `tv: 5`, `tumour/an/Rt AN/TvT1: 1` each).
2. **Multi-engine dose cross-check ([geometry-audit-v2-dose-validation-142.csv](../evaluation/geometry-audit-v2-dose-validation-142.csv)):**

| Dose Check vs Stored `co_dmean_gy` (`n = 142`) | Mean Bias (Gy) | MAE (Gy) | Max `|Diff|` (Gy) | Max-Diff Case | Mechanism Verified |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`plastimatch 1.10.0`** (`T1` CT-ref grid) | `+0.000001` | `0.000003` | `0.000021` | `VS-SEG-093` | Cochlea Dice `>= 1.000000` (`0` XOR vox); TV Dice `>= 0.999959` (`<= 2` XOR vox) |
| **Pure `pydicom` PS3.3 `RegularGridInterpolator`** | `+0.000000` | `0.000000` | `0.000001` | `VS-SEG-127` | `0/0` OOB queries (cochlea/TV); `0/0` OR-vs-XOR diff; `0` Matplotlib-vs-`skimage` diff |
| **`0.25 mm` sub-voxel deduped grid** (end-capped) | `+0.006175` | `0.028099` | `0.163015` | `VS-SEG-051` | `VS-SEG-236` deduplicates `1,664` shared points (`2.3454 Gy`; `2.3496` at `0.125 mm`; `2.2100` no caps) |
| **`T2` `RTSTRUCT` on `T2` `RTDOSE` vs `T1`** | `+0.008985` | `0.096229` | `1.149156` | `VS-SEG-128` | Extra inferior `T2` slice `k=22` (`z = -54.25 mm`, `46` vox, `3.523 Gy`) absent on `T1` (`6.926 -> 5.776 Gy`) |
| **`T2` `RTDOSE` sampled at `T1`-mapped cochlea** | `-0.001981` | `0.006731` | `0.263680` | `VS-SEG-236` | `VS-SEG-128` diff drops to `-0.016491 Gy`, isolating contouring boundary differences from registration |

### 4.2 Gate B — Synthetic Phantoms, IBSI-1 Suite, Negative Controls & `v2` Coherent Geometry

Across `51` automated verification checks ([geometry-audit-v2-measurement-validation.csv](../evaluation/geometry-audit-v2-measurement-validation.csv)), **`50/51` pass**: `10/10` `IBSI-1` digital phantom consensus metrics (`S0`: `RNU0 556.33` vs `556±4`, `YEKZ 592.0`, `C0JK 388.07`, `QCFX 0.8429`, `L0JK 13.115`, `TDIC 11.402`, `P9VJ 9.308`, `7J51 8.536`, `Q3CK 0.8163`, `N17B 0.7486`), `S1–S7` sphere/box/ellipsoid/anisotropy/SE(3)/LR-mirror checks, `S2_overlapping_spheres_fine025` (`ovh_0mm = 0.1744` vs `0.1793`), `S8a–e` DICOM Option A / Option B / non-uniform `GFOV` / oblique `IOP` / OOB counter, `S9a–c` hole-ring (`84` vs `100` vox), `2`-ROI dedup (`1,088` pts), single-voxel finite check, and all `6` expected failure negative controls (`N1–N6`: omitting Z spacing collapses `3.0 -> 0.8 mm`; swapping `x/y` shifts oblique dose by `+2.0 Gy`; omitting `DoseGridScaling` inflates `12 -> 4,800 Gy`; illegal GFOV & non-GY `DoseUnits` raise `ValueError`; broken laterality flips `+14 -> -14 mm`). Only coarse `0.5 x 0.5 x 1.0 mm` `S2_overlapping_spheres ovh_0mm` (`0.1588` vs `0.1793`, un-widened `tol=0.02`) remains flagged as an expected quantization note.

### 4.3 Gate C — Baseline Reproduction, Solver Diagnostics & Leak-Free Hybrids

| Model | Pool MAE (`Gy`) | 95% Boot CI | RMSE (`Gy`) | $R^2$ | AUROC `>4` | Sens / Spec `>4` | Audit Verification Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `B0_Median` | `0.7584` | `[0.640, 0.893]` | `1.1071` | `-0.0736` | `0.4587` | `0.000 / 1.000` | `<= 1.54e-13 Gy` vs frozen OOF |
| `B1a_Linear_DistOnly` | `0.7835` | `[0.689, 0.886]` | `1.0007` | `0.1230` | `0.7991` | `0.000 / 1.000` | `<= 1.54e-13 Gy` vs frozen OOF |
| `B1_Linear_Dist_Rx` | `0.7908` | `[0.699, 0.890]` | `1.0017` | `0.1212` | `0.8133` | `0.000 / 1.000` | `<= 1.54e-13 Gy` vs frozen OOF |
| `B2_Wang2020_OVH50` | `0.7493` | `[0.655, 0.853]` | `0.9691` | `0.1775` | `0.7981` | `0.115 / 0.966` | 10-start diff `<= 2.6e-4` (`<= 8.4e-5 Gy` pred) |
| `B2b_Wang2020_OVH50_NormRx` | `0.7467` | `[0.652, 0.845]` | `0.9628` | `0.1880` | `0.8084` | `0.115 / 0.966` | 10-start diff `<= 1.6e-4` |
| `B3_Falloff_Curve` | `0.7202` | `[0.624, 0.825]` | `0.9578` | `0.1964` | `0.8186` | `0.077 / 0.966` | `ub=[0]` active across 5 folds (`a=1.15`) |
| `G1_Ridge_Geom` | `0.6331` | `[0.540, 0.734]` | `0.8717` | `0.3345` | `0.8554` | `0.346 / 0.940` | Exact parity (`< 1e-13 Gy`) |
| `G2_ElasticNet_Geom` | `0.6167` | `[0.523, 0.717]` | `0.8534` | `0.3622` | `0.8591` | `0.346 / 0.948` | `2` Fold-1 warnings -> `0` in `StrictTol` (`0.61671`) |
| `G2b_ElasticNet_NormRx` | `0.6134` | `[0.522, 0.712]` | `0.8485` | `0.3695` | `0.8597` | `0.385 / 0.948` | `GyScorer` matches `StrictTol` to `0.000 Gy` |
| `G3_GPR_Geom` | `0.6211` | `[0.525, 0.722]` | `0.8606` | `0.3513` | `0.8561` | `0.346 / 0.922` | `active_bounds='none'` across Folds `0–4` |
| `G4_SVR` / `G5_LGBM` / `G6_HGBR` / `G7_RF` | `0.706–0.663` | `—` | `0.952–0.906` | `0.207–0.281` | `0.786–0.818` | `—` | All `4` non-linear baselines `< 1.54e-13 Gy` |
| `Nested_Cum_Selector_ENet` | `0.6350` | `[0.538, 0.733]` | `0.8804` | `0.3210` | `0.8471` | `0.346 / 0.940` | Selects `Cum_5` (`F0,2`), `Cum_6` (`F3,4`), `Cum_7` (`F1`) |
| `H_Hybrid_Falloff_ElasticNet` (legacy) | `0.6163` | `[0.525, 0.711]` | `0.8450` | `0.3746` | `0.8561` | `0.346 / 0.922` | In-fold `B3` residual leakage documented |
| **`H_Hybrid_Falloff_ElasticNet_CrossFit`** | **`0.6132`** | `[0.523, 0.706]` | **`0.8345`** | **`0.3900`** | `0.8578` | `0.385 / 0.922` | **Leak-free 4-fold inner `B3` residual (`audit-v2`)** |

![OOF parity, regime MAE comparison, and worked Fold-1 explanation for VS-SEG-050](../visualization/figures_geometry_baseline/fig5_error_calibration_and_worked_vsseg050.png)

### 4.4 Gate D — Literature Extensions, Ablations, Coherent `v2` & Paired Statistics

- **Literature dose-distance & retrieval ([geometry-population-falloff-results.csv](../evaluation/geometry-population-falloff-results.csv), [geometry-ovh-retrieval-results.csv](../evaluation/geometry-ovh-retrieval-results.csv)):** Population-median `Landers_SVDL_VoxelMedian_NormRx_1mm` reaches `0.7303 Gy` (`0.7297 Gy` at `0.5 mm`), outperforming `Petit_PopMean_NormRx_1mm` (`0.7366 Gy`) and `Vaniqui_PopMedian_NormRx_1mm` (`0.7508 Gy`, `[P25, P75]` empirical coverage `0.500`). Case retrieval requires volumetric size: `Retrieval_Wu_OVH_DTH_Vol_k10 = 0.6441 Gy`, while strict inner-LOO `k`-selection (`Wu_NestedK`, inner $k \in \{15, 15, 5, 7, 15\}$) yields `0.6570 Gy`.
- **Structural feature-group ablations & Holm statistics ([geometry-feature-group-ablation.csv](../evaluation/geometry-feature-group-ablation.csv), [geometry-audit-v2-paired-stats.csv](../evaluation/geometry-audit-v2-paired-stats.csv)):** Single groups cannot break `0.734 Gy` (`Single_Rx 0.8017`, `Single_TVVol_Only 0.7613`, `Single_CochVol_Only 0.8038`, `Single_OVH 0.7345 Gy`). Combining proximity and tumour volume produces the sole statistically significant discrete jump: **`Cum_4` (`0.7498 Gy`) -> `Cum_5 (+Vol)` (`0.6002 Gy`)**, delta `-0.1496 Gy` (`95% CI [-0.222, -0.081]`, Wilcoxon `p = 0.000051`), echoed by `Compact_4Feat` (`0.6468 Gy`) and 7-test Holm-corrected LOGO (`LOGO_Drop_Vol = +0.0747 Gy`, `p_raw = 0.000381`, `p_holm = 0.002670`; all other six drops `p_holm = 1.000`). Adding IBSI morphology and `tv_lateral_lobe_frac` yields `0.6042 Gy` (`LegacyBbox`) / `0.6071 Gy` (`Coherent v2`).
- **Coherent `v2` sensitivity & `VS-SEG-236` / `0.25 mm` sub-voxel refit ([geometry-audit-v2-coherent-comparison.csv](../evaluation/geometry-audit-v2-coherent-comparison.csv), [geometry-audit-v2-vsseg236-full.csv](../evaluation/geometry-audit-v2-vsseg236-full.csv)):** On coherent spacing-aware `v2` Signed-EDT + IBSI features, `G2 = 0.6327 Gy`, `G2b = 0.6263 Gy`, `G3_GPR = 0.6241 Gy`, and `H_CrossFit = 0.6344 Gy`; `VS-SEG-009` error drops from `0.7937 Gy` (`v1 G2`) to `0.5385 Gy` (`v2 G2`) and `0.3089 Gy` (`v2 G3`), while `v2_G2b vs v2_B1` (`-0.1673 Gy`, `p_holm = 0.000053`) confirms conclusion stability. Re-fitting against the `0.25 mm` sub-voxel target uniformly shifts MAEs down by `-0.0040` to `-0.0069 Gy` (`B1 = 0.7839`, `G2 = 0.6124`, `G2b = 0.6094`, `G3 = 0.6154`, `H_CrossFit = 0.6084 Gy`). Substituting `Cochlea_c` or `Cochlea_d` for `Union` in `VS-SEG-236` changes cohort OOF MAE by at most `0.00128 Gy` across all tested `v1` and `v2` models.

![Cohort OVH mechanics, VS-SEG-050 retrieval profile, and correlation heatmap](../visualization/figures_geometry_baseline/fig6_geometry_mechanics_ovh_and_retrieval.png)

---

## 5. Impact on 3D CNN, Transfer Learning, and Hybrid Conclusions

Mapping audit findings onto [phase2_master_comparison_142.csv](../evaluation/phase2/phase2_master_comparison_142.csv) determines which earlier 3D CNN and fusion claims stand unchanged and which require sharper wording:

| Deep Learning / Fusion Model | Frozen `v1` MAE (`Gy`) | 95% CI (`Gy`) | $R^2$ | AUROC `>4` | Audit Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Fuse_Eq_F4_D1Ens` | `0.5761` | `[0.491, 0.670]` | `0.4399` | `0.8979` | Post-hoc equal-weight ensemble (`p = 0.143` vs `G2`); small-sample CV gain unconfirmed vs tabular. |
| `Fuse_Eq_ENet_D1Ens` | `0.5834` | `[0.494, 0.680]` | `0.4158` | `0.8853` | Same small-sample pairing qualification (`p = 0.166` vs `G2`). |
| `D1_masks_tvsdm_s42` | `0.5873` | `[0.498, 0.683]` | `0.4268` | `0.8455` | Single-seed ablation (`p = 0.828` vs `G2`), within finite-sample CV variance (`±0.09 Gy`). |
| `F4_Geom_InterfaceMRI` | `0.6059` | `[0.519, 0.698]` | `0.4134` | `0.8830` | Competitive compact MRI-interface CNN (`p = 0.383` vs `G2`). |
| `D1_1mm_geom_ens3seeds` | `0.6085` | `[0.515, 0.713]` | `0.3548` | `0.8722` | Geometry CNN ensemble matches frozen tabular geometry (`p = 0.649` vs `G2`). |
| `H1_1mm_geom_hybrid_s42` / `_ens` | `0.6131` / `0.6156` | `[0.524, 0.708]` | `0.402` / `0.404` | `0.832` / `0.839` | Nearly identical to leak-free `H_Hybrid_Falloff_ElasticNet_CrossFit` (`0.6132 Gy`, `R^2 = 0.3900`). |
| `M2_1mm_med3d_official_frozen_ens3` | `0.6135` | `[0.525, 0.709]` | `0.3816` | `0.8521` | Frozen MedicalNet ties `G2b_ElasticNet_NormRx` (`0.6134 Gy`, `p = 0.786`). |
| `D1_1mm_geom_s42` | `0.6219` | `[0.529, 0.730]` | `0.3169` | `0.8594` | Single-seed CNN sits directly between `G2` (`0.6167`) and `G3_GPR` (`0.6211 Gy`). |

**Net assessment of 3D CNN and fusion findings:**
1. **Classical vs CNN parity remains valid:** Correcting `H_Hybrid` leakage yields `H_CrossFit = 0.6132 Gy`, matching `H1_1mm_geom_hybrid_s42` (`0.6131 Gy`) and `G2b` (`0.6134 Gy`). Even if `D1_1mm_geom_ens3seeds` (`0.6085 Gy`) or `Fuse_Eq_F4_D1Ens` (`0.5761 Gy`) achieves lower point MAE than coherent `v2` tabular regression (`0.6241–0.6327 Gy`), all single-cohort differences sit well inside `±0.095 Gy` 5-fold bootstrap error bars.
2. **Matched definitions and targets are mandatory:** Because CNNs operate natively on rasterized MRI/mask tensors rather than raw `RTSTRUCT` vertices, `D1` is not susceptible to `VS-SEG-009`'s stray `0.0083 mm^2` polygon vertex bug, whereas frozen `v1` tabular `G2` is (`0.7937` vs `0.5385 Gy` error in `v2`). Any future neural-vs-classical benchmark should compare coherent `v2` voxel geometry (`G2b = 0.6263`, `G3 = 0.6241`) alongside frozen `v1`, on identical `0.25 mm` or `1.0 mm` targets.

---

## 6. Clinical Claim Boundaries & Grounded Wording

- **What this benchmark predicts:** Expected single-fraction historical planned whole-cochlea mean dose (`co_dmean_gy`) conditioned on pre-planning `T1/T2` tumour/cochlea geometry and prescription (`rx_gy`) inside the TCIA `VS-SEG` Gamma Knife Perfexion practice (`2012–2018`).
- **What this benchmark cannot establish:** It cannot prescribe optimal achievable dose sparing, synthesize deliverable Leksell GammaPlan shots or 8-sector collimator patterns (stripped in TCIA exports), predict individual sensorineural hearing preservation, or certify that a clinical plan exceeding expected `Dmean` by `+2.5 Gy` (such as `VS-SEG-050` at `6.404` vs `3.855 Gy`) was clinically inappropriate—because historical audiograms and target-vs-hearing trade-off notes are absent from the dataset.
- **Clinical basis of the `4.0 Gy` reference:** Retain `4.0 Gy` strictly as a literature planning reference for secondary flagging: the ISRS consensus (`Balossier et al., 2024`) issues a *weak* recommendation for `< 4 Gy` in intracanalicular tumours to support hearing preservation, UK stereotactic guidance (`Diez et al., 2022`) lists `< 4 Gy` as an *optimal* (not mandatory) mean-dose objective when tumour coverage allows, `Kano et al. (2009)` examined `<= 4.2 Gy` to the *central cochlea* (modiolus) rather than whole-cochlea mean dose, and `QUANTEC` (`Bhandare et al., 2010`) sets no single-fraction `4 Gy` whole-cochlea cutoff.

---

## 7. Bobby & Lee Team Handoff Contract

### 7.0 Which Dataset Version Should You Use (`v1` vs `v2`)?

- **`v1` (`datasets/patient_feature_inventory_142.csv`) — Original Frozen Table:** Used by all existing Dec 16 classical, 3D CNN, MedicalNet, and fusion runs (`phase2_master_oof_142.csv`). It mixes polygon-vertex `min_dist_mm` with densified-contour DTH/OVH, so `VS-SEG-009` shows `0.0420 mm` from a zero-voxel stray polygon.
- **`v2` (`datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`) — Fixed Coherent Table:** Built from one consistent 3D rasterized voxel pipeline (`Signed-EDT` + `IBSI-1` with `ddof=1`), resolving `VS-SEG-009` (`2.3916 mm`).
- **Rule of thumb:** Use **`v2`** as the clean geometry standard for new experiments and final claims, and keep **`v1`** as the frozen reference whenever comparing directly against the already-trained Dec 16 CNN/fusion OOF predictions without retraining all GPU runs.

### 7.1 Mandatory Benchmark Rules

1. **Separate frozen `v1` from coherent `v2` and sub-voxel targets:** Join OOF comparisons strictly on `patient` (`142`) and frozen `fold` (`0..4`) against [geometry-baseline-oof-142.csv](../evaluation/geometry-baseline-oof-142.csv). Report `v1` comparisons against `G2` (`0.6167 Gy`), `G2b` (`0.6134 Gy`), `G3_GPR` (`0.6211 Gy`), `H_CrossFit` (`0.6132 Gy`), and `Nested_Cum_Selector_ENet` (`0.6350 Gy`); report voxel-coherent comparisons against [geometry_features_v2_coherent_edt_ibsi_142.csv](../datasets/geometry_features_v2_coherent_edt_ibsi_142.csv) (`G3 = 0.6241`, `G2b = 0.6263`, `G2 = 0.6327 Gy`). Never drop `VS-SEG-009`, `VS-SEG-128`, or `VS-SEG-236` silently.
2. **Enforce fold-contained scaling and cross-fitted hybrids:** Fit scalers, feature selectors, `B3` empirical priors, and inner-CV hyper-parameters exclusively inside `tr` (~113 patients per fold). When residualizing or stacking base models with downstream tabular learners, generate base predictions via inner `k`-fold CV inside `tr` (never `y[tr] - base.predict(tr)` fitted on full `tr`).
3. **Use strict `p > 4.0 Gy` thresholding and Holm-adjusted paired tests:** Always define binary high-dose calls via `y_pred > 4.0` alongside threshold-free `AUROC` / `AUPRC`, `Near/Mid/Far` MAE strata, and paired bootstrap CI + two-sided Wilcoxon signed-rank tests with Holm multiplicity correction across planned comparisons.

### 7.2 Runnable Python Integration Snippets

**Snippet 1 — Verify frozen checksums and load coherent splits (`v1` & `v2`):**
```python
import hashlib
from pathlib import Path
import pandas as pd

ROOT = Path("20-courses/2026-fall/Artificial Intelligence and Intelligent Medicine/project/research/gamma-knife")
p_v1 = ROOT / "datasets/patient_feature_inventory_142.csv"
assert hashlib.sha256(p_v1.read_bytes()).hexdigest() == "e5887d4b85564409feb1678fe6d1345559fe2ca402c6950d496c92c2f1c06ee9"

df_v1 = pd.read_csv(p_v1).sort_values("patient").reset_index(drop=True)
df_v2 = pd.read_csv(ROOT / "datasets/geometry_features_v2_coherent_edt_ibsi_142.csv").sort_values("patient").reset_index(drop=True)
oof_ref = pd.read_csv(ROOT / "evaluation/geometry-baseline-oof-142.csv").sort_values("patient").reset_index(drop=True)
assert (df_v1["patient"] == oof_ref["patient"]).all() and (df_v1["fold"] == oof_ref["fold"]).all()
```

**Snippet 2 — Evaluate a new OOF prediction vector with strict `p > 4.0 Gy` & subgroup metrics:**
```python
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score

def eval_oof_candidate(y_true, y_pred, d_min, rx):
    err = np.abs(y_true - y_pred)
    gt4, pos = y_true > 4.0, y_pred > 4.0
    tp = int((gt4 & pos).sum()); fn = int((gt4 & ~pos).sum())
    tn = int((~gt4 & ~pos).sum()); fp = int((~gt4 & pos).sum())
    return {
        "mae_gy": float(err.mean()),
        "rmse_gy": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "r2": float(r2_score(y_true, y_pred)),
        "mae_near": float(err[d_min < 2.0].mean()),
        "mae_mid": float(err[(d_min >= 2.0) & (d_min < 4.0)].mean()),
        "mae_far": float(err[d_min >= 4.0].mean()),
        "auroc": float(roc_auc_score(gt4, y_pred)),
        "auprc": float(average_precision_score(gt4, y_pred)),
        "sens_gt4": tp / max(1, tp + fn),
        "spec_gt4": tn / max(1, tn + fp),
    }
```

**Snippet 3 — Paired bootstrap 95% CI, Wilcoxon signed-rank, and Holm adjustment across models:**
```python
import numpy as np
from scipy.stats import wilcoxon

def paired_compare(y, pred_cand, pred_ref, n_boot=2000, seed=42):
    dc = np.abs(y - pred_cand) - np.abs(y - pred_ref)
    rng = np.random.default_rng(seed)
    boots = [dc[rng.integers(0, len(dc), len(dc))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    stat = wilcoxon(np.abs(y - pred_cand), np.abs(y - pred_ref))
    return float(dc.mean()), (float(lo), float(hi)), float(stat.pvalue)

def holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    prev = 0.0
    for rank, idx in enumerate(order):
        prev = max(prev, min(1.0, (m - rank) * pvals[idx]))
        adj[idx] = prev
    return adj
```

**Snippet 4 — Leak-free inner cross-fitted residual hybrid template (replaces in-sample residuals):**
```python
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet

def fit_predict_crossfit_residual_fold(X_tr, y_tr, X_te, base_fit_fn, inner_k=4):
    skf = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=42)
    strata = (y_tr > 4.0).astype(int)
    base_inner_oof = np.empty_like(y_tr, dtype=float)
    for itr, ival in skf.split(X_tr, strata):
        base_inner_oof[ival] = base_fit_fn(X_tr[itr], y_tr[itr], X_tr[ival])
    resid_tr = y_tr - base_inner_oof
    scaler = StandardScaler().fit(X_tr)
    enet = ElasticNet(alpha=0.05, l1_ratio=0.3, tol=1e-6, max_iter=50000, random_state=42)
    enet.fit(scaler.transform(X_tr), resid_tr)
    base_te = base_fit_fn(X_tr, y_tr, X_te)
    return np.maximum(0.0, base_te + enet.predict(scaler.transform(X_te)))
```

**Snippet 5 — Standalone Fold-0..4 inference from `geometry-baseline-fold-parameters-full.json` (zero `scikit-learn` needed):**
```python
import json, numpy as np

params = json.loads((ROOT / "evaluation/geometry-baseline-fold-parameters-full.json").read_text())
def predict_enet_fold_json(fold_idx, x_row_dict):
    spec = params["G2_ElasticNet_Geom"][str(fold_idx)]
    x = np.array([x_row_dict[c] for c in spec["feature_names"]], dtype=float)
    z = (x - np.array(spec["scaler_mean"])) / np.array(spec["scaler_scale"])
    return float(max(0.0, spec["intercept"] + np.dot(z, np.array(spec["coef_scaled"]))))
```

---

## 8. Remaining Open Limitations & Pre-Presentation Checklist

1. **Single-center retrospective data (`n = 142`):** External validation on an independent Gamma Knife center or prospective patient cohort remains untested; 5-fold bootstrap error bars (`±0.095 Gy`) cannot distinguish tightly clustered `0.60–0.63 Gy` models.
2. **Missing clinical trade-off labels:** Neither baseline audiograms nor planner intent (`target conformity vs cochlear sparing`) exist in TCIA DICOM headers, bounding the irreducible error floor in `< 2 mm` abutment cases (`0.87–1.02 Gy` Near-regime MAE).
3. **Absent collimator hardware parameters:** Exported `RTPLAN` objects strip dynamic 8-sector collimator patterns (`4/8/16/Blocked`), preventing machine-deliverability checks on counterfactual low-dose predictions.
4. **Pre-presentation alignment:** Ensure every Dec 23 slide, table, and oral claim distinguishes between `v1` frozen metrics (`G2 = 0.6167`, `G2b = 0.6134`, `H_CrossFit = 0.6132`), coherent `v2` geometry metrics (`G2b = 0.6263`, `G3 = 0.6241`), mechanistic `Cum_5` ablation (`0.6002 Gy`), and nested-selected OOF performance (`Nested_Cum_Selector_ENet = 0.6350`, `Wu Nested-K = 0.6570 Gy`), without claiming superiority over human planners or clinical delivery feasibility.
