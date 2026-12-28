# Key Files & Cleanup Index

Quick map of the canonical files for the NTU AIIM Group 4 CochleAR project.

## Must Keep — Final Results & Live App

| Area | File | Why it matters |
| :--- | :--- | :--- |
| **Results summary** | [`baseline-and-testing-final-result-summary.md`](baseline-and-testing-final-result-summary.md) | Final tables for classical baselines (`v2`), 3D CNNs, MedicalNet, hybrids, and ablations |
| **Geometry audit** | [`geometry-baseline-independent-audit-and-acceptance.md`](geometry-baseline-independent-audit-and-acceptance.md) | Independent validation of DICOM lineage, doses, and classical baselines |
| **Reproduction guide** | [`geometry-baseline-reproduction-instructions.md`](geometry-baseline-reproduction-instructions.md) | Commands to reproduce Track A (tabular) and Track B (DICOM) benchmarks |
| **Canonical dataset** | [`../datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`](../datasets/geometry_features_v2_coherent_edt_ibsi_142.csv) | 142-patient coherent 19-feature geometry table used in the report and live app |
| **Cohort ledger** | [`../datasets/cohort_ledger_242.csv`](../datasets/cohort_ledger_242.csv) | 242 → 142 inclusion/exclusion audit (used for Table II in the report) |
| **Feature dictionary** | [`../datasets/geometry-feature-dictionary-validated.csv`](../datasets/geometry-feature-dictionary-validated.csv) | Definitions, units, and formulas for all geometry features |
| **Classical baselines (`v2`)** | [`../evaluation/geometry-audit-v2-coherent-comparison.csv`](../evaluation/geometry-audit-v2-coherent-comparison.csv) | Report Table III classical MAEs (`0.794` → `0.624 Gy`) |
| **Baseline paired stats** | [`../evaluation/geometry-audit-v2-paired-stats.csv`](../evaluation/geometry-audit-v2-paired-stats.csv) | Bootstrap CIs and Holm-adjusted p-values |
| **Deep learning summary** | [`../evaluation/dl_master_comparison_142.csv`](../evaluation/dl_master_comparison_142.csv) | 3D CNN (`D1`–`D6`), MedicalNet (`M1`–`M3`), and MRI ablation summary |
| **Deep learning OOF** | [`../evaluation/dl_master_oof_142.csv`](../evaluation/dl_master_oof_142.csv) | Per-patient out-of-fold predictions verified by `reproduce_geometry_baselines.py` |
| **Hybrid CNNs (`v2`)** | [`../evaluation/hybrid_v2_comparison_142.csv`](../evaluation/hybrid_v2_comparison_142.csv) | `H1`/`H2` 3-seed × 5-fold hybrid Elastic Net + CNN results on `v2` |
| **Benchmark checksums** | [`../evaluation/geometry-benchmark-manifest.json`](../evaluation/geometry-benchmark-manifest.json) | SHA-256 verification manifest |
| **Web prototype** | [`../webapp/README.md`](../webapp/README.md) | Live FastAPI app (`GCAG`, `PointNet`, `3D U-Net` dose map, `G3`, `G2b`) |

## Secondary (Keep for Script Reproducibility)

These CSVs are read directly by `scripts/reproduce_geometry_baselines.py`, `scripts/generate_geometry_baseline_figures.py`, `scripts/make_notebook.py`, or `scripts/run_geometry_literature_extensions.py`:

- `datasets/target_resampling_audit_142.csv`, `datasets/cache_audit_142.csv`, `datasets/cache_audit_summary.json`
- `evaluation/classical_v2_oof_142.csv`, `evaluation/geometry-dose-validation.csv`, `evaluation/geometry-ovh-retrieval-neighbors-full.csv` (`1.1 MB`), `evaluation/geometry-population-falloff-curves-fold0.csv`
- `evaluation/geometry-audit-v2-*.csv`, `evaluation/geometry-baseline-*.csv` (audit proof & figure inputs)

*(Superseded `v1` dataset tables, Dec 15 smoke benchmarks, and intermediate diagnostic CSVs have been removed; they remain accessible in git history at `da2e049`. Reference PDF [`VS_SEG_Dataset_Parameters_and_SOTA_Analysis.pdf`](VS_SEG_Dataset_Parameters_and_SOTA_Analysis.pdf) is retained.)*
