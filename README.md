# GammaKnife Cochlear Dose Prediction (NTU AIIM Group 4)

Anatomy-conditioned prediction of mean cochlear radiation dose (`co_dmean_gy`) in Gamma Knife radiosurgery for vestibular schwannoma using the public **TCIA Vestibular-Schwannoma-SEG** dataset (`n = 142` clean cases).

> **Research scope:** Models predict expected historical planned whole-cochlea mean dose from pre-planning MRI geometry and prescription (`rx_gy`). They do not generate deliverable shot/sector parameters, establish optimal sparing, or predict hearing preservation.

---

## Repository Structure

| Directory | Contents |
| :--- | :--- |
| `src/` | Core reusable Python modules for DICOM-RT loading, geometry extraction, and modeling |
| `scripts/` | Reproducible pipelines for initial feasibility, 3D CNN/transfer-learning, and Gate A–E geometry baseline validation |
| `tests/` | Automated unit and integration checks |
| `notebooks/` | Interactive Jupyter notebooks (`geometry_baseline_reproduction.ipynb`, initial exploratory & CNN/fusion validation notebooks) |
| `datasets/` | Frozen `v1` (`patient_feature_inventory_142.csv`), coherent `v2` (`geometry_features_v2_coherent_edt_ibsi_142.csv`), `242`-cohort ledger, and validated feature dictionaries |
| `evaluation/` | Out-of-fold predictions, paired statistics, solver diagnostics, manifest checksums, and literature matrix |
| `visualization/` | Exploratory, 3D CNN/transfer-learning, and Geometry Baseline figures (`PNG`) plus Mermaid workflow diagrams (`.mmd`) |
| `docs/` | [**Key Files & Cleanup Index**](docs/README.md), [**Baseline and Testing Final Result Summary**](docs/baseline-and-testing-final-result-summary.md), [Independent Audit & Acceptance](docs/geometry-baseline-independent-audit-and-acceptance.md), [Methodology & Validation](docs/geometry-baseline-methodology-and-validation.md), [Reproduction Instructions](docs/geometry-baseline-reproduction-instructions.md), and dataset SOTA PDF |
| `audit_logs/` | Historical Dec 1 DICOM/RT precheck logs and JSON records |
| `webapp/` | [**CochleAR live web prototype**](webapp/README.md) (FastAPI + offline UI, GPU `GCAG` / `PointNet` / `3D U-Net` dose-map overlay, live DICOM `.zip` extraction) |

---

## Dataset Versions: `v1` (Original) vs. `v2` (Fixed)

| Version | File | What It Is | When to Use It |
| :--- | :--- | :--- | :--- |
| **`v1` (Original, Frozen)** | [`datasets/patient_feature_inventory_142.csv`](datasets/patient_feature_inventory_142.csv) | The original Dec 16 feature table used to train and evaluate the existing classical, 3D CNN, MedicalNet, and fusion models. Mixes polygon-vertex `min_dist_mm` with contour-boundary DTH/OVH (leaving `VS-SEG-009` at `0.0420 mm` from a zero-voxel stray polygon). | **Keep frozen for apples-to-apples comparisons** against the existing Dec 16 CNN and fusion predictions (`classical_v2_oof_142.csv`, `dl_master_oof_142.csv`) without retraining all GPU runs. |
| **`v2` (Audit-Fixed)** | [`datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`](datasets/geometry_features_v2_coherent_edt_ibsi_142.csv) | The clean, fixed feature table built from one consistent 3D rasterized voxel pipeline (`Signed-EDT` + `IBSI-1` mesh features with `ddof=1`). Automatically ignores zero-voxel ghost polygons (`VS-SEG-009` becomes `2.3916 mm`). | **Use `v2` as your clean geometry standard** for any new model, feature engineering, or final scientific claims. |

**Why keep mentioning `v1`?** Freezing `v1` proves we did not silently alter the dataset mid-project, while reporting `v2` alongside it proves that fixing the `VS-SEG-009` contour artifact leaves the overall scientific conclusions unchanged.

---

## Quickstart: Reproduce the Geometry Baseline Benchmark (Track A)

No raw DICOMs or GPU are required to reproduce the `n = 142` tabular baselines, invariance checks, and solver diagnostics:

```bash
python scripts/reproduce_geometry_baselines.py --base-dir . --out-dir evaluation
```

Expected verification benchmarks (`frozen_v1_clean142_20261216`):
- **`G2_ElasticNet_Geom`**: `0.6167 Gy` (`AUROC = 0.8591`)
- **`G2b_ElasticNet_NormRx`**: `0.6134 Gy` (`AUROC = 0.8597`)
- **`G3_GPR_Geom`**: `0.6211 Gy` (`AUROC = 0.8561`)
- **`H_Hybrid_Falloff_ElasticNet_CrossFit`** (leak-free): `0.6132 Gy` (`R^2 = 0.3900`)
- Coherent spacing-aware `v2` (`datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`): `G3 = 0.6241 Gy`, `G2b = 0.6263 Gy`, `G2 = 0.6327 Gy`.

For full raw-DICOM / Plastimatch validation (Track B) and team comparison rules, see [docs/geometry-baseline-reproduction-instructions.md](docs/geometry-baseline-reproduction-instructions.md) and [docs/geometry-baseline-independent-audit-and-acceptance.md](docs/geometry-baseline-independent-audit-and-acceptance.md).

---

## Live Web Prototype (CochleAR)

Interactive FastAPI research prototype (`webapp/`) running `GCAG`, `PointNet`, `G3`, `G2b`, and an on-demand `3D U-Net` dose-map overlay (`Dose map (U-Net)` tab in the Anatomy viewer). Supports all 142 cohort cases plus de-identified DICOM `.zip` uploads. See [webapp/README.md](webapp/README.md) for setup, GPU checkpoint fetching, and verification.

![CochleAR Axial T1 view on VS-SEG-052](webapp/docs/screenshot-main.png)

![CochleAR 3D contours view on VS-SEG-052](webapp/docs/screenshot-3d-contours.png)

![CochleAR 3D U-Net dose-map overlay on VS-SEG-052](webapp/docs/screenshot-dose-map.png)

![CochleAR flagged below 4 Gy example VS-SEG-008](webapp/docs/screenshot-flagged-below-4gy.png)

![CochleAR flagged above 4 Gy example VS-SEG-012](webapp/docs/screenshot-flagged-above-4gy.png)
