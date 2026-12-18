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
| `docs/` | [Independent Audit & Acceptance](docs/geometry-baseline-independent-audit-and-acceptance.md), [Methodology & Validation](docs/geometry-baseline-methodology-and-validation.md), [Reproduction Instructions](docs/geometry-baseline-reproduction-instructions.md), and dataset SOTA PDF |
| `audit_logs/` | Historical Dec 1 DICOM/RT precheck logs and JSON records |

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
