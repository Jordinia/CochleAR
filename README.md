# CochleAR: A Patient-Specific Anatomical Reference for Cochlear Dose

NTU Artificial Intelligence and Intelligent Medicine (AIIM) Group 4. Predicts patient-specific mean cochlear radiation dose (`co_dmean_gy`) and an anatomy-conditioned 80% upper bound in Gamma Knife radiosurgery for vestibular schwannoma using the public **TCIA Vestibular-Schwannoma-SEG** dataset (142 clean cases).

> **Research scope:** Models predict historical planned whole-cochlea mean dose from pre-planning MRI contours and prescription (`rx_gy`). The model do not generate deliverable shot parameters, establish optimal sparing, or predict hearing preservation.

---

## Repository Structure

| Directory | Contents |
| :--- | :--- |
| `src/` | Core reusable Python modules for DICOM-RT loading, geometry extraction, and modeling |
| `scripts/` | Reproducible pipelines for initial feasibility, 3D CNN/transfer-learning, and Gate A–E geometry baseline validation |
| `tests/` | Automated unit and integration checks |
| `notebooks/` | Interactive Jupyter notebooks (`geometry_baseline_reproduction.ipynb`, initial exploratory & CNN/fusion validation notebooks) |
| `datasets/` | Canonical 142-patient 19-feature geometry table (`geometry_features_v2_coherent_edt_ibsi_142.csv`), `242`-cohort ledger, and validated feature dictionary |
| `evaluation/` | Out-of-fold predictions, paired statistics, solver diagnostics, manifest checksums, and literature matrix |
| `visualization/` | Exploratory, 3D CNN/transfer-learning, and Geometry Baseline figures (`PNG`) plus Mermaid workflow diagrams (`.mmd`) |
| `docs/` | [**Baseline and Testing Final Result Summary**](docs/baseline-and-testing-final-result-summary.md), [Independent Audit & Acceptance](docs/geometry-baseline-independent-audit-and-acceptance.md), [Methodology & Validation](docs/geometry-baseline-methodology-and-validation.md), [Reproduction Instructions](docs/geometry-baseline-reproduction-instructions.md), and [Dataset SOTA Analysis PDF](docs/VS_SEG_Dataset_Parameters_and_SOTA_Analysis.pdf) |
| `audit_logs/` | Historical Dec 1 DICOM/RT precheck logs and JSON records |
| `cochlear-dose/` | `GCAG`, `PointNet`, `PointNet++`, `3D U-Net`, conformal threshold experiments, and trained `.pt` weights (separate env: `cochlear-dose/environment/requirements.txt`) |
| `webapp/` | [**CochleAR live web prototype**](webapp/README.md) (FastAPI + offline UI, GPU `GCAG` / `PointNet` / `3D U-Net` dose-map overlay, live DICOM `.zip` extraction) |

---

## Canonical Dataset

All final classical baselines, neural benchmarks, and the live web app use [`datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`](datasets/geometry_features_v2_coherent_edt_ibsi_142.csv) (`n = 142`, unified 3D rasterized `Signed-EDT` + `IBSI-1` pipeline, `ddof = 1`, `fold 0..4`). The superseded earlier `v1` table was removed to avoid confusion (still accessible in git history at `b90a8f1` if ever needed for historical parity checks).

---

## Quickstart: Final Benchmarks

Key final tables in `evaluation/`:
- Classical geometry baselines (`datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`): `B0_Median = 0.7584 Gy`, `B1_Linear_Dist_Rx = 0.7936 Gy`, `B2_Wang2020_OVH50 = 0.7532 Gy`, `B3_Falloff_Curve = 0.7317 Gy`, `G2_ElasticNet_Geom = 0.6327 Gy`, `G2b_ElasticNet_NormRx = 0.6263 Gy`, `G3_GPR_Geom = 0.6241 Gy`.
- Deep learning / transfer learning (`evaluation/dl_master_comparison_142.csv` & `evaluation/hybrid_v2_comparison_142.csv`): see [docs/baseline-and-testing-final-result-summary.md](docs/baseline-and-testing-final-result-summary.md).

For full raw-DICOM / Plastimatch validation (Track B) and team comparison rules, see [docs/geometry-baseline-reproduction-instructions.md](docs/geometry-baseline-reproduction-instructions.md) and [docs/geometry-baseline-independent-audit-and-acceptance.md](docs/geometry-baseline-independent-audit-and-acceptance.md).

---

## Live Web Prototype (CochleAR)

Interactive FastAPI research prototype (`webapp/`) running `GCAG`, `PointNet`, `G3`, `G2b`, and an on-demand `3D U-Net` dose-map overlay (`Dose map (U-Net)` tab in the Anatomy viewer). Supports all 142 cohort cases plus de-identified DICOM `.zip` uploads. See [webapp/README.md](webapp/README.md) for setup, GPU checkpoint fetching, and verification.

![CochleAR Axial T1 view on VS-SEG-052](webapp/docs/screenshot-main.png)

![CochleAR 3D contours view on VS-SEG-052](webapp/docs/screenshot-3d-contours.png)

![CochleAR 3D U-Net dose-map overlay on VS-SEG-052](webapp/docs/screenshot-dose-map.png)

![CochleAR flagged below 4 Gy example VS-SEG-008](webapp/docs/screenshot-flagged-below-4gy.png)

![CochleAR flagged above 4 Gy example VS-SEG-012](webapp/docs/screenshot-flagged-above-4gy.png)

---

## Authors

| Name | Student ID | Program / Department (NTU) |
| :--- | :--- | :--- |
| Bobby Pehtrus | `R15H45013` | Master's Program in Smart Medicine and Health Informatics, International College |
| Rizki Awanta Jordhie | `R15631066` | Department of Biomechatronics Engineering |
| Lim Li Chuin | `R15H45025` | Master's Program in Smart Medicine and Health Informatics, International College |
| Lya Napky | `R14945052` | Graduate Institute of Biomedical Electronics and Bioinformatics |
| Angela Merici Giannetta Surya | `R14B48008` | Master's Program in Genome and Systems Biology |
