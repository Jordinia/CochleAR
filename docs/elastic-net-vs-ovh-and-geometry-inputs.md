# Elastic Net vs. Univariate OVH and Geometry Inputs Across Models (`n = 142`)

**Short answer:** Elastic Net (`G2` / `G2b`) beats the univariate `OVH` baseline (`B2_Wang2020_OVH50`) by **`0.12–0.13 Gy`** (`p ≤ 0.0013`) mainly because **`OVH` only uses one number (`dth_p50_mm`) and leaves out tumor volume (`log_tv_vol_cc`) and the full boundary geometry**.

- **Geometry dataset:** [`datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`](../datasets/geometry_features_v2_coherent_edt_ibsi_142.csv) (`fold 0..4`, target `co_dmean_gy`).
- **Companion summary:** [`docs/baseline-and-testing-final-result-summary.md`](baseline-and-testing-final-result-summary.md) (Table 1 defines all baselines; `G2_ElasticNet_Geom` predicts `co_dmean_gy` directly in `Gy`, while `G2b_ElasticNet_NormRx` predicts `co_dmean_gy / rx_gy` and multiplies by `rx_gy` at prediction time).

---

## 1. OVH Leaves Out Tumor Volume and Full Boundary Geometry

Controlled ablations on the same `5`-fold splits show what drives the gap between `B2` (`0.7532 Gy`) and Elastic Net (`0.6263–0.6327 Gy`):

| Model (coherent geometry, 5-fold CV) | OOF MAE (`Gy`) | `d50 ≤ 3.3 mm` (`n = 35`) | `d50 > 3.3 mm` (`n = 107`) | vs. `B2` (Wilcoxon) |
| :--- | :---: | :---: | :---: | :---: |
| **`B2_Wang2020_OVH50`** (`dth_p50_mm` only) | `0.7532` | `1.2226` | `0.5996` | — |
| **Elastic Net (`Rx + Dist + DTH + OVH`, no Vol)** | `0.7435` | `1.1740` | `0.6027` | `-0.0097 Gy`, `p = 0.604` |
| **Elastic Net (`Rx + d50 + log_tv_vol`, 3 features)** | `0.6567` | `1.0507` | `0.5278` | `-0.0965 Gy`, `p = 0.030` |
| **Elastic Net (`Rx + Dist + DTH + OVH + Vol`, 14 features)** | `0.6099` | `1.0091` | `0.4794` | — |
| **Unregularized OLS (full 19 features)** | `0.6610` | `1.1414` | `0.5039` | — |
| **`G2_ElasticNet_Geom` (full 19 features)** | `0.6327` | `1.0866` | `0.4842` | `-0.1205 Gy`, `p = 0.0013` |
| **`G2b_ElasticNet_NormRx` (full 19 features)** | **`0.6263`** | **`1.0690`** | **`0.4815`** | `-0.1269 Gy`, `p = 0.0013` |

- **Without volume, Elastic Net ties OVH:** Dropping `log_tv_vol_cc` leaves Elastic Net at `0.7435 Gy` (`p = 0.604` vs. `B2`). Adding only `log_tv_vol_cc` + `Rx` to `d50` immediately drops error by `0.0965 Gy` (`0.6567 Gy`, `p = 0.030`).
- **Tumor volume controls dose falloff:** In `G2`, `log_tv_vol_cc` gets the largest weight across all 5 folds (`+0.5711 ± 0.0346`, `5/5` folds), over `2.4×` larger than `ovh_3mm` (`+0.2332`). Volumes span `256×` (`0.042–10.768 cc`). Larger vestibular schwannomas have flatter 50% isodose falloff slopes, so they deliver higher cochlear dose at the same distance ([Tolisano & Hunter, 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6438799/)).
- **One number (`d50`) misses the rest of the boundary:** `107/142` (`75.4%`) of patients sit beyond [Wang et al. (2020)](https://arxiv.org/abs/2009.06813)'s `3.3 mm` range. Adding `ovh_1mm`, `ovh_3mm`, `dth_p10_mm`, `dth_std_mm`, and `cochlea_vol_cc` lowers MAE further (`0.6099` vs. `0.6567 Gy`). This aligns with KBP surveys that report large scatter at fixed 1D OVH distance ([Momin et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8364264/)).

---

## 2. Collinearity and Small Sample Size Justify Elastic Net

- **Distance and OVH features overlap heavily:** Across the 10 distance, `DTH`, and `OVH` columns, median correlation is `|r| = 0.781` and max is `|r| = 0.999` (`min_dist_mm` vs. `dth_p50_mm`: `r = 0.980`; `dth_p50_mm` vs. `ovh_auc_10mm`: `r = -0.998`).
- **Why Elastic Net helps at `n = 142`:** Stepwise selection and Lasso drop correlated features arbitrarily and raise variance on small KBP cohorts (`n = 20–110`, [Zhang et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5868365/)). Elastic Net mixes L1 and L2 penalties ([Zou & Hastie, 2005](https://doi.org/10.1111/j.1467-9868.2005.00503.x)) to keep correlated groups stable and shrink noise (`dth_p90_mm` is zeroed in `5/5` folds). It outperforms unregularized OLS (`0.6327` / `0.6263` vs. `0.6610 Gy`; `G2` vs. OLS `p = 0.336`).
- **Model parity:** At `n ≤ 20`, parametric ML overfits compared with distance binning (`SVDL`, [Landers et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC6240972/)). At `n = 142`, Elastic Net beats `SVDL` (`0.6134` vs. `0.7303 Gy` on `v1`, Holm `p = 0.013`), yet ties `G3_GPR_Geom` (`0.6241 Gy`) within noise (`G2b` vs. `G3` on `v1`: Holm `p = 1.000`).

---

## 3. Same-Input and Cross-Input Comparisons

Both `B2` and `G2`/`G2b` belong in the same benchmark when labeled by comparison type:

- **Same-input (algorithm vs. algorithm):** `OLS` (`0.6610`), `G1_Ridge` (`0.6455`), `G2_ElasticNet` (`0.6327`), `G2b_NormRx` (`0.6263`), and `G3_GPR` (`0.6241 Gy`) all use the same 19 features.
- **Cross-input (previous baseline vs. richer geometry):** `B1` (`min_dist + Rx`: `0.7936 Gy`) and `B2` (`d50` OVH: `0.7532 Gy`) use fewer inputs than `G2`/`G2b` (19 features).

Adding tumor volume (`log_tv_vol_cc`) and the full boundary profile via Elastic Net cuts MAE by `0.12–0.13 Gy` over 1D OVH (`B2`). Without tumor volume, Elastic Net gets `0.7435 Gy` (`p = 0.604` vs. `B2`).

---

## 4. Deep Learning Models Also Receive Volume and Full Boundary Geometry

Every deep learning model in [`docs/baseline-and-testing-final-result-summary.md`](baseline-and-testing-final-result-summary.md) receives the same anatomy:

| Model Group | How Volume and Boundary Geometry Enter the Model |
| :--- | :--- |
| **`D1`–`D4` (Pure 3D CNNs)** | Fixed-scale `64 mm³` voxel cube (`1.0 mm` or `0.5 mm` spacing) with 3D tumor mask, 3D cochlea mask, 3D tumor SDM, and 3D cochlea SDM, plus `rx_gy`. Voxel count directly encodes volume, and the 3D masks/SDMs encode full shape, distance, and direction. |
| **`M2`, `M3` (Frozen MedicalNet)** | Same 3D mask and SDM tensors go into the trainable 3-stage 3D geometry branch (`24 → 48 → 96`, `360`-dim) with `rx_gy`, joined to frozen `ResNet-10` `T1 + T2` MRI features. |
| **`H1`, `H2` (Residual Hybrids)** | Stage 1 ElasticNet explicitly reads all 19 CSV features (including `log_tv_vol_cc`), and Stage 2's 3D CNN reads the full 3D mask and SDM tensors (plus `T1 + T2` MRI in `H2`). |

`G2b`/`G3` (`0.6263` / `0.6241 Gy`, 19 engineered numbers) and `D1` (`0.6085 Gy`, raw 3D mask + SDM tensors) test two representations of the same geometry. Their `~0.02 Gy` gap falls inside the `±0.095 Gy` 5-fold CV uncertainty on `142` patients.
