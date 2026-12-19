# Baseline and Testing Final Result Summary (`n = 142`)

Final verified **classical baseline** and **deep learning model testing** results on the clean 142-patient TCIA `Vestibular-Schwannoma-SEG` cohort (`fold 0..4`: `29/29/28/28/28` patients, target `co_dmean_gy`).

- **Geometry dataset:** [`datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`](../datasets/geometry_features_v2_coherent_edt_ibsi_142.csv) (unified 3D rasterized `Signed-EDT` and `IBSI-1` pipeline, `ddof=1`).
- **Scope:** Models estimate expected historical planned whole-cochlea mean dose (`Gy`) from pre-planning anatomy and prescription (`rx_gy`).

---

## 1. Final Classical Geometry Baselines

All models trained and evaluated strictly out-of-fold across `fold 0..4` (`5`-fold CV). Source: [`evaluation/geometry-audit-v2-coherent-comparison.csv`](../evaluation/geometry-audit-v2-coherent-comparison.csv) and [`evaluation/geometry-audit-v2-paired-stats.csv`](../evaluation/geometry-audit-v2-paired-stats.csv).

| Model | Reference / Basis | Description | OOF MAE (`Gy`) | MAE excl. `VS-SEG-009` |
| :--- | :--- | :--- | :---: | :---: |
| **`B0_Median`** | [scikit-learn `DummyRegressor`](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html) | Constant training-fold median | `0.7584` | `0.7586` |
| **`B1a_Linear_DistOnly`** | [Koetsier et al. (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10585330/) | Linear regression on `min_dist_mm` | `0.7865` | `0.7899` |
| **`B1_Linear_Dist_Rx`** | [Koetsier et al. (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10585330/) · [Shiraishi & Moore (2015/2016)](https://doi.org/10.1118/1.4938583) | Linear regression on `min_dist_mm` + `rx_gy` | `0.7936` | `0.7962` |
| **`B2_Wang2020_OVH50`** | [Wang et al. (2020)](https://arxiv.org/abs/2009.06813) | Power-law curve on `dth_p50_mm` (`Gy`) | `0.7532` | `0.7540` |
| **`B2b_Wang2020_OVH50_NormRx`** | [Wang et al. (2020)](https://arxiv.org/abs/2009.06813) | Rx-normalized power-law curve on `dth_p50_mm` | `0.7546` | `0.7540` |
| **`B3_Falloff_Curve`** | [Petit & van Elmpt (2015)](https://doi.org/10.1016/j.radonc.2015.07.040) · [Vaniqui et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7807565/) | Empirical 5-quantile DTH dose-falloff curve | `0.7317` | `0.7298` |
| **`G1_Ridge_Geom`** | [Hoerl & Kennard (1970)](https://doi.org/10.1080/00401706.1970.10488634) · [Wu et al. (2009)](https://doi.org/10.1118/1.3253464) | Ridge regression (19 geometry features) | `0.6455` | `0.6462` |
| **`H_Hybrid_Falloff_ElasticNet_CrossFit`** | [Petit & van Elmpt (2015)](https://doi.org/10.1016/j.radonc.2015.07.040) + [Zou & Hastie (2005)](https://doi.org/10.1111/j.1467-9868.2005.00503.x) | Leak-free `B3` + ElasticNet residual hybrid | `0.6344` | `0.6352` |
| **`G2_ElasticNet_Geom`** | [Zou & Hastie (2005)](https://doi.org/10.1111/j.1467-9868.2005.00503.x) · [Wu et al. (2009)](https://doi.org/10.1118/1.3253464) | ElasticNet (19 geometry features, `Gy`) | `0.6327` | `0.6334` |
| **`G2b_ElasticNet_NormRx`** | [Zou & Hastie (2005)](https://doi.org/10.1111/j.1467-9868.2005.00503.x) · [Wu et al. (2009)](https://doi.org/10.1118/1.3253464) | Rx-normalized ElasticNet (19 geometry features) | `0.6263` | `0.6269` |
| **`G3_GPR_Geom`** | [Rasmussen & Williams (2006)](http://gaussianprocess.org/gpml/chapters/RW.pdf) | Gaussian Process (`Matern 3/2 + WhiteKernel`) | **`0.6241`** | **`0.6264`** |

**Difference between `B2`/`B2b` and `G2`/`G2b`:**
- **`B2` vs. `B2b`:** `B2` fits the Wang et al. power law directly in Gray (`co_dmean_gy`), whereas `B2b` fits it as a fraction of the prescription (`co_dmean_gy / rx_gy`) and multiplies by `rx_gy` (`12 Gy` or `13 Gy`) afterward.
- **`G2` vs. `G2b`:** `G2` trains ElasticNet directly on `co_dmean_gy` (`Gy`), whereas `G2b` trains on `co_dmean_gy / rx_gy` and multiplies by `rx_gy` at prediction time. Normalizing by prescription lowers ElasticNet MAE from `0.6327` to `0.6263 Gy`.

**Paired significance:**
- `G2_ElasticNet_Geom` vs. `B1_Linear_Dist_Rx`: **`-0.1609 Gy`** (`95% CI [-0.244, -0.076]`, Holm `p = 0.000053`)
- `G2b_ElasticNet_NormRx` vs. `B1_Linear_Dist_Rx`: **`-0.1673 Gy`** (`95% CI [-0.249, -0.085]`, Holm `p = 0.000053`)

**Where this code lives:**
- **Coherent geometry extraction:** [`scripts/audit_geometry_dose_validation.py`](../scripts/audit_geometry_dose_validation.py) (`v2_row` block, `L1621–1675`).
- **Model definitions (`B0`–`B3`, `G1`–`G3`, `H_CrossFit`):** [`scripts/reproduce_geometry_baselines.py`](../scripts/reproduce_geometry_baselines.py) (`run_benchmark`, `L434–900`).
- **Table 1 evaluation & Holm-adjusted paired tests:** [`scripts/run_geometry_literature_extensions.py`](../scripts/run_geometry_literature_extensions.py) (`run_core_ladder_on_df`, `L590–623`; `compute_paired_stats_table`, `L624–664`).

---

## 2. Final Deep Learning, Transfer Learning & Hybrid Model Testing

Pure voxel 3D CNNs (`D1`–`D4`, `M2`–`M3`) read 3D tensor caches directly ([`evaluation/phase2/phase2_master_comparison_142.csv`](../evaluation/phase2/phase2_master_comparison_142.csv)). Hybrid CNNs (`H1`, `H2`) were trained across 3 seeds × 5 folds on 4 × AMD R9700 GPUs using the coherent ElasticNet base predictions ([`evaluation/hybrid_v2_comparison_142.csv`](../evaluation/hybrid_v2_comparison_142.csv)).

| Model | Reference / Architecture | Inputs | Seeds × Folds | OOF MAE (`Gy`) | RMSE (`Gy`) | $R^2$ | AUROC `>4 Gy` | Sens / Spec `>4 Gy` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M3_1mm_med3d_rand_frozen_ens3seeds`** | [Chen et al. (2019) MedicalNet](https://arxiv.org/abs/1904.00625) (random control) | Frozen random ResNet10 `T1+T2` + `1mm` Geom | `3 × 5` | **`0.6056`** | `0.8548` | `0.3600` | `0.8404` | `0.308 / 0.966` |
| **`D1_1mm_geom_ens3seeds`** | [3D Residual CNN (`train_3d_cnn.py`)](../scripts/train_3d_cnn.py) | `1.0 mm` Masks + SDMs + `Rx` (no MRI) | `3 × 5` | **`0.6085`** | `0.8583` | `0.3548` | `0.8722` | `0.269 / 0.974` |
| **`M2_1mm_med3d_official_frozen_ens3seeds`** | [Tencent/MedicalNet ResNet-10](https://github.com/Tencent/MedicalNet) ([Chen et al., 2019](https://arxiv.org/abs/1904.00625)) | Official frozen Med3D `T1+T2` + `1mm` Geom | `3 × 5` | `0.6135` | `0.8403` | `0.3816` | `0.8521` | `0.269 / 0.957` |
| **`D1_1mm_geom_s42`** | [3D Residual CNN (`train_3d_cnn.py`)](../scripts/train_3d_cnn.py) | `1.0 mm` Masks + SDMs + `Rx` (no MRI) | `1 × 5` | `0.6219` | `0.8831` | `0.3169` | `0.8594` | `0.269 / 0.957` |
| **`D3_05mm_geom_ens3seeds`** | [3D Residual CNN (`deep_s4`)](../scripts/train_3d_cnn.py) | `0.5 mm` Masks + SDMs + `Rx` (no MRI) | `3 × 5` | `0.6255` | `0.8838` | `0.3158` | `0.8077` | `0.115 / 0.974` |
| **`H1_1mm_geom_hybrid_ens3seeds`** | [Zou & Hastie (2005)](https://doi.org/10.1111/j.1467-9868.2005.00503.x) + [3D CNN Residual](../scripts/train_3d_cnn.py) | ENet + `1.0 mm` Geom CNN residual | `3 × 5` | `0.6409` | `0.8507` | `0.3661` | `0.8773` | `0.539 / 0.957` |
| **`H2_1mm_mri_hybrid_ens3seeds`** | [Zou & Hastie (2005)](https://doi.org/10.1111/j.1467-9868.2005.00503.x) + [3D CNN Residual](../scripts/train_3d_cnn.py) | ENet + `1.0 mm` MRI+Geom CNN residual | `3 × 5` | `0.6436` | `0.8496` | `0.3677` | **`0.8853`** | `0.423 / 0.948` |
| **`D2_1mm_mri_geom_ens3seeds`** | [3D Residual CNN (`train_3d_cnn.py`)](../scripts/train_3d_cnn.py) | `1.0 mm` `T1+T2` + Masks + SDMs + `Rx` | `3 × 5` | `0.6437` | `0.8804` | `0.3210` | `0.8324` | `0.346 / 0.966` |
| **`H1_1mm_geom_hybrid_s42`** | [Zou & Hastie (2005)](https://doi.org/10.1111/j.1467-9868.2005.00503.x) + [3D CNN Residual](../scripts/train_3d_cnn.py) | ENet + `1.0 mm` Geom CNN residual | `1 × 5` | `0.6631` | `0.8758` | `0.3281` | `0.8614` | `0.500 / 0.948` |
| **`H2_1mm_mri_hybrid_s42`** | [Zou & Hastie (2005)](https://doi.org/10.1111/j.1467-9868.2005.00503.x) + [3D CNN Residual](../scripts/train_3d_cnn.py) | ENet + `1.0 mm` MRI+Geom CNN residual | `1 × 5` | `0.6675` | `0.8581` | `0.3550` | `0.9012` | `0.462 / 0.966` |
| **`D2_1mm_mri_geom_s42`** | [3D Residual CNN (`train_3d_cnn.py`)](../scripts/train_3d_cnn.py) | `1.0 mm` `T1+T2` + Masks + SDMs + `Rx` | `1 × 5` | `0.6768` | `0.8973` | `0.2948` | `0.8210` | `0.346 / 0.966` |
| **`D4_05mm_mri_geom_ens3seeds`** | [3D Residual CNN (`deep_s4`)](../scripts/train_3d_cnn.py) | `0.5 mm` `T1+T2` + Masks + SDMs + `Rx` | `3 × 5` | `0.6901` | `0.9996` | `0.1248` | `0.7172` | `0.039 / 0.983` |

**Model Structure, Inputs, and Outputs:**
- **3D Residual CNN (`D1`–`D4`):** Takes a 6-channel `64 mm` cubic crop (`[6, 64, 64, 64]` at `1.0 mm` or `[6, 128, 128, 128]` at `0.5 mm`) containing `T1` MRI, `T2` MRI, tumour mask, cochlea mask, tumour SDM, and cochlea SDM (with `T1`/`T2` zeroed out in `D1`/`D3`), plus scalar `rx_gy`. A 4-stage 3D residual encoder (`widths = (24, 48, 96, 192)`, `~2.08M` parameters) pools features and passes them through a linear head (`Dropout 0.25`) to output one scalar predicted `co_dmean_gy` (`Gy`).
- **Frozen MedicalNet (`M2`, `M3`):** Splits inputs into two branches: a frozen `ResNet-10` 3D MRI backbone (`M2` official pretrained MedicalNet weights; `M3` random-weight control) and a trainable 3-stage 3D geometry encoder (`24 → 48 → 96`, `360`-dim output). Both branches are concatenated with `rx_gy` to output scalar `co_dmean_gy`.
- **Residual Hybrid (`H1`, `H2`):** Two-stage pipeline. Stage 1 fits ElasticNet on the 19 coherent tabular geometry features to predict `base_pred`. Stage 2 trains the 3D CNN (`train_3d_cnn.py --hybrid_csv`) to predict the residual `co_dmean_gy - base_pred`, and the final output is `base_pred + cnn_residual`.

**Where this code lives:**
- **3D tensor cache builder (`64³` and `128³` `.npz` inputs):** [`scripts/build_caches_dg.py`](../scripts/build_caches_dg.py).
- **3D CNN (`D1`–`D4`) & Hybrid (`H1`, `H2`) training:** [`scripts/train_3d_cnn.py`](../scripts/train_3d_cnn.py) (`main`, `L318–343`), launched across 5 folds and 3 seeds by [`scripts/run_4gpu_queue.py`](../scripts/run_4gpu_queue.py) (`build_queue`, `L91–121`).
- **Frozen MedicalNet (`M2`, `M3`):** [`scripts/train_med3d_phase2.py`](../scripts/train_med3d_phase2.py) (`main`, `L220–343`), launched by [`scripts/run_phase2_gpu_queue.py`](../scripts/run_phase2_gpu_queue.py) (`L60–84`).
- **Hybrid base table protocol:** Nested-CV ElasticNet base generation follows [`scripts/generate_hybrid_base_table.py`](../scripts/generate_hybrid_base_table.py), evaluated on the coherent geometry features and passed to [`scripts/train_3d_cnn.py`](../scripts/train_3d_cnn.py) via `--hybrid_csv`.

### Deep Learning Ablations

The numbers in Table 2 are sorted by MAE, which hides the paired comparisons. Grouped by ablation axis:

| Ablation | Baseline (MAE, `Gy`) | Variant (MAE, `Gy`) | Delta (`Gy`) |
| :--- | :--- | :--- | :---: |
| **MRI vs. no MRI (`1.0 mm` 3D CNN, 3-seed)** | `D1` no MRI: `0.6085` | `D2` `T1+T2`: `0.6437` | `+0.0352` worse |
| **MRI vs. no MRI (`0.5 mm` 3D CNN, 3-seed)** | `D3` no MRI: `0.6255` | `D4` `T1+T2`: `0.6901` | `+0.0646` worse |
| **MRI vs. no MRI (`1.0 mm` Hybrid, 3-seed)** | `H1` no MRI: `0.6409` | `H2` `T1+T2`: `0.6436` | `+0.0027` worse |
| **MRI vs. no MRI (`1.0 mm` frozen Med3D, 3-seed)** | `M1` no MRI: `0.6146` | `M2` official: `0.6135` · `M3` random: `0.6056` | `-0.0011` / `-0.0090` |
| **Single MRI modality (`1.0 mm`, `s42` only)** | `D1` no MRI: `0.6219` | `D6` `T1`: `0.6416` · `D5` `T2`: `0.6634` · `D2` `T1+T2`: `0.6768` | `+0.0197` / `+0.0415` / `+0.0549` worse |
| **Resolution (`1.0 mm` vs. `0.5 mm`, no MRI, 3-seed)** | `D1` `1.0 mm`: `0.6085` | `D3` `0.5 mm`: `0.6255` | `+0.0170` worse |
| **Resolution (`1.0 mm` vs. `0.5 mm`, `T1+T2`, 3-seed)** | `D2` `1.0 mm`: `0.6437` | `D4` `0.5 mm`: `0.6901` | `+0.0464` worse |

- **Not yet ablated on 3D CNNs:** We have not run a tumor-volume-removed CNN ablation (unlike Elastic Net), and `D5`, `D6`, and SDM channel variants (`D1_masks_tvsdm_s42`: `0.5873 Gy`; `D1_masks_only_s42`: `0.6346 Gy`) are single-seed (`s42`) only in [`phase2_master_comparison_142.csv`](../evaluation/phase2/phase2_master_comparison_142.csv).
- **Source:** `D1`–`D6` and `M1`–`M3` come from [`evaluation/phase2/phase2_master_comparison_142.csv`](../evaluation/phase2/phase2_master_comparison_142.csv); `H1`/`H2` come from [`evaluation/hybrid_v2_comparison_142.csv`](../evaluation/hybrid_v2_comparison_142.csv).

---

## 3. Why `D1`–`D4` and `M1`–`M3` Stayed Identical to Tuesday's `v1` Run While `H1` and `H2` Changed

- **`D1`–`D4` (`0.6085`–`0.6901 Gy`) and `M1`–`M3` (`0.6056`–`0.6146 Gy`) did not change:** Those models take 3D rasterized MRI, mask, and signed-distance-map cubes directly from `.npz` files alongside `rx_gy`, `fold`, and `co_dmean_gy`. They never read the tabular geometry columns from `v1` (`patient_feature_inventory_142.csv`), so their inputs and targets are identical to Tuesday's run.
- **`H1` (`0.6409 Gy`) and `H2` (`0.6436 Gy`) changed:** Hybrid models train in two stages. Stage 1 runs ElasticNet on the 19 tabular CSV geometry features to produce a base prediction (`base_pred`), and Stage 2 trains a 3D CNN on the residual (`y - base_pred`). Switching Stage 1 from `v1` (`0.6167 Gy`) to the coherent geometry CSV (`0.6327 Gy`) changed `base_pred`, which shifted the residual targets fed into the CNN.

---

## 4. Core Takeaways

1. **Detailed geometry beats simple distance/OVH rules:** `G3_GPR_Geom` (`0.6241 Gy`) and `G2b_ElasticNet_NormRx` (`0.6263 Gy`) cut MAE by `~0.17 Gy` (`p = 0.000053`) relative to `B1_Linear_Dist_Rx` (`0.7936 Gy`).
2. **Adding raw 3D MRI (`T1 + T2`) hurts MAE at `n = 142`:** `D1` (`0.6085`) vs. `D2` (`0.6437 Gy`), `D3` (`0.6255`) vs. `D4` (`0.6901 Gy`), and `H1` (`0.6409`) vs. `H2` (`0.6436 Gy`) all degrade when raw MRI channels are included.
3. **Classical geometry and 3D CNNs perform within statistical noise:** Best classical geometry (`0.6241–0.6263 Gy`) and 3-seed 3D CNNs (`0.6056–0.6085 Gy`) differ by `~0.02 Gy`, inside the `±0.095 Gy` 5-fold CV uncertainty on `142` patients.
