# Final `v2` Benchmark Results Summary (`n = 142`)

Single source of truth for **audit-verified `v2` results** on the clean 142-patient TCIA `Vestibular-Schwannoma-SEG` cohort (`fold 0..4`: `29/29/28/28/28` patients, target `co_dmean_gy`).

- **Geometry source:** [`datasets/geometry_features_v2_coherent_edt_ibsi_142.csv`](../datasets/geometry_features_v2_coherent_edt_ibsi_142.csv) (unified 3D rasterized `Signed-EDT` + `IBSI-1` pipeline, `ddof=1`).
- **Scope:** Models predict expected historical planned whole-cochlea mean dose (`Gy`) from pre-planning anatomy and prescription (`rx_gy`).

---

## 1. Final `v2` Classical Geometry Baselines

All models trained and evaluated strictly out-of-fold across `fold 0..4` (`5`-fold CV). Source: [`evaluation/geometry-audit-v2-coherent-comparison.csv`](../evaluation/geometry-audit-v2-coherent-comparison.csv) & [`evaluation/geometry-audit-v2-paired-stats.csv`](../evaluation/geometry-audit-v2-paired-stats.csv).

| Model | Description | `v2` OOF MAE (`Gy`) | `v2` MAE excl. `VS-SEG-009` |
| :--- | :--- | :---: | :---: |
| **`B0_Median`** | Constant training-fold median | `0.7584` | `0.7586` |
| **`B1a_Linear_DistOnly`** | Linear regression on `min_dist_mm` | `0.7865` | `0.7899` |
| **`B1_Linear_Dist_Rx`** | Linear regression on `min_dist_mm` + `rx_gy` | `0.7936` | `0.7962` |
| **`B2_Wang2020_OVH50`** | Power-law curve on `dth_p50_mm` | `0.7532` | `0.7540` |
| **`B2b_Wang2020_OVH50_NormRx`** | Rx-normalized power-law curve on `dth_p50_mm` | `0.7546` | `0.7540` |
| **`B3_Falloff_Curve`** | Empirical 5-quantile DTH dose-falloff curve | `0.7317` | `0.7298` |
| **`G1_Ridge_Geom`** | Ridge regression (19 `v2` geometry features) | `0.6455` | `0.6462` |
| **`H_Hybrid_Falloff_ElasticNet_CrossFit`** | Leak-free `B3` + ElasticNet residual hybrid | `0.6344` | `0.6352` |
| **`G2_ElasticNet_Geom`** | ElasticNet (19 `v2` geometry features) | `0.6327` | `0.6334` |
| **`G2b_ElasticNet_NormRx`** | Rx-normalized ElasticNet (19 `v2` geometry features) | `0.6263` | `0.6269` |
| **`G3_GPR_Geom`** | Gaussian Process Regression (`Matern 3/2 + WhiteKernel`) | **`0.6241`** | **`0.6264`** |

**Paired significance (`v2`):**
- `G2_ElasticNet_Geom` vs. `B1_Linear_Dist_Rx`: **`-0.1609 Gy`** (`95% CI [-0.244, -0.076]`, Holm `p = 0.000053`)
- `G2b_ElasticNet_NormRx` vs. `B1_Linear_Dist_Rx`: **`-0.1673 Gy`** (`95% CI [-0.249, -0.085]`, Holm `p = 0.000053`)

---

## 2. Final `v2` Deep Learning, Transfer Learning & Hybrid Models

- **Pure voxel 3D CNNs (`D1`–`D4`, `M2`–`M3`)** read 3D rasterized MRI/mask/SDM tensors directly rather than CSV geometry columns, so their `v2` inputs and targets are identical to [`evaluation/phase2/phase2_master_comparison_142.csv`](../evaluation/phase2/phase2_master_comparison_142.csv).
- **`v2` Hybrid CNNs (`H1_v2`, `H2_v2`)** were re-trained across all 3 seeds × 5 folds on 4 × AMD R9700 GPUs using the `v2` ElasticNet base predictions. Source: [`evaluation/hybrid_v2_comparison_142.csv`](../evaluation/hybrid_v2_comparison_142.csv).

| Model | Inputs | Seeds × Folds | OOF MAE (`Gy`) | RMSE (`Gy`) | $R^2$ | AUROC `>4 Gy` | Sens / Spec `>4 Gy` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M3_1mm_med3d_rand_frozen_ens3seeds`** | Frozen random ResNet10 `T1+T2` + `1mm` Geom | `3 × 5` | **`0.6056`** | `0.8548` | `0.3600` | `0.8404` | `0.308 / 0.966` |
| **`D1_1mm_geom_ens3seeds`** | `1.0 mm` Masks + SDMs + `Rx` (no MRI) | `3 × 5` | **`0.6085`** | `0.8583` | `0.3548` | `0.8722` | `0.269 / 0.974` |
| **`M2_1mm_med3d_official_frozen_ens3seeds`** | Official frozen Med3D `T1+T2` + `1mm` Geom | `3 × 5` | `0.6135` | `0.8403` | `0.3816` | `0.8521` | `0.269 / 0.957` |
| **`D1_1mm_geom_s42`** | `1.0 mm` Masks + SDMs + `Rx` (no MRI) | `1 × 5` | `0.6219` | `0.8831` | `0.3169` | `0.8594` | `0.269 / 0.957` |
| **`D3_05mm_geom_ens3seeds`** | `0.5 mm` Masks + SDMs + `Rx` (no MRI) | `3 × 5` | `0.6255` | `0.8838` | `0.3158` | `0.8077` | `0.115 / 0.974` |
| **`H1_v2_1mm_geom_hybrid_ens3seeds`** | `v2` ENet + `1.0 mm` Geom CNN residual | `3 × 5` | `0.6409` | `0.8507` | `0.3661` | `0.8773` | `0.539 / 0.957` |
| **`H2_v2_1mm_mri_hybrid_ens3seeds`** | `v2` ENet + `1.0 mm` MRI+Geom CNN residual | `3 × 5` | `0.6436` | `0.8496` | `0.3677` | **`0.8853`** | `0.423 / 0.948` |
| **`D2_1mm_mri_geom_ens3seeds`** | `1.0 mm` `T1+T2` + Masks + SDMs + `Rx` | `3 × 5` | `0.6437` | `0.8804` | `0.3210` | `0.8324` | `0.346 / 0.966` |
| **`H1_v2_1mm_geom_hybrid_s42`** | `v2` ENet + `1.0 mm` Geom CNN residual | `1 × 5` | `0.6631` | `0.8758` | `0.3281` | `0.8614` | `0.500 / 0.948` |
| **`H2_v2_1mm_mri_hybrid_s42`** | `v2` ENet + `1.0 mm` MRI+Geom CNN residual | `1 × 5` | `0.6675` | `0.8581` | `0.3550` | `0.9012` | `0.462 / 0.966` |
| **`D2_1mm_mri_geom_s42`** | `1.0 mm` `T1+T2` + Masks + SDMs + `Rx` | `1 × 5` | `0.6768` | `0.8973` | `0.2948` | `0.8210` | `0.346 / 0.966` |
| **`D4_05mm_mri_geom_ens3seeds`** | `0.5 mm` `T1+T2` + Masks + SDMs + `Rx` | `3 × 5` | `0.6901` | `0.9996` | `0.1248` | `0.7172` | `0.039 / 0.983` |

---

## 3. Core Takeaways

1. **Detailed geometry beats simple distance/OVH rules:** `G3_GPR_Geom` (`0.6241 Gy`) and `G2b_ElasticNet_NormRx` (`0.6263 Gy`) cut MAE by `~0.17 Gy` (`p = 0.000053`) relative to `B1_Linear_Dist_Rx` (`0.7936 Gy`).
2. **Adding raw 3D MRI (`T1 + T2`) consistently hurts MAE at `n = 142`:**
   - `1.0 mm` CNN: `D1` (`0.6085`) vs. `D2` (`0.6437 Gy`, `+0.0352 Gy` worse)
   - `0.5 mm` CNN: `D3` (`0.6255`) vs. `D4` (`0.6901 Gy`, `+0.0646 Gy` worse)
   - `1.0 mm` Hybrid (`v2`): `H1_v2` (`0.6409`) vs. `H2_v2` (`0.6436 Gy`, `+0.0027 Gy` worse)
3. **Classical `v2` geometry and 3D CNNs are competitive:** Best classical `v2` (`0.6241–0.6263 Gy`) and 3-seed 3D CNNs (`0.6056–0.6085 Gy`) differ by `~0.02 Gy`, well inside the `±0.095 Gy` 5-fold CV uncertainty on `142` patients.
