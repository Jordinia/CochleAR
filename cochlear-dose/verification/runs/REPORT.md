# Reproduction report

Compared 47 files (169 prediction columns): 44 PASS (exact), 0 PASS (float noise below 1e-09), 3 KNOWN DIFF (runs known not to be bit-exact, within 0.02 Gy), 0 FAIL. Tolerance 0.0.

| step | file | result | detail |
|---|---|---|---|
| job92_pointnet | main_method/results/pointnet_l0_job92/pointnet_l0_oof_predictions.csv | PASS | max |diff| 0 |
| job92_pointnet | main_method/results/pointnet_l0_job92/pointnet_l0_per_fold.csv | PASS | max |diff| 0 |
| job92_pointnet | main_method/results/pointnet_l0_job92/pointnet_l0_results.csv | PASS | max |diff| 0 |
| job92_pointnet | main_method/results/pointnet_l0_job92/pointnet_l0_summary.json | PASS | 63 values identical |
| job93_pointnet_ablation | main_method/results/pointnet_ablation_job93/ablation_arm_summary.csv | PASS | max |diff| 0 |
| job93_pointnet_ablation | main_method/results/pointnet_ablation_job93/ablation_comparisons.csv | PASS | max |diff| 0 |
| job93_pointnet_ablation | main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv | PASS | max |diff| 0 |
| job93_pointnet_ablation | main_method/results/pointnet_ablation_job93/ablation_per_fold.csv | PASS | max |diff| 0 |
| job93_pointnet_ablation | main_method/results/pointnet_ablation_job93/ablation_summary.json | PASS | 28 values identical |
| job94_gcag | main_method/results/gcag_l0_job94/gcag_l0_arm_summary.csv | PASS | max |diff| 0 |
| job94_gcag | main_method/results/gcag_l0_job94/gcag_l0_comparisons.csv | PASS | max |diff| 0 |
| job94_gcag | main_method/results/gcag_l0_job94/gcag_l0_oof_predictions.csv | PASS | max |diff| 0 |
| job94_gcag | main_method/results/gcag_l0_job94/gcag_l0_per_fold.csv | PASS | max |diff| 0 |
| job94_gcag | main_method/results/gcag_l0_job94/gcag_l0_summary.json | PASS | 42 values identical |
| job96_pointnet_mri | experiments/05_mri_pointnet/results/ablation_arm_summary.csv | PASS | max |diff| 0 |
| job96_pointnet_mri | experiments/05_mri_pointnet/results/ablation_comparisons.csv | PASS | max |diff| 0 |
| job96_pointnet_mri | experiments/05_mri_pointnet/results/ablation_oof_predictions.csv | PASS | max |diff| 0 |
| job96_pointnet_mri | experiments/05_mri_pointnet/results/ablation_per_fold.csv | PASS | max |diff| 0 |
| job96_pointnet_mri | experiments/05_mri_pointnet/results/ablation_summary.json | PASS | 35 values identical |
| job96_pointnet_mri | experiments/05_mri_pointnet/results/mri_series_used.csv | PASS | max |diff| 0 |
| job103_gcag_inputs | main_method/results/gcag_inputs_job103/gcag_inputs_audit.csv | PASS | max |diff| 0 |
| job105_gcag_improved_mri | experiments/08_gcag_improved_mri/results/job105/gcag_v2_comparisons.csv | PASS | max |diff| 0 |
| job105_gcag_improved_mri | experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv | PASS | max |diff| 0 |
| job105_gcag_improved_mri | experiments/08_gcag_improved_mri/results/job105/gcag_v2_results.csv | PASS | max |diff| 0 |
| job105_gcag_improved_mri | experiments/08_gcag_improved_mri/results/job105/gcag_v2_shuffle_control.json | PASS | 2 values identical |
| job105_gcag_improved_mri | experiments/08_gcag_improved_mri/results/job105/gcag_v2_summary.json | PASS | 54 values identical |
| jobs106_107_gcag_parts | experiments/08_gcag_improved_mri/results/jobs106_107/gcag_v2_comparisons.csv | PASS | max |diff| 0 |
| jobs106_107_gcag_parts | experiments/08_gcag_improved_mri/results/jobs106_107/gcag_v2_oof.csv | PASS | max |diff| 0 |
| jobs106_107_gcag_parts | experiments/08_gcag_improved_mri/results/jobs106_107/gcag_v2_results.csv | PASS | max |diff| 0 |
| jobs106_107_gcag_parts | experiments/08_gcag_improved_mri/results/jobs106_107/gcag_v2_summary.json | PASS | 45 values identical |
| job108_gcag_ablation | main_method/results/gcag_ablation_job108/gcag_v2_comparisons.csv | PASS | max |diff| 0 |
| job108_gcag_ablation | main_method/results/gcag_ablation_job108/gcag_v2_oof.csv | PASS | max |diff| 0 |
| job108_gcag_ablation | main_method/results/gcag_ablation_job108/gcag_v2_results.csv | PASS | max |diff| 0 |
| job108_gcag_ablation | main_method/results/gcag_ablation_job108/gcag_v2_summary.json | PASS | 54 values identical |
| pointnet2 | main_method/results/pointnet2/pointnet2_check.txt | KNOWN DIFF | 12 lines differ; PointNet++ is not bit-exact on GPU (likely torch.gather in training); ensemble MAE 0.5959 -> 0.5949 Gy (within 0.02 Gy) |
| pointnet2 | main_method/results/pointnet2/pointnet2_oof.csv | KNOWN DIFF | max |diff| 3.6; PointNet++ is not bit-exact on GPU (likely torch.gather in training); ensemble MAE 0.5959 -> 0.5949 Gy (within 0.02 Gy) |
| pointnet2 | main_method/results/pointnet2/pointnet2_train_log.json | KNOWN DIFF | 68 values differ, e.g. ['0.best_epoch', '0.inner_val_mae_gy', '0.test_mae_gy']; PointNet++ is not bit-exact on GPU (likely torch.gather in training); ensemble MAE 0.5959 -> 0.5949 Gy (within 0.02 Gy) |
| job99_q5_t1 | experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_patient_audit.csv | PASS | max |diff| 0 |
| job99_q5_t1 | experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_prior_comparisons.csv | PASS | both files empty (no comparison was run, as in the original) |
| job99_q5_t1 | experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_prior_oof.csv | PASS | max |diff| 0 |
| job99_q5_t1 | experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_prior_results.csv | PASS | max |diff| 0 |
| job99_q5_t1 | experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_summary.json | PASS | 29 values identical |
| job101_q5_unet | experiments/07_q5_dense_unet/results/q5_unet_comparisons.csv | PASS | max |diff| 0 |
| job101_q5_unet | experiments/07_q5_dense_unet/results/q5_unet_oof.csv | PASS | max |diff| 0 |
| job101_q5_unet | experiments/07_q5_dense_unet/results/q5_unet_per_fold.csv | PASS | max |diff| 0 |
| job101_q5_unet | experiments/07_q5_dense_unet/results/q5_unet_results.csv | PASS | max |diff| 0 |
| job101_q5_unet | experiments/07_q5_dense_unet/results/q5_unet_summary.json | PASS | 37 values identical |
