# 10 Clinical checks: rule-out, 4 Gy warning, CochleAR plan check

**Question.** What is each model worth in practice: flagging plans above 4 Gy, ruling patients out, and checking finished plans (CochleAR)?

The scripts cover the two ways to use CochleAR (report section 8):
- **Before planning** (expected dose and range against the 4 Gy objective): `flag_metrics*.py` (sorting and rule-out), `warning_conformal.py`, `warning_group_check.py`, `warning_robustness.py`.
- **After planning** (plan check against the plan's own cochlear dose): `plan_check_flags.py`, `plan_check_planted.py`, `plan_check_planted_groups.py`, `plan_check_cross4.py`, `group_flag_check.py`.
- Both: `gcag_vs_pointnet.py` compares GCAG versions with PointNet in each framing.

Run everything from the `cochlear-dose/` folder (the one with `HANDOFF.md`). SLURM jobs read `PROJECT` (default: the folder you submit from), `ENV_PATH` and `REPO` (default: the folder above `cochlear-dose/`); see `HANDOFF.md`. None of these train anything; they read saved predictions (and, where noted, the T1 cubes from `06`). Each script's docstring states the rule fixed before running.

| Script | Question | Log | Output | Result |
|---|---|---|---|---|
| `flag_metrics.py` | PointNet as a >4 Gy flag and rule-out | 12-20 01:53 | `flag_metrics_job93.txt` | AUC 0.886 (not better than baselines); clears 46 as under 4 Gy, 1 miss |
| `flag_metrics_gcag.py` | Same for GCAG | 12-20 01:58 | `flag_metrics_gcag_job94.txt` | AUC 0.897; clears 37, no misses |
| `flag_metrics_q5.py` | Same for the full-map U-Net | 12-20 20:01 | `flag_metrics_q5_job101.txt` | clears 43, no misses |
| `flag_metrics_gcag_v2.py` | Same for GCAG improved / + MRI | 12-20 21:24 | `flag_metrics_gcag_v2_job105.txt` | improved versions sort worse (0.862) |
| `warning_conformal.py` | Lichun's 4 Gy warning on every model | 12-20 21:58 | `warning_conformal_all.txt`, `.csv` | better models do not give a better warning (net benefit: Gaussian process 0.119, GCAG 0.105, PointNet 0.092) |
| `warning_robustness.py` | Are warning misses real, or label noise? | n/a | `warning_robustness.txt` | see the file |
| `plan_check_flags.py` | CochleAR after planning: how many plans get flagged? | 12-21 00:41 | `plan_check_flags.txt` | about 1 in 5 (26 to 30 of 142) |
| `plan_check_planted.py` | Do deliberately worsened plans get caught? | 12-21 20:12 | `plan_check_planted.txt` | detection per model and shift |
| `group_flag_check.py` | Per-distance-group flag line | 12-21 19:00 | `group_flag_check.txt` | fairer coverage; adopted, then reversed (next two rows) |
| `warning_group_check.py`, `plan_check_planted_groups.py` | Per-group line for the 4 Gy warning and planted plans | 12-21 20:12 | `warning_group_check.txt`, `plan_check_planted_groups.txt` | worse warning, misses more worse Near plans: back to the single line |
| `plan_check_cross4.py` | Worse plans a 4 Gy rule cannot see | 12-21 20:51 | `plan_check_cross4.txt`, `_patients.csv` | GCAG flags 42 of 92 (46%) worsened plans still under 4 Gy; the 4 Gy rule flags none |
| `gcag_vs_pointnet.py` | GCAG versions vs PointNet, before and after planning | n/a | `gcag_vs_pointnet.txt` | see the file |

```bash
python experiments/10_clinical/plan_check_cross4.py experiments/10_clinical/plan_check_cross4.txt
python experiments/10_clinical/flag_metrics.py main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv
```

**Checked during the cleanup.** All 13 scripts here reproduce their saved outputs byte for byte from the new layout.
