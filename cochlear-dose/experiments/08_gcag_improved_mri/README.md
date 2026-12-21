# 08 GCAG "improved" and GCAG + MRI

**Question.** Can GCAG be improved (a whole-tumour summary for every point, plus learning the dose at each cochlea point), and does MRI help on top?

**Log.** `docs/research_log/2026-12-20.md`, 21:24 (job 105) and 21:41 (jobs 106, 107).

**Result.**
- "GCAG improved" is worse: 0.604 Gy vs 0.572 for plain GCAG (+0.032, 95% CI +0.001 to +0.065).
- "GCAG improved + MRI": 0.587 Gy, not better than "improved" under the rule (-0.017, -0.054 to +0.017). The MRI gates stayed near zero.
- Ablation (jobs 106, 107): the tumour summary is what hurts (0.590); the cochlea-point doses are neutral (0.577) but sharpen the attention.

**Code.** Arms of `main_method/gcag_v2_check.py` (same model file as the main method, `cochlear_dose/models/gcag_variants.py`). The inputs (point doses, MRI readings) come from `main_method/gcag_inputs_check.py` (job 103).

```bash
sbatch main_method/gcag_v2_check.slurm   # default ARMS = gcag_rerun,gcag_plus,gcag_plus_mri -> results/job105
ARMS=gcag_rerun,gcag_summary_only,gcag_pointdose_only OUT=$PWD/experiments/08_gcag_improved_mri/results/jobs106_107 sbatch main_method/gcag_v2_check.slurm
```

**Outputs.** `results/job105/` and `results/jobs106_107/`: predictions (`gcag_v2_oof.csv`), comparisons, summaries, worker logs. The per-fold `.npz` parts are on the server only.

**Note.** `results/job105/gcag_v2_oof.csv`, column `pred_gcag_rerun_ens`, is the GCAG prediction that the clinical and error analyses read. It is identical to plain GCAG in jobs 94 and 108.
