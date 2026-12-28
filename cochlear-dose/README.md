# CochleAR: predicting the cochlear dose of Gamma Knife plans from anatomy

AIIM Group 4 final project (NTU). We predict the mean cochlear dose of Gamma Knife radiosurgery plans for vestibular schwannoma from the tumour and cochlea outlines, test whether MRI intensity adds anything, and use the prediction as a check on finished plans.

## Results (142 patients, 5-fold cross-validation)

| Model | MAE (Gy) |
|---|---|
| GCAG: points + 19 geo (main model) | 0.572 |
| PointNet: points + 19 geo | 0.573 |
| PointNet: points + 19 geo + T2 MRI | 0.588 |
| PointNet++: points + 19 geo | 0.596 |
| U-Net, full dose map | 0.599 |
| Gaussian process (19 geo) | 0.624 |
| Elastic Net, normalized (19 geo) | 0.626 |
| Median guess | 0.758 |

MRI adds nothing beyond the masks. CochleAR can be used at two moments:
- **Before planning**: the per-patient range warns when the anatomy puts the 4 Gy objective at risk (18 to 22 of the 26 plans above 4 Gy caught) and can clear clearly low-dose patients (up to 43 with no miss).
- **After planning**: the same range is a plan check; it flags 46% of deliberately worsened plans that are still under 4 Gy, which a 4 Gy rule cannot see, at the same alarm rate.

## Start here

- `HANDOFF.md`: setup, how to reproduce, experiment index, gotchas.
- `main_method/README.md`: the main model, related models, ablations and the numbers a rerun must match.
- `experiments/*/README.md`: one page per experiment.
- `reports/CochleAR_report.pdf`: the full report.
- `verification/`: a notebook that recomputes every reported number, and a script that reruns all jobs on the server and checks every value.

This folder lives inside Jordhie's repo as `cochlear-dose/`; our scripts read his tables and baseline code from the folder above (`../datasets`, `../scripts`, `../src`). Work from `cochlear-dose/`:

```bash
cd cochlear-dose
# put the VS-SEG data in cochlear-dose/dataset/ (see dataset/README.md), make an env from environment/requirements.txt, then:
sbatch main_method/pointnet_l0_check.slurm
```
