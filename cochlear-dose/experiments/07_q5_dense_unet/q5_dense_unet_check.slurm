#!/bin/bash
#SBATCH --job-name=q5-dense-unet
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
## Uncomment if your cluster requires a partition/account or has a GPU queue:
##SBATCH --partition=<partition>
##SBATCH --account=<account>
##SBATCH --gres=gpu:1

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the cochlear-dose/ folder: submit from there
cd "$PROJECT"
REPO="${REPO:-$(dirname "$PROJECT")}"   # Jordhie's repo = the folder above cochlear-dose/
ENV_PATH="${ENV_PATH:-$PROJECT/env-pointnet}"        # same PyTorch env as the PointNet jobs
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }

echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-local}"
echo "repo commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
"$PY" -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"

# EXTRA_ARGS="--epochs 2 --seeds 42 --folds 0" -> timing smoke test (a few minutes), no analysis
OUT="${OUT:-$PROJECT/experiments/07_q5_dense_unet/results}"
"$PY" experiments/07_q5_dense_unet/q5_dense_unet_check.py \
  --cubes "$PROJECT/experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_cubes_142.npz" \
  --prior-oof "$PROJECT/experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_prior_oof.csv" \
  --repo "$REPO" \
  --out "$OUT" \
  --baseline-oof "$PROJECT/main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv" \
  ${EXTRA_ARGS:-}
