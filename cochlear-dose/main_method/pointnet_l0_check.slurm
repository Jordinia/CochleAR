#!/bin/bash
#SBATCH --job-name=pointnet-l0
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
## Uncomment if your cluster requires a partition/account or has a GPU queue:
##SBATCH --partition=<partition>
##SBATCH --account=<account>
##SBATCH --gres=gpu:1

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the cochlear-dose/ folder: submit from there
cd "$PROJECT"
REPO="${REPO:-$(dirname "$PROJECT")}"   # Jordhie's repo = the folder above cochlear-dose/
ENV_PATH="${ENV_PATH:-$PROJECT/env-q1q3}"            # override with PyTorch env if separate
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }
[ -d "$REPO/scripts" ] || { echo "No repo at $REPO; submit with REPO=/path/to/GammaKnife_Cochlear_Dose"; exit 1; }

echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-local}"
echo "repo commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
"$PY" -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())" || {
  echo "PyTorch not found in $ENV_PATH; resubmit with ENV_PATH=/path/to/torch-env"
  exit 1
}

# EXTRA_ARGS="--limit 3" runs a quick 3-patient point-cloud extraction smoke test (no training)
# EXTRA_ARGS="--clouds-npz main_method/results/pointnet_l0_job92/point_clouds_142.npz" reuses cached clouds
"$PY" main_method/pointnet_l0_check.py \
  --data "$PROJECT/dataset" \
  --repo "$REPO" \
  --out "$PROJECT/main_method/results/pointnet_l0_job92" \
  --workers "${SLURM_CPUS_PER_TASK:-4}" \
  ${EXTRA_ARGS:-}
