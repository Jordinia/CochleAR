#!/bin/bash
#SBATCH --job-name=pointnet-ablation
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
ENV_PATH="${ENV_PATH:-$PROJECT/env-pointnet}"        # exact CUDA PyTorch env from job 92
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }
[ -d "$REPO/scripts" ] || { echo "No repo at $REPO; submit with REPO=/path/to/GammaKnife_Cochlear_Dose"; exit 1; }

echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-local}"
echo "repo commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
"$PY" -c "import torch; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"

# Default runs Arms 1 & 2 (B rerun + C0 head-only) reusing job 92 cached point clouds.
# To also run optional Arm 3 (C2 zero-gated MRI):
#   EXTRA_ARGS="--run-c2 --data $PROJECT/dataset" sbatch main_method/pointnet_ablation_check.slurm
"$PY" main_method/pointnet_ablation_check.py \
  --repo "$REPO" \
  --clouds-npz "$PROJECT/main_method/results/pointnet_l0_job92/point_clouds_142.npz" \
  --job92-oof "$PROJECT/main_method/results/pointnet_l0_job92/pointnet_l0_oof_predictions.csv" \
  --out "$PROJECT/main_method/results/pointnet_ablation_job93" \
  --workers "${SLURM_CPUS_PER_TASK:-4}" \
  ${EXTRA_ARGS:-}
