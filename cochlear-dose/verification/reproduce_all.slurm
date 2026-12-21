#!/bin/bash
#SBATCH --job-name=reproduce-all
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out
## Uncomment if your cluster requires a partition/account or has a GPU queue:
##SBATCH --partition=<partition>
##SBATCH --account=<account>
##SBATCH --gres=gpu:1
#
# Reruns every job from the raw dataset with the tidied code and checks that every value matches the committed
# results (see verification/README.md). Submit from this repo folder (the one with HANDOFF.md):
#   sbatch verification/reproduce_all.slurm
#   STEPS=job92_pointnet,job93_pointnet_ablation sbatch verification/reproduce_all.slurm   # only some steps
#   EXTRA_ARGS="--tol 1e-6" sbatch verification/reproduce_all.slurm                       # allow float noise
# Finished steps are skipped when resubmitted (pass EXTRA_ARGS="--rerun" to redo them).
set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT"
mkdir -p logs
ENV_PATH="${ENV_PATH:-$PROJECT/env-pointnet}"
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }
"$PY" -c "import torch, sklearn; print('torch', torch.__version__, '| cuda', torch.cuda.is_available(), '| sklearn', sklearn.__version__)"
"$PY" -c "import skimage" 2>/dev/null && { echo "scikit-image is installed in $ENV_PATH: surfaces would differ from the saved runs. Remove it first."; exit 1; }
"$PY" verification/reproduce_all.py --data "${DATA:-$PROJECT/dataset}" --workers "${SLURM_CPUS_PER_TASK:-8}" \
  ${STEPS:+--steps "$STEPS"} ${EXTRA_ARGS:-}
