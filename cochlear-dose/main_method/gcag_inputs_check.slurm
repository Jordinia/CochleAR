#!/bin/bash
#SBATCH --job-name=gcag-inputs
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
## Uncomment if your cluster requires a partition/account:
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the cochlear-dose/ folder: submit from there
cd "$PROJECT"
REPO="${REPO:-$(dirname "$PROJECT")}"   # Jordhie's repo = the folder above cochlear-dose/
ENV_PATH="${ENV_PATH:-$PROJECT/env-pointnet}"        # same env as job 96 (needs SimpleITK)
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }
# job 92 point-cloud cache: set CLOUD if it lives elsewhere on the server
CLOUD="${CLOUD:-$PROJECT/main_method/results/pointnet_l0_job92/point_clouds_142.npz}"
[ -f "$CLOUD" ] || CLOUD="$PROJECT/main_method/results/pointnet_l0_job92/point_clouds_142.npz"
[ -f "$CLOUD" ] || { echo "No point-cloud cache found; submit with CLOUD=/path/to/point_clouds_142.npz"; exit 1; }

echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-local}"
echo "repo commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown) | cloud cache: $CLOUD"

# EXTRA_ARGS="--limit 3" -> 3-patient smoke test first (use OUT=... to keep it apart)
OUT="${OUT:-$PROJECT/main_method/results/gcag_inputs_job103}"
"$PY" main_method/gcag_inputs_check.py \
  --data "$PROJECT/dataset" \
  --repo "$REPO" \
  --cloud-npz "$CLOUD" \
  --mri96-npz "$PROJECT/experiments/05_mri_pointnet/results/mri_point_channels_142.npz" \
  --out "$OUT" \
  --workers "${SLURM_CPUS_PER_TASK:-4}" \
  ${EXTRA_ARGS:-}
