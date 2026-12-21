#!/bin/bash
#SBATCH --job-name=surface-shape
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
## CPU only, no GPU. Uncomment and fill in if your cluster requires them (sinfo -s):
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the cochlear-dose/ folder: submit from there
cd "$PROJECT"
REPO="${REPO:-$(dirname "$PROJECT")}"   # Jordhie's repo = the folder above cochlear-dose/
ENV_PATH="${ENV_PATH:-$PROJECT/env-q1q3}"            # env with sklearn + scipy + pydicom + matplotlib
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }
[ -d "$REPO/scripts" ] || { echo "No repo at $REPO; submit with REPO=/path/to/GammaKnife_Cochlear_Dose"; exit 1; }
echo "repo commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"

# EXTRA_ARGS="--limit 3" runs a quick smoke test on 3 patients (features only, no refit)
"$PY" experiments/04_surface_shape_features/surface_shape_check.py \
  --data "$PROJECT/dataset" \
  --repo "$REPO" \
  --out "$PROJECT/checks/surface_shape" \
  --workers "${SLURM_CPUS_PER_TASK:-4}" \
  ${EXTRA_ARGS:-}
