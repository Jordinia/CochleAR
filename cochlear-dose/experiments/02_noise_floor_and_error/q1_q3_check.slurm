#!/bin/bash
#SBATCH --job-name=q1-q3-check
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
## CPU only, no GPU. Uncomment and fill in if your cluster requires them (sinfo -s):
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the cochlear-dose/ folder: submit from there
cd "$PROJECT"
REPO="${REPO:-$(dirname "$PROJECT")}"   # Jordhie's repo = the folder above cochlear-dose/
ENV_PATH="${ENV_PATH:-$PROJECT/env}"                # env with Jordhie's requirements.txt
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }
[ -d "$REPO/scripts" ] || { echo "No repo at $REPO; submit with REPO=/path/to/GammaKnife_Cochlear_Dose"; exit 1; }
echo "repo commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"

# EXTRA_ARGS="--n-boot 50" runs a quick dry pass
"$PY" experiments/02_noise_floor_and_error/q1_q3_check.py \
  --repo "$REPO" \
  --out "$PROJECT/checks/q1_q3" \
  ${EXTRA_ARGS:-}
