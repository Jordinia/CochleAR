#!/bin/bash
#SBATCH --job-name=vsseg-cochlea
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
ENV_PATH="${ENV_PATH:-$PROJECT/env}"
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }

# EXTRA_ARGS="--limit 3" runs a quick smoke test on 3 patients
"$PY" experiments/01_cochlea_sparing/cochlea_check.py \
  --data "$PROJECT/dataset" \
  --out "$PROJECT/checks/cochlea" \
  --workers "${SLURM_CPUS_PER_TASK:-4}" \
  ${EXTRA_ARGS:-}
