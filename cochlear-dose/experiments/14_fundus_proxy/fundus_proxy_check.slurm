#!/bin/bash
#SBATCH --job-name=fundus-proxy
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
## Uncomment if your cluster requires a partition/account:
##SBATCH --partition=<partition>
##SBATCH --account=<account>
#
# Fundus proxy probe (CPU only, no training). Rule and proxy are in the docstring of fundus_proxy_check.py.
# Quick test on 3 patients first:  EXTRA_ARGS="--limit 3" sbatch experiments/14_fundus_proxy/fundus_proxy_check.slurm

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the cochlear-dose/ folder: submit from there
cd "$PROJECT"
REPO="${REPO:-$(dirname "$PROJECT")}"   # Jordhie's repo = the folder above cochlear-dose/
ENV_PATH="${ENV_PATH:-$PROJECT/env-q1q3}"            # same env as aperture_check (scipy, pandas, pydicom)
PY="$ENV_PATH/bin/python"
OOF="${OOF:-$PROJECT/experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv}"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }
[ -d "$REPO/datasets" ] || { echo "No repo at $REPO; submit with REPO=/path/to/GammaKnife_Cochlear_Dose"; exit 1; }
[ -f "$OOF" ] || { echo "No GCAG predictions at $OOF; submit with OOF=/path/to/gcag_v2_oof.csv"; exit 1; }
echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-local} | repo commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "GCAG oof md5: $(md5sum "$OOF" | cut -d' ' -f1)"
"$PY" -c "import matplotlib" 2>/dev/null && echo "matplotlib: yes (QA sheet)" || echo "matplotlib: no (no QA sheet)"

"$PY" experiments/14_fundus_proxy/fundus_proxy_check.py \
  --data "$PROJECT/dataset" \
  --repo "$REPO" \
  --oof "$OOF" \
  --out "$PROJECT/experiments/14_fundus_proxy/results" \
  --workers "${SLURM_CPUS_PER_TASK:-4}" \
  ${EXTRA_ARGS:-}
