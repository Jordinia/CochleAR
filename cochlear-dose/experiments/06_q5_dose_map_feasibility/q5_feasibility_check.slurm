#!/bin/bash
#SBATCH --job-name=q5-feasibility
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
## Uncomment if your cluster requires a partition/account:
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the cochlear-dose/ folder: submit from there
cd "$PROJECT"
REPO="${REPO:-$(dirname "$PROJECT")}"   # Jordhie's repo = the folder above cochlear-dose/
ENV_PATH="${ENV_PATH:-$PROJECT/env-pointnet}"        # same env as the PointNet jobs
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }

echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-local}"
echo "repo commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"

echo "== GPU check (for the training step)"
sinfo -o "%P %G %l %a" 2>/dev/null | head -20 || echo "sinfo not available"
nvidia-smi -L 2>/dev/null || echo "no GPU visible on this node"
"$PY" -c "import torch; print('torch:', torch.__version__, '| cuda available:', torch.cuda.is_available())" 2>/dev/null \
  || echo "torch not importable in $ENV_PATH"

# FRAME=T1 -> T1 structure set, the label's definition (output in results/t1_outlines_job99)
# EXTRA_ARGS="--limit 3" -> 3-patient smoke test first
FRAME="${FRAME:-T2}"
OUT="$PROJECT/experiments/06_q5_dose_map_feasibility/results/t2_outlines_job98"
[ "$FRAME" = "T1" ] && OUT="$PROJECT/experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99"
"$PY" experiments/06_q5_dose_map_feasibility/q5_feasibility_check.py \
  --data "$PROJECT/dataset" \
  --repo "$REPO" \
  --frame "$FRAME" \
  --out "$OUT" \
  --baseline-oof "$PROJECT/main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv" \
  --workers "${SLURM_CPUS_PER_TASK:-4}" \
  ${EXTRA_ARGS:-}
