#!/bin/bash
#SBATCH --job-name=q5-unet-par
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
## Uncomment if your cluster requires a partition/account or has a GPU queue:
##SBATCH --partition=<partition>
##SBATCH --account=<account>
##SBATCH --gres=gpu:1
#
# Trains the 10 parts (2 arms x 5 seeds) of q5_dense_unet_check.py as parallel processes on one GPU,
# MAX_PAR at a time, then merges them and runs the pre-registered analysis.
#   MAX_PAR=5        processes at once (default 5)
#   USE_MPS=1        try to start NVIDIA MPS for this job (falls back to normal sharing if it fails)
#   EPOCHS=2 FOLDS=0 OUT=...   quick test of the launcher (use a separate OUT; no merge with FOLDS != all)

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the cochlear-dose/ folder: submit from there
cd "$PROJECT"
REPO="${REPO:-$(dirname "$PROJECT")}"   # Jordhie's repo = the folder above cochlear-dose/
ENV_PATH="${ENV_PATH:-$PROJECT/env-pointnet}"
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }

MAX_PAR="${MAX_PAR:-5}"
SEEDS="${SEEDS:-42,123,2026,7,99}"
EPOCHS="${EPOCHS:-100}"
FOLDS="${FOLDS:-0,1,2,3,4}"
OUT="${OUT:-$PROJECT/experiments/07_q5_dense_unet/results}"
mkdir -p "$OUT/worker_logs"
COMMON=(--cubes "$PROJECT/experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_cubes_142.npz"
        --prior-oof "$PROJECT/experiments/06_q5_dose_map_feasibility/results/t1_outlines_job99/q5_prior_oof.csv"
        --repo "$REPO" --out "$OUT"
        --baseline-oof "$PROJECT/main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv")

echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-local} | MAX_PAR=$MAX_PAR | seeds=$SEEDS | epochs=$EPOCHS | folds=$FOLDS | out=$OUT"
"$PY" -c "import torch; p=torch.cuda.get_device_properties(0); print('torch', torch.__version__, '|', p.name, f'{p.total_memory/1e9:.1f} GB')" \
  || echo "GPU info not available"

if [ "${USE_MPS:-0}" = "1" ]; then
  export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps-pipe-${SLURM_JOB_ID:-$$}"
  export CUDA_MPS_LOG_DIRECTORY="/tmp/mps-log-${SLURM_JOB_ID:-$$}"
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d; then
    echo "MPS: started"
    trap 'echo quit | nvidia-cuda-mps-control; echo "MPS: stopped"' EXIT
  else
    echo "MPS: could not start, continuing with normal GPU sharing"
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
  fi
fi

for ARM in dense scalar; do
  for SEED in ${SEEDS//,/ }; do
    while [ "$(jobs -rp | wc -l)" -ge "$MAX_PAR" ]; do
      wait -n || true
    done
    LOG="$OUT/worker_logs/${ARM}_s${SEED}.log"
    "$PY" experiments/07_q5_dense_unet/q5_dense_unet_check.py "${COMMON[@]}" \
      --arms "$ARM" --seeds "$SEED" --epochs "$EPOCHS" --folds "$FOLDS" --no-analyse > "$LOG" 2>&1 &
    echo "$(date +%H:%M:%S) started ${ARM} seed ${SEED} (pid $!)"
  done
done
wait
FAILED=0
for LOG in "$OUT"/worker_logs/*.log; do
  if ! grep -qE "Part saved|Smoke test done" "$LOG"; then
    FAILED=$((FAILED + 1)); echo "FAILED: $(basename "$LOG")"; tail -n 5 "$LOG"
  fi
done
echo "$(date +%H:%M:%S) all workers finished, failed: $FAILED"
grep -h '"sec"' "$OUT"/worker_logs/*.log | tail -n 20
grep -h "Peak GPU memory" "$OUT"/worker_logs/*.log

if [ "$FOLDS" != "0,1,2,3,4" ]; then
  echo "Test run (FOLDS=$FOLDS): no merge."
  exit 0
fi
"$PY" experiments/07_q5_dense_unet/q5_dense_unet_check.py "${COMMON[@]}" --seeds "$SEEDS" --merge-only
