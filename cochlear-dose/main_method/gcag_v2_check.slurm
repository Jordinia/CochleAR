#!/bin/bash
#SBATCH --job-name=gcag-v2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
## Uncomment if your cluster requires a partition/account or has a GPU queue:
##SBATCH --partition=<partition>
##SBATCH --account=<account>
##SBATCH --gres=gpu:1
#
# Trains every arm x fold of gcag_v2_check.py as its own process on one GPU (3 arms x 5 folds = 15, plus the
# shuffled-target control), MAX_PAR at a time, then merges them and runs the pre-registered analysis.
# Each fold x seed has its own fixed seed, so the split gives the same results as one long run.
#   ARMS=gcag_rerun,gcag_plus,gcag_plus_mri   (default; the ablation arms can be listed too)
#   MAX_PAR=16       processes at once (default 16; each uses 1 CPU thread)
#   USE_MPS=1        start NVIDIA MPS for this job so the processes share the GPU at the same time
#                    (falls back to normal time-sharing if MPS can't start)
#   MPS_THREAD_PCT=  optional cap on each process's share of the GPU's compute units (e.g. 25);
#                    leave unset for MPS's default dynamic sharing
#   EXTRA_ARGS="--max-epochs 2 --seeds 1 --limit 40" OUT=...   quick test of the launcher (no analysis)

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the cochlear-dose/ folder: submit from there
cd "$PROJECT"
REPO="${REPO:-$(dirname "$PROJECT")}"   # Jordhie's repo = the folder above cochlear-dose/
ENV_PATH="${ENV_PATH:-$PROJECT/env-pointnet}"
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }
CLOUD="${CLOUD:-$PROJECT/main_method/results/pointnet_l0_job92/point_clouds_142.npz}"
[ -f "$CLOUD" ] || CLOUD="$PROJECT/main_method/results/pointnet_l0_job92/point_clouds_142.npz"
# job 93 predictions (Gaussian process, Elastic Net, PointNet): set BASELINE if it lives elsewhere
BASELINE="${BASELINE:-$PROJECT/main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv}"
[ -f "$BASELINE" ] || BASELINE="$PROJECT/main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv"
[ -f "$BASELINE" ] || { echo "No job 93 predictions found; submit with BASELINE=/path/to/ablation_oof_predictions.csv"; exit 1; }
ARMS="${ARMS:-gcag_rerun,gcag_plus,gcag_plus_mri}"
OUT="${OUT:-$PROJECT/experiments/08_gcag_improved_mri/results/job105}"
mkdir -p "$OUT/worker_logs"
rm -f "$OUT"/worker_logs/*.log   # old worker logs would confuse the success check
COMMON=(--repo "$REPO" --clouds-npz "$CLOUD" --inputs-npz "$PROJECT/main_method/results/gcag_inputs_job103/gcag_inputs_142.npz"
        --baseline-oof "$BASELINE"
        --out "$OUT")

echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-local} | arms=$ARMS | out=$OUT | cloud=$CLOUD"
echo "repo commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "baseline: $BASELINE | md5 $(md5sum "$BASELINE" | cut -d' ' -f1) (job 93 = 914fc4366c53e2f927162b4d88318928)"
"$PY" -c "import pandas as pd; d=pd.read_csv('$BASELINE'); print(f'baseline PointNet MAE {(d.pred_B_rerun_ens-d.co_dmean_gy).abs().mean():.5f} Gy (job 93 = 0.57277)')"
"$PY" main_method/gcag_v2_check.py --selftest || { echo "selftest failed"; exit 1; }

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
MAX_PAR="${MAX_PAR:-16}"
if [ "${USE_MPS:-0}" = "1" ]; then
  export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps-pipe-${SLURM_JOB_ID:-$$}"
  export CUDA_MPS_LOG_DIRECTORY="/tmp/mps-log-${SLURM_JOB_ID:-$$}"
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d; then
    echo "MPS: started (pipe $CUDA_MPS_PIPE_DIRECTORY)"
    trap 'echo quit | nvidia-cuda-mps-control; echo "MPS: stopped"' EXIT
    [ -n "${MPS_THREAD_PCT:-}" ] && export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE="$MPS_THREAD_PCT" \
      && echo "MPS: each process capped at ${MPS_THREAD_PCT}% of the GPU's compute units"
  else
    echo "MPS: could not start, continuing with normal GPU time-sharing"
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
  fi
fi

launch() {   # name, then extra args
  local NAME="$1"; shift
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_PAR" ]; do wait -n 2>/dev/null || sleep 1; done
  "$PY" main_method/gcag_v2_check.py "${COMMON[@]}" "$@" --no-analyse ${EXTRA_ARGS:-} > "$OUT/worker_logs/$NAME.log" 2>&1 &
  echo "$(date +%H:%M:%S) started $NAME (pid $!)"
}
if [[ ",$ARMS," == *",gcag_plus,"* ]]; then
  launch shuffle_control --shuffle-only
fi
for ARM in ${ARMS//,/ }; do
  for F in 0 1 2 3 4; do
    launch "${ARM}_f${F}" --arms "$ARM" --folds "$F"
  done
done
wait
FAILED=0
for LOG in "$OUT"/worker_logs/*.log; do
  if ! grep -qE "Parts saved|Smoke test done" "$LOG"; then
    FAILED=$((FAILED + 1)); echo "FAILED: $(basename "$LOG")"; tail -n 8 "$LOG"
  fi
done
echo "$(date +%H:%M:%S) all workers finished, failed: $FAILED"
grep -h "shuffled control" "$OUT"/worker_logs/*.log
grep -h '"sec"' "$OUT"/worker_logs/*_f*.log | awk -F'"sec": ' '{s+=$2; n++} END {if (n) printf "trainings: %d, summed training time %.1f min\n", n, s/60}'

if [[ "${EXTRA_ARGS:-}" == *"--limit"* ]]; then
  echo "Test run: no merge."
  exit 0
fi
"$PY" main_method/gcag_v2_check.py "${COMMON[@]}" --arms "$ARMS" --merge-only
