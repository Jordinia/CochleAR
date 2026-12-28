#!/bin/bash
#SBATCH --job-name=pointnet2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
## Uncomment if your cluster requires a partition/account or has a GPU queue:
##SBATCH --partition=<partition>
##SBATCH --account=<account>
##SBATCH --gres=gpu:1
#
# PointNet++ vs PointNet (rule in the docstring of pointnet2_check.py). Trains the 5 folds as 5 parallel processes on
# one GPU (each fold x seed has its own fixed seed, so splitting the work does not change results), then merges.
# Quick test of the launcher:  EXTRA_ARGS="--max-epochs 2 --seeds 1 --limit 40" sbatch main_method/pointnet2_check.slurm

set -uo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the cochlear-dose/ folder: submit from there
cd "$PROJECT"
REPO="${REPO:-$(dirname "$PROJECT")}"   # Jordhie's repo = the folder above cochlear-dose/
ENV_PATH="${ENV_PATH:-$PROJECT/env-pointnet}"
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No python at $PY; submit with ENV_PATH=/path/to/env"; exit 1; }
CLOUD="${CLOUD:-$PROJECT/main_method/results/pointnet_l0_job92/point_clouds_142.npz}"
[ -f "$CLOUD" ] || CLOUD="$PROJECT/main_method/results/pointnet_l0_job92/point_clouds_142.npz"
[ -f "$CLOUD" ] || { echo "No point clouds found; submit with CLOUD=/path/to/point_clouds_142.npz"; exit 1; }
BASELINE="${BASELINE:-$PROJECT/main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv}"
[ -f "$BASELINE" ] || BASELINE="$PROJECT/main_method/results/pointnet_ablation_job93/ablation_oof_predictions.csv"
GCAG="${GCAG:-$PROJECT/experiments/08_gcag_improved_mri/results/job105/gcag_v2_oof.csv}"
for F in "$BASELINE" "$GCAG"; do [ -f "$F" ] || { echo "Missing $F"; exit 1; }; done
OUT="${OUT:-$PROJECT/main_method/results/pointnet2}"
mkdir -p "$OUT/worker_logs"
rm -f "$OUT"/worker_logs/*.log
COMMON=(--repo "$REPO" --clouds-npz "$CLOUD" --baseline-oof "$BASELINE" --gcag-oof "$GCAG" --out "$OUT")

echo "SLURM_JOB_ID: ${SLURM_JOB_ID:-local} | out=$OUT | cloud=$CLOUD"
echo "repo commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "baseline md5 $(md5sum "$BASELINE" | cut -d' ' -f1) (job 93 = 914fc4366c53e2f927162b4d88318928)"
"$PY" main_method/pointnet2_check.py --selftest || { echo "selftest failed"; exit 1; }

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for F in 0 1 2 3 4; do
  "$PY" main_method/pointnet2_check.py "${COMMON[@]}" --folds "$F" --no-analyse ${EXTRA_ARGS:-} \
    > "$OUT/worker_logs/fold$F.log" 2>&1 &
  echo "$(date +%H:%M:%S) started fold $F (pid $!)"
done
wait
FAILED=0
for LOG in "$OUT"/worker_logs/*.log; do
  grep -qE "Parts saved|Smoke test done" "$LOG" || { FAILED=$((FAILED + 1)); echo "FAILED: $(basename "$LOG")"; tail -n 8 "$LOG"; }
done
echo "$(date +%H:%M:%S) workers finished, failed: $FAILED"
grep -h '"sec"' "$OUT"/worker_logs/*.log | awk -F'"sec": ' '{s+=$2; n++} END {if (n) printf "trainings: %d, summed time %.1f min\n", n, s/60}'
if [[ "${EXTRA_ARGS:-}" == *"--limit"* ]]; then echo "Test run: no merge."; exit 0; fi
[ "$FAILED" -eq 0 ] || exit 1
"$PY" main_method/pointnet2_check.py "${COMMON[@]}" --merge-only
