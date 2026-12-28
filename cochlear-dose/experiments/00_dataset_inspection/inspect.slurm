#!/bin/bash
#SBATCH --job-name=vsseg-inspect
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
## No GPU needed: this job only reads DICOM headers.
## Uncomment and fill in if your cluster requires them (see: sinfo -s):
##SBATCH --partition=<partition>
##SBATCH --account=<account>

set -euo pipefail
PROJECT="${PROJECT:-${SLURM_SUBMIT_DIR:-$PWD}}"   # the cochlear-dose/ folder: submit from there
cd "$PROJECT"
# The mamba env lives inside the project folder. Find it by its conda-meta folder,
# or set ENV_PATH yourself when submitting.
ENV_PATH="${ENV_PATH:-$(dirname "$(find "$PROJECT" -maxdepth 3 -type d -name conda-meta -print -quit)")}"
PY="$ENV_PATH/bin/python"
[ -x "$PY" ] || { echo "No mamba env found under $PROJECT; submit with ENV_PATH=/path/to/env"; exit 1; }
echo "using env: $ENV_PATH"

"$PY" experiments/00_dataset_inspection/inspect_dataset.py \
  --data "$PROJECT/dataset" \
  --out "$PROJECT/experiments/00_dataset_inspection" \
  --workers "${SLURM_CPUS_PER_TASK:-4}"
