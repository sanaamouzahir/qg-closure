#!/bin/bash
#SBATCH --job-name=hoi-bench
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-0                           # ALWAYS overridden on the command line (see usage); one task = one (setting, scheme) pair
#SBATCH --output=logs/bench_%A_%a.out
# usage (from the repo root; logs/ must exist BEFORE sbatch, Slurm opens the log file first):
#   mkdir -p logs
#   SCHEMES="SANAA5-ML-v2 SANAA5-ML-clean ARK3 ARK3-NI ETDRK4 EXPRB43 ROS3P SDIRK3 BDF4"
#   N=$(python3 -m HighOrderIntegration.benchmark.group count T0campaign "$SCHEMES")      # pairs = settings x schemes (ETDRK4/EXPRB43 only to M = 512)
#   GROUP=T0campaign SCHEMES="$SCHEMES" sbatch --array=0-$((N-1))%50 scripts/orcd_benchmark.sbatch
# chunking (MaxSubmitJobs = 500 per user): task index = OFFSET + SLURM_ARRAY_TASK_ID, e.g. N = 900:
#   GROUP=T3sweep SCHEMES="$SCHEMES" OFFSET=0   sbatch --array=0-399%50 scripts/orcd_benchmark.sbatch
#   GROUP=T3sweep SCHEMES="$SCHEMES" OFFSET=400 sbatch --array=0-399%50 scripts/orcd_benchmark.sbatch   (after the first drains)
#   GROUP=T3sweep SCHEMES="$SCHEMES" OFFSET=800 sbatch --array=0-99%50  scripts/orcd_benchmark.sbatch
# A finished Nt (row file present) is kept, so a resubmitted pair only runs what is missing.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
: "${GROUP:?set GROUP (T0, T1, ...)}"; : "${SCHEMES:?set SCHEMES (space-separated registry names)}"
VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}
source "$VENV/bin/activate"
export HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}    # rows on scratch; models/ stay in the repo
ROOT_REAL=$(realpath -m "$HOI_ROOT")
if [ -z "$ROOT_REAL" ] || [ "$ROOT_REAL" = "/" ]; then echo "refusing HOI_ROOT=$HOI_ROOT (resolves to '$ROOT_REAL')" >&2; exit 2; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
IDX=$(( ${OFFSET:-0} + SLURM_ARRAY_TASK_ID ))
echo "group=$GROUP schemes=[$SCHEMES] index=$IDX HOI_ROOT=$ROOT_REAL venv=$VENV python=$(command -v python3)"
python3 -m HighOrderIntegration.benchmark.group run "$GROUP" "$SCHEMES" "$IDX"
