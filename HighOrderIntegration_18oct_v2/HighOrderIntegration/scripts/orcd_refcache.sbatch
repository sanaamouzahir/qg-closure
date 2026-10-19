#!/bin/bash
#SBATCH --job-name=hoi-refcache
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-0                           # ALWAYS overridden on the command line; one task = one setting with M >= MMIN
#SBATCH --output=logs/refcache_%A_%a.out
# The Radau reference (rtol 1e-12, dense Jacobian by n complex-step jvps, dense LU) once per T3sweep setting with M >= 2048,
# written to $HOI_ROOT/results/testing/pkl/ref_cache/ (benchmark/refcache.py). REVIEW BEFORE RUN. Pilot first (index of one M = 2048 setting).
# usage (from the repo root):
#   mkdir -p logs
#   N=$(python3 -m HighOrderIntegration.benchmark.refcache list T3sweep 2048 | wc -l)
#   GROUP=T3sweep sbatch --array=0-$((N-1)) scripts/orcd_refcache.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
: "${GROUP:?set GROUP (T3sweep)}"; MMIN=${MMIN:-2048}
VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}
source "$VENV/bin/activate"
export HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}
ROOT_REAL=$(realpath -m "$HOI_ROOT")
if [ -z "$ROOT_REAL" ] || [ "$ROOT_REAL" = "/" ]; then echo "refusing HOI_ROOT=$HOI_ROOT (resolves to '$ROOT_REAL')" >&2; exit 2; fi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK   # dense LU only
echo "group=$GROUP index=$SLURM_ARRAY_TASK_ID MMIN=$MMIN HOI_ROOT=$ROOT_REAL python=$(command -v python3)"
/usr/bin/time -v python3 -m HighOrderIntegration.benchmark.refcache build "$GROUP" "$SLURM_ARRAY_TASK_ID" "$MMIN"
