#!/bin/bash
#SBATCH --job-name=hoi-refcache
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-0                           # ALWAYS overridden on the command line; one task = one setting with M >= MMIN
#SBATCH --output=logs/refcache_%A_%a.out
# The reference of every comparator setting with M >= MMIN (512, R13), once per setting (benchmark/refcache.py):
# Radau IIA rtol 1e-12 (banded sparse Jacobian; dense on F5) + the floor solve at rtol 1e-10, written with its provenance to
# $HOI_ROOT/results/testing/pkl/ref_cache/. Cole-Hopf settings (F3 sindecay n=0): Radau is the reference (ruling 2026-10-20); the series is an extra in the meta.
# Not a timing job: 8 threads for the LU only. REVIEW BEFORE RUN; pilot one index first.
# usage (from the repo root):
#   mkdir -p logs
#   REFGROUPS=T3sweep,T3,T7,T1,T2,T4,T5,T6,T0campaign
#   N=$(python3 -m HighOrderIntegration.benchmark.refcache list $REFGROUPS 512 | wc -l)
#   REFGROUPS=$REFGROUPS sbatch --array=0-$((N-1)) scripts/orcd_refcache.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
: "${REFGROUPS:?set REFGROUPS (comma list, e.g. T3sweep,T3,T7)}"; MMIN=${MMIN:-512}
VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}
source "$VENV/bin/activate"
export HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}
ROOT_REAL=$(realpath -m "$HOI_ROOT")
if [ -z "$ROOT_REAL" ] || [ "$ROOT_REAL" = "/" ]; then echo "refusing HOI_ROOT=$HOI_ROOT (resolves to '$ROOT_REAL')" >&2; exit 2; fi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK   # LU threads (not a timed run)
echo "groups=$REFGROUPS index=$SLURM_ARRAY_TASK_ID MMIN=$MMIN HOI_ROOT=$ROOT_REAL node=$(hostname) python=$(command -v python3)"
/usr/bin/time -v python3 -m HighOrderIntegration.benchmark.refcache build "$REFGROUPS" "$SLURM_ARRAY_TASK_ID" "$MMIN"
