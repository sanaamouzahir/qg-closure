#!/bin/bash
#SBATCH --job-name=hoi-apost
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-23                          # one task = one validation setting (splits.settings('val'), 24), its full ladder
#SBATCH --output=logs/apost_%A_%a.out
# A-posteriori validation simulations (Sanaa R8 lane 4): ML scheme vs SANAA-5 without ML (SANAA5-num, R17), v5 back-end
# (Banded + stencil Jacobian, the benchmark selection; HOI_BACKEND=krylov only for a cross-check).
# usage (from the repo root; logs/ must exist before sbatch):
#   mkdir -p logs
#   ML=SANAA5-ML-v2 sbatch scripts/orcd_aposteriori.sbatch                     # production, once the v2 nets are in models/
#   ML=SANAA5-ML    sbatch --array=0,3,8,11 scripts/orcd_aposteriori.sbatch    # dry run on the 18 Oct nets
# then the full table (results/validation/{csv,md,json}/aposteriori/<ML>/aposteriori_full.*):
#   python3 -m HighOrderIntegration.ml.validation.aposteriori table ML=$ML
# A rerun of a task overwrites that setting's CSV. Before 2026-10-20 21:00, lower --time so the job ends before monthly_maint.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
ML=${ML:-SANAA5-ML-v2}; NOML=${NOML:-SANAA5-num}
VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}
source "$VENV/bin/activate"
export HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}
ROOT_REAL=$(realpath -m "$HOI_ROOT")
if [ -z "$ROOT_REAL" ] || [ "$ROOT_REAL" = "/" ]; then echo "refusing HOI_ROOT=$HOI_ROOT (resolves to '$ROOT_REAL')" >&2; exit 2; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "index=$SLURM_ARRAY_TASK_ID ML=$ML NOML=$NOML HOI_ROOT=$ROOT_REAL python=$(command -v python3)"
python3 -m HighOrderIntegration.ml.validation.aposteriori run "$SLURM_ARRAY_TASK_ID" ML="$ML" NOML="$NOML"
