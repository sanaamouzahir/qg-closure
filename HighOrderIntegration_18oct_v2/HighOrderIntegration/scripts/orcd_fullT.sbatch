#!/bin/bash
#SBATCH --job-name=hoi-fullT
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/fullT_%j.out
# Full-time-T validation runs (Sanaa 20 Oct, ml/validation/fullT.py): v2 ML arm (SANAA5-ML-v2) vs SANAA-5 exact (rHEM3), the
# first validation setting of F1 F2 F3 F4 F6 at M = 512, Nt = fullT.NT_CHOICE; one job = one (ARM, PR = picard_rate), its 5
# families serially (Sanaa 20 Oct: 4 jobs, at most 2 at once).
# Validation runs go on mit_normal_gpu (Sanaa), one GPU requested (any type), one core, threads 1. The scheme itself is CPU numpy.
# usage (from the deploy root, i.e. the folder holding HighOrderIntegration/; logs/ is created here):
#   ARM=ML    PR=0.5        HOI_MODELS=<dir with estimator3_v2, predictor3_v2> sbatch scripts/orcd_fullT.sbatch
#   ARM=exact PR=0.5 REFS=1 HOI_MODELS=<same> sbatch scripts/orcd_fullT.sbatch     # REFS=1: + the 5 Radau references, AFTER the runs
#   ARM="mlPred mlEst" PR=0.9 TRACE_FAM=F4 TRACE_ARMS="ML exact mlPred mlEst" ... : attribution arms + the F4 pass traces
#   (ARM unset = ML and exact; M=<n> = the grid, default 512; M != 512 writes to results/validation/*/fullT_M<n>)
# then the table (anywhere the results are): python3 -m HighOrderIntegration.ml.validation.fullT table
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
: "${PR:?set PR=<picard_rate>}"; : "${HOI_MODELS:?set HOI_MODELS to the folder with estimator3_v2 and predictor3_v2}"
export HOI_MODELS
VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}
source "$VENV/bin/activate"
export HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}
ROOT_REAL=$(realpath -m "$HOI_ROOT")
if [ -z "$ROOT_REAL" ] || [ "$ROOT_REAL" = "/" ]; then echo "refusing HOI_ROOT=$HOI_ROOT (resolves to '$ROOT_REAL')" >&2; exit 2; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for f in estimator3_v2 predictor3_v2; do test -f "$HOI_MODELS/$f/weights.pkl" || { echo "missing $HOI_MODELS/$f/weights.pkl" >&2; exit 2; }; done
echo "job=$SLURM_JOB_ID node=$(hostname) ARM=${ARM:-ML exact} PR=$PR M=${M:-512} REFS=${REFS:-0} TRACE=${TRACE_FAM:-}:${TRACE_ARMS:-} HOI_ROOT=$ROOT_REAL HOI_MODELS=$HOI_MODELS python=$(command -v python3) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | tr '\n' ';')"
nbad=0
for fam in F1 F2 F3 F4 F6; do
  for arm in ${ARM:-ML exact}; do
    python3 -m HighOrderIntegration.ml.validation.fullT run "$fam" "$arm" "$PR" M="${M:-512}" || { echo "RUN FAILED $fam $arm $PR"; nbad=$((nbad+1)); }
  done
done
if [ -n "${TRACE_FAM:-}" ]; then       # optional pass-by-pass traces (untimed diagnostic runs): TRACE_FAM=F4 TRACE_ARMS="ML exact mlPred mlEst"
  for arm in ${TRACE_ARMS:-ML exact}; do python3 -m HighOrderIntegration.ml.validation.fullT trace "$TRACE_FAM" "$arm" "$PR" M="${M:-512}" || { echo "TRACE FAILED $TRACE_FAM $arm $PR"; nbad=$((nbad+1)); }; done
fi
if [ "${REFS:-0}" = "1" ]; then
  for fam in F1 F2 F3 F4 F6; do python3 -m HighOrderIntegration.ml.validation.fullT ref "$fam" M="${M:-512}" || { echo "REF FAILED $fam"; nbad=$((nbad+1)); }; done
fi
echo "done: $nbad failed"; exit $(( nbad > 0 ))
