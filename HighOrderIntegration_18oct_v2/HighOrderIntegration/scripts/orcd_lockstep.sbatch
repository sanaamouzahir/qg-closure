#!/bin/bash
#SBATCH --job-name=hoi-lockstep
#SBATCH --partition=mit_normal                # CPU: numpy + CPU jax; never init JAX on the login node
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/lockstep_%j.out
#
# Lockstep numpy vs JAX predictor training (ruling 18 Oct evening: required because the 50-epoch fixed-epoch curves did not
# agree to 1e-10; laptop result in specs/reports/S2_trainer.md "Stage 3"). Per Adam step: max |param_np - param_jax| and
# the one-ulp JAX control; per epoch: val MSEs. Not submitted by the trainer; the launcher submits after the supervisor's go:
#   SEED=0 EPOCHS=50 sbatch scripts/orcd_lockstep.sbatch          (from the repo root; legacy data in HOI_DATA_LEGACY)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}
[ -f "$VENV/bin/activate" ] || { echo "VENV=$VENV has no bin/activate"; exit 2; }
source "$VENV/bin/activate"
export HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}
export HOI_DATA_LEGACY=${HOI_DATA_LEGACY:-$HOI_ROOT/data_legacy}
export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=${OUT:-$HOI_ROOT/lockstep_seed${SEED:-0}_${EPOCHS:-50}ep.json}
echo "lockstep seed ${SEED:-0} epochs ${EPOCHS:-50} -> $OUT  git $(git rev-parse --short HEAD 2>/dev/null || echo untracked)"
python -m HighOrderIntegration.ml.training.lockstep_jax "${SEED:-0}" "${EPOCHS:-50}" "$OUT"
