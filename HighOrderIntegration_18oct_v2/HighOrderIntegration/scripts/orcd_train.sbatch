#!/bin/bash
#SBATCH --job-name=hoi-train
#SBATCH --partition=mit_normal_gpu            # ORCD GPU partition, 6 h cap (specs/reports/S2_launcher.md)
#SBATCH --gres=gpu:l40s:1                     # override on the command line, e.g. sbatch --gres=gpu:1 ...
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:50:00                       # under the 6 h cap; trainers also checkpoint the best weights at every improvement
#SBATCH --output=logs/train_%j.out
#
# Two modes. Run sbatch from the repo root (cd "$SLURM_SUBMIT_DIR").
#
#  MODE=accept  sbatch scripts/orcd_train.sbatch
#     The D.5 acceptance runs on the LEGACY data (HOI_DATA_LEGACY): round-trip test, the FIXED-EPOCH curve check (numpy
#     vs JAX, 50 epochs, same seed and batch order, plus a one-ulp JAX-vs-JAX control; ruling 19 Oct R1: <= 1e-12 before the
#     control's divergence onset, <= 10x the control gap after), the 5-seed numpy and
#     JAX early-stopped runs of both nets, the D.5.2 rule (curves match AND |dmean| <= 2 sigma_numpy), and the seed-0 JAX nets saved as estimator3_jaxlegacy and
#     predictor3_jaxlegacy (for the D.5.3 regression of SANAA5-ML-jaxlegacy). It writes D5_*.json in HOI_MODELS but
#     NOT the marker: after D.5.3 has passed, run on a CPU node (no JAX needed):
#        python -m HighOrderIntegration.ml.training.acceptance_jax mark --d53 <D.5.3 result json>
#     which writes $HOI_MODELS/D5_ACCEPTED.json only if round-trip, fixed-epoch curves, the D.5.2 rule, D.5.3 and both leak
#     audits pass (a seed outside the band, accepted because the curves match, is recorded in the marker).
#
#  MODE=train NAME=v2  sbatch scripts/orcd_train.sbatch        (default)
#     The ensemble nets estimator3_<NAME>, predictor3_<NAME>. REFUSES to start unless (1) leak_audit --on-disk is green
#     (it fails on an empty data root) and (2) $HOI_MODELS/D5_ACCEPTED.json is valid for THIS code and data (check-marker
#     recomputes the code sha256 / git commit, the data roots and the legacy record counts). The trainers repeat the same
#     gate at startup, so running them by hand is gated too. The marker path is fixed: there is no MARKER override.
#
# Environment (optional):
#   VENV        venv to activate (default: the existing ORCD JAX venv, ruling 3)
#   HOI_ROOT    data/results root (default /home/sanaamz/scratch/HighOrderIntegration; $SCRATCH is unset on ORCD)
#   HOI_DATA_LEGACY  legacy data root (default $HOI_ROOT/data_legacy)
#   HOI_MODELS  where nets are written AND read by the benchmark (default: the repo's models/)
#   MAX_RECORDS (default 100000), BALANCE (redistribute | equal; default redistribute), SEED (default 0), SIZE (default small)
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}
[ -f "$VENV/bin/activate" ] || { echo "VENV=$VENV has no bin/activate"; exit 2; }
source "$VENV/bin/activate"
export HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}
export HOI_DATA_LEGACY=${HOI_DATA_LEGACY:-$HOI_ROOT/data_legacy}
export HOI_MODELS=${HOI_MODELS:-$SLURM_SUBMIT_DIR/models}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1      # the numpy seed runs share the 8 cores
MODE=${MODE:-train}; NAME=${NAME:-v2}
[ -z "${MARKER:-}" ] || { echo "MARKER is not an option (the marker is always \$HOI_MODELS/D5_ACCEPTED.json); unset it"; exit 2; }
echo "mode $MODE  host $(hostname)  python $(command -v python)  HOI_ROOT=$HOI_ROOT  HOI_MODELS=$HOI_MODELS  git $(git rev-parse --short HEAD 2>/dev/null || echo untracked)"
ACC="python -m HighOrderIntegration.ml.training.acceptance_jax"
LEG="--train legacy_train_small,legacy_train_small2,legacy_burgers_small --val legacy_val_clean,legacy_burgers_val"

if [ "$MODE" = accept ]; then
    $ACC roundtrip
    $ACC fixed-epoch est  || { echo "ACCEPTANCE FAILED: estimator fixed-epoch curves (see $HOI_MODELS/D5_fixed_epoch_est.csv)"; exit 1; }
    $ACC fixed-epoch pred || { echo "ACCEPTANCE FAILED: predictor fixed-epoch curves (see $HOI_MODELS/D5_fixed_epoch_pred.csv); see lockstep_jax.py for a step-by-step diagnosis"; exit 1; }
    $ACC seeds numpy est --workers 5 &  P1=$!          # CPU, in parallel with the GPU runs below
    $ACC seeds numpy pred --workers 5 & P2=$!
    $ACC seeds jax est
    $ACC seeds jax pred
    python -m HighOrderIntegration.ml.training.train_estimator_jax estimator3_jaxlegacy $LEG --seed 0 --numpy-perm --no-gate
    python -m HighOrderIntegration.ml.training.train_predictor_jax predictor3_jaxlegacy --size small $LEG --seed 0 --no-gate
    $ACC roundtrip --file "$HOI_MODELS/estimator3_jaxlegacy/weights.pkl" --arch estimator
    $ACC roundtrip --file "$HOI_MODELS/predictor3_jaxlegacy/weights.pkl" --arch small
    wait $P1; wait $P2
    $ACC compare || { echo "ACCEPTANCE FAILED: D.5.2 rule (see $HOI_MODELS/D5_seedspread.json)"; exit 1; }
    echo "acceptance runs passed; next: acceptance_jax mark --d53 <D.5.3 result json>"; exit 0
fi

[ "$MODE" = train ] || { echo "unknown MODE=$MODE (accept | train)"; exit 2; }
python -m HighOrderIntegration.ml.validation.leak_audit --on-disk || { echo "REFUSED: leak audit (definition or on-disk) not green"; exit 3; }
$ACC check-marker || { echo "REFUSED: no valid D.5 marker at $HOI_MODELS/D5_ACCEPTED.json"; exit 3; }
K=${MAX_RECORDS:-100000}; B=${BALANCE:-redistribute}; S=${SEED:-0}
python -m HighOrderIntegration.ml.training.train_estimator_jax "estimator3_${NAME}" --train train --val val --max-records "$K" --balance "$B" --seed "$S"
python -m HighOrderIntegration.ml.training.train_predictor_jax "predictor3_${NAME}" --size "${SIZE:-small}" --train train --val val --max-records "$K" --balance "$B" --seed "$S"
