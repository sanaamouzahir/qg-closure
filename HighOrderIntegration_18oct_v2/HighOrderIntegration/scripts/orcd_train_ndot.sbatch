#!/bin/bash
#SBATCH --job-name=hoi-ndot
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:50:00
#SBATCH --output=logs/train_ndot_%j.out
#
# ML-3 (ML round 2): the remainder-tangent net models/ndot3_<NAME> from the ndot lane ($HOI_ROOT/data_ndot), families
# F3, F4, F6. Run sbatch from the repo root. The trainer REFUSES to start unless the data root is data_ndot, the leak audit
# (definitions + on-disk of data_ndot) is green and the D.5 marker is valid for THIS code (code sha256 + commit; after this
# patch lands, the marker must be carried forward per R20 by the supervisor). The val table per (family, M, Nt) goes to
# $HOI_ROOT/results/validation/csv/ndot3_<NAME>/ndot_table_val.csv.
#   NAME=v1 sbatch scripts/orcd_train_ndot.sbatch                      the arm's net (SANAA5-ML-ndot reads ndot3_v1)
#   NAME=v1_adamonly REFINE=none sbatch scripts/orcd_train_ndot.sbatch  ablation: the Adam (D.5) loop alone (pilot: eps_N ~ 5e-3)
#   NAME=v1_exactinit INIT=exact sbatch scripts/orcd_train_ndot.sbatch  ablation: start at the exact-remainder weights
# Environment: VENV, HOI_ROOT, HOI_MODELS (as orcd_train.sbatch), MAX_RECORDS (default 100000; all = every pass), SEED (0),
#   INIT (random | exact), FAMILIES (default F3,F4,F6), EPOCHS (400), REFINE (als = the block least squares after the Adam
#   loop, ml/training/ndot_als.py, default; none = off), ALS_SWEEPS (3). The refined net is kept only if its val objective is lower.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}
[ -f "$VENV/bin/activate" ] || { echo "VENV=$VENV has no bin/activate"; exit 2; }
source "$VENV/bin/activate"
export HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}
export HOI_DATA="$HOI_ROOT/data_ndot" HOI_DATA_LEGACY=${HOI_DATA_LEGACY:-$HOI_ROOT/data_legacy}
export HOI_MODELS=${HOI_MODELS:-$SLURM_SUBMIT_DIR/models}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
NAME=${NAME:-v1}; K=${MAX_RECORDS:-100000}
X=(--seed "${SEED:-0}" --init "${INIT:-random}" --epochs "${EPOCHS:-400}" --families "${FAMILIES:-F3,F4,F6}"); [ "$K" = all ] || X+=(--max-records "$K")
[ "${REFINE:-als}" = none ] || X+=(--refine "${REFINE:-als}" --als-sweeps "${ALS_SWEEPS:-3}")
echo "ndot3_$NAME host $(hostname) HOI_DATA=$HOI_DATA HOI_MODELS=$HOI_MODELS git $(git rev-parse --short HEAD 2>/dev/null || echo untracked) args ${X[*]}"
python -m HighOrderIntegration.ml.training.train_ndot_jax "ndot3_${NAME}" --train train --val val "${X[@]}"
