#!/bin/bash
# swag_orcd.sbatch -- SWAG-collecting CNN training on ORCD (UQ replacement
# METHOD 2, the budget fallback; train_cnn.py --swag). Conventions follow
# cnn_train_orcd.sbatch (partition/6h cap/env/log pattern).
#
# Usage (via the mseas cm-orcd relay, NEVER direct):
#   sbatch -J swag_fpc scripts/orcd/swag_orcd.sbatch \
#       conf_piff_nr_fpc_v4_ens.yaml nr_fpc_v4_swag [extra args...]
# Args: 1=config (in ml_closure/), 2=run-name, rest forwarded verbatim
# (e.g. --swag-start N --swag-rank 20). --resume is always passed for the
# 6h cap: chain segments with --dependency=afterany:<jid>.
# Eval side after completion: swag_eval.py on runs_piff/<run>/swag.pt.
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 6:00:00
#SBATCH --mail-user=sanaamz@mit.edu
#SBATCH --mail-type=FAIL
#SBATCH -o %x.%j.log

set -e
source "$HOME/qg-env-piff/bin/activate"
export QG_SGS_DATA_ROOT="$HOME/qg-data/SGS_closure_ensemble"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
CONFIG=$1; RUN_NAME=$2; shift 2
echo "[swag_orcd] node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
for f in train_cnn.py swag.py dataset_piff.py model_cnn.py model_piff.py "$CONFIG"; do
  echo "[swag_orcd] sha256($f)=$(sha256sum "$f" | cut -c1-16)"
done
echo "[swag_orcd] cmd: train_cnn.py --config $CONFIG --run-name $RUN_NAME --swag --resume $*"
python -u train_cnn.py --config "$CONFIG" --run-name "$RUN_NAME" \
    --swag --resume "$@"
echo "[swag_orcd] COMPLETE $RUN_NAME"
