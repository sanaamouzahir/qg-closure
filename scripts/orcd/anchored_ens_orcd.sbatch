#!/bin/bash
# anchored_ens_orcd.sbatch -- one ANCHORED-ENSEMBLE member training on ORCD
# (UQ replacement METHOD 1; train_cnn.py --anchor). Slurm port follows
# cnn_train_orcd.sbatch conventions (partition/6h cap/env/log pattern).
#
# Usage (via the mseas cm-orcd relay, NEVER direct):
#   sbatch -J ens_fpc_k0 scripts/orcd/anchored_ens_orcd.sbatch \
#       conf_piff_nr_fpc_v4_ens.yaml nr_fpc_v4_ens_k0 0 [extra args...]
# Args: 1=config (in ml_closure/), 2=run-name, 3=anchor seed k, rest fwd.
#
# 6h PARTITION CAP: --resume is always passed; the checkpoint carries
# optimizer/scheduler/anchor state, so chain segments with
#   jid=$(sbatch --parsable ...); sbatch --dependency=afterany:$jid ...
# until train_cnn prints "[train] done". A fresh run ignores --resume.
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
# NOTE: the load_conf remap anchors on the literal 'SGS_closure_ensemble'
# substring and re-appends the conf path's tail (which already carries
# '_noreflection'), so this value must be the ANCHOR path, exactly as in
# gpres_orcd.sbatch -- never the _noreflection dir itself.
export QG_SGS_DATA_ROOT="$HOME/qg-data/SGS_closure_ensemble"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
CONFIG=$1; RUN_NAME=$2; K=$3; shift 3
echo "[anchored_ens] node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
# provenance (L017): payload shas stamped before anything runs
for f in train_cnn.py anchored.py dataset_piff.py model_cnn.py model_piff.py "$CONFIG"; do
  echo "[anchored_ens] sha256($f)=$(sha256sum "$f" | cut -c1-16)"
done
echo "[anchored_ens] cmd: train_cnn.py --config $CONFIG --run-name $RUN_NAME --anchor --anchor-seed $K --resume $*"
python -u train_cnn.py --config "$CONFIG" --run-name "$RUN_NAME" \
    --anchor --anchor-seed "$K" --resume "$@"
echo "[anchored_ens] COMPLETE $RUN_NAME"
