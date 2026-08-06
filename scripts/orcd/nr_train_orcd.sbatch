#!/bin/bash
# nr_train_orcd.sbatch -- v4-NR Pi_FF CNN trainer on ORCD (Slurm).
# Forwards all args verbatim to train_cnn.py. FRESH INIT: the caller must NOT
# pass --init-ckpt / --init-ckpt-grow for a first-generation v4-NR run
# (Sanaa: "everything starts fresh for this round as it is new data").
# Extension-to-plateau warm-starts from the run's OWN last.pt are allowed and
# are NOT a warm start from a different model.
#
# Submit: sbatch -J nr_fpc_v4 scripts/orcd/nr_train_orcd.sbatch \
#            --config conf_piff_nr_fpc_v4.yaml --run-name nr_fpc_v4
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH --mail-user=sanaamz@mit.edu
#SBATCH --mail-type=FAIL,END
#SBATCH -o %x.%j.log

set -e
source "$HOME/qg-env-piff/bin/activate"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
mkdir -p "$MPLCONFIGDIR"

# NOTE: QG_SGS_DATA_ROOT is deliberately NOT set. The v4-NR confs carry
# absolute ORCD paths under SGS_closure_ensemble_noreflection which resolve as
# written; load_conf only remaps a path that does NOT exist, so setting the
# old root here could only introduce ambiguity (its anchor string
# 'SGS_closure_ensemble' is a prefix of the noreflection dir name).

cd "$HOME/qg-closure/ml_closure"
echo "[nr_train] node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
echo "[nr_train] git=$(git -C "$HOME/qg-closure" rev-parse --short HEAD 2>/dev/null || echo untracked)"
echo "[nr_train] sha256(train_cnn.py)=$(sha256sum train_cnn.py | cut -c1-16)"
echo "[nr_train] sha256(dataset_piff.py)=$(sha256sum dataset_piff.py | cut -c1-16)"
echo "[nr_train] sha256(model_cnn.py)=$(sha256sum model_cnn.py | cut -c1-16)"
echo "[nr_train] cmd: python -u train_cnn.py $*"
# NaN policy: in-process (train_cnn.py NAN_ABORT, exit 9) -- rides along (L018).
python -u train_cnn.py "$@"
