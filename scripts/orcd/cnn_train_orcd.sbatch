#!/bin/bash
# cnn_train_orcd.sbatch -- Pi_FF CNN trainer on ORCD (Slurm port of
# cnn_train_job.sh; forwards args verbatim to train_cnn.py).
# Submit: sbatch -J <tag> scripts/orcd/cnn_train_orcd.sbatch --config ... --run-name ...
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH --mail-user=sanaamz@mit.edu
#SBATCH --mail-type=FAIL,END
#SBATCH -o %x.%j.log

set -e
source "$HOME/qg-env-piff/bin/activate"
export QG_SGS_DATA_ROOT="$HOME/qg-data/SGS_closure_ensemble"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
echo "[cnn_train_orcd] node=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
echo "[cnn_train_orcd] cmd: python -u train_cnn.py $*"
# NaN policy: in-process (train_cnn.py NAN_ABORT, exit 9) -- rides along.
python -u train_cnn.py "$@"
