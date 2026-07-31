#!/bin/bash
# tool_orcd.sbatch -- generic ml_closure tool runner on ORCD (Slurm port of
# piff_tool_job.sh): first arg = script name in ml_closure/, rest forwarded.
# GPU:  sbatch -J <tag> scripts/orcd/tool_orcd.sbatch eval_cnn.py --ckpt ...
# CPU:  sbatch -J <tag> -p mit_normal --gres="" scripts/orcd/tool_orcd.sbatch \
#           diag_transfer_budgets.py --conf conf_piff_fpc_cnn_v3r.yaml
# (diagnostics-never-GPU ruling 2026-07-15: diag/analysis jobs go CPU-partition,
#  thread-capped below.)
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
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
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
TOOL=$1; shift
echo "[tool_orcd] node=$(hostname) tool=$TOOL args=$*"
python -u "$TOOL" "$@"
