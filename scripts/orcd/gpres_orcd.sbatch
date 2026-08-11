#!/bin/bash
# gpres_orcd.sbatch -- residual-GP pipeline runner on ORCD (v4-NR gpres
# retrain, Sanaa order 2026-08-10): first arg = script name in ml_closure/
# (train_gp_residual.py or calibrate_sigma.py), rest forwarded.
# GPU: this is a training/pipeline stage, not a diagnostic, so the
# diagnostics-never-GPU ruling does not apply. Calibration is chained
# afterok on the training job (L006: MANDATORY final stage; closure_forcing
# refuses a bundle without calibration.npz).
# Provenance (L017): sha256 of the deployed payload + every import it
# depends on is stamped into the job log before anything runs.
#
# Submit (via the mseas cm-orcd relay, NEVER direct):
#   jid=$(sbatch --parsable -J gpres_fpc scripts/orcd/gpres_orcd.sbatch \
#         train_gp_residual.py --cnn-ckpt runs_piff/<cnn>/best.pt \
#         --run-name <name> [--holdout-run FPC-telS-A])
#   sbatch -J sigcal_fpc --dependency=afterok:$jid \
#         scripts/orcd/gpres_orcd.sbatch calibrate_sigma.py \
#         --ckpt runs_piff/<name>/best.pt --no-mail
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
TOOL=$1; shift
echo "[gpres_orcd] node=$(hostname) tool=$TOOL args=$*"
for f in "$TOOL" train_gp_residual.py calibrate_sigma.py dataset_piff.py \
         model_cnn.py model_piff.py; do
  echo "[gpres_orcd] sha256($f)=$(sha256sum "$f" | cut -c1-16)"
done | sort -u
python -u "$TOOL" "$@"
echo "[gpres_orcd] COMPLETE $TOOL"
