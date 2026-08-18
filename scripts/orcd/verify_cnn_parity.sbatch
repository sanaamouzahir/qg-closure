#!/bin/bash
# verify_cnn_parity.sbatch -- L004 byte-identity check: snapshot-probe
# CNN forward vs the production a-priori path (nr_apriori_diag.
# predict_frame / model.predict_physical), same checkpoint, one island
# FPC-const snapshot frame (t = 54.0072055672, the tau=3 figure frame).
# Sanaa challenge 2026-08-18 ("we did not have the stripes in y_CNN"):
# any nonzero diff = probe bug -> job exits 1 and NO figure ships.
# Provenance (L017): payload sha256 stamped before running.
#
# Submit (via the cm-orcd relay, NEVER direct):
#   sbatch -J parity scripts/orcd/verify_cnn_parity.sbatch
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0:30:00
#SBATCH -o %x.%j.log

set -e
source "$HOME/qg-env-piff/bin/activate"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
echo "[parity] node=$(hostname)"
for f in verify_cnn_parity.py stage0_sigma_err.py nr_apriori_diag.py \
         train_gp_residual.py dataset_piff.py ctx_features.py \
         model_cnn.py; do
  echo "[parity] sha256($f)=$(sha256sum "$f" | cut -c1-16)"
done

D="$HOME/qg-data/SGS_closure_ensemble_noreflection"

python -u verify_cnn_parity.py \
  --ckpt runs_piff/piff_fpc_gpres_reg_holdTelSA/best.pt \
  --run "$D/FPC-const" \
  --t-snap 54.0072055672

echo "[parity] COMPLETE"
