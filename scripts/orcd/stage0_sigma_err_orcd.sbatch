#!/bin/bash
# stage0_sigma_err_orcd.sbatch -- per-pixel total-sigma + residual probe for
# the region-heteroscedastic GP checkpoints (paper figures 2026-08-18).
# Evaluation only, existing checkpoints. GPU node: mit_normal was saturated
# (19h-pending 120G CPU jobs) while mit_normal_gpu sat 20 nodes idle on
# 2026-08-18; the gpres_orcd precedent runs GP pipeline stages there and
# this one-shot probe frees the node in well under an hour.
# ONE job covers both geometries: cape (piff_cape_gpres_reg) then island
# (piff_fpc_gpres_reg_holdTelSA), 40 frames per member, maps for the OOD
# member of each. Provenance (L017): payload sha256 stamped before running.
#
# Submit (via the cm-orcd relay, NEVER direct):
#   sbatch -J s0sigerr scripts/orcd/stage0_sigma_err_orcd.sbatch
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o %x.%j.log

set -e
source "$HOME/qg-env-piff/bin/activate"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
echo "[s0sig] node=$(hostname)"
for f in stage0_sigma_err.py stage0_vgp_ood.py train_gp_residual.py \
         dataset_piff.py ctx_features.py model_cnn.py; do
  echo "[s0sig] sha256($f)=$(sha256sum "$f" | cut -c1-16)"
done

D="$HOME/qg-data/SGS_closure_ensemble_noreflection"

python -u stage0_sigma_err.py \
  --ckpt runs_piff/piff_cape_gpres_reg/best.pt \
  --out stage0_sigma_err/cape_reg_best --n-frames 40 \
  --map-members FPCape-const_short \
  --labels ID ID ID ID ID ID OOD \
  --runs "$D/FPCape-const" "$D/FPCape-sine" "$D/FPCape-sine_Phalf" \
         "$D/FPCape-ramp" "$D/FPCape-ou" "$D/FPCape-tel" \
         "$D/FPCape-const_short"

python -u stage0_sigma_err.py \
  --ckpt runs_piff/piff_fpc_gpres_reg_holdTelSA/best.pt \
  --out stage0_sigma_err/fpc_reg_best --n-frames 40 \
  --map-members FPC-telS-A \
  --labels ID ID ID ID OOD \
  --runs "$D/FPC-const" "$D/FPC-sine" "$D/FPC-ramp" "$D/FPC-ou" \
         "$D/FPC-telS-A"

echo "[s0sig] COMPLETE"
