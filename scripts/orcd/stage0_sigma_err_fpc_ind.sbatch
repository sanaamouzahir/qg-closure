#!/bin/bash
# stage0_sigma_err_fpc_ind.sbatch -- ISLAND IND snapshot probe (Sanaa
# order 2026-08-18f, IND snapshot pairs): FPC-const scored under its OWN
# island region-GP fit, with per-frame snapshot dumps at
# (t-t0)/T_shed = 3 and 20.
#
# --snap-times with FPC-const's OWN registry values (fr_core MEMBERS /
# GEOM: t_start=45.09, T_shed=2.9724018557226906; L004, never re-derived
# from a Strouhal number):
#   t(tau=3)  = 54.0072055672,  t(tau=20) = 104.5380371145
# The probe scores the NEAREST stored frame and prints the actual time.
#
# FPC-ou rides along so the L003/L008 frozen-noise consistency check has
# a pooled-ID population (same two-ID-member pattern as the prism probe,
# which landed 0.940 in [0.8, 1.25]).
# Fresh --out dir so the fpc_reg_prism_best artifacts are not clobbered.
# Provenance (L017): payload sha256 stamped before running.
#
# Submit (via the cm-orcd relay, NEVER direct):
#   sbatch -J s0sigfpcind scripts/orcd/stage0_sigma_err_fpc_ind.sbatch
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1:30:00
#SBATCH -o %x.%j.log

set -e
source "$HOME/qg-env-piff/bin/activate"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$HOME/.cache/mpl"
mkdir -p "$MPLCONFIGDIR"

cd "$HOME/qg-closure/ml_closure"
echo "[s0sigFI] node=$(hostname)"
for f in stage0_sigma_err.py stage0_vgp_ood.py train_gp_residual.py \
         dataset_piff.py ctx_features.py model_cnn.py; do
  echo "[s0sigFI] sha256($f)=$(sha256sum "$f" | cut -c1-16)"
done

D="$HOME/qg-data/SGS_closure_ensemble_noreflection"

python -u stage0_sigma_err.py \
  --ckpt runs_piff/piff_fpc_gpres_reg_holdTelSA/best.pt \
  --out stage0_sigma_err/fpc_reg_ind_snap --n-frames 40 \
  --map-members FPC-const \
  --snap-times 54.0072055672 104.5380371145 \
  --labels ID ID \
  --runs "$D/FPC-const" "$D/FPC-ou"

echo "[s0sigFI] COMPLETE"
