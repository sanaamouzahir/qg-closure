#!/bin/bash
# stage0_sigma_err_cape_ind.sbatch -- CAPE IND snapshot probe (Sanaa
# order 2026-08-18f, IND snapshot pairs): FPCape-const scored under its
# OWN cape region-GP fit, with per-frame snapshot dumps at
# (t-t0)/T_shed = 3 and 20.
#
# --snap-times with FPCape-const's OWN registry values (fr_core MEMBERS /
# GEOM: t_start=45.0, T_shed=6.302657647272031; L004, never re-derived
# from a Strouhal number):
#   t(tau=3)  = 63.9079729418,  t(tau=20) = 171.0531529454
# tau=20 may exceed the stored ensemble record; the probe scores the
# NEAREST stored frame and prints the actual time -- the canvas labels
# the true tau of that frame (integer only within 0.05).
#
# FPCape-ou rides along so the L003/L008 frozen-noise consistency check
# has a pooled-ID population (two-ID-member pattern, prism precedent).
# Fresh --out dir so the cape_reg_best artifacts are not clobbered.
# Provenance (L017): payload sha256 stamped before running.
#
# Submit (via the cm-orcd relay, NEVER direct):
#   sbatch -J s0sigcapeind scripts/orcd/stage0_sigma_err_cape_ind.sbatch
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
echo "[s0sigCI] node=$(hostname)"
for f in stage0_sigma_err.py stage0_vgp_ood.py train_gp_residual.py \
         dataset_piff.py ctx_features.py model_cnn.py; do
  echo "[s0sigCI] sha256($f)=$(sha256sum "$f" | cut -c1-16)"
done

D="$HOME/qg-data/SGS_closure_ensemble_noreflection"

python -u stage0_sigma_err.py \
  --ckpt runs_piff/piff_cape_gpres_reg/best.pt \
  --out stage0_sigma_err/cape_reg_ind_snap --n-frames 40 \
  --map-members FPCape-const \
  --snap-times 63.9079729418 171.0531529454 \
  --labels ID ID \
  --runs "$D/FPCape-const" "$D/FPCape-ou"

echo "[s0sigCI] COMPLETE"
