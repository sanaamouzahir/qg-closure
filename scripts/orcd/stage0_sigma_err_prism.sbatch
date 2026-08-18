#!/bin/bash
# stage0_sigma_err_prism.sbatch -- per-pixel SIGNED time-mean residual +
# total-sigma maps for the SQUARE PRISM (FPSq-chirp) scored under the
# ISLAND region-GP checkpoint (Sanaa figure order 2026-08-18: the sigma
# map pair redone for the prism as a field plot).
# Evaluation only, existing checkpoint. mit_normal_gpu per the
# stage0_sigma_err_orcd precedent (mit_normal saturated 2026-08-18; this
# one-shot probe frees the node in well under an hour).
# Two ID island members ride along so the L003/L008 noise-table
# consistency check has a pooled-ID population to land in [0.8, 1.25].
# Provenance (L017): payload sha256 stamped before running.
#
# Submit (via the cm-orcd relay, NEVER direct):
#   sbatch -J s0sigprism scripts/orcd/stage0_sigma_err_prism.sbatch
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
echo "[s0sigP] node=$(hostname)"
for f in stage0_sigma_err.py stage0_vgp_ood.py train_gp_residual.py \
         dataset_piff.py ctx_features.py model_cnn.py; do
  echo "[s0sigP] sha256($f)=$(sha256sum "$f" | cut -c1-16)"
done

D="$HOME/qg-data/SGS_closure_ensemble_noreflection"

# --snap-times (Sanaa 2026-08-18c, late time REVISED to tau=20 on
# 2026-08-18e): (t-t0)/T_shed = 3 and 20 with the member's OWN
# t_start=23.85 and T_shed=3.712797236995479 (fr_core MEMBERS registry
# = the run meta's nr_common.mean_shed_period; L004, never re-derived
# from a Strouhal number):
#   t(tau=3)  = 34.988392,  t(tau=20) = 98.105945
# Both inside the stored record (ends t=119.70, tau 25.8); the probe
# scores the NEAREST stored frame and prints the actual time.
python -u stage0_sigma_err.py \
  --ckpt runs_piff/piff_fpc_gpres_reg_holdTelSA/best.pt \
  --out stage0_sigma_err/fpc_reg_prism_best --n-frames 40 \
  --map-members FPSq-chirp \
  --snap-times 34.988392 98.105945 \
  --labels ID ID OOD \
  --runs "$D/FPC-const" "$D/FPC-ou" "$D/FPSq-chirp"

echo "[s0sigP] COMPLETE"
