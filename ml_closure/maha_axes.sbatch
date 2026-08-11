#!/bin/bash
# WHERE DOES THE FEATURE DISTANCE LIVE? 2026-08-10.
#
# The all-axes run separated every member from every other member, ID or OOD,
# by up to five orders of magnitude in d2 -- and FPC-telS-A came back at
# d2 = 63434.80 with IQR/median = 0.000, i.e. constant to six figures across
# 160,000 pixels. A pixelwise novelty measure cannot be constant over 160,000
# pixels. That is the signature of a PER-MEMBER CONSTANT axis setting the
# distance, and zeta = (Re_snap - 3900)/1700 is exactly that: one value per
# frame, carried as GP input axis F+1.
#
# This run splits the 36 axes so the reading becomes a measurement:
#   cnn    = the 32 learned CNN features only  -> does the LEARNED
#            representation carry any member/novelty structure of its own?
#   extras = [pred_std, zeta, zeta_dot, sdf/D] -> how much of the separation is
#            just the conditioning inputs restating which member this is?
# If 'extras' reproduces the all-axes separation and 'cnn' does not, the
# distance was reading a label we already had, and no novelty was ever
# detected. Same fit/score windows and same population as the all-axes run, so
# the three are directly comparable.
#
#SBATCH -J maha_axes
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH -o slurm_logs/maha_axes.%j.out
set -u
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
echo "[maha-axes] node=$(hostname)"
echo "[maha-axes] sha256(stage0_feature_mahalanobis.py)=$(sha256sum stage0_feature_mahalanobis.py | cut -c1-16)"
R=$HOME/qg-data/SGS_closure_ensemble_noreflection

for AX in cnn extras; do
  echo "############ AXES=$AX ############"

  echo "=== CAPE (geometry-OOD; the readable case -- its distributions overlap) ==="
  python stage0_feature_mahalanobis.py \
    --ckpt runs_piff/piff_cape_gpres_v4nr/best.pt \
    --fit-run $R/FPCape-const \
    --runs $R/FPCape-const $R/FPCape-sine $R/FPCape-sine_Phalf $R/FPCape-const_short \
    --labels ID ID ID OOD --axes $AX \
    --out stage0_maha/cape_v4nr_$AX

  echo "=== FPC (forcing-OOD holdout) ==="
  python stage0_feature_mahalanobis.py \
    --ckpt runs_piff/piff_fpc_gpres_v4nr_holdTelSA/best.pt \
    --fit-run $R/FPC-const \
    --runs $R/FPC-const $R/FPC-sine $R/FPC-ou $R/FPC-telS-A \
    --labels ID ID ID OOD --axes $AX \
    --out stage0_maha/fpc_v4nr_$AX

  echo "=== SUBMARINE (Re-OOD -- see the Re_snap defect: this member's shipped"
  echo "    inlet table says Re 3900 for all 688 frames while its solver config"
  echo "    has nu = 4.1887e-4 = Re 6000, so zeta is 0 for BOTH members) ==="
  python stage0_feature_mahalanobis.py \
    --ckpt runs_piff/piff_sub_gpres_v4nr/best.pt \
    --fit-run $R/FPSub-sail_3900 \
    --runs $R/FPSub-sail_3900 $R/FPSub-sail_6000 \
    --labels ID OOD --axes $AX \
    --out stage0_maha/sub_v4nr_$AX
done
echo "[maha-axes] ALL COMPLETE"
