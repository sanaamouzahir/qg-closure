#!/bin/bash
# STAGE 0 ALTERNATIVE: feature-space Mahalanobis novelty, all three geometries.
# CPU only -- no GPU is taken from the Stage 1 refits.
#
# This test is INDEPENDENT OF THE GP TRAINING FAILURE. It reads only the frozen
# CNN state carried in each gpres checkpoint (the plateaued nr_*_v4 CNN), never
# the GP, so the epoch-0 selection that invalidated the FPC and cape Stage 0
# rows does not touch it. That makes it the only measurement available tonight
# that is valid on all three geometries.
#
# Windows: Sigma is fitted on t in [30, 96] (inside every member's train span)
# and every member is scored on t in [102, 120] (val), so the ID reference is
# out-of-sample. Members that do not reach t = 120 are EXCLUDED rather than
# silently re-windowed -- FPC-ramp ends at 85.5, FPCape-{ramp,ou,tel} at
# 60.75/90.0/50.4. (Those members DID fall back to their own last 20% in the
# v_GP probe, which is why their rows there carry a different physical window;
# here the comparison is kept like-for-like instead.)
#
#SBATCH -J maha_s0
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH -o slurm_logs/maha_s0.%j.out
set -u
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
echo "[maha] node=$(hostname)"
for f in stage0_feature_mahalanobis.py train_gp_residual.py dataset_piff.py model_cnn.py; do
  echo "[maha] sha256($f)=$(sha256sum $f | cut -c1-16)"
done
R=$HOME/qg-data/SGS_closure_ensemble_noreflection

echo "=== SUBMARINE (Re-OOD: sail_3900 -> sail_6000) ==="
# NOTE: the submarine head trained on ONE member, so there is no second
# in-distribution member and therefore NO ID-vs-ID null band here. The
# within-member IQR/median is the only internal scale; the FPC and cape null
# bands below are the reference for what AUROC an ID pair reaches.
python stage0_feature_mahalanobis.py \
  --ckpt runs_piff/piff_sub_gpres_v4nr/best.pt \
  --fit-run $R/FPSub-sail_3900 \
  --runs $R/FPSub-sail_3900 $R/FPSub-sail_6000 \
  --labels ID OOD \
  --out stage0_maha/sub_v4nr

echo "=== FPC (forcing-OOD: telS-A, a genuine GP-head holdout) ==="
python stage0_feature_mahalanobis.py \
  --ckpt runs_piff/piff_fpc_gpres_v4nr_holdTelSA/best.pt \
  --fit-run $R/FPC-const \
  --runs $R/FPC-const $R/FPC-sine $R/FPC-ou $R/FPC-telS-A \
  --labels ID ID ID OOD \
  --out stage0_maha/fpc_v4nr

echo "=== CAPE (geometry-OOD: const_short, D 1.0 -> 1.5, y_c 4.0 -> 2.667) ==="
python stage0_feature_mahalanobis.py \
  --ckpt runs_piff/piff_cape_gpres_v4nr/best.pt \
  --fit-run $R/FPCape-const \
  --runs $R/FPCape-const $R/FPCape-sine $R/FPCape-sine_Phalf $R/FPCape-const_short \
  --labels ID ID ID OOD \
  --out stage0_maha/cape_v4nr

echo "[maha] ALL COMPLETE"
