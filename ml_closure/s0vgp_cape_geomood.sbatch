#!/bin/bash
# TRUE GEOMETRY-OOD for the cape head. 2026-08-10.
#
# FPCape-const_short is the only cape member that is genuinely a different
# BODY, and until tonight it existed only on mseas. Relayed and manifested
# (geometry checks 2/2 PASS). The two geometries, from their certified
# manifests -- not assumed:
#     FPCape-const        D = 1.0   y_c = 4.0000   266 frames  t <= 119.7
#     FPCape-const_short  D = 1.5   y_c = 2.6667   489 frames  t <= 220.05
# so the OOD axis is a +50% obstacle and a moved body, not a re-forcing.
#
# All six training members are carried as ID in the SAME run, because the
# quantity an OOD ratio has to beat is the BETWEEN-ID-MEMBER scatter, which the
# 2026-08-10 all-ID probe measured at 9.3x on cape (v_GP median 1.10e-3 on
# const to 1.02e-2 on sine_Phalf). A single ID reference would have made any
# ratio unreadable.
#
# CAVEAT carried into every row: this checkpoint's best-val-NLL selection
# returned EPOCH 0 of 100, so its kernel is one epoch from initialisation
# (ARD 0.87-1.00 against the 0.693 init, versus 0.11-9.55 on the trained
# submarine head). A flat result here is weak evidence about a TRAINED kernel.
# The Stage 1 constrained-noise refit is what makes this test valid; this run
# is the before-picture of that pair.
#
#SBATCH -J s0vgp_capegeom
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -t 00:40:00
#SBATCH -o slurm_logs/s0vgp_capegeom.%j.out
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
echo "[s0geom] node=$(hostname)"
for f in stage0_vgp_ood.py train_gp_residual.py dataset_piff.py model_cnn.py; do
  echo "[s0geom] sha256($f)=$(sha256sum $f | cut -c1-16)"
done
R=$HOME/qg-data/SGS_closure_ensemble_noreflection

python stage0_vgp_ood.py \
  --ckpt runs_piff/piff_cape_gpres_v4nr/best.pt \
  --runs $R/FPCape-const $R/FPCape-sine $R/FPCape-sine_Phalf \
         $R/FPCape-ramp $R/FPCape-ou $R/FPCape-tel \
         $R/FPCape-const_short \
  --labels ID ID ID ID ID ID OOD \
  --out stage0_vgp/cape_v4nr_geomOOD

echo "[s0geom] COMPLETE"
