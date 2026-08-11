#!/bin/bash
# STAGE 1 (UQ_PLAN_OOD_2026-08-10 §3): refit the residual-GP head with the
# homoscedastic noise FIXED and FROZEN, so the ELBO cannot park the predictive
# variance there. 2026-08-10, autonomous run.
#
# WHY, mechanically. With the CNN mean frozen the ELBO cannot reduce the
# residual, so its only lever on the likelihood is the noise, and it moves the
# variance out of the kernel into the noise -- measured noise share 92-98%
# across all three geometries. Freeing the noise also makes val NLL rise from
# the first epoch, so "select lowest val NLL" returns EPOCH 0: that is what
# both v4NR retrains did tonight (20128056 cape, 20128150 fpc), leaving those
# two geometries with no trained kernel and therefore NO VALID Stage 0 test.
# Fixing the noise closes the channel and is the prerequisite for the
# measurement, not merely an attempt to improve it.
#
# WHAT FIXING THE NOISE DOES TO v_GP (the reason this is the right knob). The
# SVGP ELBO's data term carries -v(x)/(2*noise), so a small fixed noise drives
# the variational covariance S toward 0 and v(x) toward the pure Nystrom gap
#     v(x) -> k(x,x) - k_xu K_uu^-1 k_ux ,
# which is exactly a novelty measure: ~0 on the span of the inducing set,
# rising to the outputscale away from it. The kernel is simultaneously forced
# to raise its outputscale to explain residual amplitude. So this both sharpens
# and scales the epistemic readout.
#
# NOISE VALUE, and why it is defensible: --noise-fix-frac 0.25 fixes the noise
# at 0.25 * Var(r) measured on the HELD-OUT val split before training, i.e.
# outside the ELBO, which never sees val data (the estimate and the objective
# do not share a population -- L008). The trainer prints both the held-out and
# the train-sampled Var(r) with their sample sizes.
#
# HONEST ACCEPTANCE (recorded so it is not read as a pass by construction).
# The plan's "noise share < 50%" is nearly automatic once the noise is pinned
# below the residual variance, so it is a sanity check, NOT the result. The
# informative criteria are (i) does v_GP separate the OOD member from the
# BETWEEN-ID-MEMBER scatter, and (ii) is Spearman(sigma, |err|) positive in the
# far field. Both are evaluated after this, on the refit checkpoints.
#
# The 0.05 submarine arm brackets the constraint: if the OOD readout depends on
# how hard the noise is pinned, one value would not have shown it.
#
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -t 02:00:00
#SBATCH -o slurm_logs/%x.%j.out
set -u
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
echo "[s1] node=$(hostname) name=$RUN args=$ARGS"
for f in train_gp_residual.py dataset_piff.py model_cnn.py model_piff.py; do
  echo "[s1] sha256($f)=$(sha256sum $f | cut -c1-16)"
done
python train_gp_residual.py --run-name "$RUN" $ARGS
echo "[s1] COMPLETE $RUN"
