#!/bin/bash
# STAGE 0 RECONCILIATION (L003) 2026-08-10.
#
# The cape probe (job 20128184) tripped its own consistency check: the rebuilt
# mean sqrt(v_GP + noise) on FPCape-const alone was 0.774x the checkpoint's
# recorded val mean_sigma_std. The FPC probe gave 0.801 on FPC-const alone; the
# submarine gave 0.999. The submarine checkpoint has ONE training member, FPC
# has four, cape has six -- i.e. the disagreement tracks the number of members
# the recorded statistic averages over, which the single-member probe does not.
#
# HYPOTHESIS: the check is a POPULATION mismatch, not a wrong decomposition of
# Var. It compares a one-member probe mean against an all-member val-split mean.
# TEST: rerun each probe over ALL of that checkpoint's training members. If the
# pooled mean of sqrt(v_GP + noise) lands on the recorded mean_sigma_std, the
# decomposition is sound and the earlier rows are reportable. If it does not,
# the probe's split of Var is wrong and NOTHING from Stage 0 is reportable.
#
# It also yields the quantity Stage 0 actually needs and did not have: the
# BETWEEN-ID-MEMBER scatter of v_GP, which is the baseline any OOD ratio must
# beat. Truncated members (ou/ramp/tel end before t=102) fall back to their own
# last 20% of frames -- the same 20% the trainer used as val -- and every row
# records t_first/t_last, so the differing physical windows are stated.
#
#SBATCH -J s0vgp_allid
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -t 00:40:00
#SBATCH -o slurm_logs/s0vgp_allid.%j.out
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
echo "[s0rec] node=$(hostname)"
for f in stage0_vgp_ood.py train_gp_residual.py dataset_piff.py model_cnn.py; do
  echo "[s0rec] sha256($f)=$(sha256sum $f | cut -c1-16)"
done

R=$HOME/qg-data/SGS_closure_ensemble_noreflection

python stage0_vgp_ood.py \
  --ckpt runs_piff/piff_cape_gpres_v4nr/best.pt \
  --runs $R/FPCape-const $R/FPCape-sine $R/FPCape-sine_Phalf \
         $R/FPCape-ramp $R/FPCape-ou $R/FPCape-tel \
  --labels ID ID ID ID ID ID \
  --out stage0_vgp/cape_v4nr_allID

python stage0_vgp_ood.py \
  --ckpt runs_piff/piff_fpc_gpres_v4nr_holdTelSA/best.pt \
  --runs $R/FPC-const $R/FPC-sine $R/FPC-ramp $R/FPC-ou $R/FPC-telS-A \
  --labels ID ID ID ID OOD \
  --out stage0_vgp/fpc_v4nr_allID

echo "[s0rec] COMPLETE"
