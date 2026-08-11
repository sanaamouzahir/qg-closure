#!/bin/bash
# CLOSING THE R0 CAVEAT: run Stage 0 on a TRAINED cape/FPC kernel. 2026-08-10.
#
# Every cape and FPC v_GP number tonight came from best.pt, and best.pt is
# EPOCH 0 of 100 on both geometries -- val NLL was lowest after one epoch and
# rose for 99 more. So the strongest statement those rows supported was "a
# kernel one epoch from initialisation shows no OOD signal", which is weak.
#
# last.pt is the same run at epoch 99 and its kernel IS trained: cape's zeta ARD
# lengthscale moved 0.693 -> 2.99 and zeta_dot -> 8.23, FPC's zeta -> 2.20 and
# pred_std -> 4.01. Selection never chose it because val NLL is a SIGMA-quality
# criterion and sigma got worse; that says nothing about whether the kernel
# learned structure, which is exactly what Stage 0 asks.
#
# So this is the fair test of the pre-registration, and it is the one that
# decides whether "no epistemic signal" survives on a trained kernel or was an
# artifact of probing an untrained one. Same members, same population, same
# window as the best.pt runs, so the two are directly comparable.
#
# Pre-registered reading, written before the run:
#   * OOD still inside the between-ID scatter -> the null holds on a trained
#     kernel and R6's verdict stands as written.
#   * OOD separates on last.pt but not best.pt -> the null was a selection
#     artifact, R6 must be softened, and the real bug is that lowest-val-NLL
#     selection discards the kernel we want.
#
#SBATCH -J s0vgp_last
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -t 00:40:00
#SBATCH -o slurm_logs/s0vgp_last.%j.out
set -u
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure
echo "[s0last] node=$(hostname)"
echo "[s0last] sha256(stage0_vgp_ood.py)=$(sha256sum stage0_vgp_ood.py | cut -c1-16)"
R=$HOME/qg-data/SGS_closure_ensemble_noreflection

echo "=== CAPE, last.pt (epoch 99), with the true geometry-OOD member ==="
python stage0_vgp_ood.py \
  --ckpt runs_piff/piff_cape_gpres_v4nr/last.pt \
  --runs $R/FPCape-const $R/FPCape-sine $R/FPCape-sine_Phalf \
         $R/FPCape-ramp $R/FPCape-ou $R/FPCape-tel $R/FPCape-const_short \
  --labels ID ID ID ID ID ID OOD \
  --out stage0_vgp/cape_v4nr_last

echo "=== FPC, last.pt (epoch 99), telS-A held out from the GP head ==="
python stage0_vgp_ood.py \
  --ckpt runs_piff/piff_fpc_gpres_v4nr_holdTelSA/last.pt \
  --runs $R/FPC-const $R/FPC-sine $R/FPC-ramp $R/FPC-ou $R/FPC-telS-A \
  --labels ID ID ID ID OOD \
  --out stage0_vgp/fpc_v4nr_last

echo "=== SUBMARINE, last.pt (epoch 99) -- best.pt was already epoch 94, so"
echo "    this is a consistency pair, not a new test ==="
python stage0_vgp_ood.py \
  --ckpt runs_piff/piff_sub_gpres_v4nr/last.pt \
  --runs $R/FPSub-sail_3900 $R/FPSub-sail_6000 \
  --labels ID OOD \
  --out stage0_vgp/sub_v4nr_last

echo "[s0last] COMPLETE"
