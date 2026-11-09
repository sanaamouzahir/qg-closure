#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207 # node3006: CUDA init fails; node4207: job 28061413's GPU was full of foreign memory
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --time-min=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH -J shc_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/strong_heater_const/run_shc/log/%x.%j.log
#SBATCH --open-mode=append
# SHC GPU job: constant-density strong heater SHC_64, low q, plain Picard g10 + g10s, RK3 / RK4 / ARK3 / ARK4 cold
# (strong_heater_const/LOG.md). Submit from the deployed tree (the line is in LOG.md):
#   sbatch --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme shc.slurm
export LTJ_JOB=3
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/strong_heater_const/code/shc_body.sh"
