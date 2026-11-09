#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207 # node3006: CUDA init fails; node4207: foreign memory on the GPU (job 28061413)
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --time-min=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH -J n2v2_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_retrain_v2/run_n2v2/log/%x.%j.log
#SBATCH --open-mode=append
# NN2 training v2, ONE GPU job (spec experiments/S5_3d/spec/NN2_RETRAIN_V2_spec.md; LOG.md).  NOT SUBMITTED by the builder:
# Sanaa submits after ratifying the spec (the exact line is in LOG.md):
#   mkdir -p ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_retrain_v2/run_n2v2/log
#   sbatch --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme n2v2.slurm
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/nn2_retrain_v2/code/n2v2_body.sh"
