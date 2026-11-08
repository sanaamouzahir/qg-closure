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
#SBATCH -J n2sf_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_smoothflux_retrain/run_n2sf/log/%x.%j.log
#SBATCH --open-mode=append
# NN2 smooth-flux retrain, ONE GPU job (spec experiments/S5_3d/spec/NN2_SMOOTHFLUX_RETRAIN_spec.md v1; LOG.md D1).
# Submit from the deployed tree (the log folder must exist: mkdir -p .../run_n2sf/log):
#   sbatch --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme n2sf.slurm
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/nn2_smoothflux_retrain/code/n2sf_body.sh"
