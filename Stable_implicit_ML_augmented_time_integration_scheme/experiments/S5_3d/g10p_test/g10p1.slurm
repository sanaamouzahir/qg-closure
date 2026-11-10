#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207 # node3006: CUDA init fails; node4207: a GPU full of foreign memory (job 28061413)
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --time-min=01:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J g10p1_3d
#SBATCH --open-mode=append
# Stop-rule v3 TEST, phase 1 (spec experiments/S5_3d/spec/G10_STOP_FIX_v3_TEST_spec.md). Submit from the deployed tree:
#   sbatch -o <OUT>/log/%x.%j.log --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme g10p1.slurm
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/g10p_test/code/g10p_body.sh"
