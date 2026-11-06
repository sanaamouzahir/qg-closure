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
#SBATCH -J ltj2_3d
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/lean_two_jobs/run_ltj2/log/%x.%j.log
#SBATCH --open-mode=append
# Lean 3-D GPU job 2 (spec experiments/S5_3d/spec/LEAN_TWO_JOBS_spec.md v2; ../LOG.md). Submit from the deployed tree:
#   sbatch --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme ltj2.slurm
export LTJ_JOB=2
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/lean_two_jobs/code/ltj_body.sh"
