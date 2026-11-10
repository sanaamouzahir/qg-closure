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
#SBATCH -J g10plq_3d
#SBATCH --open-mode=append
# OPTIONAL low-q rescale probe (g10p_lq.py). Submit from the deployed tree with every input on the line:
#   sbatch -o <G10P_OUT>/log/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree>,G10P_OUT=..,G10P_SRC_OUT=..,G10P_SRC_WORK=..,LTJ_CASE_ROOT=..,G10P_PRICE_ROOT=.. g10p_lq.slurm
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/g10p_test/code/g10p_lq_body.sh"
