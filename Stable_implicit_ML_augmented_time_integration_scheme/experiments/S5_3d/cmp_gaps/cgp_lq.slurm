#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207 # node3006: CUDA init fails; node4207: a GPU full of foreign memory (job 28061413)
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --time-min=01:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH -J cgp_lq_3d
#SBATCH --open-mode=append
# Comparator-gap GPU job, part lq (../LOG.md). No path is hard-coded: give -o and every CGP_* input on the sbatch line:
#   sbatch -o <CGP_OUT>/log/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree>,CGP_OUT=..,CGP_POOL=..,CGP_SRC_PRICES=..[,CGP_SRC_OUT=..,CGP_SRC_WORK=..] cgp_lq.slurm
export CGP_PART=lq
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/cmp_gaps/code/cgp_body.sh"
