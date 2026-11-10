#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207 # node3006: CUDA init fails; node4207: a GPU full of foreign memory (job 28061413)
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --time-min=01:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J n2d3_3d
#SBATCH --open-mode=append
# NN2 data v3 generation (spec experiments/S5_3d/spec/NN2_DATA_V3_spec.md).  NOT SUBMITTED: gate = the g10p phase-1 test
# (job 28546599) passed AND Sanaa's go.  Ruling 1 (9 Nov night): REDUCED first (default); full only after Sanaa has
# looked at it (N2D3_FULL_APPROVED=1 required).  From the deployed tree:
#   sbatch -o <OUT>/log/%x.%j.log --export=ALL,N2D3_WHICH=reduced,N2D3_OUT=<OUT>,S5_CODE_ROOT=<tree> n2d3.slurm
# The -o path is MANDATORY (else slurm-%j.out lands in the submit directory, outside N2D3_OUT).  P worker processes share
# the GPU (P from the smoke's measured peak); 16 CPUs = 2 per worker (the worker + its background record writer).
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/nn2_data_v3/code/n2d3_body.sh"
