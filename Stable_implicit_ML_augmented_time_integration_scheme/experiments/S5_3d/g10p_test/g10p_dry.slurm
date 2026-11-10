#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH -J g10p_dry
# CPU dry run of the stop-rule v3 TEST (spec G10_STOP_FIX_v3_TEST): plan; the real KH case up to the GPU check; the 16^3
# wiring case end to end (3 schemes x 2 steps + truth + tight tree); summary.  Submit from the deployed tree:
#   sbatch -o <OUT>/log/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree> g10p_dry.slurm
export G10P_DRY=1
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/g10p_test/code/g10p_body.sh"
