#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --exclude=node3006,node4207
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH -J n2d3_dry
# CPU dry run of the NN2 data v3 generation (spec NN2_DATA_V3): the preemption / restart test (numpy toy, the real lane
# loop and run_step); plan; the real KH path up to the GPU check; the 16^3 wiring case through run_step + assemble;
# summary.  From the deployed tree:
#   sbatch -o <OUT>/log/%x.%j.log --export=ALL,N2D3_WHICH=pilot,S5_CODE_ROOT=<tree> n2d3_dry.slurm
export N2D3_DRY=1
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/nn2_data_v3/code/n2d3_body.sh"
