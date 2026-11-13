#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH -J pec_sweep
#SBATCH --open-mode=append
# CFL x Peclet sweep, HERM only (../LOG.md).  ONE L40S; one job per case so both mit_normal L40S are used.  No path is
# hard-coded: give -o and every PEC_* input on the sbatch line:
#   sbatch -o <PEC_OUT>/log/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree>,PEC_OUT=..,PEC_POOL=..,PEC_PHASE=pilot,PEC_CASES=TGV pec.slurm
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/pe_cfl_sweep/code/pec_body.sh"
