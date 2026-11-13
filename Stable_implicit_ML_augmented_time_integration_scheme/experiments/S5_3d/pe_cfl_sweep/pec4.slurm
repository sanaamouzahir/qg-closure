#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,node4204,node1600,node3205
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH -J pec_sweep
#SBATCH --open-mode=append
# = pec3.slurm + the KH relax start (pec_body_v6.sh -> pec_body_v5.sh: pec_v3 config, report v5; LOG.md D13).
# extra input: PEC_KH_START=<scratch copy of the stored production KH state>.  ONE case per job:
#   sbatch -o <PEC_OUT>/log/%x.%j.log --export=ALL,S5_CODE_ROOT=<tree>,PEC_OUT=..,PEC_POOL=..,PEC_KEEP=..,PEC_PHASE=all,PEC_CASES=KH pec2.slurm
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/pe_cfl_sweep/code/pec_body_v6.sh"
