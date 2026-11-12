#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203,node4106,node1319,node3509,node3402
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=03:30:00
#SBATCH -J rcs_tgc
# Low-q Taylor-Green re-timing ("recost") job (LOG.md): one L40S, the timed runs one after another, alone on the card.
# sbatch -D <scratch run dir> -o <scratch run dir>/log/rcs_%j.out --export=ALL,S5_CODE_ROOT=<tree> rcs.slurm
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/lowq_recost/code/rcs_body.sh"
