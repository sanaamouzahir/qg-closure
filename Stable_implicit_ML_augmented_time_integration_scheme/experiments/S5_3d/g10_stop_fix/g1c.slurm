#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --time-min=03:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH -J g1c_3d
#SBATCH --open-mode=append
# short GPU check of the floor issue (Sanaa 8 Nov): submit with --export=ALL,S5_CODE_ROOT=<tree>,G1S_CHECK=1,G1S_RUN=run_g1c
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/g10_stop_fix/code/g1s_body.sh"
