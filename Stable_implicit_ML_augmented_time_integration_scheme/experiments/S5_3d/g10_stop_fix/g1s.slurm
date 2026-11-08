#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --time-min=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH -J g1s_3d
#SBATCH --open-mode=append
# g10 unified-stop GPU job (spec G10_STOP_FIX v2.1; LOG.md). Submit from the deployed tree (the line is in LOG.md).
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/g10_stop_fix/code/g1s_body.sh"
