#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203 # node3006: CUDA init fails; node4207: foreign GPU memory (job 28061413); node4203: Sanaa 11 Nov
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH -J n2d3_il_3d
#SBATCH --open-mode=append
# NN2 data v3, IN-LOOP records (11 Nov; nn2_retrain_v2/INLOOP_PLAN_20261111.md).  NOT SUBMITTED by the builder.  The SAME
# reduced plan (KHr_64 218 steps, TGVL_64 186 steps; same split rule, useful-pass rules, labels) as the out-of-loop data,
# with the out-of-loop net in the loop (full steps and pieces); records labelled phase 'in', split <base>_loop.  Stop
# reads D = d + c with the net on (Sanaa's ruling 11 Nov; job input N2D3_V3_NET_STOP_READS, default D).  P = min(memory P,
# 4).  3 h segments: USR1 600 s before the limit -> requeue; DONE markers resume.  Required exports: N2D3_NET (the model
# dir), N2D3_NET_SHA256 (pinned), N2D3_OUT (a FRESH folder; never run_reduced), S5_CODE_ROOT.  Submit line: the plan file.
export N2D3_WHICH=${N2D3_WHICH:-reduced}
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/nn2_data_v3/code/n2d3_body.sh"
