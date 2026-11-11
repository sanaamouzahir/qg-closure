#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207,node4203 # node3006: CUDA init fails; node4207: foreign GPU memory (job 28061413); node4203: Sanaa 11 Nov
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH -J n2v2_il_3d
#SBATCH --open-mode=append
# NN2 v2.1 IN-LOOP round (11 Nov; spec NN2_RETRAIN_V2 C5 / A7: fit = train + train_loop, select = select + select_loop,
# warm from the out-of-loop net, lr / 3, epochs / 2, fresh fallback; LOG.md D9; ../INLOOP_PLAN_20261111.md).  NOT SUBMITTED
# by the builder.  Plan inloop: train_in -> evalnets (parent v2_out vs v2_in, every test split incl. _loop, never pooled)
# -> report.  Speed-fixed fit (fit_overlap, N2V2_DETERMINISTIC 0 by default).  3 h segments: USR1 900 s before the
# limit -> requeue; the fit resumes from fit_state.pkl, finished tasks from their rc markers.  Required exports (no
# defaults): N2V2_PARENT_NET, N2V2_PARENT_SHA256, N2V2_RECORDS_OUT, N2V2_RECORDS_LOOP, N2V2_OUT, N2V2_POOL,
# N2V2_COMPARE_NETS; N2V2_RECORDS must NOT be set (built: N2V2_OUT/records_combined).  Submit line: the plan file.
# Loss E round (11 Nov; ../INLOOP_PLAN_lossE_20261111.md): also N2V2_LOSS=E, N2V2_SOLVER_WEIGHTS, N2V2_SOLVER_WEIGHTS_SHA256
# (the SAME pinned files as the loss-E out-of-loop run) and N2V2_PARENT_LOSS=<A|E> (the champion's loss; checked against
# the parent manifest's loss_E.mode, rc 2 on mismatch).  The in-loop records must be made with THAT parent in the loop.
export N2V2_PLAN=inloop
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/nn2_retrain_v2/code/n2v2_body.sh"
