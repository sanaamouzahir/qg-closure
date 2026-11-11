#!/bin/bash
#SBATCH -p mit_preemptable
#SBATCH --gres=gpu:l40s:1
#SBATCH --exclude=node3006,node4207 # node3006: CUDA init fails; node4207: foreign memory on the GPU (job 28061413)
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --time-min=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@900
#SBATCH -J n2v2_3d
#SBATCH --open-mode=append
# NN2 training v2, ONE GPU job (spec experiments/S5_3d/spec/NN2_RETRAIN_V2_spec.md, v2.1 NN2_RETRAIN_V2p1; LOG.md).
# NOT SUBMITTED by the builder.  Sanaa 10 Nov: inputs come in via the job, outputs go where the job says; no hard-coded
# data or output path here (no -o in this header: the submit line gives -o $O/log/%x.%j.log).  Required exports: N2V2_RECORDS
# (records root, read only), N2V2_OUT, N2V2_POOL, N2V2_COMPARE_NETS ('none' or label=dir,...); see code/n2v2_body.sh.
# Optional: N2V2_DETERMINISTIC=0 (default: the train task runs WITHOUT --xla_gpu_deterministic_ops, speed fix A) | 1.
# Pass explicit --time / --time-min on the command line (the partition has DefaultTime=NONE; the header is the cap).
#   T=/home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme
#   R=<records root>; O=<out>; P=<pool>
#   mkdir -p $O/log $P && cd $T/experiments/S5_3d/nn2_retrain_v2 && sbatch --time=12:00:00 --time-min=04:00:00 \
#     -o $O/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T,N2V2_RECORDS=$R,N2V2_OUT=$O,N2V2_POOL=$P,N2V2_COMPARE_NETS=none n2v2.slurm
source "${S5_CODE_ROOT:?S5_CODE_ROOT must be set}/experiments/S5_3d/nn2_retrain_v2/code/n2v2_body.sh"
