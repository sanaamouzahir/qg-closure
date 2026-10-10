#!/bin/bash
#SBATCH -J e26_splfdiag
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 00:45:00
#SBATCH --nice=400
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E26_linear_weights_fair/logs/%x.%j.log
# E26 post-hoc diagnostic (2026-10-09 evening): replay of the corrected split's first own-max step on the strong heater
# and the hot bump, sub-part by sub-part (e26_splf_diag.py).  Writes results/splf_diag/<case>.json only; never touches
# entries/.  One fresh process per case.  Submit FROM code/: sbatch e26_splf_diag.slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
PY=$D/env/bin/python
cd $D/experiments/E26_linear_weights_fair/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
sha256sum e26_splf_diag.py e26_gpu.py
for c in H1_128 HOT_64; do
  echo "== case $c $(date)"; $PY e26_splf_diag.py $c; echo "== case $c exit $? $(date)"
done
exit 0
