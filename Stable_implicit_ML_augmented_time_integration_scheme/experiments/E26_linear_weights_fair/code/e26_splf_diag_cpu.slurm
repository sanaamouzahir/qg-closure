#!/bin/bash
#SBATCH -J e26_splfdiag_cpu
#SBATCH -p mit_normal
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --nice=400
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E26_linear_weights_fair/logs/%x.%j.log
# RAN ONCE (job 25457959) AND FAILED BY DESIGN: the E8 context asserts an L40S (assert_l40s), so this CPU twin cannot run.
# Kept as a record only.  E26 post-hoc diagnostic, CPU twin of e26_splf_diag.slurm (output results/splf_diag_cpu/): replay of the corrected split's first own-max step on the strong heater
# and the hot bump, sub-part by sub-part (e26_splf_diag.py).  Writes results/splf_diag/<case>.json only; never touches
# entries/.  One fresh process per case.  Submit FROM code/: sbatch e26_splf_diag.slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
PY=$D/env/bin/python
cd $D/experiments/E26_linear_weights_fair/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cpu E26_DIAG_SUFFIX=_cpu
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
sha256sum e26_splf_diag.py e26_gpu.py
for c in H1_128 HOT_64; do
  echo "== case $c $(date)"; $PY e26_splf_diag.py $c; echo "== case $c exit $? $(date)"
done
exit 0
