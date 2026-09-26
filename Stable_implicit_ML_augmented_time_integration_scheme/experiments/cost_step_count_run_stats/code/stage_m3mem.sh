#!/bin/bash
# Staging GPU test of the M3 memory fix (m_time.py: jvp references to host, jvp_linearity before lin_vs_jvp,
# linearization released after lin_vs_jvp).  Store results_dev_m3mem (never results/).  From code_staging/:
#   sbatch -J e2_m3mem -p mit_normal_gpu --gres=gpu:l40s:1 -c 8 --mem=128G -t 01:00:00 -o ../logs/slurm/%x.%j.log stage_m3mem.sh
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
cd $D/experiments/cost_step_count_run_stats/code_staging
export E2_RESULTS_DIR=results_dev_m3mem MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
echo "== host $(hostname) $(date) job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== provenance (L017)"; sha256sum *.py *.sh
for G in "M3|H1|128|C|on" "M3ST|H1|128|C|on"; do
  $D/env/bin/python e2_worker.py --group "$G"; echo "== rc $? $G"; done
echo "== done $(date)"
