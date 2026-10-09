#!/bin/bash
#SBATCH -J e14_smoke
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 01:30:00
#SBATCH --nice=500
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E14_solve_limit/logs/slurm/%x.%j.log
# E14 smoke: Taylor-Green 64^3 at 5 h_RK3, 2 steps, every arm, tight cap 15, StepR equality check (results/smoke).
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E=$D/experiments/E14_solve_limit
cd $E/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
export E14_SUB=smoke
export E14_JOB_T0=$(date +%s)
export E14_GUARD_S=4800
PY=$D/env/bin/python
mkdir -p $E/results/smoke/entries $E/logs/slurm
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm *.sh PROVENANCE.md 2>/dev/null
for g in $($PY e14_gpu.py --cells); do
  echo "== cell $g  $(date)"
  $PY e14_gpu.py --entry $g
  echo "== cell $g exit $?  $(date)"
done
echo "== remaining: $($PY e14_gpu.py --remaining)"
exit 0
