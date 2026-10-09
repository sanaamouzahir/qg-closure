#!/bin/bash
#SBATCH -J e10_extra
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E10_step_reuse/logs/slurm/%x.%j.log
# E10 extra entry (user ruling 2026-10-06).  Submit FROM code/:  sbatch --export=ALL,E10_VARIANT=<name> e10_extra.slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E10=$D/experiments/E10_step_reuse
cd $E10/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  variant ${E10_VARIANT}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm PROVENANCE.txt
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py
[ -e $E10/results/STOP ] && { echo "== STOP present"; exit 0; }
$PY e10_extra.py --variant "$E10_VARIANT"
echo "== exit $?  $(date)"
$PY e10_tables.py --entries $E10/results/entries --out $E10/report/E10_tables.md
exit 0
