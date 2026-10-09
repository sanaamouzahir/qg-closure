#!/bin/bash
#SBATCH -J e10_ab
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E10_step_reuse/logs/slurm/%x.%j.log
# E10 Addendum 2026-10-06 parts A + B (one short detached job).  Submit FROM code/:  sbatch e10_ab.slurm
# One fresh python process per entry (A: 3 cells x 6 preconditioner arms, lockstep; B: blast double start); entries
# recorded atomically in results/ab/entries and skipped on resume.  No successor.  Stop: touch ../results/ab/STOP.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E10=$D/experiments/E10_step_reuse
cd $E10/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
mkdir -p $E10/results/ab/entries
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm PROVENANCE.txt
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
for g in $($PY e10_ab.py --entries); do
  [ -e $E10/results/ab/STOP ] && { echo "== STOP present"; break; }
  echo "== entry $g  $(date)"
  $PY e10_ab.py --entry $g
  echo "== entry $g exit $?  $(date)"
done
echo "== remaining: $($PY e10_ab.py --remaining)"
[ "$($PY e10_ab.py --remaining)" = "0" ] && date > $E10/results/ab/ALL_DONE
exit 0
