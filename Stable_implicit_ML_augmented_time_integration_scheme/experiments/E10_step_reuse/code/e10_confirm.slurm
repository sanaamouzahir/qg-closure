#!/bin/bash
#SBATCH -J e10_confirm
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E10_step_reuse/logs/slurm/%x.%j.log
# E10 step C, CONFIRMATION ONLY (coordinator 2026-10-07: the full rerun is not started until the confirmation is
# reviewed).  Submit FROM code/ after results/rerun_best2/CONFIG.json exists:  sbatch e10_confirm.slurm
# Writes results/rerun_best2/CONFIRM_PASSED or CONFIRM_FAILED.  Does NOT submit or run the rerun.  No successor.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E10=$D/experiments/E10_step_reuse
RR=$E10/results/rerun_best2
cd $E10/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm PROVENANCE.txt; cat $RR/CONFIG.json
sha256sum $D/experiments/E8_implicit_slope_first_march/code/*.py
[ -e $RR/CONFIG.json ] || { echo "== CONFIG.json missing"; exit 0; }
for g in $($PY e10_confirm.py --entries); do
  [ -e "$RR/STOP" ] && { echo "== STOP present"; exit 0; }
  echo "== confirm $g  $(date)"; $PY e10_confirm.py --entry $g; echo "== confirm $g exit $?"
done
V=$($PY e10_confirm.py --verdict); echo "== confirmation verdict: $V"
[ "$V" = "pass" ] && date > $RR/CONFIRM_PASSED
[ "$V" = "fail" ] && date > $RR/CONFIRM_FAILED
exit 0
