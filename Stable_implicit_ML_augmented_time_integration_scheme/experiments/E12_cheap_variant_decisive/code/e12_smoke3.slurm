#!/bin/bash
#SBATCH -J e12_smoke3
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E12_cheap_variant_decisive/logs/slurm/%x.%j.log
# E12 smoke 3 (user decision 2026-10-07 evening): the repaired-S2 heater arm on the weak heater 64^3, inside the smoke2
# plan (its probe/reference are reused; only the NEWS2 entries are new).  Writes results/SMOKE3_PASS or SMOKE3_FAIL.
set -u
export E12_JOB_T0=$(date +%s)
export E12_SUB=smoke2
export E12_GUARD_S=3000
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E12=$D/experiments/E12_cheap_variant_decisive
cd $E12/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
sha256sum *.py *.slurm
last=""
while true; do
  g=$($PY e12_gpu.py --next Q1a_64); [ -z "$g" ] && break
  [ "$g" = "$last" ] && { echo "== $g repeated: stop"; break; }
  echo "== entry $g  $(date)"; $PY e12_gpu.py --entry $g; echo "== entry $g exit $?  $(date)"; last=$g
done
V=$($PY e12_gpu.py --smoke3-verdict)
echo "== smoke3 verdict: $V"
if [ "$V" = "pass" ]; then date > $E12/results/SMOKE3_PASS; else echo "$V" > $E12/results/SMOKE3_FAIL; fi
exit 0
