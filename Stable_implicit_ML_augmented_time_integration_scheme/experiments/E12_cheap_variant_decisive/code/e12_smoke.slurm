#!/bin/bash
#SBATCH -J e12_smoke2
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E12_cheap_variant_decisive/logs/slurm/%x.%j.log
# E12 smoke v2 (user rulings 2026-10-07): weak heater 64^3 (heater configuration, arm a) and blast 64^3 (arm b), tiny
# probes (2 steps), reference ladder, RK3, split ladder, new-scheme marches of >= 2 steps; results/smoke2.
# Writes results/SMOKE2_PASS or results/SMOKE2_FAIL.  Always exits 0.
set -u
export E12_JOB_T0=$(date +%s)
export E12_SUB=smoke2
export E12_GUARD_S=6600
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E12=$D/experiments/E12_cheap_variant_decisive
cd $E12/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm
for CASE in Q1a_64 B2_64; do
  last=""
  while true; do
    g=$($PY e12_gpu.py --next $CASE); [ -z "$g" ] && break
    [ "$g" = "$last" ] && { echo "== $g repeated: stop"; break; }
    echo "== entry $g  $(date)"; $PY e12_gpu.py --entry $g; echo "== entry $g exit $?  $(date)"; last=$g
  done
done
V=$($PY e12_gpu.py --smoke-verdict)
echo "== smoke verdict: $V"
if [ "$V" = "pass" ]; then date > $E12/results/SMOKE2_PASS; else echo "$V" > $E12/results/SMOKE2_FAIL; fi
exit 0
