#!/bin/bash
#SBATCH -J e15_smoke
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E15_final_config_validation/logs/slurm/%x.%j.log
# E15 smoke (64^3, E15_SUB=smoke): weak heater 64^3 at 10x (2-step probe, NEW, LOCK 2 steps, RK3c, split at both tau),
# blast 64^3 at 2x arm b (NEW, LOCK, split tau 1e-10); E12 smoke2 references re-used through REFCHK.  Then the tables
# and plots scripts run on the smoke results (crash test).  Writes results/SMOKE_PASS or results/SMOKE_FAIL.
set -u
export E15_JOB_T0=$(date +%s)
export E15_SUB=smoke
export E15_GUARD_S=6000
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E15=$D/experiments/E15_final_config_validation
cd $E15/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm *.sh
for CASE in $($PY e15_gpu.py --cases); do
  last=""
  while true; do
    g=$($PY e15_gpu.py --next $CASE); [ -z "$g" ] && break
    [ "$g" = "$last" ] && { echo "== $g repeated: stop"; break; }
    echo "== entry $g  $(date)"; $PY e15_gpu.py --entry $g; echo "== entry $g exit $?  $(date)"; last=$g
  done
done
$PY e15_tables.py $E15/results/smoke $D/experiments/E12_cheap_variant_decisive/results/smoke2 $E15/report/smoke/E15_tables_smoke.md; TB=$?
$PY e15_plots.py $E15/results/smoke $D/experiments/E12_cheap_variant_decisive/results/smoke2 $E15/report/smoke/plots $E15/report/smoke/E15_curves.json; PL=$?
V=$($PY e15_gpu.py --smoke-verdict)
[ $TB -eq 0 ] || V="$V; tables script exit $TB"
[ $PL -eq 0 ] || V="$V; plots script exit $PL"
echo "== smoke verdict: $V"
if [ "$V" = "pass" ]; then date > $E15/results/SMOKE_PASS; else echo "$V" > $E15/results/SMOKE_FAIL; fi
exit 0
