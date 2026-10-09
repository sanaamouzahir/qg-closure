#!/bin/bash
#SBATCH -J e16_smoke
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E16_positivity_and_heat_limit/logs/slurm/%x.%j.log
# E16 smoke (E16_SUB=smoke, results/smoke): hot bump REF to 3 x 3000 + arms i/ii/iii at 200 (2 steps) and i/iii at 3000
# (2 steps); strong heater Arnoldi, REF to 3 x 1000, control 1000 (2 steps).  Then the tables and plots scripts on the
# smoke results (crash test).  Writes results/SMOKE_PASS or results/SMOKE_FAIL.  Submit with --nice=200.
set -u
export E16_JOB_T0=$(date +%s)
export E16_SUB=smoke
export E16_GUARD_S=6000
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E16=$D/experiments/E16_positivity_and_heat_limit
cd $E16/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm *.sh
for CASE in $($PY e16_gpu.py --cases); do
  last=""
  while true; do
    g=$($PY e16_gpu.py --next $CASE); [ -z "$g" ] && break
    [ "$g" = "$last" ] && { echo "== $g repeated: stop"; break; }
    echo "== entry $g  $(date)"; $PY e16_gpu.py --entry $g; echo "== entry $g exit $?  $(date)"; last=$g
  done
done
OLD=$D/experiments/E11_overnight_autonomy/results/trackD/d6c/entries/D__D2__H1_128__M1000__n20__pc-l6c.json
$PY e16_tables.py $E16/results/smoke $E16/report/smoke/E16_tables_smoke.md $OLD; TB=$?
$PY e16_plots.py $E16/results/smoke $E16/report/smoke/plots; PL=$?
V=$($PY e16_gpu.py --smoke-verdict)
[ $TB -eq 0 ] || V="$V; tables script exit $TB"
[ $PL -eq 0 ] || V="$V; plots script exit $PL"
echo "== smoke verdict: $V"
if [ "$V" = "pass" ]; then date > $E16/results/SMOKE_PASS; else echo "$V" > $E16/results/SMOKE_FAIL; fi
exit 0
