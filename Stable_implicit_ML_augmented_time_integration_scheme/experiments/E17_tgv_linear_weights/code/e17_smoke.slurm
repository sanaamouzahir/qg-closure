#!/bin/bash
#SBATCH -J e17_smoke
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --nice=300
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E17_tgv_linear_weights/logs/slurm/%x.%j.log
# E17 smoke (Taylor-Green 64^3, linear weights, E17_SUB=smoke, K = 20 h_RK3): SETUP, references, 2-step probe, both
# arms at 5h and 10h, RK3, split at 5h and own max.  Then the tables and plots scripts run on the smoke results (crash
# test).  Writes results/SMOKE_PASS or results/SMOKE_FAIL.
set -u
T0=$(date +%s)
export E17_JOB_T0=$T0 E15_JOB_T0=$T0 E12_JOB_T0=$T0
export E17_GUARD_S=6000 E15_GUARD_S=6000 E12_GUARD_S=6000
export E17_SUB=smoke
unset E15_SUB E12_SUB E15_RES
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E17=$D/experiments/E17_tgv_linear_weights
cd $E17/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm *.sh
for CASE in $($PY e17_gpu.py --cases); do
  last=""
  while true; do
    g=$($PY e17_gpu.py --next $CASE); [ -z "$g" ] && break
    [ "$g" = "$last" ] && { echo "== $g repeated: stop"; break; }
    echo "== entry $g  $(date)"; $PY e17_gpu.py --entry $g; echo "== entry $g exit $?  $(date)"; last=$g
  done
done
$PY e17_tables.py $E17/results/smoke $E17/report/smoke/E17_tables_smoke.md $D/experiments/E12_cheap_variant_decisive/results $D/experiments/E15_final_config_validation/results /orcd/pool/005/sanaamz/E17/smoke/ref /orcd/pool/005/sanaamz/E12/ref; TB=$?
$PY e17_plots.py $E17/results/smoke $E17/report/smoke/plots; PL=$?
V=$($PY e17_gpu.py --smoke-verdict)
[ $TB -eq 0 ] || V="$V; tables script exit $TB"
[ $PL -eq 0 ] || V="$V; plots script exit $PL"
echo "== smoke verdict: $V"
if [ "$V" = "pass" ]; then date > $E17/results/SMOKE_PASS; else echo "$V" > $E17/results/SMOKE_FAIL; fi
exit 0
