#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E15_final_config_validation/logs/slurm/%x.%j.log
# E15 case chain.  Submit FROM code/:
#   sbatch -J e15_<CASE> --export=ALL,E15_CASE=<CASE> --dependency=afterok:<smoke job> e15_chain.slurm
# Runs only if results/SMOKE_PASS exists.  Runs the case's entries in order, one fresh process each (--next).  No entry
# starts after the guard (E15_GUARD_S, default 5 h); long marches checkpoint at the guard and resume in the successor.
# ONE successor (afterany) while work remains; generation cap 12.  This script NEVER cancels any job (no scancel): a
# successor with nothing left exits at once (rule from the 2026-10-08 E12 strong-heater incident; checked by
# test_chain_rules.sh).  The chain that finds every case done submits the final tables/plots job once (atomic mkdir).
# Stop: touch ../results/STOP_<CASE>.  Never touches other experiments' jobs or files.
set -u
export E15_JOB_T0=$(date +%s)
export E15_GEN=${E15_GEN:-1}
export E15_GUARD_S=${E15_GUARD_S:-18000}
CASE=${E15_CASE:?E15_CASE missing}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E15=$D/experiments/E15_final_config_validation
cd $E15/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e15_$CASE}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  case $CASE  generation $E15_GEN"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm *.sh
sha256sum $D/experiments/E12_cheap_variant_decisive/code/e12_gpu.py $D/experiments/E14_solve_limit/code/e14_gpu.py
sha256sum $D/experiments/E10_step_reuse/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
[ -e $E15/results/SMOKE_PASS ] || { echo "== no SMOKE_PASS: not running"; exit 0; }
LOCK=$E15/results/LOCK_$CASE
if ! mkdir $LOCK 2>/dev/null; then
  holder=$(cat $LOCK/job 2>/dev/null)
  if [ -n "$holder" ] && [ -n "$(squeue -h -j $holder -t R 2>/dev/null)" ]; then echo "== lock held by running job $holder: exiting"; exit 0; fi
  echo "== stale lock (holder ${holder:-unknown} not running): taking it"; rm -rf $LOCK; mkdir $LOCK || { echo "== lock race lost: exiting"; exit 0; }
fi
echo ${SLURM_JOB_ID} > $LOCK/job
trap 'rm -rf $LOCK' EXIT
N=$($PY e15_gpu.py --remaining $CASE)
echo "== unfinished entries (incl. unresolved gates): $N"
if [ ! -e "$E15/results/STOP_$CASE" ] && [ "${N:-0}" -gt 0 ] && [ "$E15_GEN" -lt 12 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    j=$(sbatch --parsable -J $NAME --export=ALL,E15_CASE=$CASE,E15_GEN=$((E15_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e15_chain.slurm) \
      && echo "== successor submitted: $j" && echo "$j $CASE gen $((E15_GEN+1)) $(date)" >> $E15/results/CHAIN_JOBS
  fi
fi
last=""
while true; do
  [ -e "$E15/results/STOP_$CASE" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E15_JOB_T0 ))
  if [ $el -gt $E15_GUARD_S ]; then echo "== guard reached"; break; fi
  g=$($PY e15_gpu.py --next $CASE)
  [ -z "$g" ] && break
  if [ "$g" = "$last" ]; then echo "== $g not recorded after its run (checkpointed): stop this job"; break; fi
  echo "== entry $g  $(date)"; $PY e15_gpu.py --entry $g; echo "== entry $g exit $?  $(date)"
  last=$g
done
N=$($PY e15_gpu.py --remaining $CASE)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  date > $E15/results/ALL_DONE_$CASE
  alld=1
  for c in $($PY e15_gpu.py --cases); do [ -e $E15/results/ALL_DONE_$c ] || alld=0; done
  if [ $alld -eq 1 ] && mkdir $E15/results/FINAL_SUBMITTED 2>/dev/null; then
    j=$(sbatch --parsable -J e15_final e15_final.slurm) && echo "$j" > $E15/results/FINAL_SUBMITTED/job && echo "== final tables job $j"
  fi
fi
exit 0
