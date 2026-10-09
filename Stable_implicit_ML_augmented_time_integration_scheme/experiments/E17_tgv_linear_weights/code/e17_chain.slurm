#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --nice=300
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E17_tgv_linear_weights/logs/slurm/%x.%j.log
# E17 case chain.  Submit FROM code/:
#   sbatch -J e17_<CASE> --nice=300 --export=ALL,E17_CASE=<CASE> --dependency=afterok:<smoke job> e17_chain.slurm
# Runs only if results/SMOKE_PASS exists.  Runs the case's entries in order, one fresh process each (--next).  No entry
# starts after the guard (5 h); long marches checkpoint at the guard and resume in the successor.  ONE successor
# (afterany) while work remains; generation cap 12.  This script NEVER cancels any job (no scancel): a successor with
# nothing left exits at once.  The chain that finds the case done submits the final tables/plots job once (atomic mkdir).
# Stop: touch ../results/STOP_<CASE>.  Never touches other experiments' jobs or files.
set -u
T0=$(date +%s)
export E17_JOB_T0=$T0 E15_JOB_T0=$T0 E12_JOB_T0=$T0
export E17_GUARD_S=${E17_GUARD_S:-18000}
export E15_GUARD_S=$E17_GUARD_S E12_GUARD_S=$E17_GUARD_S
export E17_GEN=${E17_GEN:-1}
unset E15_SUB E12_SUB E15_RES
CASE=${E17_CASE:?E17_CASE missing}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E17=$D/experiments/E17_tgv_linear_weights
cd $E17/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e17_$CASE}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  case $CASE  generation $E17_GEN"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm *.sh
sha256sum $D/experiments/E15_final_config_validation/code/e15_gpu.py $D/experiments/E12_cheap_variant_decisive/code/e12_gpu.py
sha256sum $D/experiments/E10_step_reuse/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/cost_step_count_run_stats/code/e2_wrapper.py
[ -e $E17/results/SMOKE_PASS ] || { echo "== no SMOKE_PASS: not running"; exit 0; }
LOCK=$E17/results/LOCK_$CASE
if ! mkdir $LOCK 2>/dev/null; then
  holder=$(cat $LOCK/job 2>/dev/null)
  if [ -n "$holder" ] && [ -n "$(squeue -h -j $holder -t R 2>/dev/null)" ]; then echo "== lock held by running job $holder: exiting"; exit 0; fi
  echo "== stale lock (holder ${holder:-unknown} not running): taking it"; rm -rf $LOCK; mkdir $LOCK || { echo "== lock race lost: exiting"; exit 0; }
fi
echo ${SLURM_JOB_ID} > $LOCK/job
trap 'rm -rf $LOCK' EXIT
N=$($PY e17_gpu.py --remaining $CASE)
echo "== unfinished entries (incl. unresolved gates): $N"
if [ ! -e "$E17/results/STOP_$CASE" ] && [ "${N:-0}" -gt 0 ] && [ "$E17_GEN" -lt 12 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    j=$(sbatch --parsable --nice=300 -J $NAME --export=ALL,E17_CASE=$CASE,E17_GEN=$((E17_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e17_chain.slurm) \
      && echo "== successor submitted: $j" && echo "$j $CASE gen $((E17_GEN+1)) $(date)" >> $E17/results/CHAIN_JOBS
  fi
fi
last=""
while true; do
  [ -e "$E17/results/STOP_$CASE" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - T0 ))
  if [ $el -gt $E17_GUARD_S ]; then echo "== guard reached"; break; fi
  g=$($PY e17_gpu.py --next $CASE)
  [ -z "$g" ] && break
  if [ "$g" = "$last" ]; then echo "== $g not recorded after its run (checkpointed): stop this job"; break; fi
  echo "== entry $g  $(date)"; $PY e17_gpu.py --entry $g; echo "== entry $g exit $?  $(date)"
  last=$g
done
N=$($PY e17_gpu.py --remaining $CASE)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  date > $E17/results/ALL_DONE_$CASE
  alld=1
  for c in $($PY e17_gpu.py --cases); do [ -e $E17/results/ALL_DONE_$c ] || alld=0; done
  if [ $alld -eq 1 ] && mkdir $E17/results/FINAL_SUBMITTED 2>/dev/null; then
    j=$(sbatch --parsable --nice=300 -J e17_final e17_final.slurm) && echo "$j" > $E17/results/FINAL_SUBMITTED/job && echo "== final tables job $j"
  fi
fi
exit 0
