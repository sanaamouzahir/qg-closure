#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E16_positivity_and_heat_limit/logs/slurm/%x.%j.log
# E16 case chain.  Submit FROM code/:
#   sbatch --nice=200 -J e16_<CASE> --export=ALL,E16_CASE=<CASE> --dependency=afterok:<smoke job> e16_chain.slurm
# Runs only if results/SMOKE_PASS exists.  Runs the case's entries in order, one fresh process each (--next).  No entry
# starts after the guard (E16_GUARD_S, default 5 h); the RK3 reference checkpoints at the guard and resumes in the
# successor; an interrupted march reruns from its start (attempt cap in e16_gpu.py).  ONE successor (afterany, nice 200)
# while work remains (including the unresolved case-B gate); generation cap 8.  This script NEVER cancels any job (no
# scancel): a successor with nothing left exits at once.  The chain that finds every case done submits the final
# tables/plots job once (atomic mkdir).  Stop: touch ../results/STOP_<CASE>.  Never touches other experiments' jobs/files.
set -u
export E16_JOB_T0=$(date +%s)
export E16_GEN=${E16_GEN:-1}
export E16_GUARD_S=${E16_GUARD_S:-18000}
CASE=${E16_CASE:?E16_CASE missing}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E16=$D/experiments/E16_positivity_and_heat_limit
cd $E16/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e16_$CASE}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  case $CASE  generation $E16_GEN"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm *.sh
sha256sum $D/experiments/E15_final_config_validation/code/e15_gpu.py $D/experiments/E12_cheap_variant_decisive/code/e12_gpu.py
sha256sum $D/experiments/E9_sound_in_L/code/partA/e9a_gpu.py $D/experiments/E9_sound_in_L/code/partA/e9aD_gpu.py
sha256sum $D/experiments/E10_step_reuse/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
[ -e $E16/results/SMOKE_PASS ] || { echo "== no SMOKE_PASS: not running"; exit 0; }
LOCK=$E16/results/LOCK_$CASE
if ! mkdir $LOCK 2>/dev/null; then
  holder=$(cat $LOCK/job 2>/dev/null)
  if [ -n "$holder" ] && [ -n "$(squeue -h -j $holder -t R 2>/dev/null)" ]; then echo "== lock held by running job $holder: exiting"; exit 0; fi
  echo "== stale lock (holder ${holder:-unknown} not running): taking it"; rm -rf $LOCK; mkdir $LOCK || { echo "== lock race lost: exiting"; exit 0; }
fi
echo ${SLURM_JOB_ID} > $LOCK/job
trap 'rm -rf $LOCK' EXIT
N=$($PY e16_gpu.py --remaining $CASE)
echo "== unfinished entries (incl. unresolved gate): $N"
if [ ! -e "$E16/results/STOP_$CASE" ] && [ "${N:-0}" -gt 0 ] && [ "$E16_GEN" -lt 8 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    j=$(sbatch --parsable --nice=200 -J $NAME --export=ALL,E16_CASE=$CASE,E16_GEN=$((E16_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e16_chain.slurm) \
      && echo "== successor submitted: $j" && echo "$j $CASE gen $((E16_GEN+1)) $(date)" >> $E16/results/CHAIN_JOBS
  fi
fi
last=""
while true; do
  [ -e "$E16/results/STOP_$CASE" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E16_JOB_T0 ))
  if [ $el -gt $E16_GUARD_S ]; then echo "== guard reached"; break; fi
  g=$($PY e16_gpu.py --next $CASE)
  [ -z "$g" ] && break
  if [ "$g" = "$last" ]; then echo "== $g not recorded after its run (checkpointed): stop this job"; break; fi
  echo "== entry $g  $(date)"; $PY e16_gpu.py --entry $g; echo "== entry $g exit $?  $(date)"
  last=$g
done
N=$($PY e16_gpu.py --remaining $CASE)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  date > $E16/results/ALL_DONE_$CASE
  alld=1
  for c in $($PY e16_gpu.py --cases); do [ -e $E16/results/ALL_DONE_$c ] || alld=0; done
  if [ $alld -eq 1 ] && mkdir $E16/results/FINAL_SUBMITTED 2>/dev/null; then
    j=$(sbatch --parsable -J e16_final e16_final.slurm) && echo "$j" > $E16/results/FINAL_SUBMITTED/job && echo "== final tables job $j"
  fi
fi
exit 0
