#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E12_cheap_variant_decisive/logs/slurm/%x.%j.log
# E12 case chain (v2, user rulings 2026-10-07).  Submit FROM code/:
#   sbatch -J e12_<CASE> --export=ALL,E12_CASE=<CASE> [--dependency=afterok:<smoke job>] e12_chain.slurm
# Runs only if results/SMOKE2_PASS exists.  Runs the case's entries in order (probes, [heater test arms], h/4, h/2,
# RK3, split ladder, split at own max step, new-scheme ladder), one fresh process each, via --next (the list grows
# once the probes are recorded).  No entry starts after the guard (E12_GUARD_S, default 5 h); long marches checkpoint
# at the guard and resume in the successor.  ONE successor (afterany) while entries remain; generations capped at 12.
# Stop: touch ../results/STOP_<CASE>.  Never touches other experiments' jobs or files.
set -u
export E12_JOB_T0=$(date +%s)
export E12_GEN=${E12_GEN:-1}
export E12_GUARD_S=${E12_GUARD_S:-18000}
CASE=${E12_CASE:?E12_CASE missing}
D=~/Stable_implicit_ML_augmented_time_integration_scheme
E12=$D/experiments/E12_cheap_variant_decisive
cd $E12/code
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
PY=$D/env/bin/python
NAME=${SLURM_JOB_NAME:-e12_$CASE}
echo "== host $(hostname)  $(date)  job ${SLURM_JOB_ID}  case $CASE  generation $E12_GEN"
nvidia-smi --query-gpu=name,memory.total --format=csv
sha256sum *.py *.slurm
sha256sum $D/experiments/E10_step_reuse/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.py $D/experiments/E8_implicit_slope_first_march/code/*.json
[ -e $E12/results/SMOKE2_PASS ] || { echo "== no SMOKE2_PASS: not running"; exit 0; }
OTHER=$(squeue -u $USER -h -n $NAME -t R -o %i | grep -v "^${SLURM_JOB_ID}$" | head -1)
if [ -n "$OTHER" ]; then echo "== another $NAME job ($OTHER) is running: it picks up any new entries itself; exiting"; exit 0; fi
# per-case lock (atomic mkdir on the shared filesystem): only one job of a case runs entries at a time
LOCK=$E12/results/LOCK_$CASE
if ! mkdir $LOCK 2>/dev/null; then
  holder=$(cat $LOCK/job 2>/dev/null)
  if [ -n "$holder" ] && [ -n "$(squeue -h -j $holder -t R 2>/dev/null)" ]; then echo "== lock held by running job $holder: exiting"; exit 0; fi
  echo "== stale lock (holder ${holder:-unknown} not running): taking it"; rm -rf $LOCK; mkdir $LOCK || { echo "== lock race lost: exiting"; exit 0; }
fi
echo ${SLURM_JOB_ID} > $LOCK/job
trap 'rm -rf $LOCK' EXIT
if [ ! -e $E12/results/SMOKE3_PASS ]; then echo "== WARNING: no SMOKE3_PASS: the measured RK3/split baselines and the repaired-S2 arm are NOT listed in this job$( [ -e $E12/results/SMOKE3_FAIL ] && echo "; SMOKE3_FAIL: $(cat $E12/results/SMOKE3_FAIL)")"; fi
N=$($PY e12_gpu.py --remaining $CASE)
echo "== unfinished entries: $N"
if [ ! -e "$E12/results/STOP_$CASE" ] && [ "${N:-0}" -gt 0 ] && [ "$E12_GEN" -lt 12 ]; then
  Q=$(squeue -u $USER -h -n $NAME -t PD | wc -l)
  if [ "$Q" -eq 0 ]; then
    j=$(sbatch --parsable -J $NAME --export=ALL,E12_CASE=$CASE,E12_GEN=$((E12_GEN+1)) --dependency=afterany:${SLURM_JOB_ID} e12_chain.slurm) \
      && echo "== successor submitted: $j" && echo "$j $CASE gen $((E12_GEN+1)) $(date)" >> $E12/results/CHAIN_JOBS
  fi
fi
last=""
while true; do
  [ -e "$E12/results/STOP_$CASE" ] && { echo "== STOP present"; break; }
  el=$(( $(date +%s) - E12_JOB_T0 ))
  if [ $el -gt $E12_GUARD_S ]; then echo "== guard reached"; break; fi
  g=$($PY e12_gpu.py --next $CASE)
  [ -z "$g" ] && break
  if [ "$g" = "$last" ]; then echo "== $g not recorded after its run (checkpointed or waiting): stop this job"; break; fi
  echo "== entry $g  $(date)"; $PY e12_gpu.py --entry $g; echo "== entry $g exit $?  $(date)"
  last=$g
done
N=$($PY e12_gpu.py --remaining $CASE)
echo "== unfinished entries at end: $N"
if [ "${N:-0}" -eq 0 ]; then
  for j in $(squeue -u $USER -h -n $NAME -t PD -o %i); do scancel $j && echo "== cancelled own queued successor $j"; done
  date > $E12/results/ALL_DONE_$CASE
fi
# tables and plots from whatever is recorded (the last chain to finish leaves the final version); laptop-free
$PY e12_tables.py $E12/results $E12/report/E12_tables.md && echo "== tables rebuilt" || echo "== tables FAILED"
$PY e12_plots.py $E12/results $E12/report/plots && echo "== plots rebuilt" || echo "== plots FAILED"
exit 0
