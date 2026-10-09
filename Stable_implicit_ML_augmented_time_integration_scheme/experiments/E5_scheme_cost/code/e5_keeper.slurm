#!/bin/bash
#SBATCH -J e5_keeper
#SBATCH -p mit_normal
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 01:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E5_scheme_cost/logs/slurm/%x.%j.log
# E5-E5f keeper (laptop independence): every 10 min, resubmit any missing GPU chain (e5_chain_A / e5_chain_B) while
# unfinished plan entries remain, refresh STATUS.md; self-resubmits (afterany) at start; stops when the plan is
# exhausted or results/STOP exists.  Single instance: lock directory on POOL holding the owner's job id (a stale lock
# whose owner is not in squeue is taken over).  Submit FROM code/:  sbatch e5_keeper.slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
K=$D/experiments/E5_scheme_cost/code
RES=$D/experiments/E5_scheme_cost/results
LOCK=/orcd/pool/005/sanaamz/E5/keeper.lock
PY=$D/env/bin/python
cd $K
echo "== keeper $SLURM_JOB_ID on $(hostname) $(date)"
if mkdir $LOCK 2>/dev/null; then
  echo $SLURM_JOB_ID > $LOCK/job
else
  holder=$(cat $LOCK/job 2>/dev/null)
  if [ -n "$holder" ] && [ "$holder" != "$SLURM_JOB_ID" ] && squeue -h -j "$holder" 2>/dev/null | grep -q .; then
    echo "== another keeper ($holder) holds the lock and is alive: exit"; exit 0
  fi
  echo $SLURM_JOB_ID > $LOCK/job
  echo "== took over stale lock (was: $holder)"
fi
SUCC=""
if [ ! -e $RES/STOP ]; then
  SUCC=$(sbatch --parsable -J e5_keeper --dependency=afterany:${SLURM_JOB_ID} e5_keeper.slurm) && echo "== successor $SUCC"
fi
end=$((SECONDS + 3300))
while [ $SECONDS -lt $end ]; do
  if [ -e $RES/STOP ]; then echo "== STOP present"; break; fi
  N=$($PY e5_driver.py --remaining 2>/dev/null)
  N=${N:-1}
  echo "$(date -u +%FT%TZ) remaining groups $N"
  if [ "$N" -eq 0 ]; then
    echo "== plan exhausted: keeper stops"
    [ -n "$SUCC" ] && scancel $SUCC
    rm -rf $LOCK
    $PY e5_status.py >/dev/null 2>&1 || true
    exit 0
  fi
  for NAME in e5_chain_A e5_chain_B; do
    c=$(squeue -u $USER -h -n $NAME | wc -l)
    if [ "$c" -eq 0 ]; then
      j=$(sbatch --parsable -J $NAME e5_chain.slurm) && echo "$(date -u +%FT%TZ) resubmitted $NAME as $j"
    fi
  done
  $PY e5_status.py >/dev/null 2>&1 || true
  sleep 600
done
echo "== keeper $SLURM_JOB_ID cycle end $(date)"
