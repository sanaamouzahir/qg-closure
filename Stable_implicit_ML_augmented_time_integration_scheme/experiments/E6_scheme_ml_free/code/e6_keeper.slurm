#!/bin/bash
#SBATCH -J e6_keeper
#SBATCH -p mit_normal
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 01:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E6_scheme_ml_free/logs/slurm/%x.%j.log
# E6 keeper (copy of E5 e5_keeper.slurm) (laptop independence): every 10 min, resubmit any missing GPU chain (e6_chain_A / e6_chain_B) while
# unfinished plan entries remain, refresh STATUS.md; self-resubmits (afterany) at start; stops when the plan is
# exhausted or results/STOP exists.  Single instance: lock directory on POOL holding the owner's job id (a stale lock
# whose owner is not in squeue is taken over).  Submit FROM code/:  sbatch e6_keeper.slurm
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
K=$D/experiments/E6_scheme_ml_free/code
RES=$D/experiments/E6_scheme_ml_free/results
LOCK=/orcd/pool/005/sanaamz/E6/keeper.lock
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
  SUCC=$(sbatch --parsable -J e6_keeper --dependency=afterany:${SLURM_JOB_ID} --export=ALL,E6_KEEPER_S=3300,E6_KEEPER_SLEEP=600 e6_keeper.slurm) && echo "== successor $SUCC"
fi
end=$((SECONDS + ${E6_KEEPER_S:-3300}))
while [ $SECONDS -lt $end ]; do
  if [ -e $RES/STOP ]; then echo "== STOP present"; break; fi
  N=$($PY e6_driver.py --remaining 2>/dev/null)
  N=${N:-1}
  echo "$(date -u +%FT%TZ) remaining groups $N"
  if [ "$N" -eq 0 ]; then
    echo "== plan exhausted: keeper stops"
    [ -n "$SUCC" ] && scancel $SUCC
    rm -rf $LOCK
    $PY e6_status.py >/dev/null 2>&1 || true
    exit 0
  fi
  for NAME in e6_chain_A e6_chain_B; do
    c=$(squeue -u $USER -h -n $NAME | wc -l)
    if [ "$c" -eq 0 ]; then
      j=$(sbatch --parsable -J $NAME --export=ALL,E6_GUARD_S=19800 e6_chain.slurm) && echo "$(date -u +%FT%TZ) resubmitted $NAME as $j"
    fi
  done
  $PY e6_status.py >/dev/null 2>&1 || true
  sleep ${E6_KEEPER_SLEEP:-600}
done
echo "== keeper $SLURM_JOB_ID cycle end $(date)"
