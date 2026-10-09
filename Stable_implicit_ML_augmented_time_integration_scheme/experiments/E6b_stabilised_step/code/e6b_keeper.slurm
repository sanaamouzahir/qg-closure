#!/bin/bash
#SBATCH -J e6b_keeper
#SBATCH -p mit_normal
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 01:00:00
#SBATCH -o /home/%u/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E6b_stabilised_step/logs/slurm/%x.%j.log
# E6b keeper (copy of E6 e6_keeper.slurm, extended; laptop/agent independence).  Every cycle:
#  1. runs the CPU gate entries that are ready (W0b; W3b once the SPEC entries exist) -- pure numpy, this job;
#  2. submits the preemptable GPU gate job (e6b_gate_gpu.slurm) while GATE_GPU entries are pending and none is queued;
#  3. after an explicit gate PASS and once E6's plan is exhausted (J3), keeps e6b_chain_A/B submitted;
#  4. stops when the gate FAILED and no J9-override work is left, or when the whole E6b plan is exhausted.
# Self-resubmits (afterany) at start; single instance via a POOL lock.  results/STOP stops it.
set -u
D=~/Stable_implicit_ML_augmented_time_integration_scheme
K=$D/experiments/E6b_stabilised_step/code
RES=$D/experiments/E6b_stabilised_step/results
LOCK=/orcd/pool/005/sanaamz/E6b/keeper.lock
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
  SUCC=$(sbatch --parsable -J e6b_keeper --dependency=afterany:${SLURM_JOB_ID} --export=ALL,E6B_KEEPER_S=3300,E6B_KEEPER_SLEEP=600 e6b_keeper.slurm) && echo "== successor $SUCC"
fi
end=$((SECONDS + ${E6B_KEEPER_S:-3300}))
while [ $SECONDS -lt $end ]; do
  if [ -e $RES/STOP ]; then echo "== STOP present"; break; fi
  $PY e6b_cpu.py 2>&1 | tail -5
  read GG CPU V E6R PR <<< "$($PY e6b_keeper_state.py 2>/dev/null | tail -1)"
  echo "$(date -u +%FT%TZ) gate_gpu_pending=$GG cpu_remaining=$CPU verdict=$V e6_remaining=$E6R e6b_prod_remaining=$PR"
  if [ -z "$V" ]; then echo "== state helper failed; retry next cycle"; sleep 60; continue; fi
  if [ "$V" = "fail" ] && [ "${GG:-1}" -eq 0 ] && [ "${CPU:-1}" -eq 0 ] && [ "${PR:-1}" -eq 0 ]; then
    echo "== gate FAILED (recorded) and no override (J9) work left: keeper stops"
    [ -n "$SUCC" ] && scancel $SUCC; rm -rf $LOCK; $PY e6b_status.py >/dev/null 2>&1; $PY e6b_report.py >/dev/null 2>&1; exit 0
  fi
  if [ "${GG:-0}" -gt 0 ] && [ "$(squeue -u $USER -h -n e6b_gate | wc -l)" -eq 0 ]; then
    j=$(sbatch --parsable e6b_gate_gpu.slurm) && echo "$(date -u +%FT%TZ) submitted gate GPU job $j"
  fi
  if [ "$V" != "pending" ] && [ "${E6R:-1}" -eq 0 ]; then              # PASS: sections 4-5; FAIL: J9 subset only
    if [ "${PR:-1}" -eq 0 ] && [ "${CPU:-1}" -eq 0 ]; then
      echo "== E6b plan exhausted: keeper stops"
      [ -n "$SUCC" ] && scancel $SUCC; rm -rf $LOCK; $PY e6b_status.py >/dev/null 2>&1; $PY e6b_report.py >/dev/null 2>&1; exit 0
    fi
    for NAME in e6b_chain_A e6b_chain_B; do
      c=$(squeue -u $USER -h -n $NAME | wc -l)
      if [ "$c" -eq 0 ]; then
        j=$(sbatch --parsable -J $NAME --export=ALL,E6B_GUARD_S=19800 e6b_chain.slurm) && echo "$(date -u +%FT%TZ) submitted $NAME as $j"
      fi
    done
  fi
  $PY e6b_status.py >/dev/null 2>&1 || true
  $PY e6b_report.py >/dev/null 2>&1 || true
  sleep ${E6B_KEEPER_SLEEP:-600}
done
echo "== keeper $SLURM_JOB_ID cycle end $(date)"
