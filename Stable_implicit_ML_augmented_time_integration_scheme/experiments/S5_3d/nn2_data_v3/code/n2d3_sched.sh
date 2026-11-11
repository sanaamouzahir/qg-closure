#!/bin/bash
# n2d3_sched.sh -- the worker scheduler of the NN2 data v3 job body (dynamic re-split, 10 Nov).  Sourced by n2d3_body.sh
# and by test_n2d3.dynamic_split.  A worker process holds ONE case (one scheme / reference context) and exits when its
# case's todo list is empty; this scheduler keeps P slots busy: whenever a worker exits, every free slot gets a NEW
# worker for the case with the largest expected todo seconds per worker (n2d3_core.next_case), while any todo work
# remains, so no lane is left alone at the end.  Restart semantics unchanged: the queue is rebuilt at a (re)start by
# 'n2d3.py queue' (stale claims dropped, DONE samples skipped); claims are atomic renames.
# The caller defines:
#   n2d3_launch <case> <wid>     start ONE worker in the background (so that $! is its pid)
#   n2d3_nextcase "<running>"    print the case a free slot should take, or 'none' (running = "KHr_64=2,TGVL_64=1")
# and keeps PIDS (the USR1 trap kills $PIDS).  Result: SCHED_RC = the worst worker rc; SCHED_STARTED = workers started.
n2d3_running() {
  local p k=0 t=0
  for p in "${!N2D3_PCASE[@]}"; do
    case "${N2D3_PCASE[$p]}" in KHr_64) k=$((k+1));; *) t=$((t+1));; esac
  done
  echo "KHr_64=$k,TGVL_64=$t"
}

n2d3_start() {
  SCHED_STARTED=$((SCHED_STARTED+1))
  local w
  case "$1" in KHr_64) w=k$SCHED_STARTED;; *) w=t$SCHED_STARTED;; esac
  n2d3_launch "$1" "$w"
  N2D3_PCASE[$!]=$1
  PIDS="${!N2D3_PCASE[*]}"
  echo "== start worker $w ($1) pid $! $(date +%T); running $(n2d3_running)"
}

n2d3_schedule() {
  local P=$1 NK=$2 NT=$3 i p r c
  declare -gA N2D3_PCASE=()
  SCHED_RC=0; SCHED_STARTED=0
  for i in $(seq 1 "$NK"); do [ ${#N2D3_PCASE[@]} -lt "$P" ] && n2d3_start KHr_64; done   # never more than P alive
  for i in $(seq 1 "$NT"); do [ ${#N2D3_PCASE[@]} -lt "$P" ] && n2d3_start TGVL_64; done
  while [ ${#N2D3_PCASE[@]} -gt 0 ]; do
    sleep "${N2D3_SCHED_POLL:-10}" & wait $!          # interruptible: the USR1 trap runs at once
    for p in "${!N2D3_PCASE[@]}"; do
      kill -0 "$p" 2>/dev/null && continue
      wait "$p"; r=$?
      [ $r -gt $SCHED_RC ] && SCHED_RC=$r
      echo "== worker pid $p (${N2D3_PCASE[$p]}) exited rc $r $(date +%T)"
      unset "N2D3_PCASE[$p]"
    done
    PIDS="${!N2D3_PCASE[*]}"
    while [ ${#N2D3_PCASE[@]} -lt "$P" ]; do
      c=$(n2d3_nextcase "$(n2d3_running)")
      case "$c" in KHr_64|TGVL_64) n2d3_start "$c";; *) break;; esac
    done
  done
  PIDS=""
  echo "== scheduler: $SCHED_STARTED workers started over the job, worst rc $SCHED_RC"
}
