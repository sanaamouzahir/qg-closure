#!/bin/bash
# foc_stages.sh -- the ONE job of the fourth-order comparator study (spec experiments/S5_3d/spec/
# FOURTH_ORDER_COMPARATORS_spec.md v2; decisions ../LOG.md), sourced by foc.slurm after its gates (PY, D, OUT, WKL,
# WORKH, G10OUT, PREVOUT, OLDF, PRICE_ROOT, NETA/NETB + NETSHA*, FOC_LASTFIELD).  No python heredocs (L017).
# Sanaa 5 Nov: the independent work runs in PARALLEL on the ONE L40S, at most FOC_SLOTS (4) processes alive: the
# unit is one (case, method) task (finer than one stream per case, so the long hot-bump work is not one serial chain);
# a low-q case's plain Picard ladder runs before its comparator tasks (they need our error levels); KH / TGV reuse job
# 27911326's arms + ARK3 and run RK3 / RK4 / ARK4.  Every process: XLA_PYTHON_CLIENT_PREALLOCATE=false, MEM_FRACTION = FOC_MEMFRAC.
# Every finished row / record / match is skipped on requeue.  ORDER: 1 references + import (no jax) -> 2 identity
# GATES (3 processes) -> 3a low-q ladders -> 3b 26 comparator tasks -> 4 report -> 5 retime ALONE (one rung per case and method that ran
# shared) -> 6 report final.
set -u
DRY=${DRYRUN:-}
SLOTS=${FOC_SLOTS:-4}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=${FOC_MEMFRAC:-0.22}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:?}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/fourth_order_cmp/code
FO="$PY -B $CD/foc.py"
export C3D_ARK3_RULED=1
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
LOWQ="HOT_64 H1_64 Q1a_64"
HIGHQ="KHr_64 TGVL_64"
STREAMS="HOT_64 KHr_64 TGVL_64 H1_64 Q1a_64"
win() { case $1 in HOT_64) echo 6200;; H1_64) echo 3393;; Q1a_64) echo 1010;; *) echo 2000;; esac; }
rungs() { case $1 in HOT_64) echo 124,62,31,16,8,4;; H1_64) echo 30,20,15,11,8;; Q1a_64) echo 10,8;;
          KHr_64) echo 100,80,65,50,40,33,25,20;; TGVL_64) echo 80,65,50,40,33,25,20;; esac; }
work() { case $1 in KHr_64|TGVL_64) echo "$WORKH";; *) echo "$WKL";; esac; }
report() { run $PY -B $CD/foc_report.py --out "$OUT" --price-root "$PRICE_ROOT" --old-rk3 "$OLDF/json/cells/rk3" ${1:+--final} || { echo "== report: check failures (see md/FOURTH_ORDER_CMP.md)"; rc=1; }; }

stage "1. references: low q = the stored E31 files (no extension, STOP when T is missing); high q = import of job 27911326 (references, arm rows, ARK3 runs + searches; reused as is)"
for c in $LOWQ; do
  run $FO ref --out "$OUT" --case "$c" || { echo "== reference $c refused / failed: STOP"; exit 5; }
done
run $FO import --out "$OUT" --g10-out "$G10OUT" --prev-out "$PREVOUT" || { echo "== import refused / failed: STOP"; exit 5; }

stage "2. identity GATES (3 processes): job 27564772's g7 plain strong-heater cell N 8; job 27818706's arm 4 at KH N 65 and TGV N 50"
if [ -z "$DRY" ]; then
  $FO identity --part lowq --out "$OUT" --work "$WKL" --old-row "$OLDF/json/cells/plain_picard/H1_64_M400.json" > "$OUT/log/identity_lowq.log" 2>&1 & p1=$!
  $FO identity --part highq --out "$OUT" --prev-out "$PREVOUT" --work "$WORKH" --case KHr_64 --N 65 --net "$NETB" --expect-sha "$NETSHAB" > "$OUT/log/identity_KHr_64.log" 2>&1 & p2=$!
  $FO identity --part highq --out "$OUT" --prev-out "$PREVOUT" --work "$WORKH" --case TGVL_64 --N 50 --net "$NETB" --expect-sha "$NETSHAB" > "$OUT/log/identity_TGVL_64.log" 2>&1 & p3=$!
  ir=0; for p in $p1 $p2 $p3; do wait $p || ir=$?; done
  tail -n 3 "$OUT"/log/identity_*.log
else
  echo "== RUN $FO identity --part lowq ... ; --part highq KHr_64 N 65 ; --part highq TGVL_64 N 50 (net $NETSHAB)"; ir=0
fi
if [ "$ir" != 0 ]; then
  echo "== identity: rc $ir (3 = MISMATCH): the tree is NOT proven -> STOP (no campaign run)"
  [ -n "$DRY" ] || echo "identity rc $ir at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_IDENTITY.txt"
  report
  exit 7
fi

# The parallel unit is ONE TASK = (case, method): both norms of one comparator in one task, serially (they share the
# method's run cache); different tasks never write the same file.  Low-q comparator tasks start only after that
# case's plain Picard ladder (it sets the error levels).  KH / TGV reuse job 27911326's arm rows and ARK3 searches.
task() {   # task <case> <method>; method = arms | rk3 | rk4 | ark3:cold | ark3:warm | ark4:cold | ark4:warm
  local c=$1 m=$2 w W n r=0 s v
  w=$(win $c); W=$(work $c); s=${m%%:*}; v=cold; case $m in *:*) v=${m##*:};; esac
  export FOC_WALL_CONDITION="shared GPU (up to $SLOTS processes on one L40S)"
  echo "== task $c $m start $(date)"
  if [ "$m" = arms ]; then
    run $FO arms --out "$OUT" --work "$W" --case "$c" --arm g10_plain --rungs "$(rungs $c)" --window-h "$w" || r=1
  elif [ "$s" = ark3 ]; then
    for n in rel_l2 scheme; do
      run $FO ark3 --out "$OUT" --work "$W" --case "$c" --allow-ark3 --window-h "$w" --norm $n --ark3-variant $v --arm-prefix g10_ || r=1
    done
  else
    for n in rel_l2 scheme; do
      run $FO cmp --out "$OUT" --work "$W" --case "$c" --scheme $s --variant $v --norm $n || r=1
    done
  fi
  echo "== task $c $m end rc $r $(date)"
  [ -n "$DRY" ] || echo "$r" > "$OUT/log/task_${c}_${m/:/_}.rc"
  return $r
}
pool() {   # pool <case:method> ...: at most $SLOTS tasks alive; each its own log
  local x c m
  for x in "$@"; do
    c=${x%%/*}; m=${x#*/}
    if [ -n "$DRY" ]; then task "$c" "$m"; continue; fi
    while [ "$(jobs -rp | wc -l)" -ge "$SLOTS" ]; do wait -n; done
    task "$c" "$m" > "$OUT/log/task_${c}_${m/:/_}.log" 2>&1 &
    echo "== task $c $m launched (pid $!)  $(date)"
  done
  [ -n "$DRY" ] || wait
  for x in "$@"; do c=${x%%/*}; m=${x#*/}
    [ -n "$DRY" ] || { [ "$(cat "$OUT/log/task_${c}_${m/:/_}.rc" 2>/dev/null)" = 0 ] || { echo "== task $c $m rc $(cat "$OUT/log/task_${c}_${m/:/_}.rc" 2>/dev/null || echo missing)"; rc=1; }; }
  done
}

stage "3a. the low-q plain Picard ladders (g10), 3 processes"
pool HOT_64/arms H1_64/arms Q1a_64/arms
stage "3b. the comparator tasks, at most $SLOTS alive (mem fraction $XLA_PYTHON_CLIENT_MEM_FRACTION each); longest expected first"
pool HOT_64/rk3 HOT_64/rk4 H1_64/rk3 H1_64/rk4 HOT_64/ark3:cold HOT_64/ark3:warm HOT_64/ark4:cold HOT_64/ark4:warm      KHr_64/ark4:cold KHr_64/ark4:warm TGVL_64/ark4:cold TGVL_64/ark4:warm KHr_64/rk3 KHr_64/rk4 TGVL_64/rk3 TGVL_64/rk4      H1_64/ark3:cold H1_64/ark3:warm H1_64/ark4:cold H1_64/ark4:warm      Q1a_64/rk3 Q1a_64/rk4 Q1a_64/ark3:cold Q1a_64/ark3:warm Q1a_64/ark4:cold Q1a_64/ark4:warm
stage "4. report (every task done)"
report

stage "5. retime ALONE: one rung per case and method, one process at a time (walls only; never a cost)"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
for c in $STREAMS; do   # only what ran under sharing (the reused KH / TGV arm and ARK3 walls were measured alone)
  W=$(work $c)
  case $c in HOT_64|H1_64|Q1a_64)
    run $FO retime --out "$OUT" --work "$W" --case "$c" --scheme arm --arm g10_plain || rc=1
    for m in ark3:cold ark3:warm; do run $FO retime --out "$OUT" --work "$W" --case "$c" --scheme ${m%%:*} --variant ${m##*:} || rc=1; done;;
  esac
  for m in rk3:cold rk4:cold ark4:cold ark4:warm; do
    run $FO retime --out "$OUT" --work "$W" --case "$c" --scheme ${m%%:*} --variant ${m##*:} || rc=1
  done
done
stage "6. report (final: every slot searched)"
report final
echo "== foc stages rc=$rc  $(date)"
return 0 2>/dev/null || exit $rc
