#!/bin/bash
# sfc_stages.sh -- the smooth-flux comparator job (decisions ../LOG.md), sourced by sfc.slurm after its gates (PY, D,
# OUT, SG, WORK, WORKH, G10OUT, PREVOUT, OLDF, PRICE_ROOT, NETA/NETB + NETSHA*, FOC_LASTFIELD).  No python heredocs (L017).
# ONE dependency-aware pool on the ONE L40S, at most SFC_SLOTS (4) python processes alive (PREALLOCATE false, a memory
# fraction each).  Units (tasks), in launch-priority order; a task starts only when its inputs exist:
#   ref:<case>      d (+ the alpha0 record) + warm-up + the smooth-flux reference (no input)
#   gate:<x>        the stock-flux identity GATE (foc.py identity, unchanged, its own out SG; production flux)
#   arms:<case>:<a> our arms (g10, halves): low q plain; KH / TGV plain + NN2 66884ca4 + NN2 14ac168d
#                   (input: the case's reference AND all three gates PASS; else skipped, rc 7 / 5)
#   cmp:<case>:<m>  RK3 / RK4 (stability limit + searches), ARK3 cold / warm, ARK4 cold / warm, both norms
#                   (input: every arm task of the case finished)
# then: report -> retime ALONE (one rung per case and method) -> report final.  Every finished reference / row / search is
# skipped when a later segment (job 2, or a requeue) runs the same script: the whole job is resumable at run level.
set -u
DRY=${DRYRUN:-}
SLOTS=${SFC_SLOTS:-4}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=${SFC_MEMFRAC:-0.22}
export C3D_ARK3_RULED=1
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
CD=$D/experiments/S5_3d/smooth_flux_cmp/code
SF="$PY -B $CD/sfc.py"
FO="$PY -B $D/experiments/S5_3d/fourth_order_cmp/code/foc.py"      # the stock gate ONLY (production flux)
RCD=$OUT/log/rc_${SLURM_JOB_ID:-dry}_${SLURM_RESTART_COUNT:-0}        # this segment's task exit codes
[ -n "$DRY" ] || mkdir -p "$OUT/log" "$RCD"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
LOWQ="HOT_64 H1_64 Q1a_64"
HIGHQ="KHr_64 TGVL_64"
ALLC="HOT_64 KHr_64 TGVL_64 H1_64 Q1a_64"
win() { case $1 in HOT_64) echo 6200;; H1_64) echo 3393;; Q1a_64) echo 1010;; *) echo 2000;; esac; }
rungs() { case $1 in HOT_64) echo 124,62,31,16,8,4;; H1_64) echo 30,20,15,11,8;; Q1a_64) echo 10,8;;
          KHr_64) echo 100,80,65,50,40,33,25,20;; TGVL_64) echo 80,65,50,40,33,25,20;; esac; }
armsof() { case $1 in KHr_64|TGVL_64) echo plain netA netB;; *) echo plain;; esac; }
rcf() { echo "$RCD/$(echo "$1" | tr ':/' '__').rc"; }
rcv() { cat "$(rcf "$1")" 2>/dev/null || echo missing; }
deps() {   # the tasks a task needs finished
  local k=${1%%:*} r=${1#*:} c
  c=${r%%:*}
  case $k in
    ref) echo "gate:lowq gate:KHr_64 gate:TGVL_64";;
    arms) echo "ref:$c gate:lowq gate:KHr_64 gate:TGVL_64";;
    cmp) echo "ref:$c"; for x in $(armsof $c); do echo "arms:$c:$x"; done;;
  esac
}
ready() { local d; for d in $(deps "$1"); do [ -f "$(rcf "$d")" ] || return 1; done; return 0; }
gates_ok() { local x; for x in gate:lowq gate:KHr_64 gate:TGVL_64; do [ "$(rcv $x)" = 0 ] || return 1; done; return 0; }

task() {   # task <id>
  local id=$1 k r c m s v n w x=0
  k=${id%%:*}; r=${id#*:}; c=${r%%:*}; m=${r#*:}
  export FOC_WALL_CONDITION="shared GPU (up to $SLOTS processes on one L40S)"
  echo "== task $id start $(date)"
  case $k in
    ref)
      if [ -z "$DRY" ] && ! gates_ok; then echo "== $id: the stock identity GATE did not pass: skipped (no smooth run)"; x=7
      else run $SF ref --out "$OUT" --work "$WORK" --case "$c" --stock-work "$WORKH" || x=5; fi;;
    gate)
      if [ "$c" = lowq ]; then
        run $FO identity --part lowq --out "$SG" --work "$SG/work" --old-row "$OLDF/json/cells/plain_picard/H1_64_M400.json" || x=$?
      else
        n=65; [ "$c" = TGVL_64 ] && n=50
        run $FO identity --part highq --out "$SG" --prev-out "$PREVOUT" --work "$WORKH" --case "$c" --N $n --net "$NETB" --expect-sha "$NETSHAB" || x=$?
      fi;;
    arms)
      if [ -z "$DRY" ] && [ "$(rcv ref:$c)" != 0 ]; then echo "== $id: no reference for $c (ref rc $(rcv ref:$c)): skipped"; x=5
      elif [ -z "$DRY" ] && ! gates_ok; then echo "== $id: the stock identity GATE did not pass: skipped (no smooth run)"; x=7
      else
        w=$(win $c)
        case $m in
          plain) run $SF arms --out "$OUT" --work "$WORK" --case "$c" --arm g10_plain --rungs "$(rungs $c)" --window-h "$w" || x=1;;
          netA) run $SF arms --out "$OUT" --work "$WORK" --case "$c" --arm g10_net --net "$NETA" --expect-sha "$NETSHAA" --rungs "$(rungs $c)" --window-h "$w" || x=1;;
          netB) run $SF arms --out "$OUT" --work "$WORK" --case "$c" --arm g10_net --net "$NETB" --expect-sha "$NETSHAB" --rungs "$(rungs $c)" --window-h "$w" || x=1;;
        esac
      fi;;
    cmp)
      s=${m%%_*}; v=cold; case $m in *_warm) v=warm;; esac; w=$(win $c)
      if [ -z "$DRY" ] && { [ "$(rcv ref:$c)" != 0 ] || ! gates_ok; }; then echo "== $id: no reference / gate: skipped"; x=5
      else
        for n in rel_l2 scheme; do
          if [ "$s" = ark3 ]; then
            run $SF ark3 --out "$OUT" --work "$WORK" --case "$c" --allow-ark3 --window-h "$w" --norm $n --ark3-variant $v --arm-prefix g10_ || x=1
          else
            run $SF cmp --out "$OUT" --work "$WORK" --case "$c" --scheme $s --variant $v --norm $n || x=1
          fi
        done
      fi;;
  esac
  echo "== task $id end rc $x $(date)"
  [ -n "$DRY" ] || echo "$x" > "$(rcf "$id")"
  return $x
}

pool() {   # pool <task id> ...: the first READY task in the list is launched whenever fewer than $SLOTS are alive
  local pend=("$@") i x launched
  if [ -n "$DRY" ]; then for x in "${pend[@]}"; do echo "== [deps: $(deps "$x" | tr '\n' ' ')]"; task "$x"; done; return 0; fi
  while [ ${#pend[@]} -gt 0 ]; do
    launched=0
    if [ "$(jobs -rp | wc -l)" -lt "$SLOTS" ]; then
      for i in "${!pend[@]}"; do
        x=${pend[$i]}
        if ready "$x"; then
          task "$x" >> "$OUT/log/task_$(echo "$x" | tr ':/' '__').log" 2>&1 &
          echo "== task $x launched (pid $!)  $(date)"
          unset 'pend[i]'; pend=("${pend[@]}"); launched=1; break
        fi
      done
    fi
    if [ $launched = 0 ]; then
      if [ "$(jobs -rp | wc -l)" -gt 0 ]; then wait -n
      else echo "== pool: ${#pend[@]} task(s) never became ready (${pend[*]}): STOP"; rc=1; break; fi
    fi
  done
  wait
}

stage "0. the stock GATE's inputs (no jax): the low-q reference record of the stored files (H1_64), job 27911326's KH / TGV records"
run $SF gate-prep --out "$OUT" --gate-out "$SG" --g10-out "$G10OUT" --prev-out "$PREVOUT" || { echo "== gate-prep refused / failed: STOP"; exit 5; }

T=(gate:lowq gate:KHr_64 gate:TGVL_64)
for c in HOT_64 H1_64 KHr_64 TGVL_64 Q1a_64; do T+=("ref:$c"); done
for c in KHr_64 TGVL_64 Q1a_64 H1_64 HOT_64; do for x in $(armsof $c); do T+=("arms:$c:$x"); done; done
T+=(cmp:HOT_64:rk3 cmp:HOT_64:rk4 cmp:H1_64:rk3 cmp:H1_64:rk4 cmp:KHr_64:ark3 cmp:TGVL_64:ark3
    cmp:HOT_64:ark3 cmp:HOT_64:ark3_warm cmp:HOT_64:ark4 cmp:HOT_64:ark4_warm
    cmp:KHr_64:ark4 cmp:KHr_64:ark4_warm cmp:TGVL_64:ark4 cmp:TGVL_64:ark4_warm
    cmp:KHr_64:ark3_warm cmp:TGVL_64:ark3_warm cmp:KHr_64:rk3 cmp:KHr_64:rk4 cmp:TGVL_64:rk3 cmp:TGVL_64:rk4
    cmp:H1_64:ark3 cmp:H1_64:ark3_warm cmp:H1_64:ark4 cmp:H1_64:ark4_warm
    cmp:Q1a_64:rk3 cmp:Q1a_64:rk4 cmp:Q1a_64:ark3 cmp:Q1a_64:ark3_warm cmp:Q1a_64:ark4 cmp:Q1a_64:ark4_warm)
stage "1. the pool: ${#T[@]} tasks (3 gates, 5 references, 9 arm ladders, 30 comparator tasks), at most $SLOTS alive"
pool "${T[@]}"
if [ -z "$DRY" ]; then
  for x in "${T[@]}"; do [ "$(rcv $x)" = 0 ] || { echo "== task $x rc $(rcv $x)"; rc=1; }; done
fi
if [ -z "$DRY" ] && ! gates_ok; then
  echo "== the stock identity GATE: lowq $(rcv gate:lowq), KH $(rcv gate:KHr_64), TGV $(rcv gate:TGVL_64) (3 = MISMATCH): the tree is NOT proven, no smooth run was made"
  echo "identity rc lowq $(rcv gate:lowq) KH $(rcv gate:KHr_64) TGV $(rcv gate:TGVL_64) at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_IDENTITY.txt"
fi
report() { run $PY -B $CD/sfc_report.py --out "$OUT" --price-root "$PRICE_ROOT" --gate-out "$SG" ${1:+--final} || { echo "== report: check failures (see md/SMOOTH_FLUX_CMP.md)"; rc=1; }; }
stage "2. report (every task done)"
report

stage "3. retime ALONE: one rung per case and method, one process at a time (walls only; never a cost)"
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
for c in $ALLC; do
  if [ -z "$DRY" ] && ! gates_ok; then echo "== retime: the stock identity GATE did not pass, nothing retimed"; break; fi
  if [ -z "$DRY" ] && [ "$(rcv ref:$c)" != 0 ]; then echo "== retime $c: no reference, skipped"; continue; fi
  run $SF retime --out "$OUT" --work "$WORK" --case "$c" --scheme arm --arm g10_plain || rc=1
  case $c in KHr_64|TGVL_64)
    run $SF retime --out "$OUT" --work "$WORK" --case "$c" --scheme arm --arm g10_net --net "$NETA" --expect-sha "$NETSHAA" || rc=1
    run $SF retime --out "$OUT" --work "$WORK" --case "$c" --scheme arm --arm g10_net --net "$NETB" --expect-sha "$NETSHAB" || rc=1;;
  esac
  for m in rk3:cold rk4:cold ark3:cold ark3:warm ark4:cold ark4:warm; do
    run $SF retime --out "$OUT" --work "$WORK" --case "$c" --scheme ${m%%:*} --variant ${m##*:} || rc=1
  done
done
stage "4. report (final: every slot searched)"
report final
echo "== sfc stages rc=$rc  $(date)"
return 0 2>/dev/null || exit $rc
