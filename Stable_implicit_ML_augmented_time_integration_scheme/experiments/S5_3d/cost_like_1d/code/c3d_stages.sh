#!/bin/bash
# c3d_stages.sh -- the stages of the 3-D cost study (c3d.py), sourced by c3d.slurm (GPU) and c3d_smoke_cpu.slurm (CPU smoke)
# after their sha gates (PY, D, OUT, SET, PICNET, NEWNET, PICSHA, NEWSHA, MEASURE_OPT set there).  No python heredocs (L017):
# every payload is c3d.py with its CLI.  Every stage is resumable (a finished item / select record / table is skipped),
# so a requeue resumes where the job stopped.
#   select   every cell of the set: plain Picard (rules g7, no net) -> q_map, rejects, the HIGH-q rule
#   prices   one price table per case (this GPU model) with every counted key, incl. both nets' forwards
#   measure  every cell in priority order (HIGH-q first, by q_map), each arm: the recorded run with the net in the loop
#            and the measured steps (c3d.py refuses ARK3 here: no --allow-ark3 is ever passed)
#   report   prices the items, BREAKEVEN_3D.md, COST_AT_EQUAL_ERROR_3D.md, SELECTION_3D.md, per_pass_costs.csv, PNG
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
C3D="$PY -B $D/experiments/S5_3d/cost_like_1d/code/c3d.py"
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
CELLS=$($C3D cells --set "$SET") || { echo "== STOP: cell list failed"; exit 5; }
echo "== cells ($SET): $(echo $CELLS | wc -w)"
for c in $CELLS; do
  run $C3D select --out "$OUT" --cell "$c" || { echo "== select $c FAILED"; rc=1; }
done
ORDER=$($C3D order --out "$OUT" --set "$SET" ${ORDER_ALL:+--all}) || { echo "== STOP: order failed"; exit 5; }
[ -n "$DRY" ] && ORDER=$CELLS
echo "== measure list (HIGH-q first by q_map${ORDER_ALL:+, all cells}): $(echo $ORDER | wc -w) cells: $ORDER"
seen=" "
for c in $ORDER; do
  case_=$(echo "$c" | cut -d: -f2)
  case "$seen" in *" $case_ "*) continue;; esac
  seen="$seen$case_ "
  run $C3D prices --out "$OUT" --cell "$c" --nets "$PICNET" "$NEWNET" || { echo "== prices $c FAILED: STOP (no cost without prices)"; exit 5; }
done
for c in $ORDER; do
  run $C3D measure --out "$OUT" --cell "$c" --arm picard_net --net "$PICNET" ${PICSHA:+--expect-sha $PICSHA} $MEASURE_OPT || { echo "== measure $c picard_net FAILED"; rc=1; }
  run $C3D measure --out "$OUT" --cell "$c" --arm newton_net --net "$NEWNET" ${NEWSHA:+--expect-sha $NEWSHA} $MEASURE_OPT || { echo "== measure $c newton_net FAILED"; rc=1; }
done
run $C3D report --out "$OUT" || rc=1
echo "== c3d stages rc=$rc  $(date)"
