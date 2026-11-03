#!/bin/bash
# n3g_stages.sh -- the ONE job of the 3-D NN3 g7 confirmation (spec experiments/S5_3d/spec/NN3_3D_G7_CONFIRM_spec.md v1),
# sourced by n3g.slurm after its sha gates (PY, D, OUT, MAIN, OLDF, PARENT set there).  No python heredocs (L017).  Every
# stage is its own interpreter (one case per process, nnj rule); finished cells are skipped on requeue.
# ORDER: train (+ the pre-registered gate) -> per case: exact arm, learned arm (refused unless the gate passed) -> report.
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/nn3_g7_confirm/code
N3G="$PY -B $CD/n3g.py"
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
CASES=$($N3G cases)
[ -n "$CASES" ] || { echo "== STOP: empty case list"; exit 5; }
$N3G plan | tail -1
stage "train the learned estimate (warm start, under-estimate penalty) + the pre-registered gate"
run $N3G train --out "$OUT" --data-root "$MAIN/experiments" --parent "$PARENT" || { echo "== train: failed / refused"; rc=1; }
stage "arms (exact, learned) on the full-T ladders of job 27564772, fallback ${N3G_FALLBACK:-halves}"
for c in $CASES; do
  run $N3G run --out "$OUT" --case "$c" --arm exact --repeats "$REPEATS" || { echo "== exact $c: an item failed or refused"; rc=1; }
  run $N3G run --out "$OUT" --case "$c" --arm learned --repeats "$REPEATS"
  r=$?; [ $r -eq 0 ] || { echo "== learned $c: rc $r (2 = refused, e.g. the gate did not pass)"; rc=1; }
done
stage report
run $PY -B $CD/n3g.py report --out "$OUT" --price-root "$OLDF/prices/cost_breakeven_3d_like_1d" --old-fullt "$OLDF" || { echo "== report: check failures (see md/N3G_RESULTS.md)"; rc=1; }
echo "== n3g stages rc=$rc  $(date)"
