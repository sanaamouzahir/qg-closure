#!/bin/bash
# lowq_stages.sh -- the ONE job of the low-q g10 rerun (spec experiments/S5_3d/spec/LOWQ_G10_RERUN_spec.md v1; decisions
# ../LOG.md), sourced by lowq.slurm after its sha gates (PY, D, OUT, OLDF, PRICE_ROOT, the nets NETA/NETP + NETSHA*).
# No python heredocs (L017).  Every stage its own interpreter; every finished row / record / match is skipped on
# requeue.  ORDER: references (no jax) -> identity GATE -> 3 arms x 3 cases -> RK3 (stability + exact searches, both
# norms) -> ARK3 cold (both norms) -> report -> ARK3 warm (both norms) -> report final.
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:?}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/lowq_g10/code
LQ="$PY -B $CD/lowq.py"
WK=$OUT/work
export C3D_ARK3_RULED=1
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
CASES="HOT_64 H1_64 Q1a_64"
win() { case $1 in HOT_64) echo 6200;; H1_64) echo 3393;; Q1a_64) echo 1010;; esac; }
rungs() { case $1 in HOT_64) echo 124,62,31,16,8,4;; H1_64) echo 30,20,15,11,8;; Q1a_64) echo 10,8;; esac; }
report() { run $PY -B $CD/lowq_report.py --out "$OUT" --price-root "$PRICE_ROOT" ${1:+--final} || { echo "== report: check failures (see md/LOWQ_G10.md)"; rc=1; }; }

stage "1. references: the stored E31 h_RK3/4 files of job 27564772 (no extension; STOP when T is missing)"
for c in $CASES; do
  run $LQ ref --out "$OUT" --case "$c" || { echo "== reference $c refused / failed: STOP"; exit 5; }
done
stage "2. identity (GATE): job 27564772's g7 plain-Picard strong-heater cell N 8, rerun in this tree, bit for bit"
run $LQ identity --out "$OUT" --work "$WK" --old-row "$OLDF/json/cells/plain_picard/H1_64_M400.json"; r=$?
if [ "$r" != 0 ]; then
  echo "== identity: rc $r (3 = MISMATCH): the tree is NOT proven -> STOP (no g10 run)"
  [ -n "$DRY" ] || echo "identity rc $r at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_IDENTITY.txt"
  report
  exit 7
fi
stage "3. the 3 arms, g10: (a) plain, (b) net 66884ca4, (c) piece-data net 97f70692; every case at its own window"
for c in $CASES; do
  run $LQ arms --out "$OUT" --work "$WK" --case "$c" --arm g10_plain --rungs "$(rungs $c)" --window-h "$(win $c)" || { echo "== g10_plain $c: an item failed / broke (recorded)"; rc=1; }
  run $LQ arms --out "$OUT" --work "$WK" --case "$c" --arm g10_net --net "$NETA" --expect-sha "$NETSHAA" --rungs "$(rungs $c)" --window-h "$(win $c)" || { echo "== g10_net ${NETSHAA:0:8} $c: failed / broke (recorded)"; rc=1; }
  run $LQ arms --out "$OUT" --work "$WK" --case "$c" --arm g10_net --net "$NETP" --expect-sha "$NETSHAP" --rungs "$(rungs $c)" --window-h "$(win $c)" || { echo "== g10_net ${NETSHAP:0:8} $c: failed / broke (recorded)"; rc=1; }
done
stage "4. RK3 (explicit): measured stability limit, then exact equal-error searches, rel l2 and scheme norm"
for c in $CASES; do
  for n in rel_l2 scheme; do
    run $LQ rk3 --out "$OUT" --work "$WK" --case "$c" --norm $n || { echo "== RK3 $c $n: stopped / failed (recorded)"; rc=1; }
  done
done
stage "5. ARK3 exact searches, cold (as stored): rel l2, scheme norm"
for c in $CASES; do
  for n in rel_l2 scheme; do
    run $LQ ark3 --out "$OUT" --work "$WK" --case "$c" --allow-ark3 --window-h "$(win $c)" --norm $n --ark3-variant cold --arm-prefix g10_ || { echo "== ARK3 $c $n cold: stopped / failed (recorded)"; rc=1; }
  done
done
report
stage "6. ARK3 exact searches, warm-started stage solves: rel l2, scheme norm"
for c in $CASES; do
  for n in rel_l2 scheme; do
    run $LQ ark3 --out "$OUT" --work "$WK" --case "$c" --allow-ark3 --window-h "$(win $c)" --norm $n --ark3-variant warm --arm-prefix g10_ || { echo "== ARK3 $c $n warm: stopped / failed (recorded)"; rc=1; }
  done
done
stage "7. report (final: every slot searched)"
report final
echo "== lowq stages rc=$rc  $(date)"
return 0 2>/dev/null || exit $rc
