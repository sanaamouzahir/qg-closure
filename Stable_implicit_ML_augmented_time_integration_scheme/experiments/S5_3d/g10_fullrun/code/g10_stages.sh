#!/bin/bash
# g10_stages.sh -- the ONE job of the g10 full-run comparison (spec experiments/S5_3d/spec/G10_LOCK_AND_FULLRUN_spec.md
# v1; decisions ../LOG.md), sourced by g10.slurm after its sha gates (PY, D, OUT, WORK, PREVOUT, OLDOUT, BNOUT, OLDF, the
# nets NETA/NETB/NETP + NETSHA*, the rungs set there).  No python heredocs (L017).  Every stage its own interpreter; every
# finished row / record / match is skipped on requeue (hfa.py and g10.py resume).  A broken / stalled rung is recorded
# and the ladder goes on (continue_on_break).  ORDER: import -> identity (GATE: a mismatch stops the job) -> the 4 arms
# x KH (8 rungs) + TGV (7 rungs), window 2000 -> ARK3 exact searches (cold rel l2, cold scheme, report, warm rel l2,
# warm scheme) -> report.
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:?}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/g10_fullrun/code
G10="$PY -B $CD/g10.py"
HFA="$PY -B $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py"
PRICE_ROOT=$OLDF/prices/cost_breakeven_3d_like_1d
export C3D_ARK3_RULED=1
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
CASES="KHr_64 TGVL_64"
rungs() { if [ "$1" = KHr_64 ]; then echo "$G10_KH"; else echo "$G10_TGV"; fi; }
netarm() {   # netarm <net dir> <sha>: g10 + that net, both cases, window 2000
  local c
  for c in $CASES; do
    run $HFA arms --out "$OUT" --work "$WORK" --case "$c" --arm g10_net --net "$1" --expect-sha "$2" --rungs "$(rungs $c)" --window-h 2000 || { echo "== g10_net ${2:0:8} $c: an item failed / broke (recorded)"; rc=1; }
  done
}
ark3() {  # ark3 <norm> <variant>
  local c
  for c in $CASES; do
    run $HFA ark3 --out "$OUT" --work "$WORK" --case "$c" --allow-ark3 --window-h 2000 --norm "$1" --ark3-variant "$2" --arm-prefix g10_ || { echo "== ARK3 $c $1 $2: stopped / failed (recorded)"; rc=1; }
  done
}
report() { run $PY -B $CD/g10_report.py --out "$OUT" --price-root "$PRICE_ROOT" ${1:+--final} || { echo "== report: check failures (see md/G10_FULLRUN.md)"; rc=1; }; }

stage "1. import: reference records (27818706), stored ARK3 runs (27728303), the night's window-2000 ARK3 runs (27859760)"
run $G10 import --out "$OUT" --prev-out "$PREVOUT" --old-out "$OLDOUT" --bn-out "$BNOUT" || { echo "== import refused / failed: STOP"; exit 5; }
stage "2. identity (GATE): one rung per case of arm (b), g10 minus switch 7 and minus the e_ref bug fix, vs job 27818706's arm 4"
for x in $G10_ID; do
  c=${x%%:*}; n=${x##*:}
  run $G10 identity --out "$OUT" --prev-out "$PREVOUT" --work "$WORK" --case "$c" --N "$n" --net "$NETB" --expect-sha "$NETSHAB"; r=$?
  if [ "$r" != 0 ]; then
    echo "== identity $c N $n: rc $r (3 = MISMATCH): the tree is NOT proven -> STOP (no g10 run)"
    [ -n "$DRY" ] || echo "identity $c N $n rc $r at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_IDENTITY.txt"
    report
    exit 7
  fi
done
stage "3. the 4 arms, g10, window 2000: (b) retrained 14ac168d, (a) current 66884ca4, (c) piece-data 97f70692, (d) plain"
netarm "$NETB" "$NETSHAB"
netarm "$NETA" "$NETSHAA"
netarm "$NETP" "$NETSHAP"
for c in $CASES; do
  run $HFA arms --out "$OUT" --work "$WORK" --case "$c" --arm g10_plain --rungs "$(rungs $c)" --window-h 2000 || { echo "== g10_plain $c: an item failed / broke (recorded)"; rc=1; }
done
stage "4. ARK3 exact searches, cold (as stored): rel l2, scheme norm"
ark3 rel_l2 cold
ark3 scheme cold
report
stage "5. ARK3 exact searches, warm-started stage solves: rel l2, scheme norm"
ark3 rel_l2 warm
ark3 scheme warm
stage "6. report (final: every slot must have been searched)"
report final
echo "== g10 stages rc=$rc  $(date)"
return 0 2>/dev/null || exit $rc
