#!/bin/bash
# fs_stages.sh -- the ONE job of the faster-scheme campaign's first round (spec experiments/S5_3d/spec/
# FASTER_SCHEME_CAMPAIGN_spec.md v1; PLAN.md / LOG.md in ../), sourced by fs.slurm after its sha gates (PY, D, OUT, WORK,
# G10OUT, OLDF, NETB + NETSHAB, the rungs set there).  No python heredocs (L017).  Every stage its own interpreter; every
# finished row / record / match is skipped on requeue (hfa.py and fs.py resume).  A broken / stalled rung is recorded and
# the ladder goes on (continue_on_break).  ORDER: import -> identity GATE (the audit arm and g10 + net at KH N 65 / TGV
# N 50 vs job 27911326, bit for bit) -> lever-2 probes -> the audit arm on every rung -> lever-3 arms plain -> ARK3 cold +
# report -> lever-3 arms net -> lever-4 arms plain -> ARK3 cold + warm, both norms -> final report.
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:?}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/faster_scheme/code
FS="$PY -B $CD/fs.py"
HFA="$PY -B $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py"
PRICE_ROOT=$OLDF/prices/cost_breakeven_3d_like_1d
export C3D_ARK3_RULED=1
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
CASES="KHr_64 TGVL_64"
rungs() { if [ "$1" = KHr_64 ]; then echo "$FS_KH"; else echo "$FS_TGV"; fi; }
plainarm() {   # plainarm <arm>: both cases, window 2000
  local c
  for c in $CASES; do
    run $FS arms --out "$OUT" --work "$WORK" --case "$c" --arm "$1" --rungs "$(rungs $c)" --window-h 2000 || { echo "== $1 $c: an item failed / broke (recorded)"; rc=1; }
  done
}
netarm() {     # netarm <arm>: net 14ac168d, both cases, window 2000
  local c
  for c in $CASES; do
    run $FS arms --out "$OUT" --work "$WORK" --case "$c" --arm "$1" --net "$NETB" --expect-sha "$NETSHAB" --rungs "$(rungs $c)" --window-h 2000 || { echo "== $1 $c: an item failed / broke (recorded)"; rc=1; }
  done
}
ark3() {  # ark3 <norm> <variant>: only this job's arm rows (the controls' matches are imported)
  local c
  for c in $CASES; do
    run $HFA ark3 --out "$OUT" --work "$WORK" --case "$c" --allow-ark3 --window-h 2000 --norm "$1" --ark3-variant "$2" --arm-prefix fs_ || { echo "== ARK3 $c $1 $2: stopped / failed (recorded)"; rc=1; }
  done
}
report() { run $PY -B $CD/fs_report.py --out "$OUT" --price-root "$PRICE_ROOT" ${1:+--final} || { echo "== report: check failures (see md/FASTER_SCHEME.md)"; rc=1; }; }

stage "1. import: job 27911326's reference records, ARK3 runs (cold + warm), g10 plain + g10 net 14ac168d rows and matches"
run $FS import --out "$OUT" --g10-out "$G10OUT" || { echo "== import refused / failed: STOP"; exit 5; }
stage "2. identity (GATE): the audit arm and g10 + net 14ac168d at KH N 65 / TGV N 50 vs job 27911326, bit for bit"
for x in $FS_ID; do
  c=${x%%:*}; n=${x##*:}
  for spec in "fs_audit_plain" "g10_net"; do
    if [ "$spec" = g10_net ]; then
      run $FS identity --out "$OUT" --work "$WORK" --case "$c" --N "$n" --arm g10_net --net "$NETB" --expect-sha "$NETSHAB"; r=$?
    else
      run $FS identity --out "$OUT" --work "$WORK" --case "$c" --N "$n" --arm "$spec"; r=$?
    fi
    if [ "$r" != 0 ]; then
      echo "== identity $spec $c N $n: rc $r (3 = MISMATCH): the tree is NOT proven -> STOP (no arm run)"
      [ -n "$DRY" ] || echo "identity $spec $c N $n rc $r at $(date) (job ${SLURM_JOB_ID:-none})" > "$OUT/STOPPED_IDENTITY.txt"
      report
      exit 7
    fi
  done
done
stage "3. lever-2 probes: one-step order audit from exact states, smoothness of f along the reference, kink census"
for c in $CASES; do
  run $FS probes --out "$OUT" --work "$WORK" --case "$c" || { echo "== probes $c: failed (recorded)"; rc=1; }
done
stage "4. the audit arm (g10 plain + the true-local-error audit) on every rung; each row also an identity check"
plainarm fs_audit_plain
stage "5. lever-3 arms, plain Picard: retry from the largest rate, pieces sized from the rate, both (declared, audit on)"
plainarm fs_rq_plain
plainarm fs_rs_plain
plainarm fs_rqrs_plain
stage "6. ARK3 cold (rel l2, scheme) for the rows so far + report"
ark3 rel_l2 cold
ark3 scheme cold
report
stage "7. lever-3 arms, net 14ac168d"
netarm fs_rq_net
netarm fs_rs_net
netarm fs_rqrs_net
stage "8. lever-4 arms, plain Picard: looser solves (eta 0.3), looser piece stop (theta 0.3)"
plainarm fs_eta_plain
plainarm fs_pth_plain
stage "9. ARK3 exact searches: cold rel l2 / scheme, warm rel l2 / scheme"
ark3 rel_l2 cold
ark3 scheme cold
ark3 rel_l2 warm
ark3 scheme warm
stage "10. report (final: every slot must have been searched)"
report final
echo "== fs stages rc=$rc  $(date)"
return 0 2>/dev/null || exit $rc
