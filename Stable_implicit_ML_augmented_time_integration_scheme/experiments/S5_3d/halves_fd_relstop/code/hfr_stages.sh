#!/bin/bash
# hfr_stages.sh -- the ONE job of the FD J.f + relative piece stop + quintic predictor full runs (spec
# experiments/S5_3d/spec/HALVES_FD_RELSTOP_spec.md v1), sourced by hfr.slurm after its sha gates (PY, D, OUT, WORK, OLDOUT,
# OLDF, NET, NETSHA, NET0, NETSHA0, ARMS set there).  No python heredocs (L017).  Every stage its own interpreter; every
# finished row / record is skipped on requeue.  ORDER: reuse (27728303's stored rows) -> identity (one rung per case of
# each reused arm; a mismatch -> that arm is rerun in full) -> new arms -> ARK3 against the stored runs only -> report.
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:?}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/halves_fd_relstop/code
HFR="$PY -B $CD/hfr.py"
HFA="$PY -B $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py"
export C3D_ARK3_RULED=1
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
CASES="KHr_64 TGVL_64"
if [ "${HFR_MODE:-}" = floorfix ]; then
  # ---------------------------------------------------------------- HALVES_FLOORFIX (hff.slurm, 3 Nov): the floor-fix
  # job.  Arms (hfa.FF_OPTS, every one = arm 4's settings with net 14ac168d + ONE declared change over the previous):
  # ff_B bug fix, ff_C + tight stops, ff_A1 + exact numerics, ff_A2 + theta 0.001, ff_A3 + exact-history start, ff_D the
  # order-4 member alone.  Order: identity (defaults bit-identical) -> C (falsification) -> A1/A2/A3 + D + B at window 400
  # -> A1 + B at window 2000 -> report.  A broken / stalled rung is recorded and the ladder goes on (continue_on_break).
  stage "refcopy: job 27818706's reference records (byte-identical)"
  run $HFR refcopy --prev-out "$PREVOUT" --out "$OUT" || { echo "== refcopy refused / failed: STOP"; exit 5; }
  stage "idprev: one arm-4 rung per case rerun with this tree (every new option at its default) vs job 27818706"
  for x in $FF_IDPREV; do
    c=${x%%:*}; n=${x##*:}
    run $HFR idprev --prev-out "$PREVOUT" --out "$OUT" --work "$WORK" --case "$c" --N "$n" --net "$NETA" --expect-sha "$NETSHAA"; r=$?
    [ "$r" = 0 ] || { echo "== idprev $c N $n: rc $r (3 = MISMATCH: the defaults are NOT bit-identical; recorded, the job goes on)"; rc=1; }
  done
  ffarm() {   # ffarm <arm> <window> <KH rungs> <TGV rungs>
    local arm=$1 w=$2 c rr
    for c in $CASES; do
      if [ "$c" = KHr_64 ]; then rr=$3; else rr=$4; fi
      [ -n "$rr" ] || continue
      run $HFA arms --out "$OUT" --work "$WORK" --case "$c" --arm "$arm" --net "$NETA" --expect-sha "$NETSHAA" --rungs "$rr" --window-h "$w" || { echo "== $arm $c window $w: an item failed / broke (recorded)"; rc=1; }
    done
  }
  stage "C: falsification, arm 4 + bug fix + tight stops only (same dt, same pieces)"
  ffarm ff_C 2000 "$FF_C_KH" "$FF_C_TGV"
  stage "A1 / A2 / A3: order demonstration at window 400 (job 27564772's window)"
  for arm in ff_A1 ff_A2 ff_A3; do ffarm $arm 400 "$FF_A400" "$FF_A400"; done
  stage "D: the order-4 member alone, piece size h = dt, window 400"
  ffarm ff_D 400 "$FF_D400" "$FF_D400"
  stage "B: production + bug fix at window 400"
  ffarm ff_B 400 "$FF_A400" "$FF_A400"
  stage "A1 and B at window 2000 (the larger rungs)"
  ffarm ff_A1 2000 "$FF_A2000_KH" "$FF_A2000_TGV"
  ffarm ff_B 2000 "$FF_B2000_KH" "$FF_B2000_TGV"
  stage "floor-fix report"
  run $HFR ffreport --out "$OUT" || rc=1
  echo "== hfr floorfix stages rc=$rc  $(date)"
  return 0 2>/dev/null || exit $rc
fi
$HFR plan
stage "reuse: job 27728303's stored rows (references, both arms, matches, every ARK3 run), byte-identical copies"
run $HFR reuse --old-out "$OLDOUT" --out "$OUT" || { echo "== reuse refused / failed: STOP"; exit 5; }
stage "identity: one rung per case of each reused arm, rerun with this tree"
RERUN=""
for c in $CASES; do
  for arm in nn2_halves plain_halves; do
    if [ "$arm" = "nn2_halves" ]; then
      run $HFR identity --out "$OUT" --work "$WORK" --case "$c" --arm "$arm" --net "$NET0" --expect-sha "$NETSHA0"; r=$?
      aid=nn2_halves__w${NETSHA0:0:8}
    else
      run $HFR identity --out "$OUT" --work "$WORK" --case "$c" --arm "$arm"; r=$?
      aid=plain_halves
    fi
    if [ "$r" = 3 ]; then
      echo "== identity $c $arm: MISMATCH -> the stored rows are set aside and the arm is rerun in full"
      run $HFR unreuse --out "$OUT" --case "$c" --arm-id "$aid" || rc=1
      RERUN="$RERUN $c:$arm"
    elif [ "$r" != 0 ]; then
      echo "== identity $c $arm: failed (rc $r)"; rc=1
    fi
  done
done
for x in $RERUN; do
  c=${x%%:*}; arm=${x##*:}
  stage "rerun $arm on $c (identity mismatch)"
  if [ "$arm" = "nn2_halves" ]; then
    run $HFA arms --out "$OUT" --work "$WORK" --case "$c" --arm "$arm" --net "$NET0" --expect-sha "$NETSHA0" || rc=1
  else
    run $HFA arms --out "$OUT" --work "$WORK" --case "$c" --arm "$arm" || rc=1
  fi
done
# arm 3 = all changes with the ruled net (NET0), arm 4 = all changes with the retrained arm-A net (NETA); the
# single-change ablation arms exist as options (hfa.ARMS) but are NOT scheduled (Sanaa 3 Nov)
stage "new arms: $ARMS with the ruled net ($NETSHA0) and the retrained arm-A net ($NETSHAA)"
for c in $CASES; do
  for arm in ${ARMS//,/ }; do
    for nn in "$NET0|$NETSHA0" "$NETA|$NETSHAA"; do
      run $HFA arms --out "$OUT" --work "$WORK" --case "$c" --arm "$arm" --net "${nn%%|*}" --expect-sha "${nn##*|}" || { echo "== arms $c $arm ${nn##*|}: an item failed or refused"; rc=1; }
    done
  done
done
stage "ARK3: the stored 27728303 runs only (no ARK3 run is started)"
for c in $CASES; do
  run $HFR ark3stored --out "$OUT" --case "$c" || { echo "== ark3stored $c: failed / refused"; rc=1; }
done
stage report
run $PY -B $CD/hfr_report.py --out "$OUT" --price-root "$OLDF/prices/cost_breakeven_3d_like_1d" --old-fullt "$OLDF" || { echo "== report: check failures or unpriced rows (see md/HFR_RESULTS.md)"; rc=1; }
echo "== hfr stages rc=$rc  $(date)"
