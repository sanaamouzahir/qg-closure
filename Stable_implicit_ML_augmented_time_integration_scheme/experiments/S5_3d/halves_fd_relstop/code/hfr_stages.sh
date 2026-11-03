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
