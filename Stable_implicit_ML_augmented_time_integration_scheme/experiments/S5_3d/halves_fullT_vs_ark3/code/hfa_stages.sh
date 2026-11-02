#!/bin/bash
# hfa_stages.sh -- the ONE job of the halves vs ARK3 full runs (spec experiments/S5_3d/spec/HALVES_FULLT_VS_ARK3_spec.md
# v1.4), sourced by hfa.slurm after its sha gates (PY, D, OUT, WORK, OLDF, NET, NETSHA, ARMS set there).  No python
# heredocs (L017).  Every stage is its own interpreter (one case per process, nnj rule); every finished row / record is
# skipped on requeue.  ORDER: references -> arms (per case: each arm's ladder in order, stop at its first break) -> ARK3
# (equal dt + the exact integer search) -> report.
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/halves_fullT_vs_ark3/code
HFA="$PY -B $CD/hfa.py"
export C3D_ARK3_RULED=1
[ -n "$DRY" ] || mkdir -p "$OUT/log" "$WORK"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
CASES=$($HFA cases)
[ -n "$CASES" ] || { echo "== STOP: empty case list"; exit 5; }
$HFA plan
stage "references: extend the stored RK3 h/4 references to the window (bit-exact check of the last stored state first)"
for c in $CASES; do
  run $HFA ref --out "$OUT" --work "$WORK" --case "$c" || { echo "== ref $c: failed / refused"; rc=1; }
done
stage "arms ($ARMS)"
for c in $CASES; do
  for arm in ${ARMS//,/ }; do
    if [ "$arm" = "nn2_halves" ]; then
      run $HFA arms --out "$OUT" --work "$WORK" --case "$c" --arm "$arm" --net "$NET" --expect-sha "$NETSHA" || { echo "== arms $c $arm: an item failed or refused"; rc=1; }
    else
      run $HFA arms --out "$OUT" --work "$WORK" --case "$c" --arm "$arm" || { echo "== arms $c $arm: an item failed or refused"; rc=1; }
    fi
  done
done
stage "ARK3: equal dt + exact equal error (integer search)"
for c in $CASES; do
  run $HFA ark3 --out "$OUT" --work "$WORK" --case "$c" --allow-ark3 || { echo "== ark3 $c: failed or refused"; rc=1; }
done
stage report
run $PY -B $CD/hfa_report.py --out "$OUT" --price-root "$OLDF/prices/cost_breakeven_3d_like_1d" --old-fullt "$OLDF" || { echo "== report: check failures or unpriced rows (see md/HFA_RESULTS.md)"; rc=1; }
echo "== hfa stages rc=$rc  $(date)"
