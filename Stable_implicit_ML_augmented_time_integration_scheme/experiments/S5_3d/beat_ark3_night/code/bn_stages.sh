#!/bin/bash
# bn_stages.sh -- the ONE job of the night campaign (spec experiments/S5_3d/spec/BEAT_ARK3_NIGHT_20261104_spec.md v1,
# plan ../PLAN.md), sourced by bn.slurm after its sha gates (PY, D, OUT, WORK, PREVOUT, OLDOUT, HFFOUT, OLDF, NETA, NETSHAA
# set there).  No python heredocs (L017).  Every stage its own interpreter; every finished row / record / match is skipped
# on requeue (hfa.py, bn.py, bn_probe.py all resume).  A broken / stalled rung is recorded and the ladder goes on.
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:?}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/beat_ark3_night/code
BN="$PY -B $CD/bn.py"
HFA="$PY -B $D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py"
PRICE_ROOT=$OLDF/prices/cost_breakeven_3d_like_1d
export C3D_ARK3_RULED=1
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
CASES="KHr_64 TGVL_64"
PROBE=$OUT/json/halves_fullT_vs_ark3_3d/pair_probe.json
gate_pass() { [ -f "$PROBE" ] && grep -q '"gate": "PASS"' "$PROBE"; }
arm() {   # arm <arm> <window> <KH rungs> <TGV rungs> [net]
  local a=$1 w=$2 c rr nn=${5:-net}
  for c in $CASES; do
    if [ "$c" = KHr_64 ]; then rr=$3; else rr=$4; fi
    [ -n "$rr" ] || continue
    if [ "$nn" = net ]; then
      run $HFA arms --out "$OUT" --work "$WORK" --case "$c" --arm "$a" --net "$NETA" --expect-sha "$NETSHAA" --rungs "$rr" --window-h "$w" || { echo "== $a $c window $w: an item failed / broke (recorded)"; rc=1; }
    else
      run $HFA arms --out "$OUT" --work "$WORK" --case "$c" --arm "$a" --rungs "$rr" --window-h "$w" || { echo "== $a $c window $w: an item failed / broke (recorded)"; rc=1; }
    fi
  done
}
ark3() {  # ark3 <window> <norm> <variant> <arm prefixes>
  local c
  for c in $CASES; do
    run $HFA ark3 --out "$OUT" --work "$WORK" --case "$c" --allow-ark3 --window-h "$1" --norm "$2" --ark3-variant "$3" --arm-prefix "$4" || { echo "== ARK3 $c window $1 $2 $3: stopped / failed (recorded)"; rc=1; }
  done
}
report() { run $PY -B $CD/bn_report.py --out "$OUT" --price-root "$PRICE_ROOT" || { echo "== report: check failures (see md/BEAT_ARK3_NIGHT.md)"; rc=1; }; }

stage "0. timing + correctness probe of the fused real + complex solve (the gate of arm bn_pair)"
run $PY -B $CD/bn_probe.py --out "$OUT" || { echo "== probe failed (recorded as FAIL; bn_pair is not run)"; rc=1; }
stage "1. import: reference records (27818706), stored ARK3 runs (27728303), the ff_A1 / ff_A2 / ff_B rows (27843588)"
run $BN import --out "$OUT" --prev-out "$PREVOUT" --old-out "$OLDOUT" --hff-out "$HFFOUT" || { echo "== import refused / failed: STOP"; exit 5; }
stage "2. LEADING: lever 5 (order) diagnostics, window 400, one change each (supervisor 4 Nov: (a) W-form / L at the root, (b)+(c) stiffness of the weights via L = 0, (d) smoothness = the probe record)"
arm dg_A2 400 "$DG_R400" "$DG_R400"
arm dg_plain 400 "$DG_R400B" "$DG_R400B" nonet
for a in dg_L0 dg_L0D; do arm $a 400 "$DG_L0" "$DG_L0" nonet; done
for a in dg_D dg_Dev; do arm $a 400 "$DG_D400" "$DG_D400"; done
for a in dg_Lfrz dg_rat; do arm $a 400 "$DG_R400B" "$DG_R400B"; done
stage "3. window 400: the control and the single-change levers (N $BN_R400)"
for a in bn_B bn_est bn_tol; do arm $a 400 "$BN_R400" "$BN_R400"; done
if gate_pass; then arm bn_pair 400 "$BN_R400" "$BN_R400"; else echo "== bn_pair NOT run: the probe gate did not pass (pair_probe.json)"; fi
stage "4. the pre-registered pick -> bn_win; the declared bundle bn_all (window 400)"
run $BN pick --out "$OUT" --price-root "$PRICE_ROOT" || { echo "== pick failed: bn_win not run"; rc=1; }
[ -n "$DRY" ] || [ -f "$OUT/json/halves_fullT_vs_ark3_3d/bn_win_opts.json" ] && arm bn_win 400 "$BN_R400" "$BN_R400"
if gate_pass; then arm bn_all 400 "$BN_R400" "$BN_R400"; else arm bn_all_np 400 "$BN_R400" "$BN_R400"; fi
stage "5. ARK3 exact pairs, window 400 (cold rel l2: every bn / imported arm; cold scheme norm: bn; warm rel l2: bn_win)"
ark3 400 rel_l2 cold "bn_,ff_A1,ff_A2,ff_B"
ark3 400 scheme cold "bn_"
ark3 400 rel_l2 warm "bn_win"
report
stage "6. window 2000: control + winners at low error (N $BN_R2000); Anderson (lever 2) at large dt (N $AA_R2000)"
arm bn_B 2000 "$BN_R2000" "$BN_R2000"
[ -n "$DRY" ] || [ -f "$OUT/json/halves_fullT_vs_ark3_3d/bn_win_opts.json" ] && arm bn_win 2000 "$BN_R2000" "$BN_R2000"
arm aa_ctl 2000 "$AA_R2000" "$AA_R2000" nonet
arm aa 2000 "$AA_R2000" "$AA_R2000" nonet
stage "7. import again (rows job 27843588 finished since stage 1)"
run $BN import --out "$OUT" --prev-out "$PREVOUT" --old-out "$OLDOUT" --hff-out "$HFFOUT" || rc=1
stage "8. ARK3 exact pairs, window 2000 (cold rel l2: bn, aa, imported; cold scheme norm: bn_win, aa)"
ark3 2000 rel_l2 cold "bn_,aa,ff_A1,ff_A2,ff_B"
ark3 2000 scheme cold "bn_win,aa"
stage "9. report"
report
echo "== bn stages rc=$rc  $(date)"
return 0 2>/dev/null || exit $rc
