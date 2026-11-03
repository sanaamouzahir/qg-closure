#!/bin/bash
# n2p_stages.sh -- the ONE job of NN2 piece data + arm P (spec experiments/S5_3d/spec/NN2_PIECE_DATA_ARMP_spec.md v1),
# sourced by ../n2p.slurm after its gates (PY, D, MAIN, OUT, WARM, WARMSHA, OLDROOT, RTROOT, RTOUT, RTHOUT, NEWROOT,
# MODELS, HQ, PARTC set there).  No python heredocs (L017).  Every stage resumes (a drawn run, a complete model, a written
# validation, a measured item are skipped); a stage marker status/<stage>.ok is written when a stage is complete.
#   1 data     in the loop (66884ca4 in the attempt and in every piece, halves): trainph_loop, valph_loop (piece records,
#              polish / failed-piece Newton targets, the audit roots on the held-out runs), covx_loop (coverage: three-step
#              + piece records); each split checked (STOP on a problem)
#   2 audit    the pre-registered polish audit (r <= 0.02 on >= 90 %): FAIL = arms P and BP not trained (reported)
#   3 counts   records per (split, case, rung, dt, kind, pass band, piece size, target)
#   4 train    ONE process: arm A's pool (27703749, read only) + this job's records; P [, B, BP if 27703749 skipped B]
#   5 cost     the halves costing of this job's arms on the 8 high-q cells (n2rt_halves measure, 27703749's procedure)
#   6 report   halves tables + the pre-registered accept rule; arm A and Anderson read from 27703749's costing (read
#              only), the reference arms from part C (27632634, read only)
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
NP="$PY -B -m ml3d.g7.n2p"
NH="$PY -B $D/experiments/S5_3d/nn2_retrain_3d/code/n2rt_halves.py"
C3D="$PY -B $D/experiments/S5_3d/cost_like_1d/code/c3d.py"
ST=$OUT/status
[ -n "$DRY" ] || mkdir -p "$ST" "$OUT/json" "$OUT/log" "$OUT/json/provenance"
stage() { echo "== STAGE $1  $(date)"; }
okm() { [ -n "$DRY" ] || echo "{\"stage\": \"$1\", \"job\": \"${SLURM_JOB_ID:-none}\", \"time\": \"$(date)\"}" > "$ST/$1.ok"; }
have() { [ -f "$ST/$1.ok" ]; }
rc=0
gen_split() {                                            # one split: every case (a drawn run is skipped), then its check
  local sp=$1 c
  for c in $($NP cases --split $sp); do
    if $NP done --split $sp --case $c --root "$NEWROOT"; then
      echo "== data SKIP $sp $c (every rung drawn, on disk)"
    else
      run $NP generate --split $sp --case $c --root "$NEWROOT" --warm "$WARM" --stage "generate_${sp}_$c" \
        || { echo "== STOP generate $sp $c FAILED"; exit 5; }
    fi
  done
  run $NP check --split $sp --root "$NEWROOT" --report "$OUT/json/check_$sp.json" --stage "check_$sp" \
    || { echo "== STOP check $sp FAILED"; exit 6; }
}
# ---- 1 data
stage data
if have data; then echo "== data: done (marker)"; else
  for sp in trainph_loop valph_loop covx_loop; do gen_split $sp; done
  okm data
fi
# ---- 2 audit (pre-registered; a FAIL stops arms P / BP only, never the job)
stage audit
run $NP audit --root "$NEWROOT" --out "$OUT/json/audit.json" --stage audit
arc=$?
if [ -n "$DRY" ]; then echo "== audit: (dry run)"; elif [ $arc -eq 0 ]; then echo "== audit PASS"; elif [ $arc -eq 3 ]; then
  echo "== audit STOP: arms P and BP are not trained (spec 1: STOP arm P, report)"; else echo "== STOP audit FAILED (rc $arc)"; exit 6; fi
# ---- 3 counts
stage counts
have counts || { run $NP counts --root "$NEWROOT" --out "$OUT/json/data_counts.json" --stage counts && okm counts; } || rc=1
# ---- 4 train
stage train
if [ -n "$DRY" ]; then ARMS="(decided at run time from 27703749's gate and the audit)"; else
  ARMS=$($NP arms --rt-out "$RTOUT" --audit "$OUT/json/audit.json") || { echo "== STOP arms"; exit 7; }
fi
echo "== arms to train: ${ARMS:-none}"
TM="train_$(echo ${ARMS:-none} | tr , _)"
if [ -z "$DRY" ] && [ -z "$ARMS" ]; then echo "== train: no arm (see the notes above)"; elif have "$TM"; then
  echo "== train ($ARMS): done (marker)"; else
  run $NP train --arms "$ARMS" --old "$OLDROOT" --rt-root "$RTROOT" --rt-out "$RTOUT" --root "$NEWROOT" \
    --models "$MODELS" --warm "$WARM" --out "$OUT/train" --audit "$OUT/json/audit.json" --stage train \
    || { echo "== STOP train FAILED"; exit 7; }
  okm "$TM"
fi
# ---- 5 cost (this job's arms; 27703749's procedure: the recorded march of 27483236, the net in the attempt + every piece)
stage cost
CELLS=$($C3D cells --set highq)
[ -n "$CELLS" ] || { echo "== STOP: the high-q cell list is empty"; exit 5; }
HOUT=$OUT/cost_halves
if [ -n "$DRY" ]; then CA="(this job's trained arms, at run time)"; else CA=$($NP costarms --models "$MODELS"); fi
echo "== halves arms to cost: ${CA:-none}; high-q cells: $(echo $CELLS)"
if [ -n "$CA" ]; then
  for c in $CELLS; do
    run $NH measure --out "$HOUT" --old "$HQ" --cell "$c" --net "$WARM" --expect-sha "$WARMSHA" --models "$MODELS" \
      --arms "$CA" || { echo "== halves $c FAILED (see its march record)"; rc=1; }
  done
fi
# ---- 6 report (arm A, Anderson [and B if 27703749 trained it] reused from 27703749's costing, read only)
stage report
RA=rtA_halves_subnet,anderson_halves
[ -d "$RTHOUT/json/ark3_comparator_3d/halves/rtB_halves_subnet/items" ] && RA=$RA,rtB_halves_subnet
case ",${CA}," in *,rtB_halves_subnet,*) RA=rtA_halves_subnet,anderson_halves ;; esac
echo "== reused from 27703749 (read only): $RA ($RTHOUT)"
run $NH report --out "$HOUT" --partc "$PARTC" --old "$HQ" --reuse "$RTHOUT" --reuse-arms "$RA" || rc=1
echo "== n2p stages rc=$rc  $(date)"
