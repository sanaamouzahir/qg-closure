#!/bin/bash
# n2rt_stages.sh -- the ONE job of the 3-D NN2 retrain (spec experiments/S5_3d/spec/NN2_RETRAIN_3D_spec.md v1), sourced by
# ../n2rt.slurm after its sha gates (PY, D, MAIN, OUT, WARM, WARMSHA, OLDROOT, NEWROOT, MODELS, C3DOUT, HQ, ARMS set there).
# No python heredocs (L017).  Every stage resumes (a drawn run, a complete model, a written validation, a measured item, a
# done record are skipped); a stage marker status/<stage>.ok is written when a stage is complete.
#   1 data      new records: plain g7 Picard out of the loop (trainx, valx) then Picard + 66884ca4 in the loop (trainx_loop,
#               valx_loop); KH and TGV points at the two new CFL rungs; passes 0-20; each split checked (STOP on a problem)
#   2 counts    records per (split, case, dt, pass band, in / out of loop)
#   3 train     ONE process: the pool loaded once; arm A, its validation, the pre-registered gate; then B (and C if in ARMS)
#               only if the gate passes; step-0 equality asserted before every arm's training
#   4 cost      the 8 high-q cells (job 27483236's cells, same start states, same steps): the measured items of 27483236
#               COPIED (plain Picard, Newton, RK3, the 66884ca4 arm), the new nets' forward priced into a copy of its price
#               tables, then each trained arm and the Anderson arm measured LIGHT (own march, completed step as paid)
#   5 report    c3d report (every arm) + the pre-registered acceptance table
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
N2="$PY -B -m ml3d.g7.n2rt"
C3D="$PY -B $D/experiments/S5_3d/cost_like_1d/code/c3d.py"
CAMP=cost_breakeven_3d_like_1d
ST=$OUT/status
[ -n "$DRY" ] || mkdir -p "$ST" "$OUT/json" "$OUT/log"
stage() { echo "== STAGE $1  $(date)"; }
okm() { [ -n "$DRY" ] || echo "{\"stage\": \"$1\", \"job\": \"${SLURM_JOB_ID:-none}\", \"time\": \"$(date)\"}" > "$ST/$1.ok"; }
have() { [ -f "$ST/$1.ok" ]; }
rc=0
# ---- 1 data
stage data
if have data; then echo "== data: done (marker)"; else
  for sp in trainx valx trainx_loop valx_loop; do
    W=""
    case "$sp" in *_loop) W="--warm $WARM" ;; esac
    for c in $($N2 cases --split $sp); do
      run $N2 generate --split $sp --case $c --root "$NEWROOT" $W || { echo "== STOP generate $sp $c FAILED"; exit 5; }
    done
    run $N2 check --split $sp --root "$NEWROOT" --report "$OUT/json/check_$sp.json" || { echo "== STOP check $sp FAILED"; exit 6; }
  done
  okm data
fi
# ---- 2 counts
stage counts
have counts || { run $N2 counts --root "$NEWROOT" --out "$OUT/json/data_counts.json" && okm counts; } || rc=1
# ---- 3 train (A, gate, B [, C])
stage train
TM="train_$(echo $ARMS | tr , _)"                       # keyed on the arms (review 11): a later A,B,C still trains C
if have $TM; then echo "== train ($ARMS): done (marker)"; else
  run $N2 train --arms "$ARMS" --old "$OLDROOT" --root "$NEWROOT" --models "$MODELS" --warm "$WARM" --out "$OUT/train" \
    || { echo "== STOP train FAILED"; exit 7; }
  okm $TM
fi
# ---- 4 cost (light arms on the 8 high-q cells; the 27483236 items reused)
stage cost
CELLS=$($C3D cells --set highq)
[ -n "$CELLS" ] || { echo "== STOP: the high-q cell list is empty"; exit 5; }
echo "== high-q cells (pre-registered, c3d.HQ_CELLS): $(echo $CELLS)"
if [ -z "$DRY" ]; then
  mkdir -p "$C3DOUT/json/$CAMP" "$C3DOUT/prices/$CAMP"
  for sub in select picard_loop1 picard_net; do          # REUSE (spec item 8): copied once, never overwritten
    [ -d "$C3DOUT/json/$CAMP/$sub" ] || cp -rp "$HQ/json/$CAMP/$sub" "$C3DOUT/json/$CAMP/$sub" || { echo "== STOP copy $sub"; exit 4; }
  done
fi
NETS=""
for a in A B C; do
  n=$($N2 armname --arm $a)
  [ -f "$MODELS/$n/manifest.json" ] && NETS="$NETS $MODELS/$n"
done
echo "== trained nets to cost:${NETS:- none}"
for c in KHr_64 TGVL_64; do
  SEED="$HQ/prices/$CAMP/$c/N64/csv/prices3d_${c}_N64_gpu_NVIDIA_L40S.csv"
  [ -n "$DRY" ] || [ -f "$SEED" ] || { echo "== STOP: seed price table $SEED missing"; exit 4; }
  run $C3D prices --out "$C3DOUT" --cell "hq:$c:20" --nets $NETS --seed-table "$SEED" || { echo "== prices $c FAILED"; rc=1; }
done
for a in A anderson B C; do
  if [ "$a" = anderson ]; then arm=picard_anderson; net=none; sha=""; else
    arm=picard_rt$a; net=$MODELS/$($N2 armname --arm $a)
    [ -f "$net/manifest.json" ] || { echo "== cost: arm $a not trained (not in ARMS or stopped by the gate): skipped"; continue; }
    if [ -n "$DRY" ]; then s_=dry; else
      s_=$($N2 armsha --arm $a --models "$MODELS") || { echo "== STOP arm $a manifest / weights mismatch"; exit 4; }
    fi
    sha="--expect-sha $s_"                               # the sha the train stage recorded (review 10)
  fi
  for c in $CELLS; do
    run $C3D measure --out "$C3DOUT" --cell "$c" --arm $arm --net "$net" $sha --all-steps --light || { echo "== measure $c $arm FAILED"; rc=1; }
  done
done
# ---- 5 report
stage report
run $C3D report --out "$C3DOUT" || rc=1
run $N2 accept --c3d-out "$C3DOUT" --out "$OUT/json/acceptance.json" || rc=1
echo "== n2rt stages rc=$rc  $(date)"
