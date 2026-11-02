#!/bin/bash
# n2rt_stages.sh -- the ONE job of the 3-D NN2 retrain (spec experiments/S5_3d/spec/NN2_RETRAIN_3D_spec.md v1; 2 Nov: the
# halves strategy), sourced by ../n2rt.slurm after its sha gates (PY, D, MAIN, OUT, WARM, WARMSHA, OLDROOT, NEWROOT, MODELS,
# C3DOUT, HQ, PARTC, ARMS, LOOPDATA, COSTRAMP set there).  No python heredocs (L017).  Every stage resumes (a drawn run, a
# complete model, a written validation, a measured item, a done record are skipped); a stage marker status/<stage>.ok is
# written when a stage is complete.
#   1 data      new records: plain g7 Picard out of the loop (trainx, valx: the 15 runs of job 27590366 are ON DISK and are
#               skipped, then re-checked with the 2 Nov small-sample rule) then Picard + 66884ca4 in the loop (trainx_loop,
#               valx_loop; N2RT_LOOP_DATA=off skips them); each split checked (STOP on a problem)
#   1p pieces   PREPARED, OFF by default (N2RT_PIECE_DATA=on): the halves pieces dt/2, dt/4 as records (trainp, valp, +
#               _loop), new marches -- see `n2rt piece-plan`
#   2 counts    records per (split, case, dt, pass band, in / out of loop)
#   3 train     ONE process: the pool loaded once; arm A, its validation, the pre-registered gate; then B (and C if in ARMS)
#               only if the gate passes; P (if in ARMS: A + pieces); step-0 equality asserted before every arm's training
#   4 cost      HALVES strategy (Sanaa 2 Nov): the 8 high-q cells, job 27483236's recorded march and steps, each trained
#               arm with its net in the attempt AND in every piece (halves, a rejected piece halved again), plus the
#               Anderson twin; the reference arms are part C's items (job 27632634, read only, not re-run)
#               [N2RT_COST_RAMP=on: also the 1 Nov ramp light arms (c3d measure), off by default]
#   5 report    halves tables (part C's metrics) + the pre-registered acceptance vs plain_halves AND nn2_halves_subnet
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
N2="$PY -B -m ml3d.g7.n2rt"
C3D="$PY -B $D/experiments/S5_3d/cost_like_1d/code/c3d.py"
NH="$PY -B $D/experiments/S5_3d/nn2_retrain_3d/code/n2rt_halves.py"
CAMP=cost_breakeven_3d_like_1d
ST=$OUT/status
[ -n "$DRY" ] || mkdir -p "$ST" "$OUT/json" "$OUT/log"
stage() { echo "== STAGE $1  $(date)"; }
okm() { [ -n "$DRY" ] || echo "{\"stage\": \"$1\", \"job\": \"${SLURM_JOB_ID:-none}\", \"time\": \"$(date)\"}" > "$ST/$1.ok"; }
have() { [ -f "$ST/$1.ok" ]; }
rc=0
gen_split() {                                            # one split: every case (a drawn run is skipped), then its check
  local sp=$1 W="" c
  case "$sp" in *_loop) W="--warm $WARM" ;; esac
  for c in $($N2 cases --split $sp); do
    if $N2 done --split $sp --case $c --root "$NEWROOT"; then
      echo "== data SKIP $sp $c (every rung drawn, on disk)"
    else
      run $N2 generate --split $sp --case $c --root "$NEWROOT" $W || { echo "== STOP generate $sp $c FAILED"; exit 5; }
    fi
  done
  run $N2 check --split $sp --root "$NEWROOT" --report "$OUT/json/check_$sp.json" || { echo "== STOP check $sp FAILED"; exit 6; }
}
# ---- 1 data
stage data
DM=data
[ "$LOOPDATA" = on ] || DM=data_noloop
if have $DM; then echo "== data: done (marker $DM)"; else
  SPL="trainx valx"
  if [ "$LOOPDATA" = on ]; then SPL="$SPL trainx_loop valx_loop"
  else echo "== data: in-loop splits OFF (N2RT_LOOP_DATA=off): out-of-loop records only"; fi
  for sp in $SPL; do gen_split $sp; done
  okm $DM
fi
# ---- 1p pieces (prepared, off by default)
stage pieces
if $N2 piece-on; then
  if have data_pieces; then echo "== pieces: done (marker)"; else
    for sp in trainp valp trainp_loop valp_loop; do gen_split $sp; done
    okm data_pieces
  fi
else
  echo "== pieces: OFF (N2RT_PIECE_DATA=off; Sanaa decides): $($N2 plan | grep '^piece data')"
fi
# ---- 2 counts
stage counts
CM=counts_$DM
have $CM || { run $N2 counts --root "$NEWROOT" --out "$OUT/json/data_counts.json" && okm $CM; } || rc=1
# ---- 3 train (A, gate, B [, C] [, P])
stage train
TM="train_$(echo $ARMS | tr , _)_$DM"                   # keyed on the arms and the data set (review 11)
if have $TM; then echo "== train ($ARMS): done (marker)"; else
  run $N2 train --arms "$ARMS" --old "$OLDROOT" --root "$NEWROOT" --models "$MODELS" --warm "$WARM" --out "$OUT/train" \
    || { echo "== STOP train FAILED"; exit 7; }
  okm $TM
fi
# ---- 4 cost: the HALVES strategy (the retrained arms + Anderson; part C's reference arms reused)
stage cost
CELLS=$($C3D cells --set highq)
[ -n "$CELLS" ] || { echo "== STOP: the high-q cell list is empty"; exit 5; }
echo "== high-q cells (pre-registered, c3d.HQ_CELLS): $(echo $CELLS)"
HARMS=$($NH arms --models "$MODELS")
[ -n "$DRY" ] && HARMS="$HARMS (dry run: the arms trained by this job are added at run time)"
echo "== halves arms to cost: $HARMS (each: its net in the attempt and in every piece; anderson = the non-ML twin)"
echo "== reused from part C (job 27632634, read only, not re-run): plain_ramp plain_halves nn2_ramp nn2_halves_subnet ($PARTC)"
HOUT=$OUT/cost_halves
for c in $CELLS; do
  run $NH measure --out "$HOUT" --old "$HQ" --cell "$c" --net "$WARM" --expect-sha "$WARMSHA" --models "$MODELS" \
    || { echo "== halves $c FAILED (see its march record)"; rc=1; }
done
if [ "$COSTRAMP" = on ]; then                            # the 1 Nov ramp light arms (off by default, 2 Nov)
  if [ -z "$DRY" ]; then
    mkdir -p "$C3DOUT/json/$CAMP" "$C3DOUT/prices/$CAMP"
    for sub in select picard_loop1 picard_net; do
      [ -d "$C3DOUT/json/$CAMP/$sub" ] || cp -rp "$HQ/json/$CAMP/$sub" "$C3DOUT/json/$CAMP/$sub" || { echo "== STOP copy $sub"; exit 4; }
    done
  fi
  NETS=""
  for a in A B C P; do
    n=$($N2 armname --arm $a)
    [ -f "$MODELS/$n/manifest.json" ] && NETS="$NETS $MODELS/$n"
  done
  for c in KHr_64 TGVL_64; do
    SEED="$HQ/prices/$CAMP/$c/N64/csv/prices3d_${c}_N64_gpu_NVIDIA_L40S.csv"
    run $C3D prices --out "$C3DOUT" --cell "hq:$c:20" --nets $NETS --seed-table "$SEED" || { echo "== prices $c FAILED"; rc=1; }
  done
  for a in A anderson B C; do
    if [ "$a" = anderson ]; then arm=picard_anderson; net=none; sha=""; else
      arm=picard_rt$a; net=$MODELS/$($N2 armname --arm $a)
      [ -f "$net/manifest.json" ] || { echo "== cost ramp: arm $a not trained: skipped"; continue; }
      if [ -n "$DRY" ]; then s_=dry; else
        s_=$($N2 armsha --arm $a --models "$MODELS") || { echo "== STOP arm $a manifest / weights mismatch"; exit 4; }
      fi
      sha="--expect-sha $s_"
    fi
    for c in $CELLS; do
      run $C3D measure --out "$C3DOUT" --cell "$c" --arm $arm --net "$net" $sha --all-steps --light || { echo "== measure $c $arm FAILED"; rc=1; }
    done
  done
else
  echo "== cost ramp (1 Nov light arms): OFF (N2RT_COST_RAMP=off)"
fi
# ---- 5 report
stage report
run $NH report --out "$HOUT" --partc "$PARTC" --old "$HQ" || rc=1
if [ "$COSTRAMP" = on ]; then
  run $C3D report --out "$C3DOUT" || rc=1
  run $N2 accept --c3d-out "$C3DOUT" --out "$OUT/json/acceptance.json" || rc=1
fi
echo "== n2rt stages rc=$rc  $(date)"
