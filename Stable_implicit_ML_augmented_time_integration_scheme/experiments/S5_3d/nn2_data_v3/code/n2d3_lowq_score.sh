#!/bin/bash
# n2d3_lowq_score.sh -- STEP 6 of task (b) (n2d3_lowq_task.sh): task (a)'s scorer on the low-q records, both norms.
# Contract (a/READY.txt, a 873da6c0): $PY $HQ_CODE/hq_score_task.py --root <b>/trainer_root --steps <b>/steps --out <b>/score
#   --fits <task a out>/tables/fits.json   (the --fits FLAG is required off run_reduced: beta_f, alpha_f from the MAIN
#   train split, never refitted on b's records).  Scores ONLY after task a's <out>/rc_check.txt exists and reads 0 (its
#   finite check passed; fits.json is complete); polls 60 s up to N2D3_LOWQ_FITS_WAIT_S (3600); otherwise rc 10.
# Env: N2D3_OUT, PY, SEG, LOWQ_CHECK_RC (step 5's rc; the scorer runs only on 0), HQ_CODE, HQ_FITS, [HQ_A_OUT (default: two
#   levels above HQ_FITS)], [LOWQ_SCORE_ARGS], [N2D3_LOWQ_SCORE=skip].  Exit = rc6.  TERM: the scorer is TERMed (rc 124).
set -u
PY=${PY:?PY}; N2D3_OUT=${N2D3_OUT:?N2D3_OUT}; SEG=${SEG:-noseg}
PIDS=""
trap 'for p in $PIDS; do kill -TERM $p 2>/dev/null; done; wait; exit 124' TERM INT USR1
mkdir -p "$N2D3_OUT/log"
rc6=0
if [ "${N2D3_LOWQ_SCORE:-run}" = "skip" ]; then
  echo "== STEP 6 SCORE: SKIPPED by N2D3_LOWQ_SCORE=skip (smoke only)"
elif [ "${LOWQ_CHECK_RC:-1}" -ne 0 ]; then
  echo "== STEP 6 SCORE: not run (the checker failed rc ${LOWQ_CHECK_RC:-unset})"; rc6=${LOWQ_CHECK_RC:-1}
elif [ -f "$N2D3_OUT/score/LOWQ_SCORE_DONE" ]; then
  echo "== STEP 6 SCORE: done earlier ($N2D3_OUT/score/LOWQ_SCORE_DONE): skipped"
elif [ -z "${HQ_CODE:-}" ] || [ ! -f "${HQ_CODE:-/nonexistent}/hq_score_task.py" ] || [ -z "${HQ_FITS:-}" ]; then
  echo "== STEP 6 SCORE: NOT WIRED (HQ_CODE=${HQ_CODE:-unset}, HQ_FITS=${HQ_FITS:-unset}): rc 10"; rc6=10
else
  WAIT=${N2D3_LOWQ_FITS_WAIT_S:-3600}; t=0
  AOUT=${HQ_A_OUT:-$(dirname "$(dirname "$HQ_FITS")")}
  ARC=$AOUT/rc_check.txt
  # task a must have FINISHED its check stage with rc 0 (fits.json is written before that stage, non-atomically)
  while [ ! -s "$ARC" ] && [ $t -lt $WAIT ]; do sleep 60 & PIDS=$!; wait $PIDS; PIDS=""; t=$((t + 60)); done
  ARCV=$(tr -dc '0-9' < "$ARC" 2>/dev/null)
  if [ ! -s "$ARC" ]; then
    echo "== STEP 6 SCORE: task a's $ARC did not appear in $WAIT s: refusing to score: rc 10"; rc6=10
  elif [ "$ARCV" != "0" ]; then
    echo "== STEP 6 SCORE: task a's check rc '$ARCV' (not 0, $ARC): its fits are not used: rc 10"; rc6=10
  elif [ ! -s "$HQ_FITS" ]; then
    echo "== STEP 6 SCORE: task a's check passed but $HQ_FITS is missing: rc 10"; rc6=10
  else
    mkdir -p "$N2D3_OUT/score"
    cp "$HQ_FITS" "$N2D3_OUT/score/fits_used.json"
    { echo "task_a_out $AOUT"; echo "task_a_rc_check $ARCV"; echo "task_a_rc $(cat $AOUT/rc.txt 2>/dev/null || echo 'not yet')"
      echo "nn2diag_mode ${NN2DIAG_MODE:-unset} (smoke fits never feed a full run: the launcher keeps smoke and full outputs apart)"
      echo "task_a_limit_args $(grep -ho -- '--limit [0-9]*' $AOUT/log/*.log $AOUT/*.log 2>/dev/null | sort -u | tr '\n' ' ')"
      echo "fits_waited_s $t"; } > "$N2D3_OUT/score/fits_provenance.txt"
    cp "$ARC" "$N2D3_OUT/score/task_a_rc_check.txt"
    sha256sum "$HQ_FITS" "$HQ_CODE"/*.py > "$N2D3_OUT/score/scorer_sha.txt"
    echo "== STEP 6 SCORE $(date) (fits waited $t s): $PY $HQ_CODE/hq_score_task.py --root $N2D3_OUT/trainer_root --steps $N2D3_OUT/steps --out $N2D3_OUT/score --fits $HQ_FITS ${LOWQ_SCORE_ARGS:-}"
    HQ_FITS=$HQ_FITS $PY -B $HQ_CODE/hq_score_task.py --root "$N2D3_OUT/trainer_root" --steps "$N2D3_OUT/steps" \
      --out "$N2D3_OUT/score" --fits "$HQ_FITS" ${LOWQ_SCORE_ARGS:-} > "$N2D3_OUT/log/score_$SEG.log" 2>&1 &
    PIDS=$!; wait $PIDS; rc6=$?; PIDS=""
    tail -15 "$N2D3_OUT/log/score_$SEG.log"
    [ $rc6 -eq 0 ] && date > "$N2D3_OUT/score/LOWQ_SCORE_DONE"
  fi
fi
exit $rc6
