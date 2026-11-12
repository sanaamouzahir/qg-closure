#!/bin/bash
# stage3.sh -- in-loop round 1, STAGE 3 (spec s6 / s8d): the per-cell share table of the zero-correction loss E.
# Run by il.slurm (bash $IL_JOBDIR/stage3.sh) after $IL_DATA_ROOT/stage2/DONE.json, il_env.sh sourced.
# Writes $IL_DATA_ROOT/stage3/il_cells_table.csv (+ footnote per flow, summary json); stage3/DONE.json LAST (il_cells).
# Per Sanaa (12 Nov): the job continues with the default rule (no rebalancing); a cell above half of the total is
# FLAGGED in the table / summary / log only -- it never stops the job.
# Population = H1's round-1 trainer (il_train.eligible / loopified): the stage-2 in-loop records + the out-of-loop
# records of IL_RECORDS_OUT (the same roots stage 4 trains on).
# Env: IL_DATA_ROOT, S5_CODE_ROOT, DJ_PY, N2V2_SOLVER_WEIGHTS, N2V2_SOLVER_WEIGHTS_SHA256 (loss-E pins);
#      IL_RECORDS_OUT (space-separated out-of-loop record roots; empty = in-loop records only, logged), IL_OOL_FILTER.
# Resumable: a rerun rewrites the table (pure function of the records); DONE.json is the stage's only marker.
set -u
DATA=${IL_DATA_ROOT:?}
TREE=${S5_CODE_ROOT:?}
PY=${DJ_PY:?}
: "${N2V2_SOLVER_WEIGHTS:?loss-E solver weights folder}" "${N2V2_SOLVER_WEIGHTS_SHA256:?loss-E pins}"
OUT=$DATA/stage3
mkdir -p "$OUT"
[ -f "$OUT/DONE.json" ] && { echo "stage3: DONE.json exists (resume): nothing to do"; exit 0; }
[ -f "$DATA/stage2/DONE.json" ] || { echo "stage3: STOP: no stage2/DONE.json"; exit 1; }
EXTRA=()
if [ -n "${IL_RECORDS_OUT:-}" ]; then
  for r in $IL_RECORDS_OUT; do [ -d "$r" ] || { echo "stage3: STOP: IL_RECORDS_OUT root $r missing"; exit 1; }; done
  EXTRA=(--dirs $IL_RECORDS_OUT)
else
  echo "stage3: NOTE: IL_RECORDS_OUT empty: the table covers the in-loop records only"
fi
cd "$TREE" || exit 1
echo "stage3: start $(date)  tree $TREE  records $DATA/stage2 ${IL_RECORDS_OUT:-}"
JAX_PLATFORMS=cpu "$PY" -B experiments/S5_3d/nn2_inloop1/code/il_cells.py --stage-in "$DATA/stage2" ${EXTRA[@]+"${EXTRA[@]}"} \
    --population il_train --out "$OUT" --done "$OUT/DONE.json" --wait-hours 0.01
rc=$?
echo "stage3: il_cells rc $rc  $(date)"
[ $rc -eq 0 ] && [ -f "$OUT/DONE.json" ] || { echo "stage3: FAILED (rc $rc)"; exit 1; }
"$PY" -B -c "import json; s = json.load(open('$OUT/il_cells_summary.json')); print('stage3: %d records, %d cells, share sum %.12f, rebalance trigger (s8d) fired: %s %s' % (s['records'], s['cells'], s['share_sum'], s['rebalance_trigger_fired'], s['flagged_cells']))"
exit 0
