#!/bin/bash
# stage5.sh -- in-loop round 1, STAGE 5 (spec s8e): run by il.slurm (bash $IL_JOBDIR/stage5.sh) after
# $IL_DATA_ROOT/stage4/DONE.json, il_env.sh sourced, on the job's L40S.
#   a. projected per-cell scores (il_accept.py): made-worse share against exact roots per cell, new net vs generating
#      net, solver measure, nzm projection on both nets' corrections; the selection set (step % IL_SELECT_EVERY ==
#      IL_SELECT_OFFSET, H1's split rule) of the stage-2 in-loop records + IL_RECORDS_OUT; population = il_train's.
#   b. one solver run per flow against net off (Sanaa 12 Nov: in stage 5, not deferred), full window, both at once on
#      the one GPU: net off = nof.py arm 'plain'; new net = il_gen.py arm $IL_S5_ARM (the lead's entry: the stamped
#      zero-mean copy of the new cin-26 net, il_net.activate, rhem5 il_inputs ON) with N2D3_NET = the stamped copy.
#   c. the small final products copied to $IL_POOL_ROOT/<job id>/ (model dirs, cell tables, scores, the recording
#      CSVs + summary.json of stage 1's arms and of these runs);
#   d. stage5/DONE.json LAST.
# Resumable on requeue: each part leaves a marker ($OUT/done/<part>.rc = 0); a part with marker 0 is skipped; nof /
# il_gen runs skip a complete summary themselves.  rc 0 = success.
# Env (beyond il_env.sh): IL_RECORDS_OUT (as stage 3/4), IL_SELECT_EVERY (5) / IL_SELECT_OFFSET (0), IL_OOL_FILTER,
#      IL_S5_RUNS ("KHr_64:80 TGVL_64:65"), IL_S5_ARM (IL2), IL_S5_MEM_FRACTION (0.3), SLURM_JOB_ID.
set -u
DATA=${IL_DATA_ROOT:?}
TREE=${S5_CODE_ROOT:?}
PY=${DJ_PY:?}
POOL=${IL_POOL_ROOT:?}
: "${N2V2_SOLVER_WEIGHTS:?}" "${N2V2_SOLVER_WEIGHTS_SHA256:?}" "${N2D3_NET:?generating net (stamped)}"
JOBID=${SLURM_JOB_ID:-nojob}
OUT=$DATA/stage5
RUNS=${IL_S5_RUNS:-"KHr_64:80 TGVL_64:65"}
ARM=${IL_S5_ARM:-IL2}
MF=${IL_S5_MEM_FRACTION:-0.3}
CODE=experiments/S5_3d/nn2_inloop1/code
mkdir -p "$OUT/done" "$OUT/log"
[ -f "$OUT/DONE.json" ] && { echo "stage5: DONE.json exists (resume): nothing to do"; exit 0; }
[ -f "$DATA/stage4/DONE.json" ] || { echo "stage5: STOP: no stage4/DONE.json"; exit 1; }
cd "$TREE" || exit 1
ok() { [ -f "$OUT/done/$1.rc" ] && [ "$(cat "$OUT/done/$1.rc")" = 0 ]; }

# the new net (stage 4's DONE.json: model = unmarked cin 26, model_zm = its stamped zero-mean copy)
read -r MODEL MODEL_ZM NEW_SHA < <("$PY" -B -c "
import json, os
d = json.load(open('$DATA/stage4/DONE.json'))
m = d.get('model') or '$DATA/stage4/model'
z = d.get('model_zm') or m + '_zm'
s = json.load(open(os.path.join(z, 'manifest.json')))['weights_sha256']
print(m, z, s)")
[ -n "${NEW_SHA:-}" ] && [ -f "$MODEL_ZM/weights.pkl" ] || { echo "stage5: STOP: new net not found ($MODEL / $MODEL_ZM)"; exit 1; }
echo "stage5: start $(date)  new net $MODEL_ZM (sha ${NEW_SHA:0:8})  generating net $N2D3_NET  runs $RUNS  arm $ARM"

# a. projected per-cell scores
if ! ok accept; then
  DIRS=("$DATA/stage2/records")
  [ -d "${DIRS[0]}" ] || DIRS=("$DATA/stage2")
  [ -n "${IL_RECORDS_OUT:-}" ] && DIRS+=($IL_RECORDS_OUT)
  XLA_PYTHON_CLIENT_MEM_FRACTION=$MF "$PY" -B $CODE/il_accept.py --gen-net "$N2D3_NET" --new-net "$MODEL_ZM" \
      --dirs "${DIRS[@]}" --select-every "${IL_SELECT_EVERY:-5}" --select-offset "${IL_SELECT_OFFSET:-0}" \
      --population il_train --out "$OUT/accept" > "$OUT/log/accept.log" 2>&1
  rc=$?; echo $rc > "$OUT/done/accept.rc"
  echo "stage5: il_accept rc $rc"; [ $rc -eq 0 ] || { tail -30 "$OUT/log/accept.log"; exit 1; }
fi

# b. one solver run per flow, net off and new net, all at once on the one GPU
PIDS=(); IDS=()
for cn in $RUNS; do
  case=${cn%%:*}; N=${cn##*:}
  for arm in plain "$ARM"; do
    id=run_${case}_N${N}_$arm
    ok "$id" && { echo "stage5: $id done (resume)"; continue; }
    if [ "$arm" = plain ]; then
      cmd=("$PY" -B experiments/S5_3d/nn2_netonoff/code/nof.py run --case "$case" --N "$N" --arm plain --out "$OUT/runs")
      envx=()
    else
      cmd=("$PY" -B $CODE/il_gen.py run --case "$case" --N "$N" --arm "$arm" --out "$OUT/runs")
      envx=(N2D3_NET="$MODEL_ZM" N2D3_NET_SHA256="$NEW_SHA" N2D3_V3_NET_STOP_READS=D)
    fi
    ( env XLA_PYTHON_CLIENT_MEM_FRACTION=$MF NOF_OUT="$OUT/runs" ${envx[@]+"${envx[@]}"} "${cmd[@]}" > "$OUT/log/$id.log" 2>&1
      echo $? > "$OUT/done/$id.rc" ) &
    PIDS+=($!); IDS+=("$id")
    echo "stage5: started $id (pid $!)"
  done
done
for p in "${PIDS[@]}"; do wait "$p"; done
bad=0
for cn in $RUNS; do
  case=${cn%%:*}; N=${cn##*:}
  for arm in plain "$ARM"; do
    id=run_${case}_N${N}_$arm
    ok "$id" || { echo "stage5: $id FAILED (rc $(cat "$OUT/done/$id.rc" 2>/dev/null || echo none))"; tail -20 "$OUT/log/$id.log"; bad=1; }
  done
done
[ $bad = 0 ] || exit 1

# c. small final products to the pool
DEST=$POOL/$JOBID
if ! ok copy; then
  mkdir -p "$DEST/stage4_models" || exit 1
  cp -r "$MODEL" "$MODEL_ZM" "$DEST/stage4_models/" || exit 1
  cp "$DATA/stage4/DONE.json" "$DEST/stage4_models/stage4_DONE.json" 2>/dev/null
  ( cd "$DATA" && find stage3 stage5/accept -maxdepth 1 -type f \( -name '*.csv' -o -name '*.json' \) -print0 \
      | xargs -0 -r cp --parents -t "$DEST" ) || exit 1
  ( cd "$DATA" && find stage1/arms stage5/runs -type f \( -name 'passes*.csv' -o -name 'solves*.csv' -o -name 'steps*.csv' \
      -o -name 'pieces*.csv' -o -name 'summary.json' \) -print0 | xargs -0 -r cp --parents -t "$DEST" ) || exit 1
  ( cd "$DATA" && find stage5/log -type f -print0 | xargs -0 -r cp --parents -t "$DEST" )
  ( cd "$DEST" && find . -type f ! -name SHA256SUMS.txt -print0 | xargs -0 sha256sum > SHA256SUMS.txt ) || exit 1
  echo 0 > "$OUT/done/copy.rc"
  echo "stage5: copied $(wc -l < "$DEST/SHA256SUMS.txt") files to $DEST"
fi

# d. DONE.json last
"$PY" -B -c "
import sys; sys.path.insert(0, '$CODE')
import il_cells as IC
IC.write_done('$OUT/DONE.json', dict(stage='5: projected per-cell scores (il_accept) + one solver run per flow vs net off + pool copy',
    new_net='$MODEL_ZM', new_sha='$NEW_SHA', gen_net='$N2D3_NET', runs='$RUNS', arm='$ARM', accept='$OUT/accept',
    runs_out='$OUT/runs', pool='$DEST'))" || exit 1
echo "stage5: done $(date)"
exit 0
