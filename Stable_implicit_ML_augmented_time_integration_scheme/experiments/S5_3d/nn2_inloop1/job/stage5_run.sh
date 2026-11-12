#!/bin/bash
# stage5_run.sh <a|b> -- in-loop round 1, STAGE 5 (spec s8e), run twice (Sanaa 12 Nov): tag a after stage4a/DONE.json
# (the 20-epoch best checkpoint), tag b after stage4b/DONE.json (60 epochs).  Called by job/stage5a.sh / stage5b.sh,
# which il.slurm runs (il_env.sh sourced, the job's L40S).  Each tag has its own folder $IL_DATA_ROOT/stage5<tag> and
# its own stage5<tag>/DONE.json (written LAST); both sets of results are kept.
#   1. projected per-cell scores (il_accept.py): made-worse share against exact roots per cell, the trained net vs the
#      generating net, solver measure, nzm projection on both corrections; the selection set (step % IL_SELECT_EVERY ==
#      IL_SELECT_OFFSET, H1's split rule) of the stage-2 in-loop records + IL_RECORDS_OUT; population = il_train's.
#   2. the trained net's solver run per flow (IL_S5_RUNS = KH N 80, TGV N 65), both at once on the GPU: il_gen.py arm
#      $IL_S5_ARM (IL2, the lead's: the cin-26 stamped net, il_net.activate, inputs ON, q_phi gate ON, piece floor reads
#      'd'), N2D3_NET = the stamped copy.  Net off and FA are NOT rerun.
#   3. side-by-side per flow: trained vs net off vs job 28774270's FA (floor reads d, current net), from their EXISTING
#      summaries named in $IL_S5_REFS (JSON {"KHr_64:80": {"net off": dir, "FA": dir}, ...}; default
#      $IL_JOBDIR/stage5_refs.json) -- il_accept.py compare (nof_core.side_by_side tables).
#   4. small final products to $IL_POOL_ROOT/<job id>/ (shared by a and b; each tag's files under its own names):
#      stage4<tag> model dirs, stage3 tables, stage5<tag> scores / comparison / logs, the recording CSVs (passes / solves
#      / steps / pieces) + summary.json of stage 1's arms and of stage5<tag>'s runs; SHA256SUMS_<tag>.txt.
#   5. stage5<tag>/DONE.json LAST.
# Resumable on requeue: each part leaves $OUT/done/<part>.rc (0 = done, skipped on rerun); il_gen runs skip a complete
# summary themselves.  rc 0 = success.
# Env (beyond il_env.sh): IL_RECORDS_OUT, IL_OOL_FILTER, IL_SELECT_EVERY (5), IL_SELECT_OFFSET (0),
#      IL_S5_RUNS ("KHr_64:80 TGVL_64:65"), IL_S5_ARM (IL2), IL_S5_MEM_FRACTION (0.3), IL_S5_REFS, SLURM_JOB_ID.
set -u
TAG=${1:?usage: stage5_run.sh a|b}
case "$TAG" in a|b) ;; *) echo "stage5: bad tag $TAG"; exit 2 ;; esac
DATA=${IL_DATA_ROOT:?}
TREE=${S5_CODE_ROOT:?}
PY=${DJ_PY:?}
POOL=${IL_POOL_ROOT:?}
: "${N2V2_SOLVER_WEIGHTS:?}" "${N2V2_SOLVER_WEIGHTS_SHA256:?}" "${N2D3_NET:?generating net (stamped)}"
JOBID=${SLURM_JOB_ID:-nojob}
S4=$DATA/stage4$TAG
OUT=$DATA/stage5$TAG
RUNS=${IL_S5_RUNS:-"KHr_64:80 TGVL_64:65"}
ARM=${IL_S5_ARM:-IL2}
MF=${IL_S5_MEM_FRACTION:-0.3}
REFS=${IL_S5_REFS:-${IL_JOBDIR:-.}/stage5_refs.json}
CODE=experiments/S5_3d/nn2_inloop1/code
mkdir -p "$OUT/done" "$OUT/log"
[ -f "$OUT/DONE.json" ] && { echo "stage5$TAG: DONE.json exists (resume): nothing to do"; exit 0; }
[ -f "$S4/DONE.json" ] || { echo "stage5$TAG: STOP: no $S4/DONE.json"; exit 1; }
[ -f "$REFS" ] || { echo "stage5$TAG: STOP: no references file $REFS (net off / FA summaries per flow)"; exit 1; }
cd "$TREE" || exit 1
ok() { [ -f "$OUT/done/$1.rc" ] && [ "$(cat "$OUT/done/$1.rc")" = 0 ]; }

# the trained net (stage4<tag>/DONE.json: model = unmarked cin 26, model_zm = its stamped zero-mean copy)
read -r MODEL MODEL_ZM NEW_SHA < <("$PY" -B -c "
import json, os
d = json.load(open('$S4/DONE.json'))
m = d.get('model') or '$S4/model'
z = d.get('model_zm') or m + '_zm'
s = json.load(open(os.path.join(z, 'manifest.json')))['weights_sha256']
print(m, z, s)")
[ -n "${NEW_SHA:-}" ] && [ -f "$MODEL_ZM/weights.pkl" ] || { echo "stage5$TAG: STOP: trained net not found ($S4)"; exit 1; }
echo "stage5$TAG: start $(date)  trained net $MODEL_ZM (sha ${NEW_SHA:0:8})  generating net $N2D3_NET  runs $RUNS  arm $ARM"

# 1. projected per-cell scores
if ! ok accept; then
  DIRS=("$DATA/stage2/records")
  [ -d "${DIRS[0]}" ] || DIRS=("$DATA/stage2")
  [ -n "${IL_RECORDS_OUT:-}" ] && DIRS+=($IL_RECORDS_OUT)
  XLA_PYTHON_CLIENT_MEM_FRACTION=$MF "$PY" -B $CODE/il_accept.py --gen-net "$N2D3_NET" --new-net "$MODEL_ZM" \
      --dirs "${DIRS[@]}" --select-every "${IL_SELECT_EVERY:-5}" --select-offset "${IL_SELECT_OFFSET:-0}" \
      --population il_train --out "$OUT/accept" > "$OUT/log/accept.log" 2>&1
  rc=$?; echo $rc > "$OUT/done/accept.rc"
  echo "stage5$TAG: il_accept rc $rc"; [ $rc -eq 0 ] || { tail -30 "$OUT/log/accept.log"; exit 1; }
fi

# 2. the trained net's solver run per flow, all at once on the one GPU
PIDS=()
for cn in $RUNS; do
  case=${cn%%:*}; N=${cn##*:}
  id=run_${case}_N${N}_$ARM
  ok "$id" && { echo "stage5$TAG: $id done (resume)"; continue; }
  ( env XLA_PYTHON_CLIENT_MEM_FRACTION=$MF NOF_OUT="$OUT/runs" N2D3_NET="$MODEL_ZM" N2D3_NET_SHA256="$NEW_SHA" \
        N2D3_V3_NET_STOP_READS=D "$PY" -B $CODE/il_gen.py run --case "$case" --N "$N" --arm "$ARM" --out "$OUT/runs" \
        > "$OUT/log/$id.log" 2>&1
    echo $? > "$OUT/done/$id.rc" ) &
  PIDS+=($!)
  echo "stage5$TAG: started $id (pid $!)"
done
for p in ${PIDS[@]+"${PIDS[@]}"}; do wait "$p"; done
bad=0
for cn in $RUNS; do
  case=${cn%%:*}; N=${cn##*:}
  id=run_${case}_N${N}_$ARM
  ok "$id" || { echo "stage5$TAG: $id FAILED (rc $(cat "$OUT/done/$id.rc" 2>/dev/null || echo none))"; tail -20 "$OUT/log/$id.log"; bad=1; }
done
[ $bad = 0 ] || exit 1

# 3. trained vs net off vs FA, per flow (existing reference outputs)
if ! ok compare; then
  cp "$REFS" "$OUT/stage5_refs.json"
  "$PY" -B $CODE/il_accept.py compare --trained "$OUT/runs" --arm "$ARM" --refs "$REFS" --runs "$RUNS" \
      --out "$OUT/compare" --label "trained ($TAG)" > "$OUT/log/compare.log" 2>&1
  rc=$?; echo $rc > "$OUT/done/compare.rc"
  echo "stage5$TAG: compare rc $rc"; [ $rc -eq 0 ] || { tail -30 "$OUT/log/compare.log"; exit 1; }
fi

# 4. small final products to the pool
DEST=$POOL/$JOBID
if ! ok copy; then
  mkdir -p "$DEST/stage4$TAG" || exit 1
  cp -r "$MODEL" "$MODEL_ZM" "$DEST/stage4$TAG/" || exit 1
  cp "$S4/DONE.json" "$DEST/stage4$TAG/DONE.json" || exit 1
  ( cd "$DATA" && find stage3 "stage5$TAG/accept" "stage5$TAG/compare" -maxdepth 1 -type f \
      \( -name '*.csv' -o -name '*.json' -o -name '*.md' \) -print0 | xargs -0 -r cp --parents -t "$DEST" ) || exit 1
  cp "$OUT/stage5_refs.json" "$DEST/stage5$TAG/" || exit 1
  ( cd "$DATA" && find stage1/arms "stage5$TAG/runs" -type f \( -name 'passes*.csv' -o -name 'solves*.csv' \
      -o -name 'steps*.csv' -o -name 'pieces*.csv' -o -name 'summary.json' \) -print0 | xargs -0 -r cp --parents -t "$DEST" ) || exit 1
  ( cd "$DATA" && find "stage5$TAG/log" -type f -print0 | xargs -0 -r cp --parents -t "$DEST" )
  ( cd "$DEST" && find . -type f ! -name 'SHA256SUMS_*.txt' -print0 | sort -z | xargs -0 sha256sum > "SHA256SUMS_$TAG.txt" ) || exit 1
  echo 0 > "$OUT/done/copy.rc"
  echo "stage5$TAG: pool $DEST: $(wc -l < "$DEST/SHA256SUMS_$TAG.txt") files"
fi

# 5. DONE.json last
"$PY" -B -c "
import sys; sys.path.insert(0, sys.argv[1])
import il_cells as IC
k = ('tag', 'trained_net', 'trained_sha', 'gen_net', 'runs', 'arm', 'refs', 'out', 'pool')
d = dict(zip(k, sys.argv[3:]))
d['stage'] = '5' + d['tag'] + ': projected per-cell scores + trained-net solver run per flow vs net off vs FA + pool copy'
IC.write_done(sys.argv[2], d)" "$CODE" "$OUT/DONE.json" "$TAG" "$MODEL_ZM" "$NEW_SHA" "$N2D3_NET" "$RUNS" "$ARM" \
    "$REFS" "$OUT" "$DEST" || exit 1
echo "stage5$TAG: done $(date)"
exit 0
