#!/bin/bash
# ref_pieces_task.sh -- task R of the piece-stop / floor / net diagnostic job (team spec 11 Nov 2026).  RECORD ONLY.
# Run (not sourced) by the job's task queue with S5_CODE_ROOT=<deployed tree> and REF_OUT=<output folder>.
#   0. environment = the generator's numerics settings (nn2_data_v3/code/n2d3_body.sh) verbatim, except the memory
#      fraction: the launcher's XLA_PYTHON_CLIENT_MEM_FRACTION is KEPT (one fixed fraction per process, spec "JOB")
#   1. plan (no jax, once): the piece solves of run_reduced with a stored root (expected 903)
#   2. REF_STAGE=reduced (default): ref_pieces.py run per case x shard, one process each, concurrent on the one GPU
#      REF_STAGE=saved: ref_pieces.py saved on arm REF_ARM's saved whole steps under REF_SAVED (the recorder's output)
#      REF_STAGE=report: only the report.  Every stage ends with the report (no jax).
#   Resumable: per-piece markers (ref/<stage>/<case>/<key>.json, atomic); a rerun skips finished pieces; the task's own
#   marker ref/done/task_<stage>.ok makes a requeue skip the whole task.
# Inputs: S5_CODE_ROOT, REF_OUT (required); REF_STEPS (default the pool's nn2_data_v3/run_reduced/steps, READ ONLY);
# REF_STAGE (reduced | saved | report); REF_NSHARD (processes per case, default 1); REF_ONLY (e.g. "KHr_64:0 TGVL_64:1":
# run just these case:shard processes, for a launcher that gives every process its own slot); REF_SAVED, REF_ARM (A);
# REF_SMOKE_MAX=k (smoke: at most k pieces + k checks per process; no task done marker, so the full run still runs).
# Exit: worst rc (0 ok, 1 a piece raised, 2 refused / missing input, 3 non-finite, 4 no python, 5 a reference
# check failed (h/4 vs h/8 or stored grid; WARNING lines in the report; no done marker), 124 TERM).
set -u
MAIN=$HOME/Stable_implicit_ML_augmented_time_integration_scheme
D=${S5_CODE_ROOT:?S5_CODE_ROOT (the deployed tree) must be set}
OUT=${REF_OUT:?REF_OUT must be set (the task output folder)}
PY=${REF_PY:-$MAIN/env/bin/python}
[ -x "$PY" ] || { echo "== STOP: no venv python $PY"; exit 4; }
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export S5_EXPERIMENTS=$MAIN/experiments INTEGRATORS_EXPERIMENTS=$MAIN/experiments
export HFA_MAIN_ROOT=$MAIN HFA_MAIN_EXPERIMENTS=$MAIN/experiments
export HFA_MAINCHAIN=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainchain.sha256
export HFA_MAINALL=$D/experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_mainall.sha256
export S5_SOLVE_TOL=1e-12 S5_PIECE_FLOOR=1e-9 S5_ENFORCE_ACFL=0 C3D_ARK3_RULED=1
export LTJ_JOB=2
POOLR=/orcd/pool/005/sanaamz/S5_3d
export G10P_SRC_OUT=${G10P_SRC_OUT:-$MAIN/experiments/S5_3d/lean_two_jobs/run_ltj2}            # READ ONLY
export G10P_SRC_WORK=${G10P_SRC_WORK:-$POOLR/lean_two_jobs/work/run_ltj2}                      # READ ONLY
STEPS=${REF_STEPS:-$POOLR/nn2_data_v3/run_reduced/steps}                                      # READ ONLY
STAGE=${REF_STAGE:-reduced}
NSH=${REF_NSHARD:-1}
ARM=${REF_ARM:-A}
case "$STAGE" in reduced|saved|report) ;; *) echo "== STOP: REF_STAGE=$STAGE (reduced | saved | report)"; exit 2;; esac
C=$D/experiments/S5_3d/nn2_netonoff/code
mkdir -p "$OUT/ref/log" "$OUT/ref/rc" "$OUT/ref/done"
ONLYTAG=$(printf '%s' "${REF_ONLY:-}" | tr ' :' '_-')
TASK=task_${STAGE}; [ -n "$ONLYTAG" ] && TASK=${TASK}_$ONLYTAG
if [ -f "$OUT/ref/done/$TASK.ok" ]; then echo "== $TASK already finished ($(cat "$OUT/ref/done/$TASK.ok")): skipped"; exit 0; fi
echo "== ref task R stage $STAGE tree $D ($(head -1 $D/DEPLOY_COMMIT.txt 2>/dev/null || echo 'no DEPLOY_COMMIT.txt'))  out $OUT  $(date)"
echo "== mem fraction ${XLA_PYTHON_CLIENT_MEM_FRACTION:-unset (launcher sets it)}  shards/case $NSH  only '${REF_ONLY:-all}'"
( cd "$D" && sha256sum experiments/S5_3d/nn2_netonoff/code/ref_pieces.py experiments/S5_3d/nn2_netonoff/code/ref_pieces_task.sh \
  experiments/S5_3d/nn2_data_v3/code/n2d3.py integrators/baseline/rk3.py integrators/scheme/rhem3.py ) \
  > "$OUT/ref/log/code_sha_${SLURM_JOB_ID:-nojob}.txt"
cd "$D"
w=0
if [ "$STAGE" != "report" ]; then
  if [ "$STAGE" = "reduced" ] && [ ! -f "$OUT/ref/plan_reduced.json" ]; then
    [ -d "$STEPS" ] || { echo "== STOP: REF_STEPS=$STEPS is not a folder"; exit 2; }
    "$PY" -B "$C/ref_pieces.py" plan --steps "$STEPS" --out "$OUT" > "$OUT/ref/log/plan.log" 2>&1; r=$?
    tail -1 "$OUT/ref/log/plan.log"
    [ $r -ne 0 ] && { echo "== STOP: plan rc $r"; exit $r; }
  fi
  if [ "$STAGE" = "saved" ]; then
    [ -n "${REF_SAVED:-}" ] && [ -d "$REF_SAVED" ] || { echo "== STOP: REF_SAVED=${REF_SAVED:-unset} is not a folder"; exit 2; }
  fi
  LIST=${REF_ONLY:-}
  if [ -z "$LIST" ]; then
    for c in KHr_64 TGVL_64; do i=0; while [ $i -lt "$NSH" ]; do LIST="$LIST $c:$i"; i=$((i + 1)); done; done
  fi
  X=""; [ -n "${REF_SMOKE_MAX:-}" ] && X="--max $REF_SMOKE_MAX"
  PIDS=""; TAGS=""
  on_term() { echo "== TERM/USR1 $(date): stopping (resumable: finished pieces are kept)"
              [ -n "$PIDS" ] && kill -TERM $PIDS 2>/dev/null; wait; exit 124; }
  trap on_term TERM INT USR1
  for cs in $LIST; do
    c=${cs%%:*}; s=${cs##*:}
    tag=ref_${STAGE}_${c}_${s}
    if [ "$STAGE" = "reduced" ]; then
      "$PY" -B "$C/ref_pieces.py" run --case "$c" --out "$OUT" --shard "$s" --nshard "$NSH" $X > "$OUT/ref/log/$tag.log" 2>&1 &
    else
      "$PY" -B "$C/ref_pieces.py" saved --case "$c" --out "$OUT" --saved "$REF_SAVED" --arm "$ARM" --shard "$s" \
        --nshard "$NSH" $X > "$OUT/ref/log/$tag.log" 2>&1 &
    fi
    p=$!; eval "PID_$tag=$p"; PIDS="$PIDS $p"; TAGS="$TAGS $tag"
  done
  for t in $TAGS; do eval "p=\$PID_$t"; wait $p; r=$?; echo $r > "$OUT/ref/rc/$t.rc"; echo "== $t rc $r: $(tail -1 "$OUT/ref/log/$t.log")"
                     [ $r -gt $w ] && w=$r; done
fi
"$PY" -B "$C/ref_pieces.py" report --out "$OUT" > "$OUT/ref/log/report.log" 2>&1; r=$?
echo "== report rc $r: $(tail -1 "$OUT/ref/log/report.log")"; [ $r -gt $w ] && w=$r
[ $w -eq 0 ] && [ -z "${REF_SMOKE_MAX:-}" ] && echo "rc 0 $(date -u +%Y-%m-%dT%H:%M:%SZ) job ${SLURM_JOB_ID:-none}" > "$OUT/ref/done/$TASK.ok"
echo "== ref task R stage $STAGE worst rc $w  $(date)"
exit $w
