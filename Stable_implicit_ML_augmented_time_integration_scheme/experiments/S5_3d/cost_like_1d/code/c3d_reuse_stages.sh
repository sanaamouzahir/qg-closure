#!/bin/bash
# c3d_reuse_stages.sh -- the ONE packed job of the reuse plan (REUSE_PLAN.md, Sanaa approval 30 Oct), sourced by
# c3d_reuse.slurm after its sha gates (PY, D, MAIN, OUT, POOL, PICNET, NEWNET, PICSHA, NEWSHA, STEPS set there).  No python
# heredocs (L017).  Every stage resumes (finished tables / cells / items are skipped); a failed stage is logged, the next
# stage runs.  Nothing that exists is regenerated.
#   1 prices   the six test-case tables: the existing step_profile_20261022 table COPIED, the missing keys appended (both
#              g7 nets, the g7 feature build, dL_apply, axpy at n/2, n/4, n/8, the older nets learned_estimate /
#              learned_predictor); one NEW table per val family point (no table exists).  Minutes, no march.
#   2 recost   (CPU work) every existing record: S5 / nn12 / cam / wle / lp cells and the g7port records on the pool
#              -> COST_BREAKDOWN_3D.md, cost_components.csv (written now, rewritten in stage 6 with the gap runs)
#   3 gap 1    the pinned g7 nets on the six test cases (nnj eval path); plain g7 Picard on hot bump and slab
#   4 gap 3    RK3 whole runs on the 8 val family points
#   5 gap 2    the per-step Newton / Picard / Picard + NN2 measurement on the HIGH-q test-case cells (c3d select / measure)
#   6 recost + report   everything again with the gap outputs; BREAKEVEN_3D.md etc.
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/cost_like_1d/code
C3D="$PY -B $CD/c3d.py"
GAPS="$PY -B $CD/c3d_gaps.py"
RECOST="$PY -B $CD/c3d_recost.py"
S5M=$MAIN/experiments/S5_3d
SP=$S5M/prices/step_profile_20261022
CASES="H1_64 Q1a_64 HOT_64 TGVL_64 KHr_64 SLABprm_64"
LE="$S5M/warm_start_and_learned_estimate/run_20261025/models/learned_estimate $S5M/learned_predictor/run_20261025/models/learned_predictor"
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
# ---- 1 prices
stage prices
for c in $CASES; do
  run $C3D prices --out "$OUT" --cell "e31:$c:0" --nets "$PICNET" "$NEWNET" --models3d $LE \
      --seed-table "$SP/$c/N64/csv/prices3d_${c}_N64_gpu_NVIDIA_L40S.csv" || { echo "== prices $c FAILED"; rc=1; }
done
VAL=$($C3D cells --set val | cut -d: -f2 | sort -u)
[ -n "$VAL" ] || { echo "== STOP: val point list failed (empty)"; exit 5; }
for p in $VAL; do
  run $C3D prices --out "$OUT" --cell "fam:$p:r0" --nets "$PICNET" "$NEWNET" || { echo "== prices $p FAILED"; rc=1; }
done
CELLROOTS="$S5M/nn12_job/run_20261026 $S5M/full_campaign_four_test_cases/run_20261025 $S5M/full_campaign_four_test_cases/run_128_20261026"
for r in $S5M/cost_at_matched_accuracy/*_20261025 $S5M/warm_start_and_learned_estimate/run_20261025 $S5M/learned_predictor/run_20261025; do
  CELLROOTS="$CELLROOTS $r"
done
PROOTS="$OUT/prices/cost_breakeven_3d_like_1d $SP $S5M/nn12_job/run_20261026/prices"
# ---- 2 recost of the existing records
stage recost_existing
run $RECOST --out "$OUT/recost_existing" --cells $CELLROOTS --g7port "$POOL/records" --price-roots $PROOTS || { echo "== recost (existing) FAILED"; rc=1; }
# ---- 3 gap 1: pinned g7 nets on the six test cases; plain g7 Picard on HOT / SLAB
stage gap1
for c in $CASES; do
  run $GAPS g7eval --out "$OUT" --case "$c" --arm g7picard --net "$PICNET" ${PICSHA:+--expect-sha $PICSHA} --repeats 1 || { echo "== gap1 $c g7picard FAILED"; rc=1; }
  run $GAPS g7eval --out "$OUT" --case "$c" --arm g7newton --net "$NEWNET" ${NEWSHA:+--expect-sha $NEWSHA} --repeats 1 || { echo "== gap1 $c g7newton FAILED"; rc=1; }
done
for c in HOT_64 SLABprm_64; do
  run $GAPS g7eval --out "$OUT" --case "$c" --arm base --repeats 1 || { echo "== gap1 $c base FAILED"; rc=1; }
done
# ---- 4 gap 3: RK3 on the val family points
stage gap3
for p in $VAL; do
  run $GAPS rk3fam --out "$OUT" --point "$p" --repeats 1 || { echo "== gap3 $p FAILED"; rc=1; }
done
# ---- 5 gap 2: per-step Newton (with Picard and Picard + NN2 on the same steps) on the HIGH-q test-case cells
stage gap2
for c in $($C3D cells --set scope); do
  run $C3D select --out "$OUT" --cell "$c" || { echo "== select $c FAILED"; rc=1; }
done
ORDER=$($C3D order --out "$OUT" --set scope) || ORDER=""
[ -n "$DRY" ] && ORDER=$($C3D cells --set scope)
echo "== gap 2 cells (HIGH-q, by q_map): $ORDER"
for c in $ORDER; do
  run $C3D measure --out "$OUT" --cell "$c" --arm picard_net --net "$PICNET" ${PICSHA:+--expect-sha $PICSHA} --steps $STEPS || { echo "== gap2 $c picard_net FAILED"; rc=1; }
  run $C3D measure --out "$OUT" --cell "$c" --arm newton_net --net "$NEWNET" ${NEWSHA:+--expect-sha $NEWSHA} --steps $STEPS || { echo "== gap2 $c newton_net FAILED"; rc=1; }
done
# ---- 6 recost with the gap runs + the per-step report
stage recost_all
run $RECOST --out "$OUT" --cells $CELLROOTS "$OUT" --g7port "$POOL/records" --price-roots $PROOTS || { echo "== recost (all) FAILED"; rc=1; }
run $C3D report --out "$OUT" || rc=1
echo "== c3d reuse stages rc=$rc  $(date)"
