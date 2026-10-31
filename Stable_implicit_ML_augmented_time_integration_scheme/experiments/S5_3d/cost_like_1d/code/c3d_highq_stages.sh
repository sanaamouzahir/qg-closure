#!/bin/bash
# c3d_highq_stages.sh -- the ONE job of the high-q cost measurement (spec experiments/S5_3d/spec/COST_3D_highq_measure_spec.md
# v1, 31 Oct), sourced by c3d_highq.slurm after its sha gates (PY, D, MAIN, OUT, NEWNET, NEWSHA, OLDNET, OLDSHA, SEEDP set
# there).  No python heredocs (L017).  Every stage resumes (finished tables / select records / items / done records are
# skipped); a failed stage is logged, the next stage runs.
#   1 prices   the run_reuse price tables of the two cases (KHr_64, TGVL_64: same GPU model, every key of the earlier study)
#              COPIED, the forward of the new in-loop net appended.  Minutes, no march.
#   2 select   plain g7 Picard (no net) on every pre-registered high-q cell: the NN1 rule's numbers measured in this job
#              (rate > 1 rejections per formula step, acoustic CFL at u_0), q_map, counters.  ~3 min per cell.
#   3 measure  arm picard_loop1 (the NEW in-loop net 66884ca4, in the loop): EVERY formula step of every cell -- plain
#              Picard (60-pass series + its own production step as paid), Picard + NN2 (attempt-0 passes + the production
#              step as paid), Newton (full Jacobian, c_N0 apart), RK3 ladder, reference.
#   4 light    arm picard_net (the OLD out-of-loop Picard net 58901b3c, in the loop): its own march, every formula step's
#              completed step as paid + its errors only (the cheap second NN arm).
#   5 report   tables (BREAKEVEN_3D, COST_AT_EQUAL_ERROR_3D, COMPLETED_STEPS_3D, FALLBACK_3D, SELECTION_3D), csv, plots.
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/cost_like_1d/code
C3D="$PY -B $CD/c3d.py"
CASES="KHr_64 TGVL_64"
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
CELLS=$($C3D cells --set highq)
[ -n "$CELLS" ] || { echo "== STOP: the high-q cell list is empty"; exit 5; }
echo "== high-q cells (pre-registered, c3d.HQ_CELLS): $(echo $CELLS)"
# ---- 1 prices
stage prices
for c in $CASES; do
  SEED="$SEEDP/$c/N64/csv/prices3d_${c}_N64_gpu_NVIDIA_L40S.csv"
  [ -n "$DRY" ] || [ -f "$SEED" ] || { echo "== STOP: seed price table $SEED missing"; exit 4; }
  run $C3D prices --out "$OUT" --cell "hq:$c:20" --nets "$NEWNET" "$OLDNET" --seed-table "$SEED" || { echo "== prices $c FAILED"; rc=1; }
done
# ---- 2 select (plain g7, the NN1 rule's numbers)
stage select
for c in $CELLS; do
  run $C3D select --out "$OUT" --cell "$c" || { echo "== select $c FAILED"; rc=1; }
done
# ---- 3 measure: the new in-loop net, every formula step
stage measure
for c in $CELLS; do
  run $C3D measure --out "$OUT" --cell "$c" --arm picard_loop1 --net "$NEWNET" --expect-sha "$NEWSHA" --all-steps || { echo "== measure $c picard_loop1 FAILED"; rc=1; }
done
# ---- 4 the second NN arm (old out-of-loop net), completed steps only
stage light
for c in $CELLS; do
  run $C3D measure --out "$OUT" --cell "$c" --arm picard_net --net "$OLDNET" --expect-sha "$OLDSHA" --all-steps --light || { echo "== light $c picard_net FAILED"; rc=1; }
done
# ---- 5 report
stage report
run $C3D report --out "$OUT" || rc=1
echo "== c3d highq stages rc=$rc  $(date)"
