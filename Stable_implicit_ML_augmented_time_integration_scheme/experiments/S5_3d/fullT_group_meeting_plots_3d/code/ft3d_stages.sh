#!/bin/bash
# ft3d_stages.sh -- the ONE job of the 3-D full-T group-meeting set (spec FULLT_3D_group_meeting_plots_spec.md v2), sourced
# by ft3d.slurm after its sha gates (PY, D, MAIN, OUT, NET set there).  No python heredocs (L017).  Every stage resumes
# (finished tables / cells / files are skipped); a failed item is logged and the next one runs.
#   1 prices  the five test-case tables: the existing step_profile_20261022 table COPIED, the missing keys appended (the
#             no-slab net's forward, the g7 feature build, dL_apply, axpy at n/2, n/4, n/8) -- c3d.py prices, minutes
#   2 ref8    RK3 h_RK3/4 and h_RK3/8 from the start state of Kelvin-Helmholtz and Taylor-Green (reference error at T)
#   3 runs    per case (one process each): RK3 rungs, plain Picard rungs, Picard + in-loop NN2 rungs (1 cold + 3 timed, wall = median of 3)
#   4 table   (CPU) every row costed by the 1-D convention -> csv/ft3d_rows.csv, md/FULLT_3D_TABLE.md
#   5 plots   (CPU) the 1-D group-meeting kinds -> png/fullT_3d_group_meeting/..., CAPTIONS.md per folder
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CDF=$D/experiments/S5_3d/fullT_group_meeting_plots_3d/code
FT="$PY -B $CDF/ft3d.py"
C3D="$PY -B $D/experiments/S5_3d/cost_like_1d/code/c3d.py"
SP=$MAIN/experiments/S5_3d/prices/step_profile_20261022
PRICE_ROOT=$OUT/prices/cost_breakeven_3d_like_1d
CASES="KHr_64 TGVL_64 H1_64 Q1a_64 HOT_64"
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
stage prices
for c in $CASES; do
  seed="$SP/$c/N64/csv/prices3d_${c}_N64_gpu_NVIDIA_L40S.csv"
  [ -n "$DRY" ] && { [ -f "$seed" ] && echo "== seed ok $seed" || echo "== NOTE seed table missing: $seed"; }
  run $C3D prices --out "$OUT" --cell "e31:$c:0" --nets "$NET" --seed-table "$seed" || { echo "== prices $c FAILED"; rc=1; }
done
stage ref8
for c in KHr_64 TGVL_64; do
  run $FT ref8 --out "$OUT" --case "$c" || { echo "== ref8 $c FAILED"; rc=1; }
done
stage runs
for c in $CASES; do
  run $FT run --out "$OUT" --case "$c" --arms rk3,plain_picard,picard_inloop_nn2 --net "$NET" --repeats 3 \
      || { echo "== runs $c: an item failed (see its .error.json)"; rc=1; }
done
stage table
run $FT table --out "$OUT" --price-root "$PRICE_ROOT" || { echo "== table: a row without an ok cost (see the table)"; rc=1; }
stage plots
run $PY -B $CDF/ft3d_plots.py --out "$OUT" --price-root "$PRICE_ROOT" || { echo "== plots FAILED"; rc=1; }
echo "== ft3d stages rc=$rc  $(date)"
