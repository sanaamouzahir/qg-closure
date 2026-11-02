#!/bin/bash
# fbs_stages.sh -- the ONE job of the 3-D fallback study (spec experiments/S5_3d/spec/FALLBACK_STUDY_3D_spec.md v1), sourced
# by fbs.slurm after its sha gates (PY, D, OUT, OLD, NET, NETSHA set there).  No python heredocs (L017).  Resumable: a
# finished cell (march record + every arm's items) is skipped, a half-done cell re-marches and skips its finished items.
#   1 run     per cell (fbs.CELLS: KH 64^3 dt 1.180e-2, 1.534e-2, TGV 64^3 dt 2.040e-2, control KH dt 9.586e-3): the recorded
#             march of job 27483236's arm picard_loop1 (switch A off, paired step by step), and at every formula step the
#             three arms' completed steps as paid (plain Picard, Picard + NN2, Picard + NN2 + sub-step net) + u_ref
#   2 report  md / csv / png + CAPTIONS.md (fbs_report.py; Newton and RK3 from job 27483236's items)
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/fallback_study/code
FBS="$PY -B $CD/fbs.py"
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
CELLS=$($FBS cells)
[ -n "$CELLS" ] || { echo "== STOP: the cell list is empty"; exit 5; }
echo "== cells: $(echo $CELLS)"
stage run
for c in $CELLS; do
  run $FBS run --out "$OUT" --old "$OLD" --cell "$c" --net "$NET" --expect-sha "$NETSHA" || { echo "== run $c FAILED"; rc=1; }
done
stage report
run $FBS report --out "$OUT" --old "$OLD" || rc=1
echo "== fbs stages rc=$rc  $(date)"
