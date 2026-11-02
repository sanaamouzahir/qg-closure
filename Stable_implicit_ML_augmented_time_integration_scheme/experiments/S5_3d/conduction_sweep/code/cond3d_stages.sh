#!/bin/bash
# cond3d_stages.sh -- the ONE job of the 3-D conduction sweep (spec experiments/S5_3d/spec/CONDUCTION_SWEEP_3D_spec.md v1),
# sourced by cond3d.slurm after its sha gates (PY, D, OUT, NET set there).  No python heredocs (L017).  Every stage
# resumes (complete-stamped records are skipped); a failed stage is logged and the next one runs.
#   1 base     per cell (F = 1, 4 first, then 16): spin-up to t0, rebuilt context, h_RK3(t0), prices, reference, RK3 ladder
#   2 picard   plain Picard (g7 rules) over the window, every rung, per cell
#   3 nn2      Picard + the in-loop NN2 (sha verified), every rung, per cell
#   4 newton   full-Jacobian Newton, F = 1 and 4, the two smallest dt (the trim candidate: last)
#   5 report   tables, checks, figures
# Trim switches (the launcher sets them only if the supervisor trims): COND3D_SKIP_NEWTON=1, COND3D_SKIP_CELLS="TGV:16".
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/conduction_sweep/code
K3="$PY -B $CD/cond3d.py"
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
CELLS=$($K3 cells)
[ -n "$CELLS" ] || { echo "== STOP: the cell list is empty"; exit 5; }
SKIP=" ${COND3D_SKIP_CELLS:-} "
ORDERED=""
for F in 1 4 16; do for c in $CELLS; do case "$c" in *:$F) case "$SKIP" in *" $c "*) echo "== SKIP cell $c (trim)";; *) ORDERED="$ORDERED $c";; esac;; esac; done; done
echo "== cells: $ORDERED"
stage base
for c in $ORDERED; do run $K3 base --out "$OUT" --cell "$c" --net "$NET" || { echo "== base $c FAILED"; rc=1; }; done
stage picard
for c in $ORDERED; do run $K3 march --out "$OUT" --cell "$c" --arm picard || { echo "== picard $c FAILED"; rc=1; }; done
stage nn2
for c in $ORDERED; do run $K3 march --out "$OUT" --cell "$c" --arm nn2 --net "$NET" || { echo "== nn2 $c FAILED"; rc=1; }; done
if [ -n "${COND3D_SKIP_NEWTON:-}" ]; then
  echo "== SKIP newton (trim)"
else
  stage newton
  for c in $ORDERED; do case "$c" in *:16) ;; *) run $K3 march --out "$OUT" --cell "$c" --arm newton || { echo "== newton $c FAILED"; rc=1; };; esac; done
fi
stage report
run $K3 report --out "$OUT" || rc=1
echo "== cond3d stages rc=$rc  $(date)"
