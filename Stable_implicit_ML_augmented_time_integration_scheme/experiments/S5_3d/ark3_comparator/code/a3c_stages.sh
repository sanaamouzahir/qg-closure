#!/bin/bash
# a3c_stages.sh -- the ONE job of the 3-D ARK3 comparator (spec experiments/S5_3d/spec/ARK3_COMPARATOR_3D_spec.md v2),
# sourced by a3c.slurm after its sha gates (PY, D, OUT, OLDF, OLDH, FB, NET, NETSHA set there).  No python heredocs (L017).
# Three INDEPENDENT parts: a failed item / case / cell is logged and the next one runs; every item resumes on requeue
# (finished rows / items / march records are skipped).  ARK3 gate: Sanaa lifted it on 1 Nov (C3D_ARK3_RULED=1 + --allow-ark3).
# ORDER (Sanaa 1 Nov): C first, then A, then B.
#   C  halves    per high-q cell: job 27483236's recorded march, eight arms of the fallback (ramp / halves x net in the
#                pieces, + S1 / S2 starts on arm 4; the start diagnostic D on arm 4's pieces)
#   A  fullt     per case (one process each): the ARK3 ladder (pre-registered fixed rungs + the extension rule) over the
#                whole window of job 27564772
#   B  perstep   per high-q cell: the same march, at every formula step u_ref + the ARK3 sub-step ladder; then the RK3
#                stability probe (2.5, 3, 4, 6 h_RK3) on the strong / weak heater and the hot bump
#   R  report    (no jax) md / csv / png + CAPTIONS.md
set -u
DRY=${DRYRUN:-}
run() { echo "== RUN $*"; [ -n "$DRY" ] && return 0; "$@" & local p=$!; wait $p; return $?; }
trap 'echo "== time limit near ($(date)): requeue job ${SLURM_JOB_ID:-none}"; scontrol requeue "${SLURM_JOB_ID:?}"; exit 0' USR1
CD=$D/experiments/S5_3d/ark3_comparator/code
A3C="$PY -B $CD/a3c.py"
export C3D_ARK3_RULED=1
echo "== ARK3 gate: lifted by Sanaa on 1 Nov 2026 (spec ARK3_COMPARATOR_3D v2 section 0): C3D_ARK3_RULED=1, --allow-ark3"
[ -n "$DRY" ] || mkdir -p "$OUT/log"
rc=0
stage() { echo "== STAGE $1  $(date)"; }
CASES=$($A3C cases)
CELLS=$($A3C cells)
CONDCELLS=$($A3C condcells)
[ -n "$CASES" ] && [ -n "$CELLS" ] || { echo "== STOP: empty case / cell list"; exit 5; }
echo "== cases: $(echo $CASES)   cells: $(echo $CELLS)"
$A3C plan
echo "== ORDER (Sanaa 1 Nov): C halves -> A full-T ARK3 ladders (+ conduction cells) -> B per-step ARK3 + RK3 stability probe + conduction-cell RK3 ladders -> report"
echo "== parts are independent: a failed item / case / cell is logged and the next one runs; ended parts are skipped"
stage "C halves (six fallback arms + S1 / S2, start diagnostic D on arm 4)"
for c in $CELLS; do
  run $A3C halves --out "$OUT" --old "$OLDH" --cell "$c" --net "$NET" --expect-sha "$NETSHA" || { echo "== C $c: failed / not paired (see its march record)"; rc=1; }
done
stage "A full-T ARK3 ladders (5 full-T cases, then the 3 conduction-sweep cells)"
for c in $CASES; do
  run $A3C fullt --out "$OUT" --case "$c" --method ark3 --old-fullt "$OLDF" --repeats 3 --allow-ark3 || { echo "== A ark3 $c: an item failed or refused"; rc=1; }
done
for c in $CONDCELLS; do
  run $A3C cond --out "$OUT" --cell "$c" --method ark3 --cond-root "$COND" --repeats 3 --allow-ark3 || { echo "== A cond ark3 $c: an item failed or refused"; rc=1; }
done
stage "B per-step ARK3"
for c in $CELLS; do
  run $A3C perstep --out "$OUT" --old "$OLDH" --cell "$c" --net "$NET" --expect-sha "$NETSHA" --allow-ark3 || { echo "== B $c: failed / not paired"; rc=1; }
done
stage "B RK3 stability probe"
for c in H1_64 Q1a_64 HOT_64; do
  run $A3C fullt --out "$OUT" --case "$c" --method rk3probe --repeats 3 || { echo "== B rk3probe $c: an item failed"; rc=1; }
done
for c in $CONDCELLS; do
  run $A3C cond --out "$OUT" --cell "$c" --method rk3 --cond-root "$COND" --repeats 3 || { echo "== B cond rk3 $c: failed"; rc=1; }
done
stage report
run $A3C report --out "$OUT" --old-fullt "$OLDF" --old "$OLDH" --fb "$FB" --cond-root "$COND" || { echo "== report: rows without an ok cost (see the tables)"; rc=1; }
echo "== a3c stages rc=$rc  $(date)"
