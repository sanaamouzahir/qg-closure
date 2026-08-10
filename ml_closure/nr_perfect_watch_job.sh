#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-sgs-closure/logs/
# nr_perfect_watch_job.sh -- FINALIZE sidecar for nr_perfect_job.sh.
#
# scripts/sge/CLAUDE.md: a submission chain wires its own LIVE and FINALIZE
# monitors at fire time, and reports a TABLE on completion, never a bare
# "done". The LIVE half is the cron fleet (run_watch_fleet.py over
# watch_registry.json, X1-X6). This is the FINALIZE half: a -hold_jid child
# that runs the SAME watcher once after the work job leaves the queue, so
# the COMPLETE/BROKEN verdict, the digest and the mail are produced at exit
# instead of at the next cron pass.
#
# L009: it re-implements nothing. run_watch.py owns the ladder, the verdict
# and the digest; scan_nans.py owns the L018 gate; this file only sequences
# them. SGE releases a -hold_jid child whatever the parent's exit status, so
# the child's own job is to decide WHY the parent left the queue.
#
# Usage:
#   qsub -q all.q -N <name>_fin -hold_jid <work_job_id> \
#        -v RUN_NAME=...,RUN_DIR=...,TARGET_STEPS=...,NX=256,GRID=coarse \
#        nr_perfect_watch_job.sh
set -u
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env/bin/python

: "${RUN_NAME:?RUN_NAME not set}"
: "${RUN_DIR:?RUN_DIR not set}"
: "${TARGET_STEPS:?TARGET_STEPS not set}"
GRID=${GRID:-coarse}
NX=${NX:-256}
JOB_NAME_WATCH=${JOB_NAME_WATCH:-}

cd "$CODE"
echo "[fin] $JOB_ID $(date -Is) RUN_NAME=$RUN_NAME RUN_DIR=$RUN_DIR"
echo "[fin] payload sha256: $(sha256sum run_watch.py | cut -d' ' -f1)"

# One pass. The work job has already left the queue (that is what released
# this hold), so run_watch takes the X4 branch and rules COMPLETE or BROKEN
# on whether target_steps was reached, writes reports/<run-name>/{status.md,
# summary.md,progress.csv,watch_trace.csv} and spools the mail.
$PY run_watch.py --once \
  --run-name "$RUN_NAME" --run-dir "$RUN_DIR" \
  ${JOB_NAME_WATCH:+--job-name "$JOB_NAME_WATCH"} \
  --scheduler sge --grid "$GRID" --nx "$NX" \
  --target-steps "$TARGET_STEPS" \
  --repo-dir "$ROOT/qg-sgs-closure" || echo "[fin] run_watch rc=$?"

# NOT run here: scan_nans.py --run-gate. It takes npz PATHS and gates on the
# solver's own E/Z state scalars, which this payload does not write (it emits
# progress.csv + stats.npz accumulators, no scalars.csv). Pointing it at this
# arm's stats.npz would gate on keys it does not carry and report a verdict
# about nothing (L014). The non-finite check that DOES apply here is X1 over
# progress.csv, which run_watch just ran. The same absence is why X2's
# S-signature is structurally unavailable for this arm -- run_watch states
# that in status.md itself.

echo "[fin] digest is in $ROOT/qg-sgs-closure/reports/$RUN_NAME/"
echo "[fin] done $(date -Is)"
