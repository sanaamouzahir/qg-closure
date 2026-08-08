#!/bin/bash
# run_watch_autofire.sh -- cron dispatcher for the run watcher fleet.
#
# Every 10 min, one --once pass of ml_closure/run_watch.py over every entry in
# ml_closure/watch_registry.json plus the coarse OOD arms discovered from the
# launcher's own NR_OOD_LAUNCH.json. State lives in
# reports/<run>/.watch_state.json, so a chain of --once passes behaves like one
# resident loop and a terminal run costs microseconds forever after.
#
# Head-node cron, not an SGE job, for two reasons: the ORCD control socket is a
# unix socket owned by a master ssh process ON THIS HOST and cannot be reached
# from a compute node; and cron is the campaign's established non-agent way to
# run head-node work (send_pending, push_digests, nr_ood_autofire,
# sgs_ladder_autofire). All logic lives in the tracked python payload -- this
# file only dispatches (L017: no logic in cron, no heredocs).
set -u

# cron runs a NON-LOGIN shell with a minimal environment: no SGE_ROOT, and a
# PATH without /opt/gridengine/bin/lx-amd64, so qstat/qdel are simply not
# found. The watcher's tri-state guard turns that into "queue unknown" and
# correctly holds every verdict -- which is safe but blind: it could never
# report a completion. Same pattern as push_digests.sh exporting /opt/rocks/bin.
# Exporting PATH alone is NOT enough and the failure is silent-looking: this
# cell runs qmaster on port 536, not SGE's built-in default 6444, so a qstat
# found on PATH but without the cell settings dies with
#   "commlib error: got select error (Connection refused) ... port 6444".
# settings.sh is the canonical bootstrap and sets SGE_QMASTER_PORT/SGE_EXECD_PORT.
export SGE_ROOT=${SGE_ROOT:-/opt/gridengine}
export SGE_CELL=${SGE_CELL:-default}
# settings.sh appends to MANPATH without defaulting it, so it aborts under
# `set -u`. Relax nounset for exactly the source, then restore it.
set +u
[ -r "$SGE_ROOT/$SGE_CELL/common/settings.sh" ] && . "$SGE_ROOT/$SGE_CELL/common/settings.sh"
set -u
export PATH=$SGE_ROOT/bin/lx-amd64:/opt/rocks/bin:${PATH:-/usr/bin:/bin}

ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env/bin/python
LOG=$CODE/logs/run_watch_fleet.log
mkdir -p "$CODE/logs"

# Single-flight: a slow ssh hop must never let two passes overlap and double-qdel.
LOCK=$CODE/logs/.run_watch_fleet.lock
exec 9>"$LOCK" || exit 0
flock -n 9 || exit 0

cd "$CODE" && "$PY" run_watch_fleet.py >> "$LOG" 2>&1

# Keep the log bounded; raw logs never enter the repo (I23a).
if [ -f "$LOG" ] && [ "$(stat -c %s "$LOG")" -gt 20000000 ]; then
    tail -c 5000000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
fi
