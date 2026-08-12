#!/bin/bash
# nr_ood_autofire.sh -- cron dispatcher for the OOD coarse-arm launcher.
#
# Fires the two mseas coarse arms (LES no-closure + Hou-Li, and SMAG
# C_s 0.15 + Hou-Li, both on the ruled j32 convention) for
# FPCape-const_short and FPSub-sail_6000 the moment each member's
# refiltered product lands AND passes every gate in nr_ood_launch.py
# (product quiescent + complete + finite; -lrs BC with the left
# absorbing strip; AB2 stability number S < 1; >= 20 shedding periods
# available). It submits each member exactly once (marker file) and is a
# millisecond no-op before the product exists and after the arms are in.
#
# Same shape as sgs_ladder_autofire.sh (the campaign's autofire
# precedent). All logic lives in the TRACKED python payload -- this file
# only dispatches (L017: no logic in cron, no heredocs).
set -u
# --- SGE bootstrap (cron runs a non-login shell: no SGE_ROOT, PATH lacks
# /opt/gridengine/bin/lx-amd64, and this cell runs qmaster on port 536 not
# the built-in 6444, so PATH alone is not enough and qsub fails looking
# like a queue error). Same block as run_watch_autofire.sh, which is
# verified working under a true `env -i` cron environment.
export SGE_ROOT=${SGE_ROOT:-/opt/gridengine}
export SGE_CELL=${SGE_CELL:-default}
# settings.sh appends to MANPATH without defaulting it -> aborts under set -u
set +u
[ -r "$SGE_ROOT/$SGE_CELL/common/settings.sh" ] && . "$SGE_ROOT/$SGE_CELL/common/settings.sh"
set -u
export PATH=$SGE_ROOT/bin/lx-amd64:/opt/rocks/bin:${PATH:-/usr/bin:/bin}
export USER=${USER:-$(id -un)}
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python
LOG=$CODE/logs/nr_ood_launch.log
mkdir -p "$CODE/logs"
cd "$CODE" && "$PY" nr_ood_launch.py >> "$LOG" 2>&1
