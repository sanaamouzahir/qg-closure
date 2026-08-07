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
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python
LOG=$CODE/logs/nr_ood_launch.log
mkdir -p "$CODE/logs"
cd "$CODE" && "$PY" nr_ood_launch.py >> "$LOG" 2>&1
