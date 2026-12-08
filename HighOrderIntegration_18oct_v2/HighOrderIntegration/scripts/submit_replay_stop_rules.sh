#!/bin/bash
#$ -S /bin/bash
# scripts/submit_replay_stop_rules.sh -- OFFLINE replay of the candidate stop / fallback-trigger rules on the per-pass trace of
# the NN2 stop-rule job (benchmark/replay_stop_rules.py). Pure reduction of <trace>/csv/{passes,rates,steps,runs}.csv: no
# simulation, no model, no torch. ONE qsub, small: ib.q, 1 slot, no array, no hold, no h_vmem (never ibamd.q).
# Usage (from the bundle root):
#   bash scripts/submit_replay_stop_rules.sh --dry-run          # print the qsub line + run the laptop self-test (synthetic trace)
#   bash scripts/submit_replay_stop_rules.sh                    # submit
#   TRACE=<dir> OUT=<dir> R=<root> VENV=<venv> ...              # defaults below (TRACE = the stage-2 output of submit_nn2only_trace.sh)
set -e
R="${R:-/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator}"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
BUNDLE="${HOI_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest
TRACE="${TRACE:-$BUNDLE/data/comparators/testing/stop_trace/$RUN/NN2only_trace}"
OUT="${OUT:-$TRACE/replay}"
LOGDIR="$R/data/comparators/testing/log"
PY="$VENV/bin/python3"
if [ ! -x "$PY" ]; then PY="$(command -v python3)"; "$PY" -c 'import sys' >/dev/null 2>&1 || PY="$(command -v python)"; fi    # laptop: the Windows python3 alias is not a python

if [ "${MODE:-}" = "job" ]; then
  cd "$BUNDLE"
  echo "replay_stop_rules: job ${JOB_ID:-?} on $(hostname) $(date)  trace=$TRACE out=$OUT"
  exec "$PY" -m HighOrderIntegration.benchmark.replay_stop_rules --trace "$TRACE" --out "$OUT"
fi

DRY_RUN=0; [ "${1:-}" = "--dry-run" ] && DRY_RUN=1
mkdir -p "$LOGDIR"
Q=(qsub -N hoi_replay_stop_rules -q ib.q -pe smp 1 -o "$LOGDIR/hoi_replay_stop_rules.\$JOB_ID.log" -j y -cwd -V
   -v "HOI_BUNDLE=$BUNDLE,VENV=$VENV,R=$R,TRACE=$TRACE,OUT=$OUT,MODE=job" -terse "$BUNDLE/scripts/submit_replay_stop_rules.sh")
echo "qsub line: ${Q[*]}"
if [ $DRY_RUN -eq 1 ]; then
  [ -f "$TRACE/csv/passes.csv" ] && echo "trace found: $TRACE/csv/passes.csv" || echo "trace NOT found yet: $TRACE/csv/passes.csv (the stage-2 trace job has not written it)"
  (cd "$BUNDLE" && "$PY" -m HighOrderIntegration.benchmark.replay_stop_rules --selftest --out "${TMPDIR:-/tmp}/replay_selftest_$$")
  echo "(dry run: nothing submitted)"; exit 0
fi
[ -f "$TRACE/csv/passes.csv" ] || { echo "ERROR: no trace at $TRACE/csv/passes.csv" >&2; exit 2; }
ID="$("${Q[@]}")" || { echo "ERROR: qsub refused: $ID" >&2; exit 1; }
echo "submitted: job $ID  (log $LOGDIR/hoi_replay_stop_rules.$ID.log)"
