#!/bin/bash
#$ -S /bin/bash
# scripts/submit_main_plots_v3.sh -- the MAIN plots of the 1-D v3 full-T results (benchmark/main_plots_v3.py, Sanaa 22 Oct).
# Reads the existing fullT tables only (nothing recomputed); writes PNG only under
#   $R/data/comparators/testing/png/Step1_NoML_Step2_NNcorrection_Step3_NNest_main_plots/{cost_vs_error,cost_vs_M,order,max_dt}/
# captions: $R/data/comparators/testing/md/Step1_NoML_Step2_NNcorrection_Step3_NNest_main_plots/captions.md
# ONE qsub, small: ib.q, 1 slot, no array, no hold, no h_vmem.
# Usage (from the bundle root):
#   bash scripts/submit_main_plots_v3.sh --dry-run     # print the qsub line + the input inventory (python --dry-run)
#   bash scripts/submit_main_plots_v3.sh               # submit
#   R=<root> VENV=<venv> ...                           # defaults below
set -e
R="${R:-/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator}"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
BUNDLE="${HOI_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"
LOGDIR="$R/data/comparators/testing/log"
PY="$VENV/bin/python3"; [ -x "$PY" ] || PY="$(command -v python3)"

if [ "${MODE:-}" = "job" ]; then
  cd "$BUNDLE"
  echo "main_plots_v3: job ${JOB_ID:-?} on $(hostname) $(date)"
  exec "$PY" -m HighOrderIntegration.benchmark.main_plots_v3 --root "$R"
fi

DRY_RUN=0; [ "${1:-}" = "--dry-run" ] && DRY_RUN=1
mkdir -p "$LOGDIR"
Q=(qsub -N hoi_main_plots_v3 -q ib.q -pe smp 1 -o "$LOGDIR/hoi_main_plots_v3.\$JOB_ID.log" -j y -cwd -V
   -v "HOI_BUNDLE=$BUNDLE,VENV=$VENV,R=$R,MODE=job" -terse "$BUNDLE/scripts/submit_main_plots_v3.sh")
echo "qsub line: ${Q[*]}"
if [ $DRY_RUN -eq 1 ]; then
  (cd "$BUNDLE" && "$PY" -m HighOrderIntegration.benchmark.main_plots_v3 --root "$R" --dry-run)
  echo "(dry run: nothing submitted)"; exit 0
fi
ID="$("${Q[@]}")" || { echo "ERROR: qsub refused: $ID" >&2; exit 1; }
echo "submitted: job $ID  (log $LOGDIR/hoi_main_plots_v3.$ID.log)"
