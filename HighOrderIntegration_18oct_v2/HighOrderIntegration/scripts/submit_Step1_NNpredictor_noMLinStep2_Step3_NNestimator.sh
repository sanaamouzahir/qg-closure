#!/bin/bash
#$ -S /bin/bash
# scripts/submit_Step1_NNpredictor_noMLinStep2_Step3_NNestimator.sh -- the v2 performance lock-in (Sanaa, 21 Oct).
# ONE qsub, ONE qstat line: no array (-t), no second job, no -hold_jid. The job holds N slots of one node (-pe smp N, $pe_slots)
# and runs the three stages one after the other; each stage runs N single-threaded tasks at a time (python driver
# HighOrderIntegration.benchmark.nnpred_nnest_runs, pool = $NSLOTS):
#   stage 1  runs    : SANAA5-ML-v2 (NN predictor + NN estimator) and rHEM3-samenode (the exact arm rHEM3, rerun here under its
#                      own name) on T0campaign T1 T2 T3 T3sweep T4 T5 T6 T7; finished settings are skipped (done markers)
#   stage 2  profile : step profiler on every (group, setting, scheme) with rows (8 comparators, rHEM3, SANAA5-num, the two
#                      arms); finished ones are skipped; then combine per group
#   stage 3  plots   : F-E / F-M / order / F-D + tables for every scheme, testing/{png,pdf,csv,md}/<RUN>/<group>/
# Usage (from anywhere; the job works from the bundle root):
#   bash scripts/submit_Step1_NNpredictor_noMLinStep2_Step3_NNestimator.sh --dry-run      # print the ONE qsub line, submit nothing
#   bash scripts/submit_Step1_NNpredictor_noMLinStep2_Step3_NNestimator.sh                # submit: stages 1, 2, 3 in one job
#   ... --stage 2           rerun one stage only (still ONE qsub); --stage 2,3 also works
#   ... --slots 24 --pe smp --queue ib.q        (defaults; ibamd.q is refused; -l h_vmem only with --vmem 8G)
#   ... --arms SANAA5-ML-v2,rHEM3-samenode      (default; optional extra arms mlEst, mlPred, off)
#   ... --groups T1,T2  --repeats 10 --warm 8   (profiler repeats / warm-up steps, defaults 10 / 8)
#   VENV=<venv> ...                             (default the qg-env of the comparator jobs)
# Logs: data/comparators/testing/log/<RUN>/<RUN>.<job>.log (the job) and data/comparators/testing/log/<RUN>/<stage>/<task>.log.
set -e
RUN=Step1_NNpredictor_noMLinStep2_Step3_NNestimator
BUNDLE="${HOI_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"
DRIVER=HighOrderIntegration.benchmark.nnpred_nnest_runs
# ---------------------------------------------------------------- job side (run by SGE)
if [ "${MODE:-}" = job ]; then
  THREADS=1
  source "$BUNDLE/scripts/env.sh"                 # cd to the bundle, HOI_* paths, threads 1, commit, venv
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export HOI_MODELS="$BUNDLE/models"; unset HOI_NET_MAP
  POOL="${NSLOTS:-${SLOTS:-1}}"
  hoi_banner "MODE=$MODE" "stages=$STAGES" "pool=$POOL (NSLOTS=${NSLOTS:-unset})" "arms=$ARMS" "groups=${GROUPS_SEL:-all}" "HOI_MODELS=$HOI_MODELS"
  echo "sha256 $(sha256sum "$BUNDLE/scripts/submit_$RUN.sh" 2>/dev/null | cut -c1-64) scripts/submit_$RUN.sh"
  A=(run --stages "$STAGES" --pool "$POOL" --arms "$ARMS" --repeats "${REPEATS:-10}" --warm "${WARM:-8}")
  [ -n "${GROUPS_SEL:-}" ] && A+=(--groups "$GROUPS_SEL")
  set +e
  "$PYTHON" -m $DRIVER "${A[@]}"; RC=$?
  echo "done: $(date -u '+%Y-%m-%dT%H:%M:%SZ') exit=$RC"; exit $RC
fi
# ---------------------------------------------------------------- submitter (run by hand)
QUEUE="${QUEUE:-ib.q}"; PE="${PE:-smp}"; SLOTS="${SLOTS:-24}"; VMEM="${VMEM:-}"; STAGES="1,2,3"; DRY_RUN=0
ARMS="${ARMS:-SANAA5-ML-v2,rHEM3-samenode}"; GROUPS_SEL="${GROUPS_SEL:-}"; REPEATS="${REPEATS:-10}"; WARM="${WARM:-8}"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
usage() { sed -n '3,20p' "$0" | sed 's/^# \{0,1\}//'; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --stage|--stages) STAGES="$2"; shift 2 ;;
    --slots)   SLOTS="$2"; shift 2 ;;
    --pe)      PE="$2"; shift 2 ;;
    --queue)   QUEUE="$2"; shift 2 ;;
    --vmem)    VMEM="$2"; shift 2 ;;
    --arms)    ARMS="$2"; shift 2 ;;
    --groups)  GROUPS_SEL="$2"; shift 2 ;;
    --repeats) REPEATS="$2"; shift 2 ;;
    --warm)    WARM="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
case "$QUEUE" in *ibamd.q*) echo "ERROR: ibamd.q is not allowed" >&2; exit 2 ;; esac
case "$STAGES" in *[!123,]*|'') echo "ERROR: --stage takes 1, 2, 3 or a list such as 2,3" >&2; exit 2 ;; esac
case "$SLOTS" in ''|*[!0-9]*|0) echo "ERROR: --slots must be a positive integer" >&2; exit 2 ;; esac
[ -f "$VENV/bin/activate" ] || { echo "ERROR: VENV='$VENV' has no bin/activate" >&2; exit 2; }
SELF="$BUNDLE/scripts/submit_$RUN.sh"
for f in "$SELF" "$BUNDLE/scripts/env.sh" "$BUNDLE/DEPLOYED_COMMIT.txt" \
         "$BUNDLE/HighOrderIntegration/benchmark/nnpred_nnest_runs.py" "$BUNDLE/HighOrderIntegration/benchmark/perf_plots.py" \
         "$BUNDLE/HighOrderIntegration/benchmark/step_profile.py"; do
  [ -f "$f" ] || { echo "ERROR: $f is missing" >&2; exit 2; }
  if grep -q $'\r' "$f"; then echo "ERROR: $f has CRLF line endings (run: sed -i 's/\r\$//' $f)" >&2; exit 2; fi
done
for f in "$BUNDLE/models/estimator3_v2/weights.pkl" "$BUNDLE/models/predictor3_v2/weights.pkl"; do
  [ -f "$f" ] || { echo "ERROR: $f is missing (the SANAA5-ML-v2 nets)" >&2; exit 2; }
done
# arms / groups checked now (stdlib import only), not after the queue wait
( cd "$BUNDLE" && "$VENV/bin/python" -c 'import sys; from HighOrderIntegration.benchmark import nnpred_nnest_runs as D; D._arms(sys.argv[1]); D._groups(sys.argv[2] or None)' "$ARMS" "$GROUPS_SEL" ) \
  || { echo "ERROR: --arms '$ARMS' / --groups '$GROUPS_SEL' rejected (see above)" >&2; exit 2; }
LOGDIR="$BUNDLE/data/comparators/testing/log/$RUN"
MEM=(); [ -n "$VMEM" ] && MEM=(-l "h_vmem=$VMEM")
# qsub -v splits on commas: the lists travel with ':' separators (the driver splits on ',', ':' and spaces)
VARS="HOI_BUNDLE=$BUNDLE,VENV=$VENV,THREADS=1,MODE=job,STAGES=${STAGES//,/:},ARMS=${ARMS//,/:},GROUPS_SEL=${GROUPS_SEL//,/:},REPEATS=$REPEATS,WARM=$WARM,SLOTS=$SLOTS"
Q=(qsub -N "$RUN" -pe "$PE" "$SLOTS" -q "$QUEUE" "${MEM[@]}" -o "$LOGDIR/$RUN.\$JOB_ID.log" -j y -cwd -V -v "$VARS" -terse "$SELF")
# the ONE-job rule (Sanaa, 21 Oct): no array, no hold, exactly one qsub in this file's submit path
case " ${Q[*]} " in *" -t "*|*" -hold_jid "*) echo "ERROR: internal: the qsub line has -t or -hold_jid" >&2; exit 3 ;; esac
# exactly one qsub call: counted in THIS shell (not in a $(...) subshell) before the call is made
NQSUB=0
count_qsub() { NQSUB=$((NQSUB + 1)); [ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: qsub call number $NQSUB (exactly 1 allowed)" >&2; exit 3; }; }
echo "=================================================================="
echo "$RUN  (ONE job, one qstat line)"
echo "  bundle   : $BUNDLE   commit $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt")"
echo "  stages   : $STAGES   (1 runs: arms $ARMS on ${GROUPS_SEL:-every test group}; 2 profile + combine; 3 plots)"
echo "  slots    : -pe $PE $SLOTS on $QUEUE (pool of $SLOTS single-threaded tasks)"
echo "  memory   : ${VMEM:+h_vmem=$VMEM}${VMEM:-not requested (queue default)}"
echo "  profiler : repeats $REPEATS, warm $WARM"
echo "  venv     : $VENV"
echo "  logs     : $LOGDIR/"
echo "=================================================================="
cd "$BUNDLE"
echo "${Q[*]}"
if [ "$DRY_RUN" = 1 ]; then
  echo "(dry run: nothing submitted; qsub calls that would be made: 1)"
  exit 0
fi
mkdir -p "$LOGDIR"
count_qsub
OUT="$("${Q[@]}")" || { echo "ERROR: qsub refused the job: $OUT" >&2; exit 1; }
[ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: $NQSUB qsub calls" >&2; exit 3; }
ID="$(echo "$OUT" | head -1 | cut -d. -f1)"
case "$ID" in ''|*[!0-9]*) echo "ERROR: qsub returned no job id: $OUT" >&2; exit 1 ;; esac
cat <<EOF
submitted: job $ID  (qsub calls made: 1)
Watch:   qstat -u \$USER        tail -f $LOGDIR/$RUN.$ID.log
Results: $BUNDLE/data/comparators/testing/png/$RUN/<group>/   (csv/, pdf/, md/ the same; profiles csv/step_profile/)
EOF
echo "JOBID $RUN $ID"
