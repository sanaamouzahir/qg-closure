#!/bin/bash
#$ -S /bin/bash
# scripts/submit_recost_old_bigM.sh -- recost lane (Sanaa 21 Oct): re-cost the PREVIOUS testing groups' big-M cells (M >= 512,
# fixed-dt ladders; T7 adaptive excluded) under the cost-v1 currencies (Cmeas = exact ledger counts x (family, M) price tables,
# + wall: 1 discarded warm-up + 3 timed, median). Comparators + the v2 arms SANAA5-ML-v2 / rHEM3-samenode. References REUSED
# only (HOI_REF_NOBUILD=1: a setting without a cache file is skipped + listed, never built). ONE qsub, ONE qstat line: no
# array, no second job, no -hold_jid. One CPU job on ib.q holding N slots of one node (-pe smp N).
#   stage -1 gate   : import gate (benchmark/import_gate.py: static import closure + import of every module); fatal on failure.
#   stage 0 prices  : ALONE, sequential, before any pool: recost_old_bigM prices. Tables already in OUT/prices kept; tables in
#                     the shared dir (job 1903655's) byte-COPIED (sha256 recorded); missing ones measured; SANAA5-ML-v2 nn/feat
#                     keys appended to the OUT copies only. The shared tables are read-only. A failed stage 0 => no pool.
#   stage 1 runs    : recost_old_bigM runs --pool N: one task per (group, setting, scheme), single-threaded, heaviest first.
#   stage 2 summary : recost_old_bigM_summary: per-cell tables (nothing pooled), ML-v2/rHEM3-samenode ratios in Cmeas and wall,
#                     old-vs-new side by side (old rows read-only), Cmeas / wall plots. No C_1 / C_5 / costm / declared columns.
# Refuses to submit while job 1903655 is in qstat (Sanaa submits after it ends); --ignore-running-check overrides.
# Usage (from anywhere; the job works from the bundle root):
#   bash scripts/submit_recost_old_bigM.sh --nslots 24 --dry-run    # the ONE qsub line + the stage plan + the planner
#   bash scripts/submit_recost_old_bigM.sh --nslots 24              # submit
#   ... --nslots N               REQUIRED: -pe smp N and the pool size
#   ... --groups T0campaign,T1,T2,T3,T3sweep,T4,T5,T6     (default: all previous testing groups; T7 refused)
#   ... --schemes 'ARK3 ARK3-NI ETDRK4 EXPRB43 ROS3P SDIRK3 BDF4 SSPRK3 rHEM3 SANAA5-num'   (default: the 10 comparators)
#   ... --arms SANAA5-ML-v2,rHEM3-samenode                 (default; the v2 arms)
#   ... --M 512,1024,2048,4096   (default; every M >= 512)
#   ... --stage all|prices|runs|summary   (default all)   --pe smp --queue ib.q (ibamd.q refused; no h_vmem)
#   ... --ignore-running-check   submit even if job 1903655 is still in qstat
#   VENV=<venv> ...              (default /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env)
# Results: $BUNDLE/data/comparators/testing/Step1_NNpredictor_noMLinStep2_Step3_NNestimator_cost_v1_previous_testing/
#          {results,prices,csv,json,png,pdf,log}/   (never the old rows, never the 1903655 folders)
set -e
RUN=Step1_NNpredictor_noMLinStep2_Step3_NNestimator_cost_v1_previous_testing
NAME="submit_recost_old_bigM.sh"
JOBNAME=recost_old_bigM
BUNDLE="${HOI_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"
SELF="$BUNDLE/scripts/$NAME"
MOD="HighOrderIntegration.benchmark.recost_old_bigM"
SUMMOD="HighOrderIntegration.benchmark.recost_old_bigM_summary"
OLD_ROOT="$BUNDLE/data/comparators"
SHARED_PRICE_DIR="$BUNDLE/data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest/prices"
OUT="$BUNDLE/data/comparators/testing/$RUN"
LOGDIR="$OUT/log"
RUNNING_JOB=1903655
# the output folders of job 1903655 (never written by this job)
FORBIDDEN_OUT="$OLD_ROOT
$BUNDLE/data/comparators/testing
$BUNDLE/data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest
$BUNDLE/data/comparators/testing/cost_v1_comparators_and_v2"
DEFAULT_GROUPS='T0campaign,T1,T2,T3,T3sweep,T4,T5,T6'
DEFAULT_SCHEMES='ARK3 ARK3-NI ETDRK4 EXPRB43 ROS3P SDIRK3 BDF4 SSPRK3 rHEM3 SANAA5-num'
DEFAULT_ARMS='SANAA5-ML-v2,rHEM3-samenode'
PYFILES="HighOrderIntegration/benchmark/recost_old_bigM.py HighOrderIntegration/benchmark/recost_old_bigM_summary.py
HighOrderIntegration/benchmark/nnpred_nnest_runs.py HighOrderIntegration/benchmark/recost_v2_fullT.py
HighOrderIntegration/ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/comparators.py HighOrderIntegration/ml/training/splits.py
HighOrderIntegration/benchmark/group.py HighOrderIntegration/benchmark/ledger.py HighOrderIntegration/benchmark/prices.py
HighOrderIntegration/benchmark/refcache.py HighOrderIntegration/benchmark/perf_plots.py HighOrderIntegration/benchmark/import_gate.py
HighOrderIntegration/integrators/base.py HighOrderIntegration/integrators/sanaa/rhem3.py HighOrderIntegration/integrators/registry.py
HighOrderIntegration/paths.py"

die() { echo "ERROR: $*" >&2; exit 2; }
# stage(-1) IMPORT GATE: import every package module the job can reach (MODULES of benchmark/import_gate.py = the static import
# closure, lazy imports included) before any stage. Job side: any failure is fatal. Dry run: a missing torch is a warning only.
import_gate() {   # $1 python, $2 job|dry
  local py="$1" opt=""
  [ -f "$BUNDLE/HighOrderIntegration/benchmark/import_gate.py" ] || die "stage(-1) import gate: HighOrderIntegration/benchmark/import_gate.py is missing from $BUNDLE"
  [ "$2" = dry ] && opt="--torch-optional"
  echo "---------------- stage(-1) import gate: $py -m HighOrderIntegration.benchmark.import_gate $opt"
  ( cd "$BUNDLE" && HOI_PY_TARGET="${HOI_PY_TARGET:-3.11}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg "$py" -m HighOrderIntegration.benchmark.import_gate $opt ) \
    || die "stage(-1) import gate FAILED (the failing module is named above): no stage is started"
}
gate_python() {   # dry run: the venv python, else the first working python here (with a warning)
  local c
  for c in "$VENV/bin/python3" "$VENV/bin/python"; do [ -x "$c" ] && { echo "$c"; return 0; }; done
  for c in "${PYTHON:-}" python3 python; do
    [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys' >/dev/null 2>&1 && {
      echo "WARNING: venv python not found under '$VENV': the import gate runs with $(command -v "$c") (dry run only)" >&2; echo "$c"; return 0; }
  done
  return 1
}
enc() { printf '%s' "$1" | od -An -v -tx1 | tr -d ' \n'; }
dec() { local h="$1" out="" c i; for ((i = 0; i < ${#h}; i += 2)); do printf -v c '%b' "\\x${h:i:2}"; out="$out$c"; done; printf '%s' "$out"; }
CR=$'\r'
crlf_check() {
  local bad
  grep -qU "$CR" "$SELF" && die "$SELF has CRLF line endings (run: sed -i 's/\r\$//' $SELF)"
  bad="$(grep -rlIU --include='*.py' "$CR" "$BUNDLE/HighOrderIntegration" 2>/dev/null | head -20 || true)"
  [ -z "$bad" ] || die "CRLF line endings in: $bad"
}
canon() { local p="${1%/}"; while [ "${p%/}" != "$p" ]; do p="${p%/}"; done; printf '%s' "$p"; }
check_out() {   # OUT never the old rows root nor a 1903655 output folder
  local o f; o="$(canon "$OUT")"
  [ "$(canon "$OUT/results")" != "$(canon "$OLD_ROOT")" ] || die "OUT/results is the old rows root $OLD_ROOT"
  while IFS= read -r f; do [ -n "$f" ] && [ "$o" = "$(canon "$f")" ] && die "OUT=$OUT is a forbidden output folder (old rows / job $RUNNING_JOB)"; done <<< "$FORBIDDEN_OUT"
  case "$o/" in "$(canon "$SHARED_PRICE_DIR")/"*) die "OUT=$OUT is inside the shared price dir" ;; esac
  case "$(canon "$SHARED_PRICE_DIR")/" in "$o/"*) die "OUT=$OUT contains the shared price dir" ;; esac
  return 0
}
check_args() {
  local m s g reg="$BUNDLE/HighOrderIntegration/integrators/registry.py"
  [[ "$MS" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "--M takes a comma list of integers, e.g. 512,1024"
  for m in ${MS//,/ }; do [ $((10#$m)) -ge 512 ] || die "--M $m: every M must be >= 512"; done
  [[ "$GROUPS_" =~ ^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$ ]] || die "--groups takes a comma list, e.g. T3,T3sweep"
  for g in ${GROUPS_//,/ }; do case "$g" in T7|T7*) die "--groups: $g (adaptive) is refused" ;; esac; done
  [ -n "${SCHEMES// /}" ] || die "--schemes is empty"
  [[ "$ARMS" =~ ^[A-Za-z0-9_.+-]+(,[A-Za-z0-9_.+-]+)*$ ]] || die "--arms takes a comma list, e.g. SANAA5-ML-v2,rHEM3-samenode"
  for s in $SCHEMES ${ARMS//,/ }; do
    [[ "$s" =~ ^[A-Za-z0-9_.+-]+$ ]] || die "scheme '$s' is not a plain name"
    [ "$s" = rHEM3-samenode ] && continue            # alias of rHEM3, registered by nnpred_nnest_runs `exec`
    [ ! -f "$reg" ] || grep -Eq "['\"]$s['\"]" "$reg" || die "scheme '$s' is not in $reg"
  done
  case "$STAGE" in all|prices|runs|summary) ;; *) die "--stage must be all, prices, runs or summary (got '$STAGE')" ;; esac
  check_out
}
# the stage commands (shared by --dry-run and the job)
stage_plan() {   # python pool
  local py="$1" pool="$2"
  STAGE_NAMES=(); STAGE_CMDS=()
  local SEL=(--groups "$GROUPS_" --schemes "$SCHEMES" --arms "$ARMS" --M "$MS")
  add() { STAGE_NAMES+=("$1"); shift; STAGE_CMDS+=("$(printf '%q ' "$@")"); }
  if [ "$STAGE" = all ] || [ "$STAGE" = prices ]; then
    add "0 prices: copy shared / measure missing / nn-feat keys (alone)" "$py" -m "$MOD" prices --out "$OUT" --price-src "$SHARED_PRICE_DIR" "${SEL[@]}"
  fi
  if [ "$STAGE" = all ] || [ "$STAGE" = runs ]; then
    add "1 runs (pool $pool)" "$py" -m "$MOD" runs --out "$OUT" --pool "$pool" "${SEL[@]}"
  fi
  if [ "$STAGE" = all ] || [ "$STAGE" = summary ]; then
    add "2 summary + plots" "$py" -m "$SUMMOD" --out "$OUT" --old-root "$OLD_ROOT" --groups "$GROUPS_"
  fi
  return 0
}

# ---------------------------------------------------------------- job side (run by SGE)
if [ "${MODE:-}" = job ]; then
  MS="$(dec "${MS_HEX:-}")"; GROUPS_="$(dec "${GROUPS_HEX:-}")"; SCHEMES="$(dec "${SCHEMES_HEX:-}")"; ARMS="$(dec "${ARMS_HEX:-}")"; STAGE="${STAGE:-all}"
  [ -n "$MS" ] && [ -n "$GROUPS_" ] && [ -n "$SCHEMES" ] && [ -n "$ARMS" ] || die "job started without MS_HEX / GROUPS_HEX / SCHEMES_HEX / ARMS_HEX"
  THREADS=1
  unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP HOI_RERUN_MMIN HOI_TIMING_REPEATS HOI_TIMING_WARMUP HOI_PRICE_DIR HOI_PRICE_FAMILY_KEY
  source "$BUNDLE/scripts/env.sh"                 # cd to the bundle, HOI_* paths, threads 1, commit, venv, $PYTHON
  unset HOI_REF_INLINE
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export HOI_REF_DIR="$BUNDLE/data/benchmark/references" HOI_REF_NOBUILD=1
  export HOI_MODELS="$BUNDLE/models"
  export HOI_RESULTS="$OUT/results"               # never the old rows ($OLD_ROOT); the driver sets it per task too
  PYTHON="${PYTHON:-python3}"; export PYTHON
  crlf_check; check_args
  POOL="${NSLOTS:-${SLOTS:-1}}"
  hoi_banner "MODE=$MODE run=$RUN" "M=$MS groups=$GROUPS_" "schemes=$SCHEMES arms=$ARMS" "pool=$POOL (NSLOTS=${NSLOTS:-unset})" \
             "stage=$STAGE" "shared price dir (read-only)=$SHARED_PRICE_DIR" "out=$OUT" "HOI_MODELS=$HOI_MODELS HOI_REF_NOBUILD=$HOI_REF_NOBUILD"
  mkdir -p "$OUT/json" "$LOGDIR"
  echo "script   : sha256 $(sha256sum "$SELF" | cut -c1-64) $SELF (bundle copy); $(sha256sum "$0" | cut -c1-64) $0 (spooled copy)"
  echo "sha256 of the files the job runs:"; (cd "$BUNDLE" && sha256sum $PYFILES) | sed 's/^/  /'
  import_gate "$PYTHON" job            # stage(-1): before stage 0
  stage_plan "$PYTHON" "$POOL"
  rc=0
  for i in "${!STAGE_NAMES[@]}"; do
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage ${STAGE_NAMES[$i]}"; echo "+ ${STAGE_CMDS[$i]}"
    set +e; eval "${STAGE_CMDS[$i]}"; r=$?; set -e
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage ${STAGE_NAMES[$i]} exit=$r"
    if [ "$r" -ne 0 ]; then
      rc=$r
      case "${STAGE_NAMES[$i]}" in 0*) echo "stage 0 failed: no pool is started"; break ;; esac      # no run without its prices
    fi
  done
  echo "done: $(date -u '+%Y-%m-%dT%H:%M:%SZ') exit=$rc  results: $OUT/{csv,json,png,pdf}/"; exit $rc
fi

# ---------------------------------------------------------------- submitter (run by hand)
QUEUE="${QUEUE:-ib.q}"; PE="${PE:-smp}"; NSLOTS_ARG=""; DRY_RUN=0; IGNORE_RUNNING=0
MS="512,1024,2048,4096"; GROUPS_="$DEFAULT_GROUPS"; SCHEMES="$DEFAULT_SCHEMES"; ARMS="$DEFAULT_ARMS"; STAGE=all
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
usage() { sed -n '3,28p' "$0" | sed 's/^# \{0,1\}//'; }
need() { [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs a value"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)   DRY_RUN=1; shift ;;
    --nslots)    need "$@"; NSLOTS_ARG="$2"; shift 2 ;;
    --M)         need "$@"; MS="$2"; shift 2 ;;
    --groups)    need "$@"; GROUPS_="$2"; shift 2 ;;
    --schemes)   need "$@"; SCHEMES="${2//,/ }"; shift 2 ;;
    --arms)      need "$@"; ARMS="${2// /,}"; shift 2 ;;
    --stage)     need "$@"; STAGE="$2"; shift 2 ;;
    --pe)        need "$@"; PE="$2"; shift 2 ;;
    --queue)     need "$@"; QUEUE="$2"; shift 2 ;;
    --ignore-running-check) IGNORE_RUNNING=1; shift ;;
    -h|--help)   usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
[ -n "$NSLOTS_ARG" ] || die "--nslots N is required (the -pe smp slot count and the pool size)"
case "$NSLOTS_ARG" in *[!0-9]*|0) die "--nslots must be a positive integer" ;; esac
case "$QUEUE" in *ibamd.q*) die "ibamd.q is not allowed" ;; esac
check_args
for f in "$SELF" "$BUNDLE/HighOrderIntegration/benchmark/recost_old_bigM.py" "$BUNDLE/HighOrderIntegration/benchmark/recost_old_bigM_summary.py"; do
  [ -f "$f" ] || die "$f is missing"
done
if [ "$DRY_RUN" = 1 ] && [ "${HOI_CRLF_CHECK:-1}" = 0 ]; then echo "WARNING: CRLF check skipped (HOI_CRLF_CHECK=0, dry run only)"; else crlf_check; fi
VENV_OK=1; [ -f "$VENV/bin/activate" ] || VENV_OK=0
# job 1903655 shares the price tables: this job is submitted only after it has left qstat
RUNNING_STATE="not checked"
if command -v qstat >/dev/null 2>&1; then
  if qstat -u "$USER" 2>/dev/null | grep -qw "$RUNNING_JOB"; then RUNNING_STATE="IN QSTAT"; else RUNNING_STATE="not in qstat"; fi
else
  RUNNING_STATE="qstat not available here"
fi
if [ "$DRY_RUN" = 0 ]; then
  [ "$VENV_OK" = 1 ] || die "VENV='$VENV' has no bin/activate"
  for f in "$BUNDLE/scripts/env.sh" "$BUNDLE/DEPLOYED_COMMIT.txt" "$BUNDLE/models/estimator3_v2/weights.pkl" "$BUNDLE/models/predictor3_v2/weights.pkl"; do
    [ -f "$f" ] || die "$f is missing"
  done
  command -v qstat >/dev/null 2>&1 || die "qstat not found: cannot check that job $RUNNING_JOB has ended"
  if [ "$RUNNING_STATE" = "IN QSTAT" ]; then
    [ "$IGNORE_RUNNING" = 1 ] || die "job $RUNNING_JOB is still in qstat (qstat -u $USER | grep -w $RUNNING_JOB): submit after it ends, or pass --ignore-running-check"
    echo "WARNING: job $RUNNING_JOB is still in qstat; submitting anyway (--ignore-running-check)"
  fi
fi
VARS="HOI_BUNDLE=$BUNDLE,VENV=$VENV,THREADS=1,MODE=job,SLOTS=$NSLOTS_ARG,MS_HEX=$(enc "$MS"),GROUPS_HEX=$(enc "$GROUPS_"),SCHEMES_HEX=$(enc "$SCHEMES"),ARMS_HEX=$(enc "$ARMS"),STAGE=$STAGE"
Q=(qsub -N "$JOBNAME" -pe "$PE" "$NSLOTS_ARG" -q "$QUEUE" -o "$LOGDIR/$JOBNAME.\$JOB_ID.log" -j y -cwd -V -v "$VARS" -terse "$SELF")
case " ${Q[*]} " in *" -t "*|*" -hold_jid "*|*h_vmem*|*ibamd.q*) echo "ERROR: internal: the qsub line has -t, -hold_jid, h_vmem or ibamd.q" >&2; exit 3 ;; esac
NQSUB=0
count_qsub() { NQSUB=$((NQSUB + 1)); [ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: qsub call number $NQSUB (exactly 1 allowed)" >&2; exit 3; }; }
echo "=================================================================="
echo "$RUN  (ONE job '$JOBNAME', one qstat line)"
echo "  bundle   : $BUNDLE   commit $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" 2>/dev/null || echo '(no DEPLOYED_COMMIT.txt here)')"
echo "  groups   : $GROUPS_   (T7 adaptive refused)"
echo "  M        : $MS   (every M >= 512; fixed-dt ladders)"
echo "  schemes  : $SCHEMES"
echo "  arms     : $ARMS"
echo "  stage 0  : prices ALONE: OUT tables kept, shared tables copied (read-only source $SHARED_PRICE_DIR), missing measured; no pool on failure"
echo "  stage 1  : one task per (group, setting, scheme), pool of $NSLOTS_ARG single-threaded workers; refs reused only (HOI_REF_NOBUILD=1)"
echo "  stage 2  : summary (per cell, nothing pooled; old rows read-only from $OLD_ROOT)"
echo "  slots    : -pe $PE $NSLOTS_ARG on $QUEUE   memory: not requested (queue default)"
echo "  job $RUNNING_JOB : $RUNNING_STATE$([ "$IGNORE_RUNNING" = 1 ] && echo '   (--ignore-running-check)')"
echo "  venv     : $VENV$([ "$VENV_OK" = 1 ] || echo '   (not found here)')"
echo "  results  : $OUT/"
echo "=================================================================="
echo "${Q[*]}"
if [ "$DRY_RUN" = 1 ]; then
  GPY="$(gate_python)" || die "dry run: no python found for the stage(-1) import gate"
  import_gate "$GPY" dry
  stage_plan python3 "$NSLOTS_ARG"
  echo "job-side stage plan (in order):"
  for i in "${!STAGE_NAMES[@]}"; do echo "  [stage ${STAGE_NAMES[$i]}] ${STAGE_CMDS[$i]}"; done
  PY="${PLAN_PYTHON:-}"; if [ -z "$PY" ] && [ "$VENV_OK" = 1 ]; then PY="$VENV/bin/python3"; fi
  if [ -z "$PY" ]; then PY="$GPY"; echo "WARNING: no venv / PLAN_PYTHON: the planner runs with $PY (dry run only)"; fi
  ( cd "$BUNDLE" && export HOI_REF_DIR="$BUNDLE/data/benchmark/references" HOI_REF_NOBUILD=1 HOI_RESULTS="$OUT/results" HOI_MODELS="$BUNDLE/models" \
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg && unset HOI_REF_INLINE &&
    "$PY" -m "$MOD" plan --out "$OUT" --groups "$GROUPS_" --schemes "$SCHEMES" --arms "$ARMS" --M "$MS" ) || die "recost_old_bigM plan failed"
  echo "(dry run: nothing submitted; qsub calls that would be made: 1)"
  exit 0
fi
mkdir -p "$LOGDIR"
count_qsub
OUTQ="$("${Q[@]}")" || { echo "ERROR: qsub refused the job: $OUTQ" >&2; exit 1; }
[ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: $NQSUB qsub calls" >&2; exit 3; }
ID="$(echo "$OUTQ" | head -1 | cut -d. -f1)"
case "$ID" in ''|*[!0-9]*) echo "ERROR: qsub returned no job id: $OUTQ" >&2; exit 1 ;; esac
cat <<EOF
submitted: job $ID  (qsub calls made: 1)
Watch:   qstat -u \$USER        tail -f $LOGDIR/$JOBNAME.$ID.log
Results: $OUT/csv/   $OUT/{png,pdf}/<group>/
EOF
echo "JOBID $JOBNAME $ID"
