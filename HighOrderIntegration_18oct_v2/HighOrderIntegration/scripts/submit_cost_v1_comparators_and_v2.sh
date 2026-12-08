#!/bin/bash
#$ -S /bin/bash
# scripts/submit_cost_v1_comparators_and_v2.sh -- cost lane v1 (Sanaa 21 Oct): ONE combined job under the new costs (exact ledger
# counts x shared (family, M) price tables): (a) the comparator cells of T1hiM / T5hiM (the comparators driver's own `run`) and
# (b) the v2 full-T re-cost, SANAA5-ML-v2 vs rHEM3 exact (benchmark/recost_v2_fullT.py). ONE qsub, ONE qstat line: no array,
# no second job, no -hold_jid. One CPU job on ib.q holding N slots of one node (-pe smp N); everything runs on that node.
#   stage 0 prices  : ALONE, sequential, before any pool. 0a recost_v2_fullT prices: the shared tables of F1..F6 at every M
#                     (benchmark/prices.py CLI, family default constructor, --state u0 --gmres-m-max 1000; a table present is
#                     reused) into the comparators' price dir, then the SANAA5-ML-v2 nn/feat keys appended to F1-F4, F6;
#                     0b comparators run --stage prices: present tables skipped, nn/feat of the ML-named comparator schemes added.
#   stage 1 runs    : the two parts SEQUENTIALLY, each with its own pool of N single-threaded workers (the comparators driver
#                     owns its pool, so the parts do not share one): (b) recost_v2_fullT runs --pool N, then (a) comparators
#                     run --stage pool --pool N (references, then pairs; rows priced from the same tables).
#   stage 2 summary : recost_v2_fullT summary: per-cell tables (no pooling), ML/exact ratios in Cmeas and wall next to the old
#                     ratios, gap decomposition; Cmeas / wall plots + order / stability tables (perf_plots.plot_cost_v1) for
#                     the v2 cells and each comparator group. No C_1 / C_5 / costm / declared currencies.
# Usage (from anywhere; the job works from the bundle root):
#   bash scripts/submit_cost_v1_comparators_and_v2.sh --nslots 24 --dry-run    # the ONE qsub line + the stage plan
#   bash scripts/submit_cost_v1_comparators_and_v2.sh --nslots 24              # submit
#   ... --nslots N               REQUIRED: -pe smp N and the pool size of both parts
#   ... --M 512,1024,2048        (default, both parts; every M >= 512)   --with-2048 kept as a no-op alias (2048 is in the default)
#   ... --groups T1hiM,T5hiM     --schemes 'ARK3 ARK3-NI ETDRK4 EXPRB43 ROS3P SDIRK3 BDF4 SSPRK3 rHEM3 SANAA5-num'   (defaults)
#   ... --repeats 5              timed repeats of each v2 cell (+ 1 discarded warm-up)
#   ... --stage all|prices|runs|summary   (default all)   --pe smp --queue ib.q (ibamd.q refused; no h_vmem)
#   VENV=<venv> ...              (default /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env)
# Results: $BUNDLE/data/comparators/testing/cost_v1_comparators_and_v2/{csv,json,npz,log,v2,comparators}/
#          prices: $BUNDLE/data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest/prices/{csv,json}/
set -e
RUN=cost_v1_comparators_and_v2
NAME="submit_${RUN}.sh"
BUNDLE="${HOI_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"
SELF="$BUNDLE/scripts/$NAME"
V2MOD="HighOrderIntegration.benchmark.recost_v2_fullT"
CMPMOD="HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.comparators"
CMPRES="$BUNDLE/data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest"
PRICE_DIR="$CMPRES/prices"
OUT="$BUNDLE/data/comparators/testing/$RUN"
LOGDIR="$OUT/log"
DEFAULT_GROUPS='T1hiM,T5hiM'
DEFAULT_SCHEMES='ARK3 ARK3-NI ETDRK4 EXPRB43 ROS3P SDIRK3 BDF4 SSPRK3 rHEM3 SANAA5-num'
PYFILES="HighOrderIntegration/benchmark/recost_v2_fullT.py HighOrderIntegration/benchmark/recost_v2_fullT_old_ratios.csv
HighOrderIntegration/ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/comparators.py HighOrderIntegration/ml/validation/fullT.py
HighOrderIntegration/benchmark/group.py HighOrderIntegration/benchmark/ledger.py HighOrderIntegration/benchmark/prices.py
HighOrderIntegration/benchmark/perf_plots.py HighOrderIntegration/benchmark/import_gate.py HighOrderIntegration/integrators/base.py HighOrderIntegration/integrators/sanaa/rhem3.py
HighOrderIntegration/integrators/registry.py"

die() { echo "ERROR: $*" >&2; exit 2; }
# stage(-1) IMPORT GATE (cost lane v1b, 21 Oct): import every package module the job can reach (MODULES of
# benchmark/import_gate.py = the static import closure, lazy imports included) before any stage; the 21 Oct job died in stage 0
# on a lazy import of a module the bundle lacked. Job side: any failure is fatal. Dry run: a missing torch is a warning only.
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
check_args() {
  local m s reg="$BUNDLE/HighOrderIntegration/integrators/registry.py"
  [[ "$MS" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "--M takes a comma list of integers, e.g. 512,1024"
  for m in ${MS//,/ }; do [ $((10#$m)) -ge 512 ] || die "--M $m: every M must be >= 512"; done
  [[ "$GROUPS_" =~ ^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$ ]] || die "--groups takes a comma list, e.g. T1hiM,T5hiM"
  [ -n "${SCHEMES// /}" ] || die "--schemes is empty"
  for s in $SCHEMES SANAA5-ML-v2 rHEM3; do
    [[ "$s" =~ ^[A-Za-z0-9_.+-]+$ ]] || die "scheme '$s' is not a plain name"
    [ ! -f "$reg" ] || grep -Eq "['\"]$s['\"]" "$reg" || die "scheme '$s' is not in $reg"
  done
  case "$STAGE" in all|prices|runs|summary) ;; *) die "--stage must be all, prices, runs or summary (got '$STAGE')" ;; esac
  [[ "$REPEATS" =~ ^[1-9][0-9]*$ ]] || die "--repeats must be a positive integer"
}
# the stage commands (shared by --dry-run and the job)
stage_plan() {   # python pool
  local py="$1" pool="$2"
  STAGE_NAMES=(); STAGE_CMDS=()
  local V=(--M "$MS" --out "$OUT" --price-dir "$PRICE_DIR")
  add() { STAGE_NAMES+=("$1"); shift; STAGE_CMDS+=("$(printf '%q ' "$@")"); }
  if [ "$STAGE" = all ] || [ "$STAGE" = prices ]; then
    add "0a prices: shared tables + v2 nn/feat (alone)" "$py" -m "$V2MOD" prices "${V[@]}"
    add "0b prices: comparator ML-scheme nn/feat (alone)" "$py" -m "$CMPMOD" run --groups "$GROUPS_" --schemes "$SCHEMES" --M "$MS" --pool 1         --out "$CMPRES" --stage prices --price-dir "$PRICE_DIR"
  fi
  if [ "$STAGE" = all ] || [ "$STAGE" = runs ]; then
    add "1b v2 re-cost cells (pool $pool)" "$py" -m "$V2MOD" runs "${V[@]}" --pool "$pool" --repeats "$REPEATS"
    add "1a comparator cells (pool $pool)" "$py" -m "$CMPMOD" run --groups "$GROUPS_" --schemes "$SCHEMES" --M "$MS" --pool "$pool" \
        --out "$CMPRES" --stage pool --price-dir "$PRICE_DIR"
  fi
  if [ "$STAGE" = all ] || [ "$STAGE" = summary ]; then add "2 summary + plots" "$py" -m "$V2MOD" summary --out "$OUT" --comparator-groups "$GROUPS_"; fi
  return 0
}

# ---------------------------------------------------------------- job side (run by SGE)
if [ "${MODE:-}" = job ]; then
  MS="$(dec "${MS_HEX:-}")"; GROUPS_="$(dec "${GROUPS_HEX:-}")"; SCHEMES="$(dec "${SCHEMES_HEX:-}")"; STAGE="${STAGE:-all}"; REPEATS="${REPEATS:-3}"
  [ -n "$MS" ] && [ -n "$GROUPS_" ] && [ -n "$SCHEMES" ] || die "job started without MS_HEX / GROUPS_HEX / SCHEMES_HEX"
  THREADS=1
  unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP HOI_RERUN_MMIN HOI_TIMING_REPEATS HOI_TIMING_WARMUP HOI_PRICE_DIR HOI_PRICE_FAMILY_KEY
  source "$BUNDLE/scripts/env.sh"                 # cd to the bundle, HOI_* paths, threads 1, commit, venv, $PYTHON
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  export HOI_MODELS="$BUNDLE/models"
  PYTHON="${PYTHON:-python3}"; export PYTHON
  crlf_check; check_args
  POOL="${NSLOTS:-${SLOTS:-1}}"
  hoi_banner "MODE=$MODE run=$RUN" "M=$MS groups=$GROUPS_" "schemes=$SCHEMES" "pool=$POOL (NSLOTS=${NSLOTS:-unset})" "stage=$STAGE repeats=$REPEATS" \
             "price dir=$PRICE_DIR" "out=$OUT" "HOI_MODELS=$HOI_MODELS"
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
  echo "done: $(date -u '+%Y-%m-%dT%H:%M:%SZ') exit=$rc  summary: $OUT/csv/summary_v2_vs_exact.csv"; exit $rc
fi

# ---------------------------------------------------------------- submitter (run by hand)
QUEUE="${QUEUE:-ib.q}"; PE="${PE:-smp}"; NSLOTS_ARG=""; DRY_RUN=0; W2048=0
MS="512,1024,2048"; GROUPS_="$DEFAULT_GROUPS"; SCHEMES="$DEFAULT_SCHEMES"; STAGE=all; REPEATS=3
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
usage() { sed -n '3,26p' "$0" | sed 's/^# \{0,1\}//'; }
need() { [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs a value"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)   DRY_RUN=1; shift ;;
    --nslots)    need "$@"; NSLOTS_ARG="$2"; shift 2 ;;
    --M)         need "$@"; MS="$2"; shift 2 ;;
    --with-2048) W2048=1; shift ;;
    --groups)    need "$@"; GROUPS_="$2"; shift 2 ;;
    --schemes)   need "$@"; SCHEMES="${2//,/ }"; shift 2 ;;
    --repeats)   need "$@"; REPEATS="$2"; shift 2 ;;
    --stage)     need "$@"; STAGE="$2"; shift 2 ;;
    --pe)        need "$@"; PE="$2"; shift 2 ;;
    --queue)     need "$@"; QUEUE="$2"; shift 2 ;;
    -h|--help)   usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
[ -n "$NSLOTS_ARG" ] || die "--nslots N is required (the -pe smp slot count and the pool size)"
case "$NSLOTS_ARG" in *[!0-9]*|0) die "--nslots must be a positive integer" ;; esac
case "$QUEUE" in *ibamd.q*) die "ibamd.q is not allowed" ;; esac
[ "$W2048" = 1 ] && case ",$MS," in *,2048,*) ;; *) MS="$MS,2048" ;; esac
check_args
for f in "$SELF" "$BUNDLE/HighOrderIntegration/benchmark/recost_v2_fullT.py" "$BUNDLE/HighOrderIntegration/benchmark/recost_v2_fullT_old_ratios.csv"; do
  [ -f "$f" ] || die "$f is missing"
done
if [ "$DRY_RUN" = 1 ] && [ "${HOI_CRLF_CHECK:-1}" = 0 ]; then echo "WARNING: CRLF check skipped (HOI_CRLF_CHECK=0, dry run only)"; else crlf_check; fi
VENV_OK=1; [ -f "$VENV/bin/activate" ] || VENV_OK=0
if [ "$DRY_RUN" = 0 ]; then
  [ "$VENV_OK" = 1 ] || die "VENV='$VENV' has no bin/activate"
  for f in "$BUNDLE/scripts/env.sh" "$BUNDLE/DEPLOYED_COMMIT.txt" "$BUNDLE/models/estimator3_v2/weights.pkl" "$BUNDLE/models/predictor3_v2/weights.pkl"; do
    [ -f "$f" ] || die "$f is missing"
  done
fi
VARS="HOI_BUNDLE=$BUNDLE,VENV=$VENV,THREADS=1,MODE=job,SLOTS=$NSLOTS_ARG,MS_HEX=$(enc "$MS"),GROUPS_HEX=$(enc "$GROUPS_"),SCHEMES_HEX=$(enc "$SCHEMES"),STAGE=$STAGE,REPEATS=$REPEATS"
Q=(qsub -N "$RUN" -pe "$PE" "$NSLOTS_ARG" -q "$QUEUE" -o "$LOGDIR/$RUN.\$JOB_ID.log" -j y -cwd -V -v "$VARS" -terse "$SELF")
case " ${Q[*]} " in *" -t "*|*" -hold_jid "*|*h_vmem*) echo "ERROR: internal: the qsub line has -t, -hold_jid or h_vmem" >&2; exit 3 ;; esac
NQSUB=0
count_qsub() { NQSUB=$((NQSUB + 1)); [ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: qsub call number $NQSUB (exactly 1 allowed)" >&2; exit 3; }; }
NM=$(echo "${MS//,/ }" | wc -w)
echo "=================================================================="
echo "$RUN  (ONE job, one qstat line)"
echo "  bundle   : $BUNDLE   commit $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" 2>/dev/null || echo '(no DEPLOYED_COMMIT.txt here)')"
echo "  M        : $MS   (both parts)"
echo "  part (a) : comparators $SCHEMES on $GROUPS_ (comparators driver run --stage pool)"
echo "  part (b) : v2 re-cost SANAA5-ML-v2 vs rHEM3, F1 F2 F3 F4(T=2) F6, Nt 6/6/24/48/12, picard_rate 0.5 and 0.9, repeats $REPEATS"
echo "  stage 0  : $((6 * NM)) shared tables F1..F6 (one per family, default constructor; T5 S/kappa0 variants share F5),"
echo "             ~7 min each when missing => up to ~$((7 * 6 * NM)) min, sequential, alone; + SANAA5-ML-v2 nn/feat keys ($((5 * NM)) tables)"
echo "  slots    : -pe $PE $NSLOTS_ARG on $QUEUE; parts (b) then (a) sequential, each a pool of $NSLOTS_ARG single-threaded workers"
echo "  memory   : not requested (queue default)"
echo "  venv     : $VENV$([ "$VENV_OK" = 1 ] || echo '   (not found here: python plans skipped)')"
echo "  results  : $OUT/   prices $PRICE_DIR/"
echo "=================================================================="
echo "${Q[*]}"
if [ "$DRY_RUN" = 1 ]; then
  GPY="$(gate_python)" || die "dry run: no python found for the stage(-1) import gate"
  import_gate "$GPY" dry
  stage_plan python3 "$NSLOTS_ARG"
  echo "job-side stage plan (in order):"
  for i in "${!STAGE_NAMES[@]}"; do echo "  [stage ${STAGE_NAMES[$i]}] ${STAGE_CMDS[$i]}"; done
  PY="${PLAN_PYTHON:-}"; if [ -z "$PY" ] && [ "$VENV_OK" = 1 ]; then PY="$VENV/bin/python3"; fi
  if [ -n "$PY" ]; then
    ( cd "$BUNDLE" && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PY" -m "$V2MOD" plan --M "$MS" --out "$OUT" --price-dir "$PRICE_DIR" ) || die "v2 plan failed"
    if [ "$VENV_OK" = 1 ]; then
      ( cd "$BUNDLE" && export HOI_RESULTS="$BUNDLE/data/comparators" HOI_REF_DIR="$BUNDLE/data/benchmark/references" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
        "$PY" -m "$CMPMOD" plan --groups "$GROUPS_" --schemes "$SCHEMES" --M "$MS" --stage pool --price-dir "$PRICE_DIR" ) || die "comparators plan failed"
    fi
  fi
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
Watch:   qstat -u \$USER        tail -f $LOGDIR/$RUN.$ID.log
Results: $OUT/csv/summary_v2_vs_exact.csv   plots $OUT/{v2,comparators}/{png,pdf}/
EOF
echo "JOBID $RUN $ID"
