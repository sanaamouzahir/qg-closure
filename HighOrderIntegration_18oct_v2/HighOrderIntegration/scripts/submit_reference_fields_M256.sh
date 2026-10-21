#!/bin/bash
#$ -S /bin/bash
# scripts/submit_reference_fields_M256.sh -- reference fields at M=256 with their plots (vis lane, Sanaa 21 Oct).
# ONE qsub, ONE qstat line: no array (-t), no second job, no -hold_jid, no h_vmem. One CPU job on ib.q holding N slots of one
# node (-pe smp N, default 24); the pool of N single-threaded workers lives inside the python drivers (--pool $NSLOTS).
#   stage -1  import gate : benchmark.vis_import_gate --job A --torch-optional (static closure + imports; no stage starts on failure)
#   stage 1   references  : benchmark.reference_fields run --allow-M256 --pool $NSLOTS --frames F
#                           (default the representative subset, ~35 settings, RULING 2; --settings-file FILE overrides it;
#                            --all runs the full 649 pool; resume-safe: finished settings are verified and skipped)
#   stage 2   plots       : benchmark.reference_fields_plots run --pool $NSLOTS (same selection)
# Usage (from the bundle root):
#   bash scripts/submit_reference_fields_M256.sh --dry-run      # print the ONE qsub line, run the gate + `reference_fields plan`
#                                                               # (plan only, no solves) on the login node; submit nothing
#   bash scripts/submit_reference_fields_M256.sh                # submit: stages 1, 2 in one job
#   ... --stage 1 | 2 | 1,2       --frames 200 (default)       --slots 24 (default)      --queue ib.q (ibamd.q is refused)
#   ... --settings-file FILE      (json list of {family, kwargs} or physics labels; passed to both stages)
#   ... --all                     (the full 649-setting pool instead of the subset)
#   ... --groups G  --limit K  --out DIR   (passed to plan and both stages; --out default data/reference_fields_M256 for ALL three,
#                                           since the two modules have different built-in defaults)
#   VENV=<venv> ...               (default the qg-env of the comparator jobs)
# Logs: data/reference_fields_M256/log/hoi_reffields_M256.<job>.log
set -e
RUN=reference_fields_M256
JOBNAME=hoi_reffields_M256
NAME="submit_${RUN}.sh"
BUNDLE="${HOI_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"
SELF="$BUNDLE/scripts/$NAME"
MOD1=HighOrderIntegration.benchmark.reference_fields
MOD2=HighOrderIntegration.benchmark.reference_fields_plots
GATE=HighOrderIntegration.benchmark.vis_import_gate
LOGDIR="$BUNDLE/data/reference_fields_M256/log"
PYFILES="HighOrderIntegration/benchmark/reference_fields.py HighOrderIntegration/benchmark/reference_fields_plots.py
HighOrderIntegration/benchmark/vis_import_gate.py HighOrderIntegration/benchmark/import_gate.py HighOrderIntegration/benchmark/refcache.py"

die() { echo "ERROR: $*" >&2; exit 2; }
enc() { printf '%s' "$1" | od -An -v -tx1 | tr -d ' \n'; }
dec() { local h="$1" out="" c i; for ((i = 0; i < ${#h}; i += 2)); do printf -v c '%b' "\\x${h:i:2}"; out="$out$c"; done; printf '%s' "$out"; }
import_gate() {   # $1 python. Job A never needs torch: --torch-optional on both sides
  local py="$1"
  [ -f "$BUNDLE/HighOrderIntegration/benchmark/vis_import_gate.py" ] || die "stage(-1) import gate: HighOrderIntegration/benchmark/vis_import_gate.py is missing from $BUNDLE"
  echo "---------------- stage(-1) import gate: $py -m $GATE --job A --torch-optional"
  ( cd "$BUNDLE" && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg "$py" -m $GATE --job A --torch-optional ) \
    || die "stage(-1) import gate FAILED (the failing module is named above): no stage is started"
}
gate_python() {   # dry run: the venv python, else the first working python here (with a warning)
  local c
  for c in "$VENV/bin/python3" "$VENV/bin/python"; do [ -x "$c" ] && { echo "$c"; return 0; }; done
  for c in "${PYTHON:-}" python3 python; do
    [ -n "$c" ] && command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys' >/dev/null 2>&1 && {
      echo "WARNING: venv python not found under '$VENV': the dry run uses $(command -v "$c")" >&2; echo "$c"; return 0; }
  done
  return 1
}
CR=$'\r'
crlf_check() {
  local bad
  grep -qU "$CR" "$SELF" && die "$SELF has CRLF line endings (run: sed -i 's/\r\$//' $SELF)"
  bad="$(grep -rlIU --include='*.py' "$CR" "$BUNDLE/HighOrderIntegration" 2>/dev/null | head -20 || true)"
  [ -z "$bad" ] || die "CRLF line endings in: $bad"
}
check_args() {
  case "$STAGES" in 1|2|1,2|2,1) ;; *) die "--stage takes 1, 2 or 1,2 (got '$STAGES')" ;; esac
  [[ "$FRAMES" =~ ^[1-9][0-9]*$ ]] || die "--frames must be a positive integer"
  [ -z "$LIMIT" ] || [[ "$LIMIT" =~ ^[1-9][0-9]*$ ]] || die "--limit must be a positive integer"
  [ -z "$GROUPS_" ] || [[ "$GROUPS_" =~ ^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$ ]] || die "--groups takes a comma list, e.g. train,val"
  [ -z "$SETTINGS_FILE" ] || [ "$ALL" = 0 ] || die "--settings-file and --all are exclusive"
  [ -z "$SETTINGS_FILE" ] || [ -f "$SETTINGS_FILE" ] || die "--settings-file '$SETTINGS_FILE' does not exist"
}
# selection flags shared by plan, run and plots
sel_args() {
  SEL=()
  [ -n "$SETTINGS_FILE" ] && SEL+=(--settings-file "$SETTINGS_FILE")
  [ "$ALL" = 1 ] && SEL+=(--all)
  [ -n "$GROUPS_" ] && SEL+=(--groups "$GROUPS_")
  [ -n "$LIMIT" ] && SEL+=(--limit "$LIMIT")
  [ -n "$OUTDIR" ] && SEL+=(--out "$OUTDIR")
  return 0
}

# ---------------------------------------------------------------- job side (run by SGE)
if [ "${MODE:-}" = job ]; then
  STAGES="$(dec "${STAGES_HEX:-}")"; FRAMES="${FRAMES:-200}"; ALL="${ALL:-0}"
  SETTINGS_FILE="$(dec "${SETTINGS_HEX:-}")"; GROUPS_="$(dec "${GROUPS_HEX:-}")"; LIMIT="${LIMIT:-}"; OUTDIR="$(dec "${OUT_HEX:-}")"
  [ -n "$STAGES" ] || die "job started without STAGES_HEX"
  THREADS=1
  source "$BUNDLE/scripts/env.sh"                 # cd to the bundle, HOI_* paths, threads 1, commit, venv, $PYTHON
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
  PYTHON="${PYTHON:-python3}"; export PYTHON
  crlf_check; check_args; sel_args
  POOL="${NSLOTS:-${SLOTS:-1}}"
  hoi_banner "MODE=$MODE run=$RUN" "stages=$STAGES frames=$FRAMES" "pool=$POOL (NSLOTS=${NSLOTS:-unset})" \
             "selection=$([ "$ALL" = 1 ] && echo 'all (649 pool)' || echo "${SETTINGS_FILE:-representative subset}") groups=${GROUPS_:-all} limit=${LIMIT:-none}" \
             "out=${OUTDIR:-module default}"
  mkdir -p "$LOGDIR"
  echo "script   : sha256 $(sha256sum "$SELF" | cut -c1-64) $SELF (bundle copy); $(sha256sum "$0" | cut -c1-64) $0 (spooled copy)"
  echo "sha256 of the files the job runs:"; (cd "$BUNDLE" && sha256sum $PYFILES 2>&1) | sed 's/^/  /'
  [ -n "$SETTINGS_FILE" ] && echo "settings : sha256 $(sha256sum "$SETTINGS_FILE" | cut -c1-64) $SETTINGS_FILE"
  import_gate "$PYTHON"                # stage(-1): before stage 1
  rc=0
  run_stage() {   # name, command...
    local name="$1"; shift
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage $name"; echo "+ $(printf '%q ' "$@")"
    set +e; "$@"; local r=$?; set -e
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage $name exit=$r"
    [ "$r" -gt "$rc" ] && rc=$r
    return 0
  }
  case ",$STAGES," in *,1,*) run_stage "1 references (pool $POOL)" "$PYTHON" -m $MOD1 run --allow-M256 --pool "$POOL" --frames "$FRAMES" "${SEL[@]}" ;; esac
  case ",$STAGES," in *,2,*) run_stage "2 plots (pool $POOL)" "$PYTHON" -m $MOD2 run --pool "$POOL" "${SEL[@]}" ;; esac
  echo "done: $(date -u '+%Y-%m-%dT%H:%M:%SZ') exit=$rc  results: ${OUTDIR:-$BUNDLE/data/reference_fields_M256 (module default)}"; exit $rc
fi

# ---------------------------------------------------------------- submitter (run by hand)
QUEUE="${QUEUE:-ib.q}"; PE="${PE:-smp}"; SLOTS="${SLOTS:-24}"; DRY_RUN=0
STAGES="1,2"; FRAMES="${FRAMES:-200}"; SETTINGS_FILE=""; ALL=0; GROUPS_=""; LIMIT=""; OUTDIR="$BUNDLE/data/reference_fields_M256"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
usage() { sed -n '3,23p' "$0" | sed 's/^# \{0,1\}//'; }
need() { [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs a value"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)        DRY_RUN=1; shift ;;
    --stage|--stages) need "$@"; STAGES="$2"; shift 2 ;;
    --frames)         need "$@"; FRAMES="$2"; shift 2 ;;
    --slots)          need "$@"; SLOTS="$2"; shift 2 ;;
    --pe)             need "$@"; PE="$2"; shift 2 ;;
    --queue)          need "$@"; QUEUE="$2"; shift 2 ;;
    --settings-file)  need "$@"; SETTINGS_FILE="$2"; shift 2 ;;
    --all)            ALL=1; shift ;;
    --groups)         need "$@"; GROUPS_="$2"; shift 2 ;;
    --limit)          need "$@"; LIMIT="$2"; shift 2 ;;
    --out)            need "$@"; OUTDIR="$2"; shift 2 ;;
    -h|--help)        usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
case "$QUEUE" in *ibamd.q*) die "ibamd.q is not allowed" ;; esac
case "$SLOTS" in ''|*[!0-9]*|0) die "--slots must be a positive integer" ;; esac
check_args
# absolute paths: the job runs from the bundle root
[ -z "$SETTINGS_FILE" ] || SETTINGS_FILE="$(cd "$(dirname "$SETTINGS_FILE")" && pwd)/$(basename "$SETTINGS_FILE")"
[ -z "$OUTDIR" ] || case "$OUTDIR" in /*) ;; *) OUTDIR="$(pwd)/$OUTDIR" ;; esac
for f in "$SELF" "$BUNDLE/HighOrderIntegration/benchmark/reference_fields.py" "$BUNDLE/HighOrderIntegration/benchmark/reference_fields_plots.py" \
         "$BUNDLE/HighOrderIntegration/benchmark/vis_import_gate.py"; do
  [ -f "$f" ] || die "$f is missing"
done
if [ "$DRY_RUN" = 1 ] && [ "${HOI_CRLF_CHECK:-1}" = 0 ]; then echo "WARNING: CRLF check skipped (HOI_CRLF_CHECK=0, dry run only)"; else crlf_check; fi
VENV_OK=1; [ -f "$VENV/bin/activate" ] || VENV_OK=0
if [ "$DRY_RUN" = 0 ]; then
  [ "$VENV_OK" = 1 ] || die "VENV='$VENV' has no bin/activate"
  for f in "$BUNDLE/scripts/env.sh" "$BUNDLE/DEPLOYED_COMMIT.txt"; do [ -f "$f" ] || die "$f is missing"; done
fi
VARS="HOI_BUNDLE=$BUNDLE,VENV=$VENV,THREADS=1,MODE=job,SLOTS=$SLOTS,STAGES_HEX=$(enc "$STAGES"),FRAMES=$FRAMES,ALL=$ALL,SETTINGS_HEX=$(enc "$SETTINGS_FILE"),GROUPS_HEX=$(enc "$GROUPS_"),LIMIT=$LIMIT,OUT_HEX=$(enc "$OUTDIR")"
Q=(qsub -N "$JOBNAME" -pe "$PE" "$SLOTS" -q "$QUEUE" -o "$LOGDIR/$JOBNAME.\$JOB_ID.log" -j y -cwd -V -v "$VARS" -terse "$SELF")
# the ONE-job rule (Sanaa, 21 Oct): no array, no hold, no h_vmem, exactly one qsub in this file's submit path
case " ${Q[*]} " in *" -t "*|*" -hold_jid "*|*h_vmem*) echo "ERROR: internal: the qsub line has -t, -hold_jid or h_vmem" >&2; exit 3 ;; esac
NQSUB=0
count_qsub() { NQSUB=$((NQSUB + 1)); [ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: qsub call number $NQSUB (exactly 1 allowed)" >&2; exit 3; }; }
sel_args
echo "=================================================================="
echo "$RUN  (ONE job $JOBNAME, one qstat line)"
echo "  bundle   : $BUNDLE   commit $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" 2>/dev/null || echo '(no DEPLOYED_COMMIT.txt here)')"
echo "  script   : sha256 $(sha256sum "$SELF" | cut -c1-64)"
echo "  stages   : $STAGES   (1 reference_fields run --allow-M256 --frames $FRAMES; 2 reference_fields_plots run)"
echo "  settings : $([ "$ALL" = 1 ] && echo 'ALL (the 649 pool)' || echo "${SETTINGS_FILE:-representative subset (RULING 2, ~35)}")  groups ${GROUPS_:-all}  limit ${LIMIT:-none}"
echo "  slots    : -pe $PE $SLOTS on $QUEUE (pool of $SLOTS single-threaded workers)"
echo "  memory   : not requested (queue default)"
echo "  venv     : $VENV$([ "$VENV_OK" = 1 ] || echo '   (not found here)')"
echo "  logs     : $LOGDIR/"
echo "=================================================================="
echo "${Q[*]}"
if [ "$DRY_RUN" = 1 ]; then
  GPY="$(gate_python)" || die "dry run: no python found for the stage(-1) import gate"
  import_gate "$GPY"
  echo "job-side stage plan (in order):"
  case ",$STAGES," in *,1,*) echo "  [stage 1] \$PYTHON -m $MOD1 run --allow-M256 --pool \$NSLOTS --frames $FRAMES ${SEL[*]}" ;; esac
  case ",$STAGES," in *,2,*) echo "  [stage 2] \$PYTHON -m $MOD2 run --pool \$NSLOTS ${SEL[*]}" ;; esac
  echo "---------------- plan (login node: plan only, no solves): $GPY -m $MOD1 plan ${SEL[*]}"
  ( cd "$BUNDLE" && export HOI_REF_DIR="$BUNDLE/data/benchmark/references" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
    "$GPY" -m $MOD1 plan "${SEL[@]}" ) || die "reference_fields plan failed"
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
Results: ${OUTDIR:-$BUNDLE/data/reference_fields_M256 (module default)}
EOF
echo "JOBID $JOBNAME $ID"
