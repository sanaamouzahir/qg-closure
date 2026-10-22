#!/bin/bash
#$ -S /bin/bash
# scripts/submit_training_artefacts.sh -- training-artefact plots for every model of both ML scheme packages (vis lane, Sanaa 21 Oct):
#   v3  Step1_NoML_Step2_NNcorrection_Step3_NNest        -> HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.training_artefacts
#   v2  Step1_NNpredictor_noMLinStep2_Step3_NNestimator  -> HighOrderIntegration.ml.Step1_NNpred_Step2_NoML_Step3_NNest.training_artefacts
# ONE qsub, ONE qstat line: no array (-t), no second job, no -hold_jid, no h_vmem. One GPU job: -q ibgpu.q -l gpu=1 -pe smp 4.
#   stage -1  import gate : benchmark.vis_import_gate --job B --require-torch-cuda (torch must import; the B modules check cuda)
#   stage 1   v3 artefacts: <v3 module> run --device cuda [--models ...] [--settings-file F]
#   stage 2   v2 artefacts: <v2 module> run [--models ...] [--settings-file F]
#   exit code = max of the two stages (both run unless --only; each is resume-safe)
#   v3 data root: --data-root $BUNDLE/data/Step1_NoML_Step2_NNcorrection_Step3_NNest (passed explicitly; job 1903680 ran without
#   it and loaded 0 records); the v3 module's preflight exits 2 before any plot when a model finds no run there
# Usage (from the bundle root):
#   bash scripts/submit_training_artefacts.sh --dry-run    # print the ONE qsub line, gate (--torch-optional), both modules --dry-run
#   bash scripts/submit_training_artefacts.sh              # submit
#   ... --v3-models n2_v3,n3_v3   --v2-models predictor3_v2,estimator3_v2   (default: every model each module knows)
#   ... --settings-file FILE      (subset for the sample-record plots, passed to both modules; default reference_fields subset)
#   ... --force                   (passed to both modules: redo finished artefacts)
#   ... --only v3 | --only v2     (run one stage only; default both)
#   ... --queue ibgpu.q --slots 4 (defaults; ibamd.q is refused)
#   VENV=<venv> ...               (default the qg-env of the comparator jobs)
# Logs: data/training_artefacts/log/hoi_training_artefacts.<job>.log
# Outputs (vis lane v2 layout, HighOrderIntegration/ml/artefact_vis.py; root = $HOI_RESULTS, else <bundle>/results):
#   validation/png/network_inputs/{predictor,N2,estimator}/<split>/<model>__<record>.png   one PNG per sample record
#   validation/md/network_inputs/{predictor,N2,estimator}/<split>/                         captions of those PNGs
#   validation/<ext>/training_artefacts/<model>/...   ext = png | csv | json | md: every other figure / table
set -e
RUN=training_artefacts
JOBNAME=hoi_training_artefacts
NAME="submit_${RUN}.sh"
BUNDLE="${HOI_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"
SELF="$BUNDLE/scripts/$NAME"
V3MOD=HighOrderIntegration.ml.Step1_NoML_Step2_NNcorrection_Step3_NNest.training_artefacts
V3DATA_REL=data/Step1_NoML_Step2_NNcorrection_Step3_NNest     # the v3 data root under the bundle (data / train jobs: HOI_DATA)
V2MOD=HighOrderIntegration.ml.Step1_NNpred_Step2_NoML_Step3_NNest.training_artefacts
GATE=HighOrderIntegration.benchmark.vis_import_gate
LOGDIR="$BUNDLE/data/training_artefacts/log"
KINDS="predictor N2 estimator"                      # == ml/artefact_vis.KIND_OF values (network_inputs/<kind>/)
outputs_report() {   # $1 results root: PNG counts per network_inputs/<kind>/<split>/ and per training_artefacts/<model>/ (ls check; never fatal)
  local res="$1" k d n
  echo "outputs under $res/validation/:"
  for k in $KINDS; do
    for d in "$res/validation/png/network_inputs/$k"/*/; do
      [ -d "$d" ] || { echo "  network_inputs/$k/ : (none)"; continue; }
      n=$(ls "$d" 2>/dev/null | grep -c '\.png$' || true); echo "  network_inputs/$k/$(basename "$d")/ : $n png"
    done
  done
  for d in "$res/validation/png/training_artefacts"/*/; do
    [ -d "$d" ] || { echo "  training_artefacts/ : (none)"; continue; }
    n=$(find "$d" -name '*.png' 2>/dev/null | wc -l); echo "  training_artefacts/$(basename "$d")/ : $n png (+ csv/json/md under validation/<ext>/training_artefacts/$(basename "$d")/)"
  done
  return 0
}
PYFILES="HighOrderIntegration/ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/training_artefacts.py
HighOrderIntegration/ml/Step1_NNpred_Step2_NoML_Step3_NNest/training_artefacts.py HighOrderIntegration/benchmark/reference_fields.py
HighOrderIntegration/benchmark/vis_import_gate.py HighOrderIntegration/benchmark/import_gate.py
HighOrderIntegration/ml/artefact_vis.py"

die() { echo "ERROR: $*" >&2; exit 2; }
enc() { printf '%s' "$1" | od -An -v -tx1 | tr -d ' \n'; }
dec() { local h="$1" out="" c i; for ((i = 0; i < ${#h}; i += 2)); do printf -v c '%b' "\\x${h:i:2}"; out="$out$c"; done; printf '%s' "$out"; }
import_gate() {   # $1 python, $2 job|dry. Job: torch required. Dry run (login node, maybe no torch): torch optional
  local py="$1" opt="--require-torch-cuda"
  [ "$2" = dry ] && opt="--torch-optional"
  [ -f "$BUNDLE/HighOrderIntegration/benchmark/vis_import_gate.py" ] || die "stage(-1) import gate: HighOrderIntegration/benchmark/vis_import_gate.py is missing from $BUNDLE"
  echo "---------------- stage(-1) import gate: $py -m $GATE --job B $opt"
  ( cd "$BUNDLE" && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg "$py" -m $GATE --job B $opt ) \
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
  local m
  for m in "$V3_MODELS" "$V2_MODELS"; do
    [ -z "$m" ] || [[ "$m" =~ ^[A-Za-z0-9_.-]+(,[A-Za-z0-9_.-]+)*$ ]] || die "--v3-models / --v2-models take a comma list of model names (got '$m')"
  done
  [ -z "$SETTINGS_FILE" ] || [ -f "$SETTINGS_FILE" ] || die "--settings-file '$SETTINGS_FILE' does not exist"
}
mod_args() {   # $1 = v3|v2 -> array MA (shared by --dry-run and the job)
  MA=()
  local models="$V3_MODELS"; [ "$1" = v2 ] && models="$V2_MODELS"
  [ -n "$models" ] && MA+=(--models ${models//,/ })
  [ -n "$SETTINGS_FILE" ] && MA+=(--settings-file "$SETTINGS_FILE")
  [ "$FORCE" = 1 ] && MA+=(--force)
  [ "$1" = v3 ] && MA+=(--data-root "$BUNDLE/$V3DATA_REL")
  return 0
}

# ---------------------------------------------------------------- job side (run by SGE)
if [ "${MODE:-}" = job ]; then
  V3_MODELS="$(dec "${V3_HEX:-}")"; V2_MODELS="$(dec "${V2_HEX:-}")"; SETTINGS_FILE="$(dec "${SETTINGS_HEX:-}")"; FORCE="${FORCE:-0}"; ONLY="${ONLY:-}"
  THREADS=4
  source "$BUNDLE/scripts/env.sh"                 # cd to the bundle, HOI_* paths, commit, venv, $PYTHON
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MPLBACKEND=Agg
  export HOI_MODELS="$BUNDLE/models"
  PYTHON="${PYTHON:-python3}"; export PYTHON
  crlf_check; check_args
  hoi_banner "MODE=$MODE run=$RUN" "v3 models=${V3_MODELS:-all}" "v2 models=${V2_MODELS:-all}" "settings=${SETTINGS_FILE:-reference_fields subset}" \
             "force=$FORCE" "only=${ONLY:-both}" "v3 data root=$BUNDLE/$V3DATA_REL" "HOI_MODELS=$HOI_MODELS" "NSLOTS=${NSLOTS:-unset}"
  mkdir -p "$LOGDIR"
  echo "script   : sha256 $(sha256sum "$SELF" | cut -c1-64) $SELF (bundle copy); $(sha256sum "$0" | cut -c1-64) $0 (spooled copy)"
  echo "sha256 of the files the job runs:"; (cd "$BUNDLE" && sha256sum $PYFILES 2>&1) | sed 's/^/  /'
  [ -n "$SETTINGS_FILE" ] && echo "settings : sha256 $(sha256sum "$SETTINGS_FILE" | cut -c1-64) $SETTINGS_FILE"
  echo "gpu      : $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>&1 | head -1) (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
  import_gate "$PYTHON" job            # stage(-1): before stage 1
  rc=0
  run_stage() {   # name, command...
    local name="$1"; shift
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage $name"; echo "+ $(printf '%q ' "$@")"
    set +e; "$@"; local r=$?; set -e
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') stage $name exit=$r"
    [ "$r" -gt "$rc" ] && rc=$r
    return 0
  }
  if [ "$ONLY" != v2 ]; then mod_args v3; run_stage "1 v3 Step1_NoML_Step2_NNcorrection_Step3_NNest" "$PYTHON" -m $V3MOD run --device cuda "${MA[@]}"; fi
  if [ "$ONLY" != v3 ]; then mod_args v2; run_stage "2 v2 Step1_NNpredictor_noMLinStep2_Step3_NNestimator" "$PYTHON" -m $V2MOD run "${MA[@]}"; fi
  outputs_report "${HOI_RESULTS:-$BUNDLE/results}"
  echo "done: $(date -u '+%Y-%m-%dT%H:%M:%SZ') exit=$rc"; exit $rc
fi

# ---------------------------------------------------------------- submitter (run by hand)
QUEUE="${QUEUE:-ibgpu.q}"; PE="${PE:-smp}"; SLOTS="${SLOTS:-4}"; DRY_RUN=0
V3_MODELS=""; V2_MODELS=""; SETTINGS_FILE=""; FORCE=0; ONLY=""
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
usage() { sed -n '3,26p' "$0" | sed 's/^# \{0,1\}//'; }
need() { [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs a value"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)       DRY_RUN=1; shift ;;
    --v3-models)     need "$@"; V3_MODELS="$2"; shift 2 ;;
    --v2-models)     need "$@"; V2_MODELS="$2"; shift 2 ;;
    --settings-file) need "$@"; SETTINGS_FILE="$2"; shift 2 ;;
    --force)         FORCE=1; shift ;;
    --only)          need "$@"; ONLY="$2"; shift 2 ;;
    --slots)         need "$@"; SLOTS="$2"; shift 2 ;;
    --pe)            need "$@"; PE="$2"; shift 2 ;;
    --queue)         need "$@"; QUEUE="$2"; shift 2 ;;
    -h|--help)       usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
case "$QUEUE" in *ibamd.q*) die "ibamd.q is not allowed" ;; esac
case "$QUEUE" in ibgpu.q) ;; *) die "job B runs on the GPU queue ibgpu.q (got '$QUEUE')" ;; esac
case "$SLOTS" in ''|*[!0-9]*|0) die "--slots must be a positive integer" ;; esac
check_args
case "$ONLY" in ''|v3|v2) ;; *) die "--only takes v3 or v2 (got '$ONLY')" ;; esac
[ "$ONLY" = v2 ] || [ -d "$BUNDLE/$V3DATA_REL" ] || [ "$DRY_RUN" = 1 ] || die "the v3 data root $BUNDLE/$V3DATA_REL is missing"
[ -z "$SETTINGS_FILE" ] || SETTINGS_FILE="$(cd "$(dirname "$SETTINGS_FILE")" && pwd)/$(basename "$SETTINGS_FILE")"
for f in "$SELF" "$BUNDLE/HighOrderIntegration/benchmark/vis_import_gate.py" \
         "$BUNDLE/HighOrderIntegration/ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/training_artefacts.py" \
         "$BUNDLE/HighOrderIntegration/ml/Step1_NNpred_Step2_NoML_Step3_NNest/training_artefacts.py"; do
  [ -f "$f" ] || die "$f is missing"
done
if [ "$DRY_RUN" = 1 ] && [ "${HOI_CRLF_CHECK:-1}" = 0 ]; then echo "WARNING: CRLF check skipped (HOI_CRLF_CHECK=0, dry run only)"; else crlf_check; fi
VENV_OK=1; [ -f "$VENV/bin/activate" ] || VENV_OK=0
if [ "$DRY_RUN" = 0 ]; then
  [ "$VENV_OK" = 1 ] || die "VENV='$VENV' has no bin/activate"
  for f in "$BUNDLE/scripts/env.sh" "$BUNDLE/DEPLOYED_COMMIT.txt"; do [ -f "$f" ] || die "$f is missing"; done
  [ -d "$BUNDLE/models" ] || die "$BUNDLE/models is missing"
fi
VARS="HOI_BUNDLE=$BUNDLE,VENV=$VENV,THREADS=4,MODE=job,SLOTS=$SLOTS,V3_HEX=$(enc "$V3_MODELS"),V2_HEX=$(enc "$V2_MODELS"),SETTINGS_HEX=$(enc "$SETTINGS_FILE"),FORCE=$FORCE,ONLY=$ONLY"
Q=(qsub -N "$JOBNAME" -q "$QUEUE" -l gpu=1 -pe "$PE" "$SLOTS" -o "$LOGDIR/$JOBNAME.\$JOB_ID.log" -j y -cwd -V -v "$VARS" -terse "$SELF")
# the ONE-job rule (Sanaa, 21 Oct): no array, no hold, no h_vmem, exactly one qsub in this file's submit path
case " ${Q[*]} " in *" -t "*|*" -hold_jid "*|*h_vmem*) echo "ERROR: internal: the qsub line has -t, -hold_jid or h_vmem" >&2; exit 3 ;; esac
NQSUB=0
count_qsub() { NQSUB=$((NQSUB + 1)); [ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: qsub call number $NQSUB (exactly 1 allowed)" >&2; exit 3; }; }
echo "=================================================================="
echo "$RUN  (ONE job $JOBNAME, one qstat line)"
echo "  bundle   : $BUNDLE   commit $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt" 2>/dev/null || echo '(no DEPLOYED_COMMIT.txt here)')"
echo "  script   : sha256 $(sha256sum "$SELF" | cut -c1-64)"
echo "  v3       : Step1_NoML_Step2_NNcorrection_Step3_NNest        models ${V3_MODELS:-all}  (--device cuda)"
echo "  v2       : Step1_NNpredictor_noMLinStep2_Step3_NNestimator  models ${V2_MODELS:-all}"
echo "  settings : ${SETTINGS_FILE:-reference_fields subset (RULING 2)}   force $FORCE   only ${ONLY:-both}"
echo "  v3 data  : $BUNDLE/$V3DATA_REL   (--data-root of the v3 module)"
echo "  slots    : -q $QUEUE -l gpu=1 -pe $PE $SLOTS (threads 4)"
echo "  memory   : not requested (queue default)"
echo "  venv     : $VENV$([ "$VENV_OK" = 1 ] || echo '   (not found here)')"
echo "  logs     : $LOGDIR/"
echo "  outputs  : ${HOI_RESULTS:-$BUNDLE/results}/validation/png/network_inputs/{predictor,N2,estimator}/<split>/"
echo "             ${HOI_RESULTS:-$BUNDLE/results}/validation/<ext>/training_artefacts/<model>/   (ext png|csv|json|md)"
echo "=================================================================="
echo "${Q[*]}"
if [ "$DRY_RUN" = 1 ]; then
  GPY="$(gate_python)" || die "dry run: no python found for the stage(-1) import gate"
  import_gate "$GPY" dry
  drc=0
  if [ "$ONLY" != v2 ]; then
  mod_args v3
  echo "---------------- dry run v3: $GPY -m $V3MOD run --dry-run ${MA[*]}"
  ( cd "$BUNDLE" && export HOI_MODELS="$BUNDLE/models" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
    "$GPY" -m $V3MOD run --dry-run "${MA[@]}" ) || { echo "ERROR: v3 dry run failed (exit 2 = preflight: no data in the v3 root)" >&2; drc=2; }
  fi
  if [ "$ONLY" != v3 ]; then
  mod_args v2
  echo "---------------- dry run v2: $GPY -m $V2MOD run --dry-run ${MA[*]}"
  ( cd "$BUNDLE" && export HOI_MODELS="$BUNDLE/models" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
    "$GPY" -m $V2MOD run --dry-run "${MA[@]}" ) || { echo "ERROR: v2 dry run failed" >&2; drc=2; }
  fi
  echo "(dry run: nothing submitted; qsub calls that would be made: 1)"
  exit $drc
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
EOF
echo "JOBID $JOBNAME $ID"
