#!/bin/bash
#$ -S /bin/bash
# scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_data.sh -- v3 data generation (Step1 no ML, Step2 NN correction,
# Step3 NN estimator). ONE qsub, ONE qstat line: no array (-t), no second job, no -hold_jid. One CPU job on ib.q holding N slots
# of one node (-pe smp N); the pool of N single-threaded workers lives inside data.py (--workers N).
#   base round (default) : data generate train, then val, at --M (default 512,1024,2048); then data count of both splits
#   in-loop round        : --net <N2 name> -> data generate train/val with the net in the loop (splits train_loop / val_loop);
#                          models/<name>/manifest.json (framework torch) and weights.pt must exist before the qsub
# Usage (from anywhere; the job works from the bundle root):
#   bash scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_data.sh --dry-run    # print the ONE qsub line + job commands
#   bash scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_data.sh              # submit the base round
#   ... --net n2_v3                 in-loop round (train_loop, val_loop)
#   ... --M 512,1024,2048           resolutions (default 512,1024,2048)
#   ... --families F3,F4            families passthrough (default all)     --limit K   first K settings per split (passthrough)
#   ... --slots 24 --pe smp --queue ib.q   (defaults; ibamd.q is refused; -l h_vmem only with --vmem 8G)
#   ... --force                     rerun a stage whose done marker exists (data.py still skips runs with meta.json finished=true)
#   VENV=<venv> ...                 (default /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env)
# Data: $BUNDLE/data/Step1_NoML_Step2_NNcorrection_Step3_NNest/<split>/<family>/<run>/ (HOI_DATA; never the v2 data_qexact roots)
# Logs, provenance, done markers: $BUNDLE/data/comparators/testing/Step1_NoML_Step2_NNcorrection_Step3_NNest/{log,json}/
set -e
RUN=Step1_NoML_Step2_NNcorrection_Step3_NNest
KIND=data
NAME="submit_${RUN}_${KIND}.sh"
BUNDLE="${HOI_BUNDLE:-$(cd "$(dirname "$0")/.." && pwd)}"   # the job gets HOI_BUNDLE through -v (SGE runs a spooled copy)
SELF="$BUNDLE/scripts/$NAME"
PKGMOD="HighOrderIntegration.ml.$RUN"
V3DATA="$BUNDLE/data/$RUN"
RES="$BUNDLE/data/comparators/testing/$RUN"
LOGDIR="$RES/log"
JSONDIR="$RES/json"

die() { echo "ERROR: $*" >&2; exit 2; }
# qsub -v splits its value on commas: lists travel hex-encoded
enc() { printf '%s' "$1" | od -An -v -tx1 | tr -d ' \n'; }
dec() { local h="$1" out="" c i; for ((i = 0; i < ${#h}; i += 2)); do printf -v c '%b' "\\x${h:i:2}"; out="$out$c"; done; printf '%s' "$out"; }

# CRLF: this script and every .py of the package (checked at submit AND at job start)
CR=$'\r'   # formed at top level: some bash builds drop a $'\r' written inside "$(...)" (an empty pattern matches every file); grep -U keeps the CR on Windows builds
crlf_check() {
  local bad
  [ "${#CR}" -eq 1 ] || die "internal: the CR character could not be formed"
  grep -qU "$CR" "$SELF" && die "$SELF has CRLF line endings (run: sed -i 's/\r\$//' $SELF)"
  bad="$(grep -rlIU --include='*.py' "$CR" "$BUNDLE/HighOrderIntegration" 2>/dev/null | head -20 || true)"
  [ -z "$bad" ] || die "CRLF line endings in: $bad"
}
# a v3 torch net: models/<name>/manifest.json naming framework torch, plus weights.pt
check_v3_net() {
  local d="$BUNDLE/models/$1"
  [ -f "$d/manifest.json" ] || die "$d/manifest.json is missing (net '$1')"
  [ -f "$d/weights.pt" ] || die "$d/weights.pt is missing (net '$1')"
  grep -Eq '"framework"[[:space:]]*:[[:space:]]*"torch"' "$d/manifest.json" || die "$d/manifest.json does not name framework torch (not a v3 net)"
}
# the stage list, shared by --dry-run and the job: PLAN_TAG[i] (done-marker tag, '-' = always run, no marker), PLAN_NAME[i],
# PLAN_CMD[i] (shell-quoted, run with eval)
plan() {
  local py="$1" pool="$2" sp out tag A
  PLAN_TAG=(); PLAN_CMD=(); PLAN_NAME=()
  # ======================= PYTHON INVOCATIONS (the only place the v3 data CLI is spelled out) =======================
  for sp in train val; do
    out="$sp"; [ -n "$NET" ] && out="${sp}_loop"
    tag="data_${out}${NET:+_net-$NET}_M${MS//,/-}${FAMILIES:+_fam-${FAMILIES//,/-}}${LIMIT:+_lim$LIMIT}"
    A=("$py" -m "$PKGMOD.data" generate "$sp" --M "$MS" --workers "$pool")
    [ -n "$NET" ] && A+=(--net "$NET")
    [ -n "$FAMILIES" ] && A+=(--families "$FAMILIES")
    [ -n "$LIMIT" ] && A+=(--limit "$LIMIT")
    PLAN_TAG+=("$tag"); PLAN_NAME+=("$tag"); PLAN_CMD+=("$(printf '%q ' "${A[@]}")")
  done
  for sp in train val; do
    out="$sp"; [ -n "$NET" ] && out="${sp}_loop"
    A=("$py" -m "$PKGMOD.data" count "$out")
    PLAN_TAG+=("-"); PLAN_NAME+=("count_$out"); PLAN_CMD+=("$(printf '%q ' "${A[@]}")")
  done
  # ====================================================================================================================
}

# ---------------------------------------------------------------- job side (run by SGE)
if [ "${MODE:-}" = job ]; then
  MS="$(dec "${MS_HEX:-}")"; FAMILIES="$(dec "${FAMILIES_HEX:-}")"; NET="$(dec "${NET_HEX:-}")"; LIMIT="${LIMIT:-}"; FORCE="${FORCE:-0}"
  THREADS=1
  # -V carried the submit shell's environment: drop HOI_* switches that would silently change the runs; env.sh then re-sets
  # the ones it owns (HOI_BACKEND / HOI_EXPECT_BACKEND / HOI_DATA_BACKEND = banded, HOI_DATA_TRAIN / HOI_DATA_VAL, HOI_REF_DIR)
  unset HOI_BACKEND HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA_TRAIN HOI_DATA_VAL HOI_DATA_LEGACY HOI_DATA_TIGHT HOI_NET_MAP
  source "$BUNDLE/scripts/env.sh"                 # cd to the bundle, HOI_* paths, threads 1, commit, venv, $PYTHON
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  # matplotlib cache: node-local $TMPDIR, else a folder under the results log dir (never the shared home cache)
  if [ -n "${TMPDIR:-}" ]; then MPLCONFIGDIR="$TMPDIR/mpl"; else MPLCONFIGDIR="$LOGDIR/mpl_cache_${JOB_ID:-$$}"; fi
  export MPLCONFIGDIR; mkdir -p "$MPLCONFIGDIR"
  export HOI_DATA="$V3DATA" HOI_MODELS="$BUNDLE/models"; unset HOI_NET_MAP HOI_DATA_TRAIN HOI_DATA_VAL
  # the v3 root and nothing else: never the v2 data/training/data_qexact or data/validation/data_qexact
  case "$HOI_DATA" in *data_qexact*) die "HOI_DATA=$HOI_DATA is a v2 root" ;; esac
  [ "$HOI_DATA" = "$BUNDLE/data/$RUN" ] || die "HOI_DATA=$HOI_DATA is not the v3 root $BUNDLE/data/$RUN"
  crlf_check
  [ -n "$NET" ] && check_v3_net "$NET"
  POOL="${NSLOTS:-${SLOTS:-1}}"
  hoi_banner "MODE=$MODE kind=$KIND" "M=$MS" "net=${NET:-none (base round)}" "families=${FAMILIES:-all}" "limit=${LIMIT:-none}" \
             "pool=$POOL (NSLOTS=${NSLOTS:-unset})" "force=$FORCE" "HOI_DATA=$HOI_DATA" "HOI_MODELS=$HOI_MODELS"
  # imports + versions (torch only when a net runs in the loop)
  MODS="numpy scipy"; [ -n "$NET" ] && MODS="$MODS torch"
  "$PYTHON" -c 'import sys, importlib
for m in sys.argv[1:]:
    print("import   :", m, importlib.import_module(m).__version__)' $MODS || die "python import of ($MODS) failed"
  # the package resolves HOI_DATA to the v3 root (paths.py reads it at import)
  PDATA="$("$PYTHON" -c 'from HighOrderIntegration import paths; print(paths.DATA)')" || die "import of HighOrderIntegration.paths failed"
  [ "$PDATA" = "$HOI_DATA" ] || die "paths.DATA=$PDATA differs from HOI_DATA=$HOI_DATA"
  mkdir -p "$JSONDIR" "$HOI_DATA"
  # provenance: commit + sha256 of every .py of the package, of the bundle copy of this script and of the copy SGE runs ($0)
  TMPD="${TMPDIR:-/tmp}"; SHAF="$TMPD/hoi_${RUN}_${KIND}_${JOB_ID:-$$}.sha"
  trap 'rm -f "$SHAF"' EXIT
  ( cd "$BUNDLE" && { sha256sum "scripts/$NAME"; find HighOrderIntegration -name '*.py' -not -path '*/__pycache__/*' | LC_ALL=C sort | xargs sha256sum; } ) > "$SHAF"
  SELF_SHA="$(sha256sum "$SELF" | cut -c1-64)"; SPOOL_SHA="$(sha256sum "$0" | cut -c1-64)"; SPOOL_PATH="$0"
  export SELF_SHA SPOOL_SHA SPOOL_PATH
  echo "deployed : $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt")"
  echo "script   : sha256 $SELF_SHA $SELF (bundle copy)"
  echo "script   : sha256 $SPOOL_SHA $0 (the copy SGE runs)"
  [ "$SELF_SHA" = "$SPOOL_SHA" ] || echo "WARNING: the bundle copy of this script differs from the copy SGE runs (edited after the qsub)"
  echo "sha256 of this script and of $(grep -c '[.]py$' "$SHAF") package .py files:"; sed 's/^/  /' "$SHAF"
  NETS="$NET"
  write_json() {   # path stage status rc command
    RUN_NAME="$RUN" KIND="$KIND" NETS="$NETS" MS="$MS" FAMILIES="$FAMILIES" LIMIT="$LIMIT" POOL="$POOL" \
    "$PYTHON" - "$1" "$2" "$3" "$4" "$5" "$SHAF" "$BUNDLE" <<'PY'
import json, os, sys, socket, time, hashlib
p, stage, status, rc, cmd, shaf, bundle = sys.argv[1:8]
sha = {}
for line in open(shaf):
    h, f = line.rstrip('\n').split(None, 1); sha[f.lstrip('*')] = h
nets = {}
for n in filter(None, os.environ.get('NETS', '').split(' ')):
    d = os.path.join(bundle, 'models', n); nets[n] = {}
    for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        fp = os.path.join(d, f)
        if os.path.isfile(fp): nets[n][f] = hashlib.sha256(open(fp, 'rb').read()).hexdigest()
d = dict(run=os.environ['RUN_NAME'], kind=os.environ['KIND'], stage=stage, status=status, rc=int(rc), command=cmd,
         job_id=os.environ.get('JOB_ID', ''), host=socket.gethostname(), date=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
         deployed_commit=open(os.path.join(bundle, 'DEPLOYED_COMMIT.txt')).readline().strip(), bundle=bundle,
         args=dict(M=os.environ.get('MS'), families=os.environ.get('FAMILIES') or None, limit=os.environ.get('LIMIT') or None,
                   net=os.environ.get('NETS') or None, pool=os.environ.get('POOL')),
         env={k: os.environ.get(k) for k in ('HOI_DATA', 'HOI_MODELS', 'HOI_ROOT', 'HOI_GIT_HASH', 'VENV', 'NSLOTS', 'OMP_NUM_THREADS',
                                             'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'HOI_BACKEND', 'HOI_DATA_BACKEND')},
         python=sys.version.split()[0], nets=nets, sha256=sha,
         script_sha256=dict(bundle_copy=os.environ.get('SELF_SHA'), spooled_copy=os.environ.get('SPOOL_SHA'), spooled_path=os.environ.get('SPOOL_PATH')),
         hoi_env={k: v for k, v in sorted(os.environ.items()) if k.startswith('HOI_')})
tmp = os.path.join(os.path.dirname(p), '.tmp_' + os.path.basename(p))
with open(tmp, 'w') as fh: json.dump(d, fh, indent=1)
os.replace(tmp, p)
PY
  }
  plan "$PYTHON" "$POOL"
  RCMAX=0
  for i in "${!PLAN_TAG[@]}"; do
    tag="${PLAN_TAG[$i]}"; cmd="${PLAN_CMD[$i]}"
    if [ "$tag" != "-" ] && [ -f "$JSONDIR/done_$tag.json" ] && [ "$FORCE" != 1 ]; then
      echo "skip     : $tag (done marker json/done_$tag.json; --force reruns)"; continue
    fi
    st="${PLAN_NAME[$i]}"
    [ "$tag" != "-" ] && write_json "$JSONDIR/provenance_${st}_${JOB_ID:-$$}.json" "$st" started -1 "$cmd"
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') $st"; echo "+ $cmd"
    set +e; eval "$cmd"; rc=$?; set -e
    echo "---------------- $(date -u '+%Y-%m-%dT%H:%M:%SZ') $st exit=$rc"
    [ "$rc" -gt "$RCMAX" ] && RCMAX=$rc
    if [ "$tag" != "-" ]; then
      if [ "$rc" -eq 0 ]; then write_json "$JSONDIR/done_$tag.json" "$st" done 0 "$cmd"
      else write_json "$JSONDIR/provenance_${st}_${JOB_ID:-$$}.json" "$st" failed "$rc" "$cmd"; fi
    fi
  done
  rm -f "$SHAF"
  echo "done: $(date -u '+%Y-%m-%dT%H:%M:%SZ') exit=$RCMAX"; exit $RCMAX
fi

# ---------------------------------------------------------------- submitter (run by hand)
QUEUE="${QUEUE:-ib.q}"; PE="${PE:-smp}"; SLOTS="${SLOTS:-24}"; VMEM="${VMEM:-}"; DRY_RUN=0; FORCE=0
MS="512,1024,2048"; FAMILIES=""; NET=""; LIMIT=""
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
usage() { sed -n '3,19p' "$0" | sed 's/^# \{0,1\}//'; }
need() { [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs a value"; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run)  DRY_RUN=1; shift ;;
    --force)    FORCE=1; shift ;;
    --net)      need "$@"; NET="$2"; shift 2 ;;
    --M)        need "$@"; MS="$2"; shift 2 ;;
    --families) need "$@"; FAMILIES="$2"; shift 2 ;;
    --limit)    need "$@"; LIMIT="$2"; shift 2 ;;
    --slots)    need "$@"; SLOTS="$2"; shift 2 ;;
    --pe)       need "$@"; PE="$2"; shift 2 ;;
    --queue)    need "$@"; QUEUE="$2"; shift 2 ;;
    --vmem)     need "$@"; VMEM="$2"; shift 2 ;;
    -h|--help)  usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done
case "$QUEUE" in *ibamd.q*) die "ibamd.q is not allowed" ;; esac
case "$SLOTS" in ''|*[!0-9]*|0) die "--slots must be a positive integer" ;; esac
[[ "$MS" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "--M takes a comma list of integers, e.g. 512,1024,2048"
for m in ${MS//,/ }; do [ $((10#$m)) -ge 512 ] || die "--M $m: every M must be >= 512 (Sanaa, 21 Oct; default 512,1024,2048)"; done
[ -z "$FAMILIES" ] || [[ "$FAMILIES" =~ ^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$ ]] || die "--families takes a comma list, e.g. F3,F4"
[ -z "$LIMIT" ] || [[ "$LIMIT" =~ ^[1-9][0-9]*$ ]] || die "--limit must be a positive integer"
[ -z "$NET" ] || [[ "$NET" =~ ^[A-Za-z0-9_.-]+$ ]] || die "--net takes a model name such as n2_v3"
[ -f "$VENV/bin/activate" ] || die "VENV='$VENV' has no bin/activate"
for f in "$SELF" "$BUNDLE/scripts/env.sh" "$BUNDLE/DEPLOYED_COMMIT.txt" \
         "$BUNDLE/HighOrderIntegration/ml/$RUN/data.py" "$BUNDLE/HighOrderIntegration/paths.py"; do
  [ -f "$f" ] || die "$f is missing"
done
crlf_check
[ -n "$NET" ] && check_v3_net "$NET"
case "$V3DATA" in *data_qexact*) die "data root $V3DATA is a v2 root" ;; esac
MEM=(); [ -n "$VMEM" ] && MEM=(-l "h_vmem=$VMEM")
VARS="HOI_BUNDLE=$BUNDLE,VENV=$VENV,THREADS=1,MODE=job,SLOTS=$SLOTS,FORCE=$FORCE,LIMIT=$LIMIT,MS_HEX=$(enc "$MS"),FAMILIES_HEX=$(enc "$FAMILIES"),NET_HEX=$(enc "$NET")"
Q=(qsub -N "${RUN}_${KIND}" -pe "$PE" "$SLOTS" -q "$QUEUE" "${MEM[@]}" -o "$LOGDIR/${RUN}_${KIND}.\$JOB_ID.log" -j y -cwd -V -v "$VARS" -terse "$SELF")
# the ONE-job rule (Sanaa, 21 Oct): no array, no hold, exactly one qsub in this file's submit path
case " ${Q[*]} " in *" -t "*|*" -hold_jid "*) echo "ERROR: internal: the qsub line has -t or -hold_jid" >&2; exit 3 ;; esac
NQSUB=0
count_qsub() { NQSUB=$((NQSUB + 1)); [ "$NQSUB" -eq 1 ] || { echo "ERROR: internal: qsub call number $NQSUB (exactly 1 allowed)" >&2; exit 3; }; }
echo "=================================================================="
echo "${RUN}_${KIND}  (ONE job, one qstat line)"
echo "  bundle   : $BUNDLE   commit $(head -1 "$BUNDLE/DEPLOYED_COMMIT.txt")"
if [ -n "$NET" ]; then echo "  round    : in-loop, net $NET -> train_loop, val_loop"; else echo "  round    : base -> train, val"; fi
# the 4-job sequence Sanaa runs by hand, in order (separate single jobs: no -hold_jid): data(base) -> train(base) -> data(--net n2_v3) -> train(--loop)
if [ -z "$NET" ]; then
  echo "  stage    : 1 of 4 (data, base round). Expects: the code only. Writes: $V3DATA/{train,val}/"
  echo "             next: 2 of 4 = scripts/submit_${RUN}_train.sh (trains n3_v3, n2_v3 on train/val)"
else
  echo "  stage    : 3 of 4 (data, in-loop round, net $NET). Expects: $BUNDLE/models/$NET/{manifest.json,weights.pt} (stage 2) -- present"
  echo "             writes: $V3DATA/{train_loop,val_loop}/; next: 4 of 4 = scripts/submit_${RUN}_train.sh --loop --name <new N2 name>"
  [ "$NET" = n2_v3 ] || echo "  WARNING  : --net $NET is not n2_v3 (the sequence uses the base-round N2 n2_v3)" >&2
fi
echo "  M        : $MS   families ${FAMILIES:-all}   limit ${LIMIT:-none}   force $FORCE"
echo "  slots    : -pe $PE $SLOTS on $QUEUE (data.py pool of $SLOTS single-threaded workers)"
echo "  memory   : ${VMEM:+h_vmem=$VMEM}${VMEM:-not requested (queue default)}"
echo "  venv     : $VENV"
echo "  data     : $V3DATA/"
echo "  logs     : $LOGDIR/    provenance + done markers: $JSONDIR/"
echo "=================================================================="
cd "$BUNDLE"
echo "${Q[*]}"
if [ "$DRY_RUN" = 1 ]; then
  echo "job-side commands (pool = \$NSLOTS = $SLOTS; a stage with json/done_<tag>.json is skipped unless --force):"
  plan python3 "$SLOTS"
  for i in "${!PLAN_TAG[@]}"; do
    t="${PLAN_TAG[$i]}"; s=""
    [ "$t" != "-" ] && [ -f "$JSONDIR/done_$t.json" ] && [ "$FORCE" != 1 ] && s="   [SKIP: done marker exists]"
    echo "  [${PLAN_NAME[$i]}] ${PLAN_CMD[$i]}$s"
  done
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
Watch:   qstat -u \$USER        tail -f $LOGDIR/${RUN}_${KIND}.$ID.log
Data:    $V3DATA/   provenance + done markers: $JSONDIR/
EOF
echo "JOBID ${RUN}_${KIND} $ID"
