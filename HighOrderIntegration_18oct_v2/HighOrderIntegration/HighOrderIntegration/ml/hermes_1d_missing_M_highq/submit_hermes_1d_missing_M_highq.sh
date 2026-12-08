#!/bin/bash
#$ -S /bin/bash
#$ -N herm_hq
#$ -q ib.q@ibfdr-compute-0-0.local,ib.q@ibfdr-compute-0-1.local,ib.q@ibfdr-compute-0-2.local,ib.q@ibfdr-compute-0-4.local
#$ -pe smp 16
#$ -cwd
#$ -V
#$ -j y
# submit_hermes_1d_missing_M_highq.sh -- ONE mseas SGE CPU job (10 Nov 2026): HERMES ONLY (plain Picard, rules g7_20261024, fallback
# = halves; NO comparator) on the four 1-D cells no job has run: two-front bistable Burgers M = 512, 2048 and Buckley-Leverett
# (T = 0.25) M = 512, 2048. The SAME code as jobs 1904765 / 1906611: ../hermes_1d_rerun/hermes_job.py, hermes_core.py,
# hermes_scheme.py and its pinned package (checked here against the rerun manifest), run by hermes_only_job.py with this folder's
# hermes_cases.py (the rerun's settings and ladders, only these grids). Stages: refs, hermes, trace_check, prices, assemble.
# Added (record only): after each HERMES rung's record is made exactly as before, ONE more traced run writes the per-step /
# per-attempt / per-pass / per-piece record and checks it is identical to the stored record (hermes_trace.py).
# UNPACK (ONE new folder beside hermes_1d_rerun; -n never overwrites), from D/HighOrderIntegration/ml:
#   unzip -n herm_1d_missing_M_highq_submit.zip && rm herm_1d_missing_M_highq_submit.zip
# DRY RUN (login node: guards, cells, references, output tree, trace anchors; runs nothing), then SUBMIT, from ml/:
#   bash hermes_1d_missing_M_highq/submit_hermes_1d_missing_M_highq.sh --dry-run
#   qsub -N hm_highq hermes_1d_missing_M_highq/submit_hermes_1d_missing_M_highq.sh
# RESUME (deadline exit 3, a kill, a node loss): the same qsub line; every finished run file and stage marker is kept.
# Options: --price-mode copy|measure (default copy: a (family, M) table jobs 1904765 / 1906611 measured is copied, every other is
#   measured on this node, alone, after the runs), --deadline-h H (150), --run-wall-cap-s S (3600), --only key[,key].
# OUTPUT (R = D/data/comparators/testing, C = HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators,
#   RUN = run_<UTC date>_<HHMM>_rules_g7_20261024_halves_missingM_highq): a SIBLING of the 1904765 / 1906611 run folders
#   R/json/C/RUN/<case_stem>__M<M>.json      the per-case JSON (schema hermes_1d_rerun_v1; comparator entries null)
#   R/csv/C/raw_runs_and_work/RUN/           runs/, traces/, references/, prices/, stage_markers/, trace_check.json
#   R/log/C/job_<JOB_ID>/hermes_job.log
# Never ibamd.q, never h_vmem. CPU only. Exit: 0 ok; 1 a unit / stage failed or a trace mismatch; 2 a guard refused; 3 deadline.
ME=submit_hermes_1d_missing_M_highq.sh
FOLDER=hermes_1d_missing_M_highq
MAN=hermes_1d_missing_M_highq_manifest.sha256
RFOLDER=hermes_1d_rerun
RMAN=hermes_1d_rerun_manifest.sha256
RMAN_SHA=b2dea10c998ef082a56a441ab9188f09f2edeeef113260f76d6fb479ecec6b1d
PIN=pinned/721cff9d_wt20261103
CAMP=HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators
RUN1904765=run_2026-11-03_2217_rules_g7_20261024_halves
RUN1906611=run_2026-11-10_0017_rules_g7_20261024_halves_missingM_lowq
TAG=missingM_highq
DRY=0; PMODE=copy; PASS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --price-mode) PMODE="$2"; shift ;;
    --only|--deadline-h|--run-wall-cap-s) PASS+=("$1" "$2"); shift ;;
    -h|--help) sed -n '9,33p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
die() { echo "ERROR: $*" >&2; exit 2; }
case "$PMODE" in copy|measure) ;; *) die "--price-mode copy or measure";; esac
if [ "$DRY" != 1 ]; then [ -n "${JOB_ID:-}" ] || die "a job script: qsub $FOLDER/$ME (or bash $FOLDER/$ME --dry-run)"; JID="$JOB_ID"; else JID=DRYRUN; fi
HOST="$(hostname 2>/dev/null)"
if [ "$DRY" != 1 ]; then
  case "$HOST" in ibamd*) die "running on $HOST (an ibamd node): refused; submit with the -q line of this script (ibfdr-compute ib.q only)";; esac
  echo "host $HOST, queue ${QUEUE:-?}, slots ${NSLOTS:-?}"
fi
F=""
_sd="$(cd "$(dirname "$0")" 2>/dev/null && pwd)"
for _p in "${SGE_O_WORKDIR:-}/$FOLDER" "${PWD:-}/$FOLDER" "${SGE_O_WORKDIR:-}" "${PWD:-}" "$_sd"; do
  if [ -n "$_p" ] && [ -f "$_p/$ME" ] && [ -f "$_p/hermes_only_job.py" ]; then F="$(cd "$_p" && pwd)"; break; fi
done
[ -n "$F" ] || die "folder $FOLDER not found (SGE_O_WORKDIR=${SGE_O_WORKDIR:-} PWD=${PWD:-})"
D="$(cd "$F/../../.." && pwd)"
{ [ "$(basename "$(dirname "$F")")" = ml ] && [ -d "$D/HighOrderIntegration" ]; } || die "$F is not D/HighOrderIntegration/ml/$FOLDER"
RR="$(dirname "$F")/$RFOLDER"
[ -f "$RR/hermes_job.py" ] || die "the rerun folder $RR (job 1904765's code) is missing"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
echo "folder $F; rerun code $RR; root D $D; package $RR/$PIN"
CR=$'\r'
for f in "$F/$ME" "$F/$MAN"; do [ -f "$f" ] || die "missing $f"; grep -qU "$CR" "$f" && die "CRLF line endings in $f"; done
mbad="$(cd "$F" && LC_ALL=C sha256sum -c "$MAN" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$mbad" ] || die "files do not match $MAN (stale or mixed deploy):
$mbad"
LISTED="$(awk '{p=$2; sub(/^\*/,"",p); print p}' "$F/$MAN")"
extra="$(cd "$F" && LC_ALL=C comm -23 <(find . -type f \( -name '*.py' -o -name '*.sh' \) -not -path '*/__pycache__/*' | sed 's#^\./##' | LC_ALL=C sort) <(printf '%s\n' "$LISTED" | LC_ALL=C sort) | head -20)"
[ -z "$extra" ] || die "files in $F not in $MAN (stale extra modules): $extra"
# the rerun code: its manifest must be the one of job 1904765 and every file it lists unchanged (same driver, core, scheme, package)
[ -f "$RR/$RMAN" ] || die "missing $RR/$RMAN"
[ "$(sha256sum "$RR/$RMAN" | cut -c1-64)" = "$RMAN_SHA" ] || die "$RR/$RMAN is not job 1904765's manifest ($RMAN_SHA)"
rbad="$(cd "$RR" && LC_ALL=C sha256sum -c "$RMAN" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$rbad" ] || die "the rerun folder differs from job 1904765's code:
$rbad"
[ "$DRY" = 1 ] || cmp -s "$0" "$F/$ME" || die "the spooled job script differs from $F/$ME"
MSHA="$(sha256sum "$F/$MAN" | cut -c1-64)"
REFSRC=""
if [ -f "$D/scripts/env.sh" ]; then REFSRC="$( ( set +u; source "$D/scripts/env.sh" >/dev/null 2>&1; echo "${HOI_REF_DIR:-}" ) 2>/dev/null | tail -1)"; fi
[ -n "$REFSRC" ] && [ ! -d "$REFSRC" ] && { echo "note: env.sh HOI_REF_DIR '$REFSRC' is not a folder: every reference is built in the job"; REFSRC=""; }
R="$D/data/comparators/testing"
[ -d "$R" ] || die "missing $R"
[ -d "$R/json/$CAMP/$RUN1904765" ] || die "job 1904765's json folder $R/json/$CAMP/$RUN1904765 is missing"
PSRC=""
for rn in "$RUN1904765" "$RUN1906611"; do
  p="$R/csv/$CAMP/raw_runs_and_work/$rn/prices"
  if [ -d "$p/csv" ]; then PSRC="${PSRC:+$PSRC,}$p"; else echo "note: no price tables in $p (not a copy source)"; fi
done
# no (case, M) of this lane may already be in the campaign (the plot script refuses a (case, M) found in two run folders)
for rn in $(ls "$R/json/$CAMP" 2>/dev/null); do
  case "$rn" in *_${TAG}) continue;; esac
  dup="$(ls "$R/json/$CAMP/$rn" 2>/dev/null | grep -E '^(bistable_burgers_two_front_start__bistable__r_8__a_1p5__eps_0p05__kappa0_0p05__n_exp_1__T_2__ic_fronts__fw_0p25|buckley_leverett__buckleyleverett)__M(512|2048)\.json$' | head -4)"
  [ -z "$dup" ] || die "$R/json/$CAMP/$rn already holds a cell of this lane: $dup"
done
[ "$DRY" = 1 ] || mkdir -p "$R/log/$CAMP" || die "mkdir $R/log/$CAMP"
IDF="$R/log/$CAMP/run_identity_${TAG}_${MSHA:0:16}.txt"
if [ -f "$IDF" ]; then read -r RD RT < "$IDF"; echo "resume: run date $RD time $RT ($IDF)"
else RD="$(date -u +%Y-%m-%d)"; RT="$(date -u +%H%M)"; [ "$DRY" = 1 ] || echo "$RD $RT" > "$IDF"; fi
RUN="run_${RD}_${RT}_rules_g7_20261024_halves_${TAG}"
W="$R/csv/$CAMP/raw_runs_and_work/$RUN"; J="$R/json/$CAMP/$RUN"; P="$R/png/$CAMP/$RUN"; L="$R/log/$CAMP/job_$JID"
PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
if [ "$DRY" != 1 ]; then
  [ -f "$VENV/bin/activate" ] || die "no venv $VENV"; source "$VENV/bin/activate"; PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
fi
export PYTHONPATH="$RR/$PIN" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_RESULTS="$R/log/$CAMP/package_results_unused"
export HERMES_RERUN_DIR="$RR"
unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA HOI_NET_MAP HOI_ROOT HOI_PRICE_FAMILY_KEY HOI_PRICE_DIR HOI_TIMING_REPEATS HOI_TIMING_WARMUP
NS="${NSLOTS:-16}"
# --plots-script: only the rerun's preflight file check (the plots stage is not run by hermes_only_job.py)
ARGS=(--root "$D" --work "$W" --json-out "$J" --png-out "$P" --log "$L" --job-id "$JID" --workers "$NS" --ref-src "$REFSRC"
      --price-src "$PSRC" --price-mode "$PMODE" --plots-script "$RR/plots/hermes_plots.py" "${PASS[@]}")
echo "=================================================================="
echo "hermes_1d_missing_M_highq job $JID   HERMES only   manifest $MSHA"
echo "  run      $RUN"
echo "  work     $W"
echo "  json     $J"
echo "  log      $L"
echo "  ref src  ${REFSRC:-(none: built in the job)}"
echo "  prices   mode $PMODE, copied from ${PSRC:-(none)} when present"
cd "$F" || die "cd $F"
if [ "$DRY" = 1 ]; then "$PY" -s hermes_only_job.py preflight "${ARGS[@]}" --dry-run; RC=$?; [ "$RC" = 0 ] && echo "DRY RUN: READY. From $(dirname "$F"):  qsub -N hm_highq $FOLDER/$ME"; exit $RC; fi
mkdir -p "$L" || die "mkdir $L"
"$PY" -s hermes_only_job.py run "${ARGS[@]}" 2>&1 | tee -a "$L/hermes_job.log"; RC=${PIPESTATUS[0]}
echo "hermes_only_job exit $RC" | tee -a "$L/hermes_job.log"
exit $RC
