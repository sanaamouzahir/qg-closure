#!/bin/bash
#$ -S /bin/bash
#$ -N herm_missM
#$ -q ib.q@ibfdr-compute-0-0.local,ib.q@ibfdr-compute-0-1.local,ib.q@ibfdr-compute-0-2.local,ib.q@ibfdr-compute-0-4.local
#$ -pe smp 16
#$ -cwd
#$ -V
#$ -j y
# submit_hermes_1d_missing_M.sh -- ONE mseas SGE CPU job per tier (9 Nov 2026): the (case, M) cells of the 1-D HERMES rerun that job
# 1904765 did not run, so every case has M = 256, 512, 1024, 2048. The SAME code as job 1904765: ../hermes_1d_rerun/hermes_job.py,
# hermes_core.py, hermes_scheme.py and its pinned package (checked here against the rerun manifest), run by missing_job.py with this
# folder's hermes_cases.py (the rerun's settings and ladders, only the missing grids). HERMES = plain Picard, rules g7_20261024,
# fallback = halves; the same 8 comparators, ladders and exact equal-error search; the same references, costing and JSON schema.
# Tiers: --tier lowq (Fisher-KPP, cubic flux, Zeldovich r = 20, steep Burgers shock: 8 cells) FIRST; --tier highq (Buckley-Leverett x3,
# two-front bistable Burgers x2, Zeldovich r = 40: 16 cells) optional, after it.
# UNPACK (ONE new folder beside hermes_1d_rerun; -n never overwrites), from D/HighOrderIntegration/ml:
#   unzip -n herm_1d_missing_M_submit.zip && rm herm_1d_missing_M_submit.zip
# DRY RUN (login node: guards, cells, references, output tree; runs nothing), then SUBMIT, from ml/:
#   bash hermes_1d_missing_M/submit_hermes_1d_missing_M.sh --tier lowq --dry-run
#   qsub -N hm_lowq hermes_1d_missing_M/submit_hermes_1d_missing_M.sh --tier lowq
# RESUME (deadline exit 3, a kill, a node loss): the same qsub line; every finished run file and stage marker is kept.
# Options: --tier lowq|highq (required), --price-mode copy|measure (default copy: a (family, M) price table job 1904765 measured is
#   copied from its prices folder, every other table is measured on this node, alone, after the runs), --deadline-h H (150),
#   --run-wall-cap-s S (3600), --unit-budget-h H (24), --only key[,key] (restrict to some cells, e.g. F7_fisher_kpp__M2048).
# OUTPUT (R = D/data/comparators/testing, C = HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators,
#   RUN = run_<UTC date>_<HHMM>_rules_g7_20261024_halves_missingM_<tier>): a SIBLING of job 1904765's run folder
#   R/json/C/RUN/<case_stem>__M<M>.json      the per-case JSON (schema hermes_1d_rerun_v1), merged by herm_plots_v2.py --json R/json/C
#   R/csv/C/raw_runs_and_work/RUN/           runs/, search/, references/, prices/, stage_markers/
#   R/log/C/job_<JOB_ID>/hermes_job.log
# Never ibamd.q, never h_vmem. CPU only. Exit: 0 ok; 1 a unit / stage failed; 2 a guard refused; 3 deadline (resubmit).
ME=submit_hermes_1d_missing_M.sh
FOLDER=hermes_1d_missing_M
MAN=hermes_1d_missing_M_manifest.sha256
RFOLDER=hermes_1d_rerun
RMAN=hermes_1d_rerun_manifest.sha256
RMAN_SHA=b2dea10c998ef082a56a441ab9188f09f2edeeef113260f76d6fb479ecec6b1d
PIN=pinned/721cff9d_wt20261103
CAMP=HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators
RUN1904765=run_2026-11-03_2217_rules_g7_20261024_halves
DRY=0; TIER=""; PMODE=copy; PASS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --tier) TIER="$2"; shift ;;
    --price-mode) PMODE="$2"; shift ;;
    --only|--deadline-h|--run-wall-cap-s|--unit-budget-h) PASS+=("$1" "$2"); shift ;;
    -h|--help) sed -n '9,32p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
die() { echo "ERROR: $*" >&2; exit 2; }
case "$TIER" in lowq|highq) ;; *) die "--tier lowq or --tier highq is required";; esac
case "$PMODE" in copy|measure) ;; *) die "--price-mode copy or measure";; esac
if [ "$DRY" != 1 ]; then [ -n "${JOB_ID:-}" ] || die "a job script: qsub $FOLDER/$ME --tier $TIER (or bash $FOLDER/$ME --tier $TIER --dry-run)"; JID="$JOB_ID"; else JID=DRYRUN; fi
HOST="$(hostname 2>/dev/null)"
if [ "$DRY" != 1 ]; then
  case "$HOST" in ibamd*) die "running on $HOST (an ibamd node): refused; submit with the -q line of this script (ibfdr-compute ib.q only)";; esac
  echo "host $HOST, queue ${QUEUE:-?}, slots ${NSLOTS:-?}"
fi
F=""
_sd="$(cd "$(dirname "$0")" 2>/dev/null && pwd)"
for _p in "${SGE_O_WORKDIR:-}/$FOLDER" "${PWD:-}/$FOLDER" "${SGE_O_WORKDIR:-}" "${PWD:-}" "$_sd"; do
  if [ -n "$_p" ] && [ -f "$_p/$ME" ] && [ -f "$_p/missing_job.py" ]; then F="$(cd "$_p" && pwd)"; break; fi
done
[ -n "$F" ] || die "folder $FOLDER not found (SGE_O_WORKDIR=${SGE_O_WORKDIR:-} PWD=${PWD:-})"
D="$(cd "$F/../../.." && pwd)"
{ [ "$(basename "$(dirname "$F")")" = ml ] && [ -d "$D/HighOrderIntegration" ]; } || die "$F is not D/HighOrderIntegration/ml/$FOLDER"
RR="$(dirname "$F")/$RFOLDER"
[ -f "$RR/hermes_job.py" ] || die "the rerun folder $RR (job 1904765's code) is missing"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
echo "folder $F; rerun code $RR; root D $D; package $RR/$PIN; tier $TIER"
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
PSRC="$R/csv/$CAMP/raw_runs_and_work/$RUN1904765/prices"
[ -d "$PSRC/csv" ] || die "job 1904765's price tables $PSRC/csv are missing"
[ "$DRY" = 1 ] || mkdir -p "$R/log/$CAMP" || die "mkdir $R/log/$CAMP"
IDF="$R/log/$CAMP/run_identity_missingM_${TIER}_${MSHA:0:16}.txt"
if [ -f "$IDF" ]; then read -r RD RT < "$IDF"; echo "resume: run date $RD time $RT ($IDF)"
else RD="$(date -u +%Y-%m-%d)"; RT="$(date -u +%H%M)"; [ "$DRY" = 1 ] || echo "$RD $RT" > "$IDF"; fi
RUN="run_${RD}_${RT}_rules_g7_20261024_halves_missingM_${TIER}"
W="$R/csv/$CAMP/raw_runs_and_work/$RUN"; J="$R/json/$CAMP/$RUN"; P="$R/png/$CAMP/$RUN"; L="$R/log/$CAMP/job_$JID"
PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
if [ "$DRY" != 1 ]; then
  [ -f "$VENV/bin/activate" ] || die "no venv $VENV"; source "$VENV/bin/activate"; PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
fi
export PYTHONPATH="$RR/$PIN" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_RESULTS="$R/log/$CAMP/package_results_unused"
export HERMES_RERUN_DIR="$RR" HERMES_MISSING_TIER="$TIER"
unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA HOI_NET_MAP HOI_ROOT HOI_PRICE_FAMILY_KEY HOI_PRICE_DIR HOI_TIMING_REPEATS HOI_TIMING_WARMUP
NS="${NSLOTS:-16}"
# --plots-script: only the rerun's preflight file check (the plots stage is not run by missing_job.py)
ARGS=(--root "$D" --work "$W" --json-out "$J" --png-out "$P" --log "$L" --job-id "$JID" --workers "$NS" --ref-src "$REFSRC"
      --price-src "$PSRC" --price-mode "$PMODE" --plots-script "$RR/plots/hermes_plots.py" "${PASS[@]}")
echo "=================================================================="
echo "hermes_1d_missing_M job $JID   tier $TIER   manifest $MSHA"
echo "  run      $RUN"
echo "  work     $W"
echo "  json     $J"
echo "  log      $L"
echo "  ref src  ${REFSRC:-(none: built in the job)}"
echo "  prices   mode $PMODE, copied from $PSRC when present"
cd "$F" || die "cd $F"
if [ "$DRY" = 1 ]; then "$PY" -s missing_job.py preflight "${ARGS[@]}" --dry-run; RC=$?; [ "$RC" = 0 ] && echo "DRY RUN: READY. From $(dirname "$F"):  qsub -N hm_$TIER $FOLDER/$ME --tier $TIER"; exit $RC; fi
mkdir -p "$L" || die "mkdir $L"
"$PY" -s missing_job.py run "${ARGS[@]}" 2>&1 | tee -a "$L/hermes_job.log"; RC=${PIPESTATUS[0]}
echo "missing_job exit $RC" | tee -a "$L/hermes_job.log"
exit $RC
