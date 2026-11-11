#!/bin/bash
#$ -S /bin/bash
#$ -N lform_recost
#$ -q ib.q@ibfdr-compute-0-0.local,ib.q@ibfdr-compute-0-1.local,ib.q@ibfdr-compute-0-2.local,ib.q@ibfdr-compute-0-4.local
#$ -pe smp 16
#$ -cwd
#$ -V
#$ -j y
# submit_lform_recost.sh -- ONE mseas SGE CPU job (10 Nov 2026): RE-COSTING ONLY, no scheme is run. Re-measures the 1-D price
# tables of job 1904765 with the 10 Nov L-form code (equations/operators.py HOI_LFORM: legacy = old path, vec = item 1, analytic =
# items 1 + 2) by the SAME CLI and protocol as 1904765 (benchmark/prices.py --state u0 --gmres-m-max 1000, one table at a time,
# single thread), then re-prices every stored run of job 1904765 (HERMES + ARK3, ARK3-NI, SDIRK3, SSPRK3, ETDRK4, EXPRB43, ROS3P,
# BDF4) with hermes_core.price_record under the original and the three new tables. README.md = what it does and writes.
# The 16 slots keep the node quiet for the single-threaded price measurement (the 1904765 protocol: prices measured alone).
# UNPACK (ONE new folder; -n never overwrites):
#   cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml && mv lform_speed_recost lform_speed_recost_failed_1906625 && unzip -n HOI_lform_speed_recost_20261111.zip && rm HOI_lform_speed_recost_20261111.zip
#   (11 Nov: the mv is REQUIRED -- unzip -n keeps old files; the 10 Nov folder holds the echo bug of job 1906625)
# DRY RUN (login node: manifest, package, source folders, child-env check, stage-0 price call path in dry mode; measures and writes nothing), then SUBMIT, from ml/:
#   bash lform_speed_recost/submit_lform_recost.sh --dry-run
#   qsub lform_speed_recost/submit_lform_recost.sh
# RESUME: the same qsub line (finished tables and stages are kept). Options: --only case_id[,case_id] (restrict cases).
# OUTPUT (R = D/data/comparators/testing, C = HERMES_1d_rerun/lform_speed_recost_job1904765, RUN = run_<UTC date>_<HHMM>):
#   R/csv/C/RUN/   prices_{legacy,vec,analytic}/, unit_prices.csv, recost_runs.csv, recost_pairs.csv, recost_by_scheme.csv, SUMMARY.json
#   R/json/C/RUN/<case_stem>__M<M>.json   per case (schema lform_recost_v1)
#   R/log/C/job_<JOB_ID>/lform_recost.log
# READS ONLY (never writes): the 1904765 folders R/csv/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators/raw_runs_and_work/<SRC_RUN>
#   (runs/, prices/) and R/json/HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators/<SRC_RUN>.
# Exit: 0 OK; 1 a table / row failed or the reproduction check failed (listed in SUMMARY.json); 2 a guard refused.
ME=submit_lform_recost.sh
FOLDER=lform_speed_recost
MAN=lform_speed_recost_manifest.sha256
PIN=pinned/package
SRC_CAMP=HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators
SRC_RUN=run_2026-11-03_2217_rules_g7_20261024_halves
CAMP=HERMES_1d_rerun/lform_speed_recost_job1904765
DRY=0; PASS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --only) PASS+=("$1" "$2"); shift ;;
    -h|--help) sed -n '9,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
die() { echo "ERROR: $*" >&2; exit 2; }
if [ "$DRY" != 1 ]; then [ -n "${JOB_ID:-}" ] || die "a job script: qsub $FOLDER/$ME (or bash $FOLDER/$ME --dry-run)"; JID="$JOB_ID"; else JID=DRYRUN; fi
HOST="$(hostname 2>/dev/null)"
if [ "$DRY" != 1 ]; then
  case "$HOST" in ibamd*) die "running on $HOST (an ibamd node): refused; submit with the -q line of this script (ibfdr-compute ib.q only)";; esac
  echo "host $HOST, queue ${QUEUE:-?}, slots ${NSLOTS:-?}"
fi
F=""
_sd="$(cd "$(dirname "$0")" 2>/dev/null && pwd)"
for _p in "${SGE_O_WORKDIR:-}/$FOLDER" "${PWD:-}/$FOLDER" "${SGE_O_WORKDIR:-}" "${PWD:-}" "$_sd"; do
  if [ -n "$_p" ] && [ -f "$_p/$ME" ] && [ -f "$_p/lform_recost_job.py" ]; then F="$(cd "$_p" && pwd)"; break; fi
done
[ -n "$F" ] || die "folder $FOLDER not found (SGE_O_WORKDIR=${SGE_O_WORKDIR:-} PWD=${PWD:-})"
D="$(cd "$F/../../.." && pwd)"
{ [ "$(basename "$(dirname "$F")")" = ml ] && [ -d "$D/HighOrderIntegration" ]; } || die "$F is not D/HighOrderIntegration/ml/$FOLDER"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
echo "folder $F; root D $D; package $F/$PIN"
CR=$'\r'
for f in "$F/$ME" "$F/$MAN"; do [ -f "$f" ] || die "missing $f"; grep -qU "$CR" "$f" && die "CRLF line endings in $f"; done
mbad="$(cd "$F" && LC_ALL=C sha256sum -c "$MAN" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$mbad" ] || die "files do not match $MAN (stale or mixed deploy):
$mbad"
LISTED="$(awk '{p=$2; sub(/^\*/,"",p); print p}' "$F/$MAN")"
extra="$(cd "$F" && LC_ALL=C comm -23 <(find . -type f \( -name '*.py' -o -name '*.sh' \) -not -path '*/__pycache__/*' | sed 's#^\./##' | LC_ALL=C sort) <(printf '%s\n' "$LISTED" | LC_ALL=C sort) | head -20)"
[ -z "$extra" ] || die "files in $F not in $MAN (stale extra modules): $extra"
[ "$DRY" = 1 ] || cmp -s "$0" "$F/$ME" || die "the spooled job script differs from $F/$ME"
MSHA="$(sha256sum "$F/$MAN" | cut -c1-64)"
R="$D/data/comparators/testing"
[ -d "$R" ] || die "missing $R"
SW="$R/csv/$SRC_CAMP/raw_runs_and_work/$SRC_RUN"; SJ="$R/json/$SRC_CAMP/$SRC_RUN"
[ -d "$SW/runs" ] || die "missing the 1904765 raw runs $SW/runs"; [ -d "$SW/prices/csv" ] || die "missing the 1904765 price tables $SW/prices/csv"; [ -d "$SJ" ] || die "missing $SJ"
[ "$DRY" = 1 ] || mkdir -p "$R/log/$CAMP" || die "mkdir $R/log/$CAMP"
IDF="$R/log/$CAMP/run_identity_${MSHA:0:16}.txt"
if [ -f "$IDF" ]; then read -r RD RT < "$IDF"; echo "resume: run date $RD time $RT ($IDF)"
else RD="$(date -u +%Y-%m-%d)"; RT="$(date -u +%H%M)"; [ "$DRY" = 1 ] || echo "$RD $RT" > "$IDF"; fi
RUN="run_${RD}_${RT}"
O="$R/csv/$CAMP/$RUN"; J="$R/json/$CAMP/$RUN"; L="$R/log/$CAMP/job_$JID"
PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
if [ "$DRY" != 1 ]; then
  [ -f "$VENV/bin/activate" ] || die "no venv $VENV"; source "$VENV/bin/activate"; PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
fi
export PYTHONPATH="$F/$PIN:$F" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_RESULTS="$R/log/$CAMP/package_results_unused"
unset HOI_LFORM HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA HOI_NET_MAP HOI_ROOT HOI_PRICE_FAMILY_KEY HOI_PRICE_DIR HOI_TIMING_REPEATS HOI_TIMING_WARMUP
ARGS=(--src-work "$SW" --src-json "$SJ" --out "$O" --json-out "$J" "${PASS[@]}")
echo "=================================================================="
echo "lform_recost job $JID   manifest $MSHA"
echo "  source   $SW"
echo "  out      $O"
echo "  json     $J"
echo "  log      $L"
cd "$F" || die "cd $F"
if [ "$DRY" = 1 ]; then "$PY" -s lform_recost_job.py preflight "${ARGS[@]}" --dry-run; RC=$?; [ "$RC" = 0 ] && echo "DRY RUN: READY. From $(dirname "$F"):  qsub $FOLDER/$ME"; exit $RC; fi
mkdir -p "$L" || die "mkdir $L"
"$PY" -s lform_recost_job.py all "${ARGS[@]}" 2>&1 | tee -a "$L/lform_recost.log"; RC=${PIPESTATUS[0]}
echo "lform_recost_job exit $RC" | tee -a "$L/lform_recost.log"
exit $RC
