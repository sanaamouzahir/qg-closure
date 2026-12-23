#!/bin/bash
#$ -S /bin/bash
#$ -N partI_1d
#$ -q ib.q@ibfdr-compute-0-0.local,ib.q@ibfdr-compute-0-1.local,ib.q@ibfdr-compute-0-2.local,ib.q@ibfdr-compute-0-4.local
#$ -pe smp 16
#$ -cwd
#$ -V
#$ -j y
# submit_partI_1d.sh -- ONE mseas SGE CPU job: the 1-D Part I runs of docs/SPEC_1D_PARTI_RUNS_20261223.md (block A: five cases x
# M 256..2048 to the new final times; references, evolution check, locked HERM ladder + 5 extra rungs, the 8 comparators' ladders
# and equal-error searches, costs with and without start-up on the recost and the stored tables; block B2 numbers; B1 optional).
# Queue / PE lines = the scripts of jobs 1906830 and 1904765 (ib.q on the four ibfdr-compute hosts, -pe smp 16). Never ibamd.q,
# never h_vmem. CPU only. No -l h_rt in the stored scripts either: the job stops itself at --deadline-h (default 60 h, exit 3).
# Code: pinned/7131a955_wt20261030/ = byte for byte the package of job 1906830 (commit 7131a955 + the 30 Oct rhem2.py / rhem3.py);
# the job runs p1_job.py of THIS folder (its docstring is the contract).
# UNPACK (ONE new folder; -n never overwrites):
#   cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml && unzip -n HOI_partI_1d_runs_20261223.zip
# DRY RUN (login node: manifest, package import, price tables, plan counts; runs and writes nothing), then SUBMIT, from ml/:
#   bash partI_1d_runs_20261223/submit_partI_1d.sh --dry-run
#   qsub partI_1d_runs_20261223/submit_partI_1d.sh
# B1 ON (optional sweep): qsub -v PARTI_B1=1 partI_1d_runs_20261223/submit_partI_1d.sh   (same run folder: B1 tasks are added to the
#   plan; everything already final is skipped, so B1 can be switched on at any resubmit)
# RESUME (deadline exit 3, a kill, a node loss): the same qsub line; every task with a final end.json is skipped.
ME=submit_partI_1d.sh
FOLDER=partI_1d_runs_20261223
MAN=partI_1d_runs_20261223_manifest.sha256
PIN=pinned/7131a955_wt20261030
CAMP=HERM_partI_1d_20261223
DRY=0; PASS=(); DEADLINE_H=60
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --deadline-h) DEADLINE_H="$2"; shift ;;
    --b1) export PARTI_B1=1 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
die() { echo "ERROR: $*" >&2; exit 2; }
if [ "$DRY" != 1 ]; then [ -n "${JOB_ID:-}" ] || die "a job script: qsub $FOLDER/$ME (or bash $FOLDER/$ME --dry-run)"; JID="$JOB_ID"; else JID=DRYRUN; fi
HOST="$(hostname 2>/dev/null)"
if [ "$DRY" != 1 ]; then
  case "$HOST" in ibamd*) die "running on $HOST (an ibamd node): refused";; esac
  echo "host $HOST, queue ${QUEUE:-?}, slots ${NSLOTS:-?}"
fi
F=""
_sd="$(cd "$(dirname "$0")" 2>/dev/null && pwd)"
for _p in "${SGE_O_WORKDIR:-}/$FOLDER" "${PWD:-}/$FOLDER" "${SGE_O_WORKDIR:-}" "${PWD:-}" "$_sd"; do
  if [ -n "$_p" ] && [ -f "$_p/$ME" ] && [ -d "$_p/$PIN" ]; then F="$(cd "$_p" && pwd)"; break; fi
done
[ -n "$F" ] || die "folder $FOLDER not found (SGE_O_WORKDIR=${SGE_O_WORKDIR:-} PWD=${PWD:-})"
D="$(cd "$F/../../.." && pwd)"
{ [ "$(basename "$(dirname "$F")")" = ml ] && [ -d "$D/HighOrderIntegration" ]; } || die "$F is not D/HighOrderIntegration/ml/$FOLDER"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
CR=$'\r'
for f in "$F/$ME" "$F/$MAN"; do [ -f "$f" ] || die "missing $f"; grep -qU "$CR" "$f" && die "CRLF line endings in $f"; done
mbad="$(cd "$F" && LC_ALL=C sha256sum -c "$MAN" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$mbad" ] || die "files do not match $MAN (stale or mixed deploy):
$mbad"
LISTED="$(awk '{p=$2; sub(/^\*/,"",p); print p}' "$F/$MAN")"
extra="$(cd "$F" && LC_ALL=C comm -23 <(find . -type f \( -name '*.py' -o -name '*.sh' -o -name '*.csv' -o -name '*.json' \) -not -path '*/__pycache__/*' | sed 's#^\./##' | LC_ALL=C sort) <(printf '%s\n' "$LISTED" | LC_ALL=C sort) | head -20)"
[ -z "$extra" ] || die "files in $F not in $MAN (stale extra files): $extra"
[ "$DRY" = 1 ] || cmp -s "$0" "$F/$ME" || die "the spooled job script differs from $F/$ME"
MSHA="$(sha256sum "$F/$MAN" | cut -c1-64)"
COMMIT="$(cat "$F/$PIN/COMMIT")"
R="$D/data/comparators/testing"
[ -d "$R" ] || die "missing $R"
[ "$DRY" = 1 ] || mkdir -p "$R/log/$CAMP" || die "mkdir $R/log/$CAMP"
IDF="$R/log/$CAMP/run_identity_${MSHA:0:16}.txt"
if [ -f "$IDF" ]; then read -r RD RT < "$IDF"; echo "resume: run date $RD time $RT ($IDF)"
else RD="$(date -u +%Y-%m-%d)"; RT="$(date -u +%H%M)"; [ "$DRY" = 1 ] || echo "$RD $RT" > "$IDF"; fi
RUN="run_${RD}_${RT}_partI"
O="$R/csv/$CAMP/$RUN"; L="$R/log/$CAMP/job_$JID"
PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
if [ "$DRY" != 1 ]; then
  [ -f "$VENV/bin/activate" ] || die "no venv $VENV"; source "$VENV/bin/activate"; PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
fi
export PYTHONPATH="$F/$PIN" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_RESULTS="$R/log/$CAMP/package_results_unused"
unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA HOI_NET_MAP HOI_ROOT HOI_PRICE_FAMILY_KEY HOI_PRICE_DIR HOI_TIMING_REPEATS HOI_TIMING_WARMUP HOI_LFORM HOI_REF_DIR HOI_REF_NOBUILD
NS="${NSLOTS:-16}"
B1ARG=(); [ "${PARTI_B1:-}" = 1 ] && B1ARG=(--b1)
echo "=================================================================="
echo "partI_1d job $JID   manifest $MSHA   commit $COMMIT   B1 ${PARTI_B1:-0}   deadline ${DEADLINE_H} h"
echo "  run  $RUN"; echo "  out  $O"; echo "  log  $L"
cd "$F" || die "cd $F"
if [ "$DRY" = 1 ]; then "$PY" -s p1_job.py preflight --out "$O" --workers "$NS" "${B1ARG[@]}"; RC=$?; [ "$RC" = 0 ] && echo "DRY RUN: READY. From $(dirname "$F"):  qsub $FOLDER/$ME"; exit $RC; fi
[ -f "$O/STOP.txt" ] && die "$O/STOP.txt exists: read it"
mkdir -p "$L" "$O" || die "mkdir $L $O"
cp "$F/$MAN" "$O/" 2>/dev/null
"$PY" -s p1_job.py all --out "$O" --workers "$NS" --deadline-h "$DEADLINE_H" "${B1ARG[@]}" 2>&1 | tee -a "$L/p1_job.log"; RC=${PIPESTATUS[0]}
echo "p1_job exit $RC (0 complete, 3 deadline: resubmit, 1 some task blocked: STATUS.txt)" | tee -a "$L/p1_job.log"
exit $RC
