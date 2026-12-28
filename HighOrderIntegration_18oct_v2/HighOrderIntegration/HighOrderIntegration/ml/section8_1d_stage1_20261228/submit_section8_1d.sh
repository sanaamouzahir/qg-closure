#!/bin/bash
#$ -S /bin/bash
#$ -N s8_1d
#$ -q ib.q@ibfdr-compute-0-0.local,ib.q@ibfdr-compute-0-1.local,ib.q@ibfdr-compute-0-2.local,ib.q@ibfdr-compute-0-4.local
#$ -pe smp 16
#$ -cwd
#$ -V
#$ -j y
# submit_section8_1d.sh -- ONE mseas SGE CPU job: Stage 1 (one dimension) of SPEC "experiments of Section 8, HERM Part I" (28 Dec 2026):
# four cases x M 256..2048; the new HERM(3,1) (switch on) on the final job's ladder; ARK4, SBDF4, SBDF5, Adams-Pade (5 steps) on the
# HERM N then doubling (ARK5 only with qsub -v S8_WITH_ARK5=1); ETDRK4 reused; then the tables and ANSWERS.md.
# A gate task runs first (stored references, new-HERM identity, price coverage); if it fails, the job stops before any production run.
# v2 (Sanaa 28 Dec): piece tolerance tol_p = 1e-7 in EVERY run (the final job ran the Burgers sine-decay case with tol_p 3e-10);
# full-step tolerance 3e-10 unchanged; the identity gate runs at the locked tolerances. Per-run end cause recorded (dt/32 by piece exit).
# Queue / PE lines = the final 1-D job's submit_partI_1d.sh and the theory sweep: ib.q on the four ibfdr-compute hosts, -pe smp 16.
# Never ibamd.q, never h_vmem, CPU only, no h_rt: the job stops itself at --deadline-h (default 60 h, exit 3 = resubmit).
# Code: pinned/7131a955_wt20261030/ = byte for byte the final job's pinned package; the job's own files sit in this folder.
# References: the final job's stored Radau references, READ ONLY:
#   data/comparators/testing/csv/HERM_partI_1d_20261223/run_2026-12-23_1932_partI/references
# UNPACK (ONE new folder; -n never overwrites):
#   cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml && unzip -n HOI_section8_1d_stage1_20261228_v2.zip
# DRY RUN (login node: manifest, package import, price tables, reference files, plan counts, wall estimate; runs and writes nothing):
#   bash section8_1d_stage1_20261228_v2/submit_section8_1d.sh --dry-run
#   qsub section8_1d_stage1_20261228_v2/submit_section8_1d.sh
# RESUME (deadline exit 3, a kill, a node loss): the same qsub line; every task with a final end.json is skipped.
ME=submit_section8_1d.sh
FOLDER=section8_1d_stage1_20261228_v2
MAN=section8_1d_stage1_20261228_v2_manifest.sha256
PIN=pinned/7131a955_wt20261030
CAMP=HERM_partI_section8_1d_20261228
REFS_REL=csv/HERM_partI_1d_20261223/run_2026-12-23_1932_partI/references
DRY=0; DEADLINE_H=60
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --deadline-h) DEADLINE_H="$2"; shift ;;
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
REFS="$R/$REFS_REL"
[ -d "$REFS" ] || die "missing the stored references $REFS"
[ "$DRY" = 1 ] || mkdir -p "$R/log/$CAMP" || die "mkdir $R/log/$CAMP"
IDF="$R/log/$CAMP/run_identity_${MSHA:0:16}${S8_WITH_ARK5:+_ark5}.txt"
if [ -f "$IDF" ]; then read -r RD RT < "$IDF"; echo "resume: run date $RD time $RT ($IDF)"
else RD="$(date -u +%Y-%m-%d)"; RT="$(date -u +%H%M)"; [ "$DRY" = 1 ] || echo "$RD $RT" > "$IDF"; fi
RUN="run_${RD}_${RT}_s8v2${S8_WITH_ARK5:+_ark5}"
O="$R/csv/$CAMP/$RUN"; L="$R/log/$CAMP/job_$JID"
PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
if [ "$DRY" != 1 ]; then
  [ -f "$VENV/bin/activate" ] || die "no venv $VENV"; source "$VENV/bin/activate"; PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
fi
export PYTHONPATH="$F/$PIN" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_RESULTS="$R/log/$CAMP/package_results_unused"
unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA HOI_NET_MAP HOI_ROOT HOI_PRICE_FAMILY_KEY HOI_PRICE_DIR HOI_TIMING_REPEATS HOI_TIMING_WARMUP HOI_LFORM HOI_REF_DIR HOI_REF_NOBUILD S8_EXPECTED_REFS
NS="${NSLOTS:-16}"
echo "=================================================================="
echo "s8_1d job $JID   manifest $MSHA   commit $COMMIT   deadline ${DEADLINE_H} h   ARK5 ${S8_WITH_ARK5:-off}"
echo "  run  $RUN"; echo "  out  $O"; echo "  log  $L"; echo "  references (read only)  $REFS"
cd "$F" || die "cd $F"
if [ "$DRY" = 1 ]; then "$PY" -s st1_job.py preflight --out "$O" --workers "$NS" --ref-dir "$REFS"; RC=$?; [ "$RC" = 0 ] && echo "DRY RUN: READY. From $(dirname "$F"):  qsub $FOLDER/$ME"; exit $RC; fi
[ -f "$O/STOP.txt" ] && die "$O/STOP.txt exists: read it"
mkdir -p "$L" "$O" || die "mkdir $L $O"
cp "$F/$MAN" "$O/" 2>/dev/null
"$PY" -s st1_job.py all --out "$O" --workers "$NS" --deadline-h "$DEADLINE_H" --ref-dir "$REFS" 2>&1 | tee -a "$L/st1_job.log"; RC=${PIPESTATUS[0]}
echo "st1_job exit $RC (0 complete, 3 deadline: resubmit, 1 some task not final: STATUS.txt, 2 refused / gate failed: STOP.txt)" | tee -a "$L/st1_job.log"
exit $RC
