#!/bin/bash
#$ -S /bin/bash
#$ -N herm1d_g10port
#$ -q ib.q@ibfdr-compute-0-0.local,ib.q@ibfdr-compute-0-1.local,ib.q@ibfdr-compute-0-2.local,ib.q@ibfdr-compute-0-4.local
#$ -pe smp 16
#$ -cwd
#$ -V
#$ -j y
#$ -o hermes_1d_g10port_$JOB_ID.log
# submit_hermes_1d_g10port.sh -- ONE mseas SGE CPU job (5 Nov 2026, spec experiments/spec/HERM_1D_G10PORT_RERUN_spec.md v1; run list and
# per-switch decisions in LOG.md): the 1-D scheme with the applicable g10 changes ported (FD J.f, relative piece stop with the
# 1e-7 cap and the e_ref fix, quintic predictor also after a fallback, skip the full dt after a fallback, the estimate without the
# extra shifted solve; inexact solves and warm start do not apply: direct banded solves), on the 31 high-q cells of group_meeting_plots/ + Fisher-KPP M 256 (the 7 losing
# cells of job 1904765 among them): plain Picard (all cells) and Picard + NN2 (n2_v3_loop1, also in the halves pieces; high-q
# cells) under the new rules; the 8 comparators reused from job 1904765 + new points only where the exact equal-error search needs them.
# FOLDER: D/HighOrderIntegration/ml/hermes_1d_g10port/ beside ml/hermes_1d_rerun/ (its pinned package and modules are imported
# read only; their sha256 are checked).
# DRY RUN (login node: imports, sha256 checks, cells, sources; runs and writes nothing), then SUBMIT, both from D/HighOrderIntegration/ml/:
#   bash hermes_1d_g10port/submit_hermes_1d_g10port.sh --dry-run
#   qsub hermes_1d_g10port/submit_hermes_1d_g10port.sh
# RESUME (exit 3 deadline, a kill, a node loss): the same qsub line; every finished run file and stage marker is kept.
# Options: --only key[,key] (cells, e.g. F7_fisher_kpp or F7_fisher_kpp__M256), --deadline-h H (default 150), --run-wall-cap-s S
#   (default 3600), --unit-budget-h H (default 24).
# Queue ib.q on the four ibfdr-compute hosts (the node type of job 1904765's price tables; an ibamd host is refused), -pe smp 16
#   (16 single-threaded workers), qg-env python. Never ibamd.q, never h_vmem. CPU only.
# OUTPUT (R = D/data/comparators/testing, C = HERMES_1d_g10port_rerun, RUN = run_<UTC date>_<HHMM>_rules_g10-1d):
#   R/json/C/RUN/<arm>/<case_stem>__M<M>.json     the per-(arm, cell) JSON (schema hermes_1d_rerun_v1 + rule_set, arm, switches)
#   R/csv/C/report/RUN/REPORT.md, report_rows.csv  per (case, M): old vs new rules, every rung vs its strongest competitor
#   R/png/C/RUN/<arm>/...                          the rerun plotting script per arm
#   R/csv/C/raw_runs_and_work/RUN/                 runs/, search/, identity/, references/, prices/, stage_markers/, SEED_LOG.json
#   R/log/C/job_<JOB_ID>/g10_job.log               the job log (also ml/hermes_1d_g10port_<JOB_ID>.log, the SGE output)
# Exit: 0 every stage OK; 1 a unit / stage failed (listed; the rest written); 2 a guard refused (preflight, identity); 3 deadline.
ME=submit_hermes_1d_g10port.sh
FOLDER=hermes_1d_g10port
MAN=hermes_1d_g10port_manifest.sha256
RERUN=hermes_1d_rerun
PIN=pinned/721cff9d_wt20261103
CAMP=HERMES_1d_g10port_rerun
OLDCAMP=HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators
OLDRUN=run_2026-11-03_2217_rules_g7_20261024_halves
DRY=0; PASS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --only|--deadline-h|--run-wall-cap-s|--unit-budget-h) PASS+=("$1" "$2"); shift ;;
    -h|--help) sed -n '10,36p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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
  if [ -n "$_p" ] && [ -f "$_p/$ME" ] && [ -f "$_p/g10_job.py" ]; then F="$(cd "$_p" && pwd)"; break; fi
done
[ -n "$F" ] || die "folder $FOLDER not found (SGE_O_WORKDIR=${SGE_O_WORKDIR:-} PWD=${PWD:-})"
D="$(cd "$F/../../.." && pwd)"
{ [ "$(basename "$(dirname "$F")")" = ml ] && [ -d "$D/HighOrderIntegration" ]; } || die "$F is not D/HighOrderIntegration/ml/$FOLDER"
RF="$(dirname "$F")/$RERUN"
[ -f "$RF/hermes_core.py" ] && [ -d "$RF/$PIN/HighOrderIntegration" ] || die "the rerun folder $RF (hermes_core.py, $PIN/) is missing"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
echo "folder $F; root D $D; rerun code $RF; package $RF/$PIN"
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
REFSRC=""
if [ -f "$D/scripts/env.sh" ]; then REFSRC="$( ( set +u; source "$D/scripts/env.sh" >/dev/null 2>&1; echo "${HOI_REF_DIR:-}" ) 2>/dev/null | tail -1)"; fi
[ -n "$REFSRC" ] && [ ! -d "$REFSRC" ] && REFSRC=""
R="$D/data/comparators/testing"
[ -d "$R" ] || die "missing $R"
W0="$R/csv/$OLDCAMP/raw_runs_and_work/$OLDRUN"
[ -d "$W0/runs" ] || die "the rerun work folder $W0/runs (job 1904765) is missing"
[ "$DRY" = 1 ] || mkdir -p "$R/log/$CAMP" || die "mkdir $R/log/$CAMP"
IDF="$R/log/$CAMP/run_identity_${MSHA:0:16}.txt"
if [ -f "$IDF" ]; then read -r RD RT < "$IDF"; echo "resume: run date $RD time $RT ($IDF)"
else RD="$(date -u +%Y-%m-%d)"; RT="$(date -u +%H%M)"; [ "$DRY" = 1 ] || echo "$RD $RT" > "$IDF"; fi
RUN="run_${RD}_${RT}_rules_g10-1d"
W="$R/csv/$CAMP/raw_runs_and_work/$RUN"; J="$R/json/$CAMP/$RUN"; P="$R/png/$CAMP/$RUN"; REP="$R/csv/$CAMP/report/$RUN"; L="$R/log/$CAMP/job_$JID"
PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
if [ "$DRY" != 1 ]; then
  [ -f "$VENV/bin/activate" ] || die "no venv $VENV"; source "$VENV/bin/activate"; PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
fi
export PYTHONPATH="$RF/$PIN:$F:$RF" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_RESULTS="$R/log/$CAMP/package_results_unused" HOI_MODELS="$D/models"
unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA HOI_NET_MAP HOI_ROOT HOI_PRICE_FAMILY_KEY HOI_PRICE_DIR HOI_TIMING_REPEATS HOI_TIMING_WARMUP G10_LAPTOP_TEST
NS="${NSLOTS:-16}"
ARGS=(--root "$D" --old-work "$W0" --rows-dir "$R/csv/rows" --work "$W" --json-out "$J" --png-out "$P" --report-out "$REP" --log "$L" --job-id "$JID" --workers "$NS"
      --ref-src "$REFSRC" --plots-script "$RF/plots/hermes_plots.py" "${PASS[@]}")
echo "=================================================================="
echo "hermes_1d_g10port job $JID   manifest $MSHA"
echo "  run      $RUN"
echo "  old work $W0 (read only)"
echo "  work     $W"
echo "  json     $J"
echo "  report   $REP"
echo "  png      $P"
echo "  log      $L"
echo "  models   $HOI_MODELS"
cd "$F" || die "cd $F"
if [ "$DRY" = 1 ]; then "$PY" -s g10_job.py preflight "${ARGS[@]}" --dry-run; RC=$?; [ "$RC" = 0 ] && echo "DRY RUN: READY. From $(dirname "$F"):  qsub $FOLDER/$ME"; exit $RC; fi
mkdir -p "$L" || die "mkdir $L"
"$PY" -s g10_job.py all "${ARGS[@]}" 2>&1 | tee -a "$L/g10_job.log"; RC=${PIPESTATUS[0]}
echo "g10_job exit $RC" | tee -a "$L/g10_job.log"
exit $RC
