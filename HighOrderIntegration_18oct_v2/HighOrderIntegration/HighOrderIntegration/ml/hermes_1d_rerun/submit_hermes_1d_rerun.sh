#!/bin/bash
#$ -S /bin/bash
#$ -N hermes_1d_rerun
#$ -q ib.q@ibfdr-compute-0-0.local,ib.q@ibfdr-compute-0-1.local,ib.q@ibfdr-compute-0-2.local,ib.q@ibfdr-compute-0-4.local
#$ -pe smp 16
#$ -cwd
#$ -V
#$ -j y
# submit_hermes_1d_rerun.sh -- ONE mseas SGE CPU job (3 Nov 2026, spec experiments/spec/HERMES_1D_RERUN_spec_DRAFT.md + costing
# rulings F1-F9 + schema hermes_1d_rerun_v1): the 1-D HERMES rerun. HERMES = plain Picard (rHEM3-base, no net), rules g7_20261024
# (g8 = g7 without a net), fallback = HALVES (dt/2 + dt/2, a failed piece halved again, depth <= 4, no ramp). Part 1: the best
# plain-Picard cells (F1 n 0.7/1/3, F2, F3 sindecay n 0, F5 n 1/0.7, F6 n 0.7/3) at M = 256, 512, 1024, 2048; part 2: Buckley-Leverett
# (3 variants), cubic flux, Zeldovich (2), Fisher-KPP, steep Burgers shock, two-front bistable (2). Comparators ARK3, ARK3-NI, SDIRK3,
# SSPRK3, ETDRK4, EXPRB43, ROS3P, BDF4, each on its own doubling ladder + the EXACT integer equal-error search (N*, N*-1 measured).
# Code: hermes_job.py (stages, docstring = the contract), hermes_core.py, hermes_cases.py, hermes_scheme.py, plots/hermes_plots.py (the
# plotting agent's script, pinned copy); package pinned/721cff9d_wt20261103/ (721cff9d + the working-tree rhem2.py / rhem3.py).
# UNPACK (ONE new folder; -n never overwrites):
#   cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml && unzip -n HOI_hermes_1d_rerun_20261103.zip && rm HOI_hermes_1d_rerun_20261103.zip
# DRY RUN (login node: manifest, package, cases, reference sources, output tree; runs and writes nothing), then SUBMIT, from ml/:
#   bash hermes_1d_rerun/submit_hermes_1d_rerun.sh --dry-run
#   qsub hermes_1d_rerun/submit_hermes_1d_rerun.sh
# RESUME (deadline exit 3, a kill, a node loss): the same qsub line; every finished run file and stage marker is kept.
# Options: --price-mode measure|copy (default measure: every (family, M) price table measured on this job's node, alone, after the
#   runs; copy = reuse the shared tables of job 1904010 / 1903872 when present), --only key[,key] (restrict cases, e.g. F1_n3 or
#   F1_n3__M2048), --deadline-h H (default 150: no new run starts after H hours; exit 3), --run-wall-cap-s S (default 3600),
#   --unit-budget-h H (default 24: the compute of one (case, comparator) search; past it its remaining targets are marked unit_budget).
# Queue ib.q on the four ibfdr-compute hosts (the job refuses an ibamd host), -pe smp 16 (16 single-threaded workers), qg-env;
#   never ibamd.q, never h_vmem. CPU only.
# OUTPUT (R = D/data/comparators/testing, C = HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators, RUN = run_<UTC date>_<HHMM>_rules_g7_20261024_halves):
#   R/json/C/RUN/<case_stem>__M<M>.json          the raw per-case JSON (schema hermes_1d_rerun_v1): every run, every rung, both norms
#   R/png/C/RUN/<kind>/hermes/*.png               the plots (plots/hermes_plots.py)
#   R/csv/C/raw_runs_and_work/RUN/                runs/<case>/<scheme>/Nt*.json (raw), search/, references/, prices/, stage_markers/
#   R/log/C/job_<JOB_ID>/hermes_job.log
# Exit: 0 every stage OK; 1 a unit / stage failed (listed; the rest written); 2 a guard refused; 3 deadline (resubmit to resume).
ME=submit_hermes_1d_rerun.sh
FOLDER=hermes_1d_rerun
MAN=hermes_1d_rerun_manifest.sha256
PIN=pinned/721cff9d_wt20261103
CAMP=HERMES_1d_rerun/plain_picard_halves_g7_vs_comparators
DRY=0; PASS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --price-mode|--only|--deadline-h|--run-wall-cap-s|--unit-budget-h) PASS+=("$1" "$2"); shift ;;
    -h|--help) sed -n '9,40p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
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
  if [ -n "$_p" ] && [ -f "$_p/$ME" ] && [ -f "$_p/hermes_job.py" ]; then F="$(cd "$_p" && pwd)"; break; fi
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
# the shared reference cache (read only; copied into the job's own folder when present): HOI_REF_DIR of D/scripts/env.sh, read in a subshell
REFSRC=""
if [ -f "$D/scripts/env.sh" ]; then REFSRC="$( ( set +u; source "$D/scripts/env.sh" >/dev/null 2>&1; echo "${HOI_REF_DIR:-}" ) 2>/dev/null | tail -1)"; fi
[ -n "$REFSRC" ] && [ ! -d "$REFSRC" ] && { echo "note: env.sh HOI_REF_DIR '$REFSRC' is not a folder: every reference is built in the job"; REFSRC=""; }
R="$D/data/comparators/testing"
[ -d "$R" ] || die "missing $R"
PSRC="$R/Step1_NoML_Step2_NNcorrection_Step3_NNest/prices,$R/NN2_generalisation_high_q_test_cases_raw_work/run_2026-10-23_rules_g6_20261023/price_tables"
[ "$DRY" = 1 ] || mkdir -p "$R/log/$CAMP" || die "mkdir $R/log/$CAMP"
IDF="$R/log/$CAMP/run_identity_${MSHA:0:16}.txt"
if [ -f "$IDF" ]; then read -r RD RT < "$IDF"; echo "resume: run date $RD time $RT ($IDF)"
else RD="$(date -u +%Y-%m-%d)"; RT="$(date -u +%H%M)"; [ "$DRY" = 1 ] || echo "$RD $RT" > "$IDF"; fi
RUN="run_${RD}_${RT}_rules_g7_20261024_halves"
W="$R/csv/$CAMP/raw_runs_and_work/$RUN"; J="$R/json/$CAMP/$RUN"; P="$R/png/$CAMP/$RUN"; L="$R/log/$CAMP/job_$JID"
PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
if [ "$DRY" != 1 ]; then
  [ -f "$VENV/bin/activate" ] || die "no venv $VENV"; source "$VENV/bin/activate"; PY=python3; [ -x "$VENV/bin/python3" ] && PY="$VENV/bin/python3"
fi
export PYTHONPATH="$F/$PIN:$F" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_RESULTS="$R/log/$CAMP/package_results_unused"
unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA HOI_NET_MAP HOI_ROOT HOI_PRICE_FAMILY_KEY HOI_PRICE_DIR HOI_TIMING_REPEATS HOI_TIMING_WARMUP
NS="${NSLOTS:-16}"
ARGS=(--root "$D" --work "$W" --json-out "$J" --png-out "$P" --log "$L" --job-id "$JID" --workers "$NS" --ref-src "$REFSRC"
      --price-src "$PSRC" --plots-script "$F/plots/hermes_plots.py" "${PASS[@]}")
echo "=================================================================="
echo "hermes_1d_rerun job $JID   manifest $MSHA"
echo "  run      $RUN"
echo "  work     $W"
echo "  json     $J"
echo "  png      $P"
echo "  log      $L"
echo "  ref src  ${REFSRC:-(none: built in the job)}"
cd "$F" || die "cd $F"
if [ "$DRY" = 1 ]; then "$PY" -s hermes_job.py preflight "${ARGS[@]}" --dry-run; RC=$?; [ "$RC" = 0 ] && echo "DRY RUN: READY. From $(dirname "$F"):  qsub $FOLDER/$ME"; exit $RC; fi
mkdir -p "$L" || die "mkdir $L"
"$PY" -s hermes_job.py all "${ARGS[@]}" 2>&1 | tee -a "$L/hermes_job.log"; RC=${PIPESTATUS[0]}
echo "hermes_job exit $RC" | tee -a "$L/hermes_job.log"
exit $RC
