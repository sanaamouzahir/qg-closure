#!/bin/bash
#$ -S /bin/bash
#$ -N herm1d_abl_jfpred
#$ -q ib.q@ibfdr-compute-0-0.local,ib.q@ibfdr-compute-0-1.local,ib.q@ibfdr-compute-0-2.local,ib.q@ibfdr-compute-0-4.local
#$ -pe smp 1
#$ -cwd
#$ -V
#$ -j y
#$ -o hermes_1d_abl_jfpred_$JOB_ID.log
# submit_ablation_jf_pred.sh -- ONE small mseas SGE CPU job (6 Nov 2026): why g10 plain Picard needs ~2.5-3x the passes per step of
# g7 in 1-D. Arms: plain_g10 (control), abl_jf_exact (exact complex-step J.f), abl_pred_rational (rational predictor everywhere).
# Cells: F11_cubic_flux__M1024 Nt 32, F3_sindecay_n0__M512 Nt 128. One traced run per (cell, arm); see ablation_jf_pred.py.
# Same environment as job 1906277 (submit_hermes_1d_g10port.sh): pinned package, PYTHONPATH, single thread, banded backend;
# references read only from that job's work folder (HOI_REF_DIR), HOI_REF_NOBUILD=1.
# SUBMIT from D/HighOrderIntegration/ml/hermes_1d_g10port/:   qsub submit_ablation_jf_pred.sh
# OUTPUT: R/csv/HERMES_1d_g10port_rerun/ablation_jf_pred/run_<UTC date>_<HHMM>_job<JOB_ID>/ (one JSON per run + summary.csv);
#   SGE log hermes_1d_abl_jfpred_<JOB_ID>.log in the submit folder. Never ibamd.q, never h_vmem. CPU only.
ME=submit_ablation_jf_pred.sh
FOLDER=hermes_1d_g10port
MAN=hermes_1d_g10port_manifest.sha256
RERUN=hermes_1d_rerun
PIN=pinned/721cff9d_wt20261103
CAMP=HERMES_1d_g10port_rerun
SRCRUN=run_2026-11-06_0001_rules_g10-1d
die() { echo "ERROR: $*" >&2; exit 2; }
[ -n "${JOB_ID:-}" ] || die "a job script: qsub $ME"
HOST="$(hostname 2>/dev/null)"
case "$HOST" in ibamd*) die "running on $HOST (an ibamd node): refused";; esac
echo "host $HOST, queue ${QUEUE:-?}, slots ${NSLOTS:-?}"
F=""
for _p in "${SGE_O_WORKDIR:-}" "${SGE_O_WORKDIR:-}/$FOLDER" "${PWD:-}" "${PWD:-}/$FOLDER"; do
  if [ -n "$_p" ] && [ -f "$_p/ablation_jf_pred.py" ] && [ -f "$_p/g10_core.py" ]; then F="$(cd "$_p" && pwd)"; break; fi
done
[ -n "$F" ] || die "folder $FOLDER not found (SGE_O_WORKDIR=${SGE_O_WORKDIR:-} PWD=${PWD:-})"
D="$(cd "$F/../../.." && pwd)"
{ [ "$(basename "$(dirname "$F")")" = ml ] && [ -d "$D/HighOrderIntegration" ]; } || die "$F is not D/HighOrderIntegration/ml/$FOLDER"
RF="$(dirname "$F")/$RERUN"
[ -f "$RF/hermes_core.py" ] && [ -d "$RF/$PIN/HighOrderIntegration" ] || die "the rerun folder $RF (hermes_core.py, $PIN/) is missing"
CR=$'\r'
for f in "$F/$ME" "$F/ablation_jf_pred.py"; do grep -qU "$CR" "$f" && die "CRLF line endings in $f"; done
mbad="$(cd "$F" && LC_ALL=C sha256sum -c "$MAN" 2>&1 | grep -v ': OK$' | head -20)"
[ -z "$mbad" ] || die "the job modules do not match $MAN (not the job-1906277 bytes):
$mbad"
VENV="${VENV:-/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env}"
[ -f "$VENV/bin/activate" ] || die "no venv $VENV"; source "$VENV/bin/activate"
PY=/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-env/bin/python3
[ -x "$PY" ] || die "no python $PY"
R="$D/data/comparators/testing"
W="$R/csv/$CAMP/raw_runs_and_work/$SRCRUN"
[ -d "$W/references" ] && [ -d "$W/runs" ] || die "the job-1906277 work folder $W (references/, runs/) is missing"
OUT="$R/csv/$CAMP/ablation_jf_pred/run_$(date -u +%Y-%m-%d_%H%M)_job$JOB_ID"
[ -e "$OUT" ] && die "$OUT already exists"
mkdir -p "$(dirname "$OUT")" || die "mkdir $(dirname "$OUT")"
export PYTHONPATH="$RF/$PIN:$F:$RF" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_RESULTS="$R/log/$CAMP/package_results_unused" HOI_MODELS="$D/models"
export HOI_REF_DIR="$W/references" HOI_REF_NOBUILD=1
unset HOI_START HOI_FLOOR HOI_REF_INLINE HOI_DATA HOI_NET_MAP HOI_ROOT HOI_PRICE_FAMILY_KEY HOI_PRICE_DIR HOI_TIMING_REPEATS HOI_TIMING_WARMUP G10_LAPTOP_TEST
echo "=================================================================="
echo "ablation_jf_pred job $JOB_ID"
echo "  folder   $F"
echo "  package  $RF/$PIN"
echo "  refs     $HOI_REF_DIR (read only)"
echo "  stored   $W/runs (read only)"
echo "  out      $OUT"
cd "$F" || die "cd $F"
"$PY" -s ablation_jf_pred.py --out "$OUT" --stored-runs "$W/runs"; RC=$?
echo "ablation_jf_pred exit $RC"
exit $RC
