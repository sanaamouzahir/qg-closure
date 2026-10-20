#!/bin/bash
#SBATCH --job-name=hoi-data
#SBATCH --partition=mit_normal                # ORCD CPU partition, 12 h max (sinfo, specs/reports/S2_launcher.md)
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G                              # overridden per chunk by the submit mode: 8G for M = 1024 (spec C.3)
#SBATCH --time=02:00:00
#SBATCH --output=logs/data_%A_%a.out
#
# Records of one split, one setting per array task, generator rHEM3 (exact components: rational predictor, exact
# estimate, no nets). Two modes in one file:
#
#  SUBMIT mode (run with bash on the login node, from the repo root; the only way to submit):
#     SPLIT=val   bash scripts/orcd_generate.sbatch            # prints the chunk plan, submits nothing
#     SPLIT=val   CHUNK=all bash scripts/orcd_generate.sbatch  # submits every chunk of the split
#     SPLIT=train CHUNK=3   bash scripts/orcd_generate.sbatch  # submits chunk 3 only
#     DRY_RUN=1 ... prints the sbatch lines instead of running them.
#   The plan comes from `datasets array_plan SPLIT`: chunks of <= 400 tasks (ORCD MaxSubmitJobs = 500 per user and every
#   array task counts), 8G for M >= 1024 settings, 4G otherwise; --time 12:00:00 for M >= 2048 (T3), 02:00:00 otherwise. Task k of a chunk runs setting OFFSET + STRIDE*k, so the
#   indices are always those of splits.settings(SPLIT). train = 10 chunks (0..9): submit the next chunk when the
#   previous one has drained (squeue), never more than ~400 tasks queued at once.
#
#  TASK mode (inside Slurm, set by the submit mode): runs generate_index SPLIT OFFSET+STRIDE*SLURM_ARRAY_TASK_ID.
#   STRIDE defaults to 1, so a manual submission uses the same interface as scripts/orcd_benchmark.sbatch
#   (task index = OFFSET + array id):  SPLIT=val OFFSET=0 sbatch --array=0-23 --mem=4G scripts/orcd_generate.sbatch
#   (run `mkdir -p logs` first in that case). The submit mode adds STRIDE only to keep the 8G (M = 1024) tasks apart.
#
# Test-group records (ruling R2, 19 Oct; evaluation only, written to $HOI_ROOT/data/test/<group>/): SPLIT=T1
# (interpolation, 26 settings), T2 (physics extrapolation, 6), T3 (resolution, M = 2048/4096, 6 settings, Banded
# back-end, 12 h), T5 (equation transfer, F5, 36), T6 (inexact L, 6; Sanaa 19 Oct: evaluation records allowed, inexact
# L stays out of train/val), each with CHUNK=all. ONLY these five (datasets.RECORD_TEST_GROUPS).
# Refused unless ALLOW_PARKED=1: T0 / T4 (rows only), T0campaign / T3sweep (benchmark ladders = rows, never records). T7 (adaptive) has no records. Training never reads data/test (the role
# gate in datasets.py raises TestDataAccess).
#
# Environment (all optional except where stated):
#   VENV       venv to activate (default: the existing ORCD JAX venv, ruling 3). Error if it has no bin/activate.
#   HOI_ROOT   data/results root (default /home/sanaamz/scratch/HighOrderIntegration; $SCRATCH is unset on ORCD).
#              Refused when empty or "/".
#   HOI_DATA_LEGACY  root of the legacy_* splits (default $HOI_ROOT/data_legacy, never the same as $HOI_ROOT/data):
#              legacy splits reuse train/val run labels, so they live apart and the strict on-disk audit stays green.
#   RETRY_FAILED=0   do NOT rerun failed runs (default: failed runs, meta finished=false, are run again; qc lists them).
#   THROTTLE   max tasks running at once per chunk (default 200).
#   NDOT=1     ML-3 data lane (round 2; off by default): also write ndot.npz per run (datasets --ndot); needs HOI_DATA ending
#              in data_ndot (use scripts/orcd_generate_ndot.sbatch, which sets both). TIME_SMALL replaces the 02:00:00 limit.
#   PACK=<n>   packed mode (20 Oct): ONE array of n tasks for the whole split, each task running many settings (datasets
#              pack_plan: longest-first onto the least-loaded task), so a full split stays under the per-user queue cap.
#              --mem=${PACK_MEM:-8G} --time=${PACK_TIME:-04:00:00} --cpus-per-task=1 --partition=mit_normal for every task
#              (a resubmission skips every run whose meta.json exists, as in chunk mode). CHUNK is ignored (CHUNK=all to submit).
#   HOI_STOP_BOUND=exact  the q/(1-q) correction stop test (rhem3 stop_bound; default q). Needs HOI_DATA ending in
#              data_qexact (use scripts/orcd_generate_qexact.sbatch, which sets both).
set -e

VENV="${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}"
if [ ! -f "$VENV/bin/activate" ]; then echo "ERROR: VENV='$VENV' has no bin/activate; set VENV=/path/to/venv" >&2; exit 2; fi
source "$VENV/bin/activate"

export HOI_ROOT="${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}"
case "$HOI_ROOT" in ""|"/"|"//") echo "ERROR: HOI_ROOT='$HOI_ROOT' is empty or /; set HOI_ROOT" >&2; exit 2 ;; esac
export HOI_DATA_LEGACY="${HOI_DATA_LEGACY:-$HOI_ROOT/data_legacy}"
if [ "$(readlink -m "$HOI_DATA_LEGACY")" = "$(readlink -m "${HOI_DATA:-$HOI_ROOT/data}")" ]; then
  echo "ERROR: HOI_DATA_LEGACY must differ from the main data root" >&2; exit 2; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SPLIT="${SPLIT:-}"
if [ -z "$SPLIT" ]; then echo "ERROR: set SPLIT (train, val, T1, T2, T5, legacy_...)" >&2; exit 2; fi

if [ -z "${SLURM_JOB_ID:-}" ]; then
  # ---------------- SUBMIT mode ----------------
  cd "$(dirname "$0")/.."                       # repo root: the package is imported from here (not installed)
  mkdir -p logs                                 # Slurm opens --output before the job starts: logs/ must exist now
  PARKED=""
  case "$SPLIT" in train|val|legacy_*|T1|T2|T3|T5|T6) ;; *) if [ "${ALLOW_PARKED:-0}" != 1 ]; then echo "ERROR: $SPLIT gets no records (ruling R2: test record groups are T1 T2 T3 T5 T6; T0/T4/T0campaign/T3sweep are rows); ALLOW_PARKED=1 to override" >&2; exit 2; fi; PARKED="--allow-parked" ;; esac
  if [ "${NDOT:-0}" = 1 ] && [ "$(basename "${HOI_DATA:-$HOI_ROOT/data}")" != data_ndot ]; then echo "ERROR: NDOT=1 needs HOI_DATA=.../data_ndot (got '${HOI_DATA:-$HOI_ROOT/data}')" >&2; exit 2; fi
  if [ "${HOI_STOP_BOUND:-q}" = exact ] && [ "$(basename "${HOI_DATA:-$HOI_ROOT/data}")" != data_qexact ]; then echo "ERROR: HOI_STOP_BOUND=exact needs HOI_DATA=.../data_qexact (got '${HOI_DATA:-$HOI_ROOT/data}')" >&2; exit 2; fi
  if [ -n "${PACK:-}" ]; then
    echo "packed plan for $SPLIT: $PACK tasks (task nsettings est_wall_s indices); HOI_ROOT=$HOI_ROOT HOI_DATA=${HOI_DATA:-$HOI_ROOT/data} HOI_STOP_BOUND=${HOI_STOP_BOUND:-q}"
    python3 -m HighOrderIntegration.ml.training.datasets pack_plan "$SPLIT" "$PACK" | cut -c1-160
    [ -z "${CHUNK:-}" ] && { echo "nothing submitted: set CHUNK=all"; exit 0; }
    cmd=(sbatch --array=0-$((PACK - 1))%"${THROTTLE:-200}" --partition=mit_normal --cpus-per-task=1 --mem="${PACK_MEM:-8G}" --time="${PACK_TIME:-04:00:00}" --export=ALL,SPLIT="$SPLIT",PACK="$PACK",VENV="$VENV",HOI_ROOT="$HOI_ROOT",HOI_DATA="${HOI_DATA:-$HOI_ROOT/data}",HOI_STOP_BOUND="${HOI_STOP_BOUND:-q}",HOI_DATA_LEGACY="$HOI_DATA_LEGACY",RETRY_FAILED="${RETRY_FAILED:-1}",PARKED="$PARKED" scripts/orcd_generate.sbatch)
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY_RUN: ${cmd[*]}"; else "${cmd[@]}"; fi
    exit 0
  fi
  PLAN="$(python3 -m HighOrderIntegration.ml.training.datasets array_plan "$SPLIT")"
  if [ -z "$PLAN" ]; then echo "ERROR: $SPLIT has no constant-step settings (no records by design)" >&2; exit 2; fi
  echo "plan for $SPLIT (chunk mem time offset stride ntasks indices); HOI_ROOT=$HOI_ROOT"; echo "$PLAN"
  [ -z "${CHUNK:-}" ] && { echo "nothing submitted: set CHUNK=<n> or CHUNK=all"; exit 0; }
  echo "$PLAN" | while read -r c mem tlim off stride n span; do
    if [ "$CHUNK" != all ] && [ "$CHUNK" != "$c" ]; then continue; fi
    if [ -n "${TIME_SMALL:-}" ] && [ "$tlim" = 02:00:00 ]; then tlim="$TIME_SMALL"; fi
    cmd=(sbatch --array=0-$((n - 1))%"${THROTTLE:-200}" --mem="$mem" --time="$tlim" --export=ALL,SPLIT="$SPLIT",OFFSET="$off",STRIDE="$stride",VENV="$VENV",HOI_ROOT="$HOI_ROOT",HOI_DATA_LEGACY="$HOI_DATA_LEGACY",RETRY_FAILED="${RETRY_FAILED:-1}",PARKED="$PARKED" scripts/orcd_generate.sbatch)
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY_RUN: ${cmd[*]}"; else echo "chunk $c ($span):"; "${cmd[@]}"; fi
  done
  exit 0
fi

# ---------------- TASK mode ----------------
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
: "${SLURM_ARRAY_TASK_ID:?not an array task: submit through SUBMIT mode (see header)}"
IDX=$(( ${OFFSET:-0} + ${STRIDE:-1} * SLURM_ARRAY_TASK_ID ))
RETRY=""; [ "${RETRY_FAILED:-1}" = 1 ] && RETRY="--retry-failed"
echo "split=$SPLIT setting=$IDX (offset ${OFFSET:-0} stride ${STRIDE:-1} task $SLURM_ARRAY_TASK_ID) HOI_ROOT=$HOI_ROOT host=$(hostname)"
NDOTFLAG=""; [ "${NDOT:-0}" = 1 ] && NDOTFLAG="--ndot"
if [ -n "${PACK:-}" ]; then
  echo "split=$SPLIT pack task $SLURM_ARRAY_TASK_ID of $PACK HOI_DATA=${HOI_DATA:-$HOI_ROOT/data} stop_bound=${HOI_STOP_BOUND:-q} host=$(hostname)"
  exec python3 -m HighOrderIntegration.ml.training.datasets generate_pack "$SPLIT" "$SLURM_ARRAY_TASK_ID" "$PACK" $RETRY ${PARKED:-} $NDOTFLAG
fi
python3 -m HighOrderIntegration.ml.training.datasets generate_index "$SPLIT" "$IDX" $RETRY ${PARKED:-} $NDOTFLAG
