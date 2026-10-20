#!/bin/bash
#SBATCH --job-name=hoi-tight
#SBATCH --partition=mit_normal                # ORCD CPU partition, 12 h max
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G                              # overridden per chunk by the submit mode: 8G for M = 1024 (as orcd_generate.sbatch)
#SBATCH --time=02:00:00                       # overridden per chunk by the submit mode (tight_targets array_plan)
#SBATCH --output=logs/tight_%A_%a.out
#
# ML-1e tight predictor targets (ML round 2, 19 Oct): for every stored record of one split, the production corrections are
# re-run from the record's own predictor uP with the stop theta = 0, i.e. to ||du|| <= 1e-9 (1 + ||uP||), and the result is
# written as u1_tight to the MIRROR root $HOI_DATA_TIGHT/<split>/<family>/<run_label>/ (u1_tight.npz + meta_tight.json).
# The records under $HOI_ROOT/data are only read. One array task = one setting (all its Nt rungs), the SAME setting index
# and the same chunk plan as scripts/orcd_generate.sbatch (<= 400 tasks per array; MaxSubmitJobs = 500 per user, shared
# with every lane: submit the next chunk when the previous one has drained). train and val only (test groups refused).
#
#  SUBMIT mode (bash on the login node, from the repo root):
#     SPLIT=val   bash scripts/orcd_tight.sbatch              # prints the chunk plan, submits nothing
#     SPLIT=val   CHUNK=all bash scripts/orcd_tight.sbatch    # submits every chunk of the split (val = 1 chunk of 24)
#     SPLIT=train CHUNK=3   bash scripts/orcd_tight.sbatch    # train = 10 chunks (0..9); one at a time
#     DRY_RUN=1 ... prints the sbatch lines instead of running them.
#  TASK mode (inside Slurm): tight_targets regen_index SPLIT OFFSET+STRIDE*SLURM_ARRAY_TASK_ID. Resumable: a run folder whose
#     meta_tight.json is complete for the same source sha256 is skipped, so a resubmitted chunk only does what is missing.
#  After all chunks: python -m HighOrderIntegration.ml.training.tight_targets qc train      (exit 3 if any run is missing)
#                    python -m HighOrderIntegration.ml.training.tight_targets noise train   (and val: the per-(family, M, Nt) table)
#
# Environment: VENV, HOI_ROOT as orcd_generate.sbatch; HOI_DATA_TIGHT (default $HOI_ROOT/data_tight; must differ from the data
# root); THROTTLE (default 200); TIME_SMALL (default 02:00:00, M < 1024); TIME_BIG (default 04:00:00, the 8G M = 1024 chunks).
set -e

VENV="${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}"
if [ ! -f "$VENV/bin/activate" ]; then echo "ERROR: VENV='$VENV' has no bin/activate; set VENV=/path/to/venv" >&2; exit 2; fi
source "$VENV/bin/activate"
export HOI_ROOT="${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}"
case "$HOI_ROOT" in ""|"/"|"//") echo "ERROR: HOI_ROOT='$HOI_ROOT' is empty or /; set HOI_ROOT" >&2; exit 2 ;; esac
export HOI_DATA_TIGHT="${HOI_DATA_TIGHT:-$HOI_ROOT/data_tight}"
if [ "$(readlink -m "$HOI_DATA_TIGHT")" = "$(readlink -m "${HOI_DATA:-$HOI_ROOT/data}")" ]; then
  echo "ERROR: HOI_DATA_TIGHT must differ from the main data root (the records are never written)" >&2; exit 2; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SPLIT="${SPLIT:-}"
case "$SPLIT" in train|val) ;; *) echo "ERROR: SPLIT must be train or val (got '$SPLIT'); test groups get no tight targets" >&2; exit 2 ;; esac

if [ -z "${SLURM_JOB_ID:-}" ]; then
  cd "$(dirname "$0")/.."; mkdir -p logs
  PLAN="$(python3 -m HighOrderIntegration.ml.training.tight_targets array_plan "$SPLIT" --time "${TIME_SMALL:-02:00:00}")"
  echo "plan for $SPLIT (chunk mem time offset stride ntasks indices); HOI_ROOT=$HOI_ROOT HOI_DATA_TIGHT=$HOI_DATA_TIGHT"; echo "$PLAN"
  [ -z "${CHUNK:-}" ] && { echo "nothing submitted: set CHUNK=<n> or CHUNK=all"; exit 0; }
  echo "$PLAN" | while read -r c mem tlim off stride n span; do
    if [ "$CHUNK" != all ] && [ "$CHUNK" != "$c" ]; then continue; fi
    [ "$mem" = 8G ] && tlim="${TIME_BIG:-04:00:00}"     # M = 1024 chunks: worst setting ~1.7 h (review A3)
    cmd=(sbatch --array=0-$((n - 1))%"${THROTTLE:-200}" --mem="$mem" --time="$tlim" --export=ALL,SPLIT="$SPLIT",OFFSET="$off",STRIDE="$stride",VENV="$VENV",HOI_ROOT="$HOI_ROOT",HOI_DATA_TIGHT="$HOI_DATA_TIGHT" scripts/orcd_tight.sbatch)
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "DRY_RUN: ${cmd[*]}"; else echo "chunk $c ($span):"; "${cmd[@]}"; fi
  done
  exit 0
fi

cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
: "${SLURM_ARRAY_TASK_ID:?not an array task: submit through SUBMIT mode (see header)}"
IDX=$(( ${OFFSET:-0} + ${STRIDE:-1} * SLURM_ARRAY_TASK_ID ))
echo "tight split=$SPLIT setting=$IDX (offset ${OFFSET:-0} stride ${STRIDE:-1} task $SLURM_ARRAY_TASK_ID) HOI_ROOT=$HOI_ROOT HOI_DATA_TIGHT=$HOI_DATA_TIGHT host=$(hostname)"
python3 -m HighOrderIntegration.ml.training.tight_targets regen_index "$SPLIT" "$IDX"
