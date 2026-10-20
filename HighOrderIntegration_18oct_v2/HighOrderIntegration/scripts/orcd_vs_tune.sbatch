#!/bin/bash
#SBATCH --job-name=hoi-vs
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-0                           # overridden on the command line for MODE=tune|tune2|check|check18 (one task = one unit, see vs_tune list)
#SBATCH --output=logs/vs_%x_%A_%a.out
# ML-2 lane VS: tuning of the variable-step SANAA-5 controller on T7 (in-sample) and the T1/T2 check (held out).
# Base arm VS_BASE (default SANAA5-VS-v2, the v2 nets); tuned arm <base>-tuned.
# MODE = tune (stage 1) | tune2 (stage 2, needs the stage-1 select) | select (refuses on missing rows; writes
#        $HOI_MODELS/controller_vs_tuned_<base>/ctrl.json) | check (<base> vs <base>-tuned on T7 + T1 + T2) |
#        check18 (SANAA5-VS vs SANAA5-VS-ctrlv2: the v2-tuned ctrl on the 18 Oct nets) | report (REPORT=check|check18)
# HOI_MODELS is REQUIRED: it must point at the deployed v2 net store (estimator3_v2, predictor3_v2) and receives ctrl.json,
# so nothing is ever written into the deployed code tree (R5).
# usage (repo root; logs/ must exist BEFORE sbatch):
#   mkdir -p logs; export HOI_MODELS=<v2 store>
#   pilot (M = 1024, F1 and F4, c000-c007; go if the max task <= 6 h, else VS_BLOCK=4 for the full chain):
#     MODE=tune sbatch --job-name=vs-pilot --array=32,128 scripts/orcd_vs_tune.sbatch
#   full chain: see the lane README (tune -> select -> tune2 -> select -> check -> report; check18 -> report check18)
# Every task is resumable (finished (candidate, cell) rows are kept across files; a truncated row is redone).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
: "${MODE:?set MODE (tune, tune2, select, check, check18, report)}"
: "${HOI_MODELS:?set HOI_MODELS to the deployed v2 net store (never the repo models/)}"
export HOI_MODELS
VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}
source "$VENV/bin/activate"
export HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}    # rows + reference cache on scratch
ROOT_REAL=$(realpath -m "$HOI_ROOT")
if [ -z "$ROOT_REAL" ] || [ "$ROOT_REAL" = "/" ]; then echo "refusing HOI_ROOT=$HOI_ROOT (resolves to '$ROOT_REAL')" >&2; exit 2; fi
MODELS_REAL=$(realpath -m "$HOI_MODELS"); REPO_REAL=$(realpath -m "$SLURM_SUBMIT_DIR")
case "$MODELS_REAL/" in "$REPO_REAL/"*) echo "refusing HOI_MODELS=$HOI_MODELS inside the deployed tree $REPO_REAL" >&2; exit 2 ;; esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HOI_COMMIT=${HOI_COMMIT:-$(git rev-parse HEAD 2>/dev/null || echo unknown)}
IDX=$(( ${OFFSET:-0} + ${SLURM_ARRAY_TASK_ID:-0} ))
echo "mode=$MODE index=$IDX base=${VS_BASE:-SANAA5-VS-v2} block=${VS_BLOCK:-8} HOI_ROOT=$ROOT_REAL HOI_MODELS=$MODELS_REAL commit=$HOI_COMMIT VS_M=${VS_M:-native,512,1024} python=$(command -v python3)"
case "$MODE" in
  tune|tune2|check|check18) python3 -m HighOrderIntegration.benchmark.vs_tune run "$MODE" "$IDX" ;;
  select) python3 -m HighOrderIntegration.benchmark.vs_tune select ;;
  report) python3 -m HighOrderIntegration.benchmark.vs_tune report "${REPORT:-check}" ;;
  *) echo "unknown MODE=$MODE" >&2; exit 2 ;;
esac
