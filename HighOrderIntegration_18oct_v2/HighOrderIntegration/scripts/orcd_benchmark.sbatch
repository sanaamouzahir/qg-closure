#!/bin/bash
#SBATCH --job-name=hoi-bench
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --array=0-0                           # ALWAYS overridden on the command line (see usage); one task = one (setting, scheme) pair
#SBATCH --output=logs/bench_%A_%a.out
# Comparator lane (spec 19 Oct night): one task = one (setting, scheme) pair = its CAMPAIGN ladder (to two stable rungs below
# 1e-9 or 2^15) + the dt_max bisection; every row is measured (timers, weights, wall split, 1 warm-up + 3 repeats, minimum),
# carries its reference provenance / q_loc / environment, writes the final state .npz, and passes the row checklist
# (benchmark/instrument.check_row) or the task FAILS loudly. One core, one thread per task (below). Needs the reference
# cache for M >= 512 first (scripts/orcd_refcache.sbatch).
# usage (from the repo root; logs/ must exist BEFORE sbatch, Slurm opens the log file first):
#   mkdir -p logs
#   SCHEMES="ARK3 ARK3-NI ETDRK4 EXPRB43 ROS3P SDIRK3 BDF4 SSPRK3 rHEM3 SANAA5-noML-poly"
#   N=$(python3 -m HighOrderIntegration.benchmark.group count T1 "$SCHEMES")
#   GROUP=T1 SCHEMES="$SCHEMES" sbatch --array=0-$((N-1))%50 scripts/orcd_benchmark.sbatch
# chunking (MaxSubmitJobs = 500 per user): task index = OFFSET + SLURM_ARRAY_TASK_ID, at most 400 per submission:
#   GROUP=T5 SCHEMES="$SCHEMES" OFFSET=0   sbatch --array=0-359%50 scripts/orcd_benchmark.sbatch
# timing reruns on an exclusive node (M >= 512, spec §3): add  --exclusive  and HOI_RERUN_MMIN=512 on the sbatch line.
# A finished Nt (row file present) is kept, so a resubmitted pair only runs what is missing.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
: "${GROUP:?set GROUP (T0campaign, T1, ...)}"; : "${SCHEMES:?set SCHEMES (space-separated registry names)}"
VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}
source "$VENV/bin/activate"
export HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}    # rows on scratch; models/ stay in the repo
ROOT_REAL=$(realpath -m "$HOI_ROOT")
if [ -z "$ROOT_REAL" ] || [ "$ROOT_REAL" = "/" ]; then echo "refusing HOI_ROOT=$HOI_ROOT (resolves to '$ROOT_REAL')" >&2; exit 2; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1             # one core per task (spec §3; checked on every row)
export HOI_BACKEND=${HOI_BACKEND:-banded} HOI_EXPECT_BACKEND=banded
export HOI_TIMING_REPEATS=${HOI_TIMING_REPEATS:-3} HOI_TIMING_WARMUP=${HOI_TIMING_WARMUP:-1}
DEPLOYED=$(ls ../DEPLOYED_COMMIT.txt ../../DEPLOYED_COMMIT.txt DEPLOYED_COMMIT.txt 2>/dev/null | head -1 || true)
if [ -n "$DEPLOYED" ]; then export HOI_GIT_HASH=$(head -1 "$DEPLOYED" | awk '{print $1}'); fi
export HOI_EXPECT_GIT=${HOI_EXPECT_GIT:-${HOI_GIT_HASH:-}}
IDX=$(( ${OFFSET:-0} + SLURM_ARRAY_TASK_ID ))
echo "group=$GROUP schemes=[$SCHEMES] index=$IDX HOI_ROOT=$ROOT_REAL git=${HOI_GIT_HASH:-?} node=$(hostname) venv=$VENV python=$(command -v python3)"
python3 -m HighOrderIntegration.benchmark.group run "$GROUP" "$SCHEMES" "$IDX"
