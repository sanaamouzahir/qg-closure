#!/bin/bash
#SBATCH --job-name=hoi-bset
#SBATCH --partition=mit_normal                 # Sanaa 20 Oct (final): mit_normal only, no requeue
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G                              # largest M = 256 setting measured on the laptop (see the launch notes), ~4x margin
#SBATCH --time=12:00:00                       # override per group with --time (2x the measured estimate, <= 12 h)
#SBATCH --array=0-0                           # ALWAYS overridden on the command line; one task = one SETTING x all its schemes
#SBATCH --output=logs/bset_%A_%a.out
# Comparator lane, PER-SETTING mode (Sanaa, 20 Oct): one task = one test-group setting, ALL schemes of SCHEMES that pair with
# it, in ONE process (spec §3: one process, one back-end, one build; the reference is computed once and shared). Every scheme
# runs the per-pair code path (benchmark/group.py _scheme_ladder): the same rows, timers, weights, states, snapshots, limits
# and the row checklist as scripts/orcd_benchmark.sbatch. A failing scheme is written to results/testing/csv/failures/<group>/
# and the task continues; it exits non-zero at the end. Finished schemes (results/testing/json/done/<group>/) are skipped on
# resubmission (rows, limits and markers are written atomically: a killed task leaves no half-written file); unfinished ones resume
# rung by rung. Every row records the node and the CPU model (mixed partitions). MMAX (default 256) keeps the settings with M <= MMAX: no reference cache.
# usage (from the repo root; logs/ must exist BEFORE sbatch):
#   mkdir -p logs
#   COMP="ARK3 ARK3-NI ETDRK4 EXPRB43 ROS3P SDIRK3 BDF4 SSPRK3 rHEM3 SANAA5-num"
#   N=$(python3 -m HighOrderIntegration.benchmark.group count-settings T1 "$COMP" 256)
#   GROUP=T1 SCHEMES="$COMP" sbatch --array=0-$((N-1)) --time=HH:MM:SS scripts/orcd_benchmark_setting.sbatch
# PACKED mode (Sanaa 20 Oct, backfill): PLAN=<file> (path relative to the repo root or absolute). Line k+1 of the file is array
# task k; it holds one or more entries separated by ';', each entry = GROUP|setting-task index|space-separated SCHEMES. The
# entries run one after another in this task, each exactly as a single-index task would run it (same python command, same
# rows / markers / resume / node + cpu_model per row); a failing entry does not stop the next; the task exits 1 if any failed.
#   PLAN=scripts/plans/x.plan sbatch --array=0-$(($(wc -l < scripts/plans/x.plan)-1)) --time=HH:MM:SS scripts/orcd_benchmark_setting.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
if [ -z "${PLAN:-}" ]; then : "${GROUP:?set GROUP (T0campaign, T1, ...) or PLAN}"; : "${SCHEMES:?set SCHEMES (space-separated registry names)}"; fi
MMAX=${MMAX:-256}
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
if [ -n "${PLAN:-}" ]; then
  LINE=$(sed -n "$(( SLURM_ARRAY_TASK_ID + 1 ))p" "$PLAN")
  if [ -z "$LINE" ]; then echo "PLAN $PLAN has no line for array task $SLURM_ARRAY_TASK_ID" >&2; exit 2; fi
  echo "plan=$PLAN task=$SLURM_ARRAY_TASK_ID entries=[$LINE] mmax=$MMAX HOI_ROOT=$ROOT_REAL git=${HOI_GIT_HASH:-?} node=$(hostname) venv=$VENV python=$(command -v python3)"
  IFS=';' read -ra ENTRIES <<< "$LINE"; FAIL=0
  for E in "${ENTRIES[@]}"; do
    IFS='|' read -r G I S <<< "$E"
    echo "== entry group=$G setting-task=$I schemes=[$S]"
    python3 -m HighOrderIntegration.benchmark.group run-setting "$G" "$S" "$I" "$MMAX" || { echo "== entry group=$G setting-task=$I FAILED (exit $?)" >&2; FAIL=1; }
  done
  exit $FAIL
fi
IDX=$(( ${OFFSET:-0} + SLURM_ARRAY_TASK_ID ))
echo "group=$GROUP schemes=[$SCHEMES] setting-task=$IDX mmax=$MMAX HOI_ROOT=$ROOT_REAL git=${HOI_GIT_HASH:-?} node=$(hostname) venv=$VENV python=$(command -v python3)"
python3 -m HighOrderIntegration.benchmark.group run-setting "$GROUP" "$SCHEMES" "$IDX" "$MMAX"
