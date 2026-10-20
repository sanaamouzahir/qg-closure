#!/bin/bash
#SBATCH --job-name=hoi-pilot
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --exclusive                           # timing pilot: the whole node, one thread (spec §3)
#SBATCH --output=logs/pilot_%j.out
# Pilot = (1) the reference of one setting (refcache build, timed; single thread here so its wall is comparable), then
# (2) one (setting, scheme) pair of a group, measured exactly as the arrays measure it. Three pilots (R13):
#   F5 M=2048 (dense-Jacobian Radau), F3 sindecay M=4096 (T3), ETDRK4 F1 M=4096 (w_phi). Exact lines: COMPARATOR_LAUNCH_LINES.md.
# env: REFGROUPS + REFINDEX (refcache build index), GROUP + SCHEMES + PAIR (group run index); SKIP_PAIR=1 = reference only.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
: "${REFGROUPS:?}"; : "${REFINDEX:?}"
VENV=${VENV:-/home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme/env}
source "$VENV/bin/activate"
export HOI_ROOT=${HOI_ROOT:-/home/sanaamz/scratch/HighOrderIntegration}
ROOT_REAL=$(realpath -m "$HOI_ROOT")
if [ -z "$ROOT_REAL" ] || [ "$ROOT_REAL" = "/" ]; then echo "refusing HOI_ROOT=$HOI_ROOT (resolves to '$ROOT_REAL')" >&2; exit 2; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HOI_BACKEND=banded HOI_EXPECT_BACKEND=banded HOI_TIMING_REPEATS=${HOI_TIMING_REPEATS:-3} HOI_TIMING_WARMUP=${HOI_TIMING_WARMUP:-1}
DEPLOYED=$(ls ../DEPLOYED_COMMIT.txt ../../DEPLOYED_COMMIT.txt DEPLOYED_COMMIT.txt 2>/dev/null | head -1 || true)
if [ -n "$DEPLOYED" ]; then export HOI_GIT_HASH=$(head -1 "$DEPLOYED" | awk '{print $1}'); fi
export HOI_EXPECT_GIT=${HOI_EXPECT_GIT:-${HOI_GIT_HASH:-}}
echo "pilot ref=$REFGROUPS#$REFINDEX pair=${GROUP:-}#${PAIR:-} node=$(hostname) git=${HOI_GIT_HASH:-?}"
/usr/bin/time -v python3 -m HighOrderIntegration.benchmark.refcache build "$REFGROUPS" "$REFINDEX" 512
if [ "${SKIP_PAIR:-0}" != "1" ]; then
  : "${GROUP:?}"; : "${SCHEMES:?}"; : "${PAIR:?}"
  /usr/bin/time -v python3 -m HighOrderIntegration.benchmark.group run "$GROUP" "$SCHEMES" "$PAIR"
fi
