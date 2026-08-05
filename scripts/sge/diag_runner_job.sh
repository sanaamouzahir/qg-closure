#!/bin/bash
# diag_runner_job.sh - run one or more READ-ONLY diagnostic .py payloads from
# ml_closure/ sequentially (L017: payloads are deployed .py files, no heredocs).
#
# Usage:
#   qsub -N diag_<tag> -q all.q -o "$LOGS/\$JOB_NAME.\$JOB_ID.log" -j y \
#        diag_runner_job.sh <payload1.py> [payload2.py ...]

#$ -S /bin/bash
#$ -cwd
#$ -V

set -e

QG_ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
BRANCH="$QG_ROOT/qg-sgs-closure"
source "$QG_ROOT/qg-env/bin/activate"
export TMPDIR="$QG_ROOT/tmp"
export MPLCONFIGDIR="$QG_ROOT/mplcache"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

cd "$BRANCH/ml_closure"
echo "[diag_runner] host $HOSTNAME date $(date -u +%FT%TZ)"
for p in "$@"; do
  echo "[diag_runner] payload $p sha256: $(sha256sum "$p" | cut -d' ' -f1)"
  echo "----------------------------------------------------------------------"
  python -u "$p"
  echo "----------------------------------------------------------------------"
done
echo "[diag_runner] all payloads done at $(date -u +%FT%TZ)"
