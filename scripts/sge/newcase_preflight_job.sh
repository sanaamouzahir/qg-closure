#!/bin/bash
# newcase_preflight_job.sh - CPU worker for ml_closure/newcase_preflight.py
# (approval-gate measurements for the two new DNS cases: grid/CFL/geometry).
# Read-only over the existing member data; writes only into the preflight
# output dir it is given. Same wrapper shape as gaussian_rebuild_job.sh.
#
# Usage:
#   LOGS=/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-sgs-closure/logs
#   qsub -N pfm_<tag> -q all.q -o "$LOGS/\$JOB_NAME.\$JOB_ID.log" -j y -cwd -V \
#        newcase_preflight_job.sh <subcommand> [args...]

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
echo "[newcase_preflight] host $HOSTNAME date $(date -u +%FT%TZ) threads $OMP_NUM_THREADS"
# First arg may name an alternative payload .py in this dir (L017: payloads
# are deployed files, never heredocs); otherwise the default payload runs.
PAYLOAD=newcase_preflight.py
case "$1" in *.py) PAYLOAD="$1"; shift;; esac
echo "[newcase_preflight] payload sha256: $(sha256sum "$PAYLOAD" | cut -d' ' -f1)"
echo "[newcase_preflight] cmd: python -u $PAYLOAD $*"
echo "----------------------------------------------------------------------"
python -u "$PAYLOAD" "$@"
echo "----------------------------------------------------------------------"
echo "[newcase_preflight] done at $(date -u +%FT%TZ)"
