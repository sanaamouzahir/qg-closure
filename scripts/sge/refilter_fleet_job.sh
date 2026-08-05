#!/bin/bash
# refilter_fleet_job.sh - Variant-A dl=1.5 fleet build for ONE member
# (Sanaa ruling 2026-08-05; payload refilter_specg_fleet.py by scp, L017).
#
# Usage:
#   qsub -N rf15_<member> -q all.q -o "$LOGS/\$JOB_NAME.\$JOB_ID.log" -j y \
#        refilter_fleet_job.sh <member_dir> --commit <sha>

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
echo "[fleet] host $HOSTNAME date $(date -u +%FT%TZ) threads $OMP_NUM_THREADS"
echo "[fleet] payload sha256: $(sha256sum refilter_specg_fleet.py | cut -d' ' -f1)"
echo "[fleet] cmd: python -u refilter_specg_fleet.py $*"
echo "----------------------------------------------------------------------"
python -u refilter_specg_fleet.py "$@"
echo "----------------------------------------------------------------------"
echo "[fleet] done rc=0 at $(date -u +%FT%TZ)"
