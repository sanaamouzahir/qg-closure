#!/bin/bash
# refilter_dlsweep_job.sh - Variant-A delta_les sweep (1.3, 1.5) for ONE member
# (Sanaa order 2026-08-05; payload refilter_specg_dlsweep.py deployed by scp,
# L017 - no heredoc python).
#
# Usage:
#   qsub -N rfs_<member> -q all.q -o "$LOGS/\$JOB_NAME.\$JOB_ID.log" -j y \
#        refilter_dlsweep_job.sh <member_dir> --commit <sha>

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
echo "[dlsweep] host $HOSTNAME date $(date -u +%FT%TZ) threads $OMP_NUM_THREADS"
echo "[dlsweep] payload sha256: $(sha256sum refilter_specg_dlsweep.py | cut -d' ' -f1)"
echo "[dlsweep] cmd: python -u refilter_specg_dlsweep.py $*"
echo "----------------------------------------------------------------------"
python -u refilter_specg_dlsweep.py "$@"
echo "----------------------------------------------------------------------"
echo "[dlsweep] done rc=0 at $(date -u +%FT%TZ)"
