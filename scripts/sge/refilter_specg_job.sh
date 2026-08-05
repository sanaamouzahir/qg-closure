#!/bin/bash
# refilter_specg_job.sh - s8_specg refilter for ONE noreflection member
# (Sanaa order 2026-08-05: spectral-truncation composite Gaussian filter;
# CPU job on all.q like the pp_ jobs; payload is refilter_specg.py deployed
# by scp - NO heredoc python, L017).
#
# Usage:
#   LOGS=$HOME/refilter_logs
#   qsub -N rf_<member> -q all.q -o "$LOGS/\$JOB_NAME.\$JOB_ID.log" -j y \
#        refilter_specg_job.sh <member_dir> --commit <sha> [args...]

#$ -S /bin/bash
#$ -cwd
#$ -V

set -e

QG_ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
BRANCH="$QG_ROOT/qg-sgs-closure"

# qg-env: editable qg package + torch (same env as gaussian_rebuild_job.sh)
source "$QG_ROOT/qg-env/bin/activate"
export TMPDIR="$QG_ROOT/tmp"
export MPLCONFIGDIR="$QG_ROOT/mplcache"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}   # polite CPU share on all.q

cd "$BRANCH/ml_closure"
echo "[refilter_specg] host $HOSTNAME date $(date -u +%FT%TZ) threads $OMP_NUM_THREADS"
echo "[refilter_specg] payload sha256: $(sha256sum refilter_specg.py | cut -d' ' -f1)"
echo "[refilter_specg] cmd: python -u refilter_specg.py $*"
echo "----------------------------------------------------------------------"
# set -e propagates python's exit code (12 = Sanaa mask-mismatch STOP gate)
python -u refilter_specg.py "$@"
echo "----------------------------------------------------------------------"
echo "[refilter_specg] done rc=0 at $(date -u +%FT%TZ)"
