#!/bin/bash
# refilter_dual_job.sh - dual-convention Pi rebuild (jac32 + m85) for ONE member
# (Sanaa spec 2026-08-05; payload refilter_specg_dual.py deployed by scp, L017).
#
# Usage:
#   qsub -N rfd_<member> -q all.q -o "$LOGS/\$JOB_NAME.\$JOB_ID.log" -j y \
#        refilter_dual_job.sh <member_dir> --commit <sha> [args...]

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
echo "[refilter_dual] host $HOSTNAME date $(date -u +%FT%TZ) threads $OMP_NUM_THREADS"
echo "[refilter_dual] payload sha256: $(sha256sum refilter_specg_dual.py | cut -d' ' -f1)"
echo "[refilter_dual] cmd: python -u refilter_specg_dual.py $*"
echo "----------------------------------------------------------------------"
python -u refilter_specg_dual.py "$@"
echo "----------------------------------------------------------------------"
echo "[refilter_dual] done rc=0 at $(date -u +%FT%TZ)"
