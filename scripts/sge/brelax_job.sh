#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -V
set -e
QG_ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
source "$QG_ROOT/qg-env/bin/activate"
export TMPDIR="$QG_ROOT/tmp"
export MPLCONFIGDIR="$QG_ROOT/mplcache"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$QG_ROOT/qg-sgs-closure/ml_closure"
echo "[brelax_job] payload sha256: $(sha256sum brelax_pilot.py | cut -d" " -f1)"
python -u brelax_pilot.py "$@"
