#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# Reduce mseas coarse-reference rollout arms (SMAG / LES) to one bundle per
# case, for ANY member -- the payload is the tracked
# pull_final7_mseas_geom.py, never a heredoc (L017).  CPU only (numpy).
#
#   qsub -N pull_<tag> -v TAGS="telS_01_smagorinsky_houli telS_05_coarse_houli" \
#        pull_geom_job.sh
#
# TAGS is a SPACE-separated list of case tags from that file's RUNS table;
# empty means every tag in the table.  Output goes to
# $ROOT/nn_rollout_pull/final7_geom/.
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python
TAGS=${TAGS:-}

cd "$CODE"
echo "[job] $JOB_ID $(date -Is) TAGS='$TAGS'"
echo "[job] deployed file hashes:"
sha256sum pull_final7_mseas_geom.py metrics.py pull_geom_job.sh

nice -n 19 ionice -c3 $PY pull_final7_mseas_geom.py $TAGS
echo "[job] done $(date -Is) rc=$?"
