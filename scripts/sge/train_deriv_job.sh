#!/bin/bash
# train_deriv_job.sh - SGE worker for train_deriv.py (derivative-loss closure)
# CHARTER v1.4 retrofit (T1): submit via scripts/sge/submit_train_deriv.sh --
# it routes -o/-e to <branch>/logs/ (I23a), chains the LIVE+FINALIZE monitors
# carrying the I24 reflex ladder, and writes the X5 resubmit.cmd. sge-checker
# (G5) refuses a bare qsub of this file. The #$ -o below is only the fallback
# for a legacy direct submission.
#$ -o /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-simple-package-stable/src/qg/logs/$JOB_NAME.$JOB_ID.log
set -e
QG_ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
source "$QG_ROOT/qg-env/bin/activate"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

# QG_TRAINING_DIR: branch worktrees pass their own training/ (data is a symlink
# to the real store); default = the historical package-stable checkout.
SCRIPT_DIR="${QG_TRAINING_DIR:-$QG_ROOT/qg-simple-package-stable/src/qg/training}"
cd "$SCRIPT_DIR"

echo "[train_deriv_job] hostname: $HOSTNAME"
echo "[train_deriv_job] date:     $(date -u +%FT%TZ)"
echo "[train_deriv_job] cuda dev: ${CUDA_VISIBLE_DEVICES:-<not set>}"
echo "[train_deriv_job] cwd:      $PWD"
echo "[train_deriv_job] args:     $(printf '%s ' "$@" | grep -oE '\-\-[a-z-]+ [^ ]*' | grep -vE 'sweep-roots' )"
echo "------------------------------------------------------------"

python -u train_deriv.py "$@"

echo "------------------------------------------------------------"
echo "[train_deriv_job] done at $(date -u +%FT%TZ)"
