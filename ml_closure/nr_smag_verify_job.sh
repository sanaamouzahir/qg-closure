#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# A-priori verification of the Smagorinsky arm on stored truth frames.
# qsub -q ibgpu.q -l gpu=1 -N smagver -v MEMBER=FPC-const,CSLIST="0.10 0.15 0.20",TFLOOR=44.55 nr_smag_verify_job.sh
# L017: payload is the tracked file nr_smag_verify.py -- never a heredoc.
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python

: "${MEMBER:?MEMBER not set}"
: "${CSLIST:?CSLIST not set -- there is no default C_s}"
TFLOOR=${TFLOOR:-44.55}
NFR=${NFR:-24}
OUT=${OUT:-NR_smag_verify}

cd "$CODE" && echo "[job] $JOB_ID $(date -Is) MEMBER=$MEMBER CSLIST=$CSLIST TFLOOR=$TFLOOR NFR=$NFR"
echo "[job] code_sha=$(cat $CODE/DEPLOY_SHA 2>/dev/null || echo unset)"
echo "[job] deployed file hashes:" && sha256sum nr_smag_verify.py smagorinsky.py nr_common.py nr_smag_verify_job.sh
export NR_CODE_SHA=$(cat $CODE/DEPLOY_SHA 2>/dev/null || echo unset)
$PY nr_smag_verify.py --member "$ENS/$MEMBER" --cs $CSLIST \
  --t-floor "$TFLOOR" --n-frames "$NFR" --out "$OUT"
echo "[job] done $(date -Is)"
