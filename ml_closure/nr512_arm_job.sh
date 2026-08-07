#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# 512-grid / 128-mode-content coarse arms + twin pair, mseas/SGE.
# Submit with:
#   qsub -q ibgpu.q -l gpu=1 -N n512A -v MEMBER=FPC-const,STAGE=arm,MASK=none,OUT=NR512_A_unmasked,PERIODS=20 nr512_arm_job.sh
# L017: the payload is the tracked file nr512_arm.py -- never a heredoc.
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python

: "${MEMBER:?MEMBER not set}"
: "${STAGE:?STAGE not set}"
MASK=${MASK:-none}
OUT=${OUT:-NR512_A}
PERIODS=${PERIODS:-20}
HORIZON=${HORIZON:-15}
SAVE_EVERY=${SAVE_EVERY:-5000}

cd "$CODE" && echo "[job] $JOB_ID $(date -Is) MEMBER=$MEMBER STAGE=$STAGE MASK=$MASK OUT=$OUT PERIODS=$PERIODS HORIZON=$HORIZON"
echo "[job] code_sha=$(cat $CODE/NR512_SHA 2>/dev/null || echo unset)"
echo "[job] deployed file hashes:" && sha256sum nr512_arm.py nr_common.py jacobian32.py metrics.py refilter_specg.py fieldrec.py nr512_arm_job.sh
export NR_CODE_SHA=$(cat $CODE/NR512_SHA 2>/dev/null || echo unset)
$PY -c 'import torch; print("[job] cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")'
$PY nr512_arm.py --member "$ENS/$MEMBER" --stage "$STAGE" --mask "$MASK" \
  --out "$OUT" --periods "$PERIODS" --horizon "$HORIZON" \
  --save-every "$SAVE_EVERY"
echo "[job] done $(date -Is) rc=$?"
