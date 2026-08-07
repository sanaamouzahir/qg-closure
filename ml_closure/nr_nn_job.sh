#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# NN-arm a-posteriori coarse rollout on mseas/SGE (ORCD's nr_nn.sbatch
# sibling). L017: payload is the tracked file nr_nn_run.py, never a heredoc.
# qsub -q ibgpu.q -l gpu=1 -N nnhouli -v MEMBER=FPC-const,ARM=nn,CKPT=...,T0=45.09,PER=3,OUT=NR_ref_nn_houli,NR_HOULI=1 nr_nn_job.sh
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python

: "${MEMBER:?MEMBER not set}"
: "${ARM:?ARM not set}"
: "${CKPT:?CKPT not set}"
: "${T0:?T0 not set}"
PER=${PER:-3}
OUT=${OUT:-NR_ref_nn_houli}

cd "$CODE" && echo "[job] $JOB_ID $(date -Is) MEMBER=$MEMBER ARM=$ARM CKPT=$CKPT T0=$T0 PER=$PER OUT=$OUT NR_HOULI=${NR_HOULI:-0} NR_DEALIAS_JAC=${NR_DEALIAS_JAC:-0} NR_EXTRA=${NR_EXTRA:-}"
echo "[job] code_sha=$(cat $CODE/DEPLOY_SHA 2>/dev/null || echo unset)"
echo "[job] deployed file hashes:" && sha256sum nr_nn_run.py nr_common.py houli.py closure_forcing.py dataset_piff.py model_cnn.py model_piff.py metrics.py jacobian32.py nr_nn_job.sh
echo "[job] ckpt hash:" && sha256sum "$CKPT"
export NR_CODE_SHA=$(cat $CODE/DEPLOY_SHA 2>/dev/null || echo unset)
$PY -c 'import torch; print("[job] cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")'
$PY nr_nn_run.py --member "$ENS/$MEMBER" --arm "$ARM" --ckpt "$CKPT" \
  --t-start "$T0" --periods "$PER" --out "$OUT" ${NR_EXTRA:-}
echo "[job] done $(date -Is)"
