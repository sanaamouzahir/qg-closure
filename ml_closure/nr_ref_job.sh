#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# Coarse reference rollout (wave 1 = NO CLOSURE), 256^2, mseas/SGE.
# Submit with:  qsub -q ibgpu.q -l gpu=1 -N ref_<member> \
#                    -v MEMBER=<name>,PERIODS=<p>,TFLOOR=<t>,OUT=<dir> \
#                    nr_ref_job.sh
# L017: the payload is the tracked file nr_ref_run.py -- never a heredoc.
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python

: "${MEMBER:?MEMBER not set}"
: "${PERIODS:?PERIODS not set}"
: "${TFLOOR:?TFLOOR not set}"
OUT=${OUT:-NR_ref_none}
SAVE_EVERY=${SAVE_EVERY:-5000}
ARM=${ARM:-none}
# CS is passed through ONLY when set. There is no default C_s here and
# none is invented: --arm smag without --cs makes the payload exit.
CSARG=""
if [ -n "${CS:-}" ]; then CSARG="--cs $CS"; fi
# TSTART pins the start frame (modulated members: the window must contain
# the inflow ramp, which the payload's ANCHOR_T=45 search cannot select).
# Passed through ONLY when set; unset = the legacy anchor selection.
TSARG=""
if [ -n "${TSTART:-}" ]; then TSARG="--t-start $TSTART"; fi
# FORCE_EVERY turns on the dense Brinkman body-integral accumulator
# (nr_force_acc.py -> forces.csv). Unset/0 = OFF = bit-identical to a run
# without it; the force is two scalars per sample, so it decouples the
# force cadence from the field cadence that aliased C_D.
FEARG=""
if [ -n "${FORCE_EVERY:-}" ]; then FEARG="--force-every $FORCE_EVERY"; fi

cd "$CODE" && echo "[job] $JOB_ID $(date -Is) MEMBER=$MEMBER ARM=$ARM CS=${CS:-unset} PERIODS=$PERIODS TFLOOR=$TFLOOR TSTART=${TSTART:-unset} OUT=$OUT SAVE_EVERY=$SAVE_EVERY FORCE_EVERY=${FORCE_EVERY:-0} NR_DEALIAS_JAC=${NR_DEALIAS_JAC:-0} NR_HOULI=${NR_HOULI:-0} NR_TSHED_MEAN=${NR_TSHED_MEAN:-0}"
echo "[job] code_sha=$(cat $CODE/DEPLOY_SHA 2>/dev/null || echo unset)"
echo "[job] deployed file hashes:" && sha256sum nr_ref_run.py nr_common.py jacobian32.py metrics.py refilter_specg.py smagorinsky.py houli.py nr_force_acc.py nr_ref_job.sh
export NR_CODE_SHA=$(cat $CODE/DEPLOY_SHA 2>/dev/null || echo unset)
$PY -c 'import torch; print("[job] cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")'
$PY nr_ref_run.py --member "$ENS/$MEMBER" --arm "$ARM" $CSARG $TSARG \
  --periods "$PERIODS" --t-floor "$TFLOOR" \
  --save-every "$SAVE_EVERY" $FEARG --out "$OUT"
echo "[job] done $(date -Is) rc=$?"
