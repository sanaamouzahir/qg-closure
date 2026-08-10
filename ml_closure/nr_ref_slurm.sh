#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 05:30:00
#SBATCH -o %x-%j.out
#SBATCH -e %x-%j.out
# ORCD (Slurm) twin of nr_ref_job.sh -- coarse reference / Smagorinsky arm
# with the dense Brinkman body-integral accumulator.
#
# L017: the payload is the tracked file nr_ref_run.py, never a heredoc, and
# the deployed file hashes are printed into the run log so a result can
# always be tied to the exact code that produced it.
#
# CROSS-HOST NOTE, and it is a scientific caveat rather than a footnote: a
# run here is NOT bit-identical to the same arm on mseas.  Different GPU
# architecture and different cuFFT reduction order seed a ~1e-16 difference,
# and this is a chaotic wake -- the campaign's own twin measurement
# (corr 0.9994 at 3 T_shed, 0.089 at 8) is how fast this trajectory family
# separates.  So an ORCD re-run reproduces an mseas arm's STATISTICS, not
# its trajectory, and it cannot be used to satisfy the "reproduces the
# original on shared save points" gate.  Use the same host for that gate.
#
# Submit:
#   sbatch -J <name> --export=ALL,MEMBER=...,ARM=...,CS=...,PERIODS=...,\
#          TFLOOR=...,TSTART=...,OUT=...,SAVE_EVERY=5000,FORCE_EVERY=...,\
#          NR_HOULI=1,NR_DEALIAS_JAC=0,NR_TSHED_MEAN=... nr_ref_slurm.sh
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ENS=$HOME/qg-data/SGS_closure_ensemble_noreflection
CODE=$HOME/qg-closure/ml_closure
PY=$HOME/qg-env-piff/bin/python

: "${MEMBER:?MEMBER not set}"
: "${PERIODS:?PERIODS not set}"
: "${TFLOOR:?TFLOOR not set}"
OUT=${OUT:-NR_ref_none_dense}
SAVE_EVERY=${SAVE_EVERY:-5000}
ARM=${ARM:-none}
CSARG=""; [ -n "${CS:-}" ] && CSARG="--cs $CS"
TSARG=""; [ -n "${TSTART:-}" ] && TSARG="--t-start $TSTART"
FEARG=""; [ -n "${FORCE_EVERY:-}" ] && FEARG="--force-every $FORCE_EVERY"

cd "$CODE"
echo "[job] $SLURM_JOB_ID $(date -Is) host=$(hostname) MEMBER=$MEMBER ARM=$ARM CS=${CS:-unset} PERIODS=$PERIODS TFLOOR=$TFLOOR TSTART=${TSTART:-unset} OUT=$OUT SAVE_EVERY=$SAVE_EVERY FORCE_EVERY=${FORCE_EVERY:-0} NR_HOULI=${NR_HOULI:-0} NR_DEALIAS_JAC=${NR_DEALIAS_JAC:-0} NR_TSHED_MEAN=${NR_TSHED_MEAN:-0}"
echo "[job] deployed file hashes:"
sha256sum nr_ref_run.py nr_common.py jacobian32.py metrics.py \
          refilter_specg.py smagorinsky.py houli.py fieldrec.py \
          nr_force_acc.py nr_ref_slurm.sh
export NR_CODE_SHA=$(cat $CODE/DEPLOY_SHA 2>/dev/null || echo unset)
$PY -c 'import torch; print("[job] cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")'
$PY nr_ref_run.py --member "$ENS/$MEMBER" --arm "$ARM" $CSARG $TSARG \
  --periods "$PERIODS" --t-floor "$TFLOOR" \
  --save-every "$SAVE_EVERY" $FEARG --out "$OUT"
echo "[job] done $(date -Is) rc=$?"
