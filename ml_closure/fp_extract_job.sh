#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# C2/C4 force + probe extraction from the STORED fields (Sanaa 2026-08-07).
# Submit with:  qsub -N fpx_<member> -v MEMBER=<name>,SMAG=<dir>,LES=<dir>,NN=<tag> \
#                    fp_extract_job.sh
# L017: the payload is the tracked file extract_forces_probes.py -- never a
# heredoc.  CPU only (numpy); no GPU is requested and none is used.
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python

: "${MEMBER:?MEMBER not set}"
: "${SMAG:?SMAG run dir not set}"
: "${LES:?LES run dir not set}"
: "${NN:?NN probe-meta stage tag not set}"
OUT=${OUT:-$ROOT/qg-sgs-closure/reports/fp_extract}
# TSHED: the member's RULED T_shed.  Unset = the payload default
# D/(0.21 U(t_0)), which is only right on a constant-inflow member.
TS=""; [ -n "${TSHED:-}" ] && TS="--t-shed $TSHED"

cd "$CODE"
echo "[job] $JOB_ID $(date -Is) MEMBER=$MEMBER SMAG=$SMAG LES=$LES NN=$NN"
echo "[job] code_sha=$(cat $CODE/DEPLOY_SHA 2>/dev/null || echo unset)"
echo "[job] deployed file hashes:"
sha256sum extract_forces_probes.py force_extraction.py nr_common.py \
          refilter_specg.py fp_extract_job.sh

$PY extract_forces_probes.py \
  --member "$ENS/$MEMBER" \
  --probe-meta "$CODE/fp_stage/$NN/meta.json" \
  --arm "SMAG=$ENS/$MEMBER/$SMAG" \
  --arm "LES=$ENS/$MEMBER/$LES" \
  --out "$OUT" $TS
echo "[job] done $(date -Is) rc=$?"
