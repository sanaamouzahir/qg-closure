#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# C4 DNS-side force extraction (Sanaa order 2026-08-07): the body integral
# on the UNFILTERED fine 2048^2 field, plus the truth-side Pi co-spectra
# that close B8.  Submit with:
#   qsub -N dnsf_<member> -v MEMBER=<name>[,WHAT=forces|b8|both] fdns_force_job.sh
# L017: payloads are the tracked .py files -- never a heredoc.  CPU only.
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python

: "${MEMBER:?MEMBER not set}"
WHAT=${WHAT:-both}
OUT=${OUT:-$ROOT/qg-sgs-closure/reports/fp_extract}
TS=""; [ -n "${TSHED:-}" ] && TS="--t-shed $TSHED"

cd "$CODE"
echo "[job] $JOB_ID $(date -Is) MEMBER=$MEMBER WHAT=$WHAT"
echo "[job] code_sha=$(cat $CODE/DEPLOY_SHA 2>/dev/null || echo unset)"
echo "[job] deployed file hashes:"
sha256sum extract_forces_dns.py extract_pi_cospectra.py force_extraction.py \
          nr_common.py fdns_force_job.sh

if [ "$WHAT" = "forces" ] || [ "$WHAT" = "both" ]; then
  nice -n 19 ionice -c3 $PY extract_forces_dns.py \
    --member "$ENS/$MEMBER" --out "$OUT" $TS
fi
if [ "$WHAT" = "b8" ] || [ "$WHAT" = "both" ]; then
  nice -n 19 ionice -c3 $PY extract_pi_cospectra.py \
    --member "$ENS/$MEMBER" --out "$OUT" $TS
fi
echo "[job] done $(date -Is) rc=$?"
