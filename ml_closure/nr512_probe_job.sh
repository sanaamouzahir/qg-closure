#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# STEP-1 gates for the 512-grid / 128-mode-content coarse-arm proposal.
# CPU only (three short stages), mseas/SGE.
# Submit with:  qsub -q ib.q -N nr512probe -v MEMBER=FPC-const nr512_probe_job.sh
# L017: the payload is the tracked file nr512_probe.py -- never a heredoc.
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python

: "${MEMBER:?MEMBER not set}"
OUT=${OUT:-NR512_probe}

cd "$CODE" && echo "[job] $JOB_ID $(date -Is) MEMBER=$MEMBER OUT=$OUT"
echo "[job] code_sha=$(cat $CODE/DEPLOY_SHA 2>/dev/null || echo unset)"
echo "[job] deployed file hashes:" && sha256sum nr512_probe.py nr_common.py jacobian32.py metrics.py refilter_specg.py nr512_probe_job.sh
for S in s256 s512 cmp; do
  echo "[job] ---- stage $S ----"
  $PY nr512_probe.py --member "$ENS/$MEMBER" --out "$OUT" --stage "$S"
done
echo "[job] done $(date -Is) rc=$?"
