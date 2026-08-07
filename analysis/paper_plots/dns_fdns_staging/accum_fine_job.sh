#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
# Fine-DNS station accumulation for the fDNS-vs-DNS figure set.
# L017: the payload is the tracked accum_fine.py, never a heredoc.
#
# The accumulator goes to THIS JOB'S .o FILE, which lands in the submit cwd.
# Submit from /gdata -- mseas-data2:/home is 93% full and has thrown a real
# "Disk quota exceeded"; nothing here may write to that home.
#
# STATIONS uses ':' as its separator on the wire, NOT ',': SGE's -v splits
# its own argument on commas, so a comma-separated station list would be
# parsed as extra environment variables and the job would silently run with
# a truncated list. Translated back to ',' below.
#
# qsub -q all.q -N acc_cape \
#   -v MEMBER=FPCape-const,I0=99,I1=254,STATIONS=-1.0:1.06:1.54,ASSERTD=2.6471 \
#   accum_fine_job.sh
set -e
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
PY=$ROOT/qg-env-piff/bin/python

: "${MEMBER:?MEMBER not set}"
: "${I0:?I0 not set}"
: "${I1:?I1 not set}"
: "${STATIONS:?STATIONS not set}"
: "${ASSERTD:?ASSERTD not set}"

case "$PWD" in
  /gdata/*) : ;;
  *) echo "[job] REFUSING: cwd $PWD is not under /gdata; the .o accumulator" \
          "would land on a filesystem that is 93% full" >&2; exit 2 ;;
esac

ST=$(echo "$STATIONS" | tr ':' ',')
echo "[job] $JOB_ID $(date -Is) MEMBER=$MEMBER I0=$I0 I1=$I1"
echo "[job] STATIONS(x/D)=$ST ASSERTD=$ASSERTD"
echo "[job] payload sha256: $(sha256sum accum_fine.py | cut -c1-16)"
$PY accum_fine.py "$I0" "$I1" --member "$MEMBER" \
    --stations "$ST" --assert-d "$ASSERTD"
echo "[job] done $(date -Is) rc=$?"
