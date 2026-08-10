#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-sgs-closure/logs/
# nr_ic_extract_job.sh -- build the two FINE assets the lockstep rig needs
# for a member: its single-frame fine IC at t_floor, and its fine chi_obs.
#
# Both live only inside that member's DNS_FR.npz (7-11 GB, mseas-resident),
# which is why this is a job and not a login-node command.
#
# L017: the payloads are the tracked files nr_extract_fine_ic.py and
# nr_extract_fine_chi.py -- never a heredoc. Their hashes are printed so the
# assets can be reconciled against the repo afterwards.
#
# Submit with:
#   qsub -q all.q -N <name> -v MEMBER=<member>,T0=<t_floor>,OUT=<abs npz> \
#        nr_ic_extract_job.sh
set -e
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python

: "${MEMBER:?MEMBER not set}"
# NB: no apostrophes inside a ${VAR:?...} message -- a lone one opens a quote
# and bash then hunts for the closing brace to end of file.
: "${T0:?T0 not set -- use this member OWN t_floor, from its coarse arm meta.json}"
: "${OUT:?OUT not set (absolute path of the fine IC npz to write)}"

test -d "$ENS/$MEMBER" || { echo "[ic] no member dir $ENS/$MEMBER" >&2; exit 2; }
test -f "$ENS/$MEMBER/DNS_FR.npz" || { echo "[ic] no DNS_FR.npz" >&2; exit 2; }
# Same cross-member guard as nr_perfect_job.sh: an asset written outside its
# own member's directory is the one mistake nothing downstream can detect.
case "$OUT" in
  "$ENS/$MEMBER/"*) : ;;
  *) echo "[ic] REFUSING: OUT $OUT is not under $ENS/$MEMBER" >&2; exit 2 ;;
esac

cd "$CODE"
echo "[ic] $JOB_ID $(date -Is) MEMBER=$MEMBER T0=$T0 OUT=$OUT"
echo "[ic] payload hashes:" && sha256sum \
  nr_extract_fine_ic.py nr_extract_fine_chi.py nr_common.py nr_ic_extract_job.sh

rc=0
$PY nr_extract_fine_ic.py "$ENS/$MEMBER" "$T0" "$OUT" || rc=$?
if [ $rc -eq 0 ]; then
  $PY nr_extract_fine_chi.py "$ENS/$MEMBER" || rc=$?
fi

# The rig reads both by name; report what actually landed rather than
# assuming the writes succeeded (L016: state what was observed).
echo "[ic] resulting assets:"
ls -l "$OUT" "$ENS/$MEMBER/fine_chi_obs.npz" 2>&1 || true
echo "[ic] done $(date -Is) rc=$rc"
exit $rc
