#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-sgs-closure/logs/
# nr_perfect_job.sh -- SGE worker for the LOCKSTEP rollout rig
# (fine 2048^2 twin + coarse 256^2 arm), mseas.  The ORCD counterpart is
# nr_hybrid.sbatch; this is the SAME payload with the SAME environment
# interface, so an arm is host-portable and its meta records identical
# flags either way.  Sanaa ruling 2026-08-09: horizons that exceed ORCD's
# 6 h partition cap run here, where ibgpu.q has h_rt = s_rt = INFINITY.
#
# Submit with (queue/gpu flags are EXACTLY these -- scripts/sge/CLAUDE.md;
# never -q ibamd.q, never -l h_vmem=...G):
#   qsub -q ibgpu.q -l gpu=1 -N <name> \
#        -v MEMBER=<member>,IC=<abs path>,PERIODS=<p>,NR_SGS=sgs_brink,\
# NR_SGS_OUT=<dir>,NR_TSHED_MEAN=1,NR_HOULI=0,NR_BANDLOG=1,NR_SNAP_EVERY=5000 \
#        nr_perfect_job.sh
#
# L017: the payload is the tracked file nr_perfect_run.py -- never a
# heredoc -- and every deployed hash is printed below so the run's meta can
# be reconciled against the repo after the fact.
set -e
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python

: "${MEMBER:?MEMBER not set}"
: "${IC:?IC not set (this member's OWN fine IC npz -- never another member's)}"
: "${PERIODS:?PERIODS not set}"
: "${NR_SGS:?NR_SGS not set}"
: "${NR_SGS_OUT:?NR_SGS_OUT not set}"
PRODUCT=${PRODUCT:-DNS_LES_s8_specg_jac32_dl15.npz}

# Arm flags. Defaults are the SAFE ones (everything off) so an unset
# variable can never silently turn a knob on; the caller states each.
export NR_SGS NR_SGS_OUT
export NR_TSHED_MEAN=${NR_TSHED_MEAN:-0}
export NR_HOULI=${NR_HOULI:-0}
export NR_BANDLOG=${NR_BANDLOG:-0}
export NR_SNAP_EVERY=${NR_SNAP_EVERY:-5000}
export NR_DEALIAS_JAC=${NR_DEALIAS_JAC:-0}
export NR_SGS_RUNDIR=${NR_SGS_RUNDIR:-}
export NR_SGS_CKPT=${NR_SGS_CKPT:-}

# CONVENTIONS 10 is not negotiable from a job script: a stored Pi may never
# be injected, so the ClosureForcing escape hatch is forced OFF here even if
# it leaks in from the submitting environment.
unset NR_ALLOW_STORED_INJECTION

# The sub-grid arm carries no network. If someone points this at an NN mode
# without a checkpoint the payload would fail deep inside the loop; fail now.
case "$NR_SGS" in
  nn|hybrid|p_swap_nn|nnonly|sgsonly_chain)
    : "${NR_SGS_RUNDIR:?NN mode needs NR_SGS_RUNDIR}"
    : "${NR_SGS_CKPT:?NN mode needs NR_SGS_CKPT}" ;;
  *)
    if [ -n "$NR_SGS_CKPT" ]; then
      echo "[job] REFUSING: NR_SGS=$NR_SGS carries no network but NR_SGS_CKPT is set ($NR_SGS_CKPT)" >&2
      exit 2
    fi ;;
esac

test -d "$ENS/$MEMBER" || { echo "[job] no member dir $ENS/$MEMBER" >&2; exit 2; }
test -f "$IC"          || { echo "[job] no IC file $IC" >&2; exit 2; }
test -f "$ENS/$MEMBER/$PRODUCT" || { echo "[job] no product" >&2; exit 2; }
# The IC must belong to THIS member -- the one cross-member mistake this rig
# cannot detect on its own (it would happily integrate FPC-const's t45 frame
# in another member's geometry and report a clean run).
case "$IC" in
  "$ENS/$MEMBER/"*) : ;;
  *) echo "[job] REFUSING: IC $IC is not under $ENS/$MEMBER" >&2; exit 2 ;;
esac

cd "$CODE"
echo "[job] $JOB_ID $(date -Is) MEMBER=$MEMBER IC=$IC PERIODS=$PERIODS"
echo "[job] NR_SGS=$NR_SGS OUT=$NR_SGS_OUT NR_HOULI=$NR_HOULI NR_TSHED_MEAN=$NR_TSHED_MEAN NR_BANDLOG=$NR_BANDLOG NR_SNAP_EVERY=$NR_SNAP_EVERY NR_DEALIAS_JAC=$NR_DEALIAS_JAC"
echo "[job] code_sha=$(cat $CODE/DEPLOY_SHA 2>/dev/null || echo unset)"
echo "[job] deployed file hashes:" && sha256sum \
  nr_perfect_run.py nr_common.py jacobian32.py refilter_specg.py \
  metrics.py houli.py nr_perfect_job.sh
export NR_CODE_SHA=$(sha256sum nr_perfect_run.py | cut -d' ' -f1)
$PY -c 'import torch; print("[job] cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")'
free -g | head -2

# rc is reported for BOTH outcomes: `set -e` would otherwise kill the shell
# before the trailing echo, so a failed run's only record would be the queue's.
rc=0
$PY nr_perfect_run.py "$ENS/$MEMBER" "$IC" "$PRODUCT" "$PERIODS" || rc=$?
echo "[job] done $(date -Is) rc=$rc"
exit $rc
