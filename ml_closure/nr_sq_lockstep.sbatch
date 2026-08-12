#!/bin/bash
#SBATCH -J sq_lockstep
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -t 06:00:00
#SBATCH --mem=48G
#SBATCH -o slurm_logs/sq_lockstep.%j.out
#SBATCH --mail-user=sanaamz@mit.edu --mail-type=FAIL
# nr_sq_lockstep.sbatch -- FPSq-chirp LOCKSTEP TWIN, sgs_brink perfect-
# closure arm (coarse 256^2 + live fine 2048^2 twin re-integrated from the
# relayed restart IC; injects Pi_jac + the Brinkman commutator, recomputed
# every step from the live states -- CONVENTIONS 10; NO network).
#
# ORCD port of the mseas cape-short construction (nr_perfect_job.sh env
# interface, job 1851165 / NR_SGSBRINK_33P): same payload nr_perfect_run.py,
# same flags (NR_TSHED_MEAN=1 NR_HOULI=0 NR_BANDLOG=1 NR_SNAP_EVERY=5000
# NR_FLUSH_EVERY=50000 NR_DEALIAS_JAC=0), member/geometry/table swapped.
#
# 6 h CAP NOTE: nr_perfect_run.py has NO resume -- the horizon MUST fit one
# job.  The preflight on mseas sized PER so est. wall < 5.5 h at the
# measured L40S rate (0.0181 s/step); the budget is re-asserted below from
# the relayed LOCKSTEP_STAGE_OK.json (L026: missing stamp = FAIL, not pass).
# NR_FLUSH_EVERY=50000 partials (complete=false, L025) are the only salvage
# if the estimate is wrong.
set -e
source ~/qg-env-piff/bin/activate
cd ~/qg-closure/ml_closure

: "${MEMBER:?MEMBER not set}"
: "${IC:?IC not set (this member's OWN fine IC npz -- never another member's)}"
: "${PER:?PER not set}"
: "${NR_SGS_OUT:?NR_SGS_OUT not set}"
DATA=$HOME/qg-data/SGS_closure_ensemble_noreflection/$MEMBER
PRODUCT=${PRODUCT:-DNS_LES_s8_specg_jac32_dl15.npz}

# ---- the arm: EXACTLY the cape-short construction (only member swapped)
export NR_SGS=sgs_brink
export NR_SGS_OUT
export NR_TSHED_MEAN=1
export NR_HOULI=0
export NR_BANDLOG=1
export NR_SNAP_EVERY=5000
export NR_DEALIAS_JAC=0
export NR_FLUSH_EVERY=50000
# CONVENTIONS 10 is not negotiable from a job script (nr_perfect_job.sh):
unset NR_ALLOW_STORED_INJECTION
# the sub-grid arm carries no network -- refuse a leaked checkpoint
if [ -n "${NR_SGS_CKPT:-}" ]; then
  echo "[job] REFUSING: sgs_brink carries no network but NR_SGS_CKPT is set" >&2
  exit 2
fi

# ---- hard preconditions (L026: absent = FAIL LOUDLY, never default-pass)
for f in "$DATA/$PRODUCT" "$DATA/config.yaml" "$DATA/U_of_t.npz" \
         "$DATA/fine_chi_obs.npz" "$DATA/DATASET_MANIFEST.md" \
         "$DATA/LOCKSTEP_STAGE_OK.json" "$IC"; do
  test -f "$f" || { echo "[job] PRECONDITION FAILED: missing $f" >&2; exit 2; }
done
grep -q 'exit 0' "$DATA/NAN_STATUS.txt" \
  || { echo "[job] PRECONDITION FAILED: NAN_STATUS not clean" >&2; exit 2; }
# cross-member IC guard (the one mistake the rig cannot detect itself)
case "$IC" in
  "$DATA/"*) : ;;
  *) echo "[job] REFUSING: IC $IC is not under $DATA" >&2; exit 2 ;;
esac
# stamp/sha/mask preconditions -- tracked payload, never a heredoc (L017)
python nr_sq_orcd_precheck.py "$DATA" "$IC" \
  || { echo "[job] PRECHECK REFUSED -- no run" >&2; exit 2; }

# ---- provenance (L017, nr_perfect_job.sh block): content digest of the
# deployed bytes, never a hand-written tag
CODE_FILES="nr_perfect_run.py nr_common.py jacobian32.py refilter_specg.py
  metrics.py houli.py closure_forcing.py nr_sq_orcd_precheck.py nr_sq_lockstep.sbatch"
echo "[job] deployed file hashes:" && sha256sum $CODE_FILES
export NR_CODE_SHA=tree-sha256:$(sha256sum $CODE_FILES | sha256sum | cut -d' ' -f1)
echo "[job] code_sha=$NR_CODE_SHA"
echo "[job] $SLURM_JOB_ID $(date -Is) MEMBER=$MEMBER IC=$IC PER=$PER OUT=$NR_SGS_OUT"
python -c 'import torch; print("[job] cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")'

rc=0
python nr_perfect_run.py "$DATA" "$IC" "$PRODUCT" "$PER" || rc=$?
echo "[job] done $(date -Is) rc=$rc"
exit $rc
