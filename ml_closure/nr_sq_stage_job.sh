#!/bin/bash
#$ -S /bin/bash
#$ -cwd
#$ -j y
#$ -o /gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-sgs-closure/logs/
# nr_sq_stage_job.sh -- STAGE step for the FPSq-chirp ORCD lockstep twin
# (sgs_brink perfect-closure arm).  Submitted 2026-08-11 with
# -hold_jid 1852409 (the newcase manifest job): SGE releases this job when
# that job leaves the queue WHATEVER its outcome, so the artifacts -- not
# queue state -- decide success (nr_perfect_watch_job.sh FINALIZE pattern;
# L025/L026).
#
# On chain success it (1) runs nr_sq_preflight.py (gates + horizon
# arithmetic -> LOCKSTEP_STAGE_OK.json / .env), (2) extracts the fine
# restart IC and fine chi_obs from DNS_FR.npz via the tracked payloads
# nr_extract_fine_ic.py / nr_extract_fine_chi.py (the twin RE-INTEGRATES
# the fine solver from this IC -- the 7-11 GB DNS_FR.npz never leaves
# mseas), and (3) spools a mail.  The RELAY + sbatch submission are NOT
# done here: compute nodes cannot reach the ORCD control socket (it lives
# on the login node); the cron-armed nr_sq_fire_orcd.sh does that, keyed
# on LOCKSTEP_STAGE_OK.json + the IC/chi files this job writes.
#
# L017: payloads are tracked files, hashes printed below. No python heredocs.
# Submit:  qsub -q all.q -N sqlk_stage -hold_jid 1852409 \
#            -v MEMBER=FPSq-chirp nr_sq_stage_job.sh
set -u
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
CODE=$ROOT/qg-sgs-closure/ml_closure
PY=$ROOT/qg-env-piff/bin/python
P=$ROOT/reporting/pending_mail
mkdir -p "$P"

: "${MEMBER:?MEMBER not set}"
M=$ENS/$MEMBER
test -d "$M" || { echo "[stage] no member dir $M" >&2; exit 2; }

cd "$CODE"
echo "[stage] $JOB_ID $(date -Is) MEMBER=$MEMBER"
echo "[stage] payload hashes:" && sha256sum \
  nr_sq_preflight.py nr_extract_fine_ic.py nr_extract_fine_chi.py \
  nr_common.py nr_sq_stage_job.sh

mail_fail () {
  { echo "To: sanaamz@mit.edu"
    echo "Subject: [QG][SQ-LOCKSTEP][sgs] STAGE FAILED for $MEMBER -- ORCD twin will NOT fire"
    echo
    echo "$1"
    echo
    cat "$M/LOCKSTEP_STAGE_FAIL.txt" 2>/dev/null
    cat "$M/NAN_STATUS.txt" 2>/dev/null
  } > "$P/sqlk_stagefail_${MEMBER}_$$.mail"
}

# ---- 1. gates + arithmetic (writes LOCKSTEP_STAGE_OK.json / .env or FAIL)
$PY nr_sq_preflight.py "$M" || { mail_fail "preflight gate refused (see below)"; exit 3; }

# shellcheck disable=SC1090
. "$M/LOCKSTEP_STAGE.env"   # T_START, IC_NAME, PER, NR_OUT, N_STEPS_EST
echo "[stage] preflight: T_START=$T_START IC_NAME=$IC_NAME PER=$PER OUT=$NR_OUT STEPS=$N_STEPS_EST"

# ---- 2. fine IC + fine chi (cross-member guard: OUT under this member)
OUT_IC=$M/$IC_NAME
case "$OUT_IC" in
  "$ENS/$MEMBER/"*) : ;;
  *) echo "[stage] REFUSING: IC $OUT_IC not under $ENS/$MEMBER" >&2; exit 2 ;;
esac
$PY nr_extract_fine_ic.py "$M" "$T_START" "$OUT_IC" \
  || { mail_fail "fine IC extraction failed"; exit 4; }
$PY nr_extract_fine_chi.py "$M" \
  || { mail_fail "fine chi extraction failed"; exit 4; }
test -f "$M/fine_chi_obs.npz" || { mail_fail "fine_chi_obs.npz absent after extraction"; exit 4; }

# record the asset shas next to the stage stamp (the fire script re-verifies
# after transfer against these)
sha256sum "$OUT_IC" "$M/fine_chi_obs.npz" > "$M/LOCKSTEP_ASSET_SHA256.txt"
cat "$M/LOCKSTEP_ASSET_SHA256.txt"

{ echo "To: sanaamz@mit.edu"
  echo "Subject: [QG][SQ-LOCKSTEP][sgs] STAGED: $MEMBER ready for ORCD relay ($PER periods, ~$N_STEPS_EST steps)"
  echo
  echo "Preflight PASS. Assets written under $M:"
  echo "  $IC_NAME, fine_chi_obs.npz, LOCKSTEP_STAGE_OK.json"
  echo "The login-node cron trigger (nr_sq_fire_orcd.sh, every 30 min) will"
  echo "relay to ORCD and submit nr_sq_lockstep.sbatch exactly once."
  echo
  cat "$M/LOCKSTEP_STAGE_OK.json"
} > "$P/sqlk_staged_${MEMBER}_$$.mail"
echo "[stage] done $(date -Is)"
