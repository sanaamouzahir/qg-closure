#!/bin/bash
# nr_sq_fire_orcd.sh -- the ARMED TRIGGER for the FPSq-chirp ORCD lockstep
# twin (sgs_brink).  Runs on the mseas LOGIN node from cron every 30 min
# (the ORCD control socket is a unix socket on the login node -- compute
# jobs cannot reach it, which is why this is not part of nr_sq_stage_job.sh).
#
# Bounded by construction (L023): no filesystem sweeps -- only direct stats
# of named files -- and every pass exits within seconds unless it is the one
# pass that relays.  Single-shot: LOCKSTEP_FIRED is written BEFORE the
# sbatch attempt, so an ambiguous submission (ssh dropped mid-flight) can
# NEVER cause a resubmission -- it surfaces as an AMBIGUOUS mail for a human.
#
# Fires ONLY when nr_sq_stage_job.sh (itself -hold_jid on the manifest job
# 1852409 and gated on NAN_STATUS/product/manifest, L025/L026) has written
# LOCKSTEP_STAGE_OK.json + the IC/chi assets.  Relay = capeshort pattern
# (relay_capeshort_to_orcd.sh): stream over the socket, sha256 both sides,
# .part until verified.  Max 6 relay passes, then LOCKSTEP_RELAY_FAIL + mail.
set -u
ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
ENS=$ROOT/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
P=$ROOT/reporting/pending_mail
MEMBER=${MEMBER:-FPSq-chirp}
M=$ENS/$MEMBER
D='~/qg-data/SGS_closure_ensemble_noreflection/'$MEMBER
O="ssh -S $HOME/.ssh/cm-orcd sanaamz@orcd-login.mit.edu"
PRODUCT=DNS_LES_s8_specg_jac32_dl15.npz

# ---- fast exits (the 47 quiet passes)
[ -f "$M/LOCKSTEP_STAGE_OK.json" ] || exit 0
[ -f "$M/LOCKSTEP_FIRED" ] && exit 0
[ -f "$M/LOCKSTEP_RELAY_FAIL" ] && exit 0
[ -f "$M/LOCKSTEP_STAGE.env" ] || exit 0

# shellcheck disable=SC1090
. "$M/LOCKSTEP_STAGE.env"          # T_START, IC_NAME, PER, NR_OUT, N_STEPS_EST
[ -f "$M/$IC_NAME" ] && [ -f "$M/fine_chi_obs.npz" ] || exit 0

echo "=== nr_sq_fire pass $(date -Is) MEMBER=$MEMBER PER=$PER OUT=$NR_OUT"

# ---- relay attempt budget
A=$(cat "$M/.lockstep_relay_attempts" 2>/dev/null || echo 0)
A=$((A+1)); echo "$A" > "$M/.lockstep_relay_attempts"
if [ "$A" -gt 6 ]; then
  echo "RELAY GAVE UP after $((A-1)) passes" > "$M/LOCKSTEP_RELAY_FAIL"
  { echo "To: sanaamz@mit.edu"
    echo "Subject: [QG][SQ-LOCKSTEP][sgs] RELAY FAILED 6x for $MEMBER -- trigger STOOD DOWN"
    echo; echo "see $M and the fire log"; } > "$P/sqlk_relayfail_${MEMBER}_$$.mail"
  exit 1
fi

# ---- socket alive?
$O "true" 2>/dev/null || { echo "socket down, pass $A -- retry next cron"; exit 0; }

$O "mkdir -p $D" || { echo "FAIL mkdir"; exit 1; }

# ---- stream + verify (sha256 both sides; .part until verified; files
# already verified remotely are skipped so retries only move what is missing)
relay_one () {
  f=$1; req=$2
  if [ ! -f "$M/$f" ]; then
    [ "$req" = req ] && { echo "MISSING SOURCE $f"; return 1; }
    echo "skip optional $f"; return 0
  fi
  L=$(sha256sum "$M/$f" | cut -d' ' -f1)
  R=$($O "sha256sum $D/$f 2>/dev/null" | cut -d' ' -f1)
  [ "$L" = "$R" ] && { echo "already OK $f"; return 0; }
  echo "=== $f $(date +%H:%M:%S) $(stat -c %s "$M/$f") bytes"
  $O "cat > $D/$f.part" < "$M/$f" || { echo "FAIL stream $f"; return 1; }
  R=$($O "sha256sum $D/$f.part" | cut -d' ' -f1)
  if [ "$L" != "$R" ]; then echo "CHECKSUM MISMATCH $f -- left as .part"; return 1; fi
  $O "mv $D/$f.part $D/$f"
  echo "OK $f"
}

RC=0
for spec in "$PRODUCT:req" "config.yaml:req" "U_of_t.npz:req" \
            "$IC_NAME:req" "fine_chi_obs.npz:req" \
            "LOCKSTEP_STAGE_OK.json:req" "LOCKSTEP_ASSET_SHA256.txt:req" \
            "DATASET_MANIFEST.md:req" "NAN_STATUS.txt:req" \
            "reflection_probe.json:opt" "DEPLOY_STAMP_FPSq-chirp.txt:opt"; do
  relay_one "${spec%:*}" "${spec#*:}" || RC=1
done
[ $RC -ne 0 ] && { echo "relay incomplete, pass $A -- retry next cron"; exit 0; }
echo "RELAY COMPLETE $(date -Is)"

# ---- single-shot submission (FIRED written FIRST -- never resubmit)
echo "submitting at $(date -Is), pass $A" > "$M/LOCKSTEP_FIRED"
SUB=$($O "cd ~/qg-closure/ml_closure && mkdir -p slurm_logs && \
  sbatch --export=ALL,MEMBER=$MEMBER,IC=\$HOME/qg-data/SGS_closure_ensemble_noreflection/$MEMBER/$IC_NAME,PER=$PER,NR_SGS_OUT=$NR_OUT \
  nr_sq_lockstep.sbatch" 2>&1)
echo "sbatch: $SUB"
echo "sbatch: $SUB" >> "$M/LOCKSTEP_FIRED"
case "$SUB" in
  *"Submitted batch job"*)
    JID=${SUB##* }
    { echo "To: sanaamz@mit.edu"
      echo "Subject: [QG][SQ-LOCKSTEP][sgs] FIRED: $MEMBER lockstep twin on ORCD, Slurm $JID ($PER periods, ~$N_STEPS_EST steps, est <4.5 h of 6 h cap)"
      echo
      echo "arm: sgs_brink perfect closure (coarse 256^2 + live fine 2048^2 twin)"
      echo "out: $D/$NR_OUT"
      cat "$M/LOCKSTEP_STAGE_OK.json"
    } > "$P/sqlk_fired_${MEMBER}_$$.mail" ;;
  *)
    { echo "To: sanaamz@mit.edu"
      echo "Subject: [QG][SQ-LOCKSTEP][sgs] AMBIGUOUS submission for $MEMBER -- check ORCD squeue BY HAND, trigger will NOT retry"
      echo
      echo "sbatch output: $SUB"
      echo "LOCKSTEP_FIRED written; no automatic resubmission (by design)."
    } > "$P/sqlk_ambig_${MEMBER}_$$.mail" ;;
esac
