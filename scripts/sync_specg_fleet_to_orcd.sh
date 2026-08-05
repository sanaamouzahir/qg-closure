#!/bin/bash
# sync_specg_fleet_to_orcd.sh — push the dl=1.5 fleet products (+ config.yaml
# + U_of_t.npz per member) to ORCD via the mseas-resident ControlMaster
# socket (Sanaa rule 2026-08-05: data produced on mseas, rollouts/plots on
# ORCD; NEVER ssh ORCD directly — fail2ban). Runs ON the mseas front end.
# Writes progress + sha256 manifest to ~/refilter_logs/orcd_sync.log.
set -u
SRC=/gdata/projects/ml_scope/Closure_modeling/QG-closure/qg-simple-package-stable/src/qg/outputs/SGS_closure_ensemble_noreflection
DST='sanaamz@orcd-login.mit.edu'
CP="-o ControlPath=$HOME/.ssh/cm-orcd"
RDIR='~/qg-data/SGS_closure_ensemble_noreflection'
LOG=$HOME/refilter_logs/orcd_sync.log
: > "$LOG"
echo "[sync] start $(date -u +%FT%TZ)" >> "$LOG"
fail=0
for m in FPC-const FPC-ou FPC-ramp FPC-sine FPC-telS-A FPCape-const FPCape-ou \
         FPCape-ramp FPCape-sine FPCape-sine_Phalf FPCape-tel FPSub-sail \
         FPSub_3900 FPSub-sail_3900; do
  ssh $CP $DST "mkdir -p $RDIR/$m" >> "$LOG" 2>&1
  ok=1
  for f in DNS_LES_s8_specg_jac32_dl15.npz config.yaml U_of_t.npz; do
    if [ ! -f "$SRC/$m/$f" ]; then
      echo "[sync] $m/$f MISSING LOCALLY" >> "$LOG"; ok=0; fail=1; continue
    fi
    scp -q $CP "$SRC/$m/$f" "$DST:$RDIR/$m/$f" >> "$LOG" 2>&1 || { ok=0; fail=1; }
  done
  if [ $ok -eq 1 ]; then
    lsha=$(sha256sum "$SRC/$m/DNS_LES_s8_specg_jac32_dl15.npz" | cut -d' ' -f1)
    rsha=$(ssh $CP $DST "sha256sum $RDIR/$m/DNS_LES_s8_specg_jac32_dl15.npz" | cut -d' ' -f1)
    if [ "$lsha" = "$rsha" ]; then
      echo "[sync] $m OK sha256 $lsha" >> "$LOG"
    else
      echo "[sync] $m SHA MISMATCH local $lsha remote $rsha" >> "$LOG"; fail=1
    fi
  else
    echo "[sync] $m FAILED (see above)" >> "$LOG"
  fi
done
echo "[sync] done fail=$fail $(date -u +%FT%TZ)" >> "$LOG"
