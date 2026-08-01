#!/bin/bash
# chain_mail_FPSubsail_job.sh -- terminal link of the FPSub-sail chain
# (Sanaa order 2026-07-31: email on completion WITH file locations).
# Held on the rerender job; drops a pending_mail message the send_pending
# relay (10-min cron) delivers. Reports sim + render verdicts honestly.
#$ -S /bin/bash
#$ -cwd
#$ -V
set -u
QG_ROOT=/gdata/projects/ml_scope/Closure_modeling/QG-closure
QG_DIR=$QG_ROOT/qg-simple-package-stable/src/qg
RUN=${1:-FPSub-sail}
RD=$QG_DIR/outputs/SGS_closure_ensemble/$RUN
B=$QG_ROOT/qg-sgs-closure
PEND=$QG_ROOT/reporting/pending_mail
mkdir -p "$PEND"

SIM_LOG=$(ls -t "$B"/logs/sgs_FPSub_sail.*.log 2>/dev/null | head -1)
REN_LOG=$(ls -t "$B"/logs/rr_FPSubsail.*.log 2>/dev/null | head -1)
SIM_STATE=$(grep -h "done at\|exited\|NAN-GUARD" "$SIM_LOG" 2>/dev/null | tail -2)
VERIFY=$(grep -h "verify" "$REN_LOG" 2>/dev/null | tail -6)

F=$PEND/FPSubsail_$(date +%s).mail
{
  echo "To: sanaamz@mit.edu"
  echo "Subject: [QG][REPORT][sgs] SUBOFF+sail (AFF-2) $RUN: sim + videos ready"
  echo
  echo "The DARPA SUBOFF hull-with-sail simulation finished and the videos"
  echo "are rendered. In plain English: this is the submarine silhouette"
  echo "with the sail (conning tower) on top -- the body is no longer"
  echo "top-bottom symmetric, so the wake sheds asymmetrically."
  echo
  echo "WHERE THE FILES ARE (on mseas):"
  echo "  run dir : $RD"
  echo "  videos  : $RD/DNS.mp4 (raw), $RD/DNS_clamped.mp4 (clamped colors)"
  echo "  scalars : $RD/scalars.npz (energy/enstrophy/forces every 10 steps)"
  echo "  sim log : $SIM_LOG"
  echo "  render  : $REN_LOG"
  echo
  echo "Simulation terminal lines (should say 'done at', not NaN):"
  echo "$SIM_STATE"
  echo
  echo "Video verification (each line should say verify OK, h264+yuv420p):"
  echo "$VERIFY"
  echo
  echo "Contents of the run dir:"
  ls -lh "$RD" 2>/dev/null | tail -12
} > "$F"
echo "[chain_mail] pending mail written: $F"
