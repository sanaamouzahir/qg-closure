#!/bin/bash
# watch_job2_cancel.sh -- LAPTOP script (Git Bash), run by the Sonnet for SWITCH_2P.md step 1.  Never run on ORCD.
#
#   bash watch_job2_cancel.sh            watch Job 2 (27206406); cancel it the moment status/val_oof_newton.ok.json exists
#
# Every POLL_S seconds (default 180) it makes ONE ORCD call through the one route (wsl.exe -> ssh orcdw).  That call:
#   - lists Job 2's ok marks and the failed marks of its remaining stages (train_oof_newton, val_oof_newton,
#     data_loop_picard; older failed marks of other stages are ignored), counts "JOB 2 STAGE data_loop_picard" in Job 2's log,
#     and prints Job 2's squeue state;                                                         (read only)
#   - ONLY IF status/val_oof_newton.ok.json exists: scancel 27206406 in the SAME call, waits on ORCD (squeue every 15 s,
#     at most 10 min) until the job is gone, and prints sacct.  Doing the cancel inside the poll call saves up to one
#     poll period of old-draw writes (Job 2 starts data_loop_picard right after val_oof_newton).
# So one poll = one ssh call, the cancel included: 20 calls per hour.  MAX_POLLS (default 160 = 8 h) caps the total.
#
# Exit codes: 0 Job 2 cancelled and gone (sacct printed); 2 Job 2 left the queue WITHOUT val_oof_newton.ok.json (failed or
# ended: nothing cancelled); 3 a *.failed*.json of Job 2 appeared (nothing cancelled); 4 data_loop_picard.ok.json exists
# (STOP: the whole old-draw stage finished; cancelled anyway); 5 the job did not leave squeue within 10 min after scancel;
# 6 three ORCD calls in a row failed; 7 MAX_POLLS reached.  Every poll line goes to stdout and to LOG (default ./watch_job2.log).
# Test hook (laptop tests only): WATCH_LOCAL=1 runs the remote command with local bash instead of ssh.
set -u
JOBID=${JOBID:-27206406}
POLL_S=${POLL_S:-180}
MAX_POLLS=${MAX_POLLS:-160}
LOG=${LOG:-./watch_job2.log}
# the remote command: no single quotes inside (it travels inside '...' through wsl bash)
REMOTE='R=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_v4; S=$R/status; J='"$JOBID"';
echo "T $(date +%Y-%m-%dT%H:%M:%S)";
for m in train_oof_picard val_oof_picard train_oof_newton val_oof_newton data_loop_picard; do [ -f $S/$m.ok.json ] && echo "OK $m"; done;
for m in train_oof_newton val_oof_newton data_loop_picard; do [ -f $S/$m.failed.json ] && echo "FAILED $m.failed.json"; done;
c=$(grep -c "JOB 2 STAGE data_loop_picard" $R/log/g7port_job2_train.$J.log 2>/dev/null); echo "LOOPSTAGE ${c:-nolog}";
echo "SQ $(squeue -h -j $J -o %T 2>/dev/null | head -1)";
if [ -f $S/val_oof_newton.ok.json ]; then
  echo "CANCEL sending scancel $J"; scancel $J;
  n=0; while [ -n "$(squeue -h -j $J -o %T 2>/dev/null)" ] && [ $n -lt 40 ]; do sleep 15; n=$((n+1)); done;
  if [ -z "$(squeue -h -j $J -o %T 2>/dev/null)" ]; then echo "GONE after $n x 15 s"; else echo "NOTGONE after 10 min"; fi;
  c=$(grep -c "JOB 2 STAGE data_loop_picard" $R/log/g7port_job2_train.$J.log 2>/dev/null); echo "LOOPSTAGE_AFTER ${c:-nolog}";
  sacct -j $J -X -n -o JobID,JobName,State,ExitCode,End | sed "s/^/SACCT /";
fi'
call() {
  if [ -n "${WATCH_LOCAL:-}" ]; then bash -c "$REMOTE"; return $?; fi
  ( cd /c && wsl.exe -e bash -c "ssh orcdw '$REMOTE'" )
}
say() { echo "$*" | tee -a "$LOG"; }
fails=0
for ((i = 1; i <= MAX_POLLS; i++)); do
  out=$(call 2>&1); rc=$?
  say "== poll $i/$MAX_POLLS (laptop $(date +%H:%M:%S), ssh rc $rc)"
  printf '%s\n' "$out" | sed 's/^/   /' | tee -a "$LOG"
  if [ $rc -ne 0 ] || ! printf '%s\n' "$out" | grep -q '^SQ'; then
    fails=$((fails + 1)); [ $fails -ge 3 ] && { say "== STOP: 3 ORCD calls in a row failed"; exit 6; }
  else
    fails=0
    if printf '%s\n' "$out" | grep -q '^CANCEL'; then
      printf '%s\n' "$out" | grep -q '^OK data_loop_picard' && { say "== STOP: data_loop_picard.ok.json exists (old-draw stage finished); Job 2 cancelled"; exit 4; }
      printf '%s\n' "$out" | grep -q '^GONE' || { say "== STOP: Job $JOBID not gone 10 min after scancel"; exit 5; }
      say "== DONE: Job $JOBID cancelled and gone; go to SWITCH_2P.md step 2"; exit 0
    fi
    printf '%s\n' "$out" | grep -q '^FAILED' && { say "== STOP: a failed mark appeared; nothing cancelled"; exit 3; }
    printf '%s\n' "$out" | grep -q '^SQ [A-Z]' || { say "== STOP: Job $JOBID left the queue without val_oof_newton.ok.json; nothing cancelled"; exit 2; }
  fi
  [ $i -lt $MAX_POLLS ] && sleep "$POLL_S"
done
say "== STOP: MAX_POLLS ($MAX_POLLS) reached; Job $JOBID not cancelled"
exit 7
