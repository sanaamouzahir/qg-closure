#!/bin/bash
# watch_job2_cancel.sh -- LAPTOP script (Git Bash), run by the Sonnet for SWITCH_2P.md step 1.  Never run on ORCD.
#
#   bash watch_job2_cancel.sh            watch Job 2 (27206406); cancel it once status/val_oof_newton.ok.json exists AND
#                                        every out-of-loop result is verified saved (below)
#
# Every POLL_S seconds (default 180) it makes ONE ORCD call through the one route (wsl.exe -> ssh orcdw).  That call:
#   - lists Job 2's ok marks and the failed marks of its remaining stages (train_oof_newton, val_oof_newton,
#     data_loop_picard; older failed marks of other stages are ignored), counts "JOB 2 STAGE data_loop_picard" in Job 2's log,
#     and prints Job 2's squeue state;                                                         (read only)
#   - ONLY IF status/val_oof_newton.ok.json exists, in the SAME call, the save checks (Sanaa's rule, 29 Oct), each printed
#     as a "CHK PASS ..." or "CHK FAIL ..." line:                                              (read only)
#       (a) status/{train_oof_picard,train_oof_newton,val_oof_picard,val_oof_newton}.ok.json all exist;
#       (b) for $POOL/models/n2_v3_3d_picard and $POOL/models/n2_v3_3d_newton: manifest.json and weights.pkl exist and
#           sha256sum of weights.pkl = the manifest's weights_sha256 (the same grep as SWITCH_2P.md step 2a);
#       (c) the out-of-loop validation reports run_v4/json/val_oof_picard.json and val_oof_newton.json exist
#           (g7port_stages.sh: validate --out "$OUT/json/val_oof_$V.json").
#     ALL pass: scancel 27206406, wait on ORCD (squeue every 15 s, at most 10 min) until the job is gone, print sacct.
#     ANY fails: NO scancel; the call prints "NOCANCEL" and the watch exits 8.  Job 2 then runs on into data_loop_picard
#     and may write old-draw data meanwhile: the accepted cost, those writes are quarantined in SWITCH_2P.md step 2b.
#   Doing the cancel inside the poll call saves up to one poll period of old-draw writes (Job 2 starts data_loop_picard
#   right after val_oof_newton).  The checks cost 2 sha256sum of small files and a few test -f; no other compute.
# So one poll = one ssh call, the checks and the cancel included: 20 calls per hour.  MAX_POLLS (default 160 = 8 h) caps it.
#
# Exit codes: 0 Job 2 cancelled and gone (sacct printed); 2 Job 2 left the queue WITHOUT val_oof_newton.ok.json (failed or
# ended: nothing cancelled); 3 a *.failed*.json of Job 2 appeared (nothing cancelled); 4 data_loop_picard.ok.json exists
# (STOP: the whole old-draw stage finished; cancelled anyway, all save checks passed); 5 the job did not leave squeue within
# 10 min after scancel; 6 three ORCD calls in a row failed; 7 MAX_POLLS reached; 8 val_oof_newton.ok.json exists but a save
# check failed: marks/models/reports incomplete, NOT cancelled.  Every poll line goes to stdout and to LOG
# (default ./watch_job2.log).
# Test hooks (laptop tests only): WATCH_LOCAL=1 runs the remote command with local bash instead of ssh; with WATCH_LOCAL=1,
# WATCH_POOL=<dir> replaces the ORCD pool path (ignored without WATCH_LOCAL).
set -u
JOBID=${JOBID:-27206406}
POLL_S=${POLL_S:-180}
MAX_POLLS=${MAX_POLLS:-160}
LOG=${LOG:-./watch_job2.log}
POOL=/orcd/pool/005/sanaamz/S5_3d/g7port/v4
[ -n "${WATCH_LOCAL:-}" ] && POOL=${WATCH_POOL:-$POOL}
# the remote command: no single quotes and no backslashes inside (it travels inside '...' through wsl bash)
REMOTE='R=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g7port/run_v4; S=$R/status; J='"$JOBID"'; P='"$POOL"';
echo "T $(date +%Y-%m-%dT%H:%M:%S)";
for m in train_oof_picard val_oof_picard train_oof_newton val_oof_newton data_loop_picard; do [ -f $S/$m.ok.json ] && echo "OK $m"; done;
for m in train_oof_newton val_oof_newton data_loop_picard; do [ -f $S/$m.failed.json ] && echo "FAILED $m.failed.json"; done;
c=$(grep -c "JOB 2 STAGE data_loop_picard" $R/log/g7port_job2_train.$J.log 2>/dev/null); echo "LOOPSTAGE ${c:-nolog}";
echo "SQ $(squeue -h -j $J -o %T 2>/dev/null | head -1)";
if [ -f $S/val_oof_newton.ok.json ]; then
  g=0;
  for m in train_oof_picard train_oof_newton val_oof_picard val_oof_newton; do
    if [ -f $S/$m.ok.json ]; then echo "CHK PASS mark $m.ok.json exists"; else echo "CHK FAIL mark $m.ok.json missing"; g=1; fi; done;
  for v in picard newton; do M=$P/models/n2_v3_3d_$v;
    for f in manifest.json weights.pkl; do
      if [ -f $M/$f ]; then echo "CHK PASS model $v $f exists"; else echo "CHK FAIL model $v $f missing ($M/$f)"; g=1; fi; done;
    w=$(sha256sum $M/weights.pkl 2>/dev/null | cut -d" " -f1);
    h=$(grep -o "weights_sha256.: *.[0-9a-f]*" $M/manifest.json 2>/dev/null | grep -oE "[0-9a-f]{64}" | head -1);
    if [ -n "$w" ] && [ "$w" = "$h" ]; then echo "CHK PASS model $v weights.pkl sha256 $w = manifest weights_sha256";
    else echo "CHK FAIL model $v weights.pkl sha256 ${w:-none} vs manifest weights_sha256 ${h:-none}"; g=1; fi; done;
  for v in picard newton; do
    if [ -f $R/json/val_oof_$v.json ]; then echo "CHK PASS report json/val_oof_$v.json exists"; else echo "CHK FAIL report json/val_oof_$v.json missing"; g=1; fi; done;
  if [ $g -eq 0 ]; then
    echo "CANCEL all save checks passed; sending scancel $J"; scancel $J;
    n=0; while [ -n "$(squeue -h -j $J -o %T 2>/dev/null)" ] && [ $n -lt 40 ]; do sleep 15; n=$((n+1)); done;
    if [ -z "$(squeue -h -j $J -o %T 2>/dev/null)" ]; then echo "GONE after $n x 15 s"; else echo "NOTGONE after 10 min"; fi;
    c=$(grep -c "JOB 2 STAGE data_loop_picard" $R/log/g7port_job2_train.$J.log 2>/dev/null); echo "LOOPSTAGE_AFTER ${c:-nolog}";
    sacct -j $J -X -n -o JobID,JobName,State,ExitCode,End | sed "s/^/SACCT /";
  else echo "NOCANCEL a save check failed; scancel NOT sent"; fi;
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
    printf '%s\n' "$out" | grep -q '^NOCANCEL' && { say "== STOP: val_oof_newton.ok.json exists but a save check failed (see the CHK FAIL lines): marks incomplete, Job $JOBID NOT cancelled"; exit 8; }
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
