#!/bin/bash
# orcd_note_relay.sh -- RUNS ON MSEAS (cron, 10 min). Sanaa standing order
# 2026-07-31: "an email whenever anything is done running or whenever
# something goes wrong" -- ORCD has no mail relay, mseas does. This bridges:
#   (a) every NEW ladder note on ORCD (block fired / plateau / suite /
#       budgets / penalty-hold / gpres verdicts) -> one pending_mail each;
#   (b) slurm jobs that ended in the last window with a bad state
#       (FAILED/TIMEOUT/OUT_OF_MEMORY/CANCELLED/NODE_FAIL) -> alert mail;
#   (c) COMPLETED trainer/tool jobs -> completion mail (name + elapsed).
# Rides the persistent ControlMaster socket ~/.ssh/cm-orcd; if the socket is
# down it mails ONCE about that too (marker-guarded) -- silence must never
# look like health.
set -u
QG_ROOT=/gdata/projects/ml_scope/Closure_modeling
PEND=$QG_ROOT/QG-closure/reporting/pending_mail
STATE=$HOME/.orcd_relay_state
SOCK=$HOME/.ssh/cm-orcd
ORCD="ssh -o ControlPath=$SOCK -o ConnectTimeout=20 sanaamz@orcd-login.mit.edu"
mkdir -p "$PEND" "$STATE/notes_seen"
LOCK=/tmp/orcd_note_relay.lock
exec 9>"$LOCK"; flock -n 9 || exit 0

mail_out() {  # subject body
    local f=$PEND/orcd_$(date +%s)_$$_$RANDOM.mail
    { echo "To: sanaamz@mit.edu"; echo "Subject: [QG][ORCD] $1"; echo
      echo "$2"; } > "$f"
}

# Socket-liveness gate BEFORE any network attempt: `ssh -O check` consults
# the local socket file/master only. If the master is dead, a plain $ORCD
# call would FALL BACK to a direct connection, fail at Duo, and count as an
# auth failure on ORCD's side -- repeated every 10 min that is exactly how
# mseas's IP got fail2ban'd on 2026-07-31. Never attempt direct.
if [ ! -S "$SOCK" ] || \
   ! ssh -O check -o ControlPath="$SOCK" sanaamz@orcd-login.mit.edu \
        >/dev/null 2>&1; then
    if [ ! -f "$STATE/socket_down_mailed" ]; then
        touch "$STATE/socket_down_mailed"
        mail_out "control socket DOWN -- ORCD unmonitored (jobs unaffected)" \
"The mseas->ORCD ssh control socket is gone. ORCD jobs + the ladder cron
run on ORCD itself and are UNAFFECTED; only monitoring/mail relay pauses.
The relay now goes dormant (no connection attempts -- avoids the fail2ban
that hit mseas's IP on 2026-07-31). To restore, from mseas run:
  ssh -o ControlMaster=auto -o ControlPath=~/.ssh/cm-orcd -o ControlPersist=yes sanaamz@orcd-login.mit.edu \"echo TUNNEL_UP\"
(password + Duo once; if the connection times out, the IP ban has not
expired yet -- wait ~1h and retry)"
    fi
    exit 0
fi
rm -f "$STATE/socket_down_mailed"

# ---- (a) ladder notes ---------------------------------------------------- #
NOTES=$($ORCD 'ls $HOME/qg-closure/ml_closure/runs_piff/.ladder_state/notes/ 2>/dev/null' 2>/dev/null)
for n in $NOTES; do
    [ -f "$STATE/notes_seen/$n" ] && continue
    BODY=$($ORCD "cat \$HOME/qg-closure/ml_closure/runs_piff/.ladder_state/notes/$n" 2>/dev/null)
    mail_out "ladder: $(echo "$BODY" | head -1)" \
"$BODY

(automatic relay of ORCD ladder note $n)"
    touch "$STATE/notes_seen/$n"
done

# ---- (b)+(c) slurm terminal states in the last window -------------------- #
# sacct over the last 20 min (2x cron period, dedup via seen-markers)
ROWS=$($ORCD 'sacct -u sanaamz -S $(date -d "-20 minutes" +%Y-%m-%dT%H:%M:%S) -o JobID,JobName%22,State%16,Elapsed -n -X 2>/dev/null' 2>/dev/null)
echo "$ROWS" | while read -r jid jname jstate jelapsed; do
    [ -z "${jid:-}" ] && continue
    case "$jstate" in RUNNING*|PENDING*) continue;; esac
    [ -f "$STATE/notes_seen/job_$jid" ] && continue
    touch "$STATE/notes_seen/job_$jid"
    case "$jstate" in
        COMPLETED*)
            mail_out "done: $jname ($jid, $jelapsed)" \
"ORCD slurm job $jname (id $jid) finished cleanly after $jelapsed.
Run dirs live under ~/qg-closure/ml_closure/runs_piff/ on ORCD; logs under
~/qg-closure/logs/." ;;
        *)
            mail_out "PROBLEM: $jname ($jid) ended $jstate" \
"ORCD slurm job $jname (id $jid) ended in state $jstate after $jelapsed.
Log: ~/qg-closure/logs/${jname}.${jid}.log on ORCD. A session should
diagnose before anything is refired." ;;
    esac
done
exit 0
