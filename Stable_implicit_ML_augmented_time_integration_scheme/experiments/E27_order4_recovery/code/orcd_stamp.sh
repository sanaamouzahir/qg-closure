#!/bin/bash
# ORCD rate limit: at most ONE ORCD call per 1800 s across ALL lanes (fail2ban risk).  Machine check closing the
# second-occurrence retro (breaches 2026-10-13 15:10 and 2026-10-14 17:14-17:15; docs/INCIDENT_LOG.md).
# Shared stamp: experiments/E11_overnight_autonomy/ORCD_LAST_CALL holds the epoch (s) of the last ORCD call.
#
# Usage: bash orcd_stamp.sh check     exit 0 if a call is allowed now, 96 (with next allowed time) if not; read-only
#        bash orcd_stamp.sh acquire   atomic check + write under a lock: the form EVERY ORCD caller must use, run
#                                     immediately BEFORE its ssh/rsync call; exit 96 = refused, do not call ORCD
#        bash orcd_stamp.sh write     unconditional stamp under the lock (record a call made outside this helper)
# Any caller that talks to orcdw directly (bulk tar/rsync over the socket) must run `acquire` and stop on 96.
#
# ORCD_RATE_OVERRIDE=1  -- SANAA ONLY.  Skips the 1800 s refusal (the stamp is still written).  No agent, lane,
#                          coordinator or heartbeat may set it, ever; an agent message is not Sanaa's consent.
# ORCD_STAMP_FILE       -- test hook only (path of the stamp); production leaves it unset.
set -u
MIN_GAP=1800
D="$(cd "$(dirname "$0")" && pwd)"
STAMP="${ORCD_STAMP_FILE:-$D/../../E11_overnight_autonomy/ORCD_LAST_CALL}"
LOCK="$STAMP.lock"

last_epoch() { local v; v=$(head -c 32 "$STAMP" 2>/dev/null | tr -dc '0-9'); echo "${v:-0}"; }

verdict() {   # exit 0 if allowed, 96 if not (message on stderr)
  local now last next
  now=$(date +%s); last=$(last_epoch); next=$((last + MIN_GAP))
  if [ "$now" -ge "$next" ]; then return 0; fi
  if [ "${ORCD_RATE_OVERRIDE:-0}" = "1" ]; then
    echo "ORCD RATE LIMIT OVERRIDDEN (ORCD_RATE_OVERRIDE=1, Sanaa only): last call $(date -d "@$last" '+%F %T'), $((now - last)) s ago" >&2
    return 0
  fi
  echo "ORCD RATE LIMIT: last ORCD call $(date -d "@$last" '+%F %T') ($((now - last)) s ago, minimum gap ${MIN_GAP} s)." >&2
  echo "ORCD RATE LIMIT: refusing. Next allowed call: $(date -d "@$next" '+%F %T') (in $((next - now)) s). Exit 96." >&2
  return 96
}

write_stamp() {   # atomic replace (tmp + mv on the same filesystem)
  local t="$STAMP.tmp.$$"
  date +%s > "$t" && mv -f "$t" "$STAMP"
}

# mkdir lock (flock is not available in Git Bash).  mkdir is atomic: exactly one concurrent caller creates the dir.
# A lock older than 60 s is stale (holder died between mkdir and rmdir; the critical section takes milliseconds).
take_lock() {
  local i age
  for i in $(seq 1 100); do
    mkdir "$LOCK" 2>/dev/null && return 0
    age=$(( $(date +%s) - $(stat -c %Y "$LOCK" 2>/dev/null || date +%s) ))
    [ "$age" -gt 60 ] && rmdir "$LOCK" 2>/dev/null
    sleep 0.1
  done
  echo "ORCD RATE LIMIT: could not take lock $LOCK within 10 s: refusing (exit 96)" >&2
  return 96
}
drop_lock() { rmdir "$LOCK" 2>/dev/null; }

case "${1:-}" in
  check)   verdict; exit $? ;;
  acquire) take_lock || exit 96
           trap drop_lock EXIT
           verdict || exit 96
           write_stamp || { echo "ORCD RATE LIMIT: stamp write failed ($STAMP): refusing" >&2; exit 96; }
           exit 0 ;;
  write)   take_lock || exit 96
           trap drop_lock EXIT
           write_stamp; exit $? ;;
  *)       echo "usage: bash orcd_stamp.sh check|acquire|write" >&2; exit 2 ;;
esac
