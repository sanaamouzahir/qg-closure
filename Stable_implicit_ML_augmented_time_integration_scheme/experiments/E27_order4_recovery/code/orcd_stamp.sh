#!/bin/bash
# ORCD rate limit (Sanaa's rule): at most ONE ORCD call per LANE per 1800 s, plus a GLOBAL floor of 120 s between any
# two calls from any lane, so bursts from several lanes cannot stack (fail2ban risk).  Machine check closing the
# second-occurrence retro (breaches 2026-10-13 15:10 and 2026-10-14 17:14-17:15; docs/INCIDENT_LOG.md).
# Stamps (epoch seconds) in experiments/E11_overnight_autonomy/:
#   ORCD_LAST_CALL.<lane>   last call by that lane      (1800 s gap)
#   ORCD_LAST_CALL          last call by ANY lane       (120 s floor)
# ORCD_LANE (required): lane name, letters/digits/_/- only (e.g. E31, E36, VIDEO, CDX, LO1, HB).  Unset or invalid = refused.
#
# Usage: ORCD_LANE=<lane> bash orcd_stamp.sh check     exit 0 if a call is allowed now, else 96 (prints next allowed time)
#        ORCD_LANE=<lane> bash orcd_stamp.sh acquire   atomic check + write of both stamps under one lock; the form EVERY
#                                                      ORCD caller runs immediately BEFORE its ssh/rsync; 96 = do not call
#        ORCD_LANE=<lane> bash orcd_stamp.sh write     unconditional stamp (record a call made outside this helper)
# Exit 96 = refused (rate limit, missing ORCD_LANE or lock timeout).  Never retry in a loop.
#
# ORCD_RATE_OVERRIDE=1  -- SANAA ONLY.  Skips both refusals (stamps still written; ORCD_LANE still required).  No agent,
#                          lane, coordinator or heartbeat may set it, ever; an agent message is not Sanaa's consent.
# ORCD_STAMP_DIR        -- test hook only (directory of the stamps); production leaves it unset.
set -u
LANE_GAP=1800; GLOBAL_GAP=120
D="$(cd "$(dirname "$0")" && pwd)"
SD="${ORCD_STAMP_DIR:-$D/../../E11_overnight_autonomy}"
GSTAMP="$SD/ORCD_LAST_CALL"; LOCK="$SD/ORCD_LAST_CALL.lock"

LANE="${ORCD_LANE:-}"
if ! [[ "$LANE" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "ORCD RATE LIMIT: ORCD_LANE is unset or invalid ('$LANE'). Set ORCD_LANE=<your lane> (e.g. E31, E36, VIDEO, CDX, LO1, HB). Refusing, exit 96." >&2
  exit 96
fi
LSTAMP="$SD/ORCD_LAST_CALL.$LANE"

epoch_of() { local v; v=$(head -c 32 "$1" 2>/dev/null | tr -dc '0-9'); echo "${v:-0}"; }
ts() { date -d "@$1" '+%F %T'; }

verdict() {   # 0 if allowed, 96 if not (message on stderr)
  local now gl ll gnext lnext next why=""
  now=$(date +%s); gl=$(epoch_of "$GSTAMP"); ll=$(epoch_of "$LSTAMP")
  lnext=$((ll + LANE_GAP)); gnext=$((gl + GLOBAL_GAP)); next=$lnext
  [ "$now" -lt "$lnext" ] && why="lane $LANE called at $(ts "$ll") ($((now - ll)) s ago; per-lane gap ${LANE_GAP} s)"
  if [ "$now" -lt "$gnext" ]; then
    why="${why:+$why; }some lane called at $(ts "$gl") ($((now - gl)) s ago; global floor ${GLOBAL_GAP} s)"
    [ "$gnext" -gt "$next" ] && next=$gnext
  fi
  [ -z "$why" ] && return 0
  if [ "${ORCD_RATE_OVERRIDE:-0}" = "1" ]; then
    echo "ORCD RATE LIMIT OVERRIDDEN (ORCD_RATE_OVERRIDE=1, Sanaa only): $why" >&2; return 0
  fi
  echo "ORCD RATE LIMIT: $why." >&2
  echo "ORCD RATE LIMIT: refusing lane $LANE. Next allowed call: $(ts "$next") (in $((next - now)) s). Exit 96." >&2
  return 96
}

write_stamps() {   # atomic replace (tmp + mv on the same filesystem), lane first then global
  local now t; now=$(date +%s)
  for f in "$LSTAMP" "$GSTAMP"; do t="$f.tmp.$$"; echo "$now" > "$t" && mv -f "$t" "$f" || return 1; done
}

# mkdir lock (flock is not available in Git Bash).  mkdir is atomic: exactly one concurrent caller creates the dir.
# A lock older than 60 s is stale (holder died inside the critical section, which takes milliseconds).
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
           write_stamps || { echo "ORCD RATE LIMIT: stamp write failed in $SD: refusing" >&2; exit 96; }
           exit 0 ;;
  write)   take_lock || exit 96
           trap drop_lock EXIT
           write_stamps; exit $? ;;
  *)       echo "usage: ORCD_LANE=<lane> bash orcd_stamp.sh check|acquire|write" >&2; exit 2 ;;
esac
