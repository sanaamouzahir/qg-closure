#!/usr/bin/env bash
# E13 laptop CPU semaphore (v3, FIFO): at most 2 heavy python processes at once across the whole team, one per part.
# Usage: bash heavy.sh <PART>_<tag> <command ...>        (JAX runs: MINFREE_MB=1200 bash heavy.sh ...)
# Slots: directories logs/slots/slot{0,1} (mkdir is atomic). Queue: logs/slots/queue/<epoch_ns>_<pid>_<tag> tickets.
# A waiter may take a free slot only if it holds the OLDEST live ticket among the ELIGIBLE waiters (eligible = its part
# holds no live slot).  Dead owners/tickets are reclaimed.  Every acquisition/release goes to logs/slots/slots.log.
# History: v1 two slots; v2 per-part cap (one part had held both slots); v3 FIFO (a part starved 22+ min because
# chained runs re-acquired within 1 s of a release while waiters polled every 5 s).
set -u
E13="$(cd "$(dirname "$0")/../.." && pwd)"
SL="$E13/logs/slots"; Q="$SL/queue"
mkdir -p "$SL" "$Q"
tag="$1"; shift
part="${tag%%_*}"
ticket="$Q/$(date +%s%N)_$$_$tag"
: > "$ticket"
alive() { [ -n "$1" ] && kill -0 "$1" 2>/dev/null; }
part_holds() {   # $1 = part; true if a live slot is owned by that part
  local s o p
  for s in 0 1; do
    o=$(cut -d' ' -f2 "$SL/slot$s/owner" 2>/dev/null || echo ""); p=$(cut -d' ' -f1 "$SL/slot$s/owner" 2>/dev/null || echo "")
    [ -n "$o" ] && [ "${o%%_*}" = "$1" ] && alive "$p" && return 0
  done
  return 1
}
got=""
trap 'rm -f "$ticket"' EXIT
while [ -z "$got" ]; do
  # reclaim dead slots
  for s in 0 1; do
    d="$SL/slot$s"
    if [ -d "$d" ]; then
      pid=$(cut -d' ' -f1 "$d/owner" 2>/dev/null || echo "")
      if [ -n "$pid" ] && ! alive "$pid"; then echo "$(date +%FT%T) reclaim $(basename "$d") from dead pid $pid" >> "$SL/slots.log"; rm -rf "$d"; fi
    fi
  done
  # oldest eligible live ticket
  first=""
  for t in $(ls "$Q" 2>/dev/null | sort); do
    tp=$(echo "$t" | cut -d_ -f2); tt=$(echo "$t" | cut -d_ -f3-)
    if ! alive "$tp"; then rm -f "$Q/$t"; continue; fi
    part_holds "${tt%%_*}" && continue
    first="$t"; break
  done
  if [ "$Q/$first" = "$ticket" ]; then
    for s in 0 1; do
      d="$SL/slot$s"
      if mkdir "$d" 2>/dev/null; then echo "$$ $tag $(date +%FT%T)" > "$d/owner"; got="$d"; break; fi
    done
  fi
  [ -z "$got" ] && sleep 2
done
rm -f "$ticket"
# memory guard: wait (holding the slot) until at least MINFREE_MB are free (default 500)
need=${MINFREE_MB:-500}
while [ "$(awk '/MemFree/{print int($2/1024)}' /proc/meminfo)" -lt "$need" ]; do sleep 10; done
echo "$(date +%FT%T) acquire $(basename "$got") $tag pid $$" >> "$SL/slots.log"
trap 'rm -rf "$got"; echo "$(date +%FT%T) release $(basename "$got") $tag" >> "$SL/slots.log"' EXIT
"$@"
