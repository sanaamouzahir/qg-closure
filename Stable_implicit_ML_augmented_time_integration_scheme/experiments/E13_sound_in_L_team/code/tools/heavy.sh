#!/usr/bin/env bash
# E13 laptop CPU semaphore: at most 2 heavy python processes at once across the whole team.
# Usage: bash heavy.sh <tag> <command ...>
# Slots are directories logs/slots/slot{0,1}; mkdir is atomic.  A slot held by a dead PID is reclaimed.
# Every acquisition/release is appended to logs/slots/slots.log.
set -u
E13="$(cd "$(dirname "$0")/../.." && pwd)"
SL="$E13/logs/slots"
mkdir -p "$SL"
tag="$1"; shift
got=""
while [ -z "$got" ]; do
  for s in 0 1; do
    d="$SL/slot$s"
    if mkdir "$d" 2>/dev/null; then
      echo "$$ $tag $(date +%FT%T)" > "$d/owner"; got="$d"; break
    else
      pid=$(cut -d' ' -f1 "$d/owner" 2>/dev/null || echo "")
      if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
        echo "$(date +%FT%T) reclaim $d from dead pid $pid" >> "$SL/slots.log"; rm -rf "$d"
      fi
    fi
  done
  [ -z "$got" ] && sleep 5
done
# memory guard: wait (holding the slot) until at least MINFREE_MB are free (default 500; JAX runs pass MINFREE_MB=1200)
need=${MINFREE_MB:-500}
while [ "$(awk '/MemFree/{print int($2/1024)}' /proc/meminfo)" -lt "$need" ]; do sleep 10; done
echo "$(date +%FT%T) acquire $(basename "$got") $tag pid $$" >> "$SL/slots.log"
trap 'rm -rf "$got"; echo "$(date +%FT%T) release $(basename "$got") $tag" >> "$SL/slots.log"' EXIT
"$@"
