#!/usr/bin/env bash
# PART_C: append ONE line to results/C/queue.txt safely (machine check for the 2026-10-08 CRLF incident).
# queue3.sh matches done lines with grep -xF, and Git-Bash grep strips CR from file lines but not from the pattern,
# so a CRLF queue.txt makes every line look "not done" and the runner loops on line 1 forever.
# Usage: bash code/C/qappend.sh "<tag> <script.py> <args...>"
set -eu
E13="$(cd "$(dirname "$0")/../.." && pwd)"; Q="$E13/results/C/queue.txt"
[ -n "${1:-}" ] || { echo "qappend: empty line refused" >&2; exit 2; }
if od -An -c "$Q" | grep -q '\r'; then echo "qappend: queue.txt contains CR -- refusing (fix line endings first)" >&2; exit 2; fi
case "$1" in *$'\r'*) echo "qappend: line contains CR" >&2; exit 2;; esac
[ -n "$(tail -c1 "$Q")" ] && printf '\n' >> "$Q"
printf '%s\n' "$1" >> "$Q"
echo "appended as line $(wc -l < "$Q"): $1"
