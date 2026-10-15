#!/bin/bash
# Append-only, idempotent queue append (X3 lane 2026-10-15).  Usage (on ORCD, from E31_lock_scheme/):
#   bash code/DH/x3_append_ids.sh <source id list> <target queue file>
# Every non-comment id of the source that is NOT already a line of the target is appended (exact whole-line match);
# ids already present are skipped and listed; the target is never truncated, rewritten or reordered (>> only).
# The target is created empty if absent.  Prints the target's sha256 before and after.
set -eu
src=$1; dst=$2
[ -f "$src" ] || { echo "no source $src" >&2; exit 2; }
touch "$dst"
echo "before: $(sha256sum "$dst")"
[ -s "$dst" ] && [ -n "$(tail -c1 "$dst")" ] && printf '\n' >> "$dst"
n=0; s=0
while IFS= read -r line || [ -n "$line" ]; do
  id=$(printf '%s' "${line%%#*}" | tr -d '\r' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
  [ -z "$id" ] && continue
  if grep -Fxq -- "$id" "$dst"; then echo "skip (present): $id"; s=$((s+1)); else printf '%s\n' "$id" >> "$dst"; echo "appended: $id"; n=$((n+1)); fi
done < "$src"
echo "appended $n, skipped $s"
echo "after:  $(sha256sum "$dst")"
