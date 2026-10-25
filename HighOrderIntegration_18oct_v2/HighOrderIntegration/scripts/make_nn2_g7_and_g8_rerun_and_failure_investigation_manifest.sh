#!/bin/bash
# scripts/make_nn2_g7_and_g8_rerun_and_failure_investigation_manifest.sh -- PACKAGING time (laptop, on the UNPACKED zip tree; never on mseas): writes
# scripts/nn2_g7_and_g8_rerun_and_failure_investigation_manifest.sha256, the per-file sha256 that scripts/submit_nn2_g7_and_g8_rerun_and_failure_investigation.sh checks before anything runs.
# Lists EVERY file of the unpacked bundle (no __pycache__) except the manifest itself, so manifest == zip contents by
# construction (incident 2026-10-23: a manifest built from another source listed a file the zip did not hold).
# Refuses (exit 2) a CRLF text file or a models/ folder (nets are never shipped in code zips).
#   bash scripts/make_nn2_g7_and_g8_rerun_and_failure_investigation_manifest.sh [BUNDLE_ROOT]      (default: the folder above this script)
set -e
B="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$B" || { echo "ERROR: no bundle root $B" >&2; exit 2; }
OUT=scripts/nn2_g7_and_g8_rerun_and_failure_investigation_manifest.sha256
CR=$'\r'
[ -d models ] && { echo "ERROR: $B/models exists: nets are never shipped in a code zip" >&2; exit 2; }
L="$(find . -type f -not -path '*/__pycache__/*' -not -path "./$OUT" -not -path "./$OUT.tmp" | sed 's#^\./##' | LC_ALL=C sort -u)"
bad=""
while IFS= read -r f; do
  case "$f" in *.py|*.sh|*.json|*.txt|*.csv|*.md) grep -qU "$CR" "$f" && bad="$bad crlf:$f" ;; esac
done <<< "$L"
[ -z "$bad" ] || { echo "ERROR: not packaged (convert to LF first):$bad" >&2; exit 2; }
printf '%s\n' "$L" | while IFS= read -r f; do sha256sum "$f"; done | sed 's/ \*/  /' > "$OUT.tmp"
grep -qU "$CR" "$OUT.tmp" && { echo "ERROR: the manifest itself has CR bytes" >&2; rm -f "$OUT.tmp"; exit 2; }
mv "$OUT.tmp" "$OUT"
echo "manifest: $(grep -c . "$OUT") files -> $B/$OUT (sha256 $(sha256sum "$OUT" | cut -c1-64))"
