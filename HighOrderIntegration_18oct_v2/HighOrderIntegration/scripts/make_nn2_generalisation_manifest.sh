#!/bin/bash
# scripts/make_nn2_generalisation_manifest.sh -- PACKAGING time (laptop, on the LF bundle tree of the zip; never on mseas): writes
# scripts/nn2_generalisation_manifest.sha256, the per-file sha256 that scripts/submit_nn2_generalisation_high_q.sh checks before
# anything runs. Lists every .py of the HighOrderIntegration package (no __pycache__), the job script, this script, the cells file
# and DEPLOYED_COMMIT.txt. The nets are NOT in this bundle (read only from the main bundle's models/; their sha256 go into the
# job's resume identity). Refuses (exit 2) a missing file or a CRLF text file.
#   bash scripts/make_nn2_generalisation_manifest.sh [BUNDLE_ROOT]      (default: the folder above this script)
set -e
B="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$B" || { echo "ERROR: no bundle root $B" >&2; exit 2; }
OUT=scripts/nn2_generalisation_manifest.sha256
CR=$'\r'
L="$( { find HighOrderIntegration -name '*.py' -not -path '*/__pycache__/*'
        printf '%s\n' scripts/submit_nn2_generalisation_high_q.sh scripts/make_nn2_generalisation_manifest.sh DEPLOYED_COMMIT.txt \
                      HighOrderIntegration/benchmark/generalisation_cells_20261023.json; } | LC_ALL=C sort -u )"
bad=""
while IFS= read -r f; do
  [ -f "$f" ] || { bad="$bad missing:$f"; continue; }
  grep -qU "$CR" "$f" && bad="$bad crlf:$f"
done <<< "$L"
[ -z "$bad" ] || { echo "ERROR: not packaged (convert to LF / add the file first):$bad" >&2; exit 2; }
printf '%s\n' "$L" | while IFS= read -r f; do sha256sum "$f"; done | sed 's/ \*/  /' > "$OUT.tmp"
grep -qU "$CR" "$OUT.tmp" && { echo "ERROR: the manifest itself has CR bytes" >&2; rm -f "$OUT.tmp"; exit 2; }
mv "$OUT.tmp" "$OUT"
echo "manifest: $(grep -c . "$OUT") files -> $B/$OUT (sha256 $(sha256sum "$OUT" | cut -c1-64))"
