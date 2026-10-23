#!/bin/bash
# scripts/make_nn2_fullT_v2_manifest.sh -- PACKAGING time (laptop, on the LF bundle tree that goes into the zip; never on mseas):
# writes scripts/nn2_fullT_v2_manifest.sha256, the per-file sha256 that scripts/submit_nn2_fullT_v2.sh checks before anything runs.
#   bash scripts/make_nn2_fullT_v2_manifest.sh [BUNDLE_ROOT]      (default: the folder above this script)
# Lists: every .py of the HighOrderIntegration package (no __pycache__), the job script, the full-T script, the two cells files,
# the two NN2 nets (manifest.json + every file of models/n2_v3, models/n2_v3_loop1). Refuses (exit 2) a CRLF file: the
# manifest must hash the bytes mseas will run.
set -e
B="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$B" || { echo "ERROR: no bundle root $B" >&2; exit 2; }
OUT=scripts/nn2_fullT_v2_manifest.sha256
CR=$'\r'
L="$( { find HighOrderIntegration -name '*.py' -not -path '*/__pycache__/*'
        printf '%s\n' scripts/submit_nn2_fullT_v2.sh scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_fullT.sh \
                      HighOrderIntegration/benchmark/trace_cells_20261023.json HighOrderIntegration/benchmark/fullT_cells_20261022.json
        find models/n2_v3 models/n2_v3_loop1 -type f -not -path '*/__pycache__/*'; } | LC_ALL=C sort -u )"
bad=""
while IFS= read -r f; do
  [ -f "$f" ] || { bad="$bad missing:$f"; continue; }
  case "$f" in *.pt|*.npz|*.npy) continue ;; esac
  grep -qU "$CR" "$f" && bad="$bad crlf:$f"
done <<< "$L"
[ -z "$bad" ] || { echo "ERROR: not packaged (convert to LF / add the file first):$bad" >&2; exit 2; }
printf '%s\n' "$L" | while IFS= read -r f; do sha256sum "$f"; done | sed 's/ \*/  /' > "$OUT.tmp"
mv "$OUT.tmp" "$OUT"
echo "manifest: $(grep -c . "$OUT") files -> $B/$OUT (sha256 $(sha256sum "$OUT" | cut -c1-64))"
