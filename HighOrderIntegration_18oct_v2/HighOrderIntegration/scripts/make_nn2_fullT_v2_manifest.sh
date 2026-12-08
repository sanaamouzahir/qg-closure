#!/bin/bash
# scripts/make_nn2_fullT_v2_manifest.sh -- PACKAGING time (laptop, on the LF bundle tree that mirrors mseas; never on mseas):
# writes scripts/nn2_fullT_v2_manifest.sha256, the per-file sha256 that scripts/submit_nn2_fullT_v2.sh checks before anything runs.
#   bash scripts/make_nn2_fullT_v2_manifest.sh [BUNDLE_ROOT]      (default: the folder above this script)
# Lists every file the job imports, sources or reads as code: every .py of the HighOrderIntegration package (no __pycache__), the
# job script, this script, the full-T script, scripts/env.sh (mseas-resident, sourced by every stage), DEPLOYED_COMMIT.txt (read
# by env.sh and the full-T script), the two cells files, and every file of the two NN2 nets models/n2_v3, models/n2_v3_loop1
# (manifest.json + weights; the BUNDLE TREE must hold the mseas bytes of env.sh and the nets, fetched read-only: the laptop
# models/ folders are not the deployed nets). Refuses (exit 2) a missing file or a CRLF text file: the manifest hashes the bytes
# mseas will run.
set -e
B="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$B" || { echo "ERROR: no bundle root $B" >&2; exit 2; }
OUT=scripts/nn2_fullT_v2_manifest.sha256
CR=$'\r'
L="$( { find HighOrderIntegration -name '*.py' -not -path '*/__pycache__/*'
        printf '%s\n' scripts/submit_nn2_fullT_v2.sh scripts/make_nn2_fullT_v2_manifest.sh \
                      scripts/submit_Step1_NoML_Step2_NNcorrection_Step3_NNest_fullT.sh scripts/env.sh DEPLOYED_COMMIT.txt \
                      HighOrderIntegration/benchmark/trace_cells_20261023.json HighOrderIntegration/benchmark/fullT_cells_20261022.json
        find models/n2_v3 models/n2_v3_loop1 -type f -not -path '*/__pycache__/*'; } | LC_ALL=C sort -u )"
bad=""
while IFS= read -r f; do
  [ -f "$f" ] || { bad="$bad missing:$f"; continue; }
  case "$f" in *.pt|*.npz|*.npy) continue ;; esac
  grep -qU "$CR" "$f" && bad="$bad crlf:$f"
done <<< "$L"
[ -z "$bad" ] || { echo "ERROR: not packaged (convert to LF / add the file first):$bad" >&2; exit 2; }
# the PRODUCTION nets resident on mseas (sha256 read there 23 Oct). The laptop models/n2_v3* are SMOKE builds (both weights
# d306d8f0...): a manifest over them would make the job guard pass smoke nets. Any other bytes = exit 2.
PROD_NETS='095832d07e7d511da016fd25d008a349b31f6e5de7b43a590635ef52d86e829a  models/n2_v3/manifest.json
c91b1bbaa5edf7c9d086562c3edecd3db28a24a1be41690e3ac4a73a870e8a89  models/n2_v3/weights.pt
a01b5008914246cdef379ec253d8fefcfa51850487ac5bc03d3b277ce0a4e05c  models/n2_v3_loop1/manifest.json
4d4b8858b6900bb1a4ec62b1ba86a9c22c1b7faeffce93aadd30c04c589ecff2  models/n2_v3_loop1/weights.pt'
SMOKE=d306d8f0fc0efe4d0ec84592865d77dfc956ce9e6bc24375ad040c294f685757
for f in models/n2_v3/manifest.json models/n2_v3/weights.pt models/n2_v3_loop1/manifest.json models/n2_v3_loop1/weights.pt; do
  h="$(sha256sum "$f" | cut -c1-64)"
  [ "$h" != "$SMOKE" ] || { echo "ERROR: $f is the SMOKE net ($SMOKE): put the mseas production bytes in the bundle tree" >&2; exit 2; }
  printf '%s\n' "$PROD_NETS" | grep -qxF "$h  $f" || { echo "ERROR: $f sha256 $h is not the production net's" >&2; exit 2; }
done
[ "$(printf '%s\n' "$L" | grep -c '^models/')" = 4 ] || { echo "ERROR: models/n2_v3* must hold exactly manifest.json + weights.pt each" >&2; exit 2; }
printf '%s\n' "$L" | while IFS= read -r f; do sha256sum "$f"; done | sed 's/ \*/  /' > "$OUT.tmp"
grep -qU "$CR" "$OUT.tmp" && { echo "ERROR: the manifest itself has CR bytes" >&2; rm -f "$OUT.tmp"; exit 2; }
mv "$OUT.tmp" "$OUT"
echo "manifest: $(grep -c . "$OUT") files -> $B/$OUT (sha256 $(sha256sum "$OUT" | cut -c1-64))"
