#!/bin/bash
# Fetch E29 GPU entries ORCD -> laptop results/GPU/entries (one orcd_call; tar+base64 on stdout; never retried).
set -e
L="$(cd "$(dirname "$0")" && pwd)"; X="$(cd "$L/../.." && pwd)"
D="$L/../results/GPU"; mkdir -p "$D"
out=$(bash "$X/E27_order4_recovery/code/orcd_call.sh" <<'REMOTE'
cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E29_acoustic_factor_3D/results/GPU && tar czf - entries 2>/dev/null | base64 -w0; echo
REMOTE
)
echo "$out" | tail -1 | base64 -d | tar xzf - -C "$D"
echo "fetched: $(ls "$D/entries" | wc -l) entries"
