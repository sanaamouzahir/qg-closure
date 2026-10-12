#!/bin/bash
# Fetch lane DH entries (+ JOBS, smoke entries, log tails) from ORCD into the laptop results/ (one call via orcd_call.sh).
set -e
_D="$(cd "$(dirname "$0")" && pwd)"
E="$(cd "$_D/../.." && pwd)"
mkdir -p "$E/results" "$E/logs/DH"
bash "$_D/../../../E27_order4_recovery/code/orcd_call.sh" <<'R' | tr -d '\r' | sed -n '/^BEGIN64$/,/^END64$/p' | sed '1d;$d' | base64 -d | tar xzf - -C "$E"
cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme && echo BEGIN64 && tar czf - results/DH/entries results/DH/JOBS results/DH_smoke/entries logs/DH/progress_DH.log 2>/dev/null | base64 && echo END64
R
ls "$E/results/DH/entries" 2>/dev/null | wc -l
