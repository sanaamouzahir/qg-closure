#!/bin/bash
# Fetch E30 entries (+JOBS, chain logs' tails) from ORCD into the laptop results/ (one ssh call, tar+base64 over stdout).
set -e
_D="$(cd "$(dirname "$0")" && pwd)"; for _m in "$_D/../../E27_order4_recovery/results/ORCD_DOWN" "$_D/../../E11_overnight_autonomy/ORCD_DOWN"; do [ -e "$_m" ] && { echo "ORCD_DOWN marker present ($_m): refusing" >&2; exit 97; }; done
E="$(cd "$_D/.." && pwd)"
mkdir -p "$E/results"
timeout 180 wsl ssh -o BatchMode=yes -o ConnectTimeout=15 orcdw "bash -s" <<'R' | tr -d '\r' | base64 -d | tar xzf - -C "$E/results"
cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E30_case_breadth/results && tar czf - OURS/entries GATE/e26_comparators/entries VAR/entries JOBS 2>/dev/null | base64
R
ls "$E/results/OURS/entries" "$E/results/GATE/e26_comparators/entries" "$E/results/VAR/entries" 2>/dev/null | grep -c json
