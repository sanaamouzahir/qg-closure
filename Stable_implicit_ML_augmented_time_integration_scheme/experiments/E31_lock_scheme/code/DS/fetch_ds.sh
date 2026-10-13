#!/bin/bash
# Fetch E31 lane DS entries (+JOBS, progress log tail) from ORCD into the laptop results/DS (one ssh call, tar+base64).
set -e
_D="$(cd "$(dirname "$0")" && pwd)"; for _m in "$_D/../../../E27_order4_recovery/results/ORCD_DOWN" "$_D/../../../E11_overnight_autonomy/ORCD_DOWN"; do [ -e "$_m" ] && { echo "ORCD_DOWN marker present ($_m): refusing" >&2; exit 97; }; done
E="$(cd "$_D/../.." && pwd)"
mkdir -p "$E/results/DS"
timeout 180 wsl ssh -o BatchMode=yes -o ConnectTimeout=15 orcdw "bash -s" <<'R' | tr -d '\r' | base64 -d | tar xzf - -C "$E/results/DS"
cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/results/DS && tar czf - entries JOBS 2>/dev/null | base64
R
ls "$E/results/DS/entries" 2>/dev/null | grep -c json
