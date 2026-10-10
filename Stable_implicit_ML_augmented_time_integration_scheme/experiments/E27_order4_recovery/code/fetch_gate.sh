#!/bin/bash
# Fetch results/GATE entries (+JOBS) from ORCD into the laptop results/GATE (one ssh call, tar+base64 over stdout).
set -e
_D="$(cd "$(dirname "$0")" && pwd)"; for _m in "$_D/../results/ORCD_DOWN" "$_D/../../E11_overnight_autonomy/ORCD_DOWN"; do [ -e "$_m" ] && { echo "ORCD_DOWN marker present ($_m): refusing" >&2; exit 97; }; done
E="$(cd "$(dirname "$0")/.." && pwd)"
D=${1:-GATE}
mkdir -p "$E/results/$D"
timeout 180 wsl ssh -o BatchMode=yes -o ConnectTimeout=15 orcdw "bash -s" <<R | tr -d '\r' | base64 -d | tar xzf - -C "$E/results/$D"
cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E27_order4_recovery/results/$D && tar czf - entries JOBS 2>/dev/null | base64
R
ls "$E/results/$D/entries" | wc -l
