#!/bin/bash
# Fetch results/O1/entries (json only) from ORCD into the laptop results/O1/entries (one ssh call, tar+base64 over stdout).
set -e
_D="$(cd "$(dirname "$0")" && pwd)"; for _m in "$_D/../results/ORCD_DOWN" "$_D/../../E11_overnight_autonomy/ORCD_DOWN"; do [ -e "$_m" ] && { echo "ORCD_DOWN marker present ($_m): refusing" >&2; exit 97; }; done
E="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$E/results/O1/entries"
timeout 120 wsl ssh -o BatchMode=yes -o ConnectTimeout=15 orcdw 'bash -s' <<'R' | tr -d '\r' | base64 -d | tar xzf - -C "$E/results/O1"
cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E27_order4_recovery/results/O1 && tar czf - entries JOBS SMOKE_* 2>/dev/null | base64
R
ls "$E/results/O1/entries" | wc -l
