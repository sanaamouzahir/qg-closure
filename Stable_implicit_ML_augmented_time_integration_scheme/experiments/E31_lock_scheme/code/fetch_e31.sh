#!/bin/bash
# Fetch E31 entries of one lane from ORCD (default R) into the laptop results/<lane>/ (one orcd_call, tar+base64).
#   bash fetch_e31.sh [lane] [extra relative paths under results/<lane>]
set -e
L="$(cd "$(dirname "$0")" && pwd)"; E="$(cd "$L/.." && pwd)"
LANE=${1:-R}; shift || true
mkdir -p "$E/results/$LANE"
X="$*"
bash "$L/../../E27_order4_recovery/code/orcd_call.sh" <<R | tr -d '\r' | base64 -d | tar xzf - -C "$E/results/$LANE"
cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/E31_lock_scheme/results/$LANE && tar czf - entries JOBS rescore $X 2>/dev/null | base64
R
ls "$E/results/$LANE/entries" | wc -l
