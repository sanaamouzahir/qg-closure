#!/bin/bash
# One ORCD_LANE=VID call: sacct state + log tails to stderr marker, then tar+base64 of the gm3fix outputs to stdout.
L="$(cd "$(dirname "$0")" && pwd)"; O="$L/../../E27_order4_recovery/code/orcd_call.sh"; G="$L/.."
OUT="$G/check/fetch.b64"; mkdir -p "$G/check"
cat <<'R' | ORCD_LANE=VID bash "$O" > "$OUT"
cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/group_meeting_plots_v3
echo "@@STATE"; sacct -j 25949081 -X -n -o JobID,State,Elapsed,ExitCode
echo "@@LOGS"; tail -n 6 logs/gm3fix_tg_25949081.log; echo ----; grep -h "khfix y\*(0)\|khfix limit\|tgfix limit\|Error\|Traceback" logs/gm3fix_*_25949081.log; tail -n 3 logs/gm3fix_kh_25949081.log
echo "@@TAR"
tar czf - taylor_green/taylor_green_Q_vorticity_pct.mp4 taylor_green/taylor_green_Q_vorticity_pct_caption.txt taylor_green/data/taylor_green_Q_vorticity_pct* kelvin_helmholtz/kelvin_helmholtz_slices_tracking.mp4 kelvin_helmholtz/kelvin_helmholtz_slices_tracking_caption.txt kelvin_helmholtz/data/kelvin_helmholtz_slices_tracking* 2>&1 | base64
R
echo rc=$?
