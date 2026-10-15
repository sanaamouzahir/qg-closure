#!/bin/bash
# Submit the gm3_fix job (one ORCD_LANE=VID call, separate from the deploy).
L="$(cd "$(dirname "$0")" && pwd)"
O="$L/../../E27_order4_recovery/code/orcd_call.sh"
printf 'cd ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/group_meeting_plots_v3 && sbatch code/gm3_fix.slurm\n' | ORCD_LANE=VID bash "$O"
