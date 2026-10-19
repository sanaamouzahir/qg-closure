#!/bin/bash
# serial version of scripts/orcd_benchmark.sbatch: every (setting, scheme) pair of one group, one CSV per run.
# Same code path as the array job (benchmark/group.py: the doubling CAMPAIGN_LADDER Nt = 4 .. 2^15 to the floor + bisected dt_max, frozen run_one rules, resumable).
# usage: scripts/run_group.sh T1 "SANAA5-ML ARK3 ROS3P BDF4"            (one pair only: add its index as a 3rd argument)
set -euo pipefail
cd "$(dirname "$0")/.."
if [ $# -ge 3 ]; then python3 -m HighOrderIntegration.benchmark.group run "$1" "$2" "$3"
else python3 -m HighOrderIntegration.benchmark.group all "$1" "$2"; fi
