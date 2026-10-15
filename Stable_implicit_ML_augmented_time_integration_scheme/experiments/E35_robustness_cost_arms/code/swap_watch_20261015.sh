#!/bin/bash
# One-shot swap watcher (2026-10-15 16:50, Opus lane; LOG [INCIDENT] 16:50).  Runs detached in WSL.  Never kills anything.
# Branch E35: when the running e35_queue_wsl_v2.sh has exited (STOP_E35 placed; it exits only between items), move STOP_E35
#   aside (STOP_E35.used_v3swap) and launch e35_queue_wsl_v3.sh (pause-not-kill low-RAM rule).
# Branch LO1: when the v1 lo1_queue_wsl.sh has exited (STOP_LO1 placed), move STOP_LO1 aside (STOP_LO1.used_v2swap) and launch
#   lo1_queue_wsl_v2.sh.  Each branch gives up after 8 h (logs GIVEUP, launches nothing).
X=/mnt/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments
E=$X/E35_robustness_cost_arms; O=$X/LO1_AM2_origin
running() { pgrep -f "$1" >/dev/null 2>&1; }
branch() {  # $1 name  $2 old-runner pattern  $3 stop file  $4 used name  $5 launch dir  $6 launch cmd  $7 log
  local end=$(( $(date +%s) + 28800 ))
  while running "$2"; do
    [ "$(date +%s)" -ge "$end" ] && { echo "$(date +%FT%T) $1 GIVEUP: $2 still running after 8 h, nothing launched"; return; }
    sleep 30
  done
  [ -e "$3" ] && mv "$3" "$4"
  cd "$5" && setsid nohup nice -n 10 bash $6 >> "$7" 2>&1 < /dev/null &
  sleep 3
  echo "$(date +%FT%T) $1 SWAPPED: $2 gone, $3 -> $(basename "$4"), launched '$6' in $5: $(pgrep -af "$6" | grep -v pgrep | tr '\n' ' ')"
}
branch E35 "bash e35_queue_wsl_v2.sh" $E/code/STOP_E35 $E/code/STOP_E35.used_v3swap $E/code e35_queue_wsl_v3.sh $E/logs/queue.out &
branch LO1 "bash code/lo1_queue_wsl.sh" $O/code/STOP_LO1 $O/code/STOP_LO1.used_v2swap $O code/lo1_queue_wsl_v2.sh $O/logs/queue.log &
wait
