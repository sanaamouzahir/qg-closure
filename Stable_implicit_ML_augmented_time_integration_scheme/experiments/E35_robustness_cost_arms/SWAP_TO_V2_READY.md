# Swap WSL runners to v2 (READY, 2026-10-15 ~16:05 EDT)

Why: coordinator decision. L-O1 may run beside an E35 item under a RAM reserve. Laptop wall time is not reported by either queue.
- `code/e35_queue_wsl_v2.sh`: `lo1_` removed from wslnamed (start gate and running-item stop). The low-RAM stop (< 768 MB) and the other named lanes are kept.
- `../LO1_AM2_origin/code/lo1_queue_wsl_v2.sh`: E35 items no longer count as "other procs". Start rule: free >= L-O1 need + max(0, E35 item's declared need - its RSS) + 1024 MB (reserve 0 when no E35 item runs).
- The v1 files are not edited in place, because the runners read them while they run.

## State at writing
- E35 runner v1 PID 3529 is running save_KHm64_x200 (python PID 3637, started 15:52:35). L-O1 runner v1 PID 3528 is waiting.
- `code/STOP_E35` is ALREADY placed. The E35 runner checks it only at the top of its loop, after the item ends, so the save is NOT interrupted. When the save ends, the runner writes END plus its done line and exits ("STOP file: queue stopped") without starting another item.

## Trigger
`grep -q '^save_KHm64_x200 rc=' experiments/E35_robustness_cost_arms/code/queue_E35.done`, AND logs/queue.out ends with "STOP file: queue stopped" after that END line, AND `wsl -e bash -lc 'pgrep -af queue_wsl'` shows no e35_queue_wsl.sh.

## Steps (from the repo root, Git Bash; prefix wsl calls with MSYS_NO_PATHCONV=1)
1. `touch experiments/LO1_AM2_origin/code/STOP_LO1`. Wait until LO1 logs/queue.log shows "STOP file: queue stopped" (at most 5 min; it never stops a running item) and pgrep shows no lo1_queue_wsl.sh.
2. `mv experiments/E35_robustness_cost_arms/code/STOP_E35 experiments/E35_robustness_cost_arms/code/STOP_E35.used_v2swap` and `mv experiments/LO1_AM2_origin/code/STOP_LO1 experiments/LO1_AM2_origin/code/STOP_LO1.used_v2swap`
3. Relaunch both from v2:
```
R=/mnt/c/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments
MSYS_NO_PATHCONV=1 wsl.exe -e bash -lc "cd $R/E35_robustness_cost_arms/code && setsid nohup nice -n 10 bash e35_queue_wsl_v2.sh >> ../logs/queue.out 2>&1 < /dev/null & disown; cd $R/LO1_AM2_origin && setsid nohup nice -n 10 bash code/lo1_queue_wsl_v2.sh >> logs/queue.log 2>&1 < /dev/null & disown; sleep 2; pgrep -af queue_wsl"
```
4. Check: both v2 runners are in pgrep. Within about 1 min E35 logs RUN <next item>, and L-O1 logs either RUN 3d_N16_base_k1 or WAIT with "E35 reserve N MB" (the free-RAM rule). Confirm the E35 item is not YIELDed when an L-O1 item starts.
5. Log in the E35 LOG and commit with no trailer.

If the save is YIELDed (low RAM) instead of ending: the runner loops to WAIT without passing the STOP check until its next 5-min poll, where it then exits. The trigger is the same apart from the done line; follow the same steps.
