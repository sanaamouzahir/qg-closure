# Task B (Sonnet helper B, mechanical): run the X4 scheme-lane checks and record the outputs

Repo root R = C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme (branch e1-land).
S = R\experiments\X4_hem_novelty\scheme. Do NOT edit any .py file (if a check crashes, record the traceback and go on;
do not fix code). Write only S\checks\* (the scripts' own outputs) and S\tasks\TASK_B_RESULT.md. No ORCD/ssh, no
launches, no commits, no deletions except S\checks\toy\dbg_* (delete those first). RAM: before each JAX run check free
RAM with `powershell -c "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB"` (GB); need >= 1.5 GB for
the toy suite, >= 2.0 GB for B6; if less, wait 2 minutes and re-check (up to 20 minutes), then skip and say so.
Run one check at a time (never two JAX runs at once).

Pythons: plain `python` (numpy/scipy, no JAX) for B1-B4. JAX runs (B5, B6): `/c/Users/mouza/u1venv/Scripts/python.exe`
with `export PYTHONPATH='C:\Users\mouza\u1reg\stock\src'` in the same shell command. If that python fails with an
Application Control / DLL error, retry in WSL: `wsl -e bash -lc "source ~/venvs/u1wsl/bin/activate && cd <path as
/mnt/c/...> && PYTHONPATH=<stock src as /mnt/c/...> python ..."` and record which interpreter worked.

All commands from S (cd there first). Capture stdout+stderr of each to the log file named.
- B1 `python code/x4s_checks.py > checks/x4s_checks.log 2>&1` (unit checks K1-K5; ~2 min).
- B2 `python code/x4s_deg3_checks.py > checks/deg3_checks.log 2>&1`
- B3 `python code/x4s_p9.py > checks/p9_proto.log 2>&1` (~5 min)
- B4 `python code/x4s_check_off.py > checks/off_static_x4s.log 2>&1` (static off identity, ~32 fresh processes)
- B5 toy suite on the full E31 stack (JAX CPU, ~40-60 min): `<jax python> -W ignore code/x4s_toy.py > checks/toy_x4s.log 2>&1`
- B6 runner switch-off identity, bitwise vs the previous runner's fingerprints (JAX CPU, TGVm_64 10x, ~10-20 min):
  from R\experiments\E36_exact_product_variant\code run `<jax python> -W ignore e36_lap.py idS
  ..\..\X4_hem_novelty\scheme\checks\idS_TGVm_64_x10_x4s.json > ..\..\X4_hem_novelty\scheme\checks\idS_x4s.log 2>&1`;
  then compare (python, read-only): the "fingerprints" list of that json against the "fingerprints" list of
  R\experiments\E35_robustness_cost_arms\results\checks\id\TGVm_64_x10_a.json -> bitwise equal? number of steps?
  Also compare against R\experiments\E36_exact_product_variant\results\checks\id\idS_TGVm_64_x10.json.
  Record any differing keys per step.

## Deliverable: S\tasks\TASK_B_RESULT.md
Per check: interpreter, exit code, wall, and the verdict lines copied verbatim:
B1 the K1/K3/K5 JSON lines, every "K2 ..." and "K4 ..." line; B2 "PASS" and D1-D5 values; B3 the "P9 roots" line and a
table (kappa, x_max, nu, outer vectors / tangent products per arm) from checks/p9_proto.json; B4 the count of
"pass": true / false and the final STATIC line; B5 the final TOY line, base_vs_base2 / base_vs_off_mod per case, and
per arm pass / laws / (p9: end_state_rel_diff_vs_base, outer vectors per step vs base, inner its, tangents)
(hpred: G0 per step vs base) from checks/toy_x4s.json; B6 bitwise yes/no, n steps, differing keys.
Plain short sentences. Then finish.
