# Shared brief: error-floor investigation (3 Nov 2026)

## Problem
The 3-D jobs on KH and TGV 64³ produce errors at T that are flat against Δt: 2e-8 to 1.1e-7, non-monotone.
The scheme is classically order 5 and the fallback pieces order 4, so from N = 80 to N = 25
(Δt × 3.2) the truncation error should grow about 335×. Something else sets the floor.
- Arm 4, TGV: N 80 1.05e-7 | 65 2.07e-8 | 50 4.37e-8 | 40 6.54e-8 | 33 1.08e-7 | 25 4.36e-8.
- Fallbacks at those rungs: 5 | 62 | 47 | 37 | 30 | 22.
- The older job 27728303 sat at about 1e-7 too.

## Jobs and data (ORCD, read-only)
- New job 27818706, finished: ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/halves_fd_relstop/run_hfr/
- Old job 27728303: ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/halves_fullT_vs_ark3/run_hfa/
- Stored rows are json under json/*/runs/<arm>/, plus reference/*.json.
- Extended references: /orcd/pool/005/sanaamz/S5_3d/halves_fullT_vs_ark3/work/reference.
- Arms: arm 1 = NN2 66884ca4 + halves (reused); arm 2 = plain Picard + halves (reused); arm 3 = 66884ca4 + all changes; arm 4 = net 14ac168d + all changes.

## Code (laptop, read-only)
- Repo: C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme
- Deployed commit 3160b723, branch halves-fd-relstop-20261103. Read files with `git -C <repo> show 3160b723:<path>`.
- Key files: integrators/scheme/rhem3.py, experiments/S5_3d/halves_fullT_vs_ark3/code/hfa.py, experiments/S5_3d/halves_fd_relstop/code/hfr.py.

## Rules (binding)
- ORCD only via `wsl -e ssh -o BatchMode=yes orcdw "<cmd>"`. If it fails, STOP and report. Never a fresh login, never mseas.
- Login node: only cat/ls/python one-liners reading json. No jax, no heavy compute. Bound every find with -maxdepth.
- Never edit the repo, never submit anything.
- Write ONLY your own output file, named in your task, in experiments/S5_3d/halves_fd_relstop/floor_checks/.
- Evidence with numbers and file:line. No speculation without evidence. Plain Unicode formulas, no LaTeX.
- A contradiction between your own numbers is a STOP: reconcile it first.
- Final reply: at most 15 lines, with the verdict for your candidate (CONFIRMED floor / RULED OUT / PARTIAL, with numbers).
