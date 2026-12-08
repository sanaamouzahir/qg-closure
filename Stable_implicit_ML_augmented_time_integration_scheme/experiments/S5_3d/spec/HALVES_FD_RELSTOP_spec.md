# Full runs again: FD J·f + relative piece stop (halves) — spec

**Version 1 — 2026-11-03.** Supervisor, from Sanaa (3 Nov). Binding. PREPARE ONLY: build, test, review, deploy, dry run — then the supervisor gives Sanaa a bullet summary of every equation that changed; NOT submitted until she approves.

## 0. Base
Job 27728303 (hfa3d, commit d65444c6, spec HALVES_FULLT_VS_ARK3_spec.md v1.4): KH and TGV 64³, window 2 000·h_RK3, Δt ladders (N = 100, 80, 65, 50, 40, 33, 25, 20), references as extended there (reuse the stored extended references — do not recompute), halves fallback, g7 rules. Results: experiments/S5_3d/halves_fullT_vs_ark3/run_hfa/RESULTS_NOTE_hfa_20261103.md.

## 1. Arms
1. NN2 + halves, exactly as 27728303 (net 66884ca4 in the attempt and every half).
2. Plain Picard + halves, exactly as 27728303.
   - For 1 and 2: if the code path and options are byte-identical to 27728303, REUSE its stored rows instead of rerunning, with an identity check (rerun ONE rung per case and assert equal counts and error). Say which you did.
3. NEW arm: NN2 + halves with two changes (declared bundle, Sanaa's request):
   a. **J·f by finite difference**: J(u)v ≈ [f(u + ε v) − f(u)]/ε, f(u) reused (one extra f per J·f), ε = √(machine eps)·(1 + ‖u‖)/‖v‖ (state the exact formula you use and its accuracy). Applied everywhere J·f appears (passes, estimate, history, pieces) — or say where it cannot be.
   b. **Relative stop in the halves pieces**: replace min(1, q)·‖D_k‖ ≤ 1e-7·(1 + ‖u‖) by a θ-relative test like the full step, (q/(1 − q))·‖D_k‖ ≤ θ·e_piece with θ = 0.1 and q capped at 0.98, keeping an absolute floor (‖D_k‖ ≤ 1e-12·(1 + ‖u‖)). e_piece = a local error estimate for the piece; propose and justify ONE choice (options: the last available full-step estimate e_prev scaled by (h_piece/Δt)^5 for the order-4 one-step member; or the difference between the Δt/2-pair result and a single Δt result if available; or another cheap estimate) — state exactly what is used when e_prev is unavailable (after a fallback).
   - Which net: the current 66884ca4 by default; the retrained arm-A net (/orcd/pool/005/sanaamz/S5_3d/n2rt/models/n2rt_A_newdata/weights.pkl, sha 14ac168d6be7aff91846c895eb0cbf0223c36160b65604dadafc138cb11c3170) available by a switch — Sanaa decides at approval ("ARM A" in her message may mean that net). Build both as options.
   - Optional (cheap) ablation arms if GPU-h allow: (3a) FD only, (3b) relative stop only — report their cost; Sanaa decides.
4. ARK3: NOT rerun. Exact equal error for the new arm(s): use 27728303's stored ARK3 runs (116 runs, whole N); report the exact N*/N*−1 pair only if two stored ARK3 runs bracket the new arm's error; otherwise report "no stored ARK3 run brackets this error" plus the nearest stored runs (no interpolation).

## 2. Records / cost / report
Everything 27728303 recorded (q per pass incl. rejected attempts, fallbacks, halvings, pieces, passes, net calls + MACs, counts per op incl. the FD f calls separately from ordinary f, cost from counts × the same unit prices, error at T both norms and on the grid, CFL, status, provenance). Fix the two provenance defects of 27728303 (code_commit must be the real commit; record the TGV reference key explicitly). Per (case, Δt) tables for all arms side by side, NN2÷plain at same Δt with error ratio, matched-piece-list cost ratios, and vs ARK3 as in §1.4.

## 3. Rules
Opus coder; new worktree (wt_hfa2) off d65444c6, new branch halves-fd-relstop-20261103; never touch other worktrees/junctions; no destructive git; path-limited commits; no Claude lines; push ok, no force. Tests: switches off ⇒ byte-identical to d65444c6; FD J·f vs exact jvp on a toy (relative difference); relative-stop toy; fresh-process stages (x64 unset); ORCD-module overlay for every main-tree file that differs. Never loosen a check without listing it. One fresh-context Opus reviewer; fix; log. Sha-gated provenance as hfa. Every ssh uses -o BatchMode=yes. ONE Slurm job, --exclude=node3006, preemptable + requeue + resume. Deploy with sha stamp; dry run on the login node. Do NOT submit.

## 4. Hand-back (for Sanaa's approval)
A bullet list of EVERY equation/rule that changed vs 27728303, written as old → new with plain Unicode formulas; which arms reuse vs rerun; GPU-h estimate; exact sbatch line; test/review summary.
