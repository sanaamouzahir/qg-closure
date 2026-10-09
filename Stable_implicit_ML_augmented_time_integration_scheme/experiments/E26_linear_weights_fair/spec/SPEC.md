# E26 — fair comparison on the linear-weight right-hand side

Written 2026-10-09 ~15:00 EDT by the E26 background agent from Sanaa's brief of 2026-10-09 (rulings 1–3 of the same day)
and the coordinator's E17 audit (items 1–5).

## Purpose
Our scheme vs RK3 vs the corrected split, ALL on the same right-hand side f, built with LINEAR reconstruction weights:
order, error, cost (raw f calls and measured wall seconds), largest step.

## The only change in f
WENO5 nonlinear weights → the linear (ideal) weights ω_k = d_k = (1/10, 6/10, 3/10) (UPWIND5 = JAX-Fluids WENO5Base with
weights = d; E17's code path, `e17_gpu.make_upwind5` / `make_linstate`, imported read-only). HLLC, positivity limiters
(ON, lane setting; asserted in every context), viscous / heat terms, heater: untouched. Blasts: not part of E26.
- Identity check vs E17 (smoke and the Taylor–Green 128³ reference re-use check): 40 RK3 steps at h/4 from t0 with E26's f
  must reproduce E17's stored h4_000010 (bitwise or ≤ 1e-12 per field).
- Declared code difference vs E17: the continuity check of LinState (f_lin ≠ stored WENO-Z f by > 1e-8) is recorded, not
  asserted, on the hot bump only (quiescent start: the two f may agree there). The f path itself is E17's.
- h_RK3 (CFL 0.5 on min(acoustic, viscous, heat) of the stored start state) does not depend on the reconstruction: the
  stored h_RK3 is used and asserted. Hot bump: Δt_cond = 0.9·2.51/|λ_max| is re-measured (Arnoldi-40, seed 7001) on the
  linear-weight f and on the WENO-Z f; the stored 3.2304790e-8 is kept when the two λ agree to 1e-3 (recorded).

## Methods (every one on the same f; the tables assert the same reconstruction flag on every row)
- Scheme (frozen as in the code; E15 arm c + E25 guard, amended): step equation with option-B weights, x = ΔtL, L = exact
  heat Jacobian incl. κ′ at u_n; FD slope ε = 1e-7(1+‖u‖)/‖f‖; exact-L SBDF2 predictor start (τ_P 1e-3); 6c
  preconditioner; GCRO(10): heaters & hot bump items 1+3+5 (item 2 OFF), τ_in 3e-2; Taylor–Green item 1, τ_in 3e-3; chord
  frozen at u_n; stop = E1 + guard ‖G_k‖ ≤ 1e-3‖G0‖ (ALONE, ruling 2) + ruled fail-safe (1e-6; 10·floor only if floor ≤
  1e-3‖G0‖ else the step fails; pass cap 10 = failure; inner cap 100); a failed step ends the march.
- RK3 at h_RK3 (M = 1) over each window, counted f, errors at every reference checkpoint.
- Corrected split: Strang, conduction Δt/2 (SDIRK2, κ and the Jacobi diagonal re-evaluated at every stage, ≤ 3 fixed-point
  updates to 1e-10, CG 1e-10) – RK3 on f − f_heat (acoustic CFL 0.9 substeps) – conduction Δt/2 (E19 arm ii / E23 code).
  Same ladder as the scheme (cells above its acoustic max are recorded not_run) + its own largest stable step.
- Reference: RK3 at h_RK3/4 over each window, own files (Taylor–Green 128³: E17's certified linear-weight files, re-used
  after the identity check). Reference error estimate e_RK3(h)/63.

## Cases and ladders (M × h_RK3)
| case | t0 | h_RK3 | window | ladder | answer checks |
|---|---|---|---|---|---|
| weak heater 128³ | 0.60000039 (E15/E25) | 2.3097e-5 | 2700 h | 10 20 50 90 100 300 400 | 20, 90 |
| strong heater 128³ | 1.10000201 (E15/E25) | 2.8021e-6 | 9000 h | 10 20 50 90 450 1000 | 90, 450 |
| Taylor–Green 128³ | 1.20002502 (E17) | 1.0200e-4 | 400 h | 2 5 10 20 40 80 120 150 | 10, 40 |
| Taylor–Green 64³ | 1.20000250 | 4.0802e-4 | 200 h (declared: twice the 128³ physical window so the 40 h cell has 4 scheme steps) | 1 2 4 10 20 40 | 4, 20 |
| hot bump 64³ | 0 | Δt_cond 3.2305e-8 | 31 M (1 RK3 start + 30 steps) | 50 100 200 500 1000 3000 Δt_cond | 50, 200 |
- End time of a cell: T_M = ⌊K/M⌋M (weak heater 400 → 2400 h; Taylor–Green 128³ 120 → 360 h, 150 → 300 h).
- Cells with one scheme step (Taylor–Green 128³ at 150 h) are flagged and excluded from order fits and curves; cells with
  < 3 steps are flagged.

## Diagnostic arm (coordinator item 2; NOT a scheme change), Taylor–Green 128³ at 2, 5, 10, 20 h — one change each
(a) tight solve: accept only at ‖G‖ ≤ 1e-10‖G0‖ (no E1, no floor clause), τ_in 1e-8, pass cap 30; (b) every FD ε ×10 and
×0.1; (c) RK3 start interval at h/4; (d) errors at common end times (100, 200, 400 h; all four M divide them). Slopes per arm.

## Read-outs (report section per case)
Order (adjacent-pair log-log slopes at the latest common checkpoint, median over the asymptotic range); largest guarded
step; cost at target error vs RK3 and vs the split (equal-error cost ratio, equal-cost error ratio, log-log interpolation
on the curves at T = K, raw f and wall); answer checks (E15 Run D lockstep: pass when ‖u − u_tight‖ ≤ 0.1 × the one-step
error; 10 steps); per cell: error (per-field RMS/max|u_ref| then RMS over 5 fields), raw f, exact-L / frozen-L applications,
wall s, passes / inner its, clauses, max ‖G‖/‖G0‖ accepted, guard refusals. f-equivalents only as an extra column with
the weights re-measured in every job (E17 measured the exact-L weight at 0.063, not 0.055).

## Execution
One fresh process per entry; smoke group first (identity check vs E17 + one step of each case + one RK3 step + one split
substep), then four detached Slurm chains (T, W, H, B; nice 400, behind E23/E25; afterok on the smoke;
self-resubmitting, cap 6) and a CPU end job (tables + STATUS.md + FINAL_DONE). Results on /orcd/pool/005/sanaamz/E26.

## Amendment — Sanaa ruling 2026-10-09 (afternoon): order-4 recovery first
- ALL production cells of OUR scheme (ladder cells and answer checks, every case) are PAUSED: removed from the entry
  lists (`SCHEME_PAUSED = True` in code/e26_gpu.py). Nothing was written before the pause; anything that ever is gets
  labelled "paused, pre-order-fix" in the tables. No data deleted.
- KEPT: RK3 at h_RK3, the corrected split (ladder + own max), the RK3 h/4 references, the hot-bump Δt_cond setup, on all
  five linear-weight cases — comparator curves for reuse after the order fix.
- KEPT and moved to the front of group T (right after the reference check): the Taylor–Green 128³ order diagnostic at
  2/5/10/20 h, now with a 'base' variant (the scheme exactly as frozen, run inside the arm) + tight / eps10 / eps01 /
  start4, errors at the common end times 100/200/300/400 h. Output for experiments/E27_order4_recovery:
  results/order_diag/order_diag.md + order_diag.json (+ DONE when all 20 cells are recorded), rebuilt by every group-T job.
- Smoke: the one scheme step per case is recorded but gates the smoke only on Taylor–Green 128³ (the diagnostic runs the
  scheme there); the identity check, the RK3 step and the split substep gate every case.
