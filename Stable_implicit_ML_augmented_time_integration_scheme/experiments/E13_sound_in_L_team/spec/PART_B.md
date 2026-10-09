# PART_B: the stop rule (1D prototype, laptop) — evaluate and report; do not impose

Read `spec/COMMON.md` first. Folder tag: `B`.

## Background
Production rule S0 (`c4_step.S0Rule`, verbatim mirror of e8_step): stop when ‖G‖ ≤ max(1e-6‖G0‖, 10·floor). The floor is
registered at the first stall (‖G_k‖ ≥ 0.9‖G_{k−1}‖) as min of all ‖G‖ so far INCLUDING ‖G0‖. So if the first pass
fails to reduce G, any ‖G‖ up to 10‖G0‖ is accepted. Seen: 7.4 (1D), 5.5 (spot), 3.0 and 9.5 (GPU deciding runs).
Proposed fix (user-facing ruling pending): floor over passes only (exclude G0); accept on the floor only if
floor ≤ 1e-3‖G0‖; else FAIL the step.

## Rules to evaluate (each a drop-in replacement for S0Rule; same interface `update(g) -> (stop, kind)`)
- S0 production.
- S0-fix: the proposed fix above (state precisely what "fail" means in your runs: the march stops and records
  failure; separately, a variant that rejects and retries with Δt/2 restarted from the stored history is optional).
- S-tight: ‖G‖ ≤ 1e-6‖G0‖ only, no floor (fail at the pass cap).
- S-est: stop when ‖G‖ ≤ κ·‖e_est‖ with e_est the scheme's own local error estimate (S2: (7/1440)Δt⁵N⁽⁴⁾ from divided
  differences, `e8_formulas.eest2_vec`; step 1 uses the step-1 formula), κ fixed once (e.g. 0.1, justify), with a
  round-off floor from the FD slope (E11 Part 0.2 floor_S2).
- S-HW: the simplified-Newton criterion of Hairer & Wanner (Solving ODEs II, IV.8): θ_k = ‖δ_k‖/‖δ_{k−1}‖,
  stop when θ_k/(1−θ_k)·‖δ_k‖ ≤ κ·tol, fail when θ_k ≥ 1 or the predicted remaining error at the pass cap is too large;
  tol from the scheme's error estimate, not a fixed number. This is prior art; cite it as such.
- Any other you think is better (e.g. combine S-HW's divergence detection with S-est's tolerance).

## Cells and residual forms
- All 12 at-rest-blocker cells of `partF_run.py` (rest y = 0.35, 1, 2, 3.5, 7, 18; counter-flow Mach 0.3 y = 1, 2,
  3.5; entropy spot convective CFL 0.5, 1, 2), plus the smooth order problems of `partG_order.py` at M = 1, 2, 4, 8.
- Residual forms: full, frozen at u_n, linearised about u^P (base classes; relaxed weights; floored norm and production
  norm as two separate comparisons).
- Production caps/tolerances otherwise (tau_in 1e-3, 10 passes, 100 inner). Same settings in every arm of a comparison.

## Measurements per (cell, form, rule)
Steps completed of 20; steps accepted by each clause; failed steps; max and median accepted ‖G‖/‖G0‖; solver error =
|u_rule − u_tight| / one-step error (u_tight = same scheme solved to 1e-8 from the same history, where reachable);
scheme error vs RK3 reference; f evaluations and inner iterations per step; growth/decay ratio vs linear prediction.
Key question: does the fix turn silent bad acceptances into visible failures without failing good steps? Which
rule gives the best (accuracy, cost, failure) trade-off?

## Also
- U7 (digest Unreconciled): in `experiments/E9_sound_in_L/report/E9_partA2.md` and `results/partA_diag/` (tables +
  entries JSON; code `code/partA/e9aD_tables.py`), the strict "no cap on any pass" count exceeds the looser "met the
  1e-6 stop" count on some cells. Find out from the code and the JSON exactly what each count counts, recompute both
  from the entries, and resolve it (read-only on E9; recompute in code/B/).

## Deliverable
`report/parts/PART_B.md` with full tables per cell and a recommendation for the ruling (report, do not impose).
