# PART_A: the frozen-weight residual's order, and its remedies (1D prototype, laptop)

Read `spec/COMMON.md` first. Folder tag: `A`.

## Background (digest C3, C4, and E9 report partH "weight lag")
Freezing the WENO5-Z nonlinear weights at u_n inside the residual G makes G smooth (it removed the at-rest blocker:
8 of 9 in-limit 1D cells pass) and predictor-free (spread <= 1e-6 of the one-step error). But the frozen flux differs
from the true one by (w(u_n) - w(u_{n+1}))·(candidate differences) = O(Δt ∂w/∂t). So the local error has a term
O(Δt² ∂w/∂t) and the global error an O(Δt ∂w/∂t) term: FIRST ORDER as Δt -> 0 on a fixed grid. Seen already on the
entropy spot at M = 1 (1.27e-6 vs 4.3e-7 for the full residual).

## Remedies to implement and test (each as its own step class in code/A/, subclassing the base classes)
- R0 full residual (production WENO5-Z G) — reference where it converges.
- R1 frozen at u_n (`stepF.make_step_g('un')`) — the current recommendation.
- R2 frozen at u^P (nonlinear primal, `make_step_g('uP')`). Lag O(predictor error) — measure its predictor dependence.
- R3 re-capture: solve with R1 to the stop rule, then re-capture the weights at the converged iterate u*, recompute G
  with them and take ONE more chord pass (R3-1). Also R3-k: repeat capture+pass until the weights' change is below a
  threshold derived from the scheme's error estimate (fixed point of "weights of the answer").
- R4 frozen solve then true-G correction: after R1 converges, take 1, 2, ... chord passes on the TRUE residual (full
  WENO5-Z G, same frozen chord matrix), stopping when ‖G_true‖ meets the stop rule or after 2/3 passes (report both).
- R5 adaptive switch: after the R1 solve, estimate the lag l = ‖G_true(u*) − G_frozen(u*)‖ (costs 2 f) and compare it
  with the scheme's own local error estimate (the S2 estimate e_est2 = (7/1440)Δt⁵N⁽⁴⁾ from divided differences of
  stored N, Ṅ — formula in E11 FULL_REPORT Part 0.2 "Other stop arms", code `e8_formulas.eest2_vec`). Apply R3 or R4
  only when l exceeds a fixed fraction of the estimate (choose the fraction once, justify it, keep it fixed).
- Add your own if the analysis suggests one (e.g. extrapolated weights w(u_n) + (w(u_n) − w(u_{n−1})), which is
  O(Δt²) lag at no extra f cost — check this one, it may be the cheapest fix).

## Measurements
1. Order on smooth problems (tight solves, `gcommon.TIGHT` / `TightRule`, floored norm): extend `partG_order.py`
   (wave amplitude 1e-2, 32 cells/λ; entropy spot amplitude 0.2, Mach 0.3) DOWN in Δt so the lag can dominate:
   M = 1/8, 1/4, 1/2, 1, 2, 4, 8 at fixed T (choose T so M = 8 still has >= 8 steps; check the RK3 reference's own
   error is >= 10× below the smallest scheme error, else tighten the reference). Add a steeper spot (width 0.03 or
   0.02) where weights vary more. Global error, one-step error, observed slopes, per remedy.
2. Predictor dependence (as `partG_pred.py`: three predictors) per remedy, on the 5 cells there.
3. Answer change versus the full residual where R0 converges tightly, in units of the one-step error.
4. Production-setting 20-step marches (production caps and tolerances, floored norm, relaxed weights) on the 12
   at-rest-blocker cells of `partF_run.py` (rest y = 0.35, 1, 2, 3.5, 7, 18; counter-flow Mach 0.3 y = 1, 2, 3.5;
   spot convective CFL 0.5, 1, 2): pass/fail (definition as partF: 20 finite steps, no capped step, ratio within
   2% of the linear prediction), passes, inner iterations, f evaluations per step (count every f: residual, slope
   FD, chord FD, capture, correction), stop clause counts.
5. Cost table: f evaluations and inner iterations per step for each remedy relative to R1.

## Deliverable
`report/parts/PART_A.md`: per-test format, then a recommendation: which remedy restores high order as Δt -> 0, keeps
the blocker fixed at large Δt, stays predictor-free, and at what cost. Check coherence: one-step slope = global slope +
1 for each form; a remedy that claims O(Δt^p) lag must show it in the slope.
