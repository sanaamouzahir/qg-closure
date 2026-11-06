# smooth_positivity: decision log (5 Nov 2026)

Spec: experiments/S5_3d/spec/SMOOTH_POSITIVITY_HEATERS_spec.md v1. Plan + pass rules: PLAN.md (written before any run).
Branch smooth-positivity-20261105 (validation; off the order-loss tip 7401c4b4, so ol.py / ol3.py / fs.py are reused
unchanged); the heater chain will sit on a branch off the full job (smooth-flux-cmp-20261105) with spos.py byte-equal.

## D1. What fires and the hook
- Job 28030008 census: only the INTERPOLATION limiter fires on the heaters (10,608 / 3,936 faces, every state); the
  flux-limiter sum is 0 on all 289 states. Order-loss LOG D5: heater front width 1/128 < dx, p jumps x 1000, so the
  upwind-5 face values undershoot below zero at the fronts (limiters off: f = NaN at the first state).
- JAX-Fluids 0.2.1 on ORCD (JAXFLUIDS/src/jaxfluids, read through orcd_safe.sh): limiter_interpolation.py,
  positivity_handler.py, limiter_flux.py, high_order_godunov.py byte-equal (modulo CR) to the local copy
  C:/Users/mouza/u1reg/stock/src/jaxfluids; their ORCD sha256 are gated in spv.slurm (the hook is written against them).
- Hook = the instance method `PositivityLimiterInterpolation.limit_interpolation_xi` of the case's RC convective flux
  solver, replaced on the instance; jax.clear_caches() (as the smooth-flux patch). The package is never edited.

## D2. Design (PLAN section 2)
Per-face C∞ blend θ = S(s_ρ/σ) S(s_p/σ) toward the first-order (upwind cell) value, S built from exp(−1/x); σ = 0.5.
Exact production identity where both margins ≥ σ, and exactly the first-order value where a margin ≤ 0 (the blend is
θ w_hi + (1 − θ) w_lo: bit-exact at both ends; the first draft w_hi − (1 − θ)(w_hi − w_lo) was not exact at θ = 0,
caught by the toy test). Floor: face ≥ 0.412 × first-order value (σ 0.5), against 1e-10 in production. The flux limiter
is left as production and counted (it never fires here). Alternative (smooth Zhang–Shu min / max over the cell): not
chosen (two parameters, couples the faces of a cell, no exact identity).
Toy evidence (laptop, numpy, test_spos.py, 35 checks ALL OK): on a heater-like 1-D front the production f has a
third-difference ratio 11 (a jump) along a state-space line; the smooth f 1.77 → 1.25 (→ 1.02 at 16x finer) as the
spacing shrinks: smooth, but with large high derivatives at that front sharpness (pre-asymptotic at coarse spacings).
Hence the sensitivity arm σ = 1 (gentler θ) beside σ = 0.25 in the validation (evidence only).

## D3. Validation job (PLAN sections 4, 5, 7)
spv.py (aux / march / pos / ladder) + spv_report.py + spv.slurm; ol.h3 unchanged for the orders (job 28030008's
settings: c0 100, lead 24, window 48, Δt/h 2 4 8, RK3 0.5 1 2, floor 2e-11). Flux variants as the two full-job chains
(validation parameters at the run's start state: d = 0.1 mean c, α₀ = max wave speed, the order-loss rules).

## D4. Review, commit, deploy attempt (5 Nov late)
- Fresh-context review (closure-reviewer): no CRITICAL. MAJOR fixed: the report passed a ladder run that stopped
  before the window (now status ok and t_end = window required). MINOR fixed: aux line end built on the arm's flux;
  wave time-outs 25 / 35 / 15 min. Commits c01b3939 (code) + f3492d8b (22 sha gates), pushed without force.
- Deploy to s5_trees/f3492d8b FAILED before sending: scratchpad deploy_safe.sh called the wrapper from Git Bash without
  MSYS_NO_PATHCONV=1 (path translated, "No such file"). The next wrapper call returned ORCD_SOCKET_DOWN (exit 99):
  STOP. Nothing submitted. Next: fresh socket, deploy with MSYS_NO_PATHCONV=1, DRYRUN=1 bash spv.slurm, submit when
  fewer than 2 of our GPU jobs run.
