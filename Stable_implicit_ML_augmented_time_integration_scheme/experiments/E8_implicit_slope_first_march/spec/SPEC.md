# E8 — first march of the implicit-slope scheme (user ruling 2026-10-06)

## Scheme (all CPU-checked: experiments/E7b_implicit_slope_no_top_rung, report section 7)
  E(x) u_{n+1} - dt (EW_{n+1})(x) N(u_{n+1}) - dt^2 (EW_d)(x) Ndot(u_{n+1})
      = P(x) u_n + dt (EW_n)(x) N_n + dt (EW_{n-1})(x) N_{n-1}
  x = dt L, L = exact heat Jacobian at u_n (heat JVP), E = (1 - gamma x)^5, gamma = 0.278053841136.
  N(u) = f(u) - L u ;  Ndot(u) = ( f(u + eps f(u)) - f(u) ) / eps - L f(u)   (slope at the unknown).
  NO top rung.
  Weights: today's bounded rational weights (experiments/E6b_stabilised_step/code/e6_weights*.{py,json}),
  EXCEPT EW_d = option B:
     -1/8 + 0.1154503173769493697489080323661636993179 x
          - 0.03292788357009423436074712189983234421709 x^2 + gamma^5 x^3,
     gamma^5 = 0.001662051569491930205732415938109226026
  (exact values in experiments/E7b_implicit_slope_no_top_rung/results/e7b_joint_weights.json, candidate B — import, do not retype).
  Gate check before any GPU run: the weight set satisfies the four joint moment conditions
  (report section 7) with residual orders [5,3,3,2]; W_d < 0 on x<0; x=0 values 29/48, 5/12, -1/48, -1/8.

## Predictor
  Exact-L heat-implicit SBDF2: ((3/2) I - dt L) u^P = 2u_n - u_{n-1}/2 + dt (2 Nbar_n - Nbar_{n-1}),
  Nbar = f - L u with the same exact L (the configuration that ran 10 finite steps in E7).
  tau_P = 1e-3 (loose: under this scheme u^P is only a starting point). Log its iterations and t_f cost.

## Chord iteration
  Residual G(u) = left side - right side, true f, both N(u) and Ndot(u) inside (2 f per pass).
  Chord matrix FROZEN AT u_n (not u^P):
    A v = E v - dt (EW_{n+1})(J_n v - L v) - dt^2 (EW_d)(J_n - L) J_n v,  f'' dropped,
    J_n v = (f(u_n + eps v) - f_n)/eps  (f_n reused), J_n(J_n v) a second FD product.
  FGMRES(10), tau_in 1e-2, <= 100 inner its, <= 10 outer passes, delta = Z y.
  Preconditioner: heat only, M_heat = (1 - gamma dt L_kappa)^5 (five energy-row Jacobi-CG solves, tau_CG 1e-3).

## Stopping rule — two arms (user has not ruled; run both)
  (S1) ||G|| <= 2e-2 ||G0||  (the rule already used in the previous queue).
  (S2) scheme's own error estimate, no extra f: the dropped term (7/1440) dt^5 N^(4), with N^(4) from the
       divided differences of the stored N_{n+1}, Ndot_{n+1}, N_n, N_{n-1}, N_{n-2} (state the formula);
       stop when ||G|| <= max(0.1 * e_est2, round-off floor estimate); always >= 1 pass, never delta = 0.
  Log both quantities in both arms.

## dt cap
  dt capped so the measured acoustic extreme |z_N| <= 3 (hard), <= 2 preferred. Heater cases are expected
  at 0.4-1.1 at 20x (measurement queued in E7 task C). If that measurement is not back, run the heater
  marches below anyway and record the cap check afterwards; DO NOT run Taylor-Green or the blast at 20x.

## Runs (priority order)
  0. Smoke: 64^3, 2 steps, both arms. Must be finite with converging chord passes.
  1. Weak-heater blast 128^3, 20x RK3 step, 50 steps, both arms — compare step by step with the E7 50-step
     baseline (today's scheme + exact-L predictor, same cell) and the E7 10-step exact-L run.
  2. Same cell at 30x, 50 steps, both arms.
  3. Strong-heater blast at its grid(s), 20x, 50 steps, arm S1.
  Per-step logging as in E7: step error vs RK3 reference (same norm), ||u^P - u_{n+1}||, absolute ||G0||,
  ||G|| per pass, passes, inner its, CG its, min rho/p/T + cells, first non-finite cell + stage,
  cost per step in t_f split into predictor / residual / inner (and vs 20 or 30 RK3 steps = 60/90 t_f).

## Rules
  Detached Slurm chain on ORCD (survives agent death), via WSL socket orcdw only, probe once, never retry.
  Never init JAX on the login node. Atomic LF deploy + sha check. No commits. Never delete data.
  PAUSE_J10 untouched. Plain-English report with formulas, no case IDs alone.
