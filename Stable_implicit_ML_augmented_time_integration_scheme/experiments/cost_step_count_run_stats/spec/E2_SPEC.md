# Experiment E2 (E2_cost_inventory): cost inventory of the building blocks of implicit and IMEX steps on the JAX-Fluids residual

User spec, 2026-09-25, verbatim in substance. Everything is saved under experiments/cost_step_count_run_stats/ (ORCD mirror ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/cost_step_count_run_stats/). Coordinator decisions are in COORDINATOR_DECISIONS.md next to this file and override where they conflict.

Self-contained; runs unattended over several days. Run every measurement of Section 5 in order without stopping to report in between; deliver the Section 9 report at the end even if some entries failed.

## 1. Why
We will compare fourth-order time integrators on a 3D compressible Navier–Stokes case with nonlinear heat conduction kappa = kappa0 T^b. The case is not chosen yet. Every scheme pays per step for: evaluations of the residual f; JVPs of f or of single terms of f; Krylov solves with operators built from those JVPs; vector operations on full-size state vectors. Cost per unit simulated time = (cost per step)/(allowed step); the allowed step is set by where h·lambda falls in each scheme's stability region (Jacobian eigenvalues). These are properties of the operator and the flow state, not of any scheme: measure them now on representative states so any scheme's cost on any candidate case can be assembled later. Also needed to show the advisor before the case is fixed.

### 1.1 Per-step needs (G = heat-conduction term of f; J_G its Jacobian at the current state, JVP only; f' Jacobian of the full residual; h step)
| scheme | per step | source |
|---|---|---|
| TVD-RK3 (JAX-Fluids native) | 3 f | Shu & Osher JCP 77 (1988) |
| SBDF4 | 1 explicit-part eval; 1 solve with 25/12 I − h J_G | Ascher, Ruuth & Wetton SINUM 32 (1995) |
| IMEX-RK4 = ARK4(3)6L[2]SA | 6 explicit-part evals; 5 solves with I − ¼ h J_G (each stage a Newton loop, each Newton step a Krylov solve) | Kennedy & Carpenter ANM 44 (2003), ESDIRK, gamma = 1/4 |
| BDF4 (fully implicit) | Newton on full f; each Newton step a solve with I − (12/25) h f' | |
| AM4 (fully implicit) | Newton; each step a solve with I − (3/8) h f' | AM4 weights (9,19,−5,1)/24; HNW I Sec. III.1 |
| sanaa_scheme | C_step ≈ 2 t_f + (k+1) t_J + (20 + k_P + 8k) t_L + t_R̂ | t_f: one f (predictor and new level); t_J: one JVP of f (exact top-rung term + one per GMRES iteration); t_L: one application of L = J_G at a frozen state (~20 per step for history levels, powers of L in the rungs, top-rung chain, T4(−hL)u^P; ~8 more per GMRES iteration: four powers of L on v, three on J·v, one inside J = f' − L); k: GMRES iterations on the solve matrix A; k_P: Krylov iterations of the predictor solve with 25/12 I − hL; t_R̂: learned remainder, not measured in E2 |
Consequences: measure t_f and the JVP cost of each term, Krylov counts for the operators above, vector-op costs, and the eigenvalues that decide h. L is applied many times per step at the SAME state, so the cost of applying a linearization repeatedly (jax.linearize) matters as much as a fresh jax.jvp.

## 2. General rules
Double precision everywhere (JAX-Fluids is_double_precision_compute = true; jax_enable_x64). Same JAX-Fluids version as E1/P1/P2 (819edcd), recorded; never modify JAX-Fluids; everything in own wrapper code. Same hardware for every timing. Unattended: write each result to disk as soon as measured (a crash loses at most one entry); resumable driver that skips recorded entries; plain-text progress log, one line per finished entry (timestamp, entry, status). Failures are results: OOM, non-convergence, non-finite outputs recorded with a status (Section 8); continue; never stop the whole run for one failed entry.

## 3. States (save each once: conservatives (5,nx,ny,nz) double; reuse the saved state for every measurement)
| id | state | why |
| H1, H2 | the heater lane judged stiffest while still having motion (name lane + full parameters in the report); H1 = output with largest lambda_diff/lambda_ac after the initial transient; H2 = mid-horizon | front-runner |
| B1, B2 | P2 lane C3 (kappa = 0.216 T^3, mu = 1e-6): B1 at t = 0.02 (heat strongly binding); B2 at t = 0.5 (lambda_diff/lambda_ac ≈ 2–3) | shocked flow with conduction, strong and weak stiffness |
| T1 | the E1 turbulence state after 10 of JAX-Fluids' own TVD-RK3 steps at CFL 0.5 | continuity with E1 |
Timings at 128^3. Eigenvalues and iteration counts at 64^3 and 128^3. If a lane exists only at 64^3, rerun it at 128^3 with its original set-up up to the snapshot time; numerical set-up unchanged; limiters as the lane had them.
Per state record: t; dx; the JAX-Fluids step h_RK3 used at that output (from its log); max kappa/(rho c_v); max(|v|+c); lambda_diff = 12 max[kappa/(rho c_v)]/dx^2 and lambda_ac = 3 max(|v|+c)/dx; max Mach.

## 4. Wrapper, term sets, timing
### 4.1 Wrapper
Reuse the E1 wrapper (experiments/E1_ad_rung_cost/code/e1_wrapper.py). Pure function of interior conservatives u (jit, jvp, linearize apply): pad u into the halo buffer; primitives from conservatives; perform_halo_update_material (fill flags from the halo manager); temperature + outer halo update; space_solver.compute_rhs; interior of rhs.euler_buffers.conservatives. t and dt closed-over constants; managers built once outside any timed function. Before any measurement on a state, check the wrapper equals one stage of the JAX-Fluids stepper on that state (E1: 1e-12 to 1e-14).
### 4.2 Term sets (via numerical_setup.active_physics only; reconstruction, Riemann solver, limiters stay the lane's)
C = all (convective + viscous + heat): full f, reference t_f. E = convective + viscous: explicit part of the IMEX comparators. G = heat only: L = J_G. A = convective only. V = viscous only.
If is_viscous_flux and is_heat_flux cannot be set independently, report which combination was measured. For C, E and A measure with the positivity limiters as in the lane AND with them off.
### 4.3 Timing protocol
jitted; jax.block_until_ready; one warm-up call not counted; 10 calls per quantity; mean, std, min; compile time separately; peak memory from jax.local_devices()[0].memory_stats()["peak_bytes_in_use"], reset between quantities (or measured in a fresh process if it cannot be reset). Reference t_f := time of f on set C, same state, grid, limiter setting.

## 5. Measurements (all, in this order)
M1. Time of f on every term set, every state, 128^3. (t_f(C) unit; t_f(E) IMEX explicit part; t_f(G) cheapness of conduction.)
M2. JVP cost per term set, every state, 128^3, two ways: (i) jax.jvp(f,(u,),(v,)) fresh; (ii) f_lin = jax.linearize(f,u)[1] timed once, then one application f_lin(v) (10 calls); peak memory for both. Direction v = f(u) of the same set; repeat once with random unit-norm v. Fallback: if (ii) OOMs for a set, record OOM and use (i) for that set in M4–M7; state it.
M3. Correctness (double, all reported): (1) JVP vs central FD [f(u+eps v) − f(u−eps v)]/(2 eps), eps = 1e-6 ||u||_inf/||v||_inf, per set: global relative l2 and max cell-wise difference normalized by the field maximum; report where isolated cells disagree. (2) f_lin(v) vs jax.jvp: round-off level. (3) Additivity f(C) = f(E) + f(G) and f(E) = f(A) + f(V) to round-off. (4) Every output finite.
M4. Largest eigenvalues, every state, 64^3 and 128^3, using the M2 linearizations: (a) largest-magnitude eigenvalue of J_G by power iteration (stop at relative change < 1e-3, max 300 its; value, Re, Im, its); (b) extreme eigenvalue estimates of J_E by Arnoldi with 40 then 60 steps (10 largest-magnitude Ritz values, Re and Im, whether they moved between 40 and 60); (c) same as (b) for full f' (set C). Then z_L = h lambda_max(J_G) and z_N = h (extreme Ritz values of J_E) for h = h_RK3 × {1,2,5,10,20}, and ratios of measured values to the formula rates lambda_diff, lambda_ac.
M5. Krylov counts on conduction operators: H1, H2, B1, B2 at 64^3 and 128^3, h = h_RK3 × {1,2,5,10,20}; J_G via its linearization. (a) I − ¼ h J_G; (b) 25/12 I − h J_G; (c) T4(−h J_G) = I − hJ_G + (hJ_G)^2/2 − (hJ_G)^3/6 + (hJ_G)^4/24 by Horner (four J_G applications per product). RHS b = h f(u); repeat once with random unit-norm b. Restarted GMRES, restart 30, no preconditioner, rel tol 1e-12; stop at 3000 its or 30 min wall, record not_converged with the residual reached. If jax.scipy.sparse.linalg.gmres does not expose the residual history, write plain restarted GMRES with modified Gram–Schmidt (Saad 2nd ed., Alg. 6.9 with restarts) recording ||r||/||b|| every iteration; check it reproduces the library solution on one case. Record per solve: its to 1e-6, 1e-8, 1e-10, 1e-12; number of J_G applications; total wall and wall per iteration; peak memory; true final residual ||b − A x||/||b|| recomputed; z_L for that h.
M6. Same protocol as M5 with full f' (set C): A = I − (3/8) h f' (AM4) and A = I − (12/25) h f' (BDF4).
M7. Newton for the nonlinear conduction stage: H1 and B1 at 128^3, h = h_RK3 × {1,5,20}: solve y − ¼ h G(y) = r, r = u + ¼ h G(u); Newton re-linearized at each iterate, inner GMRES rel tol 1e-12, max 20 Newton its; Newton its to 1e-8 and 1e-12, total inner GMRES its; error of one linearized step (single Newton iteration) vs the converged solution.
M8. Vector ops and GMRES overhead at 128^3 on one state vector (5·128^3 doubles): time of one axpy, dot, norm, 4-term linear combination; GMRES time per iteration excluding the operator at restart 20, 30, 50 with a cheap operator (A = I + diagonal); peak memory per restart.
M9. Explicit baseline per candidate case from existing runs (no new runs): heater lanes, C3, C03, S: RK3 step count to the horizon and total wall; wall per step and per f-evaluation; binding limit at each output; lambda_diff/lambda_ac and max-Mach histories.

## 6. Not measured in E2
GMRES count on the actual sanaa_scheme solve matrix (M5(c) and M6 bracket it); learned remainder cost; preconditioners (only if M5/M6 show large counts); 256^3; accuracy/reference solutions.

## 7. Do not
Include compilation in any timed value; run anything in float32; modify JAX-Fluids; change reconstruction/Riemann/limiter settings except per 4.2; use a preconditioner in M5–M7; skip an entry silently (every planned entry appears in results.csv with a status); draw conclusions in the report (numbers only).

## 8. Recording (all under experiments/cost_step_count_run_stats/)
Driver script(s); case and numerical set-up files for every state plus the saved states; results.csv; results.json (same + the 10 raw timings + full residual histories); eigs.json, checks.json, env.json; progress log and run logs.
results.csv: one row per (state, grid, term_set, limiter setting, measurement, variant, h multiple):
state, grid, term_set, limiters, measurement, variant, h_mult, z_L, mean_ms, std_ms, min_ms, compile_s, peak_mem_GB, ratio_to_f, count, count_detail, status
count = iterations/applications where relevant; count_detail = per-tolerance iteration counts; status in {ok, OOM, not_converged, nonfinite, wall_limit}.
env.json: JAX and jaxlib versions; JAX-Fluids commit and Python version; hardware; start and end dates.

## 9. Deliverables and report
results.csv, eigs.json, checks.json; a short report with (i) per state, t/t_f for the term sets (M1) and JVP variants (M2); (ii) measured eigenvalues and ratios to the formula rates (M4); (iii) per state, iteration counts vs z_L for (a),(b),(c) (M5) and the two full-Jacobian operators (M6); (iv) Newton counts and one-step errors (M7); (v) vector-op and GMRES overhead (M8); (vi) baseline table (M9); (vii) every M3 check; (viii) entries that did not finish, with status; (ix) anything changed from these instructions and why; (x) hardware and software versions (env.json). Numbers only.
