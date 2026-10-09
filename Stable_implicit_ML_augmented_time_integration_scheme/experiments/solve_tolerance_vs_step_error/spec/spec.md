# STV: implicit heat-solve tolerance vs time-stepping error

Restated from the user brief, 2026-10-01. Silent background task; numbers only in the final report.

## Question
How loose can the implicit heat solve be before its error matters next to the time-stepping error?
This study records numbers only. It draws no verdicts.

## Folder
experiments/solve_tolerance_vs_step_error/{spec, code, results, logs, report}.
Inputs are READ-ONLY. They are imported or copied, and every source sha256 is recorded in code/PROVENANCE.txt:
- experiments/krylov_builtin_vs_own (KB): the temperature-arm code m_tarm.py (Picard-CG, five-field Newton, scalar
  operator), plus kb_common.State and the m_kb counting callback.
- E2 experiments/cost_step_count_run_stats: the wrapper (e2_wrapper), the states (H1, B2), the M7 stage recipe, and
  E2 GMRES (e2_krylov).
- E3 experiments/E3_step_size_resolution: the one-step RK3 local errors and the PE norms (results/ladder.csv and
  runs/<case>/analysis*/post.csv).
- E4 experiments/E4_followups: the states (Q1a, KHr) and the L6 norms ||u^(4)||, ||u^(5)|| (results/L6/entries).

## Step 0
Check whether the repo already has a full-step implicit/IMEX integrator (IMEX-RK4 / ARK, SBDF4) built on the
JAX-Fluids wrapper, and report what exists. If none exists, DO NOT build one. Do only the stage-level study below,
and say so in the report.

## Stage-level study
- States: H1, Q1a, B2, KHr, each at 64^3 and 128^3.
- Steps: dt = dt_RK3 x {5, 20}, with dt_RK3 = the state's h_RK3 (state.json).
- Stage: the IMEX-RK4 heat stage U - (1/4) dt G(U) = r, with r = u + (1/4) dt G(u) (as in E2 M7).
- Methods:
  - Picard-CG (temperature only, KB m_tarm picard_cg);
  - five-field Newton-GMRES (E2 M7 recipe, KB m_tarm newton_fivefield).
- Reference: the tightest solve that converges. The target is 1e-13; where a state cannot reach it, the reference is
  the state's floor. Record which one applies.
- Tolerances: 1e-4, 1e-6, 1e-8, 1e-10. Each tolerance applies to both the outer nonlinear residual and the inner
  linear solves. Record the convention exactly.
- Recorded per entry:
  - ||U_tol - U_ref|| / ||U_ref||;
  - ||U_tol - U_ref|| / ||dt f(u)||;
  - the max over cells, normalized by the field max;
  - outer and inner iterations;
  - wall time: warm-up excluded, 10 timed runs, mean, block_until_ready, on an L40S, in float64.
- In the SAME job, also measure t_f: the full f with limiters, 10 timed calls. Costs are then given in units of t_f.

## Reference local time error (for comparison; no verdicts)
For each state and dt, tabulate:
- from E3: the measured one-step RK3 local error, and dt^4 ||PE|| where available;
- from E4 L6 norms (||u^(5)||, ||u^(4)||): the estimate dt^5 ||u^(5)|| for a 4th-order scheme, with the error constant
  left as a symbol.

Write the formula used next to each number, and mark which numbers are measured and which are estimated.

## Rules
- L40S only (mit_normal_gpu --gres=gpu:l40s:1).
- Resumable driver; results written as measured.
- ORCD only via the WSL socket. Probe once with `wsl.exe -e bash -c 'ssh -O check orcdw'`; on failure, stop and report.
- Never init JAX on the login node.
- Fail-loud, sha-checked deploys.
- Bulky files go on POOL /orcd/pool/005/sanaamz/.
- Never delete data. Do not commit.
- Log resolved errors in docs/INCIDENT_LOG.md.
- Read ~/.claude/projects/C--Users-mouza-Downloads-qg-closure/memory/lessons.yaml and flag violations.
- If a permission refusal blocks a step, stop and report.

## Step 0 result (agent, 2026-10-01)
No full-step implicit/IMEX integrator exists in the repo, on the laptop or on ORCD. Searched experiments/ and tools/
for ARK4, SBDF, IMEX, Kennedy, ESDIRK and DIRK. What does exist:
- stage-level building blocks only: E2 M5 (linear heat operators (a) I - (1/4)hJ_G and (b) (25/12)I - hJ_G),
  E2 M7 (Newton for one IMEX-RK4 heat stage), and KB m_tarm (Picard-CG / Newton on the same stage);
- E4 e4_l5.py: cost-assembly formulas for SBDF4 and IMEX-RK4 (no time stepping);
- E3 e3_combine.py / e3_table.py: error-constant tables for ARK4 / SBDF4 (no time stepping);
- JAX-Fluids 819edcd time_integration/: EULER, RK2, RK2_LS4 and RK3 only (all explicit).
As the brief requires, no integrator is built. Only the stage-level study runs.

## Implementation decisions (agent)
1. Tolerance convention, applied identically to both methods:
   - outer stop: ||F(x_k)||_2 / ||F(x_0)||_2 <= tol, with x_0 = u (Newton) or T_0 = T(u) (Picard). The scalar F(T)
     and the energy row of the five-field F(y) are the same function when rho = r_rho and m = r_m; both F_0 are
     recorded as a check.
   - inner stop, Picard: jax.scipy.sparse.linalg.cg with tol = tol and atol = 0, i.e. CG's recursive residual
     ||r_k|| <= tol ||b||, b = -F(T_k), maxiter 3000.
   - inner stop, Newton: E2 GMRES(30) with tol = tol, i.e. the true residual ||b - A d|| / ||b|| <= tol at a cycle
     end, b = -F(y_k), maxiter 3000.
   - outer caps: Picard 50, Newton 20 (as KB / E2 M7).
2. Reference: both methods are run at tol_ref = 1e-13 (outer and inner, inner maxiter 1000, wall 600 s per inner
   solve). A run stops at 1e-13 ("converged") or at its floor: no new minimum of ||F||/||F_0|| over 3 consecutive
   outer iterations, or the outer cap. The floor iterate is the one with the minimum residual. U_ref is the solution of
   whichever method reaches the lower final residual. The other method's tight solution is recorded against it as a
   consistency check (L003). Both tight solutions are saved on POOL.
3. Error metrics (population = all cells of the box, stated in every table; L001):
   - rel_all = ||U_tol - U_ref||_2 / ||U_ref||_2 over all 5 fields stacked;
   - over_dtf = ||U_tol - U_ref||_2 / ||dt f_C(u)||_2, with f_C = the full f (term set C, lane limiters, heater on
     heater states): the same f that t_f times;
   - the same two ratios on the energy row alone;
   - maxcell[c] = max_cells |U_tol,c - U_ref,c| / max_cells |U_ref,c| for each of the 5 components c, plus the max
     over c;
   - rms_full per E3 field (rho, mom = the 3 components together, E) with e3_common.rms (the ONE E3 metric module,
     imported; L009), so the stage-solve error is in the same norm as the E3/E4 time-error numbers.
   For Picard, U_tol = r with its energy row replaced by rho c_v T + |m_r|^2/(2 rho_r). For Newton, U_tol = y.
4. Timing: each (method, tol) entry gets
   - one counting run (untimed): Picard inner counts come from the KB host-callback copy of the CG program, Newton
     inner counts from E2 GMRES's own record;
   - 1 warm-up run (excluded);
   - 10 timed runs of the whole outer loop, each ending in block_until_ready.
   wall/t_f = mean wall / t_f, where t_f = mean of 10 timed jitted calls of f_C(u) (1 warm-up excluded), measured in
   the same process.
5. Groups: one group = (state, grid), run in a fresh subprocess, 8 groups. One group held 21 entries before
   Addendum 1 (31 after): t_f, 4
   references (2 methods x 2 dt), and 16 solves (2 methods x 2 dt x 4 tol).
6. Time-error table (CPU, pure numpy/csv, no JAX). A state is matched to an E3 case by case name and to an E3 output
   by time with tolerance 0.5 x out_dt (L024). Only the 64^3 grid applies (E3 and E4 L6 are 64^3). Population full,
   E3 rms per field. Columns:
   - [measured] E3 local_err at h_loc = dt0 (m = 1), together with its h_loc;
   - [estimated] local_err x (dt/h_loc)^4;
   - [estimated] dt^4 ||PE|| (PE = E3 AD);
   - [measured, raw] ||u^(4)||, ||u^(5)|| (E4 L6);
   - [estimated] dt^5 ||u^(5)|| x C, with C a symbol;
   - [estimated] dt^4 ||u^(4)|| x C', with C' a symbol.
   Consistency check: the L6 ||u^(5)|| must equal E3 norms.csv N_ad(deriv 5) at the same (case, k, pop, field).

## Addendum 1 (user-approved additions, relayed by the coordinator, 2026-10-01)
1. Picard-CG with Jacobi (diagonal) preconditioning, as in the KB TAstageX picard_cg_jacobi:
   - M v = v / diag(A_P(T_k)), with the analytic diagonal m_tarm.diag_pure;
   - the diagonal is checked against unit-vector probes of A_P(T_0) at every dt (fail loud above 1e-12);
   - run on H1, Q1a, B2 and KHr at 128^3 and 64^3, dt x {5, 20}, at every tolerance in the ladder (1e-4 ... 1e-10)
     plus the converged reference;
   - wall time recorded in ms and in t_f from the same job.

   Agent implementation:
   - a third method `picard_cg_jacobi` in every group (31 entries per group: t_f, 6 references, 24 solves);
   - jax cg stops on the UNpreconditioned recursive residual ||r_k|| <= tol ||b|| (jax 0.11.2 _cg_solve), the same
     criterion as plain Picard-CG;
   - the reference solve of every method is now timed like the tolerance solves (1 warm-up excluded, 10 timed, in ms
     and in t_f);
   - U_ref = the method with the lowest final residual among the three tight solves; the other two are recorded
     against it.
2. K measured explicitly: for each method, state, dt and tolerance,
   K_est = ||U_tol - U_ref|| / (tol ||dt f(u)||) = over_dtf / tol, reported per row (also on the energy row alone,
   K_est_E).
3. Step 0 is unchanged: no full-step integrator exists, and none is built. The user decides that separately.
