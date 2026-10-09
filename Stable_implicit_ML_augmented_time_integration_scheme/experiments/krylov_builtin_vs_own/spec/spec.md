# KB: JAX built-in Krylov solvers vs our own implementations

Restated from the user brief, 2026-09-30. Silent background task; numbers only in the final report.

## Goal
Time JAX's built-in Krylov solvers against our own implementations on the E2/E4 states and operators.

## Folder
experiments/krylov_builtin_vs_own/{spec, code, results, logs, report}.
E2 (experiments/cost_step_count_run_stats) and E4 (experiments/E4_followups) are READ-ONLY inputs: their code,
wrapper, states, linearization and stable tangent are imported or copied (source sha256 recorded in
code/PROVENANCE.txt), never edited.

## Solvers
- Ours: E2 GMRES (e2_krylov.gmres, MGS, host Givens) and E4 BiCGStab (e4_krylov.bicgstab).
- Built-in: jax.scipy.sparse.linalg.gmres with solve_method='incremental' and 'batched';
  jax.scipy.sparse.linalg.bicgstab.
- GMRES restart 30 and 10. Tolerances 1e-8 and 1e-12 (built-in: tol relative, atol = 0; signatures pinned
  with inspect).
- Ours re-timed in the same jobs (old timings not reused). E2/E4 recorded iteration counts for the same rows
  are listed as a check.

## States (64^3 and 128^3 each)
H1 (E2, heater Q10, t = 1.1); Q1a (E4 L7, Q1 at t ~ 0.6); B2 (E2, baseline, t = 0.5); KHr (E4 L4, KH
lowest-ratio output); T1 (E2, turbulence).

## Operators
- Heat, E2 M5: (a) I - (1/4) h J_G, (b) (25/12) I - h J_G on H1, Q1a, B2, KHr.
- Full-Jacobian AM4, E2 M6: I - (3/8) h J (stable tangent) on B2, KHr, T1, H1.
- Steps h = h_RK3 x {5, 20}; T1 also x1.
- RHS b = h f(u), E2 convention: f of the operator's term set (f_G for the heat operators, f_C for AM4, with
  the heater for H1).
- E2 M8's cheap diagonal operator A = I + diag(d), d ~ U(0, 1e3), at 128^3 to isolate per-iteration overhead.

## Recorded per entry
Iterations and matvecs (built-in matvecs counted with a host counter in a separate untimed run); wall per solve
(1 warm-up excluded, 10 timed, block_until_ready); wall per iteration; overhead per iteration (minus operator
time); true residual ||b - A x|| / ||b|| recomputed; peak memory (fresh subprocess per group, as E2); status
ok / OOM / not_converged / wall_limit (cap 3000 iterations or 30 min).

## Rules
float64; JAX-Fluids unmodified, same version/commit as E2 (819edcd); NVIDIA L40S only (mit_normal_gpu
--gres=gpu:l40s:1); resumable driver; results written as measured; chained 6 h slots with a 5.5 h guard; ORCD
only via the WSL socket (probe once; on failure stop and report); never init JAX on the login node; fail-loud
sha-checked deploys; bulky files on POOL /orcd/pool/005/sanaamz/; never delete data; do not commit; resolved
errors logged in docs/INCIDENT_LOG.md; lessons.yaml read and violations flagged. A permission refusal stops the
step and is reported.

## Final report
One table per state (operator, h, solver, restart, tol, its, matvecs, wall/solve, wall/it, overhead/it, true
residual, peak mem, status) plus a summary table of the speed ratio built-in/ours per operator.

## Implementation decisions (agent)
1. One group = (state, grid, operator, solver variant) run in a fresh process, so peak memory is per solver.
   Entries in a group = h multiples x tolerances.
2. Built-in solves run as ONE jitted program jax.jit(lambda P, b, h, tol: solver(lambda v: op(P, v, h), b, ...)),
   with the operator data (the jax.linearize Partial, or u on the jvp fallback route) passed as an argument.
   restart and maxiter are static. tol is a traced argument, so tol changes do not recompile.
3. Built-in caps: gmres maxiter = ceil(3000 / restart) restart cycles (up to 3000 Arnoldi iterations);
   bicgstab maxiter = 3000. The 30 min wall cap cannot interrupt a jitted loop. It is enforced in the untimed
   counting run, where the host callback raises when the wall passes 1800 s (status wall_limit, no timed runs).
4. Built-in iteration counts come from the counting run. For GMRES, each operator call is classified by the
   norm of its input: Arnoldi calls get unit-norm basis vectors, the initial call gets x0 = 0, and each
   cycle-end residual call gets the iterate x. So iterations = unit-norm calls, and cycles = the other calls
   minus 1. For BiCGStab (2 matvecs per iteration + 1 initial), iterations = (matvecs - 1) / 2.
5. Status uses the E2 convention: ok iff the recomputed true residual <= tol. A built-in solve that stops on its
   own estimate with true residual > tol is recorded not_converged, with stopped_before_cap = true.
6. Operator time t_op is measured in the same process: the host-composed operator (what our solvers call,
   E2 composition) and the jitted operator (what the built-in traces). overhead/it = (wall/solve - matvecs x
   t_op) / its, each solver with its own t_op.
7. Timed repeats: 10. If one solve takes more than 180 s, the repeats are reduced to max(2, floor(1800 s /
   solve)) and the change is recorded, to keep a group inside the 5.5 h guard.
8. Diagonal operator (M8): tol 1e-8 and 1e-12, b = E2 M8's random unit vector. For the GMRES variants there is
   also a fixed-300-iteration entry (tol 0, as in E2 M8) that reproduces E2's recorded overhead/it.
9. Gate checks on H1_64 (heat a, x5) and B2_64 (AM4, x5) run before production: each built-in solution
   agrees with ours to within the solve tolerance; the counting run gives the same x as the timed program; the
   counts follow the solver structure (batched: a multiple of restart per cycle; bicgstab: odd matvec count).

## Addendum (coordinator, 2026-09-30): temperature-only arm with built-in CG
Heat conduction G changes only the energy row. In the stage U - (1/4) h G(U) = r this gives rho = r_rho and m = r_m.
The stage is then the scalar equation rho c_v T - (1/4) h div_h(kappa(T) grad_h T) = r_E - |m|^2/(2 rho), with N^3
unknowns. States H1, Q1, B2, KH at 64^3 and 128^3; h = h_RK3 x {5, 20}.
1. Frozen-kappa (Picard) operator A_P dT = rho c_v dT - (1/4) h D2^T K G4 dT, built with JAX-Fluids' CENTRAL4 face
   stencils: face gradient (1, -27, 27, -1)/(24 dx), kappa at faces from CENTRAL4-interpolated T, FV flux difference.
   Validation: the flux at the current T must reproduce JAX-Fluids' heat term G_E(u) to round-off.
2. Asymmetry of A_P with random probes, |<x, A_P y> - <A_P x, y>| / (||x|| ||A_P y||), per state (symmetric only
   for constant kappa).
3. Picard linear system with jax.scipy.sparse.linalg.cg, built-in GMRES (incremental, batched) and BiCGStab. Record
   iterations, matvecs, wall per solve and true residual, and whether CG stalls above 1e-12 (the tolerance it
   reaches).
4. Full stage solve: (a) Picard outer iterations with a CG inner solve; (b) Newton on the scalar T equation with a
   GMRES inner solve (J = scalar JVP). Record outer counts to 1e-8 and 1e-12, total inner iterations, wall time and
   the final nonlinear residual. Compare against E2 M7's five-field Newton-GMRES (H1/B1 rows). The converged T must
   agree with the five-field solution to round-off.
Agent decisions: r = u + (1/4) h G(u) (the E2 M7 convention); the linear system of item 3 is A_P(T0) dT = -F(T0).
Newton's inner solver is E2 GMRES(30), rtol 1e-12, as in M7. Picard's inner solver is jax cg, rtol 1e-12, 3000
iterations. Outer caps: 50 (Picard) and 20 (Newton, as M7). The five-field reference is recomputed with the M7
recipe in every stage group, so every scalar T can be compared with it. B1_128 is added for the stage rows only, to
line up with the E2 M7 B1 rows. The CG ladder runs at tol 0, maxiter in {10, 30, 100, 300, 1000, 3000}.

## Addendum 2 (coordinator, 2026-09-30): D = rho c_v scaling test
Consistency check of the T-arm stage rows (H1_64 x5: scalar Newton-GMRES 279 inner its vs five-field 42).
Hypothesis: T as the unknown right-scales the operator by D = rho c_v (A_T = A_E D), which degrades GMRES.
New rows only (group kind TAstageX, 8 entries; existing rows untouched), H1_64 and B1_128, h = h_RK3 x {5, 20}:
- newton_gmres_e: scalar Newton with the unknown e = rho c_v T, i.e. GMRES(30) on A_T D^-1, dT = D^-1 w.
  A_e equals the five-field energy block (rho, m rows of G are zero), so the inner counts must equal the
  five-field counts (recorded side by side in the same group).
- picard_cg_jacobi: Picard-CG with M v = v / diag(A_P(T_k)) via the M argument of jax cg; the analytic diagonal
  rho c_v + (h/4)(27/24) sum_ax (kappa_f(i+1/2) + kappa_f(i-1/2))/dx^2 is checked against unit-vector probes
  (fail loud above 1e-12).
Run as a separate job (kb_driver --only TAstageX, chain X); claims keep it disjoint from chain A.
