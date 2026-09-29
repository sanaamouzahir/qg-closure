Supervisor list (maintained in report/E4_deviations.md; included verbatim by e4_report.py).

1. RHS convention "as in E2 M5": b = h f_G(u) (heat term only) for the conduction operators (L1, L2; E2 M5 used the
   operator's own term set), b = h f_C(u) (full f, heater included for H/Q1 states) for L3 (E2 M6 convention for
   full-Jacobian operators); random RHS = E2's seed 5101.
2. L3 check "at L = 0 the counts must reproduce E2's AM4 rows": with Jcal = J_E the L = 0 operator is I - 3/8 h J_E,
   which is not E2's AM4 operator I - 3/8 h J_C unless the heat Jacobian vanishes. The check therefore runs the A0
   code with the heat Jacobian replaced by zero AND Jcal = J_C (E2's f'), on H1_64, h x {1,2,5,10,20}, both RHS;
   pass = |its - E2 am4 its| <= 1 at every threshold and at convergence (exact equality reported separately).
3. L3 check h -> 0: h = 1e-3 h_RK3 on H1_64 (both RHS); pass = converged and its to 1e-6 <= 2 (A0 - I = O(1e-3), so
   1e-12 needs ~4 iterations; its to 1e-12 reported).
4. L3 (ii): standard right-preconditioned GMRES(30) (E2's code) on A0 M^-1 y = b, x = M^-1 y; M^-1 = real part of the
   four complex inner GMRES(30) solves (exact M^-1 of a real vector is real; max ||Im||/||Re|| recorded); inner cap
   3000 its / 30 min each. At inner tol 1e-6 M^-1 is inexact and varies between applications: no flexible GMRES was
   used (not in the spec); the outer counts and the true residual of x are reported as measured.
5. L2: a GMRES(30) reference row ("gmres30ref") was added under the same protocol; L2 wall per solve = one warm-up
   solve (compile, not timed) + 10 timed solves of the same system (x0 = 0), mean/std/min of the solver's own wall.
6. Complex arithmetic (decision 3): J_G applied to a complex vector as J_G(Re v) + i J_G(Im v); all "J_G
   applications" are counted in real JVPs (2 per complex matvec). The optional doubled-real-system variant for a
   conjugate pair was not run.
7. State builds (L4, L7): E2's builder copied (e4_states.py); the wrapper-vs-stepper check accepts the x1000
   scaled-dt re-check as pass basis (the basis the E2 coordinator accepted, E2 deviation 1), recorded per check.
8. L4 output choice (decision 6), per grid from each run's tables/diagnostics.csv (status ok, h5 present, t > 0):
   SLABp_k2's min-ratio output and max-Mach output coincide on both grids (the last output) -> one state SLABprm
   carries both roles (no duplicate measurements).
9. L6 cases = the E3 cases whose table-2 step is heat-bound (h_RK3 = h_heat): Q1, K1, G125, K0, SLAB, KH, plus C3v
   (listed by E3 among the heat-limited cases in its implicit-scheme headline although its h_RK3 is viscous-bound);
   TGV excluded (E3: chaotic, no h_acc). Times = every reference output k of E3's reference run (the union of the
   E3 ladders' times); the h_mult column of L6 rows carries k.
10. XLA_PYTHON_CLIENT_MEM_FRACTION = 0.95 in every job (E2 deviation 2).
11. L3 at 128^3: on an OOM of a solve with the J_E linearization held, the entry is repeated once on the fresh-JVP
    route (E2 deviations 3-4 convention), operator_mode = jvp_fallback_solve_oom recorded.
12. L3 (ii) outer stagnation stop (added after staging): with an inexact inner M^-1 (relative tol tau) the composite
    true residual of right-preconditioned GMRES floors at ~tau (staging, H1_64 h x 5, inner 1e-10: estimate 1e-14,
    true residual 1.1e-10 at every one of 2996 restarts, 3000 its / 878 s). The outer solve (e4_krylov.gmres, the
    complex-capable copy of E2's GMRES, arithmetic-identical on real data) therefore stops with not_converged +
    stagnated = True after 3 consecutive cycle ends that do not halve the best true residual. The outer counts to
    1e-6 / 1e-8 / 1e-10 / 1e-12 (Givens estimate) and the reached true residual are reported.
13. L3 (ii) primary solver = FGMRES(30) (Saad Alg. 9.6; coordinator ruling 2026-09-28): with inexact inner M^-1 the
    plain right-preconditioned rows floor at ~inner tol (item 12); FGMRES stores z_j = M^-1 v_j as computed and forms
    x = Z y. Same preconditioner M. Validated on H1_64 h x5 before production (gate L3val). Plain rows kept (prec_*).
14. TGVr_128 excluded conservatively (not_verified), not shown defective: builder check exceeded by 1.45e-11 vs 1e-11
    at the stepper dt (below that check's 1.65e-11 rounding floor), 1.25e-11 at dt x1000 (set G only); follow-up
    face-flux diagnostic (max 6.9e-11 vs criterion 1e-13) inconclusive -- the criterion was too strict (the passing
    TGVr_64 also exceeds it, max 8.3e-12) and its face-flux scale was a numpy estimate. Its 7 measurement groups
    (M4a/b/c, M5, M6, L1, L3) not run; TGVm_128 is verified.
15. The driver blocks (never records) the groups of a failed state build; results/HOLD used for TGVr_128.
16. Chain B was restarted once (job 24205442 cancelled mid-group) so its driver loaded the updated plan; the
    in-flight group resumed in the successor (entries recorded individually; nothing lost).
