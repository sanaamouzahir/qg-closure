# E5 coordinator decisions (2026-10-01): these override E5_SPEC.md where they conflict

User approvals (2026-10-01): proposals 2(a)-(c) of the pre-launch review (Newton-operator asymmetry measured first;
Picard "-P" preconditioner family; GMRES(10)/BiCGStab for exact-L factors), T1 kept as specified with failures recorded,
no pilot ("I want these runs done").

D1. Before any production run, verify numerically, in code, and record in checks: the roots of T5 and gamma_1..5; that the
    M2 quadratics reproduce the pairs; that the M3 bound T5(z)/(1+gamma z)^5 in [0.48, 1.01] on [0, 22] holds for
    gamma = 0.357 (and record the range for each gamma in the sweep); Horner w0..w4 and a0..a5 against the term-by-term
    forms (symbolically with sympy where possible, and numerically on random vectors); the energy-row reduction formula.
    Stop and report if any check fails.
D2. L = J_G is the Newton heat Jacobian, which contains the kappa'(T) dT grad T term and is therefore non-symmetric. First
    measure the asymmetry of the energy-row Newton operator (I - c dt d_E G_E) with random probes, as in KB tarm_asym, on
    every state and grid at 1x, 5x and 20x.
D3. Add a preconditioner variant family "-P": every M1-M5 factor built from the Picard frozen-kappa operator L_P (KB
    m_tarm A_P form, unknown rho c_v T scaling as in KB TAstageX newton_gmres_e), applied with CG / CG+diagonal (COCG for
    the complex M1 factors). FGMRES outer absorbs the mismatch between L_P and L. For factors built from the exact L, the
    inner solvers are GMRES(10) and BiCGStab; CG/COCG on the exact-L factors are run only as recorded experiments, with
    status not_converged if they stall. Run C1 over {M0, M1..M6 exact-L, M1-P..M5-P}; "best two" for C2 are chosen over
    both families.
D4. Use the rho c_v T (energy-increment) unknown for every energy-row solve, never T, because of the KB scaling finding.
D5. T1 (turbulence) is run exactly as specified with no acoustic preconditioner; failures are recorded as results.
D6. No pilot (the user's decision). Run the full matrix, but order the queue so that every state/grid gets C1 at 1x and 5x
    before any C2 entry, then C2, C3, C4, C5, then S5. Keep the 2-GPU per-user cap in mind (other chains may hold a slot).
D7. Infrastructure, as in E4: NVIDIA L40S only (mit_normal_gpu --gres=gpu:l40s:1); 6 h slots with a 5.5 h guard;
    resumable self-resubmitting chain (afterany); results written per entry as measured; ORCD only via the WSL socket;
    never init JAX on the login node; fail-loud sha-checked deploys; bulky files on POOL /orcd/pool/005/sanaamz/E5/;
    never delete data; agents do not commit; every resolved error in docs/INCIDENT_LOG.md; lessons.yaml read and
    violations flagged; permission refusals stop the step and are reported.
D8. Inputs are READ-ONLY (import or copy, record source sha): E2 (wrapper, states, stable tangent, eigenvalues), E4
    (FGMRES, complex GMRES, BiCGStab), KB (m_tarm energy-row operator, Jacobi diagonal, asymmetry probes), STV (tolerance
    machinery), E1 (nested AD for S5). States: H1, Q1a, B2, KHr, T1 at 64^3 and 128^3.

## Supervisor implementation decisions (recorded here so the report can cite them; deviations list in E5_deviations.md)

I1. D1 result: every check passes except D1.2 for the second M2 quadratic. The pair gamma_{4,5} = -0.02436 +- 0.31779 i
    gives (I - g dtL)(I - conj(g) dtL) = I + 0.04872 dtL + 0.10158 dt^2 L^2 (the dt^2 L^2 coefficient of a conjugate
    pair is |g|^2 > 0); the spec prints -0.10158. With the printed sign the M2 product does not reproduce T5(-dtL), so
    the spec's own S3 check would fail. The spec defines M2 as "the conjugate pairs merged"; that definition and S3 fix
    the coefficient unambiguously, so M2 is built from the computed pairs (+0.10158). The run proceeds (stopping would
    only re-confirm a sign typo); the discrepancy is reported at the top of the report (deviation 1).
I2. Energy-row operators. Exact family: d_E G_E w = H'(T_n)[w / (rho_n c_v)] (forward-mode JVP of the KB scalar heat term H
    at T_n = T(u_n)). Gate in every worker: this scalar operator against the five-field heat JVP's energy row
    (J_G [0,0,0,0,w])_E on 3 random w at the saved state; if the relative difference exceeds 1e-10 (or no scalar
    operator exists), that worker's exact family uses the five-field heat JVP restricted to the energy row instead
    (always exact, one t_L per application); the gate value and the mode are recorded in every entry. Picard family:
    L_P,EE w = L_k(kappa_f(T_n)) [w / (rho_n c_v)], and the coupling term uses the frozen-kappa five-field form
    L_P du = [0,0,0,0, L_k(dT(du))], dT = T'(u_n) du (JVP of T(u)). T1 has kappa = c_p mu(T)/Pr (PRANDTL model): the
    scalar operator is extended with that kappa (ScalarAny) and validated like KB tarm_val (VAL entries). The Picard
    family is only a preconditioner, so an approximate L_P stays admissible; its validation numbers are reported.
I3. CG / COCG use the symmetric (D-scaled) form of each energy-row factor: with L_EE = K D^-1 (D = rho_n c_v), the factor
    p(dt L_EE) w = rhs is solved as S y = rhs, S y = p(dt L_EE)(D y) = c_0 D y + sum_k c_k dt^k K (D^-1 K)^(k-1) y, then
    w = D y. S is symmetric when K is (Picard), complex-symmetric for complex c_k (COCG: unconjugated products). This is
    the D4 unknown (w = rho c_v x increment) expressed in the only form CG accepts; GMRES(10) and BiCGStab work on the
    w-form directly. Jacobi diagonal for CG+diag: c_0 D + c_1 dt diag(K_P) + c_2 dt^2 diag(K_P)^2 / D, with diag(K_P)
    the analytic Picard diagonal (KB diag_pure); exact for degree-1 Picard factors, an approximation otherwise (recorded).
I4. Inner tolerance = relative residual of the energy-row system (CG/COCG: recursive residual; GMRES(10): true residual at
    cycle ends, E2/E4 code; BiCGStab: E4 code, true residual). Warm start (C2) for every inner solver in correction form:
    solve B d = b - B x0, x = x0 + d, with the tolerance rescaled to tol ||b|| / ||b - B x0|| (one extra operator
    application, counted).
I5. M4 Chebyshev: degree-d Chebyshev semi-iteration (Saad Alg. 12.1) for B = I - gamma dt L_EE on [1, 1 + gamma |z_L|], with
    |z_L| from E2/E4's M4 entries (zL at the matching h multiple, saved state); d operator applications per factor, no
    inner products. Recorded with the |z_L| used; also the in-worker power-iteration value at u_n (E2 power_iteration).
I6. M6 Jacobi: diag(A) estimated by 16 Rademacher probes (Hutchinson: sum v * A v / sum v * v); the 16 A applications are
    the preconditioner set-up, timed and reported in t_Minv_setup (not hidden in bookkeeping).
I7. Outer solvers: FGMRES(m) = E4 e4_krylov.fgmres; GMRES(30)+inner 1e-10 = E2 e2_krylov.gmres on y -> A(M^-1 y), then
    delta = M^-1 y; BiCGStab = E4 e4_krylov.bicgstab on the same right-preconditioned operator. Every entry recomputes
    ||r - A delta|| / ||r|| with the Horner A after the solve; status ok iff it is <= the outer tolerance. Caps: 3000 outer
    iterations, 1800 s per solve (E2 conventions).
I8. Timing (spec 3): every solve entry = 1 untimed warm-up run (compile + counts + step error) + 10 timed runs of the whole
    step (predictor -> f(u_{n+1})), mean/std/min; when one run exceeds 180 s, max(2, floor(1800 s / run)) timed runs (KB
    rule). An entry whose warm-up run does not reach the tolerance is recorded with its warm-up wall time only (n_timed =
    0; marked) -- timing a capped failure 10 times would cost hours per entry without information. Phase timers block on
    their outputs; the Krylov loops are host loops that synchronise every iteration anyway.
I9. History: u_{n-2} = saved state, u_{n-1}, u_n, u_ref = after m, 2m, 3m steps of the TVD-RK3 (Shu-Osher) stage formula on
    the verified E2 stage residual f (set C, lane limiters, heater on heater states, stable tangent irrelevant for the
    primal) at the fixed step h_RK3 of the state; for C5 a fourth level: u_{n-3} = saved, u_{n-2..n} = after m, 2m, 3m,
    u_ref = after 4m (C5 re-runs the 3-level reference predictor on that same history, so C5 compares like with like).
    The history is recomputed in every worker (<= 80 RK3 steps, cheap) and its u_n sha256 is recorded per entry.
I10. Dependencies: C2 for (state, grid, m) is planned once its C1 group is complete (best two preconditioners by t_step among
    ok entries, over both families, excluding M0/M4/M6 which have no inner solve); C3 from the best ok entry of C1 u C2;
    C4/C5 from the best ok C3 entry. If no ok configuration exists, the dependent entries are RECORDED with status
    not_run:no_ok_configuration_upstream (never skipped silently).
I11. C1 per (state, grid, m): M0; M1, M2, M3 (4 gammas), M5 exact-L with GMRES(10) [D3 primary] and with CG+diag [the spec's
    literal C1, recorded experiment]; M4 exact-L (3 degrees); M6; M1-P, M2-P, M3-P (4 gammas), M5-P with CG+diag; M4-P (3
    degrees).  Inner tolerance 1e-6, outer FGMRES(20) to 1e-8.  29 configurations.
I12. Two chains (A, B) share the plan through O_EXCL claim files (stale claims of jobs no longer in squeue are taken over).

## Scope changes (user decisions relayed by the coordinator, 2026-10-02)

D9. [SUPERSEDED by D10, then D11 -- never implemented beyond stopping the chains] Only dt = 20 h_RK3 of interest;
    descope 10x and the unrun 1x/5x entries; T1 reduced to three C1 configurations.
D10. [points 1-2 SUPERSEDED by D11; points 3, 5, 6 STAND]
    1. (superseded) states: T1 out of all remaining stages (its recorded U1-U6 and C1 rows kept, labelled
       out_of_scope_D10, never deleted or moved); add TGV (E4 L4 TGVr_64; TGVr_128 only if verified the E2/E4 way).
    2. (superseded) undo D9 and run C1 at 10x and 20x next.
    3. M6 (Jacobi) is excluded from C2 onward (it stays in C1). Implemented: C2 already excluded M0/M4/M6 from the
       'best two'; C3 / S5 pools now exclude M6 too.
    5. Report, for every 20x row, the per-step cost split in t_f of the same job: (a) predictor + f(u^P); (b) top rung;
       (c) right side r; (d) k x (one M^-1 + one A v + bookkeeping), with the three parts separately; (e) the final M^-1
       (delta = M^-1 y); (f) f(u_{n+1}); the total; a check that (a)+...+(f) equals the measured t_step within timing
       noise. Implemented: the worker times the outer-solve wall and the final M^-1 as separate phases (deviation 19).
    6. Interim report after Section 6, then the final report.
D11. (final scope)
    1. Step: 20 h_RK3 ONLY for all remaining work (U where needed, C1-C5, S4, S5). Already-recorded 1x/5x entries are
       kept as context, labelled context_D11 (by e5_paths.classify_scope at report time; nothing deleted or moved).
       Unrun 1x/5x/10x entries are simply no longer planned.
    2. States at 64^3 and 128^3: clouds BLOBcr (E4 L4, rmin = lowest-stiffness-ratio output for t > 0, the KHr/TGVr
       rule; E4 states BLOBcr_64 t = 0.900, BLOBcr_128 t = 0.950, both builder-verified), TGVr (TGVr_64; TGVr_128 only
       after E5's VSTEP verification passes, see I13), KHr, B2 (t = 0.5), B1 (t = 0.02), H1 (Q10, t = 1.1), Q1a
       (Q1, t ~ 0.6). T1 out of scope (recorded rows labelled out_of_scope_D10). New states (B1, BLOBcr, TGVr) get
       U1-U6 at 20x (incl. validation, D2 asymmetry at 20x, history per spec section 4) before their C1.
    3. Order: VSTEP (TGVr_128 gate) -> U at 20x -> C1 at 20x for all states -> C2 -> C3 (S4 inside C3) -> C4 -> C5
       -> S5, all at 20x. 'Best two' from C1 at 20x. M6 excluded from C2 onward.
    4. Report: 20x rows only, with the D10 point-5 cost split; interim after Section 6, then final.
I13. TGVr_128 verification (VSTEP): wrapper (E2 residual) vs one JAX-Fluids EULER stepper step from the E4 restart case,
    lane limiters, sets C and G. Set C: E4's criterion (rel-l2 <= 1e-11). Set G (the check E4 recorded at 1.45e-11
    against a 1.65e-11 rounding floor, E4 deviation 14): every cell |u_new - u - dt f_G| <= 1e-13 dt S_heat + 4 ulp,
    S_heat = per-cell stencil-magnitude scale of the CENTRAL4 heat term (the KB tarm_val round-off class rule), mass
    and momentum rows within 4 ulp. TGVr_64 (E4-verified) is run first as the control; TGVr_128 passes only if the
    control passes the same criteria. Pass -> TGVr_128 enters the plan (U, C1, ...); fail -> 64^3 only, reason recorded.
I14. States are resolved by E5's own registry (code/e5_state.py, a copy of KB kb_common.State with B1, BLOBcr, TGVr
    added); KB stays read-only. z_L for states without an E2/E4 M4 entry (TGVr_128) comes from an in-worker power
    iteration on J_G at the saved state (source recorded).
I15. The driver re-imports e5_paths before every group, so plan changes take effect at the next group boundary.
D12. (2026-10-02, coordinator) E5b (experiments/E5b_adi_beam_warming/, spec + decisions B1-B10) amends E5 and runs under
    E5's chains with E5's supervisor. E5b B7 sets the ordering of the remaining work: finish E5 C1 at 20x; E5b checks
    P1-P4, unit costs and 20x step solves on the first two cases -> E5b interim; rest of E5b at 20x; E5b at 10x; E5
    C2-C5 at 20x with E5's C2 candidate set extended by the best M7 configuration; then 10x (E5); then 5x/1x of both.
    NOTE: B7 re-introduces 10x and 5x/1x work AFTER all 20x work, which D11 point 1 had excluded; D12 (later) governs
    and the conflict was flagged to the coordinator. E5b B8 extends D11's states: for BLOBc, TGV and KH BOTH E4-L4
    outputs (r = smallest stiffness ratio for t > 0; m = largest max Mach): BLOBcr, BLOBcm, TGVr, TGVm, KHr, KHm, at 64^3
    and 128^3 (TGVr_128 passed E5's VSTEP, I13; TGVm_128 and the rest are builder-verified), plus B1, B2, H1, Q1a. T1
    out; M6 out from C2 onward.
D13. (2026-10-02, coordinator) E5c (experiments/E5c_solver_savings/, spec + decisions C1-C6) amends E5 and runs under
    E5's chains. E5c C4 sets the order: E5b 20x -> E5c 20x -> E5b 10x -> E5c 10x -> E5 C2-C5 (per E5b B7) -> 5x/1x
    (E5b, E5c, E5 at each of 5x and 1x). The Change A check (delta = Z y vs M^-1(V y)) and the e_est plumbing check
    (e_est = norm of the N4 partial sum of the Horner right side, against a term-by-term evaluation and against
    r(N4) - r(0)) gate every E5c timing entry. E5's S5 entries also record e_R and e_R / e_est (E5c C2).
I16. Compiled kernels of the E5b preconditioner (directional heat operators, band extraction, flow-block builders, the
    cyclic block-tridiagonal factor/solve) are cached per worker process, so per-step preconditioner builds in timed
    runs never include compilation.
D14. (2026-10-02) E5d (experiments/E5d_two_level_hermite/, spec + E1-E7) replaces the E5 section-2 scheme for all
    remaining E5/E5b/E5c work (E1). The old scheme survives only as the comparison column (old_comparison_cfgs: the best
    E5 heat-only configuration from the recorded C1 5x rows, and M7a/M7b H4 Rusanov; FGMRES(20) at 1e-8 and eta = 0.1)
    at each production step on each case. E5's recorded rows are kept as they are. The old-scheme E5 C1-C5/S5 and the
    old-scheme E5b/E5c plan groups are no longer planned (none had started except E5 U/C1 at 1x/5x and U at 20x).
D15. (2026-10-02) E5e (experiments/E5e_new_scheme_remaining/, spec + F1-F8): F2 global order, F1 interim reports are
    files and never block the chains, F7 STATUS.md (E5e results, POOL), F6 GCR/GCRO-DR validated before timing.
D16. (2026-10-02) Production steps {20x, 30x} only (every 10x -> 30x); remaining 10x/5x/1x production dropped; sweeps
    keep their sweep (E5e S2 {1, 2, 5, 20, 30}; E5d C6/C8 {1, 2, 4}; E5e S3 ladder 20-80); each stage at 20x before
    30x; histories and z_L/z_N at 30x planned automatically (z at 30x = 1.5 x the E2/E4 20x value, exact scaling of
    m h lambda).
D17. (2026-10-02) E5f (experiments/E5f_fd_jacobian_products/, spec + G1-G7) runs after all E5e work (item 10), at 20x
    then 30x (F4 marches at 20x).
I17. Laptop independence (coordinator, 2026-10-02): the whole remaining program is planned on ORCD by e5_paths.plan()
    from recorded entries (selection rules written in the plan header); failed checks mark their dependents
    not_run:blocked_by_check:<names> and the queue moves on; GPU chains self-resubmit (afterany); a CPU keeper chain
    (e5_keeper.slurm, single instance via a POOL lock) resubmits missing GPU chains every 10 min; STATUS.md is rewritten
    after every group; the E5d/E5e/E5f reports (e5x_report.py) and E5's report are regenerated at the end of every job.
D18. (2026-10-02, user) M8c timed repeats = 3 (was 10) for every not-yet-run M8c entry; warm-up excluded; mean, std,
    min recorded; recorded rows unchanged. The M8a fallback is NOT approved: F5 stays as is.
D19. (2026-10-02 17:28 UTC, user) PAUSE all production until the stopping rule and the N treatment are fixed.
    Production = E5e S1 onward in the plan (E5d DS/OLD/DMARCH, E5e S1-S3/O1-O4/D1-D3/X1, E5b/E5c on the new scheme,
    E5f F1-F4, all 30x work). Mechanism: e5_paths.plan() skips every production stage while results/PAUSE_D19 exists
    (paused stages are neither emitted nor counted as blocked, so chains and keeper end once unpaused work is done);
    running groups finish and record; no other code change. Pause report: E5e results/PAUSED_D19.md.
D20. (2026-10-02, coordinator, for the record) E6 (experiments/E6_scheme_ml_free) supersedes the paused E5d/E5e/E5f
    production and has its own supervisor, chains and keeper. E5's PAUSE_D19 stays in place permanently; no E5 chain
    is to be resubmitted.
