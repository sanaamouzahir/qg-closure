# E5 deviations from E5_SPEC.md (and why)

Numbered; the report cites them. Decisions D1-D8 and implementation choices I1-I12 are in spec/COORDINATOR_DECISIONS.md.

1. **M2 second quadratic sign (D1.2 failed as printed).** The pair gamma_{4,5} = -0.02436 +- 0.31779 i merges to
   I + 0.04872 dtL + 0.10158 dt^2 L^2; the spec prints -0.10158. Built from the computed pairs (the spec's own definition
   "the conjugate pairs merged", and its S3 product check, require it). All other D1 checks passed
   (results/checks/D1_coef_checks.json; laptop run 2026-10-02).
2. **Picard "-P" preconditioner family** (D3, user-approved): M1-P..M5-P built from the frozen-kappa operator.
3. **C1 inner solver for exact-L factors**: GMRES(10) (D3 primary) AND the spec's literal CG+diagonal (recorded
   experiment); 29 C1 configurations instead of the spec's 12 (I11).
4. **History** (I9): TVD-RK3 Shu-Osher stage formula applied to the verified E2 stage residual at the fixed step h_RK3,
   not JAX-Fluids' integrator object (whose step comes from its CFL controller and cannot be fixed without modifying
   the setup); same stage formula, same residual.
5. **C5 history**: a 4-level history (u_{n-3} = saved state, u_ref after 4m steps); the reference 3-level predictor is
   re-run on that same history ("ext3h4") so C5 compares like with like.
6. **Timing of failed solves** (I8): an entry whose untimed warm-up run does not reach the tolerance records only that
   run's wall time (n_timed = 0, marked); ok entries get 10 timed runs (fewer only by the KB > 180 s rule).
7. **M6 diagonal**: Hutchinson estimate with 16 Rademacher probes (I6); its 16 A applications are reported as set-up.
8. **U4 term-by-term right side**: this implementation evaluates each bracket of spec 2.3 by Horner on its own vector,
   23 applications of L (the spec mentions 12); the count actually used is recorded with the timing.
9. **CG / COCG form** (I3): the symmetric D-scaled form S y = B(D y) (the energy-increment unknown of D4 in the only
   form CG accepts); Jacobi diagonal exact for degree-1 Picard factors, approximate otherwise.
10. **U6 inner solvers**: exact-L candidates with GMRES(10), Picard candidates with CG+diagonal (the family defaults of
    D3), at every C2 inner tolerance.
11. **Exact energy-row operator fallback** (I2): five-field heat JVP restricted to the energy row wherever the scalar
    operator fails the 1e-10 gate; mode recorded per entry.
12. **C2 'best two'**: chosen among preconditioners that have an inner solve (M0, M4, M6 have none and are excluded).
13. **Not-run dependent entries** (I10): recorded with status not_run:<reason>, never skipped silently.
14. **n_vector_ops**: counts the host-issued vector combinations of the scheme (predictor, rungs, Horner forms,
    preconditioner scalings); the Krylov solvers' internal vector operations are not counted (their iteration counts
    are recorded instead).
15. **Inner residual histories**: kept for the warm-up run of every solve entry (results/histories/), not for the timed
    repeats (identical arithmetic).
16. **U1 explicit part**: E2 term set E (convection + viscous, stable tangent); the heater belongs to set C only (E2
    decision 5), so it is excluded from the explicit-part timing.
17. **C5 top rung**: with u_hat(4) = L u_hat(3) + N(3)_FD as the spec writes, the L u_hat(3) terms cancel algebraically
    and u_hat(4) equals the third difference of f; computed as written (one extra heat JVP) and the identity's
    round-off residual recorded (tinfo.u4_minus_fdiff_rel).
18. **S1/U4 right-side agreement criterion**: r is a near-cancellation of O(||u||) terms (||r|| / ||u_n|| ~ 1e-10 on
    H1_64 at 1x), so the agreement of the Horner and term-by-term forms relative to ||r|| is bounded by
    ~eps ||u_n|| / ||r|| (measured 3.8e-6 on H1_64, 1x, with the forms symbolically identical, D1.4). The check is made
    relative to the term scale ||u_n|| (pass <= 1e-13); the relative-to-||r|| number is recorded next to it. The
    A v forms are not cancellations and keep the spec's 1e-12 relative criterion.
19. **Phase timers (D10 point 5)**: the worker has timed the step phases inside the timed runs from the start
    (block_until_ready at each phase boundary; the Krylov loops already synchronise with the host every iteration,
    because the MGS coefficients are pulled to the host, so the boundaries add no extra wait). D10 adds two phases:
    the outer-solve wall (so (d) = k x (M^-1 + A v + bookkeeping) is measured, bookkeeping = outer wall - M^-1 - A v in
    the loop) and the final M^-1 (delta = M^-1 y) separately. No separate timed pass was added; the closure check
    (sum of phases / t_step) is reported per row. The A v count in the loop includes the solver's cycle-end
    true-residual applications.
20. **Scope (D9-D11)**: the chains were stopped (results/STOP + scancel of 24593773/24593781 and their queued
    successors; the two entries in flight were lost and are simply not recorded) and restarted on the D11 plan.
    Recorded 1x/5x rows are context (context_D11); T1 rows out_of_scope_D10.
