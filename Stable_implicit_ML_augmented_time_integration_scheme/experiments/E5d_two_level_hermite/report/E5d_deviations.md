# E5d deviations (and why); decisions E1-E7 applied, plus E5 D14-D17

1. **C1 (L = 0)** verifies the linearised two-step formula: with L = 0 the step solves A delta = r with A linearising
   N_{n+1} about u^P, so u_{n+1} satisfies the step-7 formula with N_{n+1} -> N^P + f'(u^P)(u_{n+1} - u^P).
2. **e_est for the stopping rule** uses the P-multiplied form ||P(X) dt^5 d(X) N4|| (the size of that term in r); both
   forms are recorded (spec 3.9).
3. **R exact (C8)** = 4 f''[u1,u3] + 3 f''[u2,u2] + 6 f'''[u1,u1,u2] + f''''[u1^4] at u^P: the 4 f''[u1,u3] term is kept
   because u3 is not zero in this scheme (it vanished in E5's three-level scheme).
4. **C8 (c)** re-evaluates Ndot at u_{n+1} (J at u_{n+1}) and recomputes everything that depends on it (rungs, N4, R);
   A stays linearised at u^P; second solve as the spec says.
5. **Orders (C6, C8)** are slopes of the one-step error over dt = h_RK3 x (1, 2, 4), with the E3 refined reference
   (RK3 at h/8, Richardson p = 3 with h/4; history u_n from the same refined march). C6 passes at slope >= 3.8.
6. **M8c** uses E5's energy-row reduction with CG + diagonal at inner tolerance 1e-3 on the exact (Newton) factor
   (near-symmetric, E5 D2 asymmetry 1e-7 to 1e-5); inner stalls are recorded.
7. **Two full JVPs** (slope g and the top rung) are sequential (u4 depends on g); their times are recorded separately;
   batching variants are E5e D1.
8. **C7** markers use E2/E4 eigenvalue entries at 10x/20x (z_N = largest-|z| Ritz value of J_E); states without an
   entry are listed as missing; markers sit on the panel with the nearest z_L (exact rho per state in the table).
9. **KVAL (E5e F6 validation) uses M8b**: the pre-launch smoke test (H1_64, 20x) showed M8a (ADI heat x flow factor)
   stagnating in restarted FGMRES/GCR at a true residual of ~2.6e-4 (3000-iteration cap), while M8b converged in 24
   iterations; a solver validation needs a system that converges.
10. **Outer-iteration cap 600** for every E5d/E5e/E5f solve (was 3000): bounds the cost of stagnating configurations
    (M8a measured ~0.1 s per iteration at 64^3); a capped solve is recorded not_converged with its true residual.
11. **ORCD-side smoke checks** (E5d|SMK..., E5d|SMKF...): every code path not exercised by the pre-launch smoke test
    (E5e marches and variants, D1, D3, S2, E5f F1/F2, DMARCH) runs once at minimal size inside the checks group; its
    stages run only if it passed, otherwise their entries are recorded not_run:blocked_by_check (E5 I17).
12. **Marches stop at the first unconverged solve** (status solve_failed, with the step and the residual): keeps the
    F5 default as decided while bounding the cost if M8a stagnates on a case.
13. **P4 gate split by flux**: P4-HLLC failed in the smoke test (2.6e-4 per-cell after excluding switch cells); HLLC
    configurations are gated on P4-HLLC only, Rusanov ones on P4-Rusanov only.
