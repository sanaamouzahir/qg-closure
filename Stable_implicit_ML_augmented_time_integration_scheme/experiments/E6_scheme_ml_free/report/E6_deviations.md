# E6 deviations and implementation choices (and why); decisions H1-H10 applied

1. **Cases.** TGV_k2 = the E4 L4 output TGVr (lowest stiffness ratio for t > 0, the output E5 used). TGVr_128 is admitted
   through E5's recorded VSTEP verdict (E5 I13, entries/VSTEP__TGVr_128.json = pass). Heater Q1 at t ~ 0.6 = the E4 L7
   state Q1a. Blast = the E2 state B2 (t = 0.5).
2. **W1 state** ("one 64^3 state") = the heater Q1a_64, because it is heat-stiff and so exercises L and M_heat.
3. **FGMRES norm.** FGMRES runs on the system scaled by the spec-2.9 field weights (W A W^-1, W M^-1 W^-1, W G). Its
   relative tolerance tau_in is therefore measured in the spec's norm ("use the same norm everywhere"). delta = W^-1 Z~ y
   = Z y.
4. **One Horner pass per operator.** A v and G apply E and (EW_{n+1}) together in one degree-5 Horner pass (vecs_k =
   E_k v - dt W_k h). Each numerator is still one polynomial, never a product of two applications and never divided by E.
5. **W1 outer loop.** At dt = 1e-3 h_RK3 the stopping threshold eta e_est is below the round-off floor, so the outer
   loop always reaches its cap of 10. This is recorded. W1 is judged on what the spec states: the first FGMRES solve
   converges in at most 2 iterations; the agreement with one RK3 step, relative to |u_n|, is within
   max(dt^4 |u4|, 10 eps sum|terms of F|) (H3); and the L = 0 reduction holds.
6. **W0 grid and criterion.** |z| is log-spaced from 1e-3 to 1e3 (200 points), plus z = 0, -0.1, -1, -5, -22, -100 and
   -1000. "Agree to 3 digits" is applied at the digits each table entry prints (2 where printed so). "Bounded" means:
   the maximum over |z| >= 100 does not exceed the maximum over |z| <= 100; the tail is non-increasing; and
   |W(-1000)| <= |W(-100)|. The exact psi_m use 80-digit decimal arithmetic (no mpmath on ORCD, E5d incident),
   cross-checked against their series for |z| <= 1.
7. **Weights on ORCD** come from e6_weights.json (laptop sympy derivation, 40 digits). The json is re-checked against
   the spec table at every import (fail-loud).
8. **Warm-up step.** Every march first runs one untimed step (compilation) and discards it. Step 1 is then timed with
   compiled code.
9. **T2** is run at all three multiples per case and grid. The vector v for A v and M^-1 is the measured step's first
   delta. FGMRES bookkeeping per iteration = (solve wall - A time - M^-1 time) / iterations of the measured step.
   Sum check = isolated parts x the measured step's counts, against the measured step (same job).
10. **T3** re-marches the T1 configuration; it does not read T1 data. Truths: E1/E3 nested-AD ladder at u_ref(t_{n+1})
    (H1 primary). Secondary truth: a 7-point centred FD at spacing 4 h_RK3, with rational weights; the round-off
    estimate eps |N| / H^k is recorded, plus the same estimate times sum|w|. The blast's switch-cell count uses the E5f
    proxy (E5f deviation 1, one-sided 1e-7 vs central 1e-5). Tight reference: outer cap 50 (W2 too). M_heat tolerance
    test vector = G(u^0).
11. **Memory plan (H8c).** The raw Rusanov blocks are released after factorisation; the factor bytes are recorded per
    step. FGMRES(10) keeps V (11 vectors) and Z (10 vectors) on the device. A 128^3 smoke step per case gates that
    case's 128^3 entries.
12. **T4/T5 baselines** are not re-run: the "both" and baseline values are the T1 64^3 entries.
13. **T6 frozen L.** L v = [0, 0, 0, 0, K_P(v_E / (rho_n c_v))], with K_P the frozen-kappa (Picard) operator at u_n.
    With this L, M_heat is the exact inverse of E(dt L) up to the CG tolerance. The T6 W0 entry repeats W0 (the weights
    do not depend on L). T6 W1 uses this L. The T6 marches are gated on T6W0 and T6W1.
14. **Inner cap.** If FGMRES reaches its iteration cap (100; 300 in T4), the iterate delta = Z y is still applied, as
    the spec's "at most 100 iterations" implies, and the cap hit is recorded.
15. **H6** runs as 1-step marches (blast 64^3, 10x/20x/30x) inside the gate job (reported only). Phase-level
    finiteness and min rho, p, T (with location) are recorded at every step of every march.
16. **Energy drift.** The heater is an energy source, so total energy is not conserved for that case. The RK3
    reference's drift is recorded next to the scheme's.
17. **Two chains** (A, B) share the plan through claim files (E5 I12). A CPU keeper with a POOL lock resubmits missing
    chains.
