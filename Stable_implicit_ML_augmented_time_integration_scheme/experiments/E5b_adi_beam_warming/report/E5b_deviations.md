# E5b deviations from E5b_SPEC.md (and why); decisions B1-B10 are applied as written

1. **Line solver.** Cyclic banded systems of half-bandwidth p are regrouped into block-tridiagonal systems with block
   size p (N divisible by p) and solved by block Thomas on the non-cyclic part plus a Woodbury correction for the two
   corner blocks (rank 2p); the 5x5-block flow lines use the same solver (q = 5). No pivoting: the factors are
   diagonally dominant (heat: I - c dt L_d with c > 0; flow: diag block (1 + 3/8 dt (lam_{i+1/2} + lam_{i-1/2})/(2 dx)) I
   for Rusanov). The algebra is self-tested against dense solves (entry E5b|SELFTEST) before P1-P4.
2. **H2 heat lines** are the frozen-kappa 2nd-order operator kappa_f(T_n) (face interpolation of the code) with the
   2-point face gradient; no kappa' (Newton) term. H4 is the exact directional Newton operator (B6).
3. **H4 band.** The code's 4-point face gradient gives a 5-point (pentadiagonal) directional operator including the
   kappa'(T) term; its band is extracted by 8-colour probing with the exact directional JVP (P1 checks the extracted
   band against the operator and the sum over d against the five-field heat JVP).
4. **Directional heat factor order.** H = prod_i prod_d (I - gamma_i dt L_d) with d = x, y, z inside each factor;
   H^-1 applies (factor 1: x, y, z), (factor 2: x, y, z), ... in that order (the inverse of the product as written).
5. **HLLC signal speeds**: Einfeldt (Roe-average) estimates S_L = min(u_L - c_L, u~ - c~), S_R = max(u_R + c_R,
   u~ + c~), contact speed from Toro; used only inside the preconditioner (spec 7).
6. **Coupling term of the directional heat factors**: z_rho,m = b_rho,m and the energy row's right side
   b_E - dt q(dt L_d) c0_d, c0_d = (L_d [b_rho, b_m, 0])_E = K_d(T'(u_n)(b_rho, b_m, 0)) (E5 D1.6 applied per direction).
7. **M7-heat-only** is run for each heat variant (a, b, c) x (H4, H2); **M7-flow-only** for each flux (B5).
8. **M7-HF** (B1) on the first two cases at 20x for M7a and M7b with H4 and both fluxes.
9. **E5 reference**: E5's best C1 entry at the same multiple among M2/M3 with the energy-row CG + diagonal inner solver
   (exact or Picard family), by t_step.
10. **Marched sequence**: the first step's timing includes compilation (noted per entry); the error is the global
   error against RK3 at h_RK3 marched to the same times.
