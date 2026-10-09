# E6b deviations and implementation choices; decisions J1-J8 applied, plus E6's H1-H10 and E6 deviations 1-17

1. **Code** = copies of E6's modules (sha in code/PROVENANCE.txt). The two changes are configuration switches:
   pred = sbdf2 | ab2 and w4 = const | poly. The A1 ablation and the old-step comparisons therefore use the same code.
   E6's deployed code is never edited (J2/J3).
2. **W3b (a) table.** One printed value is a rounding slip: SBDF2 with the old W_4, r = 10, 30x, computed 6.7472
   (stable under a 200 000-point s grid), printed 6.8. The criterion is: agree at min(printed digits, 3), or within 1%,
   with every such entry listed in a_table_discrepancies (exactly one: relative difference 0.78%). All 29 other values
   agree at their printed digits. The s grid is 200 points on [0.005, 1]; this grid reproduces the table's near-1
   values exactly (1 - 0.99973 = 11 x 0.005^2).
3. **W3b (c) window tolerance** is rho <= 1 + 1e-9. This tolerance reproduces the spec's 0.05 at z_L = 0; with
   1e-12 the value is 0.017, recorded next to it. All five expected pairs are reproduced (0.054/2.981, 2.104/4.244,
   10.24/14.88, >40/>40, >40/>40).
4. **W3b (b) measured spectra.** Each case uses the spec's mode model with the measured endpoints:
   max over s of rho(s^2 z_L, s z_N,j), for each of the 10 Ritz values z_N,j of J_E and z_L the heat eigenvalue.
   This model is what the gate tests. The decoupled modes rho(0, z_N,j) and rho(z_L, 0) are reported next to it (the
   spec lists them under "what the model leaves out"). 30x = 1.5 x 20x (E5 D16). Missing spectra come from SPEC
   entries (J4: E2 power iteration on J_G plus a 60-step Arnoldi on J_E). A case without spectra fails the gate.
5. **P0 norm.** |u^P| / |u_ref| uses the E6 spec-2.9 norm (scales of u_n); the 2-norm ratio to |u_n| is recorded too.
6. **Execution** (coordinator, binding): the whole gate runs on ORCD. W0b and W3b run inside the CPU keeper job;
   SPEC, W1b, P0 and W2b run as a preemptable L40S job submitted by the keeper. The keeper starts the E6b production
   chains only after a recorded PASS and once E6's plan is exhausted (J3). After a FAIL it stops, and nothing else is
   planned.
7. **T6** reuses W0b (the weights do not depend on L) and re-runs W1 with the frozen L (T6W1); the T6 marches are
   gated on T6W1.
8. **T3 additions** are a separate entry per case and grid (T3X): the predictor error at 1x, 2x, 10x and 20x, and the
   old vs new one-step error at 1x and 2x, with the RK3 reference's own h/2 estimate.
