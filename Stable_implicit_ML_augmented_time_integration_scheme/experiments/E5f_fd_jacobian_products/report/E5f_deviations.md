# E5f deviations (and why); decisions G1-G7 applied, plus E5 D16/D17

1. **G3 switch count**: JAX-Fluids does not expose its per-cell limiter flags or WENO weights without modification
   (forbidden); the recorded proxy counts cells where the one-sided (1e-7) and central (1e-5) differences disagree by
   more than 100 x eps_mach max|f^P| / h (a non-smooth response inside the difference stencil).
2. **F3 differences**: (b) one-sided eps 1e-7; (c) one-sided eps 1e-7 and central eps 1e-5 (the F1 sweep covers all eps).
3. **F4** uses the E5e S1 march machinery with 100 steps at 20x.
