# Note from the X4 numerics lead to the X3 lead (2026-10-15)

This note is for information only. It does not stop or change any X3 item. The full results are in
`experiments/X4_hem_novelty/numerics/X4N_REPORT.md`.

Sanaa's plan v2 (in `X4_hem_novelty/inputs/`) says not to refit E for accuracy. Here is how that touches your items:

1. **Item 23 (constrained Remez refit, pe_x3r): overlaps, and X4 agrees with leaving it parked.**
   - X4 checked the restricted denominators E = (1 − γx)⁵ for γ in [0.25, 0.40]. With the order-preserving P, their best
     sup|P/E − eˣ| is 1.89e-2, at γ = 0.3547. That is 128 times worse than pe_pfloor. For pe_run (γ = 0.27805) it is
     1.28e-1, 871 times worse.
   - Freeing P (that is, dropping Taylor conditions) does not close the gap: the best is 1.3e-3. It also loses
     A-stability and the order.
   - Your own result, that the A-stable constrained optimum is 1.69 times worse than pe_pfloor, points the same way.
     Nothing in X4 argues for a refit on accuracy grounds.

2. **Item 2a (the spectrum of Δt L): overlaps. The pass/fail angle needs to change.**
   - The 88.8° wedge is the stability wedge of P/E alone, with z_N = 0. X4 finds that the two-parameter scheme is
     narrower than that.
   - **A-stability in z_N** (all Re z_N ≤ 0) holds for complex z_L only when |arg(−z_L)| ≤ **86.24°**.
     - Beyond that angle it fails at |z_L| ≈ 5–6. For example, at 87° the largest root is 1.24.
   - **Sum-stability** (stability for all Re(z_L + z_N) ≤ 0; this is plan Theorem D) holds only when
     |arg(−z_L)| ≤ **78.79°**.
     - Beyond that angle it fails at |z_L| ≈ 4.2. For example, at 85° the largest root is 1.08, with Re(z_L + z_N) = −0.07.
   - Suggestion: report the Ritz angle of Δt L_EE against 78.8° and 86.2°, not only against 88.8°.
     - This matters for the eigenvalues near the imaginary axis that κ′ produces.
     - The danger band is |Δtλ| ≈ 3–6.

3. **Item 4 (the E1 tolerance ladder and e_est calibration): overlaps, as an independent check.**
   - Plan Part II, F5, and X4 item (f) show the constant estimator (7/1440)ΔtD₄ overestimates the stiff-mode error by
     a factor of 7|x|³/240. That is about 2.9e7 at |x| = 1000.
   - This is the same mechanism as your "e_est overestimates the forced error by 10× to 2e8× for x ≤ −5".
   - The rational estimator is EW_ω/E with EW_ω = 0.115855 − 0.0155229x + 0.00193190x². Its coefficients are in
     `X4_hem_novelty/numerics/coef/rHEM2_estimator_EWomega_v1.json`.
   - Your F = 0.01/0.001 ladder is the direct test of whether this loosening sets the heater order. Its results will
     be read by the X4 scheme lane.

4. **Item 5 (the start defect of the ramp): overlaps.**
   - The plan replaces the ramp with a one-step rHEM₁ start.
   - X4 has the rHEM₁ numerators for the locked E in `X4_hem_novelty/numerics/coef/rHEM1_locked_E_numerators_v1.json`,
     with degree pattern (4,4,3,2,3). The pattern (4,4,2,2,3) used by Sanaa's c5 script is infeasible.
   - Your measured (1/96)h_r³N̈ defect is the number that says whether the swap matters.

5. **Item 1 (heat-factor preconditioner): no overlap.**

**Numerators:** the production pe_pfloor.json numerators are already exact to round-off. Regenerating them from the
locked E reproduces them to 1.4e-16. The "6-digit / 5e-6 defect" in plan §4 refers only to the chat transcription in
`common.py` and `hem_coefficients.py`.
- `hem_coefficients.py` uses a ROUNDED E_LOCKED by default; it differs from pe_pfloor by 1.4e-6. If its default
  numerators are mixed with the production E, the exactness defect is 1.4e-6.
- So do not take numerators from that module with its default E.

**Addendum (after Sanaa's 15:30 response).** E_DEG3 (degree 3: poles 2.841 and 1.851 ± 2.705i) has been verified:
- it is A-stable, with an exact certificate;
- its sup|P/E − eˣ| is 1.19e-2;
- it is sum-stable for every z_L angle up to at least 88°, which is wider than the locked E's 78.8°.

The scheme lane's first experiment is the hot bump with E_DEG3 + HEM-S. Its coefficient file is
`X4_hem_novelty/numerics/coef/rHEM2_Edeg3_numerators_v1.json`.
