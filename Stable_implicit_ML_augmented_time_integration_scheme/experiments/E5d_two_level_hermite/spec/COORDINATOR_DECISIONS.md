# E5d coordinator decisions (2026-10-02). They override E5d_SPEC.md where they conflict and must be cited in the report.

E1. **Scheme switch.** E5d replaces the E5 §2 scheme for all remaining E5b and E5c runs AND for E5's remaining C2–C5/S4/S5. The old scheme survives only as the comparison column (its best configuration) at 20× on each case. E5's already-recorded rows are kept as they are.

E2. **Checks first.** Order: C1–C5 of the spec, plus C7 and C8 below, then C6 with the refined reference of E3. Interim report to main as soon as the checks are done, before any production timing.

E3. **C6 reference.** RK3 at h_RK3 has error O(h_RK3³), which is LARGER than this scheme's error at Δt = 1–4 × h_RK3. So for C6 the reference is RK3 at h_RK3/8, Richardson-corrected with p = 3, exactly as E3 does it. Record the reference's own error estimate (h_RK3/8 vs h_RK3/16 on one state). For the 20× production step errors, also record the estimated error of the RK3 reference (RK3 at h vs h/2 over the same span) next to each step error.

E4. **C7 (new; scalar, CPU only, cheap): linear amplification.**
- Model problem: u′ = λ_L u + λ_N u, with z_L = Δtλ_L ≤ 0 real (heat) and z_N = Δtλ_N complex (the N part). N^P is implicit through A; N_n and N_{n−1} are explicit; Ṅ and N̂⁽⁴⁾ come from the formulas with R = 0.
- Compute the amplification matrix of the 2-level step. Plot the stability region in the z_N plane for z_L ∈ {0, −5.5, −11, −22}.
- Mark each in-scope state's (z_L, z_N) at 10× and 20×, from E2/E4 eigenvalues or E5's power iteration.
- Steady response: for z_N = 0 and a constant forcing N, report the scheme's response in a stiff heat mode against the exact Δt·φ₁(z_L). Compare the N-weight R(z)·[Q(z) + (5/12 − 7z/60 + z²/30) + (−1/48 + z/120 − z²/240)] with (1 − e^{z})/(−z) at z_L ∈ {−5.5, −11, −22}.
- The coordinator's hand estimate at z = −22 is ≈ 315, against φ₁ ≈ 0.045. That growth is the integrating-factor (Lawson-type) structure, where the weights grow like z³. Confirm or correct it. Numbers only.

E5. **C8 (new): where the Ṅ and Hermite-rung terms are evaluated.**
- These terms are evaluated at u^P, not at u_{n+1}, and A does not linearize them.
- With the AB2 predictor, ‖u^P − u_{n+1}‖ = O(Δt³). So the (1/8)Δt²Ṅ term contributes an O(Δt⁵) local error, which caps the global order at 4 even when R is exact.
- Test: on the heater and the blast at 64³, measure the observed order over Δt = h_RK3 × {1, 2, 4} (reference as in E3) for:
  - (a) R = 0;
  - (b) R exact (E5 S5 nested AD);
  - (c) R exact plus Ṅ re-evaluated at u_{n+1} with a second solve.
- Report the three orders. No verdict.

E6. **Scope.** Same cases, grids and step order as E5b B7/B8. The configurations of the spec's §5, plus the old-scheme comparison column. M6 stays out. T1 stays out.

E7. **Infrastructure and rules** as in E5 D7.
