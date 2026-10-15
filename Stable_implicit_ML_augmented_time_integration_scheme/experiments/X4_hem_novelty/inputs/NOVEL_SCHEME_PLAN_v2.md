Transcribed from Sanaa's chat paste 2026-10-15 (not in zip)

# Turning the implicit-slope scheme into a novel method: plan v2

Date: 15 October 2026. Everything marked [computed] was verified with scripts c1–c6; everything marked [to prove] is a theorem the paper still has to write out. Nothing here changes the step you run; it changes what the step is called, what is proved about it, and three solver-level pieces (start, error estimate, step control).

## 0. Short version
The scheme is a Hermite exponential multistep (HEM) method: variation-of-constants with the nonlinear part interpolated by the cubic Hermite polynomial through N_{n-1}, N_n, N_{n+1}, Ṅ_{n+1}, realised with rational functions sharing one denominator E. Three properties:
1. Second-order stiff accuracy (SOSA): stiff limit reproduces the slow manifold to two terms, u → −L⁻¹N − L⁻²Ṅ, exactly, for every step size and history. No values-only exponential multistep method does. Order-reduction term O(h⁴ε²) instead of O(h⁴ε), ε = 1/|hλ|. [computed, to prove]
2. Decoupled design: given E, strict accuracy of order 4 plus order 4 at x=0 determine every other coefficient uniquely; accuracy on smooth solutions is independent of E to within 1%. [computed]
3. Unconditional stability in the part not in L: for every real z_L ≤ 0 the scheme is A-stable in z_N. [computed, to prove]
Four additions: embedded stiffness-consistent error estimator from the free Ṅ_n (replaces 7/1440), one-step HEM start (replaces the ramp), variable-step weights, Kirchhoff-form L (reduces the κ' defect). Order-4 base formula is Enright's; by Daniel–Moore (Wanner–Hairer–Nørsett 1978) 4 is maximal for A-stable two-derivative methods.

## 1. Literature positioning
- Thenery Manikantan & Schütz 2024 (multi-step Hermite–Birkhoff predictor–corrector): multistep + second derivatives; two-step order-6 member using φ̇ at all nodes; A(α) up to 89.99°. Constant coefficients, no hL dependence, no stiff-limit property, no VOC. Closest constant-coefficient relative.
- Dallerit & Tokman 2025 (BIT), stiffness-resilient exponential integrators, φ-order conditions [abstracts only]: values of N only, explicit in N (from abstracts); must check whether their φ-conditions coincide with our strict accuracy. Weakest flank; read in full before submission.
- Thenery Manikantan, Partzsch, Schütz & Speck 2026 multi-derivative SDC: chord/preconditioner discussion.
- Schütz, Ishimwe, Moradi & Thenery Manikantan 2026 multirate multiderivative: comparator rationale.
- Eghbaljoo, Hojjati & Abdi 2024; two second-derivative peer papers 2025–26: read coefficient tables before claiming.
- Tan, Aslam & Bertozzi 2025 RKL/RKG: monotonicity proof; RKL2 mandatory comparator.
- Enright 1974; Cash 1981; Liniger–Willoughby 1970; Sanz-Serna 1981; Brenner–Crouzeix–Thomée 1982: classical ancestry.

## 2. Computed today
C1 Stiff-limit structure: for any VOC multistep method with interpolant p(s), as x = hλ → −∞, u_{n+1} → −Σ_{m≥0} h p^{(m)}(1)/x^{m+1}. The exact slow manifold is −Σ N^{(m)}/λ^{m+1}; the m-th term is reproduced exactly iff p^{(m)}(1) = h^m N^{(m)}(t_{n+1}). Cubic Hermite: p(1)=N, p'(1)=hṄ exactly; p''(1) = h²N̈ + O(h⁴N⁽⁴⁾). AM4 values-only: p'(1) − hṄ = h⁴N⁽⁴⁾/4. [exact arithmetic]
C2 Prothero–Robinson u' = λ_L u + λ_N(u−g) + g' − λ_L g. Stiffness in N (λ_L=0): AM3/AM4 explode; Hermite stable, error falls as ε² (×87, ×98 per decade). Stiffness in L (λ_L=−1e3): Hermite error ≈ h⁴g⁽⁴⁾ε²/6, AM4 ≈ h⁴g⁽⁴⁾ε/4; predicted ratio (2/3)ε = 1/75, measured 1/70. With exact numerators the rational scheme reproduces exact-φ to three digits.
C3 Construction: given E (degree 5) and degree pattern (P_4, EW_{n+1}^(4), EW_n^(3), EW_{n-1}^(2), EW_d^(3)), exactness on cubics for every x leaves a one-parameter family; adding order 4 at x=0 makes it unique = documented set to 2e-6. One degree lower infeasible.
C4 Principal error on u=t⁴: rational/exact ratio 0.993–1.009 for x ∈ [−1e4, 0]. Restricted E=(1−γx)⁵, γ ≥ 0.25: A-stable in L (max|P/E(iy)| = 1.0000), transient fit 100× worse, accuracy within 1.3–3× of exact. Two-parameter stability: for z_L ∈ {0, −0.1, …, −1e4} real, A(90°) in z_N; max root modulus 1.000, 0.907, 0.482, 0.211, 0.056, … Embedded estimator weight W_ω(x) = ∫₀¹ e^{x(1−s)}(s+1)s(s−1)² ds: 7/60 at x=0 (Enright's 7/1440), −4/x³ asymptotically.
C5 One-step HEM (N_0, Ṅ_0, N_1, Ṅ_1): at x=0 u_1 = u_0 + (h/2)(N_0+N_1) + (h²/12)(Ṅ_0 − Ṅ_1), Obreshkov/Padé(2,2), A-stable, order 4, SOSA; numerators unique with pattern (P_4, EW_1^(4), EW_0^(3), EW_d0^(2), EW_d1^(3)). Variable step (nodes −ω, 0, 1, derivative at 1): x=0 weights for ω = 1/2, 1, 2: (−2/27, 1/2, 31/54, −1/9), (−1/48, 5/12, 29/48, −1/8), (−1/216, 3/8, 17/27, −5/36); SOSA for every ω; numerators a scalar 21×25 solve per step ratio.
C6 1-D mirror u_t = (u³u_x)_x + s, L rebuilt each step, Newton: at h|λ_max| = 75, 38, 19, 9.4, 4.7: Hermite 1.0e-5 → 4.9e-10 (order → 3.8), AM4 7.1e-5 → 2.6e-9; Hermite 5–7× more accurate; rational matches to three digits.

## 3. The method
HEM₂: u_{n+1} = e^x u_n + h[W_{n−1}(x)N_{n−1} + W_n(x)N_n + W_{n+1}(x)N(u_{n+1})] + h² W_d(x) Ṅ(u_{n+1}), x = hL_n, Ṅ = (J − L_n)f, history re-formed with L_n. rHEM₂ replaces e^x, W by P/E, EW/E (C3).
Thm 1 (SOSA): (a) stiff limit −Σ h p^{(m)}(1)/x^{m+1}; (b) HEM₂ reproduces first two slow-manifold terms exactly; values-only defect c h³N⁽⁴⁾/λ²; (c) PR global error C₁h⁴ + C₂h⁴ε² vs C₁'h⁴ + C₂'h⁴ε for AM4 [to prove via e_{n+1} = R(z)e_n + δ_n].
Thm 2 (construction/decoupling): numerators unique given E by strict accuracy order 4 + order 4 at x=0 (BCT strict accuracy transposed to two steps with Hermite data); principal error = HEM₂'s plus term bounded by rational mismatch on the quartic remainder.
Thm 3 (two-parameter stability): for every real z_L ≤ 0, rHEM₂ with locked E is A-stable in z_N, spectral radius decreasing in |z_L| [grids; proof: z_L=0 Enright Table 2; z_L<0 root locus of the quadratic]. Off-axis in z_L: A(88.8°).
Prop 4 (maximality): A-stable two-step with N, Ṅ has order ≤ 4 (Daniel–Moore).
Prop 5 (embedded estimator): Ṅ_n free; quartic Hermite–Birkhoff through same data + Ṅ_n differs from cubic by α ω₃(s), ω₃ = (s+1)s(s−1)², α = hṄ_n − p₃'(0); leading local error h W_ω(x) α. At x=0 = (7/1440) h D₄; decays 4/x³ on stiff modes. Realise W_ω = EW_ω/E.
Prop 6 (self-starting): one HEM₁ step supplies (u_1, N_1, Ṅ_1); ramp and its (1/96)h_r³N̈ start defect disappear.
Prop 7 (variable step): Hermite basis on (−ω, 0, 1, 1'); SOSA for every ω.
Prop 8 (conservation): with 1ᵀL = 0, 1ᵀr(hL)v = 1ᵀv; conserves mass, momentum, total energy [check 1ᵀL=0 for the energy-row L].
Kirchhoff form: κ = κ₀Tⁿ, ∇·(κ∇T) = ∇²Φ, Φ = κ₀T^{n+1}/(n+1).

## 4. Changes to the locked scheme
- E and numerators: keep E; regenerate numerators in double precision from C3 (6-digit values cost 5e-6 relative exactness).
- A-stability in L: only if measured ΔtL spectrum leaves the 88.8° wedge; then add |P/E(iy)| ≤ 1 to Remez.
- Error estimate: replace (7/1440)hD₄ by Prop 5.
- Start: replace ramp by one HEM₁ step.
- Step control: Prop 7 + 5, after the lock.
- L: Kirchhoff form optional, after a 1-D check.
- pe_run vs pe_pfloor is now cost-vs-transient; HEM₁ start may make pe_run viable on the hot bump.

## 5. Lane specs
1. Numerics: (a) double-precision numerators from locked E via c3_strict.solve_numerators_full; (b) same for HEM₁ (c5, pattern (4,4,3,2,3)); (c) EW_ω for the estimator; (d) verify Thm 3 on full two-parameter grid incl. complex z_L within 88.8°; (e) restricted-denominator sweep γ ∈ [0.25, 0.4] with Remez P for pe_run, max|P/E| on negative and imaginary axes.
2. Scheme: HEM₁ start in code; embedded estimator; rerun hot bump at 200–1000 with pe_run + HEM₁ start.
3. Analysis: Thm 1(c) PR proof; Thm 3 root-locus proof; semilinear convergence statement (Hochbruck–Ostermann with implicit term); Dallerit–Tokman comparison.

## 6. Paper outline / claims
Claims that survive: the family, SOSA and PR theorem, decoupled construction, A-stability in z_N for all z_L, estimator, self-start, conservation, application and benchmark. Avoid: "new class", unqualified "exponential integrator", "A-stable" in L (say A(88.8°)), "order 4 uniformly in stiffness", unqualified "minimax", "15× from optimal" (withdrawn; constrained optimum 1.13e-4).

## 7. Open items
Dallerit–Tokman 2025 full text (highest priority); Thm 1(c) in the semilinear setting; κ' and the spectrum of L; the strong heater at first order (upstream; factor ladder is the test); conservation with energy-row L.
