# Notes from the WebFetch of https://www.uhasselt.be/media/5cih5apo/up2402.pdf (Thenery Manikantan & Schütz, multi-step Hermite–Birkhoff predictor–corrector schemes)
- Predictor: y^[0] = y_n + Δt φ^[0] − (Δt²/2) φ̇^[0] (implicit second-order Taylor).
- Corrector k→k+1: y^[k+1] = y_n + Δt θ1 (φ^[k+1] − φ^[k]) − (Δt²/2) θ2 (φ̇^[k+1] − φ̇^[k]) + I(φ_{n+1−m},…,φ_n, φ^[k]),
  I = Δt Σ b_i^(1) ψ_i + Δt² Σ b_i^(2) ψ̇_i  (Hermite–Birkhoff quadrature on uniformly spaced nodes incl. the new one), k_max corrections.
- Constant coefficients; no operator-dependent weights; no variation of constants. Order q = 2(m+1): m=2 → order 6 (2S-HBPC(6)), m=3 → 8.
- 2S-HBPC(6): b^(1) = (11/240, 128/240, 101/240), b^(2) = (3/240, 40/240, −13/240); A(α) for θ2 ≥ 1.25868 (83.64° at θ1=1), up to 89.99° optimized; not A-stable.
- Fourth-order member is one-step 1S-HBPC(4) (from their refs [11]/[12]); no two-step fourth-order member.
- Tests: Dahlquist, y'=y, y'=−y^(−5/2), Pareschi–Russo (ε = 1, 1e-2, 1e-3), van der Pol (ε to 1e-5), viscous Burgers (8th-order FD, 200 elements).
- How φ̇ is computed in examples: not stated.
