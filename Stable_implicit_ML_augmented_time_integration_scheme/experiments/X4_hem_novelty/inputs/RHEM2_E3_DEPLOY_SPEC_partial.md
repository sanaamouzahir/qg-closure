# rHEM₂(E₃) — deployment specification for the 3-D lanes

Sanaa chat 2026-10-15 ~20:15, TRUNCATED at §4 step 3; full text pending

---BEGIN PARTIAL SPEC---
§0 Two-step fourth-order integrator for u' = f(u,t), stiff linear part L (conduction Jacobian) split off: N(u) = f(u) − Lu. Implicit in N (one Newton solve per step, normally one correction); L through rational matrix functions with single cubic denominator E(x) = 1 − (11/16)x + (5/24)x² − (1/32)x³, x = ΔtL; every matrix function = one real + one complex-pair shifted heat solve: solves of (I − γΔtL)w = v for three fixed complex γ. No φ-functions, no Krylov exponentials. Stability: zero-stable for every x; strict sum-stability for E₃ on the complex half-plane (Theorem D‴). 1-D cost at equal error ties ETDRK4/ROS3P, ahead of BDF4, SDIRK3, exprb43, exp-AM4.
§1 W-form (IMPLEMENT THIS; the E-form must not be implemented, cond ~|x|³, fails at |x| ≳ 10³):
u_{n+1} − Δt W₁(X)N(u_{n+1}) − Δt² W_d(X)Ṅ(u_{n+1}) = (P/E)(X)u_n + Δt W₀(X)N_n + Δt W₋₁(X)N_{n−1};
X = ΔtL, W_* = EW_*/E, N(u) = f(u,t) − Lu, Ṅ(u) = J(u)f(u) + f_t(u) − Lf(u).
Every weighted vector is formed as E(X)⁻¹[Σ EW_*(X)v_*] = one Horner pass of L-applications + ONE partial-fraction action (3 solves).
§2 Coefficients, increasing powers: E [1, −11/16, 5/24, −1/32]; P [1, 5/16, 1/48]; EW₁ [29/48, −5/24, 1/32]; EW₀ [5/12, 1/48]; EW₋₁ [−1/48]; EW_d [−1/8, 1/32]; EW_ω [7/48].
Partial fractions 1/E = Σ A_k/(x − ρ_k), A_k = 1/E'(ρ_k):
k=1: ρ 2.885665842, A −3.762201808, γ = 1/ρ 0.346540471, c = −A/ρ 1.303755193;
k=2: ρ 1.890500411 + 2.741405338i, A 1.881100904 − 0.682863844i, γ 0.170479758 − 0.247211868i, c −0.151877595 + 0.581444933i;
k=3: conjugates.
E(X)⁻¹v = c₁(I − γ₁ΔtL)⁻¹v + 2Re[c₂(I − γ₂ΔtL)⁻¹v].
Identity-cell checks: 1/E(−3) = 0.172972973 = Σ A_k/(−3 − ρ_k); at x = 0, W₁ = 29/48, W₀ = 5/12, W₋₁ = −1/48, W_d = −1/8, P/E = 1, which reduces to Enright k=2: u_{n+1} = u_n + Δt(29/48 f_{n+1} + 5/12 f_n − 1/48 f_{n−1}) − (Δt²/8)f'_{n+1} (benchmark |diff| = 5e-15); large |x|: W₁ → −1/x, W_d → −1/x, P/E → −2/(3x).
§3 The 1/E action and the multigrid:
(1) Multigrid as a SOLVER, not a preconditioner: a fixed linear operator inside the Newton tangent; converge every shifted solve to rel. residual ≤ 1e-10 and count the V-cycles; if more than about 8, switch to FGMRES with a fixed cycle count and re-check identity cell (c) (errors match to 3 digits).
(2) Complex shift: (a) the same V-cycle in complex128 (I − γΔtL, Re γ > 0, L ≤ 0 ⇒ eigenvalues with Re ≥ 1; damped Jacobi/GS smoothers and coarse correction unchanged), recommended; or (b) the real block form solved by GMRES preconditioned with two real-shift V-cycles. Measure and report the V-cycle counts.
(3) Variable coefficients: L = ∂(conduction)/∂u at the PREDICTED state (κ = u³ varies 64× over the hot spot); multigrid takes the frozen-coefficient operator of the current step, rebuilt once per step after the predictor (§4 step 5).
Per step: 1 action (predictor) + 1 (residual) + k (Krylov, k ≈ 4–6 with L at the predictor) + 1 (error estimate) ≈ 8 actions ≈ 24 solve-equivalents; the 1-D heater at Δt = T/32 measured 25.5 solves per step.
§4 The step (constant Δt). State: u_n, u_{n−1}; cached f_n, f_{n−1}; cached (Jf + f_t)_n; e_prev; crate (init 1.0).
1 L ← L(u_n); X-apply(v) := Δt·L·v
2 N_n ← f_n − Lu_n; N_{n−1} ← f_{n−1} − Lu_{n−1}; Ṅ_n ← (Jf + f_t)_n − Lf_n
3 r ← P(X)u_n + Δt EW₀(X)N_n + Δt EW₋₁(X)N_{n−1} (combine the vectors by power of X, then Horner)
[TRUNCATED HERE]
---END PARTIAL SPEC---
