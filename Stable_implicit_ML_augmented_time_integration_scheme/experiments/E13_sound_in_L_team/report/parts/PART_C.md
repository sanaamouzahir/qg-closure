# PART_C: moving gas (scalar model + 1D prototype, laptop)

Status: in progress. Code `code/C/`, numbers `results/C/`. Python 3.12 numpy/scipy, float64.
All marches after 2026-10-07 ~16:00 use the USER RULING stop rule (`code/tools/stop_rule.RulingRule`); anything made
before it is labelled "old stop rule (pre-ruling)".

Conventions for the run records (1D, periodic domain [0, 1]):
- Δx = 1/N. y = c·σ₆(16 cells)·Δt/Δx with σ₆(16 cells) = 0.3927, so acoustic CFL = cΔt/Δx = y/0.3927.
- h_RK3 = 0.9·Δx/(|u| + c) (the 3D convention 0.9Δx/c_max applied to the fastest 1D wave), so
  M = Δt/h_RK3 = acoustic CFL·(1 + Mach)/0.9.
- Gas: γ = 5/3, ρ = 1, p = 0.6, c = 1 unless stated.

## C5. Unreconciled item U5 (sound against a Mach-0.3 flow, y = 2, relaxed weights)

1. **Task name.** Modal decomposition of the counter-flow wave march.
2. **What it is.** E9 measured a per-step amplitude ratio 0.9713 against a linear prediction of 0.9608 (1.1% apart) and
   called it a mode-mixing transient. Here the march runs 80 steps. Every step, the Fourier vector of the wave's bin
   (both time levels, 6 numbers) is projected onto the eigenvectors of the 6×6 companion matrix (the linear
   prediction). Each mode's ratio is compared with its eigenvalue.
3. **Goal.** Prove or refute the transient explanation.
4. **Scheme.** As digest "Solver steps", relaxed weights, L = L_ac at rest, G with WENO5-Z weights frozen at u_n,
   floored norm, production caps and tolerances. Old stop rule (pre-ruling); every frozen-arm step stopped on the
   1e-6 clause (80 of 80), so the ruled rule gives the identical march.
5. **Test problem.** 1D sound wave, 16 cells per wavelength, N = 64, amplitude 1e-4, travelling against a uniform
   Mach-0.3 flow.
6. **Δt.** y = 2, acoustic CFL 5.09, convective CFL 1.53, Doppler |z_N| = 0.6.
7. **Comparison methods.** (i) the E9 companion matrix (J from the FD of f, L-hat from L_ac); (ii) the same companion
   plus the term found here (below); (iii) control arm: option B weights, same flux.
8. **Measurement.** Per-mode ratios |a_j(n+1)/a_j(n)|, steps 6–20 and 21–80; norm ratio of the bin, steps 6–20.
9. **Results.**

   | arm | measured norm ratio, steps 6–20 / 21–40 / 41–80 | E9 companion | companion + L(u_n)U term |
   |---|---|---|---|
   | frozen WENO5-Z, relaxed | 0.97131 / 0.97275 / 0.97097 | 0.96079 / 0.96265 / 0.96063 | 0.97130 (steps 6–20) |
   | linear-weight flux, relaxed | 0.97136 / 0.97270 / 0.97099 | same | same |
   | linear-weight flux, option B (control) | 1.03474 (steps 6–20), nonfinite at step 48 | 1.03474 | 1.03474 (term is zero) |

   Dominant mode = the counter-flow sound wave. Its initial coefficient is 8.0e-3; the next three (9.5e-4, 6.4e-4,
   3.8e-4) belong to eigenvalues with |ξ| ≤ 0.011 (history roots, gone after one step). So the steps 6–20 window is
   already a single mode in the prediction.

   | quantity | value |
   |---|---|
   | E9 companion eigenvalue | 0.14234 + 0.95073i, |ξ| = 0.96133 |
   | measured per-mode ratio, steps 6–20 / 21–80 | 0.97161 / 0.97163 (std 4.6e-4 over steps 21–80) |
   | extended companion eigenvalue | 0.15460 + 0.95924i, |ξ| = 0.97161 |

   The per-mode ratio is constant over 80 steps. There is no transient: the march runs a different linear map.

   **Cause.** The step rebuilds L at u_n and applies it to the full state u, not to a perturbation. In a moving gas
   L(u_n)·U_bg = −m_bg·D h(u_n) ≠ 0, and it is first order in the wave amplitude. Linearising the step therefore gives
   an extra term −q(X)·Δt·K·δ_n on the right side, with K δ = d/dε [L(U+εδ) U] and

   q(x) = (E(x) − P(x))/x + n_{n+1}(x) + n_n(x) + n_{n−1}(x).

   The m = 0 order conditions make q₀…q₃ = 0. Option B also has q₄ = 0 exactly (its n_{n+1} x⁴ coefficient is γ_E⁵),
   so q ≡ 0 and the term vanishes: this is why the E9 companion matched option B to 4–5 digits. The relaxed set has
   q₄ = −6.99e-3 (this is its m = 0 residual of order 4, the "no spare order" of digest A5). Meaning of q ≡ 0: a state
   with f(U) = 0 stays exactly steady, whatever L·U is. The relaxed weights lose that property.
10. **Verdict.** U5 resolved. The 1.1% gap is a missing term in the linear prediction, not a transient. With the term,
    prediction and march agree to 7e-6 (per-mode) and 1e-5 (norm ratio). Consequences: (a) the relaxed weights carry a
    steady-state defect q₄X⁵/E(X) acting on L·u; at large acoustic CFL |x⁴/E(x)| reaches ~36 on the imaginary axis,
    so the defect is up to ~0.25·Δt·L·u per step on stiff modes; (b) every later prediction in this part uses the
    extended companion; (c) new weight searches (C2) report q and have a variant with q ≡ 0 imposed.

    **Run record.** Case: sound wave against a uniform Mach-0.3 flow, 16 cells per wavelength, amplitude 1e-4.
    Scheme: implicit-slope step, sound in L at rest, relaxed weights (control: option B), frozen-at-u_n WENO5-Z
    residual (second arm: linear-weight flux), floored norm, chord + FGMRES(10) with M = five elimination factors,
    τ_in 1e-3, caps 10/100, τ_cg 1e-3, τ_P 1e-3. Δt: y = 2, acoustic CFL 5.09, M = 7.36. Δx = 1/64. t₀ = 0 → T = 6.37
    (80 steps; control went nonfinite at step 48). Why: U5. What it does: projects each step on the companion's
    eigenvectors. Criterion: per-mode ratio constant (no transient) and equal to an eigenvalue. Result: constant at
    0.97161; equals the extended companion's eigenvalue to 7e-6. Code `code/C/c5_u5.py`, data `results/C/c5_u5.json`.

## C1a. Linear limits in moving gas over ALL grid modes (relaxed weights and option B)

1. **Task name.** All-wavenumber linear stability and inner-operator definiteness of the at-rest-L step in a uniform
   moving gas.
2. **What it is.** E9 judged the moving-gas limits on one mode: the 16-cell wave (and the scalar model at its Doppler
   point). A real flow carries every wavenumber. Here the exact 3×3 Fourier symbols of the 1D discretisation
   (J from the linear-weight flux, L-hat from L_ac at rest, K from the L(u_n)·U term of C5) are built for all 32 bins
   of N = 64, and the step's 6×6 companion matrix and the preconditioned chord symbol A(k)·M(k)⁻¹ are evaluated per bin.
3. **Goal.** The acoustic-CFL limit as a function of Mach, and which limit it is.
4. **Scheme.** Digest "Solver steps" (relaxed set, or option B), L = L_ac at rest. The chord symbol
   A = E(X) − n₁(X)Z_N − n_d(X)Z_N Z_J and M = E(X) are exact on Fourier symbols.
5. **Test problem.** Uniform gas ρ = 1, p = 0.6, c = 1, velocity Mach·c; all bins k = 1…32 of N = 64; both acoustic
   families and the entropy mode are in every 3×3 symbol (so "with" and "against" the flow are both covered).
6. **Δt.** y = c·σ₆(16 cells)·Δt/Δx (the 16-cell wave's y, as in E9), y = 0.1 … 25; acoustic CFL = y/0.3927;
   convective CFL = Mach·acoustic CFL.
7. **Comparison methods.** Scalar ρ at the 16-cell Doppler point (z_L = iy, z_N = −i·Mach·y), the 16-cell companion
   (what E9 used), with and without the K term. Checks: at rest, Re μ = 0 at acoustic CFL 15.9 (relaxed) and 8.4
   (option B), matching E9's 15.6 and 8.3; option B 16-cell bin unstable from y = 0.6 at Mach 0.3 (E9 measured 1.0001
   at y = 0.7).
8. **Measurement.** First y on the grid where: companion ρ > 1 + 1e-6 (16-cell bin / any bin), min Re eig(A M⁻¹) ≤ 0
   (inner operator indefinite in some bin), min eig of the Hermitian part ≤ 0 (numerical range touches 0). Population:
   all 32 bins.
9. **Results.** y (acoustic CFL in brackets); "–" = not reached for y ≤ 25.

   Relaxed weights:

   | Mach | scalar ρ > 1 (16-cell Doppler) | 16-cell bin ρ > 1 | any bin ρ > 1 | inner op. indefinite | numerical range ∋ 0 |
   |---|---|---|---|---|---|
   | 0 | – | – | – | 6.2 (16) | 2.5 (6.4) |
   | 0.05 | – | 11 (27) | 3.8 (9.7) | 5.8 (15) | 1.1 (2.8) |
   | 0.1 | – | 8.8 (22) | 2.6 (6.6) | 4.8 (12) | 0.9 (2.3) |
   | 0.2 | 16 (41) | 6.5 (17) | 1.9 (4.8) | 2.5 (6.4) | 0.8 (2.0) |
   | 0.3 | 7.2 (18) | 6.2 (16) | 1.9 (4.8) | 1.7 (4.3) | 0.7 (1.8) |
   | 0.4 | 5.8 (15) | 14 (34) | 4.5 (11) | 1.4 (3.6) | 0.6 (1.5) |
   | 0.5 | 5.2 (13) | 4.0 (10) | 1.6 (4.1) | 1.1 (2.8) | 0.6 (1.5) |
   | 0.6 | 5.0 (13) | 4.0 (10) | 1.2 (3.1) | 1.0 (2.5) | 0.5 (1.3) |
   | 0.7 | 5.0 (13) | 4.0 (10) | 1.1 (2.8) | 0.8 (2.0) | 0.5 (1.3) |
   | 0.9 | 5.0 (13) | 4.2 (11) | 1.1 (2.8) | 0.6 (1.5) | 0.4 (1.0) |

   Option B:

   | Mach | scalar ρ > 1 | 16-cell bin ρ > 1 | any bin ρ > 1 | inner op. indefinite | numerical range ∋ 0 |
   |---|---|---|---|---|---|
   | 0 | – | – | – | 3.3 (8.4) | 1.7 (4.3) |
   | 0.05 | 0.2 (0.5) | 8.8 (22) | 1.4 (3.6) | 3.2 (8.1) | 1.2 (3.1) |
   | 0.1 | 0.2 (0.5) | 0.8 (2.0) | 0.8 (2.0) | 3.1 (7.9) | 1.0 (2.5) |
   | 0.3 | 0.1 (0.25) | 0.6 (1.5) | 0.6 (1.5) | 1.9 (4.8) | 0.7 (1.8) |
   | 0.5 | 0.1 (0.25) | 0.6 (1.5) | 0.6 (1.5) | 1.0 (2.5) | 0.6 (1.5) |
   | 0.7 | 0.1 (0.25) | 0.6 (1.5) | 0.6 (1.5) | 0.7 (1.8) | 0.5 (1.3) |
   | 0.9 | 0.2 (0.5) | 0.6 (1.5) | 0.6 (1.5) | 0.5 (1.3) | 0.4 (1.0) |

   Size of the growth (relaxed, any bin, with K): at Mach 0.3 ρ = 1.0075 at y = 2 (bin 14, 4.6 cells per wavelength),
   1.045 at y = 3.5; Mach 0.1: 1.056 at y = 3; Mach 0.5: 1.13 at y = 3; Mach 0.7: 1.59 at y = 1.4. Raising the
   threshold to ρ > 1.001 or 1.01 moves the limits by ≤ 0.2 in y (relaxed). The relaxed limit is not monotone in Mach
   (Mach 0.4 is stable to y = 4.5): unstable islands in (Mach, k, y).
   Effect of the K term (C5) on the any-bin limit: relaxed, it delays the onset (Mach 0.3: y 1.4 → 1.9) except at
   Mach ≥ 0.6, where it advances it (Mach 0.7: rest 1.3 → 1.1); option B: none (q ≡ 0).
10. **Verdict (linear).** In moving gas the relaxed weights are limited by short waves (3–6 cells per wavelength), not
   by the 16-cell wave: their Doppler |z_N| = Mach·σ₆(k)·CFL is up to 4× the 16-cell value, and the 3×3 coupling of the
   at-rest L with the moving-gas Jacobian adds growth that the scalar model misses (Mach 0.1, y = 3: scalar Doppler
   |z_N| ≤ 1.2 but ρ = 1.056). Acoustic-CFL limit of the relaxed set (any bin): about 10 / 6.6 / 4.8 / 4.1 / 3.1 / 2.8
   at Mach 0.05 / 0.1 / 0.3 / 0.5 / 0.6 / ≥ 0.7. The inner operator turns indefinite at similar or smaller CFL from
   Mach 0.3 on (4.3 at Mach 0.3, 2.8 at 0.5, 2.0 at 0.7). So above Mach ≈ 0.2 the relaxed set's practical limit is
   acoustic CFL ≈ 4–5 (Mach 0.3) falling to ≈ 2–3 (Mach ≥ 0.6); E9's "acoustic CFL ≈ 5 at Mach 0.3" holds, its
   "fails at y = 7" (16-cell bin) does not. Option B is unstable from acoustic CFL ≈ 1.5 at every Mach ≥ 0.1. To be
   confirmed by broadband 1D marches (C1b).

   **Run record.** Case: uniform gas at Mach 0–0.9, all 32 Fourier bins of N = 64. Scheme: the step's linearisation
   (companion with and without K; chord symbol with exact M). Δt: y = 0.1–25 (acoustic CFL 0.25–64,
   M = CFL·(1+Mach)/0.9). Δx = 1/64. No time march (operator analysis). Why: E9 judged moving gas on one mode. What it
   does: spectral radius and inner-operator definiteness per bin. Criterion: ρ ≤ 1 + 1e-6, min Re μ > 0. Result: the
   tables above. Code `code/C/c1_linear.py`, data `results/C/c1_linear_{relaxed,B}.json`.

## C1b. Broadband 1D check of the all-bin limits

1. **Task name.** Seeded-noise marches in moving gas.
2. **What it is.** Every Fourier bin is seeded with relative noise 1e-6 on a uniform moving gas; the step runs 30
   steps and each bin's growth over steps 10–30 is measured.
3. **Goal.** Confirm (or refute) the all-bin linear limits of C1a, including the K term.
4. **Scheme.** As C5, relaxed weights, L = L_ac at rest, ruled stop rule, floored norm, production caps. Two residuals:
   linear-weight (upwind-5) flux = exactly the companion's operator; WENO5-Z frozen at u_n.
5. **Test problem.** N = 64, ρ = 1, p = 0.6, velocity Mach·c, plus random noise of relative size 1e-6 in all three
   conserved fields (seed 3); start history u_{−1} = u_0.
6. **Δt.** Cells (Mach, y): (0.1, 2.5) (0.1, 3.5) (0.3, 1.5) (0.3, 2.5) (0.5, 1.5) (0.5, 2.5) (0.7, 1.0); acoustic CFL
   = y/0.3927 = 2.5–8.9; M = 3.3–11.
7. **Comparison methods.** All-bin companion with K (and without K), same Δt.
8. **Measurement.** Max over bins of the geometric-mean growth per step, steps 10–30 (or to the last step).
9. **Results.**

   | Mach, y (acoustic CFL) | residual | outcome | measured max growth (bin) | prediction with K (bin) | without K |
   |---|---|---|---|---|---|
   | 0.1, 2.5 (6.4) | linear flux | 30 steps, 0 capped | 1.0080 (6) | 1.0000 | 1.130 |
   | 0.1, 3.5 (8.9) | linear flux | 21 steps (wall limit), all capped | **1.09830 (13)** | **1.09819 (13)** | 1.246 |
   | 0.3, 1.5 (3.8) | linear flux | 30 steps, 0 capped | 1.0122 (4) | 1.0000 | 1.072 |
   | 0.3, 2.5 (6.4) | linear flux | 23 steps (wall), all capped | **1.03392 (11)** | **1.03350 (11)** | 1.169 |
   | 0.5, 1.5 (3.8) | linear flux | 30 steps, 22 capped | 1.0018 (3) | 1.0000 | 1.000 |
   | 0.5, 2.5 (6.4) | linear flux | failed by the stop rule at step 2 | – | 1.030 | 1.202 |
   | 0.7, 1.0 (2.5) | linear flux | 2 steps before the wall (laptop restart) | – | 1.000 | 1.000 |
   | 0.3, 1.5 | frozen WENO5-Z | 30 steps, 5 capped | 1.11 (3) | 1.000 | – |
   | 0.1, 2.5 / 0.1, 3.5 / 0.3, 2.5 / 0.5, 2.5 | frozen WENO5-Z | failed by the stop rule at step 1–2 | – | – | – |
   | 0.5, 1.5 | frozen WENO5-Z | 29 steps (wall), 29 capped | 1.006 | 1.000 | – |

   The 1.008–1.012 growth in the stable linear-flux cells is a non-normal transient from the inconsistent start
   history (|u_{n+1}| can grow for a while although every eigenvalue is ≤ 1); it does not show a bin with ρ > 1.
10. **Verdict.** Where the prediction says unstable, the march grows in the predicted bin at the predicted rate, to
   4 digits, and only with the K term (without it the prediction is 1.17–1.25). The all-bin limits of C1a stand. The
   inner operator fails (capped steps) where C1a says it is indefinite (Mach 0.5, y = 1.5: Re μ < 0 from y = 1.1).
   Frozen WENO5-Z weights captured on white noise make the frozen operator rough and the stop rule fails at step 1–2:
   noise is not a usable test for the WENO residual; the entropy spot is used instead (C1c).

   **Run record.** Case: uniform moving gas + 1e-6 noise in all bins. Scheme: as item 4. Δt: see item 6. Δx = 1/64.
   t₀ = 0 → 30 steps (T = 30Δt = 0.94–2.1). Why: test C1a's short-wave limit. What it does: per-bin growth.
   Criterion: measured growth = predicted spectral radius (within 1e-3) in unstable cells. Result: met (4 digits).
   Code `code/C/c1_broadband.py`, data `results/C/c1_broadband_relaxed.json`.

## C3. Factor solvers for velocity in L: (I − θΔt L_euler) v = r

1. **Task name.** Advection preconditioners for the velocity-in-L factor.
2. **What it is.** With the velocity in L, the five factor solves of M are non-symmetric (implicit advection). Eight
   solvers were compared on the same right-hand sides against a direct sparse solve.
3. **Goal.** Iterations and cost per factor at Mach 0.05 / 0.3 / 0.9 and θ·CFL_ac 1 / 5 / 20 / 50.
4. **Scheme (the solvers).** Factor (I − gL)v = r, g = θΔt, L v = −D(A(x)v) (+ heat on the energy row),
   D = 6th-order central, all to ‖r − Mv‖ ≤ 1e-3‖r‖.
   - (a) baseline: FGMRES(20) + at-rest elimination (E9 option 1). (a') same with no restart (FGMRES(400)).
   - (b)/(e2) characteristic route: in primitive variables, the local eigen-decomposition of A splits the factor into
     three scalar central-advection inverses (I + gλD)⁻¹, λ = u − c, u, u + c, solved by banded LU (7 bands, periodic),
     used as preconditioner of FGMRES(20). Exact for uniform flow. It is the 1D-exact form of the scalar route (b):
     S_p = (I + g(u−c)D)(I + g(u+c)D) in uniform flow. 1D only (no common eigenbasis in 3D).
   - (c) approximate factorisation (I + guD)(I + gA₀ₚD) in primitive variables, advection by banded LU, acoustics by
     the at-rest elimination (E9 SplitPrec), as FGMRES(20) preconditioner.
   - (d) LU-SGS (Yoon–Jameson): first-order upwind split A± = (A ± r)/2, r = |u| + c, two sweeps with diagonal
     1 + g r/Δx (periodic wrap dropped), as FGMRES(20) preconditioner.
   - (e1) exact FFT inverse of the constant-coefficient factor at the domain-mean state (per-wavenumber 3×3).
   - (e4) symmetrised normal-equations CG ("SNE-CG", new here): CGLS for min ‖Mv − r‖_H with H = pointwise acoustic
     energy symmetriser (conserved → (s = ρ' − p'/c², u', p'), weights (c²/ρ, ρ, 1/(ρc²))), preconditioner H⁻¹. In the
     H-norm M = I + (nearly) skew, so cond(M*M) ≈ 1 + (g(|u|+c)k_max)², with no inner solve; needs L and Lᵀ only.
     (e4h) the same right-preconditioned by the heat factor.
   Cost units: D₆ application = 1, heat stencil = 1, banded solve = 2, one scalar FFT = 3; reference = one at-rest
   elimination factor (Jacobi-CG to 1e-3) at the same g; one L_ac application = 3 units (4 with heat).
5. **Test problem.** N = 64 (N = 256 queued, see below). Uniform gas with u = Mach·c. Heater-like background
   (T = 1e-3 + 0.5 exp(−((x − 0.5)/0.08)²), p = 6e-4, density contrast 500, u = Mach × cold sound speed) without and
   with heat (κ = 0.216 T³, symmetrised).
6. **Δt.** θ·CFL_ac (with c_max) = 1, 5, 20, 50; the factor alone, no time march.
7. **Comparison methods.** Direct sparse solve (accuracy); the at-rest factor (cost).
8. **Measurement.** Iterations / cost in at-rest-factor units; error vs direct (all converged cases ≤ 2.6e-3, the
   tolerance level). NC = not converged in 400 iterations (4000 for SNE).
9. **Results (N = 64).** Entries: iterations / cost ÷ at-rest factor.

   Uniform flow:

   | Mach | θ·CFL | at-rest cost (units) | (a) FGMRES(20) | (a') no restart | (c) AF | (d) LU-SGS | (e1) FFT | (e2) characteristic | (e4) SNE-CG |
   |---|---|---|---|---|---|---|---|---|---|
   | 0.05 | 1 | 15 | 3 / 3.8 | 3 / 3.8 | 3 / 5.4 | 12 / 4.2 | 1 / 1.6 | 1 / 0.8 | 7 / 3.0 |
   | 0.05 | 5 | 45 | 5 / 5.2 | 5 / 5.2 | 5 / 5.9 | 54 / 6.2 | 1 / 0.5 | 1 / 0.3 | 29 / 3.9 |
   | 0.05 | 20 | 67 | 13 / 13.4 | 13 / 13.4 | 13 / 15.1 | 213 / 16.4 | 1 / 0.4 | 1 / 0.2 | 73 / 6.6 |
   | 0.05 | 50 | 67 | 29 / 30 | 28 / 28.7 | 32 / 37 | NC | 1 / 0.4 | 1 / 0.2 | 127 / 11.4 |
   | 0.3 | 1 | 15 | 6 / 7.4 | 6 / 7.4 | 6 / 10.5 | 15 / 5.2 | 1 / 1.6 | 1 / 0.8 | 8 / 3.4 |
   | 0.3 | 5 | 51 | 19 / 17.7 | 19 / 17.7 | 26 / 30.8 | 67 / 6.8 | 1 / 0.5 | 1 / 0.2 | 34 / 4.1 |
   | 0.3 | 20 | 67 | 74 / 73 | 61 / 61 | 130 / 147 | 259 / 19.9 | 1 / 0.4 | 1 / 0.2 | 94 / 8.5 |
   | 0.3 | 50 | 67 | 176 / 177 | 65 / 65 | 193 / 223 | NC | 1 / 0.4 | 1 / 0.2 | 131 / 11.8 |
   | 0.9 | 1 | 15 | 18 / 21.8 | 18 / 21.8 | 12 / 21 | 21 / 7.4 | 1 / 1.6 | 1 / 0.8 | 12 / 5.0 |
   | 0.9 | 5 | 47 | 174 / 154 | 79 / 82 | 156 / 218 | 96 / 10.5 | 1 / 0.5 | 1 / 0.3 | 43 / 5.6 |
   | 0.9 | 20 | 67 | NC | 78 / 76 | NC | NC | 1 / 0.4 | 1 / 0.2 | 104 / 9.4 |
   | 0.9 | 50 | 67 | NC | 72 / 71 | NC | NC | 1 / 0.4 | 1 / 0.2 | 206 / 18.5 |

   Heater, no heat:

   | Mach | θ·CFL | at-rest cost | (a) | (a') | (c) | (d) | (e1) | (e2) | (e4) |
   |---|---|---|---|---|---|---|---|---|---|
   | 0.05 | 1 / 5 / 20 / 50 | 13 / 35 / 41 / 61 | 2.7 / 3.1 / 3.5 / 5.2 | same | 3.9 / 4.0 / 7.9 / 9.7 | 4.1 / 5.0 / 16 / NC | 8.3 / 9.7 / 19 / 19 | 2.3 / 1.6 / 2.0 / 1.7 | 4.4 / 8.3 / 26 / 46 |
   | 0.3 | 1 / 5 / 20 / 50 | 13 / 35 / 59 / 75 | 3.8 / 4.1 / 7.4 / 12 | same | 5.8 / 6.5 / 11 / 30 | 3.7 / 4.7 / 12 / NC | 9.9 / 9.1 / 14 / 18 | 2.3 / 1.4 / 1.4 / 1.4 | 4.4 / 8.5 / 19 / 40 |
   | 0.9 | 1 / 5 / 20 / 50 | 13 / 29 / 49 / 59 | 3.9 / 8.2 / 26 / 85 | 3.9 / 8.2 / 24 / 60 | 5.8 / 8.9 / 32 / NC | 3.7 / 6.2 / 17 / NC | 9.9 / 12 / 25 / 57 | 2.3 / 1.7 / 1.7 / 1.7 | 4.8 / 11 / 28 / 53 |

   Heater with heat (cost ÷ at-rest factor; the at-rest factor here includes heat, 66–96 units):

   | Mach | θ·CFL 1 / 5 / 20 / 50 | (a) | (a') | (c) | (d) | (e1) | (e2) | (e4) | (e4h) |
   |---|---|---|---|---|---|---|---|---|---|
   | 0.05 | | 2.2 / 3.0 / 3.0 / 5.3 | same | 6.4 / 8.6 / 13 / 17 | 2.7 / 6.7 / NC / NC | 5.4 / 4.8 / 13 / 23 | 2.5 / 2.0 / 2.1 / 2.1 | 18 / 90 / 438 / 1382 | 13 / NC / NC / NC |
   | 0.3 | | 2.1 / 4.1 / 8.4 / 19 | same | 5.9 / 9.3 / 28 / 109 | 2.7 / 6.5 / NC / NC | 5.0 / 4.8 / 15 / 23 | 2.3 / 2.1 / 2.3 / 2.2 | 16 / 86 / 439 / 1440 | 14 / NC / NC / NC |
   | 0.9 | | 3.5 / 7.3 / 32 / NC | 3.5 / 7.3 / 26 / 65 | 5.6 / 10 / NC / NC | 2.6 / 8.1 / NC / NC | 4.8 / 4.9 / 18 / 46 | 2.2 / 2.2 / 3.3 / 3.9 | 15 / 95 / 432 / 1200 | 17 / NC / NC / NC |

   **N = 256** (5 solvers; uniform and heater without heat; 117 of 120 cells, the last three lost to a file-lock
   crash and re-queued). Entries iterations / cost ÷ at-rest factor:

   | background, Mach | θ·CFL 1 | 5 | 20 | 50 |
   |---|---|---|---|---|
   | uniform 0.05: (a) / (a') / (e2) / (e4) | 3/3.8, 3/3.8, 1/0.8, 7/3.0 | 5/5.3, 5/5.3, 1/0.2, 31/3.9 | 13/12, 13/12, 1/0.1, 116/4.4 | 29/31, 28/31, 1/0.1, 269/7.3 |
   | uniform 0.3 | 6/7.4, 6/7.4, 1/0.8, 9/3.8 | 19/19, 19/19, 1/0.2, 38/4.5 | 70/59, 67/60, 1/0.1, 126/5.4 | 186/151, 162/143, 1/0.1, 296/7.4 |
   | uniform 0.9 | 19/20, 19/20, 1/0.7, 12/4.4 | 179/163, 147/155, 1/0.2, 58/6.9 | NC, 276/280, 1/0.1, 201/8.7 | NC, 273/236, 1/0.1, 436/11.5 |
   | heater 0.05 | 2/2.5, 2/2.5, 2/1.4, 9/3.8 | 3/3.2, 3/3.2, 3/0.6, 46/5.9 | 3/3.3, 3/3.3, 6/0.5, 210/12 | 4/5.2, 4/5.2, 8/0.6, 621/30 |
   | heater 0.3 | 2/2.5, 2/2.5, 2/1.4, 8/3.4 | 4/4.0, 4/4.0, 4/0.9, 47/6.6 | 7/7.6, 7/7.6, 6/0.6, 214/13.5 | 12/13, 12/13, 8/0.5, 650/28 |
   | heater 0.9 | 3/3.5, 3/3.5, 2/1.4, 9/3.8 | 7/7.1, 7/7.1, 4/0.9, 49/6.9 | 23/23, 21/21, 6/0.6, 240/14.6 | 72/74, 59/59, (re-queued) |

   (e1) FFT at the mean state: exact (1 iteration) on uniform flow, 6–400 iterations (8.6–58×) on the heater.
   At N = 256 the no-restart FGMRES (a') still converges at Mach 0.9 but costs 155–280× the at-rest factor, so the
   restart was not the only obstacle; SNE-CG stays at 3–11.5× on uniform flow at every Mach and θ·CFL.

10. **Verdict (N = 64 and N = 256).**
   - The characteristic route (e2) is the clear winner in 1D: exact (1 iteration) in uniform flow, ≤ 11 iterations on
     the heater without heat and ≤ 37 with heat (heat is not in the preconditioner), at 0.2–4× the cost of ONE at-rest
     factor at every Mach including 0.9. It is cheaper than the at-rest factor at high θ·CFL because banded solves
     replace CG. It does not exist in 3D (the three directional Jacobians have no common eigenbasis); its 3D analogue
     would be a directional (ADI) product, which reintroduces the splitting error that sinks (c).
   - E9's "no convergence at Mach 0.9" was mostly the restart: FGMRES without restart (a') converges in 53–79
     iterations (60–82× at-rest) where FGMRES(20) does not. Memory for (a') in 3D: ~80 Krylov vectors × 5 fields.
   - SNE-CG (e4), new here: CFL- and Mach-robust on uniform flow (3–19×, converges at Mach 0.9, θ·CFL 50), short
     recurrence, matrix-free, 3D-portable. It degrades with strong density contrast (heater 4–53×) and is unusable with
     stiff heat (squared heat condition number: 16,000+ iterations); the heat right-preconditioner is not a fixed linear
     operator (inner CG), which breaks CG.
   - AF (c) and LU-SGS (d) do not scale with CFL (O(Δt²) splitting error; first-order upwind mismatch with the central
     D₆ at high k), as expected from the literature. The mean-state FFT (e1) is exact for uniform flow only.
   - Cheapest 3D-portable choices measured: (a) at low θ·CFL (≤ 5) or low Mach; SNE-CG for uniform-ish moving gas at
     θ·CFL ≥ 20 without stiff heat; (a') where memory allows.

   **Run record.** Case: the factor equation alone on three backgrounds. Scheme: item 4. Δt: θ·CFL_ac = 1–50 (no
   march; θΔt = g). Δx = 1/64. Why: C3 cost question. What it does: solves the same random right-hand side with every
   solver. Criterion: relative residual 1e-3 and agreement with the direct solve. Result: tables. Code
   `code/C/c3_ops.py`, `code/C/c3_run.py`; data `results/C/c3_factor_N64.json`.

## C4. Hybrid routes (linear part)

1. **Task name.** Linear limits of velocity in L, of the mean-velocity hybrid, and of relaxed weights + velocity in L.
2. **What it is.** C1a's all-bin analysis repeated with other choices of L (both weight sets):
   - velocity in L: L = L_euler (full flux Jacobian, local velocity);
   - hybrid (i): L = L_ac + ū·D (domain-mean velocity added to every conserved component; in conserved variables
     this is A₀(x) + ūI in place of the flux Jacobian A(x));
   - (iii) relaxed weights + velocity in L.
3. **Goal.** Does ρ stay ≤ 1 for what is left in N, and where does the inner operator turn indefinite?
4. **Scheme.** As C1a.
5. **Test problem.** Uniform gas, Mach 0.05–0.9, all 32 bins of N = 64.
6. **Δt.** y = 0.1–25 (acoustic CFL = y/0.3927).
7. **Comparison methods.** L = L_ac at rest (C1a).
8. **Measurement.** As C1a; acoustic CFL limits.
9. **Results.** Acoustic CFL at the first crossing (– = none up to CFL 64):

   | Mach | L_euler + B: ρ > 1 / indefinite | L_euler + relaxed: ρ > 1 / indefinite | hybrid (i) + B: ρ > 1 / indefinite | hybrid (i) + relaxed: ρ > 1 / indefinite | L_ac at rest + relaxed (C1a) |
   |---|---|---|---|---|---|
   | 0.05 | – / 8.2 | – / 15.3 | 9.4 / 8.2 | 9.7 / 15.3 | 9.7 / 15 |
   | 0.1 | – / 7.6 | – / 14.6 | 4.6 / 7.6 | 6.9 / 14.6 | 6.6 / 12 |
   | 0.3 | – / 6.6 | – / 12.1 | 2.0 / 6.6 | 3.3 / 11.5 | 4.8 / 4.3 |
   | 0.5 | – / 5.6 | – / 10.8 | 1.5 / 4.6 | 2.3 / 4.8 | 4.1 / 2.8 |
   | 0.7 | – / 5.1 | – / 9.2 | 1.3 / 2.8 | 2.0 / 2.8 | 2.8 / 2.0 |
   | 0.9 | – / 4.6 | – / 8.4 | 1.0 / 1.8 | 1.8 / 2.0 | 2.8 / 1.5 |

10. **Verdict (linear).**
   - Velocity in L is linearly stable in every bin at every Mach ≤ 0.9 up to acoustic CFL 64, with either weight set,
     including the K term. Its limit is the inner operator: acoustic CFL ≈ 8.4/(1 + 0.9 Mach) with option B (E9: 8.3/(1+Ma))
     and ≈ 15.9 → 12.1 (Mach 0.3) → 8.4 (Mach 0.9) with the relaxed set. So (iii) relaxed + velocity in L doubles
     the usable acoustic CFL of velocity in L at no cost per step.
   - Hybrid (i) in conserved form fails, even in uniform flow: A₀ + ūI has the right eigenvalues (u, u ± c) but not the
     eigenvectors of A, so N keeps a non-normal remainder −D(A − A₀ − ūI) that destabilises short waves from acoustic
     CFL ≈ 2–3 at Mach 0.3. It is worse than L_ac at rest with the relaxed set from Mach 0.3 on. A form exact in uniform
     flow is the flux Jacobian at the mean state, i.e. velocity in L itself; (i) is rejected. Note also that the 3D lane
     cases (Taylor–Green, blast, heater, Kelvin–Helmholtz) have zero domain-mean velocity, where (i) adds nothing.

## C8. Velocity in L, option B weights: 1D marches at Mach 0.3 (sound with and against the flow, entropy spot)

1. **Task name.** Largest stable step of the velocity-in-L step in a Mach-0.3 flow.
2. **What it is.** L is the full Euler flux Jacobian at u_n (velocity included), so the Doppler part of sound is in L
   and N keeps only WENO's dissipation and nonlinearity. The production option-B weights are kept. The five factor
   solves of M use SNE-CG (C3) to τ_cg = 1e-3. The sound wave is marched with and against the flow, y swept until two
   failures, then bisected. The entropy spot is marched at convective CFL 0.5–2.
3. **Goal.** Check C4's linear verdict in a march: velocity in L removes the counter-flow instability of option B
   (at-rest L: unstable from acoustic CFL 1.5 at Mach 0.3), and its limit is the inner operator (indefinite from
   acoustic CFL 6.6 at Mach 0.3, C4).
4. **Scheme.** As digest "Solver steps" with these changes: L = L_euler (velocity in L); factor (I − γ_E Δt L_euler)
   solved by SNE-CG to 1e-3 (cap 4000); G with WENO5-Z weights frozen at u_n; floored norm (momentum scale
   max(max|m|, 1)); ruled stop rule; τ_in 1e-3, caps 10 passes / 100 inner, τ_P 1e-3; option B weights.
5. **Test problem.** (a) Sound wave, 16 cells per wavelength, N = 64, amplitude 1e-4, uniform Mach-0.3 flow
   (ρ = 1, p = 0.6, c = 1), travelling against or with the flow. (b) Entropy spot (density bump 0.2, width 0.05) on
   a Mach-0.3 flow, N = 128.
6. **Δt.** Waves: y = 1 … 7 (acoustic CFL = y/0.3927 = 2.55 … 17.8; M = CFL·1.3/0.9 = 3.7 … 25.8). Spot: convective
   CFL 0.5 / 1 / 1.5 / 2 = acoustic CFL 1.67 / 3.33 / 5.0 / 6.67 (M = 2.4 / 4.8 / 7.2 / 9.6). Δx = 1/64 (waves), 1/128
   (spot). t₀ = 0 → 20 steps (T = 20Δt).
7. **Comparison methods.** The K-including linear companion of the same step (wave ratio); C1a/C4 linear limits;
   at-rest L with option B (unstable from CFL 1.5) and with relaxed weights (limit CFL 4.8, C1a).
8. **Measurement.** Pass = 20 finite steps, no capped step, wave ratio within 2% of the companion. Ratio = mean
   per-step amplitude ratio of the wave's bin, steps 6–20. f-calls per step = residual f evaluations + 2 per chord
   product (the chord products were not stored for this run; reconstructed as n_f + 2·(inner its)·(passes), from the
   per-step logs). Wall: 1600 s for the whole run (per-cell wall was not recorded; recorded from now on).
9. **Results.**

   | wave, Mach 0.3 | y | acoustic CFL | outcome (20 steps) | capped | ratio measured / predicted | SNE its per factor | f-calls per step |
   |---|---|---|---|---|---|---|---|
   | against | 1 | 2.55 | pass | 0 | 0.99983 / 0.99983 | 5.2 | 37 |
   | against | 2 | 5.09 | pass | 0 | 0.99760 / 0.99760 | 8.2 | 98 |
   | against | 2.75 | 7.00 | pass | 0 | 0.99046 / 0.99045 | 9.3 | 243 |
   | against | 2.94 | 7.48 | fails by the stop rule at step 15 | 3 | 0.98757 / 0.98756 | 9.7 | 275 |
   | against | 3.125 | 7.96 | fails by the stop rule at step 16 | 2 | — | 10.0 | 310 |
   | against | 3.5 | 8.91 | fails by the stop rule at step 8 | 2 | — | 10.5 | 318 |
   | against | 5 | 12.7 | wall limit after 12 steps | 7 | — | 12.9 | 580 |
   | with | 1 / 2 / 3.5 | 2.55 / 5.09 / 8.91 | pass | 0 | 0.99828 / 0.97077 / 0.87088 (pred. to 2e-5) | 4.9 / 7.8 / 10.8 | 33 / 84 / 170 |
   | with | 4.25 / 4.625 / 4.8125 | 10.8 / 11.8 / 12.3 | pass | 0 | 0.81332 / 0.78471 / 0.77058 (pred. to 9e-6) | 11.6–12.0 | 217–263 |
   | with | 5 / 7 | 12.7 / 17.8 | 20 steps, but 1 / 4 capped | 1 / 4 | 0.75662 / 0.62340 | 12.1 / 14.1 | 260 / 245 |

   Stops: every accepted step stopped on the 1e-6 clause except one 10·floor acceptance (against, y = 5); 0 nonfinite.
   Preconditioned chord operator at the step-0 state (dense, 192 eigenvalues): against, last pass y = 2.75: 4
   eigenvalues with Re < 0 (min −0.23); first fail y = 2.94: 4 (min −0.62). With the flow, last pass y = 4.81:
   10 (min −4.6).

   | spot, Mach 0.3 | conv. CFL (acoustic) | outcome | capped | inner its / pass | f-calls per step | density error after 20 steps |
   |---|---|---|---|---|---|---|
   | | 0.5 (1.67) | pass | 0 | 9.8 | 68 | 2.5e-4 |
   | | 1 (3.33) | pass | 0 | 35.8 | 253 | 5.2e-4 |
   | | 1.5 (5.0) | wall limit after 9 steps | 7 | 90 | 755 | — |
   | | 2 (6.67) | wall limit after 5 steps | 5 | 100 (cap) | 1457 | — |

10. **Verdict.**
   - Velocity in L removes the counter-flow instability of option B in a march: the wave against a Mach-0.3 flow is
     stable and accurate (ratio = linear prediction to 1e-5) up to acoustic CFL 7.0, against 1.5 with L at rest.
   - The limit is the inner solve, as predicted: the step fails by the stop rule from acoustic CFL 7.5, where the
     preconditioned chord operator has eigenvalues with negative real part (C4 predicted indefiniteness from 6.6 in
     the worst bin; the 16-cell wave alone survives a little beyond). With the flow the wave passes to CFL 12.3 and
     only starts capping at 12.7.
   - The entropy spot (WENO5-Z frozen at u_n) is the binding case: pass to acoustic CFL 3.3, capped from 5.0.
     Its limit is below the linear inner limit (6.6) — see "Unreconciled".
   - Cost: SNE-CG takes 5–13 iterations per factor (each = one L and one Lᵀ application); per step 33–310 f-calls in
     the passing range, growing with the inner iterations of the chord.

   **Run record.** Case: items 5–6. Scheme: item 4. Δt: item 6. Δx = 1/64, 1/128. t₀ = 0 → 20 steps. Why: user
   question 3 (does velocity in L fix moving gas in a march, and where is its limit). What it does: y sweep with
   bisection, dense spectrum at the edge. Criterion: 20 steps, no cap, ratio within 2% of the K-including companion.
   Result: limit acoustic CFL 7.0 (against), 12.3 (with), 3.3 (spot). Code `code/C/c1_march.py` (operator
   `euler_sne`, `code/C/c_ops_step.py`); data `results/C/c1_march_euler_B.json`; log `results/C/log_eulerB_03.txt`.

## C6. A 3D-portable factor solver for velocity in L (1D and 2D periodic tests)

1. **Task name.** Directional, 3D-portable solvers for the velocity-in-L factor (I − θΔt L_euler) v = r.
2. **What it is.** The characteristic banded route (C3, e2) is exact in 1D because one eigenbasis diagonalises the
   1D flux Jacobian. In 2D/3D the directional Jacobians A_x, A_y, A_z share no eigenbasis, so that route has no
   multi-D form. Here every candidate is written for general dimension d with directional operators only and is
   tested in 1D (N = 256) and in a 2D periodic box (N = 32², N = 64²), where directional coupling is present.
3. **Goal.** A solver whose iterations and cost stay bounded in θ·CFL and Mach, in 2D as well as 1D, on uniform
   flow, on the heater without and with heat, and on a flow with variable velocity direction.
4. **Scheme (the solvers).** Factor (I − gL)v = r, g = θΔt, L v = −Σ_k D_k(A_k(x) v) (+ heat on the energy row),
   conserved v = (δρ, m_1..m_d, δE), D_k = the 6th-order central difference along axis k, A_k = Euler flux Jacobian
   in direction k at the local state (checked against finite differences of the 2D flux to 8e-11; the operator
   matches its assembled sparse matrix to 2e-13; the transpose passes the adjoint test to 4e-14). All solvers stop at
   ‖r − (I − gL)v‖ ≤ 1e-3‖r‖ (Euclidean, conserved variables), caps as listed.
   - a20 / afull: FGMRES(20) / FGMRES without restart (cap 400) preconditioned by the at-rest elimination (E9's
     option 1; scalar S = I − g²Σ_k D_k c² D_k − gK by Jacobi-CG to 1e-3).
   - adiac: FGMRES(20) preconditioned by an approximate factorisation: in primitive variables, a directional (ADI)
     advection solve Π_k (I + g u_k D_k)⁻¹ by banded line solves, then the at-rest acoustic factor (the 2D form of
     C3's c_af).
   - charadi: FGMRES(20) preconditioned by the directional characteristic product Π_k C_k⁻¹, C_k = I + g A_k^p D_k,
     each C_k solved exactly along lines by its local characteristic split (speeds u_k − c, u_k, u_k, u_k + c).
     This is the natural multi-D extension of C3's characteristic route; its error is the cross terms g²A_x A_y D_x D_y.
   - fftmean: FGMRES(20) preconditioned by the exact inverse of the constant-coefficient factor at the domain-mean
     state (FFT, per wavenumber a (2+d)×(2+d) solve).
   - schur_<adv>[_τ] (physics-based Schur, new composition here, literature below): FGMRES(30) preconditioned by
     the following map, in primitive variables w = (ρ', u', p') with A = I + g u·∇ (advection kept):
       (i) pressure: Ŝ p' = A(A − gK)p' − g²Σ_k D_k(c² D_k p') = A y_p − g Σ_k D_k(ρc² y_{u,k}), solved by FGMRES(30)
           to τ, preconditioned by the at-rest S (Jacobi-CG to τ);
       (ii) velocity: (A + g ∇u) u' = y_u − (g/ρ)∇p' (advection plus the u'·∇u coupling), FGMRES(30) to τ;
       (iii) density: (A + g ∇·u) ρ' = y_ρ − g ∇·(ρ u'), FGMRES(30) to τ;
       the advection solves (ii)–(iii) preconditioned by <adv> = none, adi (directional line solves) or fft
       (exact inverse of the mean-velocity advection). τ = 1e-2 unless the name ends in _0.1.
     It is exact at rest (it reduces to the at-rest elimination) and in uniform flow (A commutes with ∇ and with the
     constant coefficients, so Ŝ is the exact pressure Schur complement), for every Mach < 1 and every θ·CFL.
     In Fourier space at uniform flow S⁻¹Ŝ = (1 − a² + b² + 2ia)/(1 + b²), a = g u·k, b = g c|k|, whose real part
     is ≥ 1 − Mach²: the inner pressure solve is Mach- and CFL-robust; the cost moves into the d + 1 advection solves.
   - sne: symmetrised normal-equations CG (C3) in d dimensions (CGLS in the pointwise acoustic-energy norm H).
   - sneR_lu / sneR_cheb20: sne right-preconditioned by a FIXED LINEAR heat factor (I − gK)⁻¹ on the energy row:
     exact sparse LU (a stand-in for a fixed number of multigrid V-cycles) / Jacobi-scaled Chebyshev of degree 20
     (Gershgorin bounds). C3's failed variant used an inner CG, which is not a linear operator.
   Cost units (per scalar field and direction): D6 = 1, heat stencil = 1, banded line solve = 2, FFT = 3; pointwise
   work free. One L_euler application = (2 + d)·d units (2D: 8, + 2 with heat). Reference = one at-rest elimination
   factor at the same g. Wall seconds are measured per solve (laptop, numpy/scipy, one process).
5. **Test problem.** Periodic unit box, N^d cells. Backgrounds (all with uniform pressure):
   - uniform: ρ = 1, p = 0.6, c = 1, velocity Mach·c at 30° to the x axis (2D; along x in 1D);
   - heater: T = 1e-3 + 0.5 exp(−r²/0.08²) (r = distance to the centre), p = 6e-4, density contrast 500, uniform
     velocity Mach × cold sound speed at 30°; without heat, with heat κ = 0.216 T³ (E9 symmetrised frozen-κ form),
     and with heat including the κ′ term (κ′ = 3·0.216 T²; non-symmetric);
   - vortex (2D): ρ = 1, p = 0.6, Taylor–Green velocity u = U(sin 2πx cos 2πy, −cos 2πx sin 2πy), U = Mach·c
     (variable direction, divergence-free). Its velocity-gradient number g·max|∇u| is recorded.
6. **Δt.** θ·CFL_ac = g·c_max/Δx = 1, 5, 20, 50 (no time march; g = θΔt). Mach 0.05, 0.3, 0.9.
7. **Comparison methods.** Direct sparse solve (accuracy, 2D N = 32 and 1D); the at-rest factor (cost and wall).
8. **Measurement.** One random right-hand side per cell (seed 11). Entries: iterations / cost ÷ at-rest factor /
   wall ÷ at-rest wall. NC = not converged within the cap (400 outer; 6000 for SNE; 200 outer for Schur). Converged
   solutions agree with the direct solve to ≤ 3e-3 except SNE at Mach 0.3–0.9, θ·CFL 50 (3–4e-3).
9. **Results.**

   **2D, N = 32²** (5 of the 6 backgrounds; κ′ and vortex cells re-queued after the κ′ incident):

   Entries: iterations / cost ÷ at-rest factor / wall ÷ at-rest wall (wall ratios of sub-millisecond factors are noisy).
   
   uniform:
   
   | Mach | θ·CFL | at-rest factor (units / ms) | a20 | afull | adiac | charadi | fftmean | schur_fft | schur_fft_0.1 | schur_none | sne | sneR_lu |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|
   | 0.05 | 1 | 38 / 1.0 | 3 / 3.7 / 3 | 3 / 3.7 / 4 | 3 / 4.9 / 12 | 5 / 3.4 / 22 | 1 / 1.7 / 4 | 2 / 7.2 / 11 | 3 / 7.7 / 12 | 2 / 5.7 / 9 | 9 / 3.8 / 5 | – |
   | 0.05 | 5 | 122 / 3.0 | 6 / 5.2 / 8 | 6 / 5.2 / 6 | 6 / 5.9 / 8 | 34 / 6.8 / 18 | 1 / 0.5 / 1 | 2 / 4.4 / 4 | 4 / 4.1 / 4 | 2 / 4.1 / 9 | 40 / 5.2 / 17 | – |
   | 0.05 | 20 | 182 / 6.8 | 17 / 12.8 / 14 | 17 / 12.8 / 17 | 32 / 24.2 / 37 | NC | 1 / 0.4 / 1 | 2 / 3.1 / 5 | 4 / 3.1 / 8 | 3 / 4.8 / 7 | 153 / 13.5 / 24 | – |
   | 0.05 | 50 | 130 / 4.0 | 44 / 50.3 / 71 | 44 / 50.4 / 82 | NC | NC | 1 / 0.5 / 1 | 3 / 4.6 / 7 | 5 / 5.6 / 5 | 3 / 7.8 / 16 | 314 / 38.6 / 47 | – |
   | 0.3 | 1 | 38 / 1.0 | 7 / 8.2 / 18 | 7 / 8.2 / 20 | 7 / 10.9 / 31 | 8 / 5.3 / 27 | 1 / 1.7 / 6 | 2 / 8.6 / 17 | 3 / 9.2 / 17 | 2 / 7.8 / 23 | 11 / 4.6 / 18 | – |
   | 0.3 | 5 | 114 / 2.5 | 31 / 24.4 / 33 | 30 / 23.5 / 38 | 198 / 212.5 / 410 | 106 / 22.7 / 84 | 1 / 0.6 / 2 | 2 / 5.1 / 9 | 3 / 5.0 / 13 | 2 / 6.1 / 18 | 52 / 7.3 / 21 | – |
   | 0.3 | 20 | 186 / 10.5 | 152 / 89.7 / 67 | 146 / 100.4 / 98 | NC | NC | 1 / 0.3 / 0 | 2 / 4.0 / 3 | 3 / 3.7 / 3 | 2 / 7.4 / 11 | 186 / 16.0 / 15 | – |
   | 0.3 | 50 | 130 / 8.0 | NC | NC | NC | NC | 1 / 0.5 / 1 | 2 / 6.1 / 6 | 4 / 6.5 / 7 | 2 / 18.9 / 28 | 435 / 53.5 / 36 | – |
   | 0.9 | 1 | 38 / 3.0 | 35 / 36.9 / 31 | 35 / 36.5 / 27 | 31 / 49.9 / 43 | 13 / 8.4 / 17 | 1 / 1.7 / 2 | 2 / 18.8 / 14 | 3 / 14.5 / 9 | 2 / 19.8 / 14 | 17 / 7.2 / 6 | – |
   | 0.9 | 5 | 126 / 7.0 | NC | 360 / 239.9 / 423 | NC | 179 / 34.7 / 49 | 1 / 0.5 / 1 | 2 / 23.8 / 16 | 4 / 11.0 / 10 | 2 / 27.1 / 28 | 77 / 9.8 / 12 | – |
   | 0.9 | 20 | 182 / 5.0 | NC | NC | NC | NC | 1 / 0.4 / 1 | 2 / 16.5 / 27 | 4 / 13.8 / 19 | 3 / 39.2 / 104 | 269 / 23.6 / 45 | – |
   | 0.9 | 50 | 130 / 5.2 | NC | NC | NC | NC | 1 / 0.5 / 1 | 2 / 16.6 / 17 | 4 / 12.3 / 13 | 3 / 75.4 / 186 | 600 / 73.8 / 82 | – |
   
   heater:
   
   | Mach | θ·CFL | at-rest factor (units / ms) | a20 | afull | adiac | charadi | fftmean | schur_fft | schur_fft_0.1 | schur_none | sne | sneR_lu |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|
   | 0.05 | 1 | 26 / 1.0 | 2 / 2.9 / 3 | 2 / 2.9 / 3 | 3 / 6.1 / 15 | 4 / 4.0 / 26 | 6 / 13.2 / 9 | 2 / 8.5 / 11 | 3 / 10.6 / 17 | 2 / 5.7 / 9 | 14 / 8.6 / 15 | – |
   | 0.05 | 5 | 62 / 2.0 | 3 / 3.3 / 9 | 3 / 3.3 / 4 | 4 / 5.6 / 12 | 18 / 7.1 / 24 | 27 / 24.6 / 14 | 2 / 5.5 / 8 | 2 / 4.0 / 7 | 2 / 4.6 / 6 | 127 / 32.8 / 61 | – |
   | 0.05 | 20 | 114 / 5.5 | 4 / 4.3 / 5 | 4 / 4.3 / 4 | 5 / 5.9 / 7 | 121 / 26.0 / 49 | 66 / 32.7 / 16 | 3 / 5.0 / 5 | 4 / 4.7 / 5 | 3 / 4.0 / 5 | 1450 / 203.5 / 214 | – |
   | 0.05 | 50 | 170 / 8.2 | 5 / 4.6 / 4 | 5 / 4.6 / 4 | 8 / 9.0 / 7 | NC | 80 / 26.5 / 13 | 4 / 5.1 / 5 | 4 / 3.7 / 4 | 4 / 3.9 / 3 | NC | – |
   | 0.3 | 1 | 26 / 1.0 | 3 / 4.1 / 4 | 3 / 4.1 / 6 | 3 / 6.1 / 10 | 4 / 4.0 / 18 | 6 / 13.2 / 13 | 2 / 9.2 / 13 | 3 / 10.6 / 17 | 2 / 6.9 / 7 | 15 / 9.2 / 9 | – |
   | 0.3 | 5 | 66 / 2.0 | 5 / 5.4 / 7 | 5 / 5.4 / 10 | 5 / 6.5 / 17 | 19 / 7.0 / 28 | 29 / 24.8 / 18 | 3 / 8.4 / 16 | 3 / 6.3 / 14 | 3 / 7.1 / 15 | 144 / 34.9 / 61 | – |
   | 0.3 | 20 | 118 / 4.0 | 10 / 7.6 / 9 | 10 / 7.6 / 8 | 14 / 15.3 / 18 | 171 / 35.4 / 75 | 71 / 34.0 / 17 | 6 / 13.1 / 15 | 6 / 8.3 / 14 | 6 / 12.2 / 24 | 2227 / 302.0 / 476 | – |
   | 0.3 | 50 | 122 / 5.3 | 33 / 25.3 / 26 | 30 / 23.6 / 27 | 179 / 256.7 / 250 | NC | 83 / 38.4 / 25 | 10 / 26.2 / 24 | 11 / 12.9 / 18 | 10 / 25.4 / 26 | NC | – |
   | 0.9 | 1 | 26 / 1.5 | 4 / 5.4 / 3 | 4 / 5.4 / 3 | 4 / 8.0 / 8 | 5 / 4.9 / 18 | 6 / 13.2 / 6 | 3 / 15.4 / 12 | 3 / 11.8 / 10 | 3 / 11.0 / 8 | 16 / 9.8 / 6 | – |
   | 0.9 | 5 | 70 / 3.0 | 10 / 9.9 / 11 | 10 / 9.9 / 12 | 9 / 10.7 / 16 | 27 / 9.5 / 18 | 36 / 29.0 / 19 | 5 / 19.1 / 22 | 5 / 11.5 / 15 | 5 / 17.7 / 19 | 207 / 47.3 / 64 | – |
   | 0.9 | 20 | 114 / 4.4 | 61 / 45.9 / 51 | 53 / 38.3 / 42 | NC | 387 / 82.9 / 148 | 199 / 98.5 / 51 | 12 / 51.0 / 48 | 12 / 22.8 / 17 | 12 / 52.7 / 66 | 5407 / 758.9 / 1039 | – |
   | 0.9 | 50 | 174 / 10.3 | NC | 247 / 107.3 / 181 | NC | NC | 327 / 106.0 / 43 | 22 / 93.1 / 78 | 22 / 33.7 / 30 | 22 / 104.0 / 107 | NC | – |
   
   heater_sym:
   
   | Mach | θ·CFL | at-rest factor (units / ms) | a20 | afull | adiac | charadi | fftmean | schur_fft | schur_fft_0.1 | schur_none | sne | sneR_lu |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|
   | 0.05 | 1 | 102 / 4.8 | 2 / 2.4 / 1 | 2 / 2.4 / 1 | 3 / 3.4 / 4 | 57 / 14.8 / 22 | 94 / 53.9 / 31 | 2 / 2.8 / 2 | 3 / 3.7 / 4 | 2 / 2.1 / 1 | 476 / 93.3 / 97 | 20 / 5.5 / 10 |
   | 0.05 | 5 | 120 / 3.4 | 3 / 3.3 / 4 | 3 / 3.3 / 3 | 4 / 4.2 / 7 | 79 / 17.4 / 59 | 347 / 169.2 / 141 | 3 / 5.6 / 9 | 4 / 4.2 / 7 | 3 / 4.9 / 10 | NC | 226 / 52.8 / 131 |
   | 0.05 | 20 | 150 / 6.0 | 4 / 3.9 / 3 | 4 / 3.9 / 3 | 6 / 6.4 / 8 | NC | NC | 4 / 6.6 / 8 | 4 / 4.3 / 5 | 4 / 5.8 / 7 | NC | 2838 / 529.8 / 877 |
   | 0.05 | 50 | 174 / 5.8 | 5 / 5.0 / 6 | 5 / 5.0 / 6 | 9 / 10.0 / 14 | NC | NC | 5 / 10.3 / 12 | 5 / 5.5 / 6 | 5 / 9.7 / 13 | NC | NC |
   | 0.3 | 1 | 114 / 5.7 | 3 / 3.1 / 6 | 3 / 3.1 / 3 | 4 / 4.2 / 5 | 67 / 15.6 / 34 | 86 / 44.2 / 26 | 3 / 6.0 / 6 | 4 / 4.7 / 4 | 3 / 5.2 / 5 | 515 / 90.4 / 143 | 20 / 4.9 / 12 |
   | 0.3 | 5 | 126 / 4.0 | 5 / 5.0 / 5 | 5 / 5.0 / 6 | 7 / 6.7 / 12 | 160 / 33.7 / 145 | 360 / 167.1 / 168 | 4 / 7.2 / 12 | 5 / 5.8 / 10 | 4 / 6.1 / 12 | NC | 236 / 52.5 / 111 |
   | 0.3 | 20 | 132 / 7.0 | 11 / 11.3 / 7 | 11 / 11.3 / 7 | 22 / 23.5 / 17 | NC | NC | 8 / 22.8 / 17 | 9 / 11.7 / 7 | 8 / 21.8 / 19 | NC | 3843 / 815.2 / 1055 |
   | 0.3 | 50 | 186 / 7.0 | 49 / 32.1 / 32 | 39 / 28.8 / 31 | NC | NC | NC | 17 / 54.7 / 44 | 18 / 25.7 / 25 | 16 / 52.9 / 43 | NC | NC |
   | 0.9 | 1 | 114 / 4.0 | 4 / 4.0 / 4 | 4 / 4.0 / 3 | 5 / 5.3 / 6 | 62 / 14.5 / 30 | 80 / 41.1 / 25 | 4 / 6.7 / 9 | 4 / 5.0 / 8 | 4 / 5.6 / 7 | 569 / 99.8 / 122 | 21 / 5.2 / 15 |
   | 0.9 | 5 | 120 / 5.0 | 10 / 11.0 / 8 | 10 / 11.0 / 9 | 16 / 17.9 / 13 | NC | NC | 6 / 19.8 / 19 | 8 / 10.6 / 14 | 6 / 19.4 / 11 | NC | 249 / 58.1 / 82 |
   | 0.9 | 20 | 132 / 5.0 | 131 / 114.0 / 128 | 72 / 66.6 / 90 | NC | NC | NC | 21 / 125.8 / 152 | 26 / 50.9 / 77 | 20 / 118.3 / 194 | NC | NC |
   | 0.9 | 50 | 174 / 7.0 | NC | 368 / 303.0 / 524 | NC | NC | NC | 115 / 929.4 / 906 | NC | 146 / 1231.9 / 1326 | NC | NC |

   **1D, N = 256** (same solvers; κ′ background included):
   
   uniform:
   
   | Mach | θ·CFL | at-rest factor (units / ms) | a20 | afull | adiac | charadi | fftmean | schur_fft | schur_fft_0.1 | schur_none | sne | sneR_lu | sneR_cheb20 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
   | 0.05 | 1 | 15 / 0.0 | 3 / 3.8 / 0 | 3 / 3.8 / 0 | 3 / 4.9 / 0 | 1 / 0.8 / 0 | 1 / 1.6 / 0 | 2 / 7.3 / 0 | 2 / 5.7 / 0 | 2 / 5.9 / 0 | 7 / 2.8 / 0 | – | – |
   | 0.05 | 5 | 51 / 2.0 | 5 / 5.2 / 9 | 5 / 5.2 / 6 | 5 / 5.4 / 6 | 1 / 0.2 / 4 | 1 / 0.5 / 1 | 2 / 4.3 / 5 | 4 / 4.0 / 6 | 2 / 3.9 / 5 | 31 / 3.6 / 3 | – | – |
   | 0.05 | 20 | 149 / 3.5 | 13 / 12.9 / 24 | 13 / 12.9 / 21 | 14 / 13.6 / 19 | 1 / 0.1 / 1 | 1 / 0.2 / 1 | 2 / 4.1 / 12 | 5 / 3.1 / 4 | 2 / 3.8 / 5 | 116 / 4.7 / 9 | – | – |
   | 0.05 | 50 | 205 / 7.0 | 29 / 32.3 / 36 | 28 / 31.5 / 38 | 34 / 41.6 / 82 | 1 / 0.1 / 2 | 1 / 0.1 / 0 | 2 / 3.1 / 6 | 5 / 3.4 / 17 | 3 / 4.8 / 29 | 267 / 7.8 / 22 | – | – |
   | 0.3 | 1 | 15 / 2.0 | 6 / 7.4 / 4 | 6 / 7.4 / 4 | 6 / 9.8 / 16 | 1 / 0.8 / 3 | 1 / 1.6 / 1 | 2 / 8.6 / 8 | 3 / 9.3 / 25 | 2 / 7.8 / 7 | 9 / 3.6 / 8 | – | – |
   | 0.3 | 5 | 51 / 4.0 | 19 / 18.8 / 19 | 19 / 18.8 / 18 | 27 / 32.6 / 32 | 1 / 0.2 / 4 | 1 / 0.5 / 1 | 2 / 5.7 / 9 | 3 / 4.4 / 5 | 2 / 6.1 / 10 | 38 / 4.5 / 3 | – | – |
   | 0.3 | 20 | 159 / 7.0 | 71 / 54.4 / 123 | 67 / 55.1 / 96 | 161 / 194.2 / 345 | 1 / 0.1 / 2 | 1 / 0.2 / 0 | 2 / 4.8 / 8 | 3 / 2.8 / 4 | 2 / 5.7 / 17 | 127 / 4.8 / 8 | – | – |
   | 0.3 | 50 | 207 / 15.0 | 190 / 178.3 / 215 | 158 / 165.3 / 201 | NC | 1 / 0.1 / 1 | 1 / 0.1 / 0 | 2 / 5.9 / 11 | 3 / 3.8 / 6 | 2 / 7.8 / 33 | 293 / 8.5 / 13 | – | – |
   | 0.9 | 1 | 15 / 0.0 | 19 / 23.0 / 0 | 19 / 23.0 / 0 | 12 / 19.5 / 0 | 1 / 0.8 / 0 | 1 / 1.6 / 0 | 2 / 19.1 / 0 | 3 / 15.1 / 0 | 2 / 19.5 / 0 | 12 / 4.8 / 0 | – | – |
   | 0.9 | 5 | 51 / 2.0 | 179 / 161.1 / 419 | 145 / 150.1 / 543 | 170 / 216.8 / 450 | 1 / 0.2 / 4 | 1 / 0.5 / 1 | 2 / 33.7 / 56 | 4 / 19.8 / 43 | 2 / 35.3 / 85 | 58 / 6.8 / 10 | – | – |
   | 0.9 | 20 | 145 / 9.3 | NC | 276 / 276.8 / 495 | NC | 1 / 0.1 / 2 | 1 / 0.2 / 0 | 2 / 44.5 / 56 | 4 / 19.8 / 29 | 3 / 70.7 / 152 | 200 / 8.3 / 8 | – | – |
   | 0.9 | 50 | 227 / 11.0 | NC | 273 / 235.3 / 567 | NC | 1 / 0.1 / 1 | 1 / 0.1 / 0 | 2 / 25.5 / 40 | 5 / 24.5 / 33 | 3 / 47.6 / 147 | 436 / 11.5 / 23 | – | – |
   
   heater:
   
   | Mach | θ·CFL | at-rest factor (units / ms) | a20 | afull | adiac | charadi | fftmean | schur_fft | schur_fft_0.1 | schur_none | sne | sneR_lu | sneR_cheb20 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
   | 0.05 | 1 | 15 / 3.0 | 2 / 2.6 / 3 | 2 / 2.6 / 1 | 2 / 3.4 / 4 | 2 / 1.4 / 5 | 6 / 8.6 / 2 | 2 / 5.5 / 8 | 3 / 7.3 / 14 | 2 / 3.9 / 2 | 8 / 3.2 / 4 | – | – |
   | 0.05 | 5 | 49 / 3.0 | 3 / 3.1 / 4 | 3 / 3.1 / 5 | 3 / 3.4 / 10 | 3 / 0.6 / 4 | 27 / 11.7 / 19 | 2 / 4.0 / 13 | 3 / 3.0 / 7 | 2 / 3.5 / 9 | 47 / 5.8 / 8 | – | – |
   | 0.05 | 20 | 99 / 4.1 | 3 / 3.4 / 6 | 3 / 3.4 / 7 | 4 / 4.4 / 8 | 6 / 0.6 / 6 | 76 / 16.2 / 16 | 2 / 4.0 / 6 | 4 / 3.2 / 7 | 2 / 3.7 / 20 | 224 / 13.6 / 53 | – | – |
   | 0.05 | 50 | 137 / 7.0 | 4 / 4.9 / 9 | 4 / 4.9 / 17 | 6 / 5.5 / 15 | 8 / 0.5 / 4 | 96 / 14.8 / 13 | 3 / 5.4 / 9 | 4 / 2.8 / 4 | 4 / 6.3 / 9 | 611 / 26.8 / 72 | – | – |
   | 0.3 | 1 | 15 / 1.0 | 2 / 2.5 / 3 | 2 / 2.5 / 3 | 2 / 3.4 / 9 | 2 / 1.4 / 8 | 6 / 8.6 / 6 | 1 / 3.6 / 6 | 3 / 7.5 / 23 | 1 / 2.9 / 7 | 9 / 3.6 / 3 | – | – |
   | 0.3 | 5 | 45 / 2.9 | 4 / 4.0 / 5 | 4 / 4.0 / 4 | 4 / 4.4 / 9 | 4 / 0.9 / 7 | 29 / 13.7 / 18 | 2 / 4.6 / 4 | 3 / 4.1 / 6 | 2 / 4.1 / 7 | 47 / 6.3 / 8 | – | – |
   | 0.3 | 20 | 95 / 7.0 | 7 / 7.2 / 8 | 7 / 7.2 / 8 | 9 / 8.4 / 7 | 6 / 0.6 / 2 | 84 / 18.7 / 17 | 3 / 6.9 / 15 | 3 / 3.3 / 3 | 3 / 6.5 / 5 | 211 / 13.3 / 17 | – | – |
   | 0.3 | 50 | 137 / 9.9 | 11 / 12.6 / 27 | 11 / 12.6 / 22 | 20 / 22.0 / 49 | 8 / 0.5 / 3 | 110 / 17.0 / 9 | 3 / 7.5 / 13 | 5 / 4.8 / 6 | 4 / 8.5 / 11 | 662 / 29.0 / 65 | – | – |
   | 0.9 | 1 | 15 / 2.0 | 3 / 3.5 / 2 | 3 / 3.5 / 6 | 3 / 4.7 / 9 | 2 / 1.4 / 6 | 6 / 8.6 / 4 | 2 / 6.7 / 9 | 3 / 8.0 / 21 | 2 / 5.4 / 8 | 8 / 3.2 / 8 | – | – |
   | 0.9 | 5 | 47 / 2.4 | 7 / 6.8 / 7 | 7 / 6.8 / 6 | 6 / 5.4 / 8 | 4 / 0.8 / 7 | 36 / 16.2 / 22 | 2 / 6.1 / 10 | 3 / 4.5 / 8 | 3 / 8.3 / 15 | 48 / 6.1 / 8 | – | – |
   | 0.9 | 20 | 101 / 5.0 | 23 / 23.0 / 34 | 21 / 21.4 / 38 | 28 / 21.2 / 35 | 6 / 0.6 / 3 | 249 / 52.2 / 52 | 4 / 22.5 / 43 | 4 / 7.5 / 15 | 4 / 18.1 / 28 | 237 / 14.1 / 23 | – | – |
   | 0.9 | 50 | 139 / 39.2 | 74 / 75.0 / 30 | 64 / 65.2 / 20 | NC | 8 / 0.5 / 0 | NC | 5 / 47.2 / 20 | 6 / 20.6 / 7 | 6 / 46.9 / 19 | 781 / 33.7 / 13 | – | – |
   
   heater_sym:
   
   | Mach | θ·CFL | at-rest factor (units / ms) | a20 | afull | adiac | charadi | fftmean | schur_fft | schur_fft_0.1 | schur_none | sne | sneR_lu | sneR_cheb20 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
   | 0.05 | 1 | 234 / 16.0 | 2 / 1.9 / 1 | 2 / 1.9 / 1 | 3 / 2.7 / 5 | NC | NC | 3 / 2.9 / 3 | 5 / 2.6 / 4 | 3 / 2.5 / 3 | 3208 / 109.7 / 214 | 17 / 0.9 / 2 | 3928 / 805.8 / 879 |
   | 0.05 | 5 | 273 / 16.2 | 3 / 2.7 / 5 | 3 / 2.7 / 5 | 4 / 3.1 / 4 | NC | NC | 3 / 3.6 / 7 | 5 / 1.8 / 3 | 3 / 3.5 / 6 | NC | 167 / 7.3 / 18 | NC |
   | 0.05 | 20 | 258 / 8.0 | 3 / 3.2 / 3 | 3 / 3.2 / 4 | 5 / 3.9 / 5 | 254 / 10.0 / 24 | NC | 4 / 4.3 / 3 | 5 / 2.3 / 2 | 5 / 5.3 / 5 | NC | 1388 / 64.6 / 81 | NC |
   | 0.05 | 50 | 282 / 9.0 | 5 / 5.1 / 4 | 5 / 5.1 / 6 | 7 / 6.3 / 7 | NC | NC | 6 / 6.7 / 6 | 6 / 4.9 / 6 | 6 / 7.0 / 5 | NC | 5869 / 249.8 / 299 | NC |
   | 0.3 | 1 | 237 / 8.0 | 2 / 1.9 / 2 | 2 / 1.9 / 1 | 4 / 2.7 / 2 | NC | NC | 4 / 4.4 / 2 | 5 / 2.0 / 1 | 4 / 4.2 / 3 | 3081 / 104.0 / 114 | 19 / 1.0 / 1 | 3948 / 799.7 / 645 |
   | 0.3 | 5 | 261 / 7.0 | 4 / 3.3 / 3 | 4 / 3.3 / 3 | 6 / 4.7 / 5 | NC | NC | 5 / 5.1 / 13 | 5 / 3.4 / 4 | 5 / 4.9 / 6 | NC | 176 / 8.1 / 10 | NC |
   | 0.3 | 20 | 276 / 5.0 | 8 / 7.7 / 9 | 8 / 7.7 / 9 | 11 / 9.0 / 13 | NC | NC | 7 / 13.6 / 16 | 7 / 4.9 / 10 | 7 / 14.0 / 24 | NC | 1516 / 65.9 / 142 | NC |
   | 0.3 | 50 | 282 / 10.5 | 24 / 23.0 / 19 | 23 / 22.5 / 16 | 33 / 27.5 / 20 | NC | NC | 10 / 28.9 / 34 | 10 / 10.8 / 12 | 10 / 27.7 / 27 | NC | NC | NC |
   | 0.9 | 1 | 246 / 6.0 | 3 / 2.8 / 5 | 3 / 2.8 / 4 | 5 / 4.1 / 5 | NC | NC | 4 / 4.4 / 6 | 6 / 3.9 / 5 | 4 / 4.3 / 6 | 3222 / 104.8 / 188 | 17 / 0.8 / 1 | 4720 / 921.1 / 1032 |
   | 0.9 | 5 | 261 / 7.0 | 7 / 6.9 / 7 | 7 / 6.9 / 6 | 9 / 6.4 / 7 | 380 / 14.9 / 37 | NC | 7 / 10.7 / 17 | 7 / 3.9 / 6 | 7 / 10.5 / 20 | NC | 184 / 8.5 / 9 | NC |
   | 0.9 | 20 | 273 / 10.0 | 40 / 36.9 / 30 | 38 / 35.6 / 18 | 56 / 36.5 / 25 | NC | NC | 11 / 32.4 / 20 | 12 / 13.7 / 9 | 12 / 35.3 / 26 | NC | 1792 / 78.8 / 74 | NC |
   | 0.9 | 50 | 282 / 8.0 | NC | 127 / 123.9 / 143 | NC | NC | NC | 13 / 159.3 / 143 | 17 / 52.8 / 52 | 16 / 151.1 / 155 | NC | 4692 / 199.7 / 254 | NC |
   
   heater_kp:
   
   | Mach | θ·CFL | at-rest factor (units / ms) | a20 | afull | adiac | charadi | fftmean | schur_fft | schur_fft_0.1 | schur_none | sne | sneR_lu | sneR_cheb20 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
   | 0.05 | 1 | 387 / 22.0 | 2 / 2.1 / 2 | 2 / 2.1 / 2 | 3 / 1.9 / 1 | NC | NC | 3 / 2.2 / 2 | 5 / 1.6 / 1 | 3 / 2.1 / 2 | 3223 / 66.6 / 39 | 17 / 0.5 / 0 | 267 / 33.2 / 15 |
   | 0.05 | 5 | 252 / 16.0 | 3 / 4.4 / 5 | 3 / 4.4 / 5 | 4 / 3.4 / 4 | NC | NC | 3 / 4.1 / 4 | 5 / 2.3 / 2 | 3 / 3.9 / 3 | NC | 168 / 8.0 / 2 | 1717 / 327.1 / 88 |
   | 0.05 | 20 | 234 / 16.3 | 3 / 3.3 / 3 | 3 / 3.3 / 3 | 5 / 4.2 / 4 | NC | NC | 5 / 6.9 / 7 | 5 / 3.9 / 3 | 5 / 6.7 / 6 | NC | 1334 / 68.4 / 18 | NC |
   | 0.05 | 50 | 261 / 19.1 | 5 / 6.0 / 6 | 5 / 6.0 / 5 | 7 / 6.9 / 7 | NC | NC | 6 / 8.8 / 9 | 6 / 4.9 / 5 | 7 / 14.1 / 14 | NC | 5431 / 249.7 / 96 | NC |
   | 0.3 | 1 | 276 / 10.0 | 2 / 2.0 / 3 | 2 / 2.0 / 5 | 4 / 3.5 / 6 | NC | NC | 4 / 5.3 / 5 | 5 / 1.6 / 2 | 4 / 5.2 / 7 | 2981 / 86.4 / 46 | 17 / 0.7 / 0 | 266 / 46.3 / 16 |
   | 0.3 | 5 | 264 / 15.5 | 4 / 4.7 / 5 | 4 / 4.7 / 6 | 6 / 4.5 / 4 | NC | NC | 5 / 5.1 / 6 | 5 / 3.1 / 3 | 5 / 5.2 / 6 | NC | 159 / 7.2 / 3 | 1494 / 271.7 / 108 |
   | 0.3 | 20 | 405 / 16.8 | 8 / 6.1 / 10 | 8 / 6.1 / 11 | 11 / 6.0 / 12 | NC | NC | 8 / 9.4 / 18 | 8 / 3.9 / 7 | 8 / 9.0 / 12 | NC | 1456 / 43.1 / 42 | NC |
   | 0.3 | 50 | 354 / 27.0 | 25 / 18.2 / 17 | 24 / 17.5 / 11 | 30 / 14.9 / 12 | NC | NC | 10 / 16.3 / 12 | 11 / 6.3 / 3 | 10 / 16.2 / 7 | NC | NC | NC |
   | 0.9 | 1 | 318 / 18.5 | 3 / 2.5 / 3 | 3 / 2.5 / 2 | 5 / 3.4 / 2 | NC | NC | 4 / 3.2 / 3 | 5 / 2.6 / 2 | 4 / 3.1 / 2 | 3059 / 77.0 / 41 | 17 / 0.6 / 0 | 276 / 41.7 / 17 |
   | 0.9 | 5 | 222 / 15.0 | 7 / 6.3 / 6 | 7 / 6.3 / 7 | 9 / 6.5 / 7 | 393 / 18.1 / 15 | NC | 7 / 9.6 / 9 | 7 / 4.8 / 5 | 7 / 9.4 / 7 | NC | 184 / 10.0 / 5 | 1811 / 391.7 / 142 |
   | 0.9 | 20 | 159 / 11.5 | 40 / 41.9 / 43 | 38 / 41.1 / 37 | 56 / 50.9 / 43 | NC | NC | 11 / 45.3 / 29 | 11 / 17.3 / 12 | 11 / 46.3 / 38 | NC | 1616 / 122.0 / 43 | NC |
   | 0.9 | 50 | 330 / 28.5 | NC | 125 / 78.8 / 46 | NC | NC | NC | 13 / 107.7 / 48 | 17 / 26.3 / 14 | 16 / 102.5 / 65 | NC | 4216 / 153.3 / 38 | NC |

   **2D, N = 64², vortex, κ′ in 2D:** running (results/C/c6_2d_N64.json, c6_2d_N32.json); filled in below when done.

   **Literature check (closest prior art and how ours differs).**
   - Physics-based preconditioning inside Newton–Krylov (Mousseau, Knoll & Rider 2000; Mousseau, Knoll & Reisner
     2002; Reisner et al. 2005; Park, Nourgaliev, Martineau & Knoll 2009, shortlist B7–B10): the preconditioner is a
     semi-implicit step whose fast-wave part is reduced to one scalar elliptic (Helmholtz/pressure) equation; in the
     compressible all-speed work of Park et al. it is an ICE-type pressure step (Implicit Continuous-fluid Eulerian),
     with advection not implicit in the pressure equation (abstracts only; bodies not read). Our baseline (at-rest
     elimination) is of this family. Our Schur variant differs: the advection operator A = I + g u·∇ is kept INSIDE
     the scalar pressure operator (Ŝ = A(A − gK) − g²∇·c²∇), which makes the preconditioner exact for uniform flow at
     any Mach < 1 and any θ·CFL, and it then needs d + 1 scalar advection inverses.
   - Pressure Schur complements built from commuting the convection operator with the gradient: the pressure
     convection–diffusion preconditioner of Kay, Loghin & Wathen (SIAM J. Sci. Comput. 24, 2002) and Elman, Silvester
     & Wathen (book, 2005/2014) for incompressible Navier–Stokes; SIMPLE/PISO pressure correction (Patankar 1980).
     Same commutator idea; ours is for the compressible acoustic factor (the pressure operator is a squared advection
     plus a wave term, not a convection–diffusion operator), used inside the five factor solves of M.
   - Directional factorisations: Beam & Warming (1978), Briley & McDonald (1977); the directional characteristic
     product is the diagonal form of Pulliam & Chaussee (1981) (shortlist B1–B3). There the factorisation is the
     scheme; here it is only a preconditioner, so its cross-term error costs iterations, not accuracy.
   - Normal-equations CG (CGLS/CGNR, Hestenes–Stiefel 1952; LSQR, Paige & Saunders 1982) with a Friedrichs
     symmetriser as the inner-product weight: textbook ingredients; we found no use of the acoustic-energy
     symmetriser as the CGLS weight for an implicit Euler factor, but did not search exhaustively (no novelty claim).
   - Fixed polynomial (Chebyshev) preconditioners and fixed-cycle multigrid as linear preconditioners inside CG:
     standard (Saad, Iterative Methods, ch. 12). Mean-state FFT preconditioner: constant-coefficient (circulant)
     preconditioning (Strang 1986; T. Chan 1988).


## What works
- (filled as results arrive)

## What did not

## Rulings needed

## Unreconciled
