# Sound in the implicit part: scalar model and 1D prototype (laptop, CPU)

Date: 2026-10-06. Double precision throughout. No GPU and no cluster were used.
The slope in the production code is a finite difference (c = 1e-7). The 1D prototype copies that.
Full tables are in `results/partBC/tables.md`. Raw numbers are in `results/partBC/*.json`. Code is in `code/partBC/`.

## Verdicts

- **Scalar model:** **no.** ρ ≤ 1 holds only when the convective eigenvalue's imaginary part has the same sign as the sound frequency. When the signs are opposite (sound travelling against the flow), ρ > 1 for weak or no heat. Re μ > 0 does hold for every |z_N| ≤ 2 (minimum 0.105, not the expected 0.5). A second failure was found outside the scanned box. Once sound is in L, N still carries WENO5's grid-scale dissipation, which grows with the *acoustic* CFL. That makes Re μ ≤ 0 from acoustic CFL 8.3 on.
- **Operator and factor solve:** **pass.** The derivation is exact. The dispersion match with linear weights is exact (to 2e-16). Elimination matches a direct solve to ≤ 3.5e-13. The scalar operator is SPD once the heat term is written in symmetric form. The checkerboard mode passes through unchanged. Nothing is amplified in the acoustic energy norm.
- **1D step:** **fail.** In the spec configuration (WENO5-Z flux, amplitude 1e-4, production norm), the sound wave goes unstable from y = 1.5 (acoustic CFL 3.8). Inner iterations are not flat: at y = 0.35 they already average 39 per pass, and 15 of 20 steps hit a cap. The entropy spot goes nonfinite at all three convective CFLs.
- **GPU pilot gate ("B and C pass"): not met.**

## Part B: scalar model, z_L = x_h + i·y_ac

The production weights were imported (the E8 weights module, option-B slope weight). Nothing was retyped. As an internal check, ρ from my characteristic polynomial matched the production scalar-roots function to 7e-15.

### B1: the exponential factor and the weights on the imaginary axis

|R(iy)| ≤ 1 holds on y ∈ (1e-6, 200] (259,001 points). The maximum is 1 + 4e-16 (round-off), at y → 0. |R(iy)| never increases with y. Near the origin, 1 − |R(iy)| ≈ C·y^6.

| quantity | y | expected | computed | relative difference |
|---|---|---|---|---|
| \|R(iy)\| | 2 | 0.989 | 0.9892 | +2e-4 |
| \|R(iy)\| | 5 | 0.845 | 0.8445 | −5e-4 |
| \|R(iy)\| | 20 | 0.329 | 0.3288 | −5e-4 |
| \|R(iy)\| | 100 | 0.069 | 0.06869 | −0.5% |
| \|W_{n+1}(iy)\| | 1 | 0.60 | 0.5954 | −0.8% |
| \|W_{n+1}(iy)\| | 5 | 0.28 | 0.2793 | −0.2% |
| \|W_{n+1}(iy)\| | 10 | 0.06 | 0.05924 | −1.3% |
| \|W_{n+1}(iy)\| | 50 | 0.02 | 0.01916 | −4% (2-digit rounding) |
| \|W_d(iy)\| | 1 | 0.12 | 0.1215 | +1.3% |
| \|W_d(iy)\| | 5 | 0.054 | 0.05363 | −0.7% |
| \|W_d(iy)\| | 10 | 0.014 | 0.01424 | +1.7% |
| \|W_d(iy)\| | 50 | 0.0004 | 0.000414 | +3.6% (1-digit rounding) |

On x = −d + iy, for d ∈ {0, 0.5, 2, 5, 22}, all four weights are finite and bounded. Each peaks at y = 0 and decays monotonically after it. At y = 200 they are ≤ 0.005. (|R| on these shifted lines peaks at an interior y, for example 0.646 at y = 4.8 for d = 0.5, but stays below 1.) **B1 passes.**

### B2 and B3: stability map, Schur–Cohn margins, |a| ≥ 1, Re μ

The grid was x_h ∈ [−100, 0] and y_ac ∈ [0, 100], on linear and logarithmic grids combined. |z_N| went up to 3 (34 radii), with arg z_N ∈ [90°, 270°]. That is the whole closed left half-plane: both signs of the imaginary axis plus the sectors.

Schur–Cohn margins, normalised by |a|²: m1 = 1 − |c/a|², and m2 = (|a|² − |c|² − |conj(a)·b + c·conj(b)|)/|a|². Both roots lie inside the unit disc exactly when m1 > 0 and m2 > 0. The Schur–Cohn verdict and the root-based ρ agreed at every point.

| z_N set | max ρ | fraction ρ > 1 | min m1 | min m2 (away from origin) | min \|a\| | fraction \|a\| < 1 | min Re μ (where) |
|---|---|---|---|---|---|---|---|
| same sign as y_ac, \|z_N\| ≤ 2 | 1.0000 | 0 | 0.999 | 0 (at the origin limit) | 1.000 | 0 | 0.500 (x_h=0, y_ac=0, z_N=2i) |
| same sign, \|z_N\| ≤ 3 | 1.0000 | 0 | 0.999 | 0 | 1.000 | 0 | −0.125 (x_h=0, y_ac=0, z_N=3i) |
| opposite sign, \|z_N\| ≤ 2 | **2.099** | 0.18% | 0.997 | **−1.03** | **0.319** | **44%** | 0.105 (x_h=0, y_ac=3.16, z_N=−2i) |
| opposite sign, \|z_N\| ≤ 3 | **6.18** | 0.27% | 0.961 | **−4.24** | **0.096** | 43% | −0.40 (x_h=0, y_ac=2.6, z_N=−3i) |
| negative real axis, \|z_N\| ≤ 3 | 0.999 | 0 | 0.9998 | > 0 | 1.000 | 0 | 0.95 |

Spot values at x_h = 0: Re μ(z_N = 3i) = −0.125 and Re μ(z_N = 2i) = 0.500, both exactly as expected. Re μ(z_N = 2.8i) = 0.02.

**Where ρ > 1.** It happens only when Im z_N has the opposite sign to y_ac and x_h > −2. With heat at x_h ≤ −2, no point in |z_N| ≤ 3 is unstable. At x_h = 0, the unstable band starts at a small |z_N| of about 0.05·y_ac and covers y_ac from 0.05 to 9.9. At x_h = −0.5 it shrinks to y_ac ∈ [4, 9.1] with |z_N| ≥ 1.57.

| y_ac | smallest \|z_N\| with ρ > 1 | ρ at z_N = −0.3·i·y_ac (Mach-0.3 Doppler) | ρ at z_N = −i | ρ at z_N = −2i |
|---|---|---|---|---|
| 0.35 | 0.017 | 1.0000033 | 0.99992 | 0.991 |
| 1 | 0.048 | 1.00134 | 1.0 (sum = 0) | 0.990 |
| 1.5 | 0.075 | 1.0105 | 1.0119 | 0.979 |
| 2 | 0.107 | 1.0378 | 1.0495 | 1.0 |
| 3 | 0.192 | 1.172 | 1.194 | 1.253 |
| 5 | 0.533 | 1.485 | 1.188 | 1.988 |
| 7 | 1.242 | 1.286 | 0.937 | 1.247 |
| ≥ 10 | none | — | < 0.70 | < 0.84 |

This pairing is physical. An acoustic wave travelling against a flow of Mach number Ma has z_L ≈ +i·y and z_N ≈ −i·Ma·y. The 1D prototype confirms the growth to four digits (see C4, the Mach-0.3 test).

**Extension (not in the spec's box): the WENO5 dissipation left in N.** With L_ac built from 6th-order central differences, J − L_ac on a sound wave at angle θ is WENO5's dissipation. In the linear-weight limit that is z_N = −Re G(θ)·CFL_ac: real and negative, but up to 1.07·CFL_ac in size at the grid scale. B2 and B3 assumed |z_N| ≤ 3, and the spec assumed that "a real negative z_N only makes |a| larger". Paired with the moderate z_L ≈ −6i of the 2.1–2.6-cell modes, that assumption fails:

| acoustic CFL | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 20 | 46 |
|---|---|---|---|---|---|---|---|---|---|
| min Re μ along the sound-wave locus | 1.00 | 0.945 | 0.73 | 0.45 | 0.105 | **−0.30** | −0.77 | −8.9 | −59 |
| cells per wavelength at the minimum | — | 2.60 | 2.43 | 2.34 | 2.28 | 2.24 | 2.21 | 2.09 | 2.04 |

Re μ first reaches 0 at acoustic CFL 8.28. On the same locus, ρ ≤ 1 and |a| ≥ 1 everywhere, so the scheme stays stable but the inner solve turns indefinite. The 1D dense spectrum agrees: with linear weights, the minimum Re eigenvalue of A·M⁻¹ is 0.929 at CFL 5.1 (scalar model: 0.927) and −30 at CFL 46.

**B5 verdict: no.** For the same sign: ρ ≤ 1, |a| ≥ 1, and Re μ ≥ 0.5 for |z_N| ≤ 2. For the opposite sign: ρ up to 2.1 inside |z_N| ≤ 2. Re μ > 0 for |z_N| ≤ 2 does hold everywhere (min 0.105). Separately, the grid-scale WENO dissipation makes Re μ < 0 beyond acoustic CFL 8.3.

## Part C: the operator L_ac and the factor solve

### C1: the operator as coded

The state perturbation is (δρ, m, δE). The background is frozen at u_n, with velocity set to zero in the Jacobian:

  ∂t δρ = −D m,   ∂t m = −(γ−1) D δE,   ∂t δE = −D(h m)

h = (E_int + p)/ρ = γp/((γ−1)ρ). Here E_int is the *internal* energy, so c² = (γ−1)h = γp/ρ holds exactly even when the background moves. That is a choice: the spec writes h = (E + p)/ρ, which includes kinetic energy if u ≠ 0. D is the 6th-order central difference [45(v₊₁−v₋₁) − 9(v₊₂−v₋₂) + (v₊₃−v₋₃)]/(60Δx). It is periodic and skew-symmetric.

- Symbolic check (sympy): the Euler flux Jacobian at m = 0 is exactly [[0,1,0],[0,0,γ−1],[0,h,0]]. Its eigenvalues are 0 and ±√((γ−1)h), and (γ−1)h = γp/ρ. In 3D with uniform h, the wave operator (γ−1)∇(∇·(h m)) has longitudinal speed² (γ−1)h. All true.
- Numeric check: on a uniform grid, the discrete spectrum equals ±i c σ6(θ)/Δx (plus N zeros from the density row) to 1.9e-14·c/Δx. On the heater profile it is purely imaginary to 6e-17 relative. The acoustic energy Σ h m² + (γ−1) Σ δE² is conserved by the discrete operator.

### C2: dispersion match (frequency × Δx / c of the right-going wave)

The WENO5 linear symbol was computed two independent ways. First, from the 5th-order upwind face stencil (2, −13, 47, 27, −3)/60. Second, measured from the 1D flux (WENO5-Z reconstruction on characteristic primitive variables, HLLC with Einfeldt speeds) on a sound wave of amplitude 1e-4, by projecting onto the wave's own Fourier mode.

| n | σ6 (L_ac) | upwind-5 Im | 1D flux, linear weights, Im | 1D flux, WENO5-Z, Im | WENO5-Z / σ6 − 1 | upwind-5 Re | WENO5-Z Re | 2nd order / σ6 − 1 |
|---|---|---|---|---|---|---|---|---|
| 3 | 1.558846 | 1.558846 | 1.558983 | 1.359220 | **−12.8%** | −0.450 | −0.591 | −44% |
| 4 | 1.466667 | 1.466667 | 1.466667 | 1.421853 | **−3.1%** | −0.133 | −0.190 | −32% |
| 5 | 1.230656 | 1.230656 | 1.230656 | 1.226361 | −0.35% | −0.044 | −0.050 | −23% |
| 6 | 1.039230 | 1.039230 | 1.039230 | 1.039717 | +0.05% | −0.0167 | −0.0155 | −17% |
| 8 | 0.784230 | 0.784230 | 0.784230 | 0.783795 | −0.06% | −0.0034 | −0.0043 | −10% |
| 16 | 0.392689 | 0.392689 | 0.392689 | 0.392688 | −3e-6 | −5.9e-5 | −6.7e-5 | −2.5% |
| 32 | 0.196349 | 0.196349 | 0.196349 | 0.196349 | 0 | −1e-6 | −1e-6 | −0.6% |

All n from 3 to 32 are in the tables file. The maximum |Im upwind-5 − σ6| is 2.2e-16, so the identity is exact. The flux with linear weights matches to 1.4e-4 (only at n = 3, from the Riemann solver). With nonlinear WENO5-Z weights, the 3- and 4-cell waves keep a residual frequency in N of −0.20·CFL and −0.045·CFL. Its sign is *opposite* to z_L, which puts it in the unstable half of B2. The 2nd-order mismatch at n = 4 is 32%, which confirms the spec's warning.

### C3: elimination and Jacobi-CG versus a direct solve of the full 3N × 3N system

The factor is (I − θΔt·L)v = r with L = L_ac + (heat on the energy row only, frozen κ, no ρ/m coupling, as in today's heat factor). The steps are: m = r_m − θΔt(γ−1)DδE; then S δE = r_E − θΔt D(h r_m) with S = I − θ²Δt²(γ−1)DhD − θΔt·K_term; then δρ = r_ρ − θΔt D m.

**How the energy-row heat term enters, as coded:** K_term = (ρc_v)^(−1/2) · K · (ρc_v)^(−1/2). K is the production frozen-κ operator mirrored in 1D (CENTRAL4 face temperature, 4th-order face gradient, flux difference). This has the same spectrum as the production form K(δE/ρc_v) and equals it when ρ is uniform. The production form itself breaks symmetry when ρ varies (see the second table). One more point: K itself is slightly non-symmetric when κ varies (relative error 4.7e-2 at N = 64, 1.1e-2 at N = 256 on the heater profile). Today's heat-only CG runs on that same operator.

Backgrounds:
- **Uniform:** ρ = 1, p = 0.6, so c = 1.
- **Heater-like:** T = 1e-3 + 0.5·exp(−((x−0.5)/0.08)²), uniform p = 6e-4, ρ = p/(RT) (density contrast 500), κ = 0.216 T³ (the weak-heater law), γ = 5/3, R = 0.6. The heat number g·κ/(ρc_v Δx²) reaches 1e3 to 3e5.

CG iterations below are at the production tolerance of 1e-3 and at 1e-14. Relative errors are versus the direct solve, at a CG tolerance of 1e-14.

| background | heat | N | θ·CFL_ac = 1 | 5 | 20 | 50 | worst rel. error | S symmetry error | min eig of sym. part | max energy-norm amplification |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform | none | 64 | 6 / 27 | 21 / 33 | 32 / 35 | 32 / 36 | 1.7e-13 | 0 | 1.000 | 1.0000 |
| uniform | none | 128 | 6 / 28 | 23 / 64 | 61 / 69 | 64 / 71 | 2.5e-13 | 0 | 1.000 | 1.0000 |
| uniform | none | 256 | 6 / 28 | 24 / 118 | 67 / 138 | 123 / 142 | 3.5e-13 | 0 | 1.000 | 1.0000 |
| uniform | symmetrised | 256 | 59 / 129 | 94 / 130 | 106 / 122 | 102 / 119 | 3.1e-14 | 0 | 1.000 | 1.0000 |
| heater | none | 64 | 5 / 17 | 14 / 29 | 27 / 46 | 38 / 65 | 7.6e-15 | 5e-17 | 1.000 | 1.0000 |
| heater | none | 128 | 5 / 21 | 20 / 46 | 41 / 69 | 43 / 94 | 2.6e-14 | 4e-17 | 1.000 | 1.0000 |
| heater | none | 256 | 6 / 24 | 19 / 69 | 50 / 114 | 66 / 143 | 1.7e-14 | 3e-17 | 1.000 | 1.0000 |
| heater | symmetrised | 64 | 25 / 137 | 38 / 147 | 30 / 125 | 31 / 147 | 4.6e-15 | 1.3e-2 | 1.000 | 0.996 |
| heater | symmetrised | 128 | 44 / 240 | 47 / 321 | 56 / 218 | 53 / 214 | 1.8e-14 | 6.8e-3 | 1.000 | 0.999 |
| heater | symmetrised | 256 | 87 / 374 | 88 / 409 | 85 / 372 | 89 / 391 | 1.4e-14 | 3.4e-3 | 1.000 | 1.000 |

All 60 configurations reach the required 1e-12; the worst is 3.5e-13.

Production-form heat term K(δE/ρc_v) on the heater profile:
- Elimination with a direct scalar solve still matches the full direct solve to ≤ 4.1e-14, so the algebra is exact for any heat block confined to the energy row.
- S has symmetry error 1.1e-2 to 4.7e-2, and its symmetric part is indefinite (minimum eigenvalue down to −57).
- CG fails: 20,000 iterations or NaN in most cells.
- The symmetrised factor works as a preconditioner for the production-form factor: GMRES converges to 1e-10 in 14–19 iterations at every N and CFL. But the preconditioned spectrum is not clustered (|λ − 1| up to 5.4, Re λ down to −4.4).

Checkerboard (2-cell) mode:
- D annihilates it exactly. Without heat, S·cb = cb exactly (0 error), and a checkerboard in δE comes back unchanged with m = δρ = 0. On the heater profile the error is ≤ 1.5e-12.
- With heat, the energy component is damped (ratio 0.0001–0.86), never amplified.
- A checkerboard in m is coupled through h·m when h varies, which is physical. It is never amplified in the energy norm: maximum 1.0000 over all rows.
- The null space of −(γ−1)DhD is exactly {constant, checkerboard} on both backgrounds. The checkerboard projection residual is 1.7e-14 on the uniform grid and 5.8e-13 on the heater profile. Symmetry error ≤ 3e-17.

### C4: the 1D step prototype

The step is mirrored in numpy from the production step, which imports JAX and so cannot run here. The algebra (F, the left side, N and Ṅ, the chord matrix A) is *imported* unchanged from the production formulas module. The rest:
- slope by finite difference (c = 1e-7); A frozen at u_n with two finite-difference products;
- M⁻¹ = five factor solves of (I − γΔt L_tot) by the C3 elimination with Jacobi-CG at tolerance 1e-3;
- predictor = FGMRES(10) on (I − (2/3)Δt L_tot), preconditioned by the elimination;
- FGMRES(10) at τ_in = 1e-3, caps of 10 passes and 100 inner iterations, the S0 stop rule, the production per-field norm;
- κ = 0, so L_heat = 0; N = 64, 16 cells per wavelength, 20 steps, history = the exact solution at t − Δt.

The amplitude ratio is the per-step ratio of the wave's Fourier amplitude, averaged over steps 6–20. "Linear prediction" is this same scheme applied to the 3×3 Fourier symbols of J and L_ac (a 6×6 companion matrix). Each case was stopped at 180 s or once the amplitude grew 1000×.

**Spec configuration (WENO5-Z flux, amplitude 1e-4, production norm):**

| y | acoustic CFL | outcome | amp. ratio | \|R(iy)\| | inner its/pass (max) | passes | capped steps |
|---|---|---|---|---|---|---|---|
| 0.35 | 0.89 | 20 steps | 0.99994 | 1.00000 | 39 (100) | 6.4 | 15 |
| 0.7 | 1.78 | 20 steps | 0.99983 | 0.99995 | 89 (100) | 9.0 | 20 |
| 1.0 | 2.55 | 20 steps | 0.99945 | 0.99962 | 94 (100) | 9.2 | 20 |
| 1.5 | 3.82 | nonfinite at step 13 | — | 0.99698 | 67 (100) | 1.4 | 11 |
| 2.0 | 5.09 | grew 1e4× in 5 steps | — | 0.98916 | 100 | 3.6 | 5 |
| 3.5 – 18 | 8.9 – 46 | nonfinite or grew 1e3× within 2–6 steps | — | — | 26–100 | ~1 | all |

The amplitude ratio is within 2% of |R(iy)| (to 2e-4) where the march survived (y ≤ 1). Stability and flat iterations both fail.

**Diagnostic variants (not spec), to separate the causes:**

| variant | y where it still runs 20 steps | inner its/pass at y = 0.35 / 1 / 2 / 3.5 / 7 | amp. ratio vs \|R(iy)\| |
|---|---|---|---|
| linear-weight flux (the exact WENO5 linear limit), production norm | ≤ 2 | 1.0 / 3.5 / 52 / (fails) / (fails) | ≤ 3e-4 off |
| linear weights + momentum-scale floor ρc in the norm | ≤ 3.5 (5–10 hit the wall-time limit while stable; 18 nonfinite) | 1.5 / 3.3 / 22 / 70 / 99 | ≤ 3e-4 off up to y = 10 |
| WENO5-Z, amplitude 1e-2 (± floor) | 0.35 only | 12 / 43 / 70 / 47 / 15 | — |
| WENO5-Z, amplitude 1e-4, with floor | ≤ 0.7 | 31 / 94 / 70 / 35 / 29 | — |

Three findings, each backed by a second diagnostic:
1. **The production per-field norm.** With the gas at rest, it scales momentum by the wave amplitude (1e-4). The scaled chord operator A·M⁻¹ then has condition number 8.7e7, against 13 unscaled (y = 2, linear weights). Flooring the momentum scale at ρc halves the iterations and moves the failure from y = 3.5 to y ≈ 18. *This affects today's sound-wave tests at rest equally.*
2. **The finite-difference product through WENO5-Z near flat or small-amplitude states is strongly nonlinear in the direction vector.** The weights react to the 1e-6 perturbation as much as to the wave. The dense A·M⁻¹ at y = 2 then has min Re λ = −2.4 (32 eigenvalues with Re < 0.1). With linear weights it is +0.93, and with WENO5-Z at amplitude 1e-2 it is +0.65.
3. **With linear weights and the floor, the remaining limit is the grid-scale WENO dissipation left in N** (the B extension). Iterations rise steeply past acoustic CFL ≈ 5 and cap from 8.9. That fits the predicted Re μ ≤ 0 from 8.3.

**Added test (follows from B): sound wave n = 16 in a uniform Mach-0.3 flow** (linear weights; the floor made no difference here):

| y | acoustic CFL | against the flow: measured ratio | linear prediction | scalar model ρ(z_N = −0.3·i·y) | with the flow: measured ratio (companion spectral radius) |
|---|---|---|---|---|---|
| 0.35 | 0.89 | 0.99997 | 0.99997 | 1.0000033 | 0.99992 (0.99998) |
| 0.7 | 1.78 | **1.00010** | 1.00010 | 1.000027 | 0.99931 (1.0001) |
| 1.0 | 2.55 | **1.00113** | 1.00113 | 1.00134 | 0.99592 (1.0012) |
| 1.5 | 3.82 | **1.00975** | 1.00975 | 1.0105 | 0.97274 (1.0096) |
| 2.0 | 5.09 | **1.0347** | 1.0347 | 1.0378 | 0.92445 (1.0348) |
| 3.5 | 8.91 | **1.2323** | 1.2323 | — | **1.249** (1.232) |
| ≥ 5 | ≥ 12.7 | grew 1e3× in 4–8 steps | 1.55 at y = 5 | 1.485 | grew 1e3× |

The measured growth equals the linear prediction to 4–5 digits, and matches the scalar opposite-sign ρ within 0.3%. The residual gap comes from L_ac and J not commuting in a moving gas. The wave launched *with* the flow also eventually grows, because the scheme excites the reverse acoustic mode (companion radius > 1 from y = 0.7).

**Advected entropy spot, Mach 0.3** (ρ = 1 + 0.2·exp(−((x−0.5)/0.05)²), uniform p and u, N = 128):

| convective CFL | acoustic CFL | WENO5-Z flux (spec) | linear weights (diagnostic) |
|---|---|---|---|
| 0.5 | 1.67 | nonfinite at step 19; 96 its/pass, 4.3 passes, 13 capped | 20 steps; 8.1 its/pass, 3 passes, 0 capped; ρ error 2.7e-4, max\|p−p0\|/p0 = 1e-5 |
| 1 | 3.33 | nonfinite at step 10; 100 its/pass, 2.4 passes, 10 capped | 20 steps; 48 its/pass, 4 passes, 0 capped; ρ error 2.4e-3, \|p−p0\|/p0 = 1.7e-4 |
| 2 | 6.67 | nonfinite at step 7; 91 its/pass, 6 capped | nonfinite at step 19; 99 its/pass, 18 capped |

The production S0 rule accepts non-converged iterates: its "10 × floor" test fires with |G|/|G0| up to 5.5. This is what lets the spot march walk into NaN. The production code flags such steps as "stalled" (floor > 1e-4·|G0|). That flag is not mirrored here.

### C5: cost of one factor solve, in units of L_κ applications

Stencil model for 3D (point reads per cell):
- L_κ = 18 (1 unit);
- a full D-gradient or D-divergence = 1 unit;
- the acoustic Laplacian Σ_a D_a h D_a = 2 units;
- CG vector work ≈ 0.3 unit.

That gives **cost ≈ 3 + (n_CG + 1)·(2.3 + [1 if heat])**. A 1D timing sanity check gives 2.19 L_κ for one S application without heat and 3.21 with heat.

| N = 256, CG tolerance 1e-3 | θ·CFL_ac = 1 | 5 | 20 | 50 |
|---|---|---|---|---|
| uniform, no heat: n_CG → cost | 6 → 19 | 24 → 61 | 67 → 159 | 123 → 288 |
| heater, no heat | 6 → 19 | 19 → 49 | 50 → 120 | 66 → 157 |
| heater, with heat | 87 → 293 | 88 → 297 | 85 → 287 | 89 → 300 |
| today's heat-only factor, same profile and g: n_CG → cost | 74 → 75 | 88 → 89 | 108 → 109 | 113 → 114 |

On the heater profile, adding sound does not raise the CG count, because heat dominates the conditioning. But each iteration costs about 3.3× more, so one factor costs **2.6–4× today's heat-only factor**. M costs five of these per inner iteration. In the C4 marches, CG needed only 1.5–15 iterations per factor (smooth right-hand sides).

## Deviations

1. **1D flux.** The lane's flux is JAX-Fluids, and JAX is not installed on the laptop. I wrote a numpy mirror: WENO5-Z (q = 1, ε = 1e-40) on characteristic variables of the primitive state, eigenvectors at the face average, and HLLC with Einfeldt speeds. It has no positivity limiter and no viscosity, and κ = 0 in C4.
2. **Step mirrored, not imported** (the production step imports JAX). Weights and step algebra are imported unchanged. The S0 rule and FGMRES are ported line for line. The production "stalled" flag is not mirrored.
3. **Predictor** is solved on the full 3-field system, with the elimination as preconditioner. The energy-row reduction no longer applies once L_ac couples the rows. This matches the coordinator's reading.
4. **Heat term** in the scalar equation is written in symmetrised form (above). The production form makes S non-symmetric and indefinite, and CG fails on it.
5. **h uses internal energy**, so c² = γp/ρ exactly in a moving gas. The spec writes h = (E + p)/ρ.
6. **B2 scan** covers both signs of Im z_N (the whole left half-plane), not only the second quadrant.
7. **Added tests:** the WENO-dissipation extension of B; Mach-0.3 sound waves; linear-weight, amplitude-1e-2 and momentum-floor variants; a 180 s wall limit per case; stop at 1000× growth.
8. **Driver bug, fixed and logged in the incident log.** The first entropy-spot run reported "ok" although steps had gone nonfinite. It was rerun (`partC4c_results.json` supersedes those rows). Wave rows from the first run are flagged post hoc from the stored per-step ratios.

Files:
- code: `partB.py`, `partB_region.py`, `partB_halves.py`, `partB_wenoN.py`, `euler1d.py`, `lac1d.py`, `partC.py`, `c5_heatonly.py`, `c4_step.py`, `partC4.py`, `partC4b.py`, `partC4c.py`, `make_tables.py`, `plot_c4.py`
- figures: `partB_B1_weights.png`, `partB_B2_B3_maps.png`, `partC_C2_dispersion.png`, `partC4_amplitude_and_iterations.png`
