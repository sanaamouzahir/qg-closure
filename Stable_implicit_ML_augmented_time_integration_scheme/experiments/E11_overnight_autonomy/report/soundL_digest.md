# Sound in L: digest of every test (2026-10-06 → 07)

Sources: `E11_overnight_autonomy/report/FULL_REPORT.md` Parts 4, 5, 8. Cross-checked line by line against `E9_sound_in_L/report/E9_part{A,A2,BC,E,F,G,H}.md`. Numbers computed here (not in any file) are marked "(computed here)".

Status: sound in L is **step 4** of the user's sequence. The GPU pilot code exists and was tested on a laptop toy. It was **deliberately not submitted**. Every sound-in-L result below is scalar or laptop CPU (1D numpy, or a small CPU-JAX toy). The GPU numbers in Part 5 come from the scheme **without** sound in L, and they measure the cap that motivates it.

---

## Common definitions (read once)

**The split.** f(u) = L_tot u + N(u).
- L_tot = L_heat + L_ac.
- L_heat = exact heat-conduction Jacobian at u_n (κ = κ₀T³). It is zero in every 1D test (κ = 0).
- L_ac = acoustic operator linearised about the gas **at rest** (velocity set to zero):
  ∂_t δρ = −D m, ∂_t m = −(γ_gas − 1) D δE, ∂_t δE = −D(h m), with h = γ_gas p / ((γ_gas − 1) ρ) and D = 6th-order central difference [45(v₊₁−v₋₁) − 9(v₊₂−v₋₂) + (v₊₃−v₋₃)]/(60Δx).
- N = f − L_tot u keeps convection and WENO's numerical dissipation. Ṅ = (J − L_tot) f.
- x = Δt L_tot. Its eigenvalue is z_L = x_h + i·y_ac (heat plus sound).

**The step (new scheme, implicit slope, sound in L).**

E(x) u_{n+1} − Δt W_{n+1}(x) N(u_{n+1}) − Δt² W_d(x) Ṅ(u_{n+1}) = P(x) u_n + Δt W_n(x) N_n + Δt W_{n−1}(x) N_{n−1}

- E(x) = (1 − γ_E x)⁵, γ_E = 0.2780538411364523.
- P(x) = 1 − 0.3902692056823x − 0.1171298199749x² + 0.02969707360308x³ + 0.01143767479676x⁴.
- Each weight W = numerator / E.

**Two weight sets.**

| numerator | option B (production) | relaxed set (re-derived for sound in L) |
|---|---|---|
| n_{n+1} | 29/48 − 0.6274543117664x + 0.2269162520229x² − 0.01844955068984x³ + 0.001662051569492x⁴ | 29/48 − 0.6463455772362057x + 0.22588703886139386x² − 0.03437356171091513x³ − 0.0018665435592430675x⁴ |
| n_n | 5/12 − 0.2792788357009x + 0.02029165429711x² | 5/12 − 0.2540904817411566x + 0.02549456333303476x² + 0.016546060641989827x³ − 0.00521226191410728x⁴ |
| n_{n−1} | −1/48 + 0.01646394178505x − 0.002536456787138x² | −1/48 + 0.010166853295100678x − 0.006710152661538307x² − 0.0006220496209148361x³ + 0.0017463346299188887x⁴ |
| n_d | −1/8 + 0.1154503173769x − 0.03292788357009x² + 0.0016620515695x³ | −1/8 + 0.12804449435684223x − 0.03607236628296522x² + 0.00978902653112931x³ + 0.000046636574992808824x⁴ |
| residual orders (m = 0..3) | [5, 3, 3, 2] | [4, 3, 2, 1] (still meets the joint 4th-order conditions, no spare order) |

**Solver steps (sound-in-L prototype).**
1. Predictor: FGMRES(10) on (I − (2/3)Δt L_tot), full 3-field system (the energy-row reduction no longer applies), preconditioned by the elimination solve.
2. Residual G(u) = −E u + Δt W_{n+1} N(u) + Δt² W_d Ṅ(u) + F. Slope Ṅ by finite difference, c = 1e-7.
3. Chord matrix, frozen at u_n: A v = E v − Δt n_{n+1}(J_n v − L_tot v) − Δt² n_d (J_n − L_tot) J_n v. Two FD products per A·v.
4. Preconditioner M = (I − γ_E Δt L_tot)⁵ = five factor solves. Each factor (I − θΔt L_tot)v = r, θ = γ_E, by elimination:
   m = r_m − θΔt(γ_gas−1) D δE;
   S δE = r_E − θΔt D(h r_m), S = I − θ²Δt²(γ_gas−1) D h D − θΔt K_sym (K_sym = symmetrised frozen-κ heat term);
   δρ = r_ρ − θΔt D m.
   S solved by Jacobi-CG to 1e-3.
5. FGMRES(10), inner tolerance 1e-3, caps 10 passes / 100 inner iterations.
6. Stop rule: ‖G‖ ≤ max(1e-6‖G0‖, 10·floor). Known defect: the floor can be ‖G0‖ itself, so iterates up to 10‖G0‖ are accepted.

**Residual variants (from the at-rest blocker study on).**
- Full residual: production WENO5-Z in G.
- Frozen at u_n: WENO5-Z nonlinear weights captured at u_n and held fixed inside G; chord product = the frozen-weight JVP at u_n.
- Linearised about the predictor: f_G(u) = f(u^P) + J_fz(u^P)(u − u^P).
- Floored norm: momentum scale = max(max|m|, ρ̄c̄) instead of max|m|.

**Δt conventions.**
- y = wave frequency × Δt. 1D, 16 cells per wavelength: acoustic CFL = 2.55·y.
- 3D seeded waves: h_RK3 = 1.4316e-2 = 0.9 Δx / c_max. y = M·y₁ with y₁ = 0.35337 (16 cells), 0.70541 (8 cells), 1.26540 (4 cells). Acoustic CFL = 0.8999·M.
- The inner operator in the scalar model at z_L = 0 is μ = 1 − (29/48)z + z²/8. It turns indefinite at y = 2√2 = 2.83.

---

## A. Scalar and 1D tests (laptop CPU)

### A1. Scalar stability map with sound in L

1. **Task name.** Scalar stability map of the new scheme with a complex heat-plus-sound eigenvalue in L.
2. **What it is.** The scalar step is mapped over z_L = x_h + i·y_ac and over z_N in the closed left half-plane, with both signs of Im z_N. It records ρ, the Schur–Cohn margins, |a| and Re μ.
3. **Goal.** ρ ≤ 1 and Re μ > 0 for |z_N| ≤ 2. This is the first pilot gate.
4. **Scheme.** The scalar model of the step above, option B weights. L_tot = heat + sound collapses to one complex z_L. Exponential factor R(z) = P/E.
5. **Test problem.** Scalar. x_h ∈ [−100, 0], y_ac ∈ [0, 100], |z_N| ≤ 3, arg z_N ∈ [90°, 270°].
6. **Δt.** Folded into z. y_ac up to 100 corresponds to acoustic CFL up to about 255 at 16 cells (computed here).
7. **Comparison methods.** None. Internal check: ρ matches the production scalar-roots function to 7e-15. Schur–Cohn agrees with root-based ρ at every point.
8. **Results.**

   | z_N set | max ρ | fraction ρ > 1 | min |a| | min Re μ |
   |---|---|---|---|---|
   | same sign as y_ac, |z_N| ≤ 2 | 1.0000 | 0 | 1.000 | 0.500 |
   | same sign, |z_N| ≤ 3 | 1.0000 | 0 | 1.000 | −0.125 |
   | opposite sign, |z_N| ≤ 2 | **2.099** | 0.18% | 0.319 | 0.105 |
   | opposite sign, |z_N| ≤ 3 | **6.18** | 0.27% | 0.096 | −0.40 |
   | negative real axis, |z_N| ≤ 3 | 0.999 | 0 | 1.000 | 0.95 |

   Opposite sign = sound travelling against a flow (z_L ≈ +i·y, z_N ≈ −i·Ma·y).

   | y_ac | smallest |z_N| with ρ > 1 (x_h = 0) | ρ at Mach-0.3 Doppler point z_N = −0.3i·y_ac |
   |---|---|---|
   | 0.35 | 0.017 | 1.0000033 |
   | 1 | 0.048 | 1.00134 |
   | 1.5 | 0.075 | 1.0105 |
   | 2 | 0.107 | 1.0378 |
   | 3 | 0.192 | 1.172 |
   | 5 | 0.533 | 1.485 |
   | 7 | 1.242 | 1.286 |
   | ≥ 10 | none | — |

   - With heat x_h ≤ −2, nothing in |z_N| ≤ 3 is unstable.
   - |R(iy)| ≤ 1 on (1e-6, 200]: 0.9892 at y = 2, 0.8445 at 5, 0.3288 at 20, 0.0687 at 100.
   - Extension past the box. WENO5's grid-scale dissipation stays in N and grows with the acoustic CFL. Min Re μ on the sound-wave locus:

     | acoustic CFL | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 20 | 46 |
     |---|---|---|---|---|---|---|---|---|---|
     | min Re μ | 1.00 | 0.945 | 0.73 | 0.45 | 0.105 | −0.30 | −0.77 | −8.9 | −59 |

     Re μ = 0 at acoustic CFL 8.28. ρ ≤ 1 still holds there: the step stays stable, but the inner solve turns indefinite.
9. **Verdict.** Fail. Sound against a flow with weak heat gives ρ > 1 (up to 2.1 inside |z_N| ≤ 2). The inner solve turns indefinite past acoustic CFL 8.3. Consistency: the 1D Mach-0.3 wave (A3) reproduces these ρ values to 0.3%.

### A2. The acoustic operator and its factor solve

1. **Task name.** Derivation, dispersion match and elimination solve of the acoustic factor (I − θΔt L_tot).
2. **What it is.** L_ac is checked symbolically and numerically. Its dispersion is compared to WENO5's linear limit. The factor is solved by eliminating m and δρ to one scalar energy equation, solved by Jacobi-CG.
3. **Goal.** An exact and cheap factor solve. This is the second pilot gate.
4. **Scheme.** The elimination in step 4 of the common solver steps. The heat term enters in symmetrised form K_sym = (ρc_v)^(−1/2) K (ρc_v)^(−1/2).
5. **Test problem.** 1D, N = 64, 128, 256.
   - Uniform gas: ρ = 1, p = 0.6, c = 1.
   - Heater-like: T = 1e-3 + 0.5 exp(−((x−0.5)/0.08)²), p = 6e-4, κ = 0.216 T³, γ_gas = 5/3. Density contrast 500.
6. **Δt.** θ × acoustic CFL = 1, 5, 20, 50.
7. **Comparison methods.** Direct 3N × 3N solve (accuracy). The production heat-only factor on the same profile and Δt (cost).
8. **Results.**
   - Symbolic: the Euler flux Jacobian at m = 0 is [[0,1,0],[0,0,γ−1],[0,h,0]], eigenvalues 0, ±c. True.
   - Discrete spectrum = ±i c σ6(θ)/Δx to 1.9e-14. Acoustic energy conserved.
   - Dispersion: upwind-5 imaginary symbol = σ6 to 2.2e-16 (exact). Nonlinear WENO5-Z leaves −12.8% at 3 cells and −3.1% at 4 cells per wavelength. That residual frequency has the opposite sign to z_L, so it falls in the unstable half of A1.
   - All 60 configurations match the direct solve; worst 3.5e-13.
   - The production (non-symmetrised) heat form makes S indefinite (min eigenvalue down to −57). CG fails.
   - Checkerboard mode passes through unchanged; never amplified in the energy norm.
   - Cost per factor, N = 256, CG tolerance 1e-3, in units of one frozen-κ heat application:

     | background | θ·CFL 1 | 5 | 20 | 50 |
     |---|---|---|---|---|
     | uniform, no heat | 19 | 61 | 159 | 288 |
     | heater, no heat | 19 | 49 | 120 | 157 |
     | heater, with heat | 293 | 297 | 287 | 300 |
     | production heat-only factor | 75 | 89 | 109 | 114 |
     | ratio, with heat / heat-only (computed here) | 3.9 | 3.3 | 2.6 | 2.6 |
9. **Verdict.** Pass. The operator and the elimination are exact. One factor costs 2.6–3.9× the heat-only factor. M needs five of them per inner iteration.

### A3. 1D step with sound in L at rest

1. **Task name.** 1D marches of the new scheme with sound in L: wave at rest, wave in a Mach-0.3 flow, advected entropy spot.
2. **What it is.** A numpy mirror of the production step. The step algebra is imported unchanged. L_tot = L_ac (κ = 0). 20 steps per case.
3. **Goal.** Stable marches with flat inner iterations. Third pilot gate.
4. **Scheme.** The step above, option B weights, full residual, production per-field norm, all common solver steps.
5. **Test problem.** 1D WENO5-Z + HLLC mirror, no limiter. Waves: N = 64, 16 cells per wavelength, amplitude 1e-4. Spot: ρ = 1 + 0.2 exp(−((x−0.5)/0.05)²), Mach 0.3, N = 128.
6. **Δt.** Waves y = 0.35–18 (acoustic CFL 0.89–46). Spot at convective CFL 0.5, 1, 2 (acoustic CFL 1.67, 3.33, 6.67).
7. **Comparison methods.** Linear prediction (same scheme on the 3×3 Fourier symbols), same Δt. |R(iy)|, same y.
8. **Results.**

   Wave at rest, WENO5-Z, production norm:

   | y | acoustic CFL | outcome | ratio | |R(iy)| | inner its/pass (max) | capped steps |
   |---|---|---|---|---|---|---|
   | 0.35 | 0.89 | 20 steps | 0.99994 | 1.00000 | 39 (100) | 15 |
   | 0.7 | 1.78 | 20 steps | 0.99983 | 0.99995 | 89 (100) | 20 |
   | 1.0 | 2.55 | 20 steps | 0.99945 | 0.99962 | 94 (100) | 20 |
   | 1.5 | 3.82 | non-finite at step 13 | — | 0.99698 | 67 (100) | 11 |
   | 2.0 | 5.09 | grew 1e4× in 5 steps | — | 0.98916 | 100 | 5 |
   | 3.5–18 | 8.9–46 | non-finite or 1e3× in 2–6 steps | — | — | 26–100 | all |

   Diagnostic variants, wave at rest:

   | variant | runs 20 steps up to | inner its/pass at y = 0.35 / 1 / 2 / 3.5 / 7 |
   |---|---|---|
   | linear-weight flux, production norm | y ≤ 2 | 1.0 / 3.5 / 52 / fail / fail |
   | linear weights + floored norm | y ≤ 3.5 (5–10 stable at wall limit; 18 non-finite) | 1.5 / 3.3 / 22 / 70 / 99 |
   | WENO5-Z, amplitude 1e-2 | 0.35 only | 12 / 43 / 70 / 47 / 15 |
   | WENO5-Z, amplitude 1e-4, floored norm | ≤ 0.7 | 31 / 94 / 70 / 35 / 29 |

   Wave in a Mach-0.3 flow, linear weights:

   | y | acoustic CFL | against the flow, measured | linear prediction | scalar ρ (A1) | with the flow, measured |
   |---|---|---|---|---|---|
   | 0.35 | 0.89 | 0.99997 | 0.99997 | 1.0000033 | 0.99992 |
   | 0.7 | 1.78 | 1.00010 | 1.00010 | 1.000027 | 0.99931 |
   | 1.0 | 2.55 | 1.00113 | 1.00113 | 1.00134 | 0.99592 |
   | 1.5 | 3.82 | 1.00975 | 1.00975 | 1.0105 | 0.97274 |
   | 2.0 | 5.09 | 1.0347 | 1.0347 | 1.0378 | 0.92445 |
   | 3.5 | 8.91 | 1.2323 | 1.2323 | — | 1.249 |

   Entropy spot:

   | convective CFL | WENO5-Z | linear weights |
   |---|---|---|
   | 0.5 | non-finite at step 19; 13 capped | 20 steps, 8.1 its/pass, 0 capped |
   | 1 | non-finite at step 10; 10 capped | 20 steps, 48 its/pass, 0 capped |
   | 2 | non-finite at step 7; 6 capped | non-finite at step 19 |

   - The stop rule accepted iterates with ‖G‖/‖G0‖ up to 5.5 on the spot.
   - Production norm scales momentum by the 1e-4 wave amplitude: condition number of A·M⁻¹ 8.7e7 against 13 unscaled.
   - The FD product through WENO5-Z near flat states is strongly nonlinear: dense A·M⁻¹ at y = 2 has min Re λ = −2.4 (linear weights +0.93).
   - Incident: the first spot run reported "ok" for marches that had gone non-finite. Rerun; rows superseded; logged.
9. **Verdict.** Fail. Unstable from y = 1.5 at rest with WENO5-Z. Inner iterations not flat. Spot non-finite at every CFL. With linear weights, growth against the flow matches the linear prediction to 4–5 digits. So the counter-flow growth is the scheme, not the solver. The GPU pilot gate was not met.

### A4. Fix 1 for the counter-flow instability: velocity in L

1. **Task name.** Linearise the acoustic operator about the local velocity.
2. **What it is.** L becomes the full Euler flux Jacobian, including the velocity. The Doppler shift moves from N into L.
3. **Goal.** Remove ρ > 1 for sound against a flow. Measure the factor cost.
4. **Scheme.** The step above with L_tot = L_euler (+ heat), option B weights. The factor is no longer a closed scalar elimination. It is solved by block FGMRES on the 3-field system, preconditioned by the at-rest elimination.
5. **Test problem.** Scalar model; 1D Mach-0.3 waves and spot; factor tests at Mach 0.05 / 0.3 / 0.9, uniform and heater background, N = 256.
6. **Δt.** θ·CFL_ac = 1–50; y = 0.35–18 (acoustic CFL 0.89–46).
7. **Comparison methods.** The at-rest factor (cost), same θ·CFL. Linear prediction, same y.
8. **Results.**
   - Scalar: max ρ = 1 + 4e-16 when N holds only WENO dissipation. With a leftover imaginary part δ in N: 1.0009 / 1.028 / 1.27 for |δ| = 0.1 / 0.3 / 1.
   - Dissipation limit moves the wrong way: acoustic CFL 8.3/(1 + Ma) = 7.9 / 6.4 / 4.4 at Mach 0.05 / 0.3 / 0.9.
   - 1D against a Mach-0.3 flow, linear weights + floor:

     | y | 0.35 | 1 | 2 | 3.5 | 7 | 18 |
     |---|---|---|---|---|---|---|
     | ratio (prediction) | 0.99996 (same) | 0.99984 (same) | 0.99762 (same); before 1.0347 | 0.97617 (same) | 0.85032 (same) | fails |
     | inner its/pass | 2 | 4.3 | 14 | 31 | 82 | 100 |
     | WENO5-Z, production norm | 0.99996, capped | non-finite step 5 | non-finite step 1 | non-finite step 6 | non-finite step 3 | non-finite step 1 |

   - Factor cost, iterations → cost (at-rest factor in brackets):

     | background | Mach | θ·CFL 1 | 5 | 20 | 50 |
     |---|---|---|---|---|---|
     | uniform | 0.05 | 74 (19) | 318 (60) | 2252 (171) | 7696 (235) |
     | uniform | 0.3 | 148 (19) | 1171 (60) | 10604 (171) | 39639 (240), not to 1e-12 |
     | uniform | 0.9 | 467 | 10219 | no convergence | no convergence |
     | heater, with heat | 0.3 | 511 (277) | 1061 (303) | 2376 (303) | 7210 (307) |
     | heater, with heat | 0.9 | 761 | 2046 | 11990 | no convergence |

     Ratios (computed here): uniform Mach 0.05: 3.9 / 5.3 / 13 / 33×. Uniform Mach 0.3: 7.8 / 20 / 62 / 165×. Heater Mach 0.3: 1.8 / 3.5 / 7.8 / 23×.
   - Entropy spot, linear weights: 20 steps at convective CFL 0.5, 1 and 2 (before: non-finite at 2). WENO5-Z: still non-finite at CFL 1 and 2.
9. **Verdict.** Removes the counter-flow instability. The factor costs 2–5× only at low θ·CFL; it reaches 13–165× at θ·CFL 20–50 and fails at Mach 0.9. WENO5-Z marches still fail beyond y ≈ 1. Kept as the high-Mach route only; it would need an advection preconditioner.

### A5. Fix 2 for the counter-flow instability: re-derived weights

1. **Task name.** Re-derive the four weight numerators with the acoustic operator kept at rest.
2. **What it is.** A global search over degree-4 and degree-5 numerator sets. Constraints: the joint 4th-order conditions, W_d < 0 on x < 0, no growing-mode pole on [−100, 0], ρ ≤ 1 on a target.
3. **Goal.** ρ ≤ 1 on the whole Doppler line (full target), or inside |z_N| ≤ 2, the convective cap of the inner solve (relaxed target).
4. **Scheme.** The step above, at-rest L_ac, same γ_E, E, P and R. New numerators = the relaxed set in the common table.
5. **Test problem.** Scalar box (40 × 2000 × 40 × 73 points). 1D waves, linear weights + floored norm.
6. **Δt.** y = 1–10 (acoustic CFL 2.55–25.5).
7. **Comparison methods.** Option B weights, same y.
8. **Results.**
   - Full target: no admissible set found. The obstruction is a pole of the amplification factor on the Doppler line. Option B has one at y = 5.37, Ma = 0.656; option B's max ρ on the full line is 170. This is a search with a hard barrier, not a proof.
   - Relaxed set against option B:

     | check | relaxed set | option B |
     |---|---|---|
     | max ρ, |z_N| ≤ 2 | 1 − 1.4e-14 | 2.106 |
     | max ρ, |z_N| ≤ 2.5 / ≤ 3 | 1.13 / 1.41 | 3.15 / 6.25 |
     | min Re μ, |z_N| ≤ 2 | 0.29 | 0.105 |
     | dissipation limit (acoustic CFL) | 15.6 | 8.3 |
     | smallest Doppler |z_N| with ρ > 1 at x_h = 0 | 2.12 | 0.0026 |
     | max ρ, real axis and left sector | 0.9995 | 0.9995 |
     | |R(iy)| at y = 2 / 5 / 20 | 0.9892 / 0.8445 / 0.3288 | same |
     | local error |ξ − e^z| | 0.96–2.1× option B | 1 |

   - 1D check:

     | test | y = 1 | 2 | 3.5 | 5 | 7 |
     |---|---|---|---|---|---|
     | against Mach 0.3: ratio (option B) | 0.99912 (1.0011) | 0.9713 (1.0347) | 0.943, 16 capped (1.2323) | — | fails; Doppler |z_N| = 2.1 |
     | at rest: ratio / |R(iy)| | — | 0.98891 / 0.98916 | 0.92967 / 0.92987 | 0.84447 / 0.84454 | 0.72863 / 0.72867 |
     | at rest: inner its/pass (option B) | — | 11 (22) | 34, 0 capped (70, 18 capped) | 81 (90) | 100 (99) |

   - Incident: the first search returned an inadmissible optimum (penalty weaker than the objective). Redone with a hard barrier; logged.
9. **Verdict.** The relaxed set removes the counter-flow growth inside |z_N| ≤ 2 and fails exactly where the scalar model says (y = 7). It costs nothing per step. Accuracy is the same order, error constant up to about 2× larger. It is the sound-in-L candidate. Neither fix touches the at-rest WENO5-Z blocker.

---

## B. The sound cap of the scheme without sound in L (GPU, ORCD L40S)

Why these entries are here: they measure the acoustic step limit that sound in L is meant to lift.

Scheme for all of B: the new scheme with **L = exact heat Jacobian only** (no L_ac), option B weights, production settings (heat-only preconditioner, FGMRES(10), τ_in 1e-3, caps 10/100, stop rule with the 10·floor clause), FD slope c = 1e-7. On the seeded waves κ₀ = 0, so L = 0, x = 0, and the step reduces to the constant weights 29/48, 5/12, −1/48, −1/8. Its inner operator is then exactly μ = 1 − (29/48)z + z²/8.

Test problem for B1, B3, B4: seeded sound wave on a 64³ periodic box. Gas at rest at the Taylor–Green 64³ mean state, κ₀ = 0. Right-going plane wave along x, relative amplitude 1e-4, at 16, 8 or 4 cells per wavelength.

### B1. Where the solver caps on seeded waves

1. **Task name.** Solver cap of the scheme without sound in L on seeded waves of 16, 8 and 4 cells per wavelength.
2. **What it is.** A grid of Δt per wavelength, 20 steps each. A cell fails if any pass exceeds 50 inner iterations, a cap is hit, or the march goes non-finite.
3. **Goal.** Measure the cap in Δt.
4. **Scheme.** As stated for B.
5. **Test problem.** Seeded waves.
6. **Δt.** y = 0.05 to 5; Δt = (y/y₁)·h_RK3.
7. **Comparison methods.** RK3 at h_RK3 (acoustic CFL 0.9), accumulated over ⌈M⌉ substeps.
8. **Results.** (M and acoustic CFL computed here from y.)

   | cells/λ | last pass → first fail (y) | M | acoustic CFL | first y with > 50 inner its (M, CFL) | first non-finite y (M, CFL) |
   |---|---|---|---|---|---|
   | 16 | 0.2 → 0.3 | 0.57 → 0.85 | 0.51 → 0.76 | 0.3 (0.85, 0.76), one step | 2 (5.66, 5.09) |
   | 8 | 0.5 → 1 | 0.71 → 1.42 | 0.64 → 1.28 | 1 (1.42, 1.28) | 3.5 (4.96, 4.46) |
   | 4 | 0.1 → 0.2 | 0.08 → 0.16 | 0.07 → 0.14 | 1.5 (1.19, 1.07) | 2.5 (1.98, 1.78) |

   Damping when the march survives with capped steps: 16 cells y = 1.5, ratio 0.995 (RK3 0.998); 8 cells y = 3, ratio 0.887 (RK3 0.960).
9. **Verdict.** By the inner-iteration criterion the cap sits at acoustic CFL 0.76–1.28, i.e. Δt ≈ 0.85–1.42 h_RK3, for every wavelength. The 4-cell wave fails earlier by outer stalls (contraction about 0.56 per pass, 10-pass cap), not by inner iterations. The cap follows Δt, not the seeded wave (see B3).

### B2. Taylor–Green 64³ at 2–6 times the RK3 step

1. **Task name.** Taylor–Green 64³ at 2, 3, 4 and 6 times the RK3 step.
2. **What it is.** A physical case pushed past 3× the RK3 step.
3. **Goal.** Does Taylor–Green cap like the waves?
4. **Scheme.** As stated for B, with the real heat L (κ = 0.05 T³).
5. **Test problem.** Taylor–Green vortex, Mach 0.35, 64³, from t = 1.2000025. h_RK3 = 4.0802e-4, heat-limited.
6. **Δt.** M = 2, 3, 4, 6 (Δt = 8.16e-4 to 2.448e-3); 10 steps. Largest sound y = M × 0.078 = 0.16–0.47 (computed here from the Arnoldi |Im| in B3). Acoustic CFL of h_RK3 not recorded for 64³ (0.018 per direction at 128³).
7. **Comparison methods.** RK3 at h_RK3, accumulated.
8. **Results.**

   | M | passes per step | max inner its | capped | largest final ‖G‖/‖G0‖ | error at step 10 |
   |---|---|---|---|---|---|
   | 2 | 3 | 5 | 0 | 2.3e-7 | 1.1e-9 |
   | 3 | 3–5 | 8 | 0 | 7.2e-7 | 3.9e-9 |
   | 4 | 4–6 | 10 | 0 | 8.2e-7 | 1.0e-8 |
   | 6 | 5–10 | 36 | 0 | 3.0e-5 (accepted by the 10·floor clause) | 6.1e-8 |
9. **Verdict.** No acoustic cap up to 6×, because Taylor–Green's RK3 step is heat-limited: sound sits at y ≤ 0.47, far inside 2√2. Bearing on sound in L: on this case sound in L is not needed at these multiples. The last step at 6× was accepted unconverged.

### B3. Acoustic extremes re-measured

1. **Task name.** 40-vector Arnoldi on h_RK3·(J − L) on every state, with mode location.
2. **What it is.** Largest-|Re| and largest-|Im| Ritz values per state, and where the modes sit.
3. **Goal.** Explain why the cap follows Δt and not the seeded wave.
4. **Scheme.** None (operator only).
5. **Test problem.** All states, including the three waves.
6. **Δt.** h_RK3 of each state.
7. **Comparison methods.** Earlier gate extremes, reproduced to 5e-10.
8. **Results.** Largest-|Im| Ritz value (Re, Im) per h_RK3; residuals 2–28%, read ±20%.

   | state | (Re, Im) |
   |---|---|
   | Taylor–Green 64³ | (−0.018, 0.078) |
   | Taylor–Green 128³ | (−0.0085, 0.040) |
   | blast 64³ | (−0.074, 0.247) |
   | blast 128³ | (−0.032, 0.124) |
   | weak heater 64³ | (−0.0025, 0.0088) |
   | weak heater 128³ | (−0.0013, 0.0046) |
   | strong heater 128³ | (−0.00017, 0.00076) |
   | conduction bump 64³ | (−0.94, 1.44) |
   | wave 16 / 8 / 4 cells | (−0.64, 1.90) / (−0.64, 1.87) / (−0.66, 1.82) |

   Largest |Re| = a 2-cell checkerboard mode in every state. Largest |Im| = a diagonal sound mode of the background gas, present in all three wave states.
9. **Verdict.** The waves' fastest mode is the diagonal sound mode at |Im| ≈ 1.9 per h_RK3. 2√2/1.9 ≈ 1.5, near the measured onset (but see Unreconciled: with the real part included, indefiniteness comes later, at M ≈ 2.1–2.3). The source report's sentence that h_RK3 is already acoustic for Taylor–Green and the heaters is wrong; they are heat-limited.

### B4. Earlier scheme against the new scheme on seeded waves

1. **Task name.** Earlier scheme (slope at the predictor) against the new scheme (implicit slope) on 16-, 8- and 4-cell waves.
2. **What it is.** Both schemes, same cells, 20 steps.
3. **Goal.** Show the earlier scheme's growth and the new scheme's damping on sound.
4. **Scheme.** New scheme as stated for B. Earlier scheme: slope and top-rung term evaluated once at the predictor u^P, only N implicit, predictor tolerance 1e-6, same stop rule. Both without sound in L.
5. **Test problem.** Seeded waves.
6. **Δt.** y = 0.5, 1, 1.5, 2, 2.5 (computed here):
   - 16 cells: M = 1.42 / 2.83 / 4.25 / 5.66 / 7.08; acoustic CFL 1.27 / 2.55 / 3.82 / 5.09 / 6.37.
   - 8 cells: M = 0.71 / 1.42 / 2.13 / 2.84 / 3.54; CFL 0.64 / 1.28 / 1.91 / 2.55 / 3.19.
   - 4 cells: M = 0.40 / 0.79 / 1.19 / 1.58 / 1.98; CFL 0.36 / 0.71 / 1.07 / 1.42 / 1.78.
7. **Comparison methods.** Scalar ρ(iy) of each scheme, same y.
8. **Results.** Mean amplitude ratio over steps 3–20 [min, max], capped steps among steps 3–20.

   16 cells:

   | y | earlier, measured | new, measured | earlier ρ(iy) | new ρ(iy) |
   |---|---|---|---|---|
   | 0.5 | 4.45 [0.982, 59.7], 6 cap, non-finite after 19 | 0.9999, 12 cap | 1.0006 | 1.0000 |
   | 1 | 2.16 [0.46, 10.2], 3 cap, non-finite after 12 | 0.9994, 18 cap | 1.0393 | 0.9995 |
   | 1.5 | 547 [1.31, 1093], non-finite after 4 | 0.9950, 18 cap | 1.3322 | 0.9953 |
   | 2 | 7.80, non-finite after 5 | 3.27, non-finite after 7 | 1.9200 | 0.9789 |
   | 2.5 | 3.46, non-finite after 5 | 3.61, non-finite after 6 | 2.7033 | 0.9445 |

   8 cells:

   | y | earlier | new |
   |---|---|---|
   | 0.5 | 0.9978, 1 cap | 0.9973, 0 cap |
   | 1 | 1.0185, 7 cap | 0.9943, 11 cap |
   | 1.5 | 2.32, non-finite after 15 | 0.9880, 15 cap |
   | 2 | 2.78, non-finite after 9 | 0.9707, 17 cap |
   | 2.5 | 20.9, non-finite after 4 | 0.9361, 18 cap |

   4 cells:

   | y | earlier, measured | new, measured | earlier, predicted | new, predicted (z = iy) |
   |---|---|---|---|---|
   | 0.5 | 0.9334 | 0.9343, 2 cap | 0.955 | 0.956 |
   | 1 | 0.866, 5 cap | 0.872, 8 cap | 0.918 | 0.914 |
   | 1.5 | 0.799, 7 cap | 0.839, 9 cap | 1.054 | 0.879 |
   | 2 | 1.397, 5 cap | 1.444, 6 cap | 1.470 | 0.847 |
   | 2.5 | 2.12, non-finite after 14 | 2.26, non-finite after 17 | 2.100 | 0.812 |
9. **Verdict.** The earlier scheme grows as its scalar model predicts (1.0005 per step at y = 0.5 against ρ 1.0006) and goes non-finite. The new scheme follows its ρ on the 16-cell wave up to y = 1.5, though most steps capped. The 4-cell "1.44" was resolved later: with raised solver caps, the only converged steps decay at 0.806 against ρ = 0.805 at the measured complex eigenvalue z₁ = −0.156 + 1.265i. The growth was solver pollution in other x-modes injected by stalled steps.

### B5. Floored-momentum norm arm

1. **Task name.** The same wave cells with the momentum scale floored at ρ̄c̄.
2. **What it is.** At rest the production norm scales momentum by its own max, about the 1e-4 amplitude. This arm uses max(max|m|, ρ̄c̄ = 1.0178) in the stop test, FGMRES scaling and logged ratios.
3. **Goal.** Is the norm scaling the driver of the cap?
4. **Scheme.** New and earlier schemes as B4, floored norm only.
5. **Test problem.** Seeded waves.
6. **Δt.** As B4, plus y = 3, 4, 5 on 16 and 8 cells (16 cells: M 8.49 / 11.3 / 14.1, CFL 7.6 / 10.2 / 12.7; computed here).
7. **Comparison methods.** The production-norm arm, same y.
8. **Results.** Capped steps counted over all 20 steps here.

   | cells/λ | y | new, production norm | new, floored | earlier, production | earlier, floored |
   |---|---|---|---|---|---|
   | 16 | 0.5 | 0.9999, 12 cap | 0.9999, 11 cap | 4.45, non-finite at 19 | 11.8, 8 cap, 20 steps finite |
   | 16 | 1 | 0.9994, 20 cap | 0.9994, 20 cap | non-finite at 12 | non-finite at 9 |
   | 16 | 1.5 | 0.9950, 20 cap | 0.9950, 20 cap | non-finite at 4 | non-finite at 4 |
   | 16 | 2 | non-finite at 7 | **0.9786, 20 steps, all capped** | non-finite at 5 | non-finite at 6 |
   | 16 | 2.5–5 | non-finite at 5–6 | non-finite at 4–7 | non-finite at 5 | non-finite at 5 |
   | 8 | 0.5 | 0.9973, 0 cap | 0.9973, 0 cap | 0.9978, 1 cap | 0.9978, 1 cap |
   | 8 | 1 / 1.5 / 2 / 2.5 / 3 | 0.994 / 0.988 / 0.971 / 0.936 / 0.886, 12–20 cap | identical to 4 digits, 10–20 cap | non-finite from 1.5 | non-finite from 1.5 |
   | 4 | 1 | 0.872, 9 cap | 0.850, 8 cap | 0.866, 5 cap | 0.866, 4 cap |
   | 4 | 1.5 | 0.839, 9 cap | 0.788, 12 cap | 0.799, 7 cap | 0.820, 11 cap |
   | 4 | 2 | 1.44, 7 cap | 1.59, 2 cap | 1.40, 6 cap | 1.48, 3 cap |
9. **Verdict.** On the 3D GPU waves the norm is not the driver of the cap: inner counts and cap counts barely move. One cell changed (16 cells, y = 2: survives at 0.9786 against ρ 0.9789). Note the contrast with the 1D sound-in-L step, where the floored norm did help (A3, C1).

---

## C. The at-rest WENO5-Z blocker and the frozen-weight residual (laptop)

Common to C1, C3, C4: 1D prototype, sound in L at rest, **relaxed weights**, κ = 0, FD slope c = 1e-7, 1D WENO5-Z + HLLC mirror (ε = 1e-40).

### C1. Chord, norm and residual variants against the WENO5-Z blocker

1. **Task name.** Sixteen variant combinations on twelve 1D cells to remove the at-rest WENO5-Z blocker.
2. **What it is.** Four chord/norm variants alone and combined: floored norm; frozen-weight products in A; larger FD step (1e-5, 1e-4); A from the linear-weight flux. Then residual-side variants: weights frozen inside G.
3. **Goal.** WENO5-Z marches that pass inside the scalar limits.
4. **Scheme.** The sound-in-L step, relaxed weights, stop rule with the 10·floor clause, caps 10/100. Residual variants: frozen at u_n; frozen at u^P; linearised about u^P.
5. **Test problem.** Wave at rest y = 0.35, 1, 2, 3.5, 7, 18. Counter-flow Mach-0.3 wave y = 1, 2, 3.5. Entropy spot at convective CFL 0.5, 1, 2.
6. **Δt.** Acoustic CFL = 2.55·y: rest 0.89 / 2.55 / 5.1 / 8.9 / 17.8 / 46; counter-flow 2.55 / 5.1 / 8.9; spot acoustic CFL 1.67 / 3.33 / 6.67. In-limit cells (9): rest y ≤ 3.5, counter-flow y ≤ 3.5 (Doppler |z_N| ≤ 1.05), spot CFL ≤ 1.
7. **Comparison methods.** Linear prediction of the same scheme, same Δt. RK3 with full WENO5-Z at acoustic CFL 0.4 (answer reference).
8. **Results.** Pass = 20 finite steps, no capped step, ratio within 2% of prediction.

   | variant | cells passed (of 12) |
   |---|---|
   | FD step 1e-7 (production), 1e-5, 1e-4, each ± floor | 0 |
   | frozen-weight products in A | 0 (1 with floor) |
   | A from the linear-weight flux | 2 (3 with floor) |
   | G with weights frozen at u_n | 7 |
   | **G with weights frozen at u_n + floored norm** | **8 (8 of the 9 in-limit cells)** |
   | G with weights frozen at u^P | 6 (7 with floor) |
   | G linearised about u^P | 6 (6 with floor) |

   Winning combinations in detail:

   | cell | frozen at u_n + floor: ratio (prediction); its/pass; passes | linearised about u^P + floor |
   |---|---|---|
   | rest y = 1 | 0.999451 (0.999449); 6.3; 2.0 | 0.999450; 5.2; 2.0 |
   | rest y = 2 | 0.988885 (0.988875); 14.5; 3.0 | 0.988876; 11.1; 2.0 |
   | rest y = 3.5 | 0.929646 (0.929642); 52; 3.0 | inner cap 100 hit |
   | counter-flow y = 2 | 0.97131 (0.96079); 66; 3.0 | 0.97131; 66; 2.0 |
   | spot CFL 0.5 | 13 its; 3.0; ρ error 2.7e-4 | 13; 2.0; 2.7e-4 |
   | spot CFL 1 | 37 its; 4.0; ρ error 3.3e-3 | 59; 2.1; 2 capped |

   Answer change from freezing (relative to the reference perturbation):

   | cell | frozen G vs full G | frozen at u_n vs at u^P | scheme error vs RK3 |
   |---|---|---|---|
   | rest y = 0.35 | 1.6e-5 – 6.1e-5 | 6.9e-5 | 1.1e-3 |
   | rest y = 1 | 4.8e-5 – 2.2e-4 | 2.2e-4 | 6.7e-3 |
   | counter-flow y = 1 | 3.2e-5 – 1.5e-4 | 1.6e-4 | 2.0e-2 |
   | spot CFL 0.5 | 5e-6 – 2.5e-5 | 7.6e-6 | 1.2e-4 |

   - FD product through WENO5-Z is non-additive by 0.15 at a 1e-4 wave (frozen product 1e-7).
   - With the full residual the chord stalls at 3–4% of G0 after pass 1. The 10·floor clause accepted ‖G‖/‖G0‖ up to 7.4. Grid-scale share went 1e-6 → 0.014 → 0.59 → 0.76 in 4 steps, then NaN.
   - Moving gas: the preconditioned chord operator has 18 eigenvalues with Re < 0 at counter-flow y = 2 and 40 (min −1.98) at y = 3.5. At rest y = 3.5 it is definite (min Re 1.000).
   - Incident: the agent deleted its own smoke output before the full run; regenerated; logged.
9. **Verdict.** The blocker is in G, not in A: WENO5-Z is non-smooth near flat states. Freezing the weights inside G fixes it. Sound in L at rest reaches acoustic CFL ≥ 8.9; in a Mach-0.3 flow about 5. The answer change from freezing is 0.2–21% of the scheme's own error (computed here; the source says 2–15%, see Unreconciled).

### C2. GPU pilot code on a laptop toy (not submitted)

1. **Task name.** Sound-in-L GPU pilot code, laptop toy test.
2. **What it is.** A subclass of the production step with L_tot = exact heat + L_ac, the elimination preconditioner, relaxed weights, the residual linearised about u^P, and the floored norm. Run on a 16³ CPU-JAX toy.
3. **Goal.** Plumbing and mechanism test before any GPU run.
4. **Scheme.** The full sound-in-L step: L_tot = exact heat JVP + 3D L_ac (6th-order central); M⁻¹ = five elimination solves with jitted Jacobi-CG; FGMRES predictor preconditioned by the elimination; relaxed weights installed in memory; residual linearised about u^P using the existing frozen-weight JVP; floored norm. Control = the production step.
5. **Test problem.** 16³ Euler WENO5-Z toy (Lax–Friedrichs splitting, ε = 1e-30) plus the production heat term.
6. **Δt.** Sound wave at y = 1, 2, 3.5. Driver at M = 20 (acoustic CFL 6) and M = 60 (acoustic CFL 18).
7. **Comparison methods.** Production step, same Δt. |R(iy)|.
8. **Results.**
   - L_ac in JAX vs numpy: 7e-17. Elimination vs dense: 2.1e-14 with heat, 3.8e-14 without. Weights' order residual 2.2e-16.
   - Wave y = 1: all stable; 43 / 9 / 6 / 7 its per pass (production / full residual / linearised / + floor).
   - Wave y = 2: production NaN; full residual NaN at step 5; linearised (± floor) passes, 15–16 its, 2 passes, ratio 0.98877 vs |R(2i)| 0.98916.
   - Wave y = 3.5: all fail (the toy's dissipation is about 1.3× HLLC's).
   - Driver M = 20: control caps every pass, step-1 error 2.8e-3. Pilot: 2 passes, 14–25 its, 0 capped, step-1 error 4.0e-6.
   - Driver M = 60: capped; checkerboard energy grew 0.003 → 0.55.
9. **Verdict.** The code works on the toy. At M = 20 the pilot converges where the control caps, with a 700× smaller step-1 error (computed here). Deliberately not submitted: sound in L is step 4 of the user's sequence. The pilot was written with the linearised residual; C3–C4 later recommend the frozen-at-u_n residual instead.

### C3. Predictor dependence of the frozen-weight residuals

1. **Task name.** One step from three predictors with three residual forms, tight solves.
2. **What it is.** Only the predictor changes. The answer should not move.
3. **Goal.** Check that the frozen forms keep the answer predictor-free.
4. **Scheme.** The 1D sound-in-L step, relaxed weights, floored norm. Residual: full, frozen at u_n, or linearised about u^P. Tight solve: τ_in 1e-9, stop at ‖G‖ ≤ 1e-8‖G0‖, floor clause off, 15 passes. Predictors: tolerance 1e-3, tolerance 1e-6, and u^P = u_n.
5. **Test problem.** Rest wave y = 1, 2; counter-flow y = 1, 2; spot at convective CFL 1.
6. **Δt.** Acoustic CFL 2.55 / 5.1 (waves); spot acoustic CFL 3.33. One step.
7. **Comparison methods.** Fine RK3 from the same u_n (one-step error).
8. **Results.** Largest pairwise answer difference ÷ one-step error.

   | cell | one-step error | frozen at u_n | linearised about u^P | full residual |
   |---|---|---|---|---|
   | rest y = 1 | 4.7e-4 | 1.0e-6 | 0.170 | 3.7e-6 |
   | rest y = 2 | 1.1e-2 | 8.0e-8 | 9.8e-3 | 1.6e-2 (not converged, ‖G‖/‖G0‖ 1.5e-2) |
   | counter-flow y = 1 | 4.0e-3 | 4.7e-7 | 2.3e-2 | 1.7e-7 |
   | counter-flow y = 2 | 3.3e-2 | 2.0e-8 | 3.9e-3 | 1.73 (not converged, 5.7e2) |
   | spot CFL 1 | 6.3e-3 | 9.0e-8 | 2.5e-2 | 3.2e-3 (not converged, 9.8e-3) |

   The 1e-11 target was unreachable; every form stalls at 1e-8 to 2e-7 (FD-slope round-off floor).
9. **Verdict.** Frozen at u_n is predictor-free (≤ 1e-6 of the error). Linearised about u^P leaks 0.4–17%. The full residual does not converge in 3 of 5 cells.

### C4. Order of the frozen-weight residuals on smooth 1D problems

1. **Task name.** Global and one-step order of the three residual forms.
2. **What it is.** M = 1, 2, 4, 8 to a fixed end time, tight solves.
3. **Goal.** Do the frozen forms keep fourth order?
4. **Scheme.** As C3.
5. **Test problem.** Wave: amplitude 1e-2, two wavelengths on 64 cells. Spot: amplitude 0.2, Mach 0.3, 128 cells. End time T = 64h.
6. **Δt.** Wave: M·h, h at acoustic CFL 0.5 → acoustic CFL 0.5 / 1 / 2 / 4; y = 0.098 / 0.196 / 0.39 / 0.79 (computed here, 32 cells per wavelength). Spot: M·h, h at convective CFL 0.125 → convective CFL 0.125 / 0.25 / 0.5 / 1, acoustic CFL 0.42 / 0.83 / 1.67 / 3.33 (computed here).
7. **Comparison methods.** RK3 at CFL 0.1 with full WENO5-Z (own error 1.75e-6 wave, 1.3e-8 spot).
8. **Results.**

   | problem | residual | global error M = 1 / 2 / 4 / 8 | global slopes | one-step slopes |
   |---|---|---|---|---|
   | wave | full | 2.72e-6 / 8.79e-6 / 1.60e-4 / 2.83e-3 | 1.69 / 4.19 / 4.14 | 1.69 / 2.82 / 5.48 |
   | wave | frozen at u_n | 2.42e-6 / 9.04e-6 / 1.59e-4 / 2.83e-3 | 1.90 / 4.14 / 4.15 | 3.40 / 2.23 / 5.46 |
   | wave | linearised about u^P | 2.86e-6 / 1.25e-5 / 2.07e-4 / 3.17e-3 | 2.13 / 4.05 / 3.94 | 2.27 / 2.97 / 5.25 |
   | spot | full | 4.26e-7 / 6.72e-6 / 1.05e-4 / non-finite at step 2 | 3.98 / 3.97 / – | 5.09 / 5.21 / 5.13 |
   | spot | frozen at u_n | 1.27e-6 / 6.77e-6 / 1.05e-4 / 1.54e-3 | 2.41 / 3.95 / 3.88 | 3.47 / 5.10 / 5.13 |
   | spot | linearised about u^P | 5.87e-7 / 6.85e-6 / 1.05e-4 / 1.54e-3 | 3.55 / 3.94 / 3.88 | 4.65 / 5.21 / 5.13 |

   Slopes recomputed here from the errors; they agree. Wave M = 1 sits at the reference's own error, so the M = 1→2 wave slopes are unreliable.
9. **Verdict.** Both frozen forms are fourth order for M ≥ 2, within 2–3% of the full residual. The full residual cannot do M = 8 on the spot. At M = 1 on the spot the frozen-at-u_n weight lag shows (3× the full residual, slope 2.4). Theory: the lag is a global O(Δt·∂ω/∂t) term, so the frozen-at-u_n scheme is first order as Δt → 0 on a fixed grid. Its fourth order holds at the large Δt it is built for.

### C5. Frozen-at-u_n primal flux for the GPU: laptop checks

1. **Task name.** Wrapper that freezes WENO5-Z weights at u_n inside a JAX-Fluids residual.
2. **What it is.** An in-memory patch of one WENO5Z instance on a separate residual instance. Capture mode records the weights; use mode applies stored weights.
3. **Goal.** A faithful, linear, recompile-free frozen primal for the GPU pilot.
4. **Scheme.** The pilot step with the frozen-at-u_n residual: weights captured once per step at u_n; G uses the flux with those weights; chord products use the frozen JVP at u_n; the history gets the full f(u_{n+1}). Sound in L, relaxed weights.
5. **Test problem.** A standalone JAX-Fluids WENO5Z (laptop copy). A 1D-equivalent toy (64×2×2).
6. **Δt.** Rest wave y = 1, 2, 3.5 (acoustic CFL 2.55, 5.1, 8.9); counter-flow y = 2. 5-step marches.
7. **Comparison methods.** The original WENO5Z method. The 1D frozen-at-u_n step, same y.
8. **Results.**
   - Capture vs original 6.7e-16. Use-mode linearity 1.9e-16. JIT cache 1 / 1 (no recompilation).
   - Pilot vs 1D step: 5.4e-10 (y = 1) and 1.2e-9 (y = 2) of the step change.
   - 5-step marches:

     | cell | full residual | linearised about u^P | frozen at u_n |
     |---|---|---|---|
     | rest y = 2 | NaN at step 5 | passes, 3 passes | stable, 10 passes (outer cap) |
     | rest y = 3.5 | NaN at step 3 | capped at 100 its every pass | passes, 3–4 passes, about 50 its, 0 capped |
     | counter-flow y = 2 | NaN at step 4 | stable, 3 passes | stable, up to 10 passes |
9. **Verdict.** Verified on the laptop copy of JAX-Fluids only. The later GPU diagnostic (scheme without sound in L) failed at its first call because the ORCD JAX-Fluids version differs; a portable second version was written and resubmitted. Not submitted as part of a sound-in-L run.

---

## What works (positive conclusions only)

- The acoustic operator is exact: discrete spectrum ±i c σ6/Δx to 1.9e-14, energy conserved, checkerboard passes through unchanged.
- The elimination factor solve is exact (worst 3.5e-13 vs direct) and symmetric positive definite once the heat term is symmetrised.
- With heat and sound together, the CG count does not grow; one factor costs 2.6–3.9× the heat-only factor.
- The relaxed weights remove the counter-flow instability inside |z_N| ≤ 2 at zero extra cost per step. They raise the inner-operator limit from acoustic CFL 8.3 to 15.6. Measured 1D ratios match |R(iy)| to 3e-4 up to y = 7.
- Velocity in L removes the counter-flow instability for all |z_N|; 1D ratios match prediction to 0.03%.
- Freezing the WENO5-Z weights at u_n inside G removes the at-rest blocker: 8 of 9 in-limit 1D cells pass, at rest up to acoustic CFL 8.9.
- The frozen-at-u_n residual is predictor-free (≤ 1e-6 of the error) and fourth order for M ≥ 2. It completes the spot at M = 8 where the full residual goes non-finite.
- The GPU pilot runs on a 16³ toy: at M = 20 (acoustic CFL 6) it converges in 2 passes with a step-1 error of 4.0e-6, against 2.8e-3 for the control.
- The frozen primal wrapper is bit-faithful (6.7e-16), exactly linear (1.9e-16) and does not recompile.
- On GPU seeded waves, the new scheme's damping is real on converged steps: ratios match ρ at the measured complex eigenvalue (0.806 vs 0.805 on the 4-cell wave at y = 2).

## What did not work

- Option B weights with sound in L: ρ up to 2.1 for sound against a flow.
- The 1D sound-in-L step with the full WENO5-Z residual: unstable from y = 1.5 (acoustic CFL 3.8); spot non-finite.
- Every chord-side or norm-only fix for the WENO5-Z blocker (0–3 of 12 cells).
- Weights that are stable on the whole Doppler line: none found (a pole on the line).
- Velocity in L at practical cost: 13–165× the at-rest factor at θ·CFL 20–50; no convergence at Mach 0.9.
- In a Mach-0.3 flow the at-rest sound-in-L inner operator is indefinite from acoustic CFL ≈ 5; the counter-flow y = 3.5 cell fails with every residual.
- Without sound in L, the GPU scheme caps on sound at Δt ≈ 0.85–1.42 h_RK3.

## Open rulings

1. **The stop rule.** The 10·floor clause accepts iterates up to 10‖G0‖ (seen up to 7.4 in 1D sound-in-L marches, 5.5 on the spot). Proposed fix: floor over passes only; accept on it only if floor ≤ 1e-3‖G0‖; else fail the step.
2. **The frozen-weight residual's order.** Frozen at u_n is first order as Δt → 0 on a fixed grid. Options: accept; freeze at u^P (lag O(Δt³), weak predictor dependence); re-capture at the converged iterate plus one pass; or frozen G for the solve then a true-G correction.
3. **Which residual the pilot uses.** The pilot code was built with the residual linearised about u^P (leaks 0.4–17%, 6 of 9 cells). The later recommendation is frozen at u_n (predictor-free, 8 of 9). Ruling needed before step 4.
4. **Which route for moving gas.** Relaxed weights (free, limited to |z_N| ≤ 2 and acoustic CFL ≈ 5 at Mach 0.3) or velocity in L (needs an advection preconditioner first).
5. **When to submit the pilot.** It waits for step 4 of the user's sequence.

## Unreconciled

- **U1. Answer change from freezing the weights.** The source says "2–15% of the scheme's own error". The table's own numbers give 0.2% (counter-flow y = 1, 3.2e-5 / 2.0e-2) to 21% (spot CFL 0.5, 2.5e-5 / 1.2e-4) (computed here). The quoted range is not reproduced.
- **U2. Wave-room match on the GPU.** The diagnostic-cap report's verdict says 0.1–0.5%. Its own section 2 says 0.1–0.8%, and the 4-cell y = 0.5 cell is 0.9329 vs 0.9404 = 0.8% (computed here). The 3.5% cell (4 cells, y = 1) has per-step ratios spread 0.72–0.91.
- **U3. Baseline at-rest factor cost differs between two reports.** Same operator, N = 256, CG 1e-3. Uniform, no heat: 19 / 61 / 159 / 288 (factor study) against 19 / 60 / 171 / 235–240 (velocity-in-L study). Heater with heat: 293 / 297 / 287 / 300 against 277 / 303 / 303 / 307. Not explained.
- **U4. "2–5× at low Mach" for velocity in L.** True only for θ·CFL ≤ 5. At Mach 0.05 the table gives 13× and 33× at θ·CFL 20 and 50 (computed here).
- **U5. Counter-flow y = 2 with the relaxed weights.** Measured 0.9713 against linear prediction 0.9608 (1.1% apart). Attributed to a mode-mixing transient without proof. It passed the 2% criterion.
- **U6. Cap explanation.** The 2√2 indefiniteness predicts onset at M ≈ 1.49–1.55 with z = iy, but M ≈ 2.1–2.3 with the diagonal mode's real part. Majority onset was measured at M ≈ 1.42 (16 and 8 cells) and 2.77 (4 cells), with isolated failures from M = 0.85. So GMRES slows before indefiniteness. The "matching the cap" sentence in the acoustic-extremes verdict is overstated.
- **U7. Converged-step counts.** In the diagnostic-cap report, the strict count ("no cap on any pass") exceeds the looser "met the 1e-6 stop" count on some cells (4 cells, y = 1.5: 8 vs 2; y = 0.5: 16 vs 15). The strict set is described as the tighter one. The strict definition likely counts 10·floor acceptances. Not checked.
- **U8. Run-to-run scatter on the GPU.** 4 cells, y = 1.5: 8 converged steps in the first run, 2 in the rerun from the same start. Cap counts on the 8-cell wave differ between the earlier-scheme job (11–18) and the floored-norm job (12–20). Consistent with the known non-determinism of the GPU FGMRES counts.
- **U9. Cap-count windows.** The earlier-vs-new table counts caps over steps 3–20; the floored-norm table counts over all 20 (16 cells y = 1: 18 vs 20). The main report's "11–18 capped" for the 8-cell new scheme omits y = 0.5, which had 0.
- **U10. Frozen primal pass count.** Through the pilot it needs 10 passes at rest y = 2, against 3 in the 1D step, though the answers agree to 1e-9. Suspected stop-rule and norm interaction. Unchecked.
- **U11. Option B max ρ inside |z_N| ≤ 2.** 2.099 in the scalar map, 2.106 in the weight search. Grid density, most likely. Minor.

Consistency checks that passed (computed here): acoustic CFL = 0.8999·M and M = y/y₁ for every quoted cell; 1D acoustic CFL = 2.55·y; Doppler |z_N| = 0.3·y; dissipation limit 8.3/(1 + Ma); C4 slopes from the errors; factor-cost ratios 2.6–3.9×; option-1 ratios 20× and 62× at Mach 0.3.
