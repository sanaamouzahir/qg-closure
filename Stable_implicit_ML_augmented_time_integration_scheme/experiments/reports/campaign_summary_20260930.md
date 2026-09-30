# Campaign summary: cases, numerics, costs (E1, E2), step-size study (E3), solver follow-ups (E4)

Written 2026-09-30. It consolidates what was measured and discussed between 2026-09-23 and 2026-09-30, grouped by topic.

Every number comes from a file. Where the conversation and a file disagree, the file wins, and the disagreement is listed in §8.3.

Nothing was re-run to write this report, and no repo file other than this one was changed.

## 0. How to read this report

### Sources (tags used in tables)

| tag | file |
|---|---|
| [E1] | `experiments/E1_ad_rung_cost/README.md`, plus the E1 result tables as relayed in the session log (E1 `results/` is on ORCD only) |
| [E2] | `experiments/cost_step_count_run_stats/report/E2_report.md` (assembled 2026-09-26) |
| [E3R] | `experiments/E3_step_size_resolution/report/E3_report.md` (corrected 2026-09-29, uncommitted) |
| [E3T] | `experiments/E3_step_size_resolution/results/table.md` (untracked) |
| [E3C] | `experiments/E3_step_size_resolution/code/` (`e3_common.py`, `e3_ladder.py`, `e3_ad.py`, `e3_post.py`, `e3_combine.py`) |
| [E4R] | `experiments/E4_followups/results_local/E4_report.md` (assembled 2026-09-29) |
| [E4K] | `experiments/E4_followups/report/E4_key_numbers.txt` |
| [E4D] | `experiments/E4_followups/report/E4_deviations.md` |
| [DT] | scratchpad `dt_limits.md`: every run's recorded step limits, from ORCD job 24321117 |
| [JF] | scratchpad `jaxfluids_source_facts.md`: JAX-Fluids source read at commit 819edcd |
| [CN] | scratchpad `case_numerics_facts.md`: case JSONs scanned on the laptop |
| [IL] | `docs/INCIDENT_LOG.md` |
| [HC] | scratchpad `h2chk/recompute_out.json`: independent recompute of the E3 local gates, before and after the fix |
| [LOG] | the session transcript |

### Words and symbols, defined once

**The equation and its parts**
- **u:** the state: the five conserved quantities (density ρ, momentum ρu, ρv, ρw, total energy E) in every cell. At 128³ this is 5·128³ ≈ 10.5 million numbers.
- **f(u):** the right-hand side of du/dt = f(u), as JAX-Fluids computes it (the "residual"). One evaluation takes wall time **t_f**.
- **The parts of f.** Each part is f with only some physics switched on. The files call them "sets".

  | part | physics included |
  |---|---|
  | f_C (plain f) | everything |
  | f_E | convection + viscosity |
  | f_A | convection only |
  | f_V | viscosity only |
  | f_G | heat conduction only |

**Derivatives and products**
- **J:** a Jacobian ∂f/∂u. It is never built; only its product with a vector v, the JVP (Jacobian–vector product) Jv, is computed. J_G, J_E and J_C are the Jacobians of f_G, f_E and f.
- **Fresh JVP:** Jv computed from scratch with `jax.jvp`.
- **Stored linearization:** `jax.linearize` runs f once, keeps its intermediates, and then applies J to many vectors.
- **Stock tangent:** JAX's automatic derivative of the WENO5-Z code as JAX-Fluids wrote it.
- **Stable tangent:** our rewritten WENO5-Z derivative. It is the same derivative in exact arithmetic (§4.4).
- **JVP of full f:** a derivative of the whole residual. It costs about 3 t_f, against 0.05 t_f for the heat part alone (§4.2).

**Time step**
- **dt:** the time step. Code and file columns write it `h`. This report writes dt in prose.
- **dt_RK3:** the step the explicit adaptive RK3 run actually took. It is the stability-limited step.
- **dt_heat, dt_ac, dt_visc:** the heat, acoustic and viscous step limits (formulas in §2.4).
- **Step multiple m:** dt = m·dt_RK3.

**Stiffness**
- **λ_diff:** the conduction rate, 12·max[κ/(ρ c_v)]/Δx².
- **λ_ac:** the acoustic rate, 3·max(|v| + c)/Δx.
- **Stiffness ratio:** λ_diff/λ_ac. It must double when the grid is refined 2× if the stiffness is physical (the "grid law").
- **z_L:** dt·|λ_max(J_G)|, the heat stiffness a step sees.
- **z_N:** dt·max|Ritz value of J_E|, the convective stiffness a step sees.

**Accuracy (E3)**
- **Accurate step dt_acc:** the largest step whose time error does not exceed the spatial error. The files call it `h_acc`.
- **gain:** dt_acc/dt_RK3.
- **PE:** RK3's principal local-error vector. One RK3 step from the exact solution misses by dt⁴·PE (§5.4).
- **u⁽ᵏ⁾:** the k-th time derivative of the solution, computed exactly by automatic differentiation (AD).

**Hardware and costs**
- **t_f:** measured on one NVIDIA L40S at 128³, as the mean of 10 calls after one warm-up call, with compilation excluded. This holds unless another setting is stated.

---

## 1. The cases

Every P1/P2/P3 case shares these settings [CN A.0]:
- **Domain:** a periodic unit cube [0,1]³ with Δx = 1/N.
- **Gas:** ideal gas, R = 1/γ, so the sound speed is 1 at T = 1. There is no gravity.
- **Viscosity:** constant μ, with bulk viscosity 0.
- **Conductivity:** κ(T) = κ₀·T^b, given as a CUSTOM lambda.
- **Heat capacities:** c_v = R/(γ−1) and c_p = γ·c_v. For γ = 5/3 and R = 0.6, c_v = 0.9 and c_p = 1.5.

### 1.1 Families

**P1: hot spots.** Three Gaussian hot blobs (peak T = 10, width σ = 0.08) sit in gas at T = 1 and uniform pressure 0.6. They cool by conduction. There is no shock.
- Settings: γ = 5/3, μ = 2.1e-7.
- κ = 4.5e-7 T³ (the "weaker conduction" case), run at 64³ and 128³.
- κ = 4.5e-6 T³ (the 10× conduction case), run at 64³.
- Limiters: none, because the numerical setup has no positivity block.

**P2: point explosion.** A hot sphere at T = 1, radius 0.08, with a tanh edge of width 1/128, sits in gas at density 1 and ambient temperature T₀ = 1e-3. The pressure jump is 1000×, and it launches a spherical shock. Settings: μ = 1e-6 and t_end = 1.2 unless noted. Variants:
- **Conduction:** strength κ₀ ∈ {0, 0.0216, 0.216, 2.16}; law T³, T¹ or constant.
- **Viscosity:** μ = 1.008e-2 or 0.1008.
- **Ambient temperature:** T₀ = 1e-4.
- **γ:** 1.25 (R = 0.8) and 1.4 (R = 0.714).
- **Heaters:** a steady Gaussian heater Q(x) = Q₀·exp(−r²/(2s²)) with s = 0.05. Q1 has Q₀ = 0.836 (power 1.646e-3); Q10 has Q₀ = 8.36. The heater is a total-energy source, computed once per step and added at every RK stage. This is exact because the source is constant [E3R §1].
- **No-conduction blast ("S", for Sedov):** compared with the analytic Sedov solution. The shock-radius error is 4.79% / 4.31% at 64³ and 2.68% / 3.31% at 128³, at t = 0.5 / 1.0 [CN A.2].

**P3: new physics.** All P3 cases use γ = 5/3, μ = 1e-6 and κ = κ₀ T³.
- **Taylor–Green vortex:** a vortex array breaking down, with a temperature ripple. V₀ = 0.35, ΔT = 0.5.
- **Hot slab, equal pressure:** a flat hot layer in near-frozen gas, with almost no motion.
- **Hot slab, equal density:** a flat hot layer that launches two shocks. It runs to t = 0.72, before the two shocks meet through the periodic boundary.
- **Shear layer (Kelvin–Helmholtz):** a hot light stream between cold dense streams, rolling up. ΔU = 1, T_h = 4, T_c = 1, layer thickness a = 0.03.
- **Shock on hot blobs:** a Mach-2 shock hits three hot blobs (T_b = 5). This family was superseded: the blobs evaporate before the shock arrives.
- **Shock on cold clouds:** a Mach-2 shock hits three dense clouds (T_b = 0.2, ρ_b = 5, radius 0.08).
- Three κ₀ values were tried per family at 32³. The chosen ones went to 64³ and 128³, and the cold clouds also to 256³ [LOG digest §10].

**P3 grid tests** (rule fixed in advance). The case is run at 64³ and 128³ and compared at every saved output. It passes only if both hold:
- the 128/64 stiffness-ratio factor lies in [1.7, 2.3] at ≥ 80% of outputs;
- the case's key quantities agree within 10% at ≥ 80% of outputs.

| case | grid test result |
|---|---|
| Taylor–Green | PASS |
| shear layer | PASS |
| equal-density slab | PASS |
| cold clouds | FAIL at 64 vs 128 and at 128 vs 256: the cloud mass does not agree late in the run. The erosion tail converges with order about 1.6, and the last cold gas extrapolates to t ≈ 0.497. |

**P2 at 128³:** no formal gate. The stiffness ratio doubled in every case checked:

| case | 128/64 ratio factor |
|---|---|
| κ ∝ T | 1.94–2.12 |
| γ = 1.25 | ×2.12 |
| heater Q1 | ×2.001 |
| baseline | 1.90–2.08 |

**E1/E2 turbulence case (T1).** This is JAX-Fluids' decaying-turbulence example [JF §6]:
- **Box:** a cube of side 2π, periodic.
- **Gas:** γ = 1.4, R = 1/(1.4·0.4²) ≈ 4.46.
- **Transport:** μ = 0.0028·T^0.76; conductivity from a Prandtl number of 0.72.
- **Initial state:** turbulent Mach number 0.4, spectrum peaked at wavenumber 4, random seed 0.
- **Advance:** only 10 RK3 steps.
- **Two numerics:** "weno" (Godunov/HLLC/WENO5-Z, no limiters) and "aldm" (ALDM, CFL 0.9).

### 1.2 Step limits of every run [DT]

**How to read the limit columns**
- Each cell gives the value at t = 0, then (min – max over the run).
- CFL = 0.5 is already applied, so the actual dt equals the smallest limit at every step. This was checked on all 46 runs that log per-step limits (max relative deviation 4e-11).
- "(outputs)" means the limits were logged only at the saved outputs, so the range is a sample.
- The t = 0 limits of all 52 runs were recomputed from the initial conditions and agree to ≤ 8.5e-16.

**P1: hot spots**

| run | grid, steps, dt range | acoustic | heat | viscous |
|---|---|---|---|---|
| κ = 4.5e-7 T³ | 64³, 2,109, 8.25e-4 – 1.01e-3 | 8.25e-4 (8.25e-4 – 1.01e-3, outputs) | 4.12e-3 (4.12e-3 – 2.08e-2, outputs) | 12.5 (12.5 – 18.7, outputs) |
| same | 128³, 4,218, 4.12e-4 – 5.05e-4 | 4.12e-4 (… – 5.05e-4, outputs) | 1.02e-3 (… – 5.20e-3, outputs) | 3.11 (… – 4.68, outputs) |
| κ = 4.5e-6 T³ | 64³, 1,797, 4.12e-4 – 1.23e-3 | 8.25e-4 (… – 1.23e-3, outputs) | 4.12e-4 (… – 9.84e-3, outputs) | 12.5 (… – 27.6, outputs) |

**P2: point explosion**

| run | grid, steps, dt range | acoustic | heat | viscous |
|---|---|---|---|---|
| no conduction (S) | 64³, 283, 2.45e-3 – 5.54e-3 | 2.60e-3 (2.46e-3 – 5.55e-3, outputs) | ∞ | 26.2 (0.395 – 26.2, outputs) |
| same | 128³, 634, 1.04e-3 – 2.40e-3 | 1.30e-3 (1.23e-3 – 2.40e-3, outputs) | ∞ | 6.54 (0.094 – 6.54, outputs) |
| κ 0.0216 T³, μ 1.008e-2 | 64³, 3,422, 2.18e-4 – 1.74e-3 | 2.60e-3 (… – 6.68e-3, outputs) | 8.48e-4 (… – 2.10e-2, outputs) | 2.60e-3 (2.18e-4 – 2.60e-3, outputs) |
| κ 0.216 T³, μ 0.1008 (C3v) | 64³, 8,268, 8.48e-5 – 2.32e-4 | 2.60e-3 (… – 6.44e-3) | 8.48e-5 (… – 8.49e-3) | 2.60e-4 (1.13e-4 – 2.60e-4); viscosity binds 8,171 steps |
| κ 0.0216 T³ | 64³, 262, 8.48e-4 – 7.54e-3 | 2.60e-3 (… – 7.54e-3, outputs) | 8.48e-4 (… – 2.49e-2, outputs) | 26.2 (0.848 – 26.2, outputs) |
| baseline κ 0.216 T³ | 64³, 430, 8.48e-5 – 8.99e-3 | 2.60e-3 (… – 8.99e-3) | 8.48e-5 (… – 1.21e-2) | 26.2 (1.77 – 26.2) |
| same | 128³, 1,693, 2.12e-5 – 3.09e-3 | 1.30e-3 (… – 4.51e-3) | 2.12e-5 (… – 3.09e-3) | 6.54 (0.441 – 6.54) |
| same, to t = 2.5 | 64³, 559, 8.48e-5 – 1.06e-2 | 2.60e-3 (… – 1.06e-2) | 8.48e-5 (… – 1.97e-2) | 26.2 (1.22 – 26.2) |
| κ 2.16 T³ | 64³, 819, 8.48e-6 – 5.81e-3 | 2.60e-3 (… – 1.07e-2) | 8.48e-6 (… – 5.81e-3) | 26.2 (2.30 – 26.2) |
| κ 0.216 T (K1) | 64³, 2,511, 8.48e-5 – 8.06e-4 | 2.60e-3 (… – 1.96e-2) | 8.48e-5 (… – 8.06e-4) | 26.2 (3.94 – 26.2) |
| same | 128³, 10,112, 2.12e-5 – 2.03e-4 | 1.30e-3 (… – 9.81e-3) | 2.12e-5 (… – 2.03e-4) | 6.54 (0.930 – 6.54) |
| κ 2.16 T | 64³, 4,066, 8.48e-6 – 4.86e-4 | 2.60e-3 (… – 2.62e-2) | 8.48e-6 (… – 4.86e-4) | 26.2 (11.3 – 26.2) |
| κ 0.216 constant (K0) | 64³, 52,804, 1.05e-5 – 8.48e-5 | 2.60e-3 (… – 3.86e-2) | 8.48e-5 (1.05e-5 – 8.48e-5) | 26.2 (3.23 – 26.2) |
| T₀ = 1e-4 | 64³, 428, 8.48e-5 – 9.04e-3 | 2.60e-3 (… – 9.04e-3) | 8.48e-5 (… – 1.24e-2) | 26.2 (1.72 – 26.2) |
| γ 1.25 (G125) | 64³, 1,373, 1.82e-4 – 1.81e-3 | 2.60e-3 (… – 6.33e-3) | 2.26e-4 (1.82e-4 – 1.81e-3) | 26.2 (0.656 – 26.2) |
| same | 128³, 6,088, 2.89e-5 – 4.22e-4 | 1.30e-3 (… – 3.12e-3) | 5.65e-5 (2.89e-5 – 4.22e-4) | 6.54 (0.123 – 6.54) |
| γ 1.25, κ 0.768 T³ | 64³, 1,579, 6.36e-5 – 1.68e-3 | 2.60e-3 (… – 7.16e-3) | 6.36e-5 (… – 1.68e-3) | 26.2 (1.08 – 26.2) |
| γ 1.4 | 64³, 853, 1.41e-4 – 3.56e-3 | 2.60e-3 (… – 7.33e-3) | 1.41e-4 (… – 3.56e-3) | 26.2 (1.04 – 26.2) |
| heater Q1 | 64³, 15,338, 3.87e-5 – 1.37e-3 | 2.60e-3 (… – 4.26e-3) | 8.48e-5 (3.87e-5 – 1.37e-3) | 26.2 (0.828 – 26.2) |
| same | 128³, 61,810, 9.68e-6 – 3.49e-4 | 1.30e-3 (… – 2.12e-3) | 2.12e-5 (9.68e-6 – 3.49e-4) | 6.54 (0.209 – 6.54) |
| heater Q10 | 64³, 63,405, 1.07e-5 – 3.15e-4 | 2.60e-3 (… – 3.16e-3) | 8.48e-5 (1.07e-5 – 3.15e-4) | 26.2 (1.38 – 26.2) |
| same, to t = 1.1 | 128³, 218,977, 2.80e-6 – 7.73e-5 | 1.30e-3 (… – 1.59e-3) | 2.12e-5 (2.80e-6 – 7.73e-5) | 6.54 (0.363 – 6.54) |

**P3: chosen cases and cold clouds** (the 32³ κ₀ scans are in [DT])

| run | grid, steps, dt range | acoustic | heat | viscous |
|---|---|---|---|---|
| Taylor–Green κ₀ 0.05 | 64³, 12,844, 7.82e-5 – 4.10e-4 | 2.04e-3 (… – 2.33e-3) | 7.82e-5 (… – 4.10e-4) | 18.8 (… – 26.3) |
| same | 128³, 52,750, 1.95e-5 – 1.03e-4 | 1.02e-3 (… – 1.17e-3) | 1.95e-5 (… – 1.03e-4) | 4.69 (… – 6.58) |
| slab, equal density, κ₀ 0.648, to 0.72 | 64³, 1,358, 2.83e-5 – 1.23e-3 | 2.60e-3 (… – 5.64e-3) | 2.83e-5 (… – 1.23e-3) | 26.2 (9.86 – 26.2) |
| same | 128³, 5,393, 7.06e-6 – 3.09e-4 | 1.30e-3 (… – 2.82e-3) | 7.06e-6 (… – 3.09e-4) | 6.54 (2.49 – 6.54) |
| shear layer κ₀ 3e-3 | 64³, 12,626, 2.38e-5 – 3.84e-4 | 1.20e-3 (… – 1.61e-3) | 2.38e-5 (… – 3.84e-4) | 6.54 (5.99 – 13.1) |
| same | 128³, 50,925, 5.96e-6 – 9.33e-5 | 6.01e-4 (… – 8.03e-4) | 5.96e-6 (… – 9.33e-5) | 1.64 (1.49 – 3.24) |
| cold clouds κ₀ 0.025 | 64³, 6,707, 1.14e-4 – 2.03e-4 | 1.43e-3 (… – 1.68e-3) | 1.87e-4 (1.14e-4 – 2.03e-4) | 26.2 (21.5 – 27.3) |
| same | 128³, 28,386, 2.73e-5 – 4.94e-5 | 7.17e-4 (7.03e-4 – 8.06e-4) | 4.66e-5 (2.73e-5 – 4.94e-5) | 6.54 (5.37 – 6.81) |
| same, to t = 0.6 | 256³, 77,566, 6.70e-6 – 1.17e-5 | 3.58e-4 (3.41e-4 – 3.87e-4) | 1.17e-5 (6.70e-6 – 1.17e-5) | 1.64 (1.34 – 1.64) |

**Turbulence (E1).** Only one step size was recorded per configuration; the individual limits were not logged:

| grid | Δx | weno dt (CFL 0.5) | aldm dt (CFL 0.9) |
|---|---|---|---|
| 128³ | 0.0491 | 1.99e-3 | 3.58e-3 |
| 32³ | 0.196 | 8.3e-3 | 1.5e-2 |

Sound sets the step: the heat limit is about 20× larger.

### 1.3 Which limit binds, and why

**Heat binds almost everywhere,** partly by design: the project targets stiff conduction.
- κ ∝ T³ is huge in hot gas.
- dt_heat shrinks as Δx², but dt_ac only as Δx, so refining the grid makes heat dominate more.

**Sound binds in these runs:**
- the no-conduction blast;
- the hot spots. Gas at rest still has a sound speed: c = √(γRT) ≈ 3.2 at T = 10, so dt_ac = 0.5·(1/64)/9.5 ≈ 8.25e-4.
- the baseline blast late in the run;
- turbulence.

**Viscosity binds in the very viscous blast C3v:** 8,171 of its 8,268 steps.

---

## 2. Numerics (JAX-Fluids 819edcd, read from source [JF])

### 2.1 Equations
- **Conserved variables:** U = (ρ, ρu, ρv, ρw, E), with E = ρ(½|u|² + e) and e = p/(ρ(γ−1)).
- **Equation of state:** T = p/(ρR) and c = √(γp/ρ).
- **Right-hand side:** dU/dt = −∇·(F_conv − F_visc + q).
- **Viscous stress:** τ = μ(∇u + ∇uᵀ) + (μ_b − ⅔μ)(∇·u)I. With μ_b = 0 this is the Stokes hypothesis. The viscous work τ·u is included in the energy equation.
- **Heat flux:** q = −κ∇T. κ(T) and μ(T) are evaluated at cell faces, from face T interpolated by CENTRAL4.

### 2.2 Spatial discretization
- **Convection:** finite volume, Godunov type:
  1. WENO5-Z reconstruction (Borges 2008; τ = |β₀ − β₂|, ε = 1e-30) on characteristic variables of the primitives, "CHAR-PRIMITIVE". The eigenvectors are frozen at each face using the arithmetic mean of the two neighbouring states.
  2. Optional interpolation limiter.
  3. HLLC Riemann solver with Einfeldt wave speeds.
  4. Optional NASA flux limiter.
- **Viscous and heat terms:** fourth-order central stencils:
  - face interpolation (−1, 9, 9, −1)/16;
  - face derivative (1, −27, 27, −1)/(24Δx);
  - cell-centre derivative (1, −8, 8, −1)/(12Δx), used for cross derivatives before interpolation to the face.
- **Halo cells:** 5.

### 2.3 Time integration
TVD RK3 (Shu–Osher):
- u₁ = uⁿ + dt·f(uⁿ)
- u₂ = ¾uⁿ + ¼u₁ + ¼dt·f(u₁)
- uⁿ⁺¹ = ⅓uⁿ + ⅔u₂ + ⅔dt·f(u₂)

The step is never clipped to hit output times, so outputs land at the first step past each save time.

### 2.4 Step formula (with the 3c correction)

dt = CFL · min( Δx / max_cells Σ_{i=1..3}(|u_i| + c), (3/14)Δx² / max(μ/ρ), 0.1·Δx² / max(κ/(ρ c_p)) ), with CFL = 0.5.

The acoustic sum runs over the three axes of (|u_i| + c). So in 3D the denominator is **Σ|u_i| + 3c**, not Σ|u_i| + c. An earlier explanation in the session wrote Σ|u_i| + c; it was corrected on 2026-09-29 (§7).

Worked check, baseline blast at 64³, t = 0:

| limit | value |
|---|---|
| acoustic | 0.5·(1/64)/3 = 2.60e-3 |
| viscous | 0.5·(3/14)·(1/64)²/1e-6 = 26.2 |
| heat | 0.5·0.1·(1/64)²·1.5/0.216 = 8.48e-5 |

### 2.5 Positivity limiters (P2 and P3 only)
- **NASA flux limiter** (Wong, Angel, Barad, Kiris, J. Comput. Phys. 444 (2021) 110569). It is a binary switch per face. If a pseudo-update would give ρ < 1e-12 or p < 1e-10, the face flux is replaced by a first-order HLLC/WENO1 flux.
- **Interpolation limiter.** It replaces face ρ and p (not velocity) by the neighbouring cell values, below the same thresholds.
- **Where they are off:** P1 and E1-weno have no limiters.
- **Cost:** the limiters cost about 25% of t_f even when they never fire (§4.1).

### 2.6 Forcing
JAX-Fluids computes a forcing once per step, at tⁿ, and reuses it at every RK stage [E3R §1]. This is exact only for a constant source, such as the Q1/Q10 heater. A time- or state-dependent source would be frozen over the step.

---

## 3. E1: cost of exact time derivatives by AD (2026-09-23 to 09-24)

### 3.1 What was measured
Why E1: a fourth-order linearly implicit integrator needs the time derivatives of f along the solution, N⁽ᵐ⁾ = dᵐf(u(t))/dtᵐ for m = 1..4.

Quantities timed:
- **d1–d4:** contractions by nested `jax.jvp`.
- **N2–N4:** the time-derivative rungs, assembled with the Faà di Bruno formula.
- **ladder:** all rungs from scratch.
- **jet1–jet4:** Taylor mode, `jax.experimental.jet`.

Setup:
- **Case and numerics:** the turbulence case, with weno and aldm numerics.
- **Parts of f:** A = convection only, B = viscous + heat, C = all.
- **Advance:** 10 RK3 steps before measuring.

Runs:
- a rehearsal at 32³;
- a production run at 128³, 256³ and 512³ (job 23614136);
- an L40S rerun at 128³;
- an H200 run of weno C at 128³;
- a CPU audit [E1].

### 3.2 Results (multiples of t_f)
**128³, L40S, viscous + heat only (part B):**

| numerics | t_f | d1 | d2 | d3 | d4 | N4 | ladder | jet4 | jet ladder |
|---|---|---|---|---|---|---|---|---|---|
| weno B | 3.6 ms | 2.1 | 4.4 | 9.7 | 24 | 20 | 39 | 30 | 41 |
| aldm B | – | 2.0 | 4.6 | 9.5 | 23 | 30 | 30 | 24 | 38 |

**128³, L40S rerun, convection:**

| config | t_f ms | d1 | d2 | N2 | jet1 | jet2 | jet3 | d3, d4 |
|---|---|---|---|---|---|---|---|---|
| weno A | 21.1 | 3.0 | 11.1 | 13.6 | 3.4 | 7.3 | 14.8 | OOM (out of GPU memory): d3 17 GB, d4 73 GB |
| weno C | 25.9 | 2.5 | 7.7 | 11.8 | 3.2 | 8.0 | 15.9 | OOM: d3 34 GB, d4 91 GB |
| aldm A | 18.6 | 2.3 | 7.6 | 6.4 | 3.3 | 5.3 | 15.6 | OOM: d3 36 GB, d4 125 GB |
| aldm C | 22.5 | 2.8 | OOM 16 GB | 7.7 | 3.2 | 8.7 | OOM 22 GB | OOM |

**128³, H200, weno C** (t_f = 11.4 ms):

| route | order 1 | order 2 | order 3 | order 4 |
|---|---|---|---|---|
| contraction d_k | 2.6 | 7.7 | 26 | OOM (84 GiB) |
| rung N_k, nested | 2.6 | 9.4 | 21.6 | OOM (57 GiB) |
| jet, one call of order k | 3.7 | 7.2 | 12.2 | 17.0 |

### 3.3 Findings
- **Cost of the rungs.** The recursive jet route to N⁴ costs about 40 t_f. The nested route reaches N³ at 34 t_f and cannot reach N⁴ at 128³, even with 141 GB. Extrapolated, the nested N⁴ would cost about 80 t_f.
- **Memory is the binding limit.** The nested ladder needs about 39 KB per cell, roughly 80 GB at 128³, 650 GB at 256³ and 5 TB at 512³. At 512³, even JAX-Fluids' own 10 steps ran out of memory.
- **Ratios transfer between GPUs.** d1 and d2 on the H200 are 2.55 and 7.66, against 2.50 and 7.67 on the L40S.
- **aldm's higher derivatives are unreliable.** The d2 symmetry check fails in 43% of cells at 128³ for aldm A. weno passes to 1e-11. jet and nested agree to 1e-10 for weno.
- **Parts add up.** For both numerics, t_f of part C equals A + B to within 5%.

---

## 4. E2: cost inventory (2026-09-25 to 09-26) [E2]

### 4.1 States used
| state | case | t | dt_RK3 (128³) | stiffness ratio λ_diff/λ_ac (64³ / 128³) | max Mach (128³) |
|---|---|---|---|---|---|
| H1 | heater Q10, late | 1.1 | 2.802e-6 | 539.5 / 1073 | 1.274 |
| H2 | heater Q10, mid-run | 0.55 | 5.72e-6 | 268.2 / 530.4 | 1.273 |
| B1 | baseline blast, early | 0.02 | 7.973e-5 | 18.87 / 38.48 | 0.542 |
| B2 | baseline blast, late | 0.5 | 1.011e-3 | 2.993 / 6.184 | 1.22 |
| T1 | turbulence, after 10 steps | 0.02 | 1.987e-3 | 0.046 / 0.081 | 1.219 |

### 4.2 Cost of each part, and of one RK3 step (128³)

**t_f (M1, all terms, limiters on):**

| state | t_f |
|---|---|
| H1 | 43.16 ms |
| H2 | 44.55 ms |
| B1 | 44.30 ms |
| B2 | 44.42 ms |
| T1 | 26.42 ms |

**Each part alone, in units of t_f:**

| part evaluated alone | 4 blast states | T1 |
|---|---|---|
| everything, limiters on | 1 | 1 |
| everything, limiters off | 0.74–0.76 | – (no limiters) |
| convection, limiters on / off | 0.84–0.88 / 0.71–0.73 | 0.81 |
| convection + viscous | 1.01–1.03 | 0.97 |
| viscous only | 0.059–0.061 | 0.13 |
| heat only | 0.021–0.023 | 0.07 |

The parts do not add up exactly, because each part-alone call repeats the shared setup.

**One RK3 step (M9, measured on the production runs):**

| run | wall time per step | in units of t_f |
|---|---|---|
| Q10 | 146.9 ms | 3.40 |
| Q1 | 150.4 ms | 3.48 (normalized by H1's t_f, a proxy) |
| baseline | 145.2 ms | 3.27 |
| κ ∝ T | 138.5 ms | 3.14 (normalized by its own run's t_f, 44.05 ms) |

So one RK3 step costs 3 t_f plus 0.1–0.5 t_f of overhead. E4's check, M9/(3 t_f), gives 1.03–1.16 [E4R §viii].

### 4.3 Derivative products (M2, 128³, in units of t_f)
| operation | 4 blast states | T1 |
|---|---|---|
| fresh JVP, full f, limiters on / off | 2.84–2.92 / 2.08–2.17 | 2.47 |
| fresh JVP, heat J_G | 0.054–0.056 | 0.16 |
| fresh JVP, convection, limiters on / off | 2.48–2.58 / 2.02–2.14 | 2.40 |
| fresh JVP, viscous | 0.17–0.18 | 0.31 |
| build the linearization, full f (one-off) | 2.9–3.2, about 34 GB | 3.04 |
| re-apply it, full f, stock / stable tangent | 4.4–4.6 / 4.0–4.1 | 4.28 |
| re-apply it, J_G / viscous | 0.11–0.12 / 0.28–0.29 | 0.19 / 0.50 |
| vector operations: axpy / dot / norm / 4-term combination | 0.0095 / 0.0064 / 0.0022 / 0.014 | – |
| GMRES overhead per iteration, restart 20 / 30 / 50 (M8) | 0.18 / 0.25 / 0.39 | – |

**A fresh JVP is cheaper than re-applying a stored linearization on this GPU,** for every part of f. Yet all E2 solves used the stored linearization. Full-Jacobian solve costs are therefore overstated by about 25–30% [LOG].

### 4.4 Correctness (M3) and the WENO derivative defect
**Checks run:**

| check | method | result |
|---|---|---|
| FD vs JVP | central difference along v = f(u) | convective parts 2.6e-10 to 4.2e-7; heat 2e-9 to 2.6e-8; viscous 1e-11 to 1.9e-9 |
| linearization vs fresh JVP | ‖lin(v) − jvp(v)‖ | exactly 0 |
| parts add up | f_C = f_E + f_G and f_E = f_A + f_V | ≤ 5.5e-15 |
| linearity | additivity, homogeneity, oddness, repeatability | see the defect below |

**The defect.** The stock JVP of WENO5-Z is not linear in flat gas:

| state | additivity error |
|---|---|
| heater state H1 | 1.4e-2 |
| early blast B1 | 7.7e-3 |
| turbulence T1 | 1.2e-12 (clean) |

- **Where:** in the flat cells, 20–23% of cells in H1 and 6% in B1.
- **Cause:** there the smoothness indicators are about 1e-21, so the weight derivatives are 1e9–1e14. The terms Σ dω_k p_k then cancel catastrophically in floating point.
- **Symptom it produced:** GMRES reported a residual of 1e-13, while the true residual was 1e-4–1e-3.

**The fix, the stable tangent.** WENO5-Z is rewritten as p₁ + ω₀(p₀ − p₁) + ω₂(p₂ − p₁), with the differences taken directly from the stencil values.
- Linearity is restored: 3e-14 (H1), 2e-15 (B1), 4e-16 (T1).
- The primal is bitwise unchanged.
- Caveat: at perfectly flat stencils, WENO-Z's derivative is itself defined only to 2e-10–3.8e-2 per cell.
- The user approved the stable tangent as the default for every Jacobian measurement.

### 4.5 Eigenvalues (M4)
- **Heat Jacobian:** |λ_max(J_G)| is real and negative. Its ratio to λ_diff is 1.01–1.14 (e.g. H1_128 3.92e5, ratio 1.098).
- **Heat stiffness per step:** z_L at dt_RK3 is 1.01–1.12 on every blast state.
- **Convective stiffness per step, z_N at 20·dt_RK3:**

  | state | z_N at 20·dt_RK3 |
  |---|---|
  | H1_128 | 0.019 |
  | B1_128 | 0.62 |
  | B2_128 | 3.1 |
  | T1_128 | 46.7 |

  So convection is negligible for the heater states and matters for B2 and T1.
- **T1 anomaly (audit A2):** the extreme T1 values are real, localized point modes, with 99.99% of the energy in 0.1% of the cells. They are not the advective edge. The advective edge follows the grid law: max|Im| grows from 109.3 to 250.6.

### 4.6 Krylov counts, GMRES(30) to relative residual 1e-12

**Heat operators (M5), iterations at m = 1, 2, 5, 10, 20** (RHS = dt·f; "rand" = random right-hand side):

| operator | H1_128 | B2_128 |
|---|---|---|
| (a) I − ¼dt·J_G (IMEX-RK4 stage) | 5, 7, 10, 14, 20 | 8, 10, 15, 20, 28 |
| (b) 25/12·I − dt·J_G (SBDF4) | 6, 9, 14, 20, 30 | 10, 13, 20, 27, 39 |
| (c) T4(−dt·J_G) direct, Horner | 10, 18, 57, 221, 1510 | 16, 26, 80, 274, 1546 (rand at m = 20: not converged) |

Cost per iteration: 11–17 ms for (a) and (b), about 29–33 ms for (c) (4 J_G products).

**Full-Jacobian operators (M6, stable tangent):**

| operator | H1_128 | B2_128 |
|---|---|---|
| AM4: I − (3/8)dt·J | 3, 4, 4, 4, 7 | 7, 10, 16, 24, 42 |
| BDF4: I − (12/25)dt·J | 3, 4, 4, 4, 8 | 8, 11, 18, 29, 52 |

- Cost per iteration: 190–241 ms, i.e. 4.3–5.6 t_f.
- Audit A1: a steady restart-30 cycle costs 173.8 + 10.7 = 184.5 ms = 4.28 t_f.

### 4.7 Newton for the IMEX-RK4 heat stage (M7, 128³)
| state | m | Newton iterations to 1e-8 | total GMRES iterations | total cost |
|---|---|---|---|---|
| H1 | 1 | 2 (stagnates at 1.1e-12: not converged at 1e-12) | 192 | 108 t_f |
| H1 | 5 | 2 | 39 | 19.3 t_f |
| H1 | 20 | 2 | 71 | 27.1 t_f |
| B1 | 1 | 2 | 15 | 9.3 t_f |
| B1 | 5 | 2 | 44 | 14.9 t_f |
| B1 | 20 | 3 | 79 | 36.6 t_f |

### 4.8 Total cost per solve at 128³, in t_f (iterations × wall per iteration ÷ t_f) [LOG, from E2/E4 tables]
| solve at m = 1, 2, 5, 10, 20 | H1 | B2 |
|---|---|---|
| (a) IMEX-RK4 stage | 1.7, 1.8, 2.8, 4.1, 6.9 | 2.1, 2.4, 4.0, 6.0, 10.0 |
| (b) SBDF4 | 1.6, 2.2, 3.8, 6.2, 11.3 | 2.7, 3.4, 6.1, 9.4, 13.2 |
| (c) T4 direct | 6.6, 12.1, 42, 163, 1120 | 11.1, 19.0, 58, 203, 1132 |
| AM4, one linear solve | 16.7, 20.5, 20.5, 20.5, 33.0 | 32.6, 44.5, 69.4, 103, 182 |
| BDF4, one linear solve | 16.7, 20.5, 20.5, 20.5, 37.2 | 36.6, 48.6, 77.9, 125, 224 |

For comparison, covering m·dt_RK3 of simulated time with RK3 on H1 costs about 3.4·m t_f: 3.4, 6.8, 17, 34 and 68 t_f.

---

## 5. E3: step-size resolution (2026-09-26 to 09-29) [E3R, E3T, E3C]

### 5.1 The question and the design
**The question.** The heat limit forces RK3 to tiny steps. E3 asks how large a step accuracy alone would allow, judged against the spatial error. The answer is dt_acc, and gain = dt_acc/dt_RK3.

**Setup.**
- **Grid and numerics:** all ladders run at 64³, with each case's own numerics and limiters. The only change is a fixed step (`fixed_timestep`). The 128³ runs serve only to set the tolerance.
- **Ladder from the initial condition:**
  - base step dt0 = out_dt/⌈out_dt/dt_min⌉, where dt_min is the smallest step of the archived adaptive run and out_dt the output interval;
  - rungs dt0/m for m = 1, 2, 4;
  - reference dt0/8.
- **Restart ladders "case@K":**
  - start from the stored reference at t_K = K·out_dt;
  - verified: 8 reference steps from the restart reproduce the stored reference with maximum difference 0;
  - base step dt0_K comes from the smallest adaptive step over (t_K, t_end], so dt0_K ≥ dt0;
  - "up rungs" at 2–16×dt0_K lie inside a pre-registered stability window, dt ≤ 0.8·min(3.98·dt_heat,cv, dt_ac);
  - the reference stays the dt0/8 run from t = 0.
- **Error:** e_m = rms_P(u_{dt0/m} − u_ref) over a population P (defined below) and a field (ρ, ρu as a vector, E).
- **Richardson correction:** e/(1 − (m/8)³), which assumes the reference has the same p = 3 error law. The factor is at most 1.14.

**Populations** (built from the reference at each output, and applied to every rung):
- **Blast cases:**
  - shell: |r − R_s| ≤ 3Δx, where R_s is where the shell-averaged pressure drops most steeply;
  - core: T > ½T_max, minus the shell;
  - ambient: the rest.
- **Hot spots and shear layer:** hot (T > ½T_max) and rest.
- **Slab:** shock, front, hot, between and ambient bands.
- **Turbulence:** the whole box.
- **Smooth populations used by the gates:** core/ambient, hot/rest, hot/between, and full.

**Tolerance (the spatial error).**
- tol = max(rms_P(u₆₄,ref(t₁₂₈) − R·u₁₂₈(t₁₂₈)), 1e-8·rms_P(u_ref)).
- R is the 2×2×2 cell average.
- The 64³ reference is shifted by a Taylor series to the 128³ snapshot time t₁₂₈. G8 checks that the shift adds < 0.1·tol.
- Cases without a 128³ run (C3v, K0, T1) use tol = 1e-2·rms(u) instead; 1e-3 is kept in the csv.

**Exact derivatives.**
- u′ = f, and the higher derivatives follow from the chain rule, computed by nested JVPs of the E2 residual (heater and stable tangent included).
- u′ equals the E2 f bitwise.
- Finite differences at 7 spacings (1–64 reference steps) give an independent check (G7).

**dt_acc bases (each result is labelled with its basis):**

| basis | how dt_acc is obtained |
|---|---|
| RK3_top3 (headline) | dt_top·(tol/e_top)^(1/3): the measured error at the largest tested step, extrapolated upward as dt³ |
| RK-PE | e = dt³·τ·‖PE‖ |
| exact-LMM | e = C·dt⁴·τ·‖u⁽⁵⁾‖, with C = 12/125 (BDF4) or 19/720 (AM4) |
| norm bound | C = 1; this is the only form given for ARK4 (IMEX-RK4) |

- τ is the time since the ladder started.
- The **extrapolation factor** is dt_acc divided by the largest tested step.

### 5.2 The cases (all at 64³)
| code | plain English | dt_RK3 | binding limit | ladders |
|---|---|---|---|---|
| Q1 | point blast, κ = 0.216 T³, weak steady heater | 3.87e-5 | heat | from t = 0; @2 (t = 0.1); @12 (t = 0.6) |
| K1 | point blast, κ ∝ T | 3.36e-4 | heat | from t = 0; @2; @12 |
| G125 | point blast, γ = 1.25 | 1.82e-4 | heat | from t = 0; @2; @12 |
| S | point blast, no conduction (control) | 2.45e-3 | sound | from t = 0; @12 |
| K0 | point blast, constant κ | 1.05e-5 | heat | @12 only |
| C3v | point blast, κ ∝ T³, μ = 0.1008 | 1.13e-4 | viscosity | from t = 0; @12 |
| P1 | three hot spots | 8.59e-4 | sound | from t = 0; @6 (t = 0.6) |
| T1 | turbulence | 4.13e-3 | sound | from t = 0; @6 (t = 0.3) |
| SLAB | equal-density slab | 2.14e-4 | heat | @3 (t = 0.12); @9 (t = 0.36) |
| TGV | Taylor–Green vortex | 1.98e-4 | heat | @4 (t = 0.6); @20 (t = 3.0) |
| KH | shear layer | 3.94e-5 | heat | @2 (t = 0.1); @10 (t = 0.5) |
| C3b | the baseline blast = Q1 without the heater | 7.14e-4 | heat (acoustic over (0.6, 1.2]) | @12, own step |
| C3bp | the same twin on Q1's step range | – | – | @12, ten rungs 2.1e-5 .. 1.35e-3 |

### 5.3 Headline results (smooth core or hot region; RK3_top3 basis unless stated)
Each dt_acc cell reads dt_acc / gain / extrapolation factor.

| ladder | RK3_top3 | BDF4 dt_acc / gain | AM4 dt_acc / gain | coarse-pair order p_c (median) |
|---|---|---|---|---|
| Q1 (t = 0) | 1.8e-3 / 1.6 / ×47 | 7.6e-4 / 2.0 | 1.0e-3 / 2.7 | 2.60 |
| Q1@2 | 5.7e-3 / 9.9 / ×150 | 7.8e-4 / 3.3 | 1.1e-3 / 4.5 | 1.99 |
| Q1@12 | 6.4e-3 / 124 / ×170 | 1.1e-3 / 17 | 1.6e-3 / 24 | 1.77 |
| K1 (t = 0) | 7.1e-4 / 1.9 / ×8.4 | 1.9e-3 / 5.6 | 2.6e-3 / 7.7 | 3.43 |
| K1@2 | 2.8e-2 / 59 / ×39 | 3.0e-3 / 8.3 | 4.2e-3 / 12 | 2.47 |
| K1@12 | 5.8e-2 / 72 / ×130 | 2.7e-2 / 36 | 3.7e-2 / 49 | 2.20 |
| G125 (t = 0) | 4.7e-3 / 3.9 / ×26 | 1.5e-3 / 1.6 | 2.1e-3 / 2.2 | 2.21 |
| G125@2 | 1.2e-2 / 8.2 / ×33 | 1.7e-3 / 1.7 | 2.4e-3 / 2.3 | 1.39 |
| G125@12 | 3.9e-2 / 25 / ×14 | 3.7e-3 / 2.3 | 5.1e-3 / 3.1 | 3.07 |
| S (t = 0) | 1.2e-2 / 3.0 / ×4.9 | 1.2e-3 / 0.36 | 1.7e-3 / 0.50 | 2.87 |
| S@12 | 4.4e-2 / 8.6 / ×9.8 | 3.8e-3 / 0.71 | 5.3e-3 / 0.98 | 2.96 |
| K0@12 | 7.6e-3 / 727 / ×730 | 3.7e-3 / 266 | 5.1e-3 / 368 | round-off floor |
| C3v (t = 0), tol 1e-2 | 1.9e-3 / 9.1 / ×23 | 4.6e-3 / 31 | 6.3e-3 / 43 | 2.40 |
| C3v@12 | 2.0e-2 / 150 / ×90 | 6.1e-3 / 53 | 8.5e-3 / 73 | round-off floor |
| P1 (t = 0), hot | 4.6e-3 / 5.4 / ×5.6 | 1.2e-3 / 1.3 | 1.6e-3 / 1.7 | 2.61 |
| P1@6, hot | 1.3e-2 / 13 / ×14 | 1.8e-3 / 1.8 | 2.5e-3 / 2.5 | 2.90 |
| SLAB@3, hot | 1.7e-2 / 16 / ×40 | 1.1e-2 / 17 | 1.5e-2 / 23 | 1.59 |
| SLAB@9, hot | 2.9e-2 / 26 / ×35 | 2.4e-2 / 22 | 3.3e-2 / 30 | 2.33 |
| KH@2, hot | 4.3e-3 / 16.5 / ×88 | 3.4e-4 / 1.5 | 4.6e-4 / 2.1 | 1.94 |
| KH@10, hot | 3.8e-3 / 13 / ×28 | 5.1e-4 / 1.7 | 7.1e-4 / 2.3 | 3.00 |
| C3b@12 | 5.5e-2 / 6.1 / ×11 | 6.6e-3 / 0.80 | 9.1e-3 / 1.1 | 2.99 |
| C3bp@12 | 4.7e-2 / 5.2 / ×34 | 6.6e-3 / 0.80 | 9.1e-3 / 1.1 | 2.67 |
| T1, TGV | not meaningful: the flow is chaotic, so the pointwise tolerance saturates | – | – | – |

**Notes on the headline numbers**
- **Every dt_acc is extrapolated.** None was measured; the factors run from ×4.9 to ×730.
- **The explicit step is very fine.** At dt_RK3, the time error in every heat-limited case is 1e5–1e7 below the spatial error.
- **The gain is not (min dt_acc)/(dt_RK3 at that time).** It is the minimum over time of the time-resolved ratio dt_acc(t)/dt_RK3(t). For example, Q1's gain of 1.6 is set at t ≤ 0.2.
- **The from-t = 0 ladders carry an initial layer.** The tanh edge of the initial condition (width 1/128 < Δx) excites stiff modes. Q1's error at t = 0.15 is about 400× the summed local truncation error, and it decays about 1000× by t = 1.15. The restart ladders remove it.
- **Implicit 4th-order schemes (exact-LMM basis).** BDF4 reaches a gain of 1.6–36 in the stiff cores and 266 in K0. AM4 gains about 1.4× more than BDF4. In the sound-limited S, the gain is ≤ 1.

### 5.4 Gates G1–G8 (pre-registered 2026-09-26)
- A **cell** is one smooth population × field (ρ, ρu, E) × output time.
- A band gate passes when ≥ 80% of the finite cells fall in its band.

| gate | what it tests | threshold | outcome after the 2026-09-29 fix |
|---|---|---|---|
| G1 order | reference-free fine-pair order p_succ = log₂(‖u_dt0 − u_dt0/2‖/‖u_dt0/2 − u_dt0/4‖) | p ∈ [2.7, 3.3] | fails almost everywhere (fine pairs ≈ 2); passes for P1 rest and P1@6 rest |
| G2 order constant | C_cal = e₂ᴿ/(dt₂³·τ·N₄) against the linear-theory 1/24 | within ×2 | fails |
| G2PE global prediction | e₂ᴿ/(dt₂³·τ·‖PE‖) | [0.5, 2] | fails except C3b@12 core (0.806) in [E3T]; see §8.2 |
| G2L one-step, linear theory | local error/((dt⁴/24)·N₄) | [0.5, 2] | mostly fails (best P1 hot 0.68); expected for a nonlinear f |
| G2LPE one-step, exact PE | local error/(dt⁴·‖PE‖) | [0.5, 2] | see §5A |
| G3 reference accuracy | e₄ ≤ 0.1·tol at every output, and all cells present | – | passes; count-only FAILs in [E3T] (§8.2) |
| G4 FD first derivative = f | rms(FD₁ − f)/rms(f) ≤ 1e-4 at every output, all cells present | – | passes except S (3e-3), P1 (1e-4..4e-4), T1 (0.1), TGV (2e-4): the stencil crosses moving shocks or turbulence |
| G5 limiters | no limiter activation on any rung | – | zero except S from t = 0 (72 / 168 / 312 / 624 counts); [E3T] also fails S@12 (§8.2) |
| G6 fronts | R_s within 2Δx of the archived run's front table | – | within 0.5–1.5 cells |
| G7 FD vs AD | ≥ 80% of (output, field, k ≤ 4) cells within 1e-2 | – | passes only in the Q1, C3v and SLAB cores; elsewhere the AD value lies below the FD noise |
| G8 Taylor shift | last Taylor term ≤ 0.1·tol | – | passes (n/a without 128³) |

**Reading.** Everything that checks the setup passes: the reference, the limiters, the derivatives and the time shift. RK3's single-step error matches its exact leading term wherever that can be tested.

What fails is every test that assumes a simple law for the accumulated error: a clean dt³ order, and "elapsed time × derivative at the output time" (see the open issue in §8.1).

### 5.5 Why the order is sometimes 2
**Crossover fit.** For each population, field and time, e = A·dt³ + B·dt² is fitted with non-negative A and B, and h* = B/A. The results [E3R §3]:
- **h* is not universal.** It ranges from ~2e-6 (K1 from t = 0) to beyond the tested range (Q1, G125 early, K0).
- **h* grows as the flow develops.** For K1: 2e-6 at t = 0, 3e-4 at @2, 1e-3 at @12.
- **Consequence for RK3_top3.** Where the top rung sits in the dt² regime, the upward dt³ extrapolation over-estimates the error. Q1's dt_acc is then conservative.

**Pre-registered 2×2 discriminator.** It was fixed before any S, P1 or T1 result (sha 68069bae). Two hypotheses:
- **(a) stiff order reduction:** NOT OBSERVED. P1 gives p_c ≈ 2.9; K1@2 gives order 3.0 at dt·λ_diff up to 1.5.
- **(b) non-smooth switches** (WENO-Z τ, HLLC/Einfeldt min/max, the shock): the LEADING CANDIDATE, but unproven. No switch-free residual was run.

**Heater twin.** C3b@12 at its own steps gives order about 3. The same twin on Q1's small steps (C3bp) gives order about 2. So the heater is not the cause: the order depends on the step-size regime.

### 5A. How the one-step (local) error is computed (from the code)

1. **Starting state.** It is the dt0/8 reference run's stored state u_ref(t_k) at every output k ≥ 1.
   - The test is taken inside the reference run, while it passes output step n_k (`e3_ladder.py:290-299`).
   - It is saved as `output/local/u1_kKK_hM.npy` (`e3_common.py:140-141`).
   - A restart spec "case@K" uses the same reference run, so its local cells are simply the outputs k > K of that one reference (loop `e3_combine.py:141`). **The local cells of a restart ladder are a later-time subset of the from-t = 0 ladder's cells, not an independent test.**

2. **The step.** One JAX-Fluids RK3 step of size dt_loc = dt0/M, with M ∈ LOCAL_M = (1, 2, 4) (`e3_common.py:48`).
   - It is set through `physical_timestep_size` (`e3_ladder.py:295`).
   - The time actually advanced is asserted equal to dt_loc to 1e-12 (`e3_ladder.py:298`).
   - The gates use **M = 2 only**, i.e. dt_loc = dt0/2, the plan's dt0 from t = 0 (`e3_combine.py:128, 273-284`).

3. **What it is compared against.** The reference state M_REF/M = 8/M reference steps later, u_ref(t_k + dt0/M). These offsets are stored by construction (`REF_OFFSETS`, `e3_common.py:51`; read at `e3_post.py:190-192`).
   - That target carries the reference's own one-step error, (8/M)·(dt0/8)⁴·PE = (M/8)³·dt_loc⁴·PE.
   - So the difference is divided by cf = 1 − (M/8)³, which is 1/(1 − 1/64) = 1.016 for M = 2 (`e3_post.py:194-197`).
   - `local_err_rms` = rms_P((u₁ − u_target)/cf).

4. **Norm and population.**
   - rms_P(x) = √(Σ_{cells∈P} Σ_components x²/n_P) (`e3_common.py:360-365`). Momentum is the 3-component vector.
   - The masks are built from u_ref(t_k) (`e3_common.py:300-355`).
   - The gates use the smooth populations (`SMOOTH_POPS`, `e3_common.py:356`) and the fields ρ, ρu, E.
   - The gate compares **norms**, rms(local error) against dt⁴·rms(PE). A vector check is stored separately: G2LV = rms(local error − dt⁴·PE)/rms(local error) (`e3_post.py:198-205`).

5. **The predicted value.**
   - For JAX-Fluids' Shu–Osher RK3 (c = (0, 1, ½), b = (1/6, 1/6, 2/3)), the order-4 elementary-differential error coefficients are:

     | term | coefficient |
     |---|---|
     | f‴(f, f, f) | 0 |
     | f″(f, f′f) | −1/24 |
     | f′f″(f, f) | +1/24 |
     | f′f′f′f | −1/24 |

   - Hence Φ_dt(u) − u(t + dt) = dt⁴·PE + O(dt⁵), with **PE = [−f″(f, f′f) + f′(f″(f, f)) − f′(f′(f′f))]/24** (`e3_ad.py:8-13`).
   - For a linear f = Ju this reduces to PE = −u⁗/24.
   - PE is assembled from the same nested JVPs (d1/d2 of E1's `make_ad`) on the E2 residual, heater included, with the stable-tangent WENO5-Z (`e3_ad.py:47-54`, line 53).
   - Its norm `pe_rms` is stored per population and field (`e3_post.py:182`).
   - Predicted one-step error: `local_pred_PE` = dt_loc⁴·‖PE‖ (`e3_combine.py:192`).

6. **Ratio, round-off screen and threshold.**
   - Cell value: G2LPE = local_err_rms(M = 2)/(dt_loc⁴·‖PE‖) (`e3_combine.py:279`).
   - A cell counts only if dt_loc⁴·‖PE‖ > 1e-14·rms_P(u_ref), about 50 machine epsilon (`RO_FLOOR`, `e3_combine.py:51, 273`). Otherwise it is NaN, and the excluded fraction is reported (`local_cells_below_roundoff_frac`, `e3_combine.py:332`).
   - The gate passes if ≥ 80% of the testable cells lie in [0.5, 2] (`frac_in`, `e3_combine.py:99-101`; `FRAC = 0.8`, l.53; checks at l.336-338).
   - G2L is the same with the denominator (dt_loc⁴/24)·N₄, where N₄ is the AD ‖u⁗‖ (`e3_combine.py:173-174, 282`).

7. **The bug (fixed 2026-09-29) [IL].**
   - `e3_combine.py` used h[2] = the restart rung's own step dt0_K/2, read from that rung's `rung.json` (`e3_combine.py:122-125`), at all five local sites: local_pred, local_pred_PE, above_ro, G2LPE and G2L.
   - The step actually taken is dt0/2. So the prediction was too large by (dt0_K/dt0)⁴, and the round-off screen was fed the inflated prediction.
   - The fix: dt_loc = dt0/m at those five sites, with a machine check `assert h_loc[m] == (M_REF/m) × reference rung.json dt` (`e3_combine.py:126-131`).
   - Validation: an independent numpy recompute matched 48/48 (spec, population) cells. `h_acc.csv` and `norms.csv` are byte-identical to before.
   - Specs from t = 0, Q1@2/@12 and G125@2 have dt0_K = dt0, so they were unaffected.

8. **Values per cell, before and after the fix** [HC].
   - "frac (n)" is the fraction in [0.5, 2] over n testable cells.
   - "RO" is the fraction of cells excluded as below round-off.
   - "range" is the post-fix min–max of the cell ratios.
   - Only the specs affected by the bug are listed (dt0_K/dt0 ≠ 1).

| spec, population | dt0_K/dt0 | G2LPE before | G2LPE after | RO before → after | range after | verdict change |
|---|---|---|---|---|---|---|
| K1@2 core | 4.307 | 0.00 (66) | 1.00 (2) | 0.00 → 0.97 | 0.999–1.00 | FAIL → PASS |
| K1@2 ambient | 4.307 | 0.00 (31) | 1.00 (21) | 0.53 → 0.68 | 0.997–1.29 | FAIL → PASS |
| K1@12 core | 5.175 | 0.06 (36) | nan (0) | 0.00 → 1.00 | – | FAIL → n/a |
| K1@12 ambient | 5.175 | 0.00 (16) | 1.00 (11) | 0.56 → 0.69 | 0.999–1.03 | FAIL → PASS |
| G125@12 core | 7.886 | 0.00 (36) | 0.45 (29) | 0.00 → 0.19 | 0.993–219 | FAIL → FAIL |
| G125@12 ambient | 7.886 | 0.00 (36) | 0.39 (31) | 0.00 → 0.14 | 0.926–1.49e3 | FAIL → FAIL |
| S@12 core | 1.909 | 0.03 (36) | 0.83 (36) | 0 → 0 | 0.329–7.65 | FAIL → PASS |
| S@12 ambient | 1.909 | 0.17 (36) | 0.28 (36) | 0 → 0 | 0.418–47 | FAIL → FAIL |
| P1@6 hot | 1.130 | 0.81 (42) | 0.90 (42) | 0 → 0 | 0.148–1.5 | PASS → PASS |
| P1@6 rest | 1.130 | 0.07 (42) | 0.36 (42) | 0 → 0 | 0.0097–1.05 | FAIL → FAIL |
| T1@6 full | 1.083 | 0.07 (42) | 0.07 (42) | 0 → 0 | 1.3e-4–0.73 | FAIL → FAIL |
| C3v@12 core | 1.329 | 0.00 (12) | 1.00 (12) | 0.67 → 0.67 | 0.986–1.00 | FAIL → PASS |
| C3v@12 ambient | 1.329 | 0.00 (12) | 1.00 (4) | 0.67 → 0.89 | 1.00 | FAIL → PASS |
| C3b@12 core / ambient | 59.0 | 0.00 (36) / 0.00 (36) | nan (0) / nan (0) | 0.00 → 1.00 | – | FAIL → n/a |
| SLAB@3 hot / between | 15.23 | 0.00 (45) / 0.00 (3) | nan / nan | → 1.00 | – | FAIL → n/a |
| SLAB@9 hot / between | 29.50 | 0.00 (27) / 0.00 (3) | nan / nan | → 1.00 | – | FAIL → n/a |
| TGV@4 full | 4.460 | 0.00 (78) | 0.62 (47) | 0.00 → 0.40 | 0.929–101 | FAIL → FAIL |
| TGV@20 full | 4.633 | 0.00 (30) | 0.61 (28) | 0.00 → 0.07 | 0.929–37.2 | FAIL → FAIL |
| KH@2 hot | 2.045 | 0.18 (44) | 0.21 (14) | 0.61 → 0.88 | 1.00–213 | FAIL → FAIL |
| KH@2 rest | 2.045 | 0.07 (14) | nan (0) | 0.88 → 1.00 | – | FAIL → n/a |
| KH@10 hot | 5.732 | 0.04 (90) | 0.00 (3) | 0.00 → 0.97 | 41.9–48.8 | FAIL → FAIL |
| KH@10 rest | 5.732 | 0.00 (18) | nan (0) | 0.80 → 1.00 | – | FAIL → n/a |

**Unaffected specs** (dt0_K/dt0 = 1), with their unchanged values [HC]:

| spec | G2LPE | notes |
|---|---|---|
| Q1, Q1@2, Q1@12 | 1.00 (range 0.995–1.26) | 83–94% of core cells below round-off |
| K1 | 1.00 | |
| C3v | 1.00 | |
| G125, G125@2 | 0.54–0.68 | |
| S | core 0.78, ambient 0.35 | |
| P1 | hot 0.93, rest 0.33 | |
| T1 | 0.15 | |
| K0@12, C3bp@12 | n/a | |

**Net verdict change (the user's question).** The fix turned five FAILs into PASSes:
- K1@2 core;
- K1@2 ambient;
- K1@12 ambient;
- C3v@12, core and ambient;
- S@12 core.

It turned eight FAILs into n/a (no testable cell):
- K1@12 core;
- C3b@12;
- SLAB@3;
- SLAB@9;
- KH@2 rest;
- KH@10 rest.

[E3T] prints the n/a cells as "FAIL (nan)" (§8.1). No dt_acc, gain or norm changed.

---

## 6. E4: solver follow-ups (2026-09-28 to 09-29) [E4R, E4K, E4D]

**Size of the campaign:**
- 3,230 entries were planned and 3,100 recorded.
- The 130 missing entries all belong to the excluded Taylor–Green 128³ state TGVr_128. Its builder check was exceeded by 1.45e-11 against 1e-11, below its 1.65e-11 rounding floor. It is a conservative exclusion; the state was not shown defective.
- Status of the recorded entries: 134 non-ok. These are not_converged solves plus 1 state-build error.
- Checks: 21/21 pass [LOG].

**Conventions:**
- J_G applied to a complex vector costs 2 real JVPs.
- Right-hand sides: dt·f_G for the heat operators and dt·f for L3.

**Checks that pass [E4R §viii]:**
- **Four-factor product:** reproduces the Horner T4 to 3e-16. The roots sum to −4 and multiply to 24.
- **γ values:** γ = 0.04263 ± 0.39463i and 0.45737 ± 0.23510i.
- **D coefficients:** D = [3/8, −5/18, 13/144, −1/24] are exact.
- **Complex GMRES:** equals E2's real GMRES bitwise.
- **Own BiCGStab vs `jax.scipy`:** agree to 2e-16.
- **dt → 0 (dt = 1e-3·dt_RK3):** A₀ converges in 2 iterations.
- **At L = 0:** reproduces E2's AM4 counts.

### 6.1 L1: T4(−dt·J_G) by four shifted solves (GMRES(30), 1e-12, RHS dt·f_G)
The factorization is T4(−dt·L) = Π(I − γᵢ·dt·L), solved factor by factor.

| state, 128³ | total iterations over 4 factors at m = 1, 2, 5, 10, 20 | direct T4 iterations (E2) | wall at m = 20 |
|---|---|---|---|
| H1 | 26, 34, 54, 82, 126 | 10, 18, 57, 221, 1511 | 4.47 s (direct: 1510 × 32.0 ms ≈ 48 s) |
| H2 | 30, 39, 63, 90, 134 | 12, 20, 60, 223, 1416 | 4.7 s |
| B1 | 37, 49, 75, 106, 156 | 15, 24, 69, 236, 907 | 5.25 s |
| B2 | 42, 54, 82, 115, 167 | 16, 26, 80, 274, 1547 | 5.58 s |
| Q1b (t = 1.1) | 24, 31, 52, 80, 123 | 9, 17, 55, 205, 1404 | 4.42 s |
| BLOBcr | 44, 60, 93, 134, 195 | 19, 36, 135, 605, – | 6.6 s |

- **Iteration count:** about 30–50 per factor at m = 20, flat in the state. The direct Horner T4 needs 900–1,500.
- **Where the factorization wins:** the four factors beat the direct T4 from m ≈ 5 on.
- **Accuracy:** the true residual of the final x is ≤ 2.7e-10 (max over all L1 rows, KHr 64³ at m = 20).

### 6.2 L2: cheaper Krylov iterations (128³, wall per solve to 1e-12, mean of 10)
| operator, m = 20 | GMRES(5) | GMRES(10) | GMRES(30) | BiCGStab |
|---|---|---|---|---|
| H1 (a) I − ¼dt·J_G | 208 ms (22 its) | 222 | 265 | 171 (12 its, 25 matvecs) |
| H1 (b) SBDF4 | 325 | 333 | 485 | 233 |
| H1 T4 factor f1 | 893 | 869 | 1,210 | 592 |
| B2 (a) | 307 | 302 | 439 | 267 |
| B2 (b) | 440 | 438 | 575 | 372 |
| B2 T4 factor f1 | 1,260 | 1,190 | 1,510 | 893 |

- **BiCGStab is fastest in every row.**
- **Per matvec, (a)/(b) operators:** about 6.8 ms with BiCGStab and 7.7 ms with GMRES(5), against 12.6–15.7 ms with GMRES(30). The difference is the orthogonalization overhead.
- **At 1e-8, m = 20:** H1 (a) takes 88.6 ms and a T4 factor 325 ms with BiCGStab.

### 6.3 L3: our scheme's solve matrix A₀ = T4(−dt·L) − D·J_E (RHS dt·f)
- **The matrix:**
  - L = J_G;
  - J_E = the stable-tangent Jacobian of convection + viscosity;
  - D = dt·[3/8 − (5/18)dt·L + (13/144)(dt·L)² − (1/24)(dt·L)³].
- **Cost of one iteration:** 1 J_E product and 7 J_G products.
- **The top rung is omitted,** because it needs the learned remainder.
- **Solvers:**
  - (i) unpreconditioned GMRES(30), capped at 3000 iterations;
  - (ii) the primary: FGMRES(30), with M = T4 applied through the four L1 solves at inner tolerance 1e-10 or 1e-6.

| state, 128³ | FGMRES outer k at m = 1, 2, 5, 10, 20 | unpreconditioned iterations |
|---|---|---|
| H1 | 3, 4, 4, 4, 5 | 3, 4, 16, 71, 551 |
| H2 | 4, 4, 4, 5, 5 | 5, 9, 33, 121, 926 |
| B1 | 6, 6, 8, 9, 12 | 12, 21, 62, 213, 1074 |
| B2 | 7, 9, 12, 16, 26 | 11, 19, 63, 237, 1712 |
| Q1a (t = 0.6) | 4, 4, 5, 5, 6 | 7, 12, 39, 138, 814 |
| Q1b (t = 1.1) | 4, 4, 4, 5, 5 | 4, 4, 17, 74, 604 |
| TGVm | 6, 7, 10, 13, 19 | 16, 28, 99, 388, 2636 |
| KHr / KHm | 6, 7, 10, 14, 21 / 7, 9, 13, 19, 33 | …, 3000 (cap) |
| SLABprm | 5, 6, 7, 9, 11 | 6, 8, 16, 34, 109 |
| BLOBcr / BLOBcm | 7, 9, 14, 27, 117 / 6, 7, 9, 12, 18 | …, 3000 (cap) |

- **Inner tolerance:** k is identical at 1e-6 and 1e-10, and the looser tolerance roughly halves the inner work.
- **FGMRES:** true residual 2.5e-16 to 8.9e-13 in all preconditioned rows.
- **Plain right-preconditioned GMRES** stalls at about the inner tolerance. That is why FGMRES is primary [E4D items 12-13].

Total cost per solve at 128³, in t_f [LOG]:

| state | unpreconditioned, m = 1, 2, 5, 10, 20 | FGMRES, m = 1, 2, 5, 10, 20 |
|---|---|---|
| H1 | 14.3, 19.0, 76, 338, 2623 | 39, 65, 86, 120, 246 |
| B2 | 50.9, 88, 291, 1096, 7920 | 122, 200, 434, 923, 2512 |

### 6.4 L4: P3 states [E4R §iv]
One state was taken at the minimum stiffness ratio ("r") and one at the maximum Mach number ("m"); for the slab they coincide. All are heat-limited.

| state | t | stiffness ratio (64³ / 128³) | max Mach (128³) | z_N at 20·dt_RK3 (128³) |
|---|---|---|---|---|
| TGVr | 1.2 | 9.44 / 18.72 (not verified) | 0.39 | – |
| TGVm | 0.30 / 2.1 | 13.41 / 21.03 | 0.48 | 4.69 |
| KHr | 1.6 | 6.81 / 13.76 | 0.48 | 6.35 |
| KHm | 0.30 / 2.0 | 21.38 / 14.46 | 0.58 | 11.04 |
| SLABprm | 0.72 | 7.90 / 15.62 | 1.28 | 1.14 |
| BLOBcr | 0.90 / 0.95 | 12.19 / 24.85 | 0.66 | 6.59 |
| BLOBcm | 0.15 / 0.275 | 14.17 / 27.2 | 1.15 | 3.42 |

z_L at 20·dt_RK3 is 20.9–22.9 in every state.

### 6.5 L5: cost per unit simulated time, as a ratio to RK3 (128³) [E4K, E4R §v]
**Formulas** (`e4_l5.py` docstring):

| scheme | cost per step |
|---|---|
| RK3 | the measured wall per RK3 step (M9), at m = 1 only |
| SBDF4 | t_f(E) + the M5 (b) solve |
| IMEX-RK4 | 6·t_f(E) + 5 Newton stage solves (M7), or the M5 (a) solve where M7 is absent |
| AM4, BDF4 | n_Newton·(M6 solve + t_f) |
| our scheme ("sanaa") | 2·t_f + JVP + 20·t_JG + (b) solve + k·(JVP + 7·t_JG + t_ov), with k from L3 FGMRES; the learned remainder is not costed |

- **Variant A** uses k at inner tolerance 1e-10 and excludes the cost of applying M⁻¹. **Variant B** uses the measured total L3 wall.
- **Proxies:** Q1 states use H1's building blocks; P3 states use the mean of B1 and B2.

Ratio to RK3 at m = 1, 2, 5, 10, 20:

| state | SBDF4 | IMEX-RK4 | AM4 | BDF4 | ours, A | ours, B (measured wall) |
|---|---|---|---|---|---|---|
| H1 | 0.77, 0.47, 0.28, 0.21, 0.18 | 161, 2.2, 6.0, 0.79, 2.1 | 10.4, 6.3, 2.5, 1.26, 1.00 | 10.4, 6.3, 2.5, 1.26, 1.12 | 6.1, 3.7, 1.6, 0.86, 0.56 | 14.3, 10.8, 5.7, 3.95, 3.88 |
| H2 | 0.97, 0.57, 0.33, 0.26, 0.20 | 4.2, 2.3, 1.2, 0.85, 0.61 | 13.0, 6.4, 3.1, 2.0, 1.6 | 13.0, 6.4, 3.0, 2.3, 1.9 | 7.4, 3.8, 1.6, 1.0, 0.59 | 21.8, 12.6, 7.2, 6.9, 5.7 |
| B1 | 1.03, 0.62, 0.38, 0.29, 0.21 | 16, 2.6, 4.9, 0.98, 2.9 | 20.7, 12.8, 7.7, 5.4, 6.0 | 23.2, 14, 8.7, 6.2, 7.1 | 10, 5.1, 2.7, 1.55, 1.01 | 42.6, 26.7, 22.7, 20.1, 20.9 |
| B2 | 1.13, 0.67, 0.43, 0.32, 0.22 | 5.1, 2.8, 1.6, 1.1, 0.86 | 20.5, 13.9, 8.6, 6.4, 5.6 | 23, 15.2, 9.7, 7.7, 6.9 | 11.2, 6.9, 3.6, 2.4, 1.84 | 40.2, 32.4, 27.4, 28.7, 38.7 |
| Q1a (t = 0.6) | 0.95, 0.56, 0.35, 0.26, 0.20 | 4.5, 2.4, 1.2, 0.88, 0.67 | 12.7, 7.5, 3.9, 2.7, 2.0 | 12.8, 7.5, 4.4, 3.2, 2.4 | 7.3, 3.7, 1.8, 1.0, 0.63 | 22.9, 13.5, 10.2, 7.6, 7.7 |
| Q1b (t = 1.1) | 0.78, 0.42, 0.26, 0.20, 0.17 | 3.8, 1.9, 0.98, 0.67, 0.53 | 12.6, 6.3, 2.5, 1.5, 0.86 | 12.7, 6.2, 2.5, 1.5, 0.98 | 7.1, 3.6, 1.5, 0.94, 0.54 | 17.8, 10.1, 5.5, 5.0, 4.0 |
| SLABprm | 0.88, 0.45, 0.23, 0.16, 0.12 | 4.3, 2.2, 1.05, 0.60, 0.43 | 15.8, 9.1, 4.1, 2.8, 2.1 | 18.3, 10.3, 4.6, 3.1, 2.4 | 8.7, 5.0, 2.3, 1.4, 0.88 | 25, 15.9, 9.3, 8.1, 7.7 |
| TGVm | 1.37, 0.80, 0.53, 0.40, 0.25 | 6.4, 3.4, 1.9, 1.4, 1.0 | 24, 15.8, 8.9, 6.6, 5.2 | 26.7, 17.2, 10.6, 7.5, 6.1 | 10.8, 6.2, 3.4, 2.2, 1.5 | 56, 42, 39, 39, 38 |
| BLOBcr | 1.28, 0.81, 0.51, 0.40, 0.26 | 5.8, 3.2, 1.8, 1.3, 1.0 | 26.6, 17.2, 11.7, 14.9, 100 | 29.3, 19.8, 15, 20.8, 195 | 12, 7.4, 4.4, 4.0, 7.7 | 63, 53, 56, 88, 250 |

**How to read the L5 table**
- **L5 is cost only.** Whether each scheme is stable and accurate at step m·dt_RK3 is **not** folded in:
  - SBDF4 treats convection explicitly, and its stability at m > 1 was not checked in L5;
  - E3's accurate steps are at 64³ and are extrapolated.
- **The IMEX-RK4 anomaly.** IMEX-RK4's 161 at H1, m = 1 comes from the M7 Newton stagnation at 1e-12.
- **Consistency checks:** M6 wall per iteration ÷ (linearize-apply + overhead) = 1.02–1.30. M9 ÷ 3 t_f = 1.03–1.16 [E4R §viii].

### 6.6 L6: norms for our scheme's accuracy limit [E4K]
**Per case and population (field E, min–max over outputs):**

| case / population | ‖u⁽⁵⁾‖ | r1 = ‖u⁽⁵⁾ − L u⁽⁴⁾‖/‖u⁽⁵⁾‖ | r2 = ‖L⁵u‖/‖u⁽⁵⁾‖ |
|---|---|---|---|
| Q1 core | 1.9e4 – 1.1e10 | 0.033 – 1.82 | 4.5e-13 – 1.3e-2 |
| K1 core | 5.8e2 – 6.2e9 | 0.62 – 1.31 | 5e-11 – 2.7e-7 |
| G125 core | 3.4e4 – 3.3e10 | 0.94 – 1.03 | 4e-14 – 5.6e-11 |
| K0 core | 2.8e2 – 9.6e6 | 8e-4 – 2.02 | 3.1e-5 – 0.715 |
| C3v core | 42 – 9.9e6 | 0.67 – 1.02 | 2.8e-12 – 3.5e-9 |
| KH hot | 1.2e7 – 5.9e13 | 0.019 – 1.48 | 1.3e-11 – 7e-6 |
| SLAB hot | 3.9e3 – 2.1e8 | 0.20 – 21.9 | 6.7e-11 – 3.0e-9 |
| SLAB between / front | nan | nan | nan |

**‖L⁵u‖ is ill-defined as a measure: L u = 0 exactly.** The heat term depends on the state only through T = p/(ρR). T is unchanged when u is scaled, so f_G(s·u) = f_G(u), and by Euler's theorem J_G·u = 0. The r2 column is therefore round-off amplified by |λ|⁵. For example, K0's 0.715 is not a truncation measure (§8.1).

### 6.7 L7: bridge from heater Q10 (E2) to heater Q1 (E3)
**Q1 states:**

| state | t | stiffness ratio (64³ / 128³) | dt_RK3 (128³) | max Mach |
|---|---|---|---|---|
| Q1a | 0.6 | 87.5 / 174.6 | 2.31e-5 | 1.21 |
| Q1b | 1.1 | 193.1 / 388.7 | 1.04e-5 | 1.17 |

**Results at 128³:**
- **L1 at m = 20:** 146 and 123 total iterations, against direct T4 counts of 1348 and 1404.
- **L3 FGMRES k:** 4–6 and 4–5.
- **L5, ours (A):** 0.625 and 0.542 at m = 20.

---

## 7. Corrections made along the way

1. **The acoustic limit denominator is Σ|u_i| + 3c, not Σ|u_i| + c.** It was corrected from the source on 2026-09-29. The recorded values were always correct: the loggers use JAX-Fluids' formula.
2. **E3 local-gate step (dt0_K vs dt0).** The one-step tests on restart ladders were normalized by dt0_K/2 instead of dt0/2. This was fixed, asserted, recomputed independently (48/48) and logged in the incident log. The report's earlier claim, "G2LPE fails at round-off (K1@2, G125@12)", was the artifact (§5A).
3. **Stale E2 number in the E3 report.** E3 §2 had quoted the pre-audit "207–240 ms per iteration (4.7–5.6 t_f)". It now quotes 201–241 ms (4.65–5.57 t_f) on the hf rows, 190.4–240.6 ms across all M6 128³ rows, and 184.5 ms = 4.28 t_f for a steady restart-30 cycle.
4. **Round-off hypothesis retracted.** The one-step error in the K1 core was about 80× below the ‖u⁗‖/24 estimate. I first attributed this to finite-difference round-off. The agent measured it and ruled round-off out: the cancellation among RK3's nonlinear error terms is real. This is why PE, not u⁗/24, is the right predictor, and why RK-type schemes get only bounds in E3.
5. **L u = 0.** E4's L6 found ‖L⁵u‖ at round-off level. The reason is exact (§6.6), so the requested quantity does not measure the exponential-truncation error.
6. **Other clarifications recorded during the session:**
   - The flux limiter is a binary switch, not a blend.
   - The turbulence box is 2π, not 1.
   - The TGVr_128 face-flux criterion I set was ill-posed: the passing 64³ state also failed it. The exclusion is therefore recorded as conservative.

---

## 8. Open issues

### 8.1 Analysis issues (no action without the user's go)
1. **E3 accumulation model.**
   - E3 models the global error as e ≈ C·dt^p·τ·N(τ): elapsed time × derivative size at the output time.
   - Summing per-step errors instead gives e(τ) ≈ Σᵢ dt⁴·PE(tᵢ) = dt³·∫₀^τ PE dt, before propagation and damping.
   - The derivatives decay in time here, so τ·N(τ) can badly under-estimate the sum.
   - **Affected:** G2 and G2PE, and the formula-based dt_acc (RK-PE, BDF4, AM4, IMEX-RK4). The correct form is dt_acc = (tol/(C·∫₀^τ‖u⁽⁵⁾‖dt))^(1/4).
   - **Not affected:** RK3_top3.
   - **Fix without new runs:** replace τ·N(τ) by the running integral over the stored outputs. The damping S(τ, tᵢ) would need new computations.
2. **K0.**
   - K0@12's time error sits at the round-off floor (1e-14..1e-12 relative) at every tested step.
   - RK3_top3 therefore extrapolates ×730 from a round-off value, not from a truncation error. In direction it is a lower bound, but the dt³ law is unverified.
   - The BDF4 gain of 266 rests on the τ·N model of item 1.
3. **E4 L6 is ill-defined for L⁵u** (§6.6). The quantity must be redefined, for example as L⁵ applied to a time derivative, or taken from our scheme's own error expansion, before our scheme's accuracy limit can be computed.
4. **"FAIL (nan)" in [E3T]** should print n/a for specs with no testable local cell.
5. **Three of the 402 plotted dt_acc values** do not satisfy dt_acc = dt_top·(tol/e_top)^(1/3). The worst differs by 15%; the other 399 agree to 1e-6. This is not investigated. It comes from the step-plot source check of the convergence plots.
6. **Accurate steps are extrapolated** by ×4.9 to ×730, and the order gates G1 and G2 fail. No implicit scheme has been run at the predicted step.

### 8.2 Report vs table mismatches in E3 (to reconcile before any verdict leans on them)
1. **G5, S@12.** [E3R] says the rungs are limiter-free; [E3T] fails G5 for S@12 core and ambient. Likely cause: `e3_combine.py:345` reads the limiter totals of the reference rung without the restart suffix, i.e. the from-t = 0 reference, whose early steps fired the limiter.
2. **G3 and G4.** [E3T] fails:
   - G3 for S core (value 2.27e-4), SLAB between and KH rest;
   - G4 for SLAB between (5.76e-12) and KH rest (4.72e-7).

   All these values are within threshold. The FAILs come from the "all expected cells present" condition, i.e. missing or non-finite cells.
3. **G2PE.** [E3T] passes C3b@12 core (0.806); [E3R] says G2/G2PE fail everywhere.
4. **G1.** [E3T] passes P1 rest (0.85) and P1@6 rest (0.976). This is consistent with the report's "essentially every case".

### 8.3 Conversation vs files (the files are used in this report)
1. **P1@6 hot.** On 2026-09-29 the session said the hot spots were newly passing, and then "close to passing, at 0.90". In the files, P1@6 hot **passes** both before the fix (0.81) and after it (0.90, threshold 0.8). It is not a flip.
2. **"Passes wherever it can be tested, except γ = 1.25 and TGV".** This was said in a 5-bullet summary. The files also show G2LPE failing for S ambient, P1 and P1@6 rest, KH@2 and KH@10 hot, and T1.
3. **The acoustic formula** was first stated as Σ|u_i| + c (§7 item 1).
4. **[E4K]'s M4 section prints z_N equal to z_L** (e.g. TGVr 64 "zN 22.7"). [E4R]'s M4 table gives z_N at 20·dt_RK3 = 3.553 for the same state. This is a print bug in the key-numbers file; this report uses [E4R].
5. **L3 unpreconditioned failures.** The session named "two B2 rows and one H2 row" at m = 20. [E4K] reports hf-RHS counts, and the 3000-iteration cap appears on the KHr/KHm 128³, BLOBcr/BLOBcm and TGVr/TGVm 64³ rows. The B2_128 hf count at m = 20 is 1712 (converged). The session's statement probably refers to random-RHS or other rows; it was not verified here.

---

## 9. Conclusions (numbers only, from the sections above)

1. **The cost of f is convection.** It is about 85% of t_f, with the limiters adding about 25%. Heat conduction, the stiff term, costs about 2% of t_f.
   - A full-residual JVP costs about 2.9 t_f; a heat JVP 0.055 t_f.
   - One RK3 step costs 3.1–3.5 t_f.
2. **The heater states are conduction-dominated.** z_N at 20·dt_RK3 is 0.019 on H1_128, against z_L = 22. The low-ratio states (B2, P3) have z_N of 1–11 at 20·dt_RK3.
3. **The direct T4 solve is ill-conditioned, and the four-factor form fixes it.** The direct T4 needs about 1,500 GMRES iterations at m = 20. Four shifted factors need 123–195 in total, about 10× less wall time. With them as the preconditioner, FGMRES keeps our scheme's outer count at k = 3–6 on the heater states, 12–26 on the baseline blast, and 11–117 on the P3 states.
4. **Cost per unit time at 128³ (L5, cost only):**
   - Our scheme (A) drops below RK3 only on the heater states at m ≥ 10: 0.54–0.63 at m = 20 (H1, H2, Q1a, Q1b), and 0.88 on the slab.
   - On B1, B2 and the other P3 states it stays ≥ 1.0 at m = 20.
   - With the measured L3 wall (variant B), it is 3.9–250× RK3 everywhere.
   - SBDF4 is the cheapest per unit time (0.12–0.26 at m = 20), but only the heat is implicit.
   - AM4 and BDF4 reach about 1 only on H1 and Q1b at m = 20.
5. **Accuracy (E3, 64³, extrapolated).** RK3's time error at the heat-limited step is 1e5–1e7 below the spatial error. The accuracy-admissible step is 25–727× dt_RK3 (RK3_top3) from developed states in the heat-limited cases. It is 1.6–36× (BDF4), or 266× in K0, on the exact-LMM basis, which itself is subject to issue 8.1.1.
6. **RK3's single-step error matches its exact AD leading term PE** wherever that is testable, after the fix. The accumulated-error laws do not hold: the observed order drifts between 2 and 3 with the step size, and h* is case-dependent. Stiff order reduction was not observed.
7. **Combining 4 and 5 (a synthesis, not a measurement).** On the developed heater Q1 state, BDF4-type accuracy allows a gain of about 17 (AM4 24) at 64³, and our scheme's cost drops below RK3 at m ≈ 10–20 at 128³. The two are at different grids, and our scheme's own accuracy limit is not computable until L6 is redefined. The question is therefore not closed.

---

## 10. Next steps (proposals only; nothing launched)

1. **Reconcile the four E3 report-vs-table mismatches** (§8.2) and print n/a instead of "FAIL (nan)".
2. **Recompute G2, G2PE and the formula-based dt_acc** with ∫₀^τ N dt from the stored outputs (no new runs). Report old and new side by side.
3. **Redefine the L6 quantity** for our scheme's accuracy limit. L u = 0, so use L⁵ applied to a time derivative, or the scheme's own error expansion. Then compute our scheme's dt_acc.
4. **Measure an accurate step directly.** Run one implicit scheme (for example SBDF4 or BDF4) at and around the predicted dt_acc on Q1@12 and K1@12, and measure its time error against the reference.
5. **Test the switch hypothesis for the dt² term** with a switch-free residual: smooth WENO weights and smooth min/max.
6. **Cost refinements already indicated by the data:**
   - use the fresh-JVP route for full-Jacobian products (about 25–30% less per iteration);
   - use BiCGStab or short-restart GMRES for the heat and factor solves;
   - update L5 with them.
7. **Bridge the grids:** an E3-style ladder at 128³ for Q1 (or L5 at 64³) so that accuracy and cost refer to the same grid.
8. **Investigate the three inconsistent dt_acc rows,** and the K0 extrapolation from round-off.
9. **Housekeeping (awaiting the user's go):**
   - commit the E3 fix, the E3 table and the incident entries;
   - move the GMv2 plotting code into the repo;
   - finish the BLOBc 256³ plots;
   - review the plot-convention pilot on the Q1 128³ folder, which is in progress.
