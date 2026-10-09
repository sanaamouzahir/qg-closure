# Full report of every test since the implicit-slope work began (2026-10-05 → 2026-10-07)

Written 2026-10-07 from the files on the laptop only. No ORCD access was made for this report. Every number is copied from (or recomputed from) a file named in the "Source" line of its entry. Where a value is in no file, the entry says "not recorded". Entries whose results had not reached the laptop in reviewed form say "RESULTS PENDING (job ID)".

**How to read an entry.** Each test has the same ten parts, in this order: task name; what it is; goal; scheme; test problem; Δt; comparison methods; how it was measured; results; verdict.

**Path conventions in the Source lines.**
- Paths without a prefix are relative to `C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\experiments\`.
- `SCRATCH/` = `C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-Stable-implicit-ML-augmented-time-integration-scheme\4170e779-e36e-4155-92a6-68474833f330\scratchpad\`.
- `LOG` = `E11_overnight_autonomy/LOG.md` (the coordinator's decision log). Some results (the deciding runs, the loose arms of the strong heater at 90×) exist on the laptop only as the coordinator's summary in LOG; the entry says so.
- `INCIDENTS` = `C:\Users\mouza\Downloads\qg-closure\docs\INCIDENT_LOG.md`.

**Order.** Chronological by when the work ran, grouped by study:
1. Part 1 – scalar design checks of the new scheme (laptop, 2026-10-05).
2. Part 2 – first GPU marches of the new scheme (2026-10-06).
3. Part 3 – why the order test gave about 1.8 (laptop + two GPU jobs, 2026-10-06 evening).
4. Part 4 – putting sound into L: scalar model and 1D prototype (laptop, 2026-10-06).
5. Part 5 – the sound cap measured on the GPU (2026-10-06 evening).
6. Part 6 – reusing what the step already computes: the reuse matrix (2026-10-06 evening).
7. Part 7 – stability follow-ups on the GPU: strong heater at 90×, fair control, deciding runs (2026-10-06 night).
8. Part 8 – the at-rest blocker and the frozen-weight residual (laptop + GPU, 2026-10-06 night → 07).
9. Part 9 – cost levers (2026-10-06 night → 07).
10. Part 10 – overnight extra tracks: order on Taylor–Green, largest Δt on heat cases (2026-10-07 early).
11. Part 11 – blast chord refresh (2026-10-07 morning).
12. Part 12 – jobs launched on the morning of 2026-10-07 (results pending).
13. Index table, rulings needed, unreconciled numbers.

---

## Part 0. Definitions (written once; every entry refers back here)

### 0.1 The split

f(u) = L u + N(u).
- f = the full JAX-Fluids right-hand side (WENO5-Z reconstruction, HLLC flux, positivity limiters on, viscous and heat terms).
- L = the exact heat-conduction Jacobian at the start of the step, ∂(heat term)/∂u at u_n, with κ = κ₀T³. It is rebuilt every step.
- x = Δt L.
- E(x) = (1 − γx)⁵, with γ = 0.2780538411364523 (the root of [x⁵](E eˣ) = 0).
- P(x) = the degree-4 Taylor polynomial of E(x) eˣ = 1 − 0.3902692056823x − 0.1171298199749x² + 0.02969707360308x³ + 0.01143767479676x⁴.
- Each weight is a numerator divided by E. The numerators ("EW") are:
  - EW_{n+1} = 29/48 − 0.6274543117664x + 0.2269162520229x² − 0.01844955068984x³ + 0.001662051569492x⁴
  - EW_n = 5/12 − 0.2792788357009x + 0.02029165429711x²
  - EW_{n−1} = −1/48 + 0.01646394178505x − 0.002536456787138x²
  - EW_d (option B) = −1/8 + 0.1154503173769x − 0.03292788357009x² + γ⁵x³, with γ⁵ = 0.0016620515695.
  - The earlier numerator EW_d had −0.009775623227265 as its x³ coefficient; option B replaces only that coefficient.
- Values at x = 0: 29/48, 5/12, −1/48, −1/8.
- Joint residual orders of option B: [5, 3, 3, 2] (m = 0..3). P − E eˣ = O(x⁶). W_d < 0 on all x < 0.

Source: E8_implicit_slope_first_march/spec/E8_stability_confirmation_instructions.md §0.2; E7b_implicit_slope_no_top_rung/report/E7b_report.md §0, §7.1–7.2; SCRATCH/e8rep/report/E8_report_tables.md §1 (weights printed to 12 digits, worst difference 4.9e-12).

### 0.2 New scheme (implicit slope)

**Plain English.** One step solves for u_{n+1}. The nonlinear part N and its time derivative Ṅ (the "slope") are both evaluated at the unknown u_{n+1}. There is no fifth-derivative ("top rung") term. The equation is solved by a chord iteration (Newton with a frozen matrix) with an inner Krylov solve.

**Equation.**

E u_{n+1} − Δt EW_{n+1} N(u_{n+1}) − Δt² EW_d Ṅ(u_{n+1}) = P u_n + Δt EW_n N_n + Δt EW_{n−1} N_{n−1} ≡ F

- N(u) = f(u) − L u. N_n = f_n − L u_n and N_{n−1} = f_{n−1} − L u_{n−1}, both with this step's L.
- Ṅ(u) = (J − L) f(u), computed as [f(u + ε f(u)) − f(u)]/ε − L f(u), with ε = 1e-7 (1 + ‖u‖)/‖f(u)‖. This is the "FD slope", c = 1e-7. Polynomials in x are applied by Horner with L.

**Solver steps (production settings).**
1. **Predictor.** Exact-L SBDF2: (3/2 I − Δt L) u^P = 2u_n − ½u_{n−1} + Δt(2N̄_n − N̄_{n−1}), N̄ = f − L u. Solved by FGMRES(10) on the energy-row reduction to τ_P = 1e-3, right-preconditioned by the energy-row Jacobi-CG of (I − (2/3)Δt L_κ) at τ_CG = 1e-3. The converged answer does not depend on it; it is only the start of the iteration.
2. **Residual.** G(u) = −E u + Δt EW_{n+1} N(u) + Δt² EW_d Ṅ(u) + F. Two f evaluations per residual: f(u) and f(u + ε f(u)).
3. **Chord matrix.** A v = E v − Δt EW_{n+1}(J_n v − L v) − Δt² EW_d (J_n − L) J_n v, frozen at u_n for the whole step. J_n v = [f(u_n + ε_v v) − f_n]/ε_v with ε_v = 1e-7(1 + ‖u_n‖)/‖v‖. J_n(J_n v) is a second FD product. The f''[f, v] term is dropped. Two FD products (2 f) per A·v.
4. **Preconditioner.** Heat only: M = (I − γ Δt L_κ)⁵, applied as five successive energy-row Jacobi-CG solves at τ_CG = 1e-3. L_κ = the heat operator with κ frozen. It omits the κ′ = dκ/dT part of the exact L (this matters: see the lever-6 entries).
5. **Krylov.** FGMRES(10), inner tolerance τ_in = 1e-3, at most 100 inner iterations per pass. Update u^{k+1} = u^k + δ^k with A δ^k = G(u^k). Start u⁰ = u^P.
6. **Stop rule S0.** Stop when ‖G‖ ≤ max(1e-6 ‖G0‖, 10·floor). Caps: 10 passes per step, 100 inner iterations per pass.

**The 10·floor defect (stated once, referred to in many entries).**
- As coded, the floor is registered at the first stall (a pass with ‖G_k‖ ≥ 0.9‖G_{k−1}‖) as min‖G‖ so far. That minimum includes ‖G0‖ itself (e8_step.py:43–45).
- The step is then accepted whenever ‖G‖ ≤ 10·floor (e8_step.py:51–52). A step that stops this way with floor > 1e-4‖G0‖ is only labelled "stalled" (e8_step.py:66–67); it still counts as an accepted step and the march goes on.
- So when the first pass fails to reduce G, the floor is ‖G0‖, and any ‖G‖ up to 10‖G0‖ is accepted. Observed acceptances: up to 7.4 (1D, Part F), 5.5 (1D entropy spot, Part C4), 3.0 and 9.5 (deciding runs).
- A floor stop with 1e-6 < floor ≤ 1e-4 ‖G0‖ is not even labelled "stalled": E8's tables count it as "converged".

**Scheme norm.** Per field, RMS over cells of (x / max|u_{n,field}|), then RMS over the 5 fields. Population: every cell of the periodic box; no mask.

**Other stop arms used in places.**
- S1: ‖G‖ ≤ 2e-2 ‖G0‖ (τ_in 1e-2 in the E8 cost arms; 1e-3 in the strong heater at 90×).
- S2: ‖G‖ ≤ max(0.1·e_est2, floor_S2), with e_est2 = ‖(7/1440) Δt⁵ N⁽⁴⁾‖ from divided differences of stored N and Ṅ (steps ≥ 2: Δt⁴N⁽⁴⁾ = 4ΔtṄ_{n+1} − (22/3)N_{n+1} + 12N_n − 6N_{n−1} + (4/3)N_{n−2}; step 1: 12ΔtṄ_{n+1} − 30N_{n+1} + 24N_n + 24ΔtṄ_n + 6N_{n−1}). floor_S2 = 10 eps(‖F‖ + ‖Lhs‖) + (Δt²/8)·2 eps‖f‖/e.
- T9: ‖G‖ ≤ 1e-9 ‖G0‖, cap 50 passes (order tests only).

Source: E8_implicit_slope_first_march/spec/E8_stability_confirmation_instructions.md §0.1–0.5; E8_implicit_slope_first_march/STATUS.md; SCRATCH/items23_facts.md §B.3; E9_sound_in_L/report/E9_partG.md §4; E9_sound_in_L/report/E9_partF.md §2 item 4; LOG "Deciding runs reported".

### 0.3 Earlier scheme (slope at predictor)

**Plain English.** The same weights (with the earlier EW_d), but the slope Ṅ and a top-rung term N⁽⁴⁾ are evaluated once at the predictor u^P and frozen inside the step. Only N is implicit.

Steps as coded:
1. Predictor: the same exact-L SBDF2 predictor. τ_P = 1e-3 in the first E8 controls; **τ_P = 1e-6 in the fair version** (fair control, deciding runs, E9 earlier-scheme arm).
2. Slope at u^P: Ṅ^P = [f(u^P + e f^P) − f^P]/e − L f^P.
3. Rungs at u^P: N2 = (−3.5N^P + 4N_n − 0.5N_{n−1})/Δt² + 3Ṅ^P/Δt; N3 = (−4.5N^P + 6N_n − 1.5N_{n−1})/Δt³ + 3Ṅ^P/Δt²; u2 = L f^P + Ṅ^P, u3 = L u2 + N2, u4 = L u3 + N3; top rung N4 = J_FD[u4] − L u4.
4. F = P u_n + Δt EW_n N_n + Δt EW_{n−1} N_{n−1} + Δt² EW_d Ṅ^P + Δt⁵ (7/1440) N4, with the earlier EW_d (x³ coefficient −0.009775623227265).
5. Residual G(u) = −E u + Δt EW_{n+1}(f(u) − L u) + F (1 f per pass). Chord A v = E v − Δt EW_{n+1}(J_FD[v] − L v), frozen at u^P, one FD product per A·v.
6. Preconditioner, Krylov and stop: as the new scheme (heat-only M, FGMRES(10), τ_in 1e-3, S0, caps 10/100).

Scalar-model windows of the earlier scheme at z_L = 0: dissipation axis 2.98, advection (imaginary) axis 0.17 (RK3: 2.51 and √3 = 1.73).

Source: SCRATCH/items23_facts.md §B.4; E8_implicit_slope_first_march/code/e8_paths.py (fair_entries, decide_entries); E9_sound_in_L/report/E9_partA.md "The schemes and the cells"; E7b_implicit_slope_no_top_rung/report/E7b_report.md §5a.

### 0.4 RK3 reference

SSP-RK3 at h_RK3, the stable explicit step of the case (JAX-Fluids step, CFL 0.5 applied to min(acoustic, viscous, heat) limits; for the synthetic waves 0.9 Δx/c_max).
- Unless stated, "error" = ‖u_scheme − u_RK3‖ in the scheme norm, where u_RK3 is the **accumulated RK3 march at h_RK3** from the same start: ⌈M⌉ substeps of Δt/⌈M⌉ per scheme step, continued from the same u_n.
- Only step 1 of such a march is a true one-step error from the same state.
- How u_{n−1}, u_n are formed in the marches: u_{n−1} = the stored state; u_n = RK3 over Δt (⌈M⌉ substeps).
- RK3 cost = 3M t_f per new-scheme step (3 f per RK3 step; RK3's L costs are not counted).

Source: SCRATCH/dt_limits.md "Conventions"; SCRATCH/e8rep/report/E8_report_tables.md header and §8 item 10; SCRATCH/items23_facts.md §B.0.

### 0.5 RK3 + split implicit heat (baseline)

Strang splitting: conduction(Δt/2) – RK3 flow(Δt) – conduction(Δt/2).
- Flow step = the acoustic step at CFL 0.9: 0.9 min Δx / max(|u_i| + c), recomputed every step, last step clipped to the end time.
- Conduction = two-stage L-stable SDIRK (γ = 1 − 1/√2) on the internal energy, with ρ, m frozen and κ frozen at the substep start. Each stage is one energy-row Jacobi-CG solve at τ_CG = 1e-6.
- Run once, on the weak heater 128³, to the end time of the 50-step 20× march (t₀ + 51·20 h_RK3, including the start interval): 3 acoustic steps of mean Δt = 340 h_RK3 = 7.85e-3.

Source: SCRATCH/e8rep/report/E8_report_tables.md §7 and §8 item 11.

### 0.6 Cost units

- t_f = wall time of one f evaluation, measured in each job (about 42–44 ms at 128³, about 6.0–6.3 ms at 64³).
- **COUNTED** cost = n_f + 0.055 n_L + 0.012 n_Lk (f evaluations, exact-L applications, frozen-κ L applications). Measured t_L/t_f ≈ 0.053 and t_Lκ/t_f ≈ 0.016 at 64³.
- **WALL** cost = measured step wall time / t_f.
- The two differ. Example, strong heater 128³ at 90×, 50 steps: counted mean 252, wall mean 293; wall over steps 1–10 = 275.
- Every cost below says which. RK3 = 3M t_f per new-scheme step on either measure (RK3's own cost is f only).

Source: SCRATCH/items23_facts.md §B.0, §B.2; E10_step_reuse/results/orcd/e8/s90.json (means recomputed for this report); LOG "Lever 6 checks resolved".

### 0.7 Scalar quantities

- z_L = Δt λ_L (largest heat eigenvalue, real ≤ 0). z_N = Δt λ_N (eigenvalue of J − L, complex). y = frequency × Δt of a wave (z_N = iy on the imaginary axis).
- ρ = spectral radius of the scalar step u_{n+1} = a u_n + b u_{n−1}: roots of ξ² − aξ − b, with a = (P + EW_n z_N)/D, b = EW_{n−1} z_N/D, D = E − EW_{n+1} z_N − EW_d z_N (z_L + z_N).
- New scheme at z_L = 0 on the imaginary axis: ρ(iy) = 1.0000 / 0.9995 / 0.9953 / 0.9789 / 0.8943 / 0.6666 / 0.3677 at y = 0.5 / 1 / 1.5 / 2 / 3 / 5 / 10.
- μ = eigenvalue of the heat-preconditioned chord operator in the scalar model. For the new scheme at z_L = 0, μ = 1 − (29/48)z + z²/8. Re μ = 0 at y = √8 = 2.83 ("2√2"): beyond it the inner operator is indefinite.
- E₄ = grid-scale (2-cell) energy of p and ρ, logged in the deciding runs.
- Floored momentum norm: the scheme norm with the momentum scale replaced by max(max|m|, ρ̄c̄).

Source: E7b_implicit_slope_no_top_rung/report/E7b_report.md §0, §5c; SCRATCH/items23_facts.md §A.1; E9_sound_in_L/report/E9_partA.md "Floored-momentum norm arm"; E8_implicit_slope_first_march/code/e8_paths.py (decide_entries).

### 0.8 Test problems (cases)

All on the unit periodic box (Δx = 1/N), ideal gas, JAX-Fluids WENO5-Z with positivity limiters on unless stated. PDE: compressible Navier–Stokes with heat conduction, ∂_t(ρ, m, E) + ∇·(fluxes) = viscous + ∇·(κ∇T) [+ heater source].

| plain name | grid | physics and κ law | start state | h_RK3 | what limits h_RK3 |
|---|---|---|---|---|---|
| weak heater | 128³ | blast with Gaussian heater, power 1.646e-3; γ = 1.667, μ = 1e-6, T₀ = 1e-3; κ = 0.216 T³ | stored state at t = 0.6000004 | 2.3097e-5 | heat (the source run's binding limit was heat on every step) |
| weak heater | 64³ | same | t = 0.6000234 | 9.2677e-5 | heat |
| strong heater | 128³ | same, heater power 1.646e-2; κ = 0.216 T³ | t = 1.1000020 | 2.8021e-6 | heat (binding on every one of 218977 source steps) |
| Taylor–Green | 64³ | Taylor–Green vortex, Mach 0.35, ΔT 0.5, γ = 1.667, μ = 1e-6; κ = 0.05 T³ | t = 1.2000025 | 4.0802e-4 | heat (λ_diff/λ_ac = 9.4) |
| Taylor–Green | 128³ | same | t = 1.2000250 (state "not verified by its builder" in E4; runs used allow_unverified) | 1.0200e-4 | heat (λ_diff/λ_ac = 18.7; acoustic CFL of h_RK3 = 0.018 per direction) |
| shocked blast | 64³ | point blast, γ = 1.667, μ = 1e-6, T₀ = 1e-3; κ = 0.216 T³, no heater | t = 0.5020681 | 4.3337e-3 | not recorded which limit binds; measured acoustic CFL of h_RK3 = 0.111 per direction |
| shocked blast | 128³ | same | t = 0.5007576 | 1.0115e-3 | not recorded; measured acoustic CFL 0.054 per direction |
| seeded sound wave | 64³ | gas at rest, background = means of the Taylor–Green 64³ state, κ₀ = 0; right-going plane wave along x, relative amplitude 1e-4, n = 16, 8 or 4 cells per wavelength | built, t = 0 | 1.4316e-2 = 0.9 Δx / c_max | acoustic (acoustic CFL 0.8999 at h_RK3) |
| conduction bump (E8) | 64³ | gas at rest, background T and p = medians of the weak heater 64³, Gaussian T bump, peak 4×, σ = 6 cells; κ = 0.216 T³, heater off | built, t = 0 | 0.2232 (acoustic CFL 0.9) | acoustic; the RK3 conduction step, 767, was larger (a declared deviation: M counted from the acoustic step) |
| hot conduction bump (E8b, E11) | 64³ | gas at rest, uniform T_bg = 0.392556 (max T of the weak heater 64³), p = 6.0e-4; Gaussian T bump, peak 4 T_bg, σ = 6 cells; κ = 0.216 T³, no heater | built, t = 0 | h_cond = 3.2305e-8 (conduction: 0.9 × 2.51/|λ_max|, λ_max = −6.99e7); h_ac = 1.13e-2 | conduction, by a factor 3.5e5 |
| 8³ toy | 8³ | f = real scalar heat term H(T), κ = 0.05 T³, γ = 1.4, plus −0.3 × central difference along axis 1 + 0.01(ρ − 1)²; ρ = 1 + 0.1 sin2πx, T = 1 + 0.5 exp(−(x−0.5)²/0.02), v_x = 0.1 cos2πx | built | 2e-4 (fixed) | not applicable |
| 1D prototype cases | 64 or 128 cells, 1D | numpy mirror: WENO5-Z (ε = 1e-40) on characteristic primitives + HLLC (Einfeldt speeds), no limiter, κ = 0; sound wave at rest (amplitude 1e-4, 16 cells per wavelength), sound wave in a Mach-0.3 flow, entropy spot ρ = 1 + 0.2 exp(−((x−0.5)/0.05)²) in Mach-0.3 flow | built | acoustic CFL (y stated per cell) | not applicable |

"κ₀/100" in an entry means the same case with κ = κ₀T³ divided by 100 (non-stiff), keeping the original case's h_RK3 as the unit.

The heater initial conditions themselves (blast profile, heater location and width) are not recorded in the files read for this report beyond the case names `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3` / `_P1.646e-2`.

Source: SCRATCH/dt_limits.md; E10_step_reuse/results/orcd/*/ (unit.h_rk3, unit.t_state, unit.scalar_kappa); E9_sound_in_L/report/E9_partA2.md §A2.5; SCRATCH/e8rep/report/E8_report_tables.md §1 and §8 items 2–3; E8b_order_diagnosis/report/E8b_report.md Part 4; SCRATCH/items23_facts.md §A.1b; E9_sound_in_L/report/E9_partBC.md Deviations.

**Reconciliation note on h_RK3 limits.** E9 Part A wrote that "for Taylor–Green, the blast and the heaters, h_RK3 is already the acoustic step". The later Part A2.5 measured acoustic CFLs of 0.018 (Taylor–Green 128³), 0.111 (blast 64³) and 0.054 (blast 128³) per direction at h_RK3, and the source runs of the heaters and Taylor–Green bind on the heat limit. The Part A sentence is wrong for Taylor–Green and the heaters; the measured values are used here.

---

## Part 1. Scalar design checks of the new scheme (laptop CPU, 2026-10-05)

All three entries in this part are scalar-model computations (numpy / sympy / mpmath, 50-digit weight fits). No PDE was marched. "Δt" is folded into z_L = Δt λ_L and z_N = Δt λ_N.

### 1.1 Refit of the slope weight and stability maps of the scalar step

1. **Task name.** Refit of the slope weight W_d, and stability maps of the scalar step with the slope at the converged answer.
2. **What it is.** The earlier W_d numerator turns positive for x < −5.79. With the slope moved to u_{n+1}, that positive tail could destabilise the step. This check fits new W_d candidates and maps ρ over (z_L, z_N) for each candidate and for the earlier scheme. It also evaluates ρ on measured spectra of the real cases.
3. **Goal.** Find a W_d that keeps the step stable for every flow eigenvalue at every heat eigenvalue, and check it against the real cases' spectra.
4. **Scheme.** Scalar model of the new scheme with the chord loop converged: [E − EW_{n+1} z_N − EW_d z_N (z_L+z_N)] u_{n+1} = [P + EW_n z_N] u_n + EW_{n−1} z_N u_{n−1}. Candidates for W_d:
   - refit A: degree 4, the earlier W_d's c0..c3 kept, c4 = −59/50000 (minimiser of max|W_d − W_d,exact| on [−100, 0]);
   - option B: degree 3, c3 = γ⁵ (adopted later, §0.1);
   - exact ψ-weights (W_d = −ψ1 + 3ψ2 − 3ψ3);
   - the earlier W_d with an implicit slope;
   - the running earlier scheme ("running version": SBDF2 predictor, slope and top rung at u^P, top-rung weight (7/1440)/E), computed by the production function, not re-implemented.
5. **Test problem.** u' = λ_L u + λ_N u, so N(u) = z_N u and Ṅ = z_N(z_L + z_N)u (the FD product is exact for linear f). Measured spectra: the extreme heat eigenvalue and the 10 largest Ritz values of J − L for Taylor–Green 64³/128³, the heaters 64³/128³ and the blast 64³/128³ at 10×, 20×, 30×, as a mode family {(s²z_L, s z_N,j), s ∈ [0.005, 1]}.
6. **Δt.** Scalar: z_L ∈ [−100, 0], |z_N| ≤ 100 on rays θ ∈ [90°, 180°]. Measured spectra at M = 10, 20, 30 (× h_RK3 of each case).
7. **Comparison methods.** The earlier scheme's step (scalar, same z grid). RK3's own windows (scalar): 2.513 dissipation, 1.732 advection. The exact solution |e^z|.
8. **How it was measured.** Window along a ray = the largest r with ρ ≤ 1 + 1e-6 on all of [0, r]. Stable = ρ ≤ 1 + 1e-6.
9. **Results.**

   Windows (dissipation axis / imaginary axis / sector), ray grid to |z_N| = 100:

   | z_L | refit A | option B | exact | earlier W_d, slope implicit | running earlier scheme |
   |---|---|---|---|---|---|
   | 0 | >100 / >100 / >100 | >100 / >100 / >100 | >100 all | >100 all | 2.98 / 0.17 / 0.17 |
   | −1 | all >100 | all >100 | all >100 | all >100 | 4.24 / 2.10 / 2.10 |
   | −5 | all >100 | all >100 | all >100 | all >100 | 8.31 / 5.50 / 5.41 |
   | −11 | all >100 | all >100 | all >100 | 11.69 / >100 / 11.69 | 14.88 / 10.23 / 10.04 |
   | −22 | all >100 | all >100 | all >100 | 8.47 / >100 / 8.47 | 27.9 / 14.72 / 14.41 |
   | −50 | all >100 | all >100 | all >100 | 11.77 / >100 / 11.77 | 62.05 / 26.6 / 25.3 |
   | −100 | all >100 | all >100 | all >100 | 19.84 / >100 / 19.84 | >100 / 48.4 / 45.1 |

   Over the whole map: refit A, option B, exact: every cell stable to |z_N| = 100. Earlier W_d with an implicit slope: 95.8% of cells. Running earlier scheme: 1.2% of cells, smallest window 0.17.

   Measured spectra, worst ρ over the mode family (selected; all 18 cells in the source):

   | case, multiple | exact max|e^z| | refit A | option B | earlier W_d implicit | running earlier scheme |
   |---|---|---|---|---|---|
   | Taylor–Green 64³ 30× | 1.079 | **68.2** | 1.079 | 1.079 | 1.079 (E6 baseline 3674) |
   | blast 64³ 30× | 0.989 | 0.989 | 0.989 | **46.1** | 0.989 |
   | heater 128³ 20× | ≤ 1.000 | 0.9993 | same | same | same (E6 baseline 18.1) |

   - Refit A's 68.2 is a pole on the positive real z_N axis (W_d ~ 1/x makes |W_d z_L| tend to a constant). Every admissible degree-4 c4 has such poles at z_L = −50 and −100.
   - Option B has no such pole down to z_L = −10⁴ and matches the exact W_d within 11.3% on [−1000, 0].
   - The "ρ ≈ 18 at z_L = −22" of the earlier W_d is a sampled value next to a pole at z_N = −9.293, not a plateau.
   - Inner operator μ with the heat-only preconditioner on the coupled mode families: all spectra in the right half-plane, min Re μ ≥ 0.29. Decoupled blast 64³ 20× modes leave the half-plane (span 203°, GMRES(10) 48 iterations against the earlier scheme's 13).
10. **Verdict.** Moving the slope to u_{n+1} removes the earlier scheme's small windows in the scalar model. Refit A is not clean (pole on growing modes). Option B is stable everywhere tested and closest to exact. This is a scalar-model result only.

Source: E7b_implicit_slope_no_top_rung/report/E7b_report.md §1–§4, §6; results/check2_windows.csv, check2_measured_spectra.csv, e7b_rhp_poles.json.

### 1.2 Scalar behaviour at z_L = 0: dissipation axis, advection axis, inner operator, accumulated amplitude

1. **Task name.** Scalar checks of the new and earlier schemes with no heat stiffness (z_L = 0).
2. **What it is.** At z_L = 0 all W_d variants coincide (W_d(0) = −1/8). The check tabulates ρ along the dissipation and advection axes, the inner-operator eigenvalue μ, the GMRES iterations of a normal model, and the amplitude after N steps of a pure wave.
3. **Goal.** Verify the coordinator's claimed ρ lists and find where the inner solve stops converging.
4. **Scheme.** Scalar new scheme as in 1.1; running earlier scheme as in 1.1; E6 baseline (AB2 predictor, polynomial top rung) for reference. Inner operator on the advection axis: μ = 1 − W_{n+1}(0)·iy − W_d(0)·(iy)² = 1 − y²/8 − i(29/48)y.
5. **Test problem.** u' = λ_N u with z_N = −x (dissipation) or iy (advection). Amplitude test: u_{−1} = e^{−iy}, u_0 = 1, compared with e^{iNy}.
6. **Δt.** Folded into x and y; up to |z_N| = 1000.
7. **Comparison methods.** Earlier scheme and E6 baseline, same scalar model. e^{−x}.
8. **How it was measured.** ρ (both roots), phase error of the principal root, normal-model GMRES(10) to τ = 1e-2, cap 100 (a lower bound for the real non-normal operator).
9. **Results.**

   Advection axis, new scheme:

   | y | 0.5 | 1 | 1.5 | 2 | 3 | 5 | 10 | 20 | 50 |
   |---|---|---|---|---|---|---|---|---|---|
   | ρ | 0.999993 | 0.99955 | 0.99525 | 0.97894 | 0.89433 | 0.6666 | 0.3677 | 0.1950 | 0.0911 |
   | phase error per step (rad) | −0.00015 | −0.0044 | −0.029 | −0.098 | −0.424 | — | — | — | — |

   Dissipation axis: ρ ≤ 0.36992 for |z_N| ≥ 1 (max at x = 1); 0.16–0.22 for x ∈ [2, 20]; tracks e^{−x} within 0.1% for x ≤ 0.5.

   Inner operator, new scheme: Re μ = 0.875 / 0.500 / −0.125 / −2.125 at y = 1 / 2 / 3 / 5; Re μ = 0 at y = √8 = 2.828. Normal-model GMRES(10): 19 iterations at y_max = 3, 87 at 5, not converged at 10, 20, 35 (earlier scheme: 10 / 15 / 29 / 54 / 89).

   Accumulated amplitude |u_N|, y = 1.5: new scheme 0.954 / 0.789 / 0.622 at N = 10 / 50 / 100; running earlier scheme 17.2 / 1.65e6 / 2.80e12.

   The claimed earlier-scheme imaginary-axis list (1.024, 1.23, 1.74, 4.1, 33, 1e3, 3e4, 3e6) was **not reproduced** beyond |z_N| = 1.5 by any variant tested (running version: 1.039, 1.332, 1.920, 3.667, 9.59, 45.7, 287, 4100).
10. **Verdict.** The new scheme damps waves mildly at y ≤ 2 and strongly beyond. Its inner operator becomes indefinite at y = 2√2, so with the heat-only preconditioner the inner solve can be expected to converge only up to |z_N| ≈ 3–5 on the advection axis. This later shows up as the sound cap (Parts 5 and 8).

Source: E7b_implicit_slope_no_top_rung/report/E7b_report.md §5; results/e7b_results.json.

### 1.3 Joint order conditions and a refit with every numerator free

1. **Task name.** Joint fourth-order conditions for the implicit-slope step, and refits of all four numerators.
2. **What it is.** The user corrected the first order condition: only the four weights jointly need fourth order. This derives those joint conditions, checks option B against them, and searches for lower-degree W_d. It also tests a quadratic-factor flow preconditioner in the scalar model.
3. **Goal.** Confirm option B is a valid fourth-order set and see whether a cheaper or better set exists.
4. **Scheme.** E u_{n+1} − P u_n = Δt[n1 N_{n+1} + nn N_n + nm N_{n−1}] + Δt² nd Ṅ_{n+1}. Conditions (m = 0..3): n1 + nn + nm − Eψ0 = O(x⁴); −nn − 2nm + nd + Eψ1 = O(x³); (nn + 4nm)/2 − Eψ2 = O(x²); (−nn − 8nm)/6 + Eψ3 = O(x); P − E eˣ = O(x⁵). Quadratic-factor preconditioner: M = M_heat × Π_d (I − Δt B_d/a)(I − Δt B_d/ā), a = 2.41667 + 1.46960 i.
5. **Test problem.** As 1.1 (scalar model and the same measured spectra).
6. **Δt.** As 1.1.
7. **Comparison methods.** Exact ψ-weights; the earlier (running) weight set, residual orders [5, 4, 3, 2].
8. **How it was measured.** Residual orders of each set; least-squares fit to exact weights over x ∈ [−100, 0]; pole criterion (positive pole iff b > 0 and b² ≥ 4a with a = −W_d, b = W_{n+1} + W_d z_L).
9. **Results.**

   | candidate | W_d degree | joint conditions | growing-mode pole on [−100, 0] | max rel. ΔW_d |
   |---|---|---|---|---|
   | degree 0 | 0 | yes | yes, from z_L ≈ −0.63 | 1.00 |
   | J1 (W_{n+1} x⁴ coeff. = 0) | 1 | yes | none | 0.99 |
   | J2 | 2 | yes | none | 0.71 |
   | option B | 3 | yes, orders [5, 3, 3, 2] | none (also none to z_L = −10⁴) | 0.113 |
   | free degree 3 / 4 fit | 3 / 4 | yes | yes, z_L ≤ −45 / −41 | 0.25 / 0.34 |

   J1, J2 and B all give windows > 100 everywhere and match exact |e^z| on all 18 measured cells to ≤ 8e-8.

   Quadratic-factor preconditioner: exact for single-direction flow modes at z_L = 0, but **worse than heat-only on every measured coupled spectrum** (blast 64³ 20×: 19 iterations / not converged against 5).
10. **Verdict.** Option B satisfies the joint order-4 conditions and is closest to exact; it was adopted for all later runs. The flow-factor preconditioner was rejected at this stage.

Source: E7b_implicit_slope_no_top_rung/report/E7b_report.md §7; results/e7b_joint_weights.json, e7b_joint_results.json, check2j_*.csv.

---

## Part 2. First GPU marches of the new scheme (ORCD, L40S, 2026-10-06)

Common to every entry of this part unless stated:
- **Scheme: new scheme (implicit slope), production settings.** Equation: E u_{n+1} − Δt EW_{n+1} N(u_{n+1}) − Δt² EW_d Ṅ(u_{n+1}) = P u_n + Δt EW_n N_n + Δt EW_{n−1} N_{n−1}. Steps (§0.2): (1) predictor exact-L SBDF2, FGMRES(10) to τ_P 1e-3; (2) residual G with 2 f; (3) chord A frozen at u_n, two FD products, f'' dropped; (4) M = (I − γΔtL_κ)⁵, five Jacobi-CG at τ_CG 1e-3; (5) FGMRES(10), τ_in 1e-3, cap 100 inner; (6) stop S0, cap 10 passes. FD slope c = 1e-7.
- **Reference:** accumulated RK3 march at h_RK3 from the same u_n (§0.4).
- **Cost:** both counted and wall are given; RK3 = 3M t_f per step.

### 2.1 Laptop formula check and CPU mock march (before any GPU run)

1. **Task name.** Laptop check of the step formulas, and an end-to-end CPU mock of every code path.
2. **What it is.** A numpy test of the step algebra on a diagonal linear problem, a test of the S2 error-estimate formulas on random polynomials, and a CPU-JAX run of every march and gate path on the 8³ toy.
3. **Goal.** Catch code errors before the GPU.
4. **Scheme.** New scheme algebra from e8_formulas.py (the same algebra the GPU step calls). Mock: production arms new S0/S1/S2 and earlier-scheme S0.
5. **Test problem.** (a) u' = (λ_L + λ_N)u, 400 modes, λ_L = −U(0, 60), λ_N = U(−8, 0.5) + iU(−6, 6), Δt = 0.37. (b) random cubic/quartic N(t). (c) 8³ toy (§0.8).
6. **Δt.** (a) 0.37. (c) M = 20 and 1.5 × h_RK3 = 2e-4, 3 steps each. Order mock: M = 1, 2, 4 to T_end = 16 h and 32 h.
7. **Comparison methods.** Closed-form scalar answer for (a). Toy order mock: RK3 at h/8 Richardson against h/4.
8. **How it was measured.** Relative L2 differences; ‖G‖ ratio after one exact chord pass.
9. **Results.**

   | check | threshold | measured |
   |---|---|---|
   | A applied to ones vs analytic diagonal | < 1e-13 | 3.2e-16 |
   | one chord pass vs closed form | < 1e-12 | 5.3e-14 |
   | ‖G(u1)‖/‖G(u0)‖ | < 1e-12 | 3.0e-16 |
   | S2 estimate formulas (20 cases) | < 1e-9 | worst 6.7e-12 |

   Mock order observation, toy, end-time error at Δt = h_RK3: S0 stop 2.16e-9 (1 pass, ‖G‖/‖G0‖ = 5.9e-7) against T9 stop 5.98e-12. So the 1e-6 stop can leave a solve error far above the truncation error at small Δt; the order gate was therefore run with T9.
10. **Verdict.** Formulas correct. The mock showed that S0 alone is too loose for order tests. No scalar-amplification check exists in this file (only a later PROVENANCE line claims it).

Source: SCRATCH/items23_facts.md Part A.

### 2.2 GPU smoke: weak heater 64³ at 20×, 2 steps, four arms

1. **Task name.** GPU smoke test, weak heater 64³ at 20 times the RK3 step, 2 steps.
2. **What it is.** Two steps of each arm on the real code, to check the march is finite and the chord passes converge.
3. **Goal.** Pass/fail gate before the real gate.
4. **Scheme.** New scheme with stops S0 (τ_in 1e-3), S1 and S2 (τ_in 1e-2); earlier scheme (slope at predictor), τ_P 1e-3, S0.
5. **Test problem.** Weak heater 64³ (§0.8), heater on, limiters on.
6. **Δt.** 20 × h_RK3 = 20 × 9.2677e-5 = 1.8535e-3; 2 steps from t = 0.6000234.
7. **Comparison methods.** RK3 at h_RK3 (20 substeps per step), accumulated.
8. **How it was measured.** Step error in the scheme norm; counted and wall cost; t_f = 6.21 ms.
9. **Results.**

   | arm / step | stop fired | passes | inner its | final ‖G‖/‖G0‖ | error | counted cost | wall cost |
   |---|---|---|---|---|---|---|---|
   | new S0 s1 | 1e-6 | 3 | 6,6,6 | 4.7e-7 | 2.50e-7 | 69.3 | 101.0 |
   | new S0 s2 | 1e-6 | 3 | 6,6,6 | 5.3e-7 | 3.76e-7 | 69.4 | 101.2 |
   | new S1 s1 | S1 | 1 | 4 | 1.0e-2 | 2.73e-7 | 19.5 | 28.0 |
   | new S1 s2 | S1 | 1 | 4 | 1.2e-2 | 4.45e-7 | 19.5 | 28.2 |
   | new S2 s1 | S2 | 2 | 4,4 | 1.1e-4 | 2.50e-7 | 35.8 | 52.0 |
   | new S2 s2 | S2 | 3 | 4,4,5 | 6.8e-7 | 3.76e-7 | 55.2 | 79.6 |
   | earlier S0 s1 | 1e-6 | 4 | 5,4,4,4 | 2.6e-8 | 6.88e-7 | 51.4 | 74.3 |
   | earlier S0 s2 | 1e-6 | 4 | 8,4,7,4 | 1.2e-8 | 2.38e-6 | 64.6 | 96.5 |

   RK3 = 60 t_f per step. New S0 counted breakdown, s1: 50 f (8 residual + 42 chord), 183 L, 771 L_κ. Wall split s1: predictor 1.6, residual 10.8, inner 88.5, setup 0.1 t_f.
10. **Verdict.** PASS: all finite and converged. The new scheme's error is 2.7–6.3× below the earlier scheme's. Cost on both measures is above RK3 for the tight arm.

Source: SCRATCH/items23_facts.md Part B; SCRATCH/e8rep/report/E8_report_tables.md §0.

### 2.3 Gate: weights printed to 12 digits

1. **Task name.** Weight check.
2. **What it is.** Print the code's weight numerators to 12 digits next to the specification.
3. **Goal.** Confirm the code uses option B and has no top-rung term.
4. **Scheme.** New scheme weights (§0.1).
5. **Test problem.** None (coefficients).
6. **Δt.** Not applicable.
7. **Comparison methods.** The instructions' numbers.
8. **How it was measured.** Relative difference per coefficient.
9. **Results.** Worst relative difference 4.855e-12 (EW_d x³ coefficient, because the instructions print γ⁵ to 11 digits). No W_4 term in the step: confirmed.
10. **Verdict.** Pass.

Source: SCRATCH/e8rep/report/E8_report_tables.md §1 Weights.

### 2.4 Gate: order test on the weak heater 128³ with κ₀/100

1. **Task name.** Order of accuracy on the weak heater 128³ with the conductivity divided by 100.
2. **What it is.** March to the same end time with Δt = 1, 2, 4, 8 × h_RK3 and fit the slope of the error. κ₀/100 makes the problem non-stiff.
3. **Goal.** Show fourth order (slopes ≥ 3.8).
4. **Scheme.** New scheme, production steps, run twice: stop S0 and stop T9 (1e-9, cap 50).
5. **Test problem.** Weak heater 128³ with κ = 0.00216 T³, from t₀ = 0.6000004.
6. **Δt.** M = 1, 2, 4, 8 × h_RK3 (original h_RK3 = 2.3097e-5), i.e. 2.31e-5 to 1.85e-4. End time t₀ + 64h (63/31/15/7 steps after the start step).
7. **Comparison methods.** Reference = RK3 at h/8, Richardson (p = 3) against h/4, from the same start.
8. **How it was measured.** Global error at t₀ + 64h in the scheme norm.
9. **Results.**

   | stop | M = 1 | M = 2 | M = 4 | M = 8 | slopes | mean passes |
   |---|---|---|---|---|---|---|
   | T9 | 1.379e-10 | 5.008e-10 | 1.745e-9 | 5.714e-9 | 1.86 / 1.80 / 1.71 | 2.03–3.43 |
   | S0 | 1.379e-10 | 5.008e-10 | 1.745e-9 | 5.713e-9 | 1.86 / 1.80 / 1.71 | 2.00 |

   No capped or stalled step.
10. **Verdict.** FAIL (slopes ≈ 1.8, not ≥ 3.8). The cause was investigated in Part 3: RK3 itself is only order ≈ 2 on this problem, so the problem cannot show fourth order. The march chains were submitted anyway, because the chain launched on "every gate entry recorded", not "passed".

Source: SCRATCH/e8rep/report/E8_report_tables.md §1 Order; SCRATCH/items23_facts.md Part C.

### 2.5 Gate: FD products against automatic differentiation

1. **Task name.** Finite-difference Jacobian products against exact (AD) products.
2. **What it is.** Five random unit directions v on a stored state. Compare J_FD[v] and J_FD[J_FD[v]] with jax.jvp (stable WENO tangent). Also the additivity of A.
3. **Goal.** Expected errors ≤ 1e-5 and additivity ≤ 1e-6.
4. **Scheme.** The chord products of the new scheme (ε_v = 1e-7(1 + ‖u‖)/‖v‖).
5. **Test problem.** Weak heater 128³ state; Taylor–Green 128³ state.
6. **Δt.** A built at 20× (heater), 1× (Taylor–Green).
7. **Comparison methods.** AD (forward-mode JVP with the stable WENO tangent).
8. **How it was measured.** Relative L2 error; ‖A(v+w) − Av − Aw‖/‖Av + Aw‖ over 5 pairs.
9. **Results.**

   | state | max rel J | max rel J(J) | max additivity | status |
   |---|---|---|---|---|
   | weak heater 128³ | 5.05e-1 | 2.31e-3 | 2.89e-3 | fail |
   | Taylor–Green 128³ | 6.11e-5 | 6.12e-5 | 7.54e-6 | fail |
10. **Verdict.** FAIL as specified. The 0.50 on the heater comes from random white-noise directions through non-smooth WENO switching; along f the FD product is accurate to 7.8e-7 (redesigned gate, entry 3.5). The non-additivity later turns out to matter for the inner solve (Parts 3, 8).

Source: SCRATCH/e8rep/report/E8_report_tables.md §1 FD products.

### 2.6 Gate: the predictor does not change the answer

1. **Task name.** Predictor-out-of-the-answer test, weak heater 128³ at 20×, one step.
2. **What it is.** Solve one step tightly from three different predictors and compare the answers.
3. **Goal.** The answers should agree to the solver tolerance (about 1e-9 relative).
4. **Scheme.** New scheme; stop ‖G‖ ≤ 1e-9‖G0‖ with the outer cap raised to 50. Predictors: (a) exact-L SBDF2, (b) explicit AB2 u_n + Δt(3/2 f_n − 1/2 f_{n−1}), (c) u^P = u_n.
5. **Test problem.** Weak heater 128³.
6. **Δt.** 20 × 2.3097e-5 = 4.619e-4, one step.
7. **Comparison methods.** None (three answers compared with each other).
8. **How it was measured.** ‖u(a) − u(b)‖/‖u(a)‖ and ‖u(a) − u(c)‖/‖u(a)‖.
9. **Results.** |u(a) − u(b)|/|u(a)| = 6.19e-14; |u(a) − u(c)|/|u(a)| = 6.25e-14. None of the three reached 1e-9 in 50 passes: final ‖G‖/‖G0‖ = 6.8e-8 (a), 8.5e-6 (b), 4.3e-9 (c), 4–6 inner iterations per pass.
10. **Verdict.** Status "fail" only because 1e-9 was unreachable (an FD-slope round-off floor in G, found in Part 3). The answers agree to 6e-14, so the predictor does not leak into the answer.

Source: SCRATCH/e8rep/report/E8_report_tables.md §1 Predictor.

### 2.7 Gate: three-step march, weak heater 128³ at 20×

1. **Task name.** Three-step march, weak heater 128³ at 20 times the RK3 step.
2. **What it is.** A short march to check finiteness and convergence on the target case.
3. **Goal.** All finite, all converged.
4. **Scheme.** New scheme, production steps, S0.
5. **Test problem.** Weak heater 128³.
6. **Δt.** 4.619e-4 (20 h_RK3), 3 steps.
7. **Comparison methods.** Accumulated RK3 at h_RK3.
8. **How it was measured.** Scheme-norm error.
9. **Results.** Steps 1/2/3: 3 passes each, converged; errors 2.155e-8 / 4.836e-8 / 6.055e-8.
10. **Verdict.** Pass.

Source: SCRATCH/e8rep/report/E8_report_tables.md §1 Three-step march.

### 2.8 Gate: acoustic extremes per case (Arnoldi)

1. **Task name.** Largest flow eigenvalue |z_N| per case at 1× h_RK3.
2. **What it is.** A 40-vector Arnoldi on h_RK3(J − L) at each stored state. The values decide which multiples M are "inside the cap" (M·max|z_N| ≤ 2) and "at the cap" (≤ 3).
3. **Goal.** Choose safe multiples for the marches.
4. **Scheme.** None (operator spectrum).
5. **Test problem.** All stored states.
6. **Δt.** 1 × h_RK3 of each case.
7. **Comparison methods.** E7 task-C values.
8. **How it was measured.** Extreme Ritz value and its relative residual.
9. **Results.**

   | state | max|z_N| at 1× (FD) | (AD) | M inside cap (≤ 2) | M at cap (≤ 3) |
   |---|---|---|---|---|
   | Taylor–Green 64³ | 0.107–0.110 | 0.178 | 11.3 | 16.9 |
   | Taylor–Green 128³ | 0.0515 | 0.0482 | 38.8 | 58.2 |
   | blast 64³ | 0.362 | 0.362 | 5.5 | 8.3 |
   | blast 128³ | 0.155 | 0.155 | 12.9 | 19.3 |
   | weak heater 64³ | 0.0114 | 0.0114 | 176 | 264 |
   | weak heater 128³ | 0.00578 | 0.00578 | 346 | 519 |
   | strong heater 128³ | 0.00093 | 0.00093 | 2154 | 3231 |

   Synthetic wave: h_RK3 = 1.4316e-2, wave z at 1× = −6.2e-5 + 0.3534i. Conduction bump: h_RK3 = 0.2232 (acoustic), RK3 conduction step 767 (larger: deviation).
10. **Verdict.** Recorded. These Arnoldi runs started along f and later proved to miss the grid's fastest (2-cell diagonal) sound modes; Part 5 (A3, A2.5) re-measured them from other start vectors.

Source: SCRATCH/e8rep/report/E8_report_tables.md §1 Acoustic extremes.

### 2.9 Heater stability marches (weak heater 128³ and 64³, strong heater 128³)

1. **Task name.** Stability marches on the heaters at 10–40 times the RK3 step.
2. **What it is.** 50-step marches (one of 200 steps) of the new scheme on the case the earlier scheme failed (it blew up at steps 4–6 on the weak heater at 20× in E6/E7).
3. **Goal.** All steps finite and converged; error growing at most linearly; no capped step at M ≤ 30.
4. **Scheme.** New scheme, production steps, S0.
5. **Test problem.** Weak heater 128³ and 64³; strong heater 128³ (§0.8).
6. **Δt.** See table (M × h_RK3). 50 steps (200 for the long march); end time t₀ + 51Δt counting the start interval.
7. **Comparison methods.** RK3 at h_RK3, accumulated (M substeps per step). Earlier-scheme controls in entry 2.12.
8. **How it was measured.** Step error in the scheme norm; per-step error ratio; capped/stalled flags (stalled = floor stop with floor > 1e-4‖G0‖); mean cost per step, counted and wall.
9. **Results.**

   | case | M | Δt | finite / converged / capped / stalled | max error | final error | max ratio after step 3 | mean cost counted / wall | RK3 |
   |---|---|---|---|---|---|---|---|---|
   | weak heater 128³ | 10 | 2.310e-4 | 50 / 50 / 0 / 0 | 4.02e-8 | 4.02e-8 | 3.009 | 36.9 / 43.1 | 30 |
   | weak heater 128³ | 20 | 4.619e-4 | 50 / 50 / 0 / 0 | 1.91e-7 | 1.91e-7 | 1.268 | 64.7 / 75.1 | 60 |
   | weak heater 128³ | 30 | 6.929e-4 | 50 / 50 / 0 / 0 | 4.88e-7 | 4.84e-7 | 1.142 | 80.7 / 93.6 | 90 |
   | weak heater 128³ | 40 | 9.239e-4 | 50 / 49 / 1 (step 37) / 0 | 8.34e-7 | 8.32e-7 | 1.230 | 108.0 / 125.8 | 120 |
   | strong heater 128³ | 10 | 2.802e-5 | 50 / 50 / 0 / 0 | 2.75e-10 | 2.74e-10 | 1.386 | 28.5 / 33.8 | 30 |
   | strong heater 128³ | 20 | 5.604e-5 | 50 / 50 / 0 / 0 | 1.75e-9 | 1.75e-9 | 1.332 | 34.7 / 41.0 | 60 |
   | strong heater 128³ | 30 | 8.406e-5 | 50 / 50 / 0 / 0 | 4.94e-9 | 4.93e-9 | 1.495 | 48.6 / 56.9 | 90 |
   | weak heater 64³ | 20 | 1.854e-3 | 50 / 46 / 1 (42) / 3 (23, 38, 49) | 1.69e-6 | 1.69e-6 | 1.188 | 94.7 / 139.0 | 60 |
   | weak heater 64³ | 30 | 2.780e-3 | 50 / 46 / 0 / 4 (15, 39, 42, 48) | 3.84e-6 | 3.19e-6 | 1.314 | 142.3 / 208.5 | 90 |
   | weak heater 128³, long | 20 | 4.619e-4 | 200 / 200 / 0 / 0 | 2.20e-7 | 2.16e-7 | 1.268 | 68.0 / 79.4 | 60 |

   - min p = 6.0e-4 and min T = 1.0e-3 (the ambient floors) at u_{n+1} and u^P in every heater run.
   - Step by step against the earlier E7 50-step baseline on the weak heater 128³ at 20×: the new scheme's error is 0.38–0.81 of E7's at every step (step 50: 1.914e-7 vs 3.324e-7).
   - Inner iterations per pass: mean 3.6–9.9, max 27 (weak heater 64³ at 30×).
   - **Hidden floor stop (10·floor defect).** In the weak heater 128³ 20× march, step 45 stopped on the 10·floor clause at ‖G‖/‖G0‖ = 4.05e-6 (above the 1e-6 target). The E8 table still counts it "converged", because floor < 1e-4‖G0‖ (recomputed from E10_step_reuse/results/orcd/e8/q20.json).
   - Late error ratios: weak heater 128³ 20×, mean over steps 41–50 = 1.010.
10. **Verdict.** On the heaters the new scheme is stable to 40× (weak) and 30× (strong) on 50 steps and to 200 steps at 20×, with error below the earlier scheme's. Cost: cheaper than RK3 only on the strong heater (counted 34.7 vs 60 at 20×, 48.6 vs 90 at 30×; wall 41.0 and 56.9); on the weak heater it costs about RK3 or more. The 64³ marches carry stalled and capped steps, so their numbers are partly unconverged.

Source: SCRATCH/e8rep/report/E8_report_tables.md §2, §3, §6; E10_step_reuse/results/orcd/e8/q20.json.

### 2.10 Taylor–Green marches at 1–3 times the RK3 step

1. **Task name.** Taylor–Green 64³ at 1, 1.5, 2, 3 times and 128³ at 1, 2 times the RK3 step.
2. **What it is.** Marches on a flow case with wave modes, inside the measured acoustic cap.
3. **Goal.** No growth over 50 steps at M = 1, 1.5, 2 (the earlier scheme grows 1.04–1.3 per step here).
4. **Scheme.** New scheme, production steps, S0.
5. **Test problem.** Taylor–Green 64³ and 128³ (§0.8).
6. **Δt.** 64³: 4.080e-4, 6.120e-4, 8.160e-4 (50 steps), 1.224e-3 (10 steps). 128³: 1.020e-4, 2.040e-4 (20 steps).
7. **Comparison methods.** RK3 at h_RK3, accumulated (⌈M⌉ substeps of Δt/⌈M⌉ for M = 1.5).
8. **How it was measured.** As 2.9.
9. **Results.**

   | grid | M | finite / converged / capped | max error | final error | max ratio | mean cost counted / wall | RK3 |
   |---|---|---|---|---|---|---|---|
   | 64³ | 1 | 50 / 50 / 0 | 1.11e-9 | 7.78e-10 | 2.024 | 41.8 / 61.5 | 3 |
   | 64³ | 1.5 | 50 / 50 / 0 | 4.11e-9 | 3.82e-9 | 2.006 | 58.2 / 86.2 | 4.5 |
   | 64³ | 2 | 50 / 50 / 0 | 7.22e-9 | 6.28e-9 | 3.040 | 73.7 / 110.1 | 6 |
   | 64³ | 3 | 10 / 10 / 0 | 4.54e-9 | 3.86e-9 | 1.421 (after step 3) | 81.8 / 123.3 | 9 |
   | 128³ | 1 | 20 / 20 / 0 | 2.41e-11 | 2.33e-11 | 2.152 | 25.5 / 31.1 | 3 |
   | 128³ | 2 | 20 / 20 / 0 | 1.47e-9 | 1.29e-9 | 5.182 | 55.2 / 67.1 | 6 |

   The max ratios of 2–5 are jumps, not steady growth: Part 3 (entry 3.7) showed the jumps coincide with jumps in RK3's own error.
10. **Verdict.** Finite and converged on every step; no persistent growth. Cost is 8–14× RK3 COUNTED and 10–20× WALL (RK3 is cheap here because h_RK3 is heat-limited and M is small).

Source: SCRATCH/e8rep/report/E8_report_tables.md §2, §6.

### 2.11 Shocked blast marches at 0.5–1 times the RK3 step

1. **Task name.** Shocked blast 64³ at 0.5 and 1 times, and 128³ at 1 times the RK3 step.
2. **What it is.** Marches on a case with a shock, to see where positivity fails.
3. **Goal.** Report the first negative p or T (positivity limit, not linear stability).
4. **Scheme.** New scheme, production steps, S0.
5. **Test problem.** Shocked blast 64³ and 128³ (§0.8).
6. **Δt.** 64³: 2.167e-3 and 4.334e-3 (50 steps). 128³: 1.0115e-3 (10 steps).
7. **Comparison methods.** RK3 at h_RK3, accumulated.
8. **How it was measured.** As 2.9.
9. **Results.**

   | grid | M | finite / converged / capped / stalled | max error | final error | max ratio | mean cost counted / wall | RK3 |
   |---|---|---|---|---|---|---|---|
   | 64³ | 0.5 | 50 / 48 / 0 / 2 (22, 44) | 2.63e-6 | 2.61e-6 | 1.340 | 37.6 / 53.0 | 1.5 |
   | 64³ | 1 | 50 / 49 / 0 / 1 (43) | 1.14e-5 | 1.08e-5 | 2.110 (1.145 after step 3) | 56.4 / 80.0 | 3 |
   | 128³ | 1 | 10 / 10 / 0 / 0 | 8.71e-7 | 8.71e-7 | 1.819 | 41.4 / 49.2 | 3 |

   No negative p or T anywhere (min p 6.0e-4, min T 1.0e-3).
10. **Verdict.** Finite; positivity never failed at these small multiples. Some 64³ steps were accepted stalled. Cost is 14–25× RK3 COUNTED (16–35× WALL).

Source: SCRATCH/e8rep/report/E8_report_tables.md §2.

### 2.12 Earlier scheme as control on the shared cells (predictor tolerance 1e-3)

1. **Task name.** Earlier scheme (slope at predictor) on the weak heater 128³ at 20× and 30× and on Taylor–Green 64³ at 1× and 2×.
2. **What it is.** The same cells marched with the earlier scheme, same predictor tolerance as the new scheme.
3. **Goal.** Show the difference between the schemes on identical cells.
4. **Scheme.** Earlier scheme (§0.3) with τ_P = 1e-3, heat-only M, S0. (The fair version with τ_P = 1e-6 is entry 7.2.)
5. **Test problem.** Weak heater 128³; Taylor–Green 64³.
6. **Δt.** 4.619e-4, 6.929e-4 (heater); 4.080e-4, 8.160e-4 (Taylor–Green). 50 steps each.
7. **Comparison methods.** The new scheme on the same cells (entries 2.9, 2.10); RK3 at h_RK3.
8. **How it was measured.** As 2.9.
9. **Results.**

   | case | M | new: finite/conv/capped, max error, max ratio | earlier: finite/conv/capped, max error, max ratio | earlier cost counted / wall | RK3 |
   |---|---|---|---|---|---|
   | weak heater 128³ | 20 | 50/50/0, 1.91e-7, 2.244 | 50/50/0, 5.43e-6, 1.826 | 56.9 / 63.6 | 60 |
   | weak heater 128³ | 30 | 50/50/0, 4.88e-7, 1.413 | 50/46/3 (15, 31, 33) + 1 stalled, 5.03e-5, 3.162 | 185.3 / 214.7 | 90 |
   | Taylor–Green 64³ | 1 | 50/50/0, 1.11e-9, 2.024 | 50/50/0, 8.62e-7, 1.975 | 35.2 / 52.4 | 3 |
   | Taylor–Green 64³ | 2 | 50/50/0, 7.22e-9, 3.040 | 50/50/0, 7.17e-6, 1.961 | 67.0 / 104.7 | 6 |
10. **Verdict.** The new scheme's error is 28× (heater 20×) to 1000× (Taylor–Green 2×) smaller. The earlier scheme did not blow up here with τ_P = 1e-3; its errors are large but finite. Part of its error is predictor dependence (its answer depends on u^P).

Source: SCRATCH/e8rep/report/E8_report_tables.md §2, §3.

### 2.13 Linear sound-wave test at 1–10 times the RK3 step

1. **Task name.** Seeded plane sound wave, 16 cells per wavelength, at 1, 2, 3, 5 and 10 times the acoustic RK3 step.
2. **What it is.** A small-amplitude sound wave in gas at rest. The per-step amplitude ratio is compared with the scalar prediction ρ(iy).
3. **Goal.** No growth at any M; ratios within 2% of the prediction where the solve converges.
4. **Scheme.** New scheme, production steps, S0.
5. **Test problem.** Seeded sound wave 64³, 16 cells per wavelength (mode k_x = 4), amplitude 1e-4, κ₀ = 0.
6. **Δt.** M × 1.4316e-2: 1.432e-2, 2.863e-2, 4.295e-2 (50 steps); 7.158e-2, 0.1432 (10 steps). y = 0.353 M.
7. **Comparison methods.** RK3 at h_RK3 (amplitude ratio per step). Scalar ρ at z = M × (−6.2e-5 + 0.3534i).
8. **How it was measured.** Amplitude = |Fourier coefficient| of the y,z-averaged density perturbation at k_x = 4; mean ratio over steps ≥ 3.
9. **Results.**

   | M | finite / converged / capped | mean ratio | scalar ρ | RK3 ratio | mean inner its per pass | mean cost counted / wall | RK3 |
   |---|---|---|---|---|---|---|---|
   | 1 | 50 / 44 / 6 | 0.99993 | 0.9999 | 0.99931 | 19.6 | 317 / 475 | 3 |
   | 2 | 50 / 0 / 50 | 0.99981 | 0.9998 | 0.99862 | 78.6 | 1481 / 2306 | 6 |
   | 3 | 50 / 0 / 50 | 0.99917 | 0.9992 | 0.99794 | 89.0 | 1861 / 2937 | 9 |
   | 5 | 10 / 0 / 10 | 0.98832 | 0.9883 | 0.99656 | 100 | 2715 / 4239 | 15 |
   | 10 | 5 / 0 / 5, non-finite at step 6 (in f(u^P)) | 4.77 | 0.8316 | 0.99313 | 100 | 464 / 734 | 30 |
10. **Verdict.** The ratios match the scalar ρ to 4 digits up to M = 5, but nearly every step was capped (inner solve at 100 iterations), so these are ratios of unconverged iterates. The inner solve caps already at M = 1 on this acoustic-limited state. Part 5 measured this cap in detail.

Source: SCRATCH/e8rep/report/E8_report_tables.md §2, §4, §6.

### 2.14 Conduction-bump test (acoustic-limited state)

1. **Task name.** Conduction bump 64³ at 20, 30, 50 and 100 times the RK3 step.
2. **What it is.** Gas at rest with a hot Gaussian bump, κ = κ₀T³, no flow. Intended to test the heat axis.
3. **Goal.** Finite and converged at every M; error ratio → 1.
4. **Scheme.** New scheme, production steps, S0.
5. **Test problem.** Conduction bump (E8) 64³ (§0.8): background T, p = medians of the weak heater 64³; bump peak 4×, σ = 6 cells.
6. **Δt.** M × 0.2232 (the acoustic step; the conduction RK3 step was 767): 4.46, 6.70, 11.2, 22.3. 50 steps planned.
7. **Comparison methods.** RK3 at h_RK3, accumulated.
8. **How it was measured.** As 2.9.
9. **Results.**

   | M | steps finite | converged / capped / stalled | max error | first non-finite | mean cost counted / wall | RK3 |
   |---|---|---|---|---|---|---|
   | 20 | 3 of 50 | 0 / 4 / 3 | 6.06 | step 4, residual G(u²) | 487 / 735 | 60 |
   | 30 | 3 | 0 / 3 / 3 | 5.95 | step 4, f(u^P) | 349 / 520 | 90 |
   | 50 | 3 | 0 / 3 / 3 | 5.86 | step 4, f(u^P) | 354 / 525 | 150 |
   | 100 | 2 | 0 / 2 / 2 | 20.7 | step 3, f(u^P) | 285 / 420 | 300 |

   Every pass hit the 100-iteration inner cap. Negative p and T before the blow-up (e.g. M = 50: min p −5.5, min T −2.0e4).
10. **Verdict.** FAILED, but not as a heat-axis test: M was counted from the acoustic step, so the runs were at acoustic CFL 18–90, far past the sound cap (this state's largest |Im z| is 1.44 per h_RK3, Part 5 A3). The heat axis was tested properly later on the hot bump (entries 3.9 and 10.2).

Source: SCRATCH/e8rep/report/E8_report_tables.md §1 (COND), §2, §4, §8 item 3.

### 2.15 Mode-family consistency

1. **Task name.** Scalar ρ on each case's measured spectrum against the measured error ratios.
2. **What it is.** Evaluate the new scheme's scalar ρ on the E7 Ritz values (both Δt(J − L) and ΔtL, mode family of 1.1), scaled by M, for each march cell.
3. **Goal.** max ρ ≤ 1 everywhere, and no march growing where the model says ρ ≤ 1.
4. **Scheme.** Scalar model of the new scheme.
5. **Test problem.** The march cells of 2.9–2.11.
6. **Δt.** As those cells.
7. **Comparison methods.** Measured max per-step error ratio after step 3.
8. **How it was measured.** max ρ over the family.
9. **Results.** Heaters: max ρ 0.99893–0.99973 (measured max ratios 1.14–3.01). Taylor–Green 64³: 1.0026–1.0078 (true physical growth; measured 1.42–3.04). Taylor–Green 128³: 1.00003–1.00007 (measured 2.15–5.18). Blast: 1.00005–1.00030 (measured 1.15–1.34).
10. **Verdict.** The model predicts ρ ≈ 1. The measured max ratios are larger because the error is accumulated against a march and jumps with non-smooth events in f (Part 3); they are not steady growth.

Source: SCRATCH/e8rep/report/E8_report_tables.md §5.

### 2.16 Cost arms: loose stop (S1) and error-estimate stop (S2) on the heaters

1. **Task name.** Cheaper stopping rules on the weak heater 128³ (20×, 30×) and strong heater 128³ (20×).
2. **What it is.** The same marches with stop S1 (2e-2‖G0‖) or S2 (error estimate), τ_in 1e-2.
3. **Goal.** Measure cost against error.
4. **Scheme.** New scheme, production steps except stop S1 or S2 and τ_in = 1e-2.
5. **Test problem.** Weak heater 128³; strong heater 128³.
6. **Δt.** 4.619e-4, 6.929e-4 (weak); 5.604e-5 (strong). 50 steps.
7. **Comparison methods.** The S0 marches of 2.9; RK3 at h_RK3.
8. **How it was measured.** As 2.9.
9. **Results.**

   | case | M | arm | max error | final error | mean cost counted / wall | RK3 | S0 error for comparison |
   |---|---|---|---|---|---|---|---|
   | weak 128³ | 20 | S1 | 1.24e-6 | 1.24e-6 | 14.0 / 16.3 | 60 | 1.91e-7 |
   | weak 128³ | 20 | S2 | 1.91e-7 | 1.91e-7 | 49.3 / 57.7 | 60 | 1.91e-7 |
   | weak 128³ | 30 | S1 | 2.37e-6 | 2.37e-6 | 16.4 / 18.9 | 90 | 4.88e-7 |
   | weak 128³ | 30 | S2 | 4.88e-7 | 4.84e-7 | 67.3 / 78.1 | 90 | 4.88e-7 |
   | strong 128³ | 20 | S1 | 6.54e-7 | 6.54e-7 | 13.7 / 16.2 | 60 | 1.75e-9 |

   All 50/50 finite and converged under their own rule.
10. **Verdict.** S2 gives the S0 error at 76–83% of S0's cost, slightly below RK3 on both measures. S1 is 4–6× cheaper than RK3 but its error is 5–374× larger than S0's (374× on the strong heater).

Source: SCRATCH/e8rep/report/E8_report_tables.md §2, §6.

### 2.17 RK3 with split implicit heat (the baseline), weak heater 128³

1. **Task name.** Baseline: RK3 for the flow at the acoustic step with Strang-split implicit conduction, weak heater 128³.
2. **What it is.** The cheapest standard alternative: explicit flow at the acoustic CFL, implicit heat split off.
3. **Goal.** Yardstick for the heater marches: error and cost to the same end time.
4. **Scheme.** RK3 + split implicit heat (§0.5): conduction(Δt/2) – RK3 flow(Δt) – conduction(Δt/2); SDIRK2 (γ = 1 − 1/√2) on the energy row with ρ, m, κ frozen; Jacobi-CG at τ_CG = 1e-6.
5. **Test problem.** Weak heater 128³.
6. **Δt.** Acoustic step at CFL 0.9, recomputed each step: 3 steps of mean Δt = 340 h_RK3 = 7.85e-3. End time = t₀ + 51 × 20 h_RK3 = t₀ + 2.36e-2.
7. **Comparison methods.** The new scheme at 20× (Δt = 4.619e-4, 50 steps, S0) to the same end time; RK3 at h_RK3 as the reference for both.
8. **How it was measured.** Error at the end time (reference norm); total cost over the run, counted and wall.
9. **Results.**

   | run | steps | Δt | error at the end | total cost counted | total wall | RK3 for the same time |
   |---|---|---|---|---|---|---|
   | RK3 + split implicit heat | 3 | ≈ 340 h_RK3 = 7.85e-3 | 3.017e-4 | 14 | 22 | 3060 |
   | new scheme, S0 | 50 | 20 h_RK3 = 4.619e-4 | 1.912e-7 | 3234 | 3753 | 3000 |

   (The RK3 totals differ, 3060 vs 3000, because the split run's end time includes the start interval: 51 vs 50 intervals of 20 h.)
10. **Verdict.** The split baseline is about 230× cheaper (counted) than the new scheme over the same time, and about 1580× less accurate. At equal accuracy the comparison has not been made; this is the "fair comparison" step still open.

Source: SCRATCH/e8rep/report/E8_report_tables.md §7, §8 item 11.

---

## Part 3. Why the order test gave about 1.8 (2026-10-06 evening)

Common: new scheme (implicit slope), production step code imported read-only, unless an entry names a variant. Order tests use the T9 stop (‖G‖ ≤ 1e-9‖G0‖, cap 50).

### 3.1 Toy order test on the laptop (step 1)

1. **Task name.** Order test of the production step on the 8³ toy (laptop CPU).
2. **What it is.** Global and one-step order of the new scheme on a toy whose f is smooth (no WENO, no limiters).
3. **Goal.** Pass = global slopes ≥ 3.8 and one-step slopes ≥ 4.8. If it fails, the defect is in the step and the GPU steps are skipped.
4. **Scheme.** New scheme, production step (e8_step.Step8), T9 stop.
5. **Test problem.** 8³ toy (§0.8).
6. **Δt.** M = 1, 2, 4, 8 × 2e-4. Global: end time t₀ + 64h (63/31/15/7 steps). One step: from u_n = reference at t₀ + 8h.
7. **Comparison methods.** Reference = RK3 at h/16, Richardson (p = 3) against h/8. Reference error A = |fine − coarse|/7, B = |R(h/16,h/8) − R(h/8,h/4)|.
8. **How it was measured.** Scheme norm (scales of u_ref).
9. **Results.**

   | Δt | global error | one-step error | passes |
   |---|---|---|---|
   | 1 h | 6.365e-12 | 7.089e-13 | 2 |
   | 2 h | 1.255e-11 | 2.560e-12 | 2 |
   | 4 h | 2.428e-11 | 8.471e-12 | 2 |
   | 8 h | 4.427e-11 (1 step capped at 4.8e-9) | 2.489e-11 | 4 |

   Global slopes 0.98 / 0.95 / 0.87; one-step slopes 1.85 / 1.73 / 1.55. Reference error A ≤ 0.49% of the scheme error. max|Δt λ| ≤ 0.076 (non-stiff).
10. **Verdict.** FAIL: the order loss sits in the step itself (f is smooth here). GPU steps 2–3 were not run as specified.

Source: E8b_order_diagnosis/report/E8b_report.md "Step 1 result"; results/step1/step1_base_k16.json.

### 3.2 Which part of the step loses the order (toy, laptop)

1. **Task name.** Slope variants on the 8³ toy: exact slope, other FD sizes, L = 0.
2. **What it is.** Subclasses of the production step that change only the line computing J f(u) in the residual.
3. **Goal.** Locate the order loss.
4. **Scheme.** New scheme with the slope's J f(u) from: one-sided FD with c = 1e-5, 1e-6, 1e-7 (production), 1e-8, 1e-9; exact JVP (jax.jvp); and L = 0 with FD or exact slope. Chord products stay FD at 1e-7.
5. **Test problem.** 8³ toy.
6. **Δt.** M = 1, 2, 4, 8 × 2e-4 (and 4–32 × h for the exact slope, end time t₀ + 128h).
7. **Comparison methods.** Compensated (TwoSum) RK3 at h/16, Richardson against h/8; its error ≤ 1.1e-15.
8. **How it was measured.** One-step and global errors, scheme norm.
9. **Results.**

   | variant | one-step 1 / 2 / 4 / 8 h | one-step slopes |
   |---|---|---|
   | production c = 1e-7 | 7.09e-13 / 2.56e-12 / 8.47e-12 / 2.49e-11 | 1.85, 1.73, 1.55 |
   | c = 1e-5 | 7.09e-11 / 2.56e-10 / 8.53e-10 / 2.57e-9 | 1.85, 1.74, 1.59 |
   | exact slope | 2.72e-16 / 6.98e-15 / 6.53e-14 / 1.55e-12 | 4.68, 3.22, 4.57 (round-off at small M) |
   | exact slope, larger steps 4 / 8 / 16 / 32 h | 2.31e-14 / 6.19e-13 / 1.65e-11 / 3.96e-10 | 4.75, 4.74, 4.59 (global 3.31, 3.90, 3.78) |

   Errors scale exactly with ε (10× per decade). Size check: δṄ·‖Ṅ‖ × Δt²/8 = 8e-13 predicts the measured 7.1e-13.
10. **Verdict.** On the toy the FD slope's fixed-ε truncation error, entering as Δt²W_d·δṄ, costs one order per step (global order 1). With the exact slope the step is fourth order (global 3.8–3.9). Proposed fixes (JVP slope or central difference) were not applied.

Source: E8b_order_diagnosis/report/E8b_report.md "Follow-up on the laptop"; results/step1b/.

### 3.3 Order on the real cases with the exact slope (GPU job 1)

1. **Task name.** Exact (JVP) slope against FD slope on the weak heater 128³ (κ₀/100) and Taylor–Green 128³.
2. **What it is.** The toy finding re-tested on the real code: does the exact slope restore fourth order?
3. **Goal.** Separate the slope error from other error sources.
4. **Scheme.** New scheme, production settings, T9 stop (cap 50); slope FD (c = 1e-7) or exact (JVP with stable WENO tangent).
5. **Test problem.** Weak heater 128³ with κ₀/100; Taylor–Green 128³ (original κ).
6. **Δt.** Weak heater: M = 1, 2, 4, 8 × 2.3097e-5 to t₀ + 64h, and M = 8, 16, 32, 64 to t₀ + 512h; one step from t₀ + 64h at M = 1–64. Taylor–Green: M = 1, 2, 4, 8 × 1.02e-4 to t₀ + 64h; one step from t₀ + 8h.
7. **Comparison methods.** Compensated RK3 at h/8, Richardson against h/4 (error B 4.4e-12 on the heater at t₀ + 64h, 3.2% of the smallest error; 1.4e-11 on Taylor–Green).
8. **How it was measured.** Global and one-step errors, scheme norm; max|x| from a 40-step Arnoldi on ΔtL.
9. **Results.**

   | case | measure | FD slope | exact slope | slopes |
   |---|---|---|---|---|
   | weak heater κ₀/100 | global, M = 1/2/4/8 | 1.379e-10 / 5.008e-10 / 1.745e-9 / 5.714e-9 | identical to 4 digits | 1.86, 1.80, 1.71 |
   | weak heater κ₀/100 | global, M = 8/16/32/64 | 2.196e-8 / 8.722e-8 / 3.940e-7 / 1.628e-6 | identical | 1.99, 2.18, 2.05 |
   | weak heater κ₀/100 | one step, M = 1…64 | 8.48e-12 … 7.31e-7 | identical | 2.31, 3.04, 3.04, 2.43, 2.91, 2.67 |
   | Taylor–Green 128³ | global, M = 1/2/4/8 | 3.310e-10 / 1.156e-9 / 2.638e-9 / 7.357e-9 | 3.293e-10 … 7.352e-9 | 1.80, 1.19, 1.48 |
   | Taylor–Green 128³ | one step | 1.27e-12 … 6.24e-10 | same | 3.23, 2.75, 2.96 |

   - Capped steps (50 passes) at 32× and 64× on the heater: FD 8 and 7, exact 2 and 1 (FD slope noise puts a floor under G).
   - max|x| on the heater grows from 0.70 at t₀ to 1.84 at t₀ + 512h at M = 64 (κ ∝ T³ rises as it heats). Taylor–Green: max|x| = 1.16 already at M = 1 (max|λ(L)| = 1.13e4): the whole Taylor–Green ladder is stiff.
10. **Verdict.** On the real cases the slope is not the limit: FD and exact agree to 3–4 digits. Another error source (non-smooth f in time) holds the order near 2. Taylor–Green cannot settle it because its ladder is stiff.

Source: E8b_order_diagnosis/report/E8b_report.md "GPU job"; results/e8b_tables.md.

### 3.4 One step at working multiples: slope variants and their cost

1. **Task name.** One step of the weak heater 128³ (original κ₀) at 10, 20, 30 times the RK3 step, with FD, exact and central slopes.
2. **What it is.** A true one-step error from the same state, and the cost breakdown per step for each slope variant.
3. **Goal.** Does the slope choice change the answer or the cost at working Δt?
4. **Scheme.** New scheme, production settings, S0, outer cap 10. Slope: FD (c = 1e-7), exact JVP, or central [f(u + e f) − f(u − e f)]/(2e) with c = 1e-5.
5. **Test problem.** Weak heater 128³.
6. **Δt.** 2.310e-4, 4.619e-4, 6.929e-4; one step.
7. **Comparison methods.** RK3 at h_RK3 from the same u_n over Δt (true one-step error; its own error 5.2e-12 / 2.2e-11 / 3.7e-11).
8. **How it was measured.** Scheme-norm error; WALL cost per step in t_f (t_f = 44.29 ms), split by element.
9. **Results.**

   | M | slope | error | passes | step WALL t_f | predictor | residuals | chord products | precond. CG | other | f | JVP | FGMRES its | RK3 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
   | 10 | FD | 3.822e-9 | 2 | 38.1 | 0.6 | 7.9 | 24.3 | 4.0 | 1.3 | 24 | 0 | 7 | 30 |
   | 10 | exact | 3.822e-9 | 2 | 44.1 | 0.6 | 13.5 | 24.8 | 4.0 | 1.3 | 21 | 3 | 7 | 30 |
   | 10 | central | 3.821e-9 | 2 | 41.5 | 0.6 | 10.9 | 24.7 | 4.0 | 1.3 | 27 | 0 | 7 | 30 |
   | 20 | FD | 2.155e-8 | 3 | 73.3 | 0.7 | 10.9 | 49.4 | 10.2 | 2.2 | 44 | 0 | 15 | 60 |
   | 20 | exact | 2.155e-8 | 3 | 80.4 | 0.7 | 18.0 | 49.3 | 10.2 | 2.2 | 40 | 4 | 15 | 60 |
   | 20 | central | 2.155e-8 | 3 | 77.0 | 0.7 | 14.8 | 49.1 | 10.3 | 2.2 | 48 | 0 | 15 | 60 |
   | 30 | FD | 1.255e-7 | 3 | 85.0 | 0.7 | 10.7 | 57.3 | 13.7 | 2.6 | 50 | 0 | 18 | 90 |
   | 30 | exact | 1.255e-7 | 3 | 92.5 | 0.7 | 17.9 | 57.7 | 13.6 | 2.6 | 46 | 4 | 18 | 90 |
   | 30 | central | 1.255e-7 | 3 | 88.9 | 0.7 | 14.4 | 57.6 | 13.6 | 2.6 | 54 | 0 | 18 | 90 |

   One residual evaluation: 2.06 t_f (FD), 3.87 (exact), 3.10 (central). One JVP ≈ 1.8 t_f. All stopped on the 1e-6 clause.
10. **Verdict.** The slope choice does not change the answer (4 digits). Exact costs 9–16% more per step, central 5–9%. Chord products are 56–67% of every step. Wall cost is about RK3's (above at 10× and 20×, slightly below at 30×).

Source: E8b_order_diagnosis/report/E8b_report.md "Weak heater 128³, original κ₀: one step at working multiples".

### 3.5 Redesigned FD gate (along f)

1. **Task name.** FD product along f against AD, five states.
2. **What it is.** The gated quantity is J_FD f against J_AD f along v = f/‖f‖ (the direction the slope uses). Random directions, J(Jv) and additivity of A are reported, not gated.
3. **Goal.** Pass if the error along f ≤ 1e-6.
4. **Scheme.** FD product with c = 1e-7; AD = JVP with the stable WENO tangent.
5. **Test problem.** Weak heater 128³, strong heater 128³, Taylor–Green 128³, blast 64³, blast 128³.
6. **Δt.** A built at 20× (heaters), 1× (others).
7. **Comparison methods.** AD.
8. **How it was measured.** Relative L2 error.
9. **Results.**

   | state | along f | verdict | random worst J | worst J(Jv) | worst additivity of A |
   |---|---|---|---|---|---|
   | weak heater 128³ | 7.80e-7 | pass | 5.05e-1 | 2.31e-3 | 2.89e-3 |
   | strong heater 128³ | 5.35e-7 | pass | 1.12e-1 | 6.61e-5 | 2.09e-4 |
   | Taylor–Green 128³ | 1.79e-5 | fail | 6.11e-5 | 6.12e-5 | 7.54e-6 |
   | blast 64³ | 1.14e-6 | fail (marginal) | 5.63e-1 | 7.75e-1 | 1.51e-1 |
   | blast 128³ | 9.77e-7 | pass | 5.31e-1 | 7.64e-1 | 1.24e-1 |
10. **Verdict.** The slope direction is accurate on the heaters and the blast at 128³. Taylor–Green fails along f (1.8e-5). Random-direction FD products are strongly non-additive on the heaters and the blast (up to 0.15 for A).

Source: E8b_order_diagnosis/report/E8b_report.md "Redesigned FD gate".

### 3.6 RK3's own order and the limiter-off arm (GPU job 2, parts 1a and 1b)

1. **Task name.** Order of RK3 alone on the weak heater 128³ (κ₀/100), with positivity limiters on and off.
2. **What it is.** If RK3 itself is not third order here, no scheme can show its order. The limiter-off arm removes the positivity block in memory.
3. **Goal.** Find whether f is smooth in time on this problem, and whether the limiters are the cause.
4. **Scheme.** RK3 alone at Δt = M h; new scheme (FD slope, T9) with limiters off.
5. **Test problem.** Weak heater 128³ with κ₀/100; limiters on (lane default) or off (State.lane_limiters = "off", read back: every limiter False).
6. **Δt.** M = 1, 2, 4, 8 × 2.3097e-5 to t₀ + 64h; one RK3 step at M = 1–64 from t₀ + 64h.
7. **Comparison methods.** (i) Kahan-summed RK3 at h/16; (ii) compensated RK3 h/8 Richardson against h/4 (A 4.2e-13, B 4.4e-12 at t₀ + 64h). The two references differ by 9.0e-13.
8. **How it was measured.** Scheme-norm error.
9. **Results.**

   | Δt | RK3 global (vs Kahan h/16) | new scheme global, limiters off | RK3 one step |
   |---|---|---|---|
   | 1 h | 4.203e-11 | 1.379e-10 | 3.62e-12 |
   | 2 h | 1.857e-10 | 5.008e-10 | 1.24e-11 |
   | 4 h | 6.861e-10 | 1.745e-9 | 6.46e-11 |
   | 8 h | 2.888e-9 | 5.714e-9 | 1.50e-10 |
   | 16 / 32 / 64 h | – | – | 4.14e-9 / 4.11e-8 / 2.05e-7 |

   RK3 global slopes 2.14, 1.89, 2.07; one-step slopes 1.77, 2.38, 1.22, 4.78, 3.31, 2.31 (smooth f would give 4). New scheme slopes 1.86, 1.80, 1.71. **Limiters off changes nothing**: every number equals the limiter-on value to 3–4 digits. Largest heat eigenvalue 553.7 (max|x| ≤ 0.10).
10. **Verdict.** RK3 itself is only second order on this problem: f is not smooth in time. The limiters are not the cause (they never activate here). The leading candidate left is WENO-Z weight switching; it was not tested here because no linear-weight switch was found.

Source: E8b_order_diagnosis/report/E8b_report.md "GPU job 2" Verdicts 1, Parts 1a, 1b.

### 3.7 Taylor–Green 128³ at twice the RK3 step, tight stop, run twice

1. **Task name.** Taylor–Green 128³ at 2 times the RK3 step with the 1e-9 stop, two identical runs.
2. **What it is.** E8's Taylor–Green 128³ M = 2 march had error-ratio jumps up to 5.2. This repeats it twice with a tight stop and compares with RK3's own error.
3. **Goal.** Decide whether the growth is a scheme instability.
4. **Scheme.** New scheme, production settings except stop ‖G‖ ≤ 1e-9‖G0‖ (cap 50).
5. **Test problem.** Taylor–Green 128³.
6. **Δt.** 2 × 1.02e-4 = 2.04e-4; 50 steps (end time t₀ + 51Δt).
7. **Comparison methods.** Accumulated RK3 at h_RK3 (its own error 6.9e-12 → 1.6e-10). RK3's own error: RK3 at h against compensated RK3 h/4 Richardson against h/2.
8. **How it was measured.** Scheme-norm error with reference scales; ratio err_k/err_{k−1}.
9. **Results.**

   | step | error run 1 | run 1 − run 2 | ratio | RK3's own error | RK3's own ratio | final ‖G‖/‖G0‖ | passes |
   |---|---|---|---|---|---|---|---|
   | 1 | 7.591e-12 | 1.1e-18 | – | 2.029e-12 | – | 4.1e-10 | 6 |
   | 5 | 5.197e-11 | 2.7e-19 | 3.292 | 9.594e-12 | 3.263 | 3.4e-10 | 5 |
   | 14 | 5.129e-10 | 8.4e-19 | 5.064 | 2.483e-11 | 2.080 | 3.4e-10 | 6 |
   | 17 | 1.427e-9 | 1.0e-18 | 2.894 | 2.776e-10 | 11.020 | 3.5e-10 | 7 |
   | 30 | 1.229e-9 | 1.8e-18 | 1.079 | 1.863e-10 | 0.988 | 7.3e-10 | 7 |
   | 50 | 1.012e-9 | 4.0e-18 | 0.982 | 1.534e-10 | 0.988 | 3.4e-10 | 4 |

   No capped or stalled step. Full 50-step table in the source appendix.
10. **Verdict.** Not a scheme instability: every jump coincides with a jump in RK3's own error (non-smooth events in f); between jumps the error holds or decays (late ratios 0.96–0.98). The scheme's error is 5–20× RK3's own error at h (expected, since the scheme takes 2h).

Source: E8b_order_diagnosis/report/E8b_report.md Part 2.

### 3.8 Sound waves: exact (AD) chord products against FD products

1. **Task name.** Seeded sound waves (16 and 4 cells per wavelength) with exact chord products.
2. **What it is.** Swap the chord matrix's FD products for jax.jvp at u_n (in-memory patch). Compare with FD products at y = 0.35, 0.7, 1.5, 3.
3. **Goal.** Does an exact (additive) chord matrix lift the sound cap?
4. **Scheme.** New scheme, production settings (S0, caps 10/100); chord products AD or FD. Slope FD.
5. **Test problem.** Seeded sound waves 64³, κ₀ = 0, amplitude 1e-4 (E9 states).
6. **Δt.** Δt = (y/y₁) h_RK3 with h_RK3 = 1.4316e-2; y₁ = 0.353 (16 cells), 1.265 (4 cells). 20 steps.
7. **Comparison methods.** Accumulated RK3 at h_RK3 (amplitude ratio per step). FD cells at y = 1.5 and 3 are E9 Part A entries.
8. **How it was measured.** Amplitude ratio of the seeded mode; inner iterations; capped/stalled.
9. **Results.**

   | cells/λ | y | products | steps done | max inner its | capped | amplitude ratio min / max | RK3 ratio | status |
   |---|---|---|---|---|---|---|---|---|
   | 16 | 0.35 | AD | 20 | 17 | 1 | 0.999929 / 0.999940 | 0.999335 | not converged |
   | 16 | 0.35 | FD | 20 | 100 | 2 | 0.999929 / 0.999940 | 0.999335 | not converged |
   | 16 | 0.7 | AD | 20 | 55 | 0 (19 stalled) | 0.814 / 3.308 | 0.998670 | not converged |
   | 16 | 0.7 | FD | 20 | 100 | 20 | 0.999790 / 0.999829 | 0.998670 | not converged |
   | 16 | 1.5 | AD | 7 | 100 | 6 | 0.995 / 19.9 | 0.998085 | non-finite |
   | 16 | 1.5 | FD | 20 | 100 | 20 | 0.994978 / 0.995437 | 0.998086 | not converged |
   | 16 | 3 | AD / FD | 6 / 6 | 100 | 5 / 5 | 0.905 / 11.2; 0.906 / 6.16 | 0.994994 | non-finite |
   | 4 | 0.35 | AD / FD | 20 | 3 / 6 | 0 | 0.939 / 0.963 (both) | 0.951256 | ok |
   | 4 | 0.7 | AD / FD | 20 | 3 / 12 | 6 / 7 | 0.875 / 0.919 (both) | 0.895394 | not converged |
   | 4 | 1.5 | AD / FD | 20 | 21 / 100 | 0 / 9 | 0.682 / 1.311; 0.778 / 1.070 | 0.787812 | not converged |
   | 4 | 3 | AD / FD | 14 / 9 | 59 / 100 | 1 / 2 | 0.300 / 13.1; 0.646 / 10.6 | 0.57 | non-finite |
10. **Verdict.** Exact products make the inner solve converge faster but the outer chord iteration stalls (the stable WENO tangent is not the derivative of the actual residual on a near-flat 1e-4 wave). The cap does not move; it gets worse at y = 0.7–1.5.

Source: E8b_order_diagnosis/report/E8b_report.md Part 3.

### 3.9 Hot conduction bump at 20–100 times the conduction step

1. **Task name.** Hot conduction bump 64³ at 20, 30, 50, 100 times the RK3 conduction step.
2. **What it is.** A properly conduction-limited bump (background T = the heater's core T), testing the heat axis at large z_L.
3. **Goal.** Stability and convergence on the heat axis.
4. **Scheme.** New scheme, production settings, S0, FD slope.
5. **Test problem.** Hot conduction bump 64³ (§0.8): T_bg = 0.392556, p = 6e-4, peak 4T_bg, σ = 6 cells, κ = 0.216T³.
6. **Δt.** M × h_cond, h_cond = 3.23e-8: 6.46e-7, 9.69e-7, 1.62e-6, 3.23e-6. z_L = −45.3 / −68.0 / −113.3 / −226.7; largest |z_N| ≤ 8.3e-4. 50 steps.
7. **Comparison methods.** Accumulated RK3 at h_cond (M substeps per step); its own error peaks at 1.4e-7 / 8.3e-8 / 4.0e-8 / 1.6e-8.
8. **How it was measured.** Scheme-norm error and ratios.
9. **Results.**

   | M | steps | error step 1 | error step 50 | ratios steps 2–6 | max ratio steps 5–50 | capped | passes mean / max | max inner its | min p |
   |---|---|---|---|---|---|---|---|---|---|
   | 20 | 50 | 1.40e-4 | 5.71e-7 | 0.26, 0.46, 0.65, 0.76, 0.81 | 0.977 | 0 | 3.8 / 9 | 5 | 3.09e-4 |
   | 30 | 50 | 2.07e-4 | 1.03e-6 | 0.25 … 0.82 | 0.978 | 0 | 4.0 / 10 | 5 | 2.88e-4 |
   | 50 | 50 | 2.94e-4 | 1.98e-6 | 0.28 … 0.82 | 0.978 | 1 (step 1, pass cap) | 4.7 / 10 | 5 | 2.63e-4 |
   | 100 | 50 | 4.59e-4 | 4.35e-6 | 0.30 … 0.84 | 0.979 | 2 (steps 1–2, pass cap) | 5.0 / 10 | 7 | 2.33e-4 |

   Nothing non-finite; min T stays at T_bg. Cost not tabulated in the source.
10. **Verdict.** Stable on the heat axis to z_L = −227: the error decays (ratios < 1). One or two start steps at 50× and 100× end at the pass cap.

Source: E8b_order_diagnosis/report/E8b_report.md Part 4.

---

## Part 4. Putting sound into L: scalar model and 1D prototype (laptop CPU, 2026-10-06)

Common: "sound in L" means L = L_heat + L_ac, where L_ac is the acoustic operator linearised at zero velocity, ∂_tδρ = −Dm, ∂_tm = −(γ−1)DδE, ∂_tδE = −D(hm), h = γp/((γ−1)ρ), D = 6th-order central difference. Then z_L = x_h + i·y_ac (heat plus sound) and N keeps only convection and WENO's dissipation. Weights: option B unless stated (imported, never retyped). Slope FD c = 1e-7.

### 4.1 Scalar model with sound in L (Part B)

1. **Task name.** Scalar stability map of the new scheme with a complex heat-plus-sound eigenvalue in L.
2. **What it is.** Map ρ, Schur–Cohn margins, |a| and Re μ over z_L = x_h + i y_ac and z_N in the closed left half-plane, both signs of Im z_N.
3. **Goal.** Check ρ ≤ 1 and Re μ > 0 for |z_N| ≤ 2 (pilot gate "B passes").
4. **Scheme.** Scalar model of the new scheme (§0.7) with complex z_L. Exponential factor R(z) = P/E.
5. **Test problem.** Scalar: x_h ∈ [−100, 0], y_ac ∈ [0, 100], |z_N| ≤ 3, arg z_N ∈ [90°, 270°].
6. **Δt.** Folded into z.
7. **Comparison methods.** None (scalar). Characteristic-polynomial ρ matched the production scalar-roots function to 7e-15.
8. **How it was measured.** ρ by roots and by Schur–Cohn (agree everywhere); min Re μ.
9. **Results.**

   | z_N set | max ρ | fraction ρ > 1 | min |a| | min Re μ |
   |---|---|---|---|---|
   | same sign as y_ac, |z_N| ≤ 2 | 1.0000 | 0 | 1.000 | 0.500 |
   | opposite sign, |z_N| ≤ 2 | **2.099** | 0.18% | 0.319 | 0.105 |
   | opposite sign, |z_N| ≤ 3 | **6.18** | 0.27% | 0.096 | −0.40 |
   | negative real axis, |z_N| ≤ 3 | 0.999 | 0 | 1.000 | 0.95 |

   Opposite-sign instability (sound against a flow): at x_h = 0 the unstable band covers y_ac ∈ [0.05, 9.9] from |z_N| ≈ 0.05 y_ac; ρ at the Mach-0.3 Doppler point z_N = −0.3 i y_ac is 1.00134 at y = 1, 1.0378 at y = 2, 1.172 at y = 3. With heat x_h ≤ −2, nothing in |z_N| ≤ 3 is unstable. Extension: the WENO5 grid-scale dissipation left in N makes Re μ ≤ 0 from acoustic CFL 8.28 (min Re μ −0.30 at CFL 9, −59 at CFL 46). |R(iy)| ≤ 1 on (1e-6, 200].
10. **Verdict.** No: ρ > 1 for sound travelling against a flow with weak heat; and the inner solve turns indefinite past acoustic CFL 8.3.

Source: E9_sound_in_L/report/E9_partBC.md Part B; results/partBC/partB_*.json.

### 4.2 The acoustic operator and its factor solve (Part C1–C3, C5)

1. **Task name.** Derivation and solve of the acoustic factor (I − θΔt L) by scalar elimination.
2. **What it is.** Check L_ac symbolically and numerically, match its dispersion to WENO5's linear limit, and solve the factor by eliminating m and δρ to a scalar energy equation solved by Jacobi-CG.
3. **Goal.** An exact, cheap factor solve (pilot gate "C passes").
4. **Scheme.** Factor: m = r_m − θΔt(γ−1)DδE; S δE = r_E − θΔt D(h r_m) with S = I − θ²Δt²(γ−1)DhD − θΔt K_term; δρ = r_ρ − θΔtDm. K_term = symmetrised frozen-κ heat term.
5. **Test problem.** 1D: uniform (ρ = 1, p = 0.6, c = 1) and heater-like background (T = 1e-3 + 0.5 exp(−((x−0.5)/0.08)²), p = 6e-4, κ = 0.216T³, γ = 5/3), N = 64, 128, 256.
6. **Δt.** θ·CFL_ac = 1, 5, 20, 50.
7. **Comparison methods.** Direct 3N × 3N solve. The heat-only factor of the production preconditioner (cost).
8. **How it was measured.** Relative error vs direct solve; CG iterations at 1e-3; cost in L_κ units.
9. **Results.** Discrete spectrum = ±i c σ6(θ)/Δx to 1.9e-14. Dispersion: upwind-5 Im symbol = σ6 to 2.2e-16 (exact); nonlinear WENO5-Z leaves −12.8% (3 cells) and −3.1% (4 cells). All 60 factor configurations match the direct solve (worst 3.5e-13). The production (non-symmetrised) heat form makes S indefinite and CG fails. Cost of one factor (N = 256, heater with heat): 287–300 L_κ units against 75–114 for the production heat-only factor (2.6–4×).
10. **Verdict.** Pass: the operator and elimination are exact; the factor costs 2.6–4× the heat-only factor per solve.

Source: E9_sound_in_L/report/E9_partBC.md Part C1–C3, C5.

### 4.3 1D step prototype with sound in L (Part C4)

1. **Task name.** 1D marches of the new scheme with sound in L: sound wave at rest, sound wave in a Mach-0.3 flow, advected entropy spot.
2. **What it is.** A numpy mirror of the production step (algebra imported) with L = L_ac, M = five elimination solves, 20 steps per case.
3. **Goal.** Stable marches with flat inner iterations ("C passes").
4. **Scheme.** New scheme with L_tot = L_ac (κ = 0); A frozen at u_n with two FD products; M⁻¹ = five factor solves of (I − γΔtL_tot) with Jacobi-CG at 1e-3; predictor FGMRES(10) on (I − (2/3)ΔtL_tot); FGMRES(10), τ_in 1e-3, caps 10/100; S0 stop; production per-field norm.
5. **Test problem.** 1D prototype cases (§0.8), N = 64 (waves, 16 cells per wavelength) or 128 (spot).
6. **Δt.** y = 0.35 to 18 (acoustic CFL 0.89 to 46); spot at convective CFL 0.5, 1, 2.
7. **Comparison methods.** Linear prediction (the same scheme on the 3×3 Fourier symbols); |R(iy)|.
8. **How it was measured.** Amplitude ratio averaged over steps 6–20; inner iterations; capped steps.
9. **Results.**

   Spec configuration (WENO5-Z, amplitude 1e-4, production norm), wave at rest:

   | y | acoustic CFL | outcome | ratio | |R(iy)| | inner its/pass (max) | capped steps |
   |---|---|---|---|---|---|---|
   | 0.35 | 0.89 | 20 steps | 0.99994 | 1.00000 | 39 (100) | 15 |
   | 0.7 | 1.78 | 20 steps | 0.99983 | 0.99995 | 89 (100) | 20 |
   | 1.0 | 2.55 | 20 steps | 0.99945 | 0.99962 | 94 (100) | 20 |
   | 1.5 | 3.82 | non-finite at step 13 | — | 0.99698 | 67 (100) | 11 |
   | 2.0 | 5.09 | grew 1e4× in 5 steps | — | 0.98916 | 100 | 5 |

   Mach-0.3 counter-flow wave (linear weights): measured growth 1.00010 / 1.00113 / 1.00975 / 1.0347 / 1.2323 at y = 0.7 / 1 / 1.5 / 2 / 3.5, equal to the linear prediction to 4–5 digits.
   Entropy spot, WENO5-Z: non-finite at steps 19 / 10 / 7 at convective CFL 0.5 / 1 / 2; the S0 rule accepted iterates with ‖G‖/‖G0‖ up to 5.5 (10·floor defect). Linear weights: 20 steps at CFL 0.5 and 1.
   Diagnostics: the production norm scales momentum by the 1e-4 wave amplitude (cond 8.7e7 vs 13); the FD product through WENO5-Z is strongly non-linear near flat states.
   **Incident:** the first spot run reported "ok" for marches that had gone non-finite (driver checked only the state). Rerun; rows superseded (INCIDENTS 2026-10-06 [E9 B/C]).
10. **Verdict.** Fail. Unstable from y = 1.5 at rest; inner iterations not flat; spot non-finite. The GPU pilot gate was not met.

Source: E9_sound_in_L/report/E9_partBC.md C4; results/partBC/partC4*_results.json; INCIDENTS.

### 4.4 Fixing the opposite-sign instability, option 1: velocity in L (Part E)

1. **Task name.** Linearise the acoustic operator about the local velocity.
2. **What it is.** L = the Euler flux Jacobian including the velocity, so the Doppler shift moves into L.
3. **Goal.** Remove ρ > 1 for sound against a flow; measure the factor-solve cost.
4. **Scheme.** New scheme with L_tot = L_euler (+ heat); factor solved by block FGMRES on the 3-field system, preconditioned by the at-rest elimination.
5. **Test problem.** Scalar model; 1D Mach-0.3 waves and entropy spot; factor tests at Mach 0.05/0.3/0.9, uniform and heater background, N = 256.
6. **Δt.** θ·CFL_ac = 1–50; y = 0.35–18.
7. **Comparison methods.** The at-rest factor (cost); linear prediction.
8. **How it was measured.** max ρ, min Re μ; iterations and L_κ units per factor.
9. **Results.** max ρ = 1 + 4e-16 with only WENO dissipation in N (1.0009 / 1.028 / 1.27 for a remainder |δ| = 0.1 / 0.3 / 1). Dissipation limit 8.3/(1 + Ma) acoustic CFL (6.4 at Mach 0.3). 1D counter-flow wave at y = 2 now decays at 0.99762 (before 1.0347). Factor cost: 2–5× the at-rest factor at low Mach; about 20× at Mach 0.3, θ·CFL 5; about 60× at θ·CFL 20; no convergence at Mach 0.9 for θ·CFL ≥ 5. With WENO5-Z flux the 1D marches still fail beyond y ≈ 1.
10. **Verdict.** Removes the instability but the factor is expensive and fails at high Mach. Kept as the high-Mach route only.

Source: E9_sound_in_L/report/E9_partE.md Option 1.

### 4.5 Fixing the opposite-sign instability, option 2: re-derived weights (Part E)

1. **Task name.** Re-derive the four weight numerators with the acoustic operator kept at rest.
2. **What it is.** A global search over degree-4/5 numerator sets satisfying the joint fourth-order conditions, W_d < 0, no growing-mode pole, and ρ ≤ 1 on a target.
3. **Goal.** ρ ≤ 1 on the whole Doppler line (full target), or within |z_N| ≤ 2 (relaxed target, the convective cap).
4. **Scheme.** New scheme with new numerators (same γ, E, P, R): n_{n+1} = [29/48, −0.6463455772362057, 0.22588703886139386, −0.03437356171091513, −0.0018665435592430675]; n_n = [5/12, −0.2540904817411566, 0.02549456333303476, 0.016546060641989827, −0.00521226191410728]; n_{n−1} = [−1/48, 0.010166853295100678, −0.006710152661538307, −0.0006220496209148361, 0.0017463346299188887]; n_d = [−1/8, 0.12804449435684223, −0.03607236628296522, 0.00978902653112931, 4.6636574992808824e-05].
5. **Test problem.** Scalar box; 1D waves (linear weights + floored norm).
6. **Δt.** y = 1–10.
7. **Comparison methods.** Option B.
8. **How it was measured.** Dense ρ checks (40 × 2000 × 40 × 73 points); 1D amplitude ratios.
9. **Results.** Full target: no admissible set found (a pole of the amplification factor on the Doppler line; option B has one at y = 5.37, Ma = 0.656). Relaxed set: max ρ = 1 − 1.4e-14 on |z_N| ≤ 2 (option B 2.106); min Re μ 0.29 (0.105); dissipation limit acoustic CFL 15.6 (8.3); residual orders [4, 3, 2, 1] (no spare order); local error 0.96–2.1× option B. 1D Mach-0.3 counter-flow: 0.99912 at y = 1 and 0.9713 at y = 2 (option B 1.0011, 1.0347). **Incident:** the first search returned an inadmissible optimum (penalty weaker than the objective); redone with a hard barrier (INCIDENTS 2026-10-06 [E9 E-b]).
10. **Verdict.** The relaxed set is the sound-in-L candidate (free per step). Not run on the GPU (the user's sequence puts sound in L last). Neither option fixes the at-rest WENO5-Z blocker.

Source: E9_sound_in_L/report/E9_partE.md Option 2; results/partE/partE_b4_4_0.json; LOG "Sound-in-L fix study"; INCIDENTS.

---

## Part 5. The sound cap measured on the GPU (2026-10-06 evening)

Common: new scheme, production settings (§0.2), FD slope. Sound waves = seeded sound wave 64³ (§0.8), h_RK3 = 1.4316e-2 (acoustic CFL 0.8999); y = M·y₁ with y₁ = 0.35337 (16 cells), 0.70541 (8 cells), 1.26540 (4 cells). Reference: accumulated RK3 at h_RK3. Jobs: chain 25088263 (+25088314), earlier-scheme arm 25091819, floored-norm arm 25091872.

### 5.1 The cap on seeded sound waves (A1), new scheme, 20 steps

1. **Task name.** Where the new scheme's solver caps on seeded sound waves of 16, 8 and 4 cells per wavelength.
2. **What it is.** A grid of y per wavelength; a cell fails when any pass exceeds 50 inner iterations, a cap is hit, or the march goes non-finite.
3. **Goal.** Measure the solver cap in Δt.
4. **Scheme.** New scheme, production settings, S0.
5. **Test problem.** Seeded sound waves (§0.8).
6. **Δt.** y = 0.05 to 5 (Δt = (y/y₁) × 1.4316e-2); 20 steps.
7. **Comparison methods.** RK3 at h_RK3 (amplitude ratio).
8. **How it was measured.** Amplitude ratio of the density Fourier coefficient; inner iterations; caps.
9. **Results.**

   | cells/λ | cap (last pass → first fail) | acoustic CFL at cap | first y with > 50 inner its | first non-finite y |
   |---|---|---|---|---|
   | 16 | 0.2 → 0.3 | 0.51 → 0.76 | 0.3 (one step); 15 of 20 steps at 0.5 | 2 (CFL 5.1) |
   | 8 | 0.5 → 1 | 0.64 → 1.28 | 1 | 3.5 (CFL 4.5) |
   | 4 | 0.1 → 0.2 | 0.07 → 0.14 | 1.5 (CFL 1.07) | 2.5 (CFL 1.78) |

   Surviving capped marches stay damped: 16 cells y = 1.5 ratio 0.995 (RK3 0.998); 8 cells y = 3 ratio 0.887 (RK3 0.960).
10. **Verdict.** The cap sits at acoustic CFL ≈ 0.8–1.3 (Δt ≈ 0.85–1.4 h_RK3) for every wavelength: it is set by the grid's fastest diagonal sound mode, not the seeded wave. The 4-cell failures at y = 0.2–1 are outer stalls (contraction ≈ 0.56 per pass, 10-pass cap).

Source: E9_sound_in_L/report/E9_partA.md A1; results/partA/tables.md.

### 5.2 Taylor–Green 64³ at 2–6 times the RK3 step (A2), 10 steps

1. **Task name.** Taylor–Green 64³ at 2, 3, 4 and 6 times the RK3 step.
2. **What it is.** Push Taylor–Green beyond E8's M = 3.
3. **Goal.** Find whether Taylor–Green caps like the waves.
4. **Scheme.** New scheme, production settings, S0.
5. **Test problem.** Taylor–Green 64³.
6. **Δt.** 8.16e-4, 1.224e-3, 1.632e-3, 2.448e-3; 10 steps.
7. **Comparison methods.** RK3 at h_RK3, accumulated.
8. **How it was measured.** Error at step 10; passes; inner iterations; final ‖G‖/‖G0‖.
9. **Results.**

   | M | passes per step | max inner its | capped | largest final ‖G‖/‖G0‖ | error at step 10 |
   |---|---|---|---|---|---|
   | 2 | 3 | 5 | 0 | 2.3e-7 | 1.1e-9 |
   | 3 | 3–5 | 8 | 0 | 7.2e-7 | 3.9e-9 |
   | 4 | 4–6 | 10 | 0 | 8.2e-7 | 1.0e-8 |
   | 6 | 5–10 | 36 | 0 | 3.0e-5 (step 10 accepted by 10·floor after 10 passes) | 6.1e-8 |
10. **Verdict.** No cap up to M = 6, but the last step at M = 6 was accepted unconverged (3.0e-5 > 1e-6) through the 10·floor clause.

Source: E9_sound_in_L/report/E9_partA.md A2.

### 5.3 Acoustic extremes re-measured (A3)

1. **Task name.** 40-vector Arnoldi on h_RK3(J − L) at all states, with mode location.
2. **What it is.** Largest |Re| and largest |Im| Ritz values per state, and where the modes sit.
3. **Goal.** Explain why the cap follows Δt.
4. **Scheme.** None.
5. **Test problem.** All states incl. the three waves and the conduction bump.
6. **Δt.** h_RK3 of each state.
7. **Comparison methods.** E8 gate extremes (reproduced to 5e-10).
8. **How it was measured.** Ritz values and relative residuals.
9. **Results.** Largest |Im| (Re, Im), residual: Taylor–Green 64³ (−0.018, 0.078); Taylor–Green 128³ (−0.0085, 0.040); blast 64³ (−0.074, 0.247); blast 128³ (−0.032, 0.124); weak heater 128³ (−0.0013, 0.0046); strong heater 128³ (−0.00017, 0.00076); conduction bump (−0.94, 1.44); waves 16/8/4 cells (−0.64, 1.90), (−0.64, 1.87), (−0.66, 1.82); residuals 2–28% (read ±20%). Largest |Re| = a 2-cell checkerboard mode in every state.
10. **Verdict.** The waves' fastest mode is a diagonal sound mode at |Im| ≈ 1.9 per h_RK3, present in all wave states: 2√2/1.9 ≈ 1.5, matching the cap. (The report's sentence that h_RK3 is already acoustic for Taylor–Green and the heaters is wrong; see the §0.8 note.)

Source: E9_sound_in_L/report/E9_partA.md A3.

### 5.4 Earlier scheme against the new scheme on seeded waves (O arm)

1. **Task name.** Earlier scheme (slope at predictor, fair version) against the new scheme on 16-, 8- and 4-cell waves.
2. **What it is.** Both schemes on the same wave cells, 20 steps.
3. **Goal.** Show the earlier scheme's wave growth and the new scheme's damping.
4. **Scheme.** New scheme (production); earlier scheme τ_P = 1e-6, S0.
5. **Test problem.** Seeded sound waves.
6. **Δt.** y = 0.5–2.5 (16 and 8 cells), 0.5–2.5 (4 cells); 20 steps.
7. **Comparison methods.** Scalar ρ(iy) of each scheme.
8. **How it was measured.** Mean amplitude ratio over steps 3–20 [min, max], capped count.
9. **Results.**

   16 cells per wavelength:

   | y | earlier, measured | new, measured | earlier ρ(iy) | new ρ(iy) |
   |---|---|---|---|---|
   | 0.5 | 4.45 [0.982, 59.7], non-finite after 19 steps | 0.9999 [12 cap] | 1.0006 | 1.0000 |
   | 1 | 2.16, non-finite after 12 | 0.9994 [18 cap] | 1.0393 | 0.9995 |
   | 1.5 | 547, non-finite after 4 | 0.9950 [18 cap] | 1.3322 | 0.9953 |
   | 2 | 7.80, non-finite after 5 | 3.27, non-finite after 7 | 1.9200 | 0.9789 |
   | 2.5 | 3.46, non-finite after 5 | 3.61, non-finite after 6 | 2.7033 | 0.9445 |

   8 cells: earlier non-finite from y = 1.5; new 0.9973 / 0.9943 / 0.9880 / 0.9707 / 0.9361 at y = 0.5–2.5 (11–18 capped).
   4 cells: within 1% of each other to y = 1; at y = 2 both grow ≈ 1.4 per step (earlier 1.397, new 1.444 against new ρ 0.847).
10. **Verdict.** The earlier scheme grows as its scalar model predicts (1.0005 per step at y = 0.5 vs ρ = 1.0006) and goes non-finite. The new scheme follows its ρ on the 16-cell wave to y = 1.5, but most steps were capped (unconverged). The 4-cell "1.44" was a contradiction at this point; Part 8 (entry 8.4) resolved it as unconverged steps.

Source: E9_sound_in_L/report/E9_partA.md "The earlier scheme against the new one"; results/partA_O/tables_O.md.

### 5.5 Floored-momentum norm arm

1. **Task name.** The same wave cells with the momentum scale floored at ρ̄c̄.
2. **What it is.** The production norm scales momentum by its own max (≈ the 1e-4 amplitude at rest). This arm uses max(max|m|, ρ̄c̄ = 1.0178), in memory.
3. **Goal.** Is the norm scaling the driver of the cap?
4. **Scheme.** New and earlier schemes as 5.4, with the floored norm in the stop test, FGMRES scaling and logged ratios.
5. **Test problem.** Seeded sound waves.
6. **Δt.** As 5.4 plus y = 3, 4, 5.
7. **Comparison methods.** The production-norm arms.
8. **How it was measured.** As 5.4.
9. **Results.** Inner iterations and cap counts essentially unchanged. One cell changed: new scheme, 16 cells, y = 2: 0.9786 over all 20 steps (all capped) against non-finite at step 7 with the production norm (ρ = 0.9789). Earlier scheme, 16 cells y = 0.5: 11.8, 20 steps finite.
10. **Verdict.** The norm is not the driver of the cap.

Source: E9_sound_in_L/report/E9_partA.md "Floored-momentum norm arm"; results/partA_floor/tables_floor.md.

---

## Part 6. Reusing what the step already computes: the reuse matrix (2026-10-06 evening)

Common: base = new scheme (implicit slope), production settings, S0. Reuse items (each a variant of the base solver):
- item 1 = keep the Krylov space across passes (GCRO, up to 59 pairs at 128³);
- item 2 = linear residual between true residuals (G̃ = G − Aδ);
- item 3 = one FD product per vector (lagged slope Jacobian: the J_n(J_n v) product reused);
- item 4a = recycling k harmonic Ritz vectors (k = 5, 10, 20); item 4b = warm start from the last correction (shifted predictor);
- item 5 = pass-0 slope extrapolated from stored FD quotients;
- "one tight pass, S2 stop" = production step with stop S2 and τ_in = 1e-5.
Answer check (user ruling 2026-10-06, decides): ‖u_variant − u_baseline‖ ≤ 0.1 × the baseline's step-1 one-step error, lockstep from the same state. Cost = WALL t_f per step unless stated. Job 25090311 (+25090494).

### 6.1 Reuse items on the 8³ toy (laptop)

1. **Task name.** Reuse variants on the 8³ toy, 3 steps.
2. **What it is.** Every reuse variant on the CPU toy before the GPU.
3. **Goal.** Check the bookkeeping and the answer.
4. **Scheme.** Base and every variant listed above.
5. **Test problem.** 8³ toy.
6. **Δt.** 20 h and 2 h (h = 2e-4), 3 steps.
7. **Comparison methods.** The base step.
8. **How it was measured.** f per step; spec check |u − u_B|/|u_B| ≤ 10τ; consistent check |u − u_B|/|u_B − u^P| ≤ 10τ; error ratio.
9. **Results.** Gate checks pass (item-1 relation 9.6e-17; item-2 identity 2.4e-12). At Δt = 2h every item-2 variant passes the spec check but its error is 9–10× the base's (e.g. items 1+2: 12.0 f/step, error ratio 10.09); at 20h error ratios ≤ 1.03.
10. **Verdict.** The spec's answer check is too lenient (divides by |u|); item 2 stops just under the S0 target while the base overshoots it 1000×. This led to the error-relative check.

Source: E10_step_reuse/report/E10_report.md "Laptop toy results"; results/toy/.

### 6.2 Reuse gate: weak heater 128³ at 20×, one step

1. **Task name.** Reuse gate, weak heater 128³ at 20 times the RK3 step.
2. **What it is.** One step with the bookkeeping identities checked on the real code.
3. **Goal.** Pass before the matrix runs.
4. **Scheme.** Base and items 1, 1+2, 1+2+3, 5.
5. **Test problem.** Weak heater 128³.
6. **Δt.** 4.619e-4, one step.
7. **Comparison methods.** Fresh FD products; the base step.
8. **How it was measured.** Relations and identities against thresholds.
9. **Results.** Item-1 relation 9.7e-17 (pass, < 1e-12); item-1 answer 9.0e-14 (pass); item-2 identity 3.2e-11 vs round-off floor 2.5e-11 (pass, < 1e-10); item-5 extrapolation error 4.0e-3; z_L extreme −21.9; per-pass contraction base 1.7e-3, 1.7e-3, 2.3e-2. Additivity of the Krylov-vector products 1.8e-5 (vs 0.12–0.15 for white-noise directions on the blast in E8).
10. **Verdict.** PASS.

Source: E10_step_reuse/report/E10_report.md "Gate".

### 6.3 Reuse matrix: weak heater 128³ (20×, 30×), Taylor–Green 64³ (2×), blast 64³ (1×), 10 steps; and the best combination over 50 steps

1. **Task name.** Every reuse combination on four cells, and the best one on a 50-step weak-heater march.
2. **What it is.** Lockstep variants (each step starts from the base's state) measuring f, wall cost, passes and the answer difference.
3. **Goal.** Cut cost without changing the answer.
4. **Scheme.** Base and the variants listed in the tables.
5. **Test problem.** Weak heater 128³; Taylor–Green 64³; shocked blast 64³.
6. **Δt.** 4.619e-4 (20×), 6.929e-4 (30×), 8.160e-4 (Taylor–Green 2×), 4.334e-3 (blast 1×); 10 steps (50 for the best combination).
7. **Comparison methods.** The base (lockstep). RK3 = 60 / 90 / 6 / 3 t_f per step.
8. **How it was measured.** f per step (base / slope / product 1 / product 2 / refresh), WALL t_f per step, max answer ratio (deciding check).
9. **Results.** (selected rows; every row in the source tables)

   | cell | variant | f/step | WALL t_f/step | passes | max answer ratio |
   |---|---|---|---|---|---|
   | weak 20× | base | 43.6 | 70.8 | 3.0 | – |
   | weak 20× | 1 | 37.2 | 69.6 | 3.0 | 1.1e-5 pass |
   | weak 20× | 1+2 | 50.2 | 96.3 | 4.5 | 2.7e-5 pass |
   | weak 20× | 1+2+3+5 | 25.2 | 61.0 | 4.6 | 5.4e-4 pass |
   | weak 20× | 1+2+3+4b+5 | 26.7 | 64.0 | 5.2 | 3.1e-4 pass |
   | weak 20× | one tight pass, S2 | 52.8 | 86.6 | 2.0 | 4.4e-3 pass |
   | weak 30× | base | 54.6 | 90.9 | 3.1 | – |
   | weak 30× | 1+2+3+5 | 30.3 | 79.3 | 4.8 | 0.015 pass |
   | weak 30× | 1+2+3+4b+5 | 29.3 | 74.4 | 5.0 | 0.015 pass |
   | Taylor–Green 2× | base | 40.0 | 76.7 | 3.0 | – |
   | Taylor–Green 2× | 1 | 34.0 | 75.9 | 3.0 | 0.0029 pass |
   | Taylor–Green 2× | 1+2+3+5 | 25.2 | 81.7 | 4.7 | 0.065 pass |
   | blast 1× | base | 48.0 | 85.8 | 4.6 | – |
   | blast 1× | 1 | 38.0 | 78.9 | 4.6 | 4.5e-7 pass |
   | blast 1× | 1+2+3+5 | 35.8 | 113.7 | 7.7 | 3.1e-5 pass |
   | blast 1× | **1+2+4b** | 50.6 | 112.9 | 6.4 | **1.30 FAIL** (step 2) |
   | blast 1× | one tight pass, S2 | 32.8 | 62.1 | 2.2 | 0.029 pass |
   | weak 20×, 50 steps | base | 45.8 | 74.8 | 3.0 | – |
   | weak 20×, 50 steps | 1+2+3+5 | 24.9 | 60.4 | 4.7 | 8.2e-3 pass |

   - Weak 30× note: the base stopped step 8 on the 10·floor clause at ‖G‖/‖G0‖ = 7.6e-6 (above 1e-6, not flagged stalled); several variants differ from that looser answer by 0.015.
   - Item 6 (measure only): accepting on the cheap residual would decide differently on 3–47% of checks; not safe.
   - Best combination by lowest mean COUNTED cost under the deciding check: 1+2+3+5, 43.4 counted (weak 20×).
10. **Verdict.** Item 3 gives most of the f saving (−42% to −45% on the heaters), but wall time falls much less (−14% to −19%), because preconditioner CG, L and orthogonalisation cost 35–40 t_f per step. Best wall: 60.4 t_f per step over 50 steps against RK3's 60 (equal). One answer failure: warm start on the blast (1.30 one-step errors at step 2, where both points satisfied the stop rule ~3e-6 apart; cause unverified). The planned rerun job 25093103 was cancelled before it started (no entries).

Source: E10_step_reuse/report/E10_report.md "Verdict", "Variant × cell", "Rerun stage"; report/E10_tables.md.

---

## Part 7. Stability follow-ups on the GPU (2026-10-06 night)

### 7.1 Strong heater 128³ at 90 times the RK3 step, three stop rules

1. **Task name.** Strong heater at 90 times the RK3 step, 50 steps, with the tight stop, the error-estimate stop and the loose stop.
2. **What it is.** A large step on the most heat-stiff case, where the acoustic part is tiny.
3. **Goal.** Stability, accuracy and cost at a large M (user request).
4. **Scheme.** New scheme, production settings; stops S0, S2 and S1, all at τ_in = 1e-3.
5. **Test problem.** Strong heater 128³ (§0.8), same start as the 30× march (t = 1.1000020).
6. **Δt.** 90 × 2.8021e-6 = 2.5219e-4; 50 steps (end time t₀ + 51Δt = t₀ + 1.286e-2). max|z_N| ≈ 0.084, max|z_L| ≈ 99.
7. **Comparison methods.** Accumulated RK3 at h_RK3 (90 substeps per step); its own error at step 1 is 7.3e-13. RK3 cost 270 t_f per step.
8. **How it was measured.** Scheme-norm error; counted and wall cost per step; t_f = 43.17 ms.
9. **Results.**

   Tight stop S0 (recomputed from E10_step_reuse/results/orcd/e8/s90.json):

   | quantity | value |
   |---|---|
   | finite / converged / capped / stalled | 50 / 50 / 0 / 0; every step stopped by the 1e-6 clause, 3 passes |
   | max final ‖G‖/‖G0‖ | 1.7e-7 |
   | error step 1 / step 50 | 6.22e-9 / 7.27e-8 |
   | late error ratio (mean, steps 41–50) | 1.010 |
   | inner iterations per pass | mean 22.7, max 97 (step 1: 6, 19, 47) |
   | COUNTED cost per step (mean over 50) | 252.5 (n_f 159.6, n_L 566.7, n_Lκ 5138) |
   | WALL cost per step (mean over 50) | 293.0; steps 1–10: 275.0 |
   | WALL breakdown per step | chord products 204.4; preconditioner CG 67.9; residuals 11.2; predictor 0.9; rest of the inner solve (orthogonalisation) ≈ 8.5 |
   | RK3 | 270 |

   Loose stop S1 (2e-2): 28 t_f per step (0.10× RK3), error at step 50 6.3e-6 (87× S0's). Measure not stated in LOG; consistent with counted.
   Error-estimate stop S2: every step hit the 10-pass cap. Its threshold max(0.1·e_est2, floor_S2) sits below the residual floor (≈ 2e-8 relative), so it can never stop. **This is a stop-rule defect.** Proposed fix (floor term 10 × floor, as in S0) not applied; it would change a rule.
10. **Verdict.** Stable and converged at 90× with error growing about linearly. Cost: counted 252 vs RK3 270 (0.94×), wall 293 vs 270 (1.09×) — about RK3's cost. The high inner iteration count led to lever 6 (entry 9.6), which found the missing κ′ term in the preconditioner.

Source: E10_step_reuse/results/orcd/e8/s90.json; LOG "Strong heater 128³ at 90× reported", "Lever 6 checks resolved".

### 7.2 Earlier scheme, fair control (predictor tolerance 1e-6) on the four shared cells

1. **Task name.** Earlier scheme (slope at predictor) with the predictor solved to 1e-6, on the weak heater 128³ (20×, 30×) and Taylor–Green 64³ (1×, 2×).
2. **What it is.** The control of entry 2.12 repeated with τ_P = 1e-6 (the E7 setting), so the earlier scheme is not handicapped by a loose predictor.
3. **Goal.** A fair side-by-side with the new scheme.
4. **Scheme.** Earlier scheme (§0.3), τ_P = 1e-6, heat-only M, S0.
5. **Test problem.** Weak heater 128³; Taylor–Green 64³.
6. **Δt.** 4.619e-4, 6.929e-4; 4.080e-4, 8.160e-4. 50 steps each.
7. **Comparison methods.** New scheme on the same cells (2.9, 2.10); RK3 at h_RK3.
8. **How it was measured.** As 2.9.
9. **Results.** **Not available on the laptop.** The run is recorded as done ("ALREADY DONE (E8 results/fair_control)", E8b spec) but no result file or summary of it was found in any file read for this report.
10. **Verdict.** None can be given here. The coordinator should fetch E8 results/fair_control.

Source: E8_implicit_slope_first_march/code/e8_paths.py (fair_entries); E8b_order_diagnosis/spec/SPEC.md line 116.

### 7.3 Deciding runs, version 1: both schemes on Taylor–Green and the blast (job 25091778)

1. **Task name.** Five deciding runs: Taylor–Green 128³ at 20× and 30×, Taylor–Green 64³ at 10×, shocked blast 64³ at 5×, shocked blast 128³ at 10×, each with the new scheme and the earlier scheme.
2. **What it is.** Long marches at multiples where the earlier scheme's scalar window (0.17 on the advection axis) is exceeded but the new scheme's is not. The grid-scale energy E₄ of p and ρ is logged each step.
3. **Goal.** A stability verdict: does the earlier scheme blow up where the new one does not?
4. **Scheme.** New scheme (production, S0) and earlier scheme (fair version, τ_P = 1e-6, S0). Same caps 10/100.
5. **Test problem.** Taylor–Green 128³ and 64³; shocked blast 64³ and 128³.
6. **Δt.** Taylor–Green 128³: 20 × 1.02e-4 = 2.04e-3 and 30× = 3.06e-3, 200 steps; Taylor–Green 64³: 10 × 4.0802e-4 = 4.08e-3, 200 steps; blast 64³: 5 × 4.3337e-3 = 2.167e-2, 50 steps; blast 128³: 10 × 1.0115e-3 = 1.0115e-2, 50 steps.
7. **Comparison methods.** Accumulated RK3 at h_RK3 (E₄ of RK3 logged too). RK3 cost 3M = 60, 90, 30, 15, 30 t_f per step.
8. **How it was measured.** Finite steps; E₄ growth per step; scheme-norm error; stop clause and final ‖G‖/‖G0‖ per step; cost (LOG does not say counted or wall).
9. **Results.** (LOG summary; the per-step entries are on ORCD.)

   | cell | new scheme: finite steps | earlier: finite steps | what limits the solve |
   |---|---|---|---|
   | Taylor–Green 128³, 20× | 200/200 | 2 | inner FGMRES at its cap |
   | Taylor–Green 128³, 30× | 42 | 45 | inner FGMRES at its cap |
   | Taylor–Green 64³, 10× | 112 | 30 | inner FGMRES at its cap |
   | blast 64³, 5× | 29 | 28 | outer chord stalls |
   | blast 128³, 10× | 50/50 | 20 | outer chord stalls |

   - Taylor–Green 128³ 20×, new scheme: E₄ growth 1.0172 vs RK3's 1.0168 per step; late error ratio 1.007; error at step 200 = 2.2e-4. **But under-solved:** of steps 1–173, the 1e-6 clause stopped 1 step and the 10·floor clause 172, at ‖G‖/‖G0‖ ≈ 5e-3 (up to 2.5e-2); 415 of 584 passes hit 100 inner iterations. Excluded from the verdict.
   - Same cell, earlier scheme: blew up at step 3 with E₄(p) ×118 per step; its step 1 met the 1e-6 clause. Consistent with its advection window: M·max|Im z| ≈ 20 × 0.04 = 0.8 ≫ 0.17. Caveat: only 2 steps, one capped.
   - Taylor–Green 128³ 30×: both blow up; every step under-solved; the 10·floor clause accepted ‖G‖/‖G0‖ up to 3.0 (new) and 9.5 (earlier).
   - Taylor–Green 64³ 10×: the new scheme tracks RK3's E₄ while its solve converges; growth starts once the solve stops converging.
   - Blast 64³ 5×: inner solve 5–9 iterations, outer chord stalls (step 1: new 3e-2, earlier 8e-6 after 10 passes). Both end through negative ρ and T, no grid-scale growth.
   - Blast 128³ 10×: new scheme finite, flat error (late ratio 0.993), 39 of 50 steps at the pass cap; earlier scheme blows up at step 21.
   - Cost: new scheme 209–889 t_f per step against RK3's 15–90 (measure not stated in LOG). Neither scheme is cheaper than RK3 on any cell. Interim (Taylor–Green 128³ 20×): 750–1000 t_f per step against 60.
   - Consistency: M·max|z_N| = 1.03 (TG128 20×), 1.55 (30×), 1.07–1.78 (TG64 10×); RK3 E₄ identical across the two schemes' entries.
10. **Verdict.** NO clean stability verdict. Almost no step met the 1e-6 clause; the 10·floor defect accepted steps at ‖G‖/‖G0‖ up to 9.5. The cleanest evidence is the earlier scheme's blow-up at step 3 on Taylor–Green 128³ at 20× (2 steps only). Two solver blockers: Taylor–Green inner-cap stall; blast outer-chord stall. (Version 1 of this job, 25090763, was cancelled before it started.)

Source: LOG "23:30 EDT", "23:45 EDT", "Deciding runs reported"; MORNING_SUMMARY.md §1; E8_implicit_slope_first_march/code/e8_paths.py (decide_entries).

---

## Part 8. The at-rest blocker and the frozen-weight residual (laptop + GPU, 2026-10-06 night → 07)

1D entries use the 1D prototype (§0.8) with sound in L at rest, the relaxed weights of 4.5, κ = 0, 20 steps per cell, FD slope c = 1e-7.

### 8.1 Chord and norm variants against the WENO5-Z blocker (Part F)

1. **Task name.** Sixteen variant combinations on twelve 1D cells to remove the at-rest WENO5-Z blocker.
2. **What it is.** Four chord/norm variants (floored norm; frozen-weight products in A; larger FD step 1e-5, 1e-4; A from the linear-weight flux), alone and combined, then residual-side variants (weights frozen inside G).
3. **Goal.** Make the WENO5-Z marches pass inside the scalar limits.
4. **Scheme.** New scheme (1D mirror) with sound in L at rest, relaxed weights; S0; caps 10/100. Residual variants: G with WENO5-Z weights frozen at u_n; frozen at u^P; G linearised about u^P, f_G(u) = f(u^P) + J_fz(u^P)(u − u^P) (the "GPU form").
5. **Test problem.** 1D: wave at rest y = 0.35, 1, 2, 3.5, 7, 18; counter-flow Mach-0.3 wave y = 1, 2, 3.5; entropy spot at convective CFL 0.5, 1, 2.
6. **Δt.** As the y / CFL values (acoustic CFL = 2.55 y).
7. **Comparison methods.** Linear prediction of the same scheme; RK3 with full WENO5-Z at acoustic CFL 0.4 (answer table).
8. **How it was measured.** Pass = 20 finite steps, no capped step, ratio within 2% of prediction. 240 s wall limit per cell.
9. **Results.**

   | variant | cells passed (of 12) |
   |---|---|
   | FD c = 1e-7 (production), 1e-5, 1e-4, each with or without floor | 0 |
   | frozen-weight product (lever-3a analogue) | 0 (1 with floor) |
   | linear-flux A | 2 (3 with floor) |
   | G with weights frozen at u_n | 7 |
   | **G with weights frozen at u_n + floored norm** | **8** (8 of the 9 in-limit cells) |
   | G frozen at u^P (± floor) | 6 / 7 |
   | G linearised about u^P (GPU form) (± floor) | 6 / 6 |

   - The FD product through WENO5-Z is non-additive by 0.15 at a 1e-4 wave (frozen product 1e-7).
   - The residual stalls at 3–4% of G0 after pass 1; the S0 rule accepted ‖G‖/‖G0‖ up to 7.4 (10·floor defect); grid-scale error grew 1e-6 → 0.59 in 4 steps, then NaN.
   - Freezing weights inside G changes the converged answer by 1.6e-5 to 2.2e-4 of the perturbation = 2–15% of the scheme's own error vs RK3.
   - Moving-gas limit: counter-flow y = 3.5 (acoustic CFL 8.9) fails; the preconditioned operator has 18 eigenvalues with Re < 0 at y = 2, 40 at y = 3.5.
   - **Incident:** the agent deleted its own smoke output results/partF/run_frozen.json before the full run (regenerated by it; INCIDENTS 2026-10-06 [E9 F]).
10. **Verdict.** No chord-side change fixes the blocker; it is in G (WENO5-Z non-smooth near flat states). Freezing the weights inside G works, at a 2–15% answer change. Sound-in-L at rest reaches acoustic CFL ≥ 8.9, but only ≈ 5 in a Mach-0.3 flow.

Source: E9_sound_in_L/report/E9_partF.md; results/partF/tables.md; LOG "At-rest blocker study"; INCIDENTS.

### 8.2 GPU pilot code tested on a laptop toy (not submitted)

1. **Task name.** Sound-in-L GPU pilot code, laptop toy test.
2. **What it is.** A subclass Step9 of the production step with L_tot = exact heat + L_ac, elimination preconditioner, relaxed weights, linearised frozen-weight residual ("Glin") and floored norm, run on a 16³ CPU-JAX toy.
3. **Goal.** Plumbing and mechanism test before any GPU run.
4. **Scheme.** Step9 as described; production Step8 for control.
5. **Test problem.** 16³ Euler WENO5-Z toy (Lax–Friedrichs splitting, ε = 1e-30) plus the production heat term.
6. **Δt.** Sound wave at y = 1, 2, 3.5; driver at M = 20 (acoustic CFL 6) and 60 (CFL 18).
7. **Comparison methods.** Production step; |R(iy)|.
8. **How it was measured.** Pass/fail, inner iterations, step-1 error.
9. **Results.** L_ac vs numpy 7e-17; elimination vs dense 2.1e-14. y = 2: production NaN; Glin pass, 15–16 iterations, ratio 0.98877 vs |R(2i)| 0.98916. y = 3.5: all fail. Driver M = 20: control caps every pass, step-1 error 2.8e-3; pilot 2 passes, 0 capped, error 4.0e-6. M = 60: capped, checkerboard growth flagged.
10. **Verdict.** Code works on the toy. **Not submitted** (the user's sequence puts sound in L last).

Source: E9_sound_in_L/report/E9_partF.md §6; results/partD_pilot/.

### 8.3 Is the new scheme's wave room real? Diagnostic caps (Part A2, job 25106388)

1. **Task name.** Seeded waves with raised solver caps, ratios over converged steps only.
2. **What it is.** The Part A wave cells rerun with 50 passes, 300 inner iterations, FGMRES(30); ratios from steps that met the stop; prediction from the seeded mode's actual complex eigenvalue; projection of the growth onto modes.
3. **Goal.** Decide whether the new scheme's wave damping is real, and resolve the 4-cell "1.44" contradiction.
4. **Scheme.** New scheme, production except caps 50 / 300 and FGMRES(30) (diagnostic only); S0 tolerances unchanged.
5. **Test problem.** Seeded sound waves, 4, 8, 16 cells per wavelength.
6. **Δt.** Δt = M h_RK3 (h_RK3 = 1.4316e-2): 4 cells M = 0.395–1.581 (y 0.5–2); 16 cells M = 1.415–5.660 (y 0.5–2); 8 cells M = 1.418–4.253 (y 1–3). 20 steps.
7. **Comparison methods.** Scalar ρ at z = M·z₁ (z₁ = Ritz value nearest the seeded mode: −0.156 + 1.265i (4 cells), −0.0039 + 0.705i (8), −0.00006 + 0.353i (16)); RK3 per-step ratio.
8. **How it was measured.** Mean ratio over steps meeting the S0 1e-6 stop.
9. **Results.**

   | cells/λ | y | production caps (steps) | diagnostic caps (steps) | ρ at M·z₁ |
   |---|---|---|---|---|
   | 4 | 0.5 | 0.9323 (15) | 0.9329 (17) | 0.9404 |
   | 4 | 1 | 0.8484 (4) | 0.8554 (12) | 0.8861 |
   | 4 | 1.5 | 0.8575 (2) | 0.8425 (5) | 0.8412 |
   | 4 | 2 | none (0) | **0.8059 (2)** | **0.8051** |
   | 16 | 0.5 / 1 / 1.5 | 0.9999 / 0.9994 / 0.9950 | same | 0.9999 / 0.9994 / 0.9950 |
   | 16 | 2 | none (0; non-finite at step 7) | 0.9787 (6), 20 steps finite | 0.9787 |
   | 8 | 1 / 2 / 3 | 0.9943 (9) / 0.9712 (2) / none | 0.9943 (11) / 0.9707 (5) / 0.8847 (1) | 0.9941 / 0.9702 / 0.8862 |

   4-cell wave at y = 2 under production caps: 0 of 20 steps converged; 15 had final ‖G‖/‖G0‖ = 0.07–1.6. Stalled steps inject non-seeded 1D x-modes (e.g. (32,0,0)) that outgrow the seeded mode by 1.4–12× from step 6. Most failures are stalls (10·floor), not pass exhaustion.
   Cap check: majority onset (> 50 inner iterations on ≥ half the steps) at M ≈ 1.42 (16 and 8 cells), 2.77 (4 cells), against 1.49–1.51 predicted from the diagonal mode as pure imaginary (2.1–2.3 with its real part). Isolated failures from M = 0.85.
10. **Verdict.** The wave room is real on converged steps: ratios match ρ at the complex z to 0.1–0.5% (3.5% on one cell). The 4-cell "1.44" was solver pollution from unconverged steps (converged steps decay at 0.806 vs ρ 0.805): contradiction resolved. Caveat: only 1–17 converged steps per cell.

Source: E9_sound_in_L/report/E9_partA2.md §1–4; results/partA_diag/tables_diag.md; LOG "Part A2 notes", "Morning results".

### 8.4 Are the deciding-run cells beyond the 2√2 limit? (Part A2.5)

1. **Task name.** Arnoldi from random and checkerboard start vectors on the deciding-run states.
2. **What it is.** Two 40-vector Arnoldi runs on h_RK3(J − L) per state, plus the directly computed acoustic CFL of h_RK3.
3. **Goal.** Find whether the deciding runs sit past the inner-operator limit y = 2√2.
4. **Scheme.** None.
5. **Test problem.** Taylor–Green 128³, blast 64³, blast 128³.
6. **Δt.** h_RK3, scaled to the deciding multiples.
7. **Comparison methods.** Prediction from scaling the wave states' |Im| by the diagonal acoustic CFL.
8. **How it was measured.** Largest |Im| Ritz value; y_max = M·max|Im|.
9. **Results.**

   | state | largest |Im| | acoustic CFL of h_RK3 per direction | y_max | beyond 2.83? |
   |---|---|---|---|---|
   | Taylor–Green 128³ | 0.0401 | 0.018, 0.016, 0.017 | M = 20: 0.80; M = 30: 1.20 | no |
   | blast 64³ | 0.247 | 0.111 | M = 5: 1.24; M = 10: 2.47 | no (87%) |
   | blast 128³ | 0.124 | 0.054 | M = 5: 0.62; M = 10: 1.24 | no |

   Predicted vs measured |Im|: 0.032 vs 0.040, 0.22 vs 0.247, 0.11 vs 0.124 (cohere within 10–25%).
10. **Verdict.** No deciding cell is beyond 2√2. The Taylor–Green inner-cap stall is not acoustic.

Source: E9_sound_in_L/report/E9_partA2.md A2.5.

### 8.5 Predictor dependence of the frozen-weight residuals (Part G)

1. **Task name.** One step from three predictors with three residual forms, tight solves (1D).
2. **What it is.** Measure how much the answer moves when only the predictor changes.
3. **Goal.** Check the frozen forms keep the answer predictor-free.
4. **Scheme.** New scheme (1D, relaxed weights, sound in L at rest, floored norm) with G = full production WENO5-Z, frozen at u_n, or linearised about u^P. Tight solve: τ_in 1e-9, stop ‖G‖ ≤ 1e-8‖G0‖, floor clause disabled, 15 passes. Predictors: τ_P 1e-3, τ_P 1e-6, u^P = u_n.
5. **Test problem.** 1D: rest wave y = 1, 2; counter-flow y = 1, 2; entropy spot convective CFL 1.
6. **Δt.** As those y / CFL values; one step.
7. **Comparison methods.** Fine RK3 from the same u_n (one-step error).
8. **How it was measured.** Largest pairwise answer difference ÷ one-step error.
9. **Results.**

   | cell | one-step error | frozen at u_n | linearised about u^P | full production |
   |---|---|---|---|---|
   | rest y = 1 | 4.7e-4 | 1.0e-6 | 0.170 | 3.7e-6 |
   | rest y = 2 | 1.1e-2 | 8.0e-8 | 9.8e-3 | 1.6e-2 (not converged, 1.5e-2) |
   | counter-flow y = 1 | 4.0e-3 | 4.7e-7 | 2.3e-2 | 1.7e-7 |
   | counter-flow y = 2 | 3.3e-2 | 2.0e-8 | 3.9e-3 | 1.73 (not converged, 5.7e2) |
   | spot CFL 1 | 6.3e-3 | 9.0e-8 | 2.5e-2 | 3.2e-3 (not converged, 9.8e-3) |

   1e-11 was unreachable: every form stalls at 1e-8 to 2e-7 (FD-slope round-off floor); v1 outputs kept.
10. **Verdict.** Frozen at u_n is predictor-free; linearised about u^P leaks 0.4–17%. The full residual does not converge in 3 of 5 cells.

Source: E9_sound_in_L/report/E9_partG.md §1; LOG "Part G (laptop) reported".

### 8.6 Order of the frozen-weight residuals on smooth 1D problems (Part G, incl. addendum)

1. **Task name.** Global and one-step order of the three residual forms on a smooth sound wave and the entropy spot.
2. **What it is.** M = 1, 2, 4, 8 to a fixed end time, tight solves.
3. **Goal.** Check the frozen forms keep fourth order.
4. **Scheme.** As 8.5.
5. **Test problem.** Wave: amplitude 1e-2, two wavelengths on 64 cells. Spot: amplitude 0.2, Mach 0.3, 128 cells.
6. **Δt.** Wave: M × h at acoustic CFL 0.5; spot: M × h at convective CFL 0.125; M = 1, 2, 4, 8; end time T = 64h.
7. **Comparison methods.** RK3 at CFL 0.1 with full WENO5-Z (own error 1.75e-6 wave, 1.3e-8 spot).
8. **How it was measured.** Error relative to the reference's perturbation.
9. **Results.**

   | problem | residual | global error M = 1 / 2 / 4 / 8 | global slopes |
   |---|---|---|---|
   | wave | full | 2.72e-6 / 8.79e-6 / 1.60e-4 / 2.83e-3 | 1.69 / 4.19 / 4.14 |
   | wave | frozen at u_n | 2.42e-6 / 9.04e-6 / 1.59e-4 / 2.83e-3 | 1.90 / 4.14 / 4.15 |
   | wave | linearised about u^P | 2.86e-6 / 1.25e-5 / 2.07e-4 / 3.17e-3 | 2.13 / 4.05 / 3.94 |
   | spot | full | 4.26e-7 / 6.72e-6 / 1.05e-4 / non-finite at step 2 (stalled 4.8e-3) | 3.98 / 3.97 / – |
   | spot | frozen at u_n | 1.27e-6 / 6.77e-6 / 1.05e-4 / 1.54e-3 | 2.41 / 3.95 / 3.88 |
   | spot | linearised about u^P | 5.87e-7 / 6.85e-6 / 1.05e-4 / 1.54e-3 | 3.55 / 3.94 / 3.88 |

   Wave M = 1 errors sit at the reference's own error (slopes M = 1→2 unreliable). Spot M = 8 consistency: 1.54e-3/1.05e-4 = 14.7, slope 3.9.
10. **Verdict.** Both frozen forms are fourth order for M ≥ 2 (within 2–3% of the full residual). At M = 1 on the spot the frozen-at-u_n weight lag shows (3× the full residual, slope 2.4): a global O(Δt·∂ω/∂t) term, i.e. first order as Δt → 0 on a fixed grid. For the user's ruling. The full residual cannot do M = 8 at all.

Source: E9_sound_in_L/report/E9_partG.md §2; LOG "Part G addendum".

### 8.7 Frozen-at-u_n primal flux for the GPU: laptop checks (Part G)

1. **Task name.** Wrapper that freezes WENO5-Z weights at u_n inside a real JAX-Fluids residual, laptop checks.
2. **What it is.** In-memory patch of one WENO5Z instance's reconstruct_xi: capture mode records the weights; use mode applies stored weights. A separate residual instance.
3. **Goal.** A faithful, linear, recompile-free frozen primal for the GPU ("Gwn").
4. **Scheme.** Step9 with resid = 'Gwn': weights captured once per step at u_n; G uses fwn(·, W_n); chord products the frozen JVP at u_n.
5. **Test problem.** Standalone JAX-Fluids WENO5Z (laptop copy); 1D-equivalent toy (64×2×2).
6. **Δt.** Rest wave y = 1, 2, 3.5; counter-flow y = 2; 5-step marches.
7. **Comparison methods.** Original method; the 1D frozen-at-u_n step.
8. **How it was measured.** Max differences; pass/fail.
9. **Results.** Capture vs original 6.7e-16; use-mode linearity 1.9e-16; JIT cache 1 / 1. Pilot Gwn vs 1D step: 5.4e-10 / 1.2e-9 of the step change. 5-step marches: rest y = 3.5 full NaN at step 3, Glin capped every pass, Gwn passes (3–4 passes, ≈ 50 iterations). Flag: through the pilot, Gwn needs 10 passes at rest y = 2 vs 3 in 1D.
10. **Verdict.** Prototype verified on the laptop copy of JAX-Fluids only (this later failed on ORCD, entry 8.8). Not submitted at this point.

Source: E9_sound_in_L/report/E9_partG.md §3.

### 8.8 Frozen-weight residual on Taylor–Green 128³ at 20× (Part H, first job 25112506) and its laptop smoke

1. **Task name.** GPU diagnostic: production G against frozen-at-u_n G on Taylor–Green 128³ at 20 times the RK3 step.
2. **What it is.** Lockstep: the production arm marches the deciding-run trajectory; the Gwn arm starts each step from its history. Changes G only (one change at a time).
3. **Goal.** Separate "A is the problem" (lever 3T) from "G is the problem".
4. **Scheme.** New scheme, production settings (heat-only M, S0, caps 10/100, production norm); arm (b) G with weights frozen at u_n and chord product = its JVP at u_n.
5. **Test problem.** Taylor–Green 128³ (and blast 64³ at 5× if ≥ 8 of 10 Gwn steps meet the 1e-6 clause).
6. **Δt.** 20 × 1.02e-4 = 2.04e-3; 10 steps (blast 2.167e-2, 5 steps).
7. **Comparison methods.** RK3 at Δt/⌈M⌉ from the same u_n (one-step error).
8. **How it was measured.** Stop clause, final ‖G‖/‖G0‖, cost, one-step error.
9. **Results.** **The job produced no data.** It ran 35 s (exit 0) and recorded status=error at its first call: AttributeError 'WENO5Z' object has no attribute 'weno5z'. The lane's JAX-Fluids on ORCD is a different version from the laptop copy used in Part G's unit test (INCIDENTS 2026-10-07 [E9 H] GPU job failed). Blast entry: not_run:condition. **Deploy incident:** e9_h.py had CRLF line endings from an in-place Python edit; the deploy guard caught it and it was converted (INCIDENTS 2026-10-07 [E9 H] CRLF).
   Laptop smoke of the same code (1D-equivalent toy, M = 20, 2 steps): production step 1 accepted by 10·floor at 2.8e-4, step 2 at 1.0e-2; Gwn met the 1e-6 clause in 3 passes both steps; a tight production solve was unreachable (stalled 2.6e-4 after 20 passes).
10. **Verdict.** No GPU result from this job. A portable v2 wrapper (only attributes s_, _dr, eps, _cr) was written and resubmitted as job 25166741 (entry 12.4).

Source: E9_sound_in_L/report/E9_partH.md; INCIDENTS; LOG "Part H submitted", "Morning results".

---

## Part 9. Cost levers (2026-10-06 night → 07)

Common (unless stated): lockstep, the reference arm marches; answer check as Part 6; cost WALL t_f per step. Per-case reuse: items 1+2+3+5 on the heaters, item 1 on Taylor–Green and the blast. FD slope.

### 9.1 Heat-preconditioner tolerance arms (block A, job 25095054)

1. **Task name.** Cheaper Jacobi-CG solves inside the heat preconditioner.
2. **What it is.** The five factor solves of M at τ_CG = 1e-3 (production), 1e-2, 1e-1, or fixed 1, 2, 3 iterations.
3. **Goal.** Lower cost per Krylov vector.
4. **Scheme.** New scheme with per-case reuse, τ_in 1e-3, preconditioner CG variant.
5. **Test problem.** Weak heater 128³ 20×; strong heater 128³ 20×; Taylor–Green 64³ 2×.
6. **Δt.** 4.619e-4; 5.604e-5; 8.160e-4. 10 steps.
7. **Comparison methods.** The production-CG arm (reference); RK3 60 / 60 / 6.
8. **How it was measured.** WALL t_f per step; vectors; per-vector breakdown (products / CG / orthogonalisation / L).
9. **Results.**

   | cell | arm | t_f/step | new vectors/step | per vector: products / CG / orth. / L | capped | max answer ratio |
   |---|---|---|---|---|---|---|
   | weak 20× | CG 1e-3 | 62.9 | 18.6 | 1.52 / 0.68 / 0.59 / 0.41 | 0 | ref |
   | weak 20× | CG 1e-2 | 95.7 | 29.2 | 1.52 / 0.53 / 0.84 / 0.38 | 0 | 3.2e-5 pass |
   | weak 20× | CG 1e-1 | 460.4 | 143.7 | – | 1 | 6.2e-4 pass |
   | weak 20× | 1 / 2 / 3 iterations | 2757 / 1089 / 227 | 1000 / 368 / 65 | – | 10 / 3 / 0 | 7.6 FAIL / 2.7 FAIL / 3.1e-5 pass |
   | strong 20× | CG 1e-3 | 30.2 | 8.4 | 1.54 / 0.70 / 0.33 / 0.50 | 0 | ref |
   | strong 20× | CG 1e-2 / 1e-1 | 48.7 / 254.2 | 15.4 / 76.9 | – | 0 / 1 | 0.027 pass / 0.12 FAIL |
   | strong 20× | 1 / 2 / 3 iterations | 2803 / 695 / 139 | – | – | 10 / 1 / 0 | 110 FAIL / 0.34 FAIL / 0.039 pass |
   | Taylor–Green 2× | CG 1e-3 | 73.8 | 13.0 | 2.58 / 1.49 / 0.65 / 0.54 | 0 | ref |
   | Taylor–Green 2× | others | 73.3–192.1 | 13–34 | – | 0 | ≤ 0.0066 pass |

   Consistency: CG its 8.3 per factor × 5 × 18.6 vectors ≈ 772 vs 775 reported; weak 20× 62.9 vs the matrix's 61.0.
10. **Verdict.** Keep τ_CG = 1e-3: a cheaper factor saves 0.3–0.5 t_f per vector but multiplies the vectors by 1.6–54×. (Later superseded by lever 6.)

Source: E10_step_reuse/report/E10_report.md Addendum A; LOG "Reuse study A+B reported".

### 9.2 Blast double-start check (block B, job 25095054)

1. **Task name.** One blast step from three different starts, tight and very tight stops.
2. **What it is.** Checks that the blast answer does not depend on the start (the warm-start failure of 6.3).
3. **Goal.** Is the answer pinned?
4. **Scheme.** New scheme, production; stops S0 and 1e-9 (50-pass cap); starts: heat-implicit predictor, explicit AB2, u_n.
5. **Test problem.** Shocked blast 64³.
6. **Δt.** 4.334e-3 (1×), one step.
7. **Comparison methods.** Pairwise; one-step error 2.27e-6.
8. **How it was measured.** Spread ÷ one-step error.
9. **Results.** S0: passes 4 each, spreads 4.45e-6 / 2.22e-4 / 2.24e-4 of the one-step error. 1e-9: spreads 3.67e-8 / 2.48e-7 / 2.51e-7 (AB2 start hit the 50-pass cap at 1.12e-9, 590 f). Limiter active in 0 cells.
10. **Verdict.** PINNED (largest spread 2.2e-4 of the error). The earlier 1.30 mismatch was specific to the warm start.

Source: E10_step_reuse/report/E10_report.md Addendum B.

### 9.3 Lever 1: inner tolerance τ_in (job 25095343)

1. **Task name.** Looser inner Krylov tolerance.
2. **What it is.** τ_in = 1e-3 (production), 3e-3, 1e-2, 3e-2.
3. **Goal.** Fewer vectors per pass without changing the answer.
4. **Scheme.** New scheme with per-case reuse, CG 1e-3, τ_in variant.
5. **Test problem.** Weak heater 128³ 20× (items 1+2+3+5); Taylor–Green 64³ 2× (item 1).
6. **Δt.** 4.619e-4; 8.160e-4. 10 steps.
7. **Comparison methods.** τ_in = 1e-3 arm; RK3 60 / 6.
8. **How it was measured.** WALL t_f per step; passes; max answer ratio.
9. **Results.**

   | cell | τ_in | t_f/step | passes | f/step | max answer ratio |
   |---|---|---|---|---|---|
   | weak 20× | 1e-3 | 60.5 | 4.6 | 25.0 | ref |
   | weak 20× | 3e-3 | 59.3 | 5.0 | 24.6 | 3.6e-5 pass |
   | weak 20× | 1e-2 | 57.5 | 6.1 | 24.1 | 1.1e-4 pass |
   | weak 20× | 3e-2 | 52.1 | 6.8 | 22.3 | 1.3e-4 pass |
   | Taylor–Green 2× | 1e-3 | 73.9 | 3.0 | 34.0 | ref |
   | Taylor–Green 2× | 3e-3 | 63.8 | 3.0 | 30.0 | 0.0056 pass |
   | Taylor–Green 2× | 1e-2 | 49.3 | 3.0 | 24.0 | 0.103 FAIL |
   | Taylor–Green 2× | 3e-2 | 58.9 | 4.0 | 28.8 | 0.082 pass |
10. **Verdict.** Chosen: τ_in = 3e-2 on the heaters (−14%), 3e-3 on Taylor–Green and the blast (blast untested). The Taylor–Green check is noisy at its edge (one-step error only 2.3e-10). Run-to-run noise ≈ 4% (60.5 vs block A's 62.9).

Source: E10_step_reuse/report/E10_report.md Lever 1; LOG "Lever 1 (τ_in) reported".

### 9.4 Lever 3, first attempt and rerun: cheaper chord products (jobs 25095344, 25113617) — FAILED

1. **Task name.** Frozen-WENO-weight chord products (3a) and single-precision chord products (3b).
2. **What it is.** Replace the two FD products per A·v by a frozen-weight JVP (exactly linear) or by a float32 product.
3. **Goal.** Cheaper and more linear chord products.
4. **Scheme.** New scheme with per-case reuse; chord product variant.
5. **Test problem.** Weak heater 128³ 20×; Taylor–Green 64³ 2×; blast 64³ 1×.
6. **Δt.** 4.619e-4; 8.160e-4; 4.334e-3. 10 steps planned.
7. **Comparison methods.** Production FD products.
8. **How it was measured.** As 9.3.
9. **Results.** **No data.** Job 25095344: error:TypeError on all three cells (int32/int64 index clash in JAX's gather) while setting up the products: the float32 arm traced the x64-built JAX-Fluids residual under x64-off, and both arms were built in one block, so 3a never ran either. Fix: the float32 arm optional. Rerun 25113617 failed the same way: the failed float32 trace had **poisoned the production residual object**, so every later double-precision f failed (second occurrence). Machine-check fix: the float32 product is not built; any future one must use its own instance (asserted). 3b deferred. (INCIDENTS 2026-10-07 [E10 Lever 3] and [E10 Lever 3, second occurrence].)
10. **Verdict.** Failed twice from a precision-switching bug, not a numerical result. 3a was resubmitted alone as job 25166674 (entry 12.1).

Source: E10_step_reuse/report/E10_report.md Lever 3; LOG "Lever 3 failed", "Reuse study, 11:30 EDT"; INCIDENTS.

### 9.5 Lever 3T, first attempt: FD-product linearity and the Taylor–Green stall (job 25106436) — FAILED

1. **Task name.** Linearity of FD products, and production vs frozen-weight chord on Taylor–Green 128³ at 20×.
2. **What it is.** Additivity tests of four operators, then 10 lockstep steps with the production chord and the frozen-weight chord (A only; G unchanged, so the converged answer is unchanged).
3. **Goal.** Is the FD product's non-linearity what stalls the Taylor–Green inner solve?
4. **Scheme.** New scheme, production (heat-only M, not 6c); chord products FD or frozen-weight JVP.
5. **Test problem.** Taylor–Green 128³ (blast 64³ at 5× if ≥ 8 of 10 frozen steps meet 1e-6).
6. **Δt.** 2.04e-3; 10 steps.
7. **Comparison methods.** Production arm.
8. **How it was measured.** Additivity; stop clause; cost.
9. **Results.** **No data**: the same float32 residual pollution as 9.4 (error:TypeError). The blast entry recorded not_run:condition automatically.
10. **Verdict.** Failed; resubmitted as job 25166676 (entry 12.2).

Source: E10_step_reuse/report/E10_report.md Lever 3T; INCIDENTS.

### 9.6 Lever 6: exact heat Jacobian in the preconditioner (job 25098241)

1. **Task name.** Preconditioner factors with the exact heat L, on the strong heater at 90× and the weak heater at 20× and 40×.
2. **What it is.** The production factors use L_κ (κ frozen, no κ′ term). Arms: 6a exact L solved by FGMRES to 1e-2; 6b to 1e-1; 6c one exact-L Richardson correction per factor after the L_κ CG solve.
3. **Goal.** Cut inner iterations, which were high at 90× though the wave part is tiny.
4. **Scheme.** New scheme, plain (no reuse), production settings except the preconditioner arm.
5. **Test problem.** Strong heater 128³; weak heater 128³.
6. **Δt.** 2.5219e-4 (90×), 4.619e-4 (20×), 9.239e-4 (40×); 10 steps.
7. **Comparison methods.** Production preconditioner arm (marches); RK3 270 / 60 / 120.
8. **How it was measured.** WALL t_f per step with breakdown; answer check.
9. **Results.**

   | case | arm | WALL t_f/step (change) | passes | inner its per pass mean / max | f/step | precond. t_f/step | chord products t_f/step | max answer ratio | RK3 |
   |---|---|---|---|---|---|---|---|---|---|
   | strong 90× | production | 342.0 | 3.0 | 26.1 / 69 | 182.4 | 82.1 | 236.9 | ref | 270 |
   | strong 90× | 6a | 71.1 (−79%) | 3.0 | 2.6 / 4 | 29.6 | 28.5 | 29.4 | 0.040 pass | 270 |
   | strong 90× | 6b | 425.5 (+24%) | 3.0 | 24.2 / 69 | 170.2 | 182.7 | 220.4 | 0.028 pass | 270 |
   | strong 90× | **6c** | **52.7 (−85%)** | 3.0 | 2.1 / 3 | 26.8 | 14.1 | 25.6 | 0.041 pass | 270 |
   | weak 20× | production | 71.9 | 3.0 | 4.9 / 7 | 43.8 | 10.3 | 48.0 | ref | 60 |
   | weak 20× | 6a / 6b | 74.7 / 92.6 | 3.0 | 3.4 / 4.9 | 34.8 / 43.6 | 25.6 / 31.2 | 36.1 / 47.8 | pass | 60 |
   | weak 20× | **6c** | **47.8 (−33%)** | 3.0 | 2.1 / 3 | 26.8 | 9.9 | 25.3 | 3.2e-5 pass | 60 |
   | weak 40× | production | 107.6 | 3.0 | 8.1 / 10 | 62.4 | 20.0 | 72.5 | ref | 120 |
   | weak 40× | 6a / 6b | 126.5 / 142.2 | 3.0 | 6.9 / 8.1 | 55.6 / 62.4 | 48.2 / 54.3 | 63.7 / 72.7 | pass | 120 |
   | weak 40× | **6c** | **56.2 (−48%)** | 3.0 | 2.7 / 3 | 30.0 | 13.9 | 29.4 | 3.2e-5 pass | 120 |

   Cost-measure reconciliation: the production arm at 90× costs 342 wall over these 10 steps, against E8's own march 275 wall over steps 1–10 (and 252 COUNTED / 293 WALL over 50 steps). Same trajectory (errors agree to 4 digits); the production FGMRES inner counts scatter run to run (step-1 last pass 47 vs 69). So the 6c saving to quote is **−81% on WALL (275 → 52.7) against RK3's 270**, not −85%. Weak 20× production equals E8's steps 1–10 exactly (71.9 wall). The repeated 3.2e-5 answer ratios are a rounding coincidence (3.2375e-5, 3.2401e-5, 3.2291e-5).
10. **Verdict.** 6c is the candidate: passes everywhere, inner iterations 26 → 2 per pass at 90×. The missing κ′ term was the cause. With 6c the new scheme costs 0.20× RK3 at 90× (WALL 52.7 vs 270) and 0.47× at 40× (56.2 vs 120): the first cost wins over RK3 at the same Δt. The comparison with RK3 + split implicit heat is still open.

Source: E10_step_reuse/report/E10_report.md Lever 6; LOG "Lever 6 reported", "Lever 6 checks resolved".

### 9.7 Lever 6 on Taylor–Green 128³ at 20× (job 25119647), 5 steps

1. **Task name.** Production preconditioner against 6c on the deciding-run start of Taylor–Green 128³ at 20×.
2. **What it is.** Checks whether part of the Taylor–Green inner-cap stall is the missing κ′ term (Taylor–Green h_RK3 is heat-limited).
3. **Goal.** Separate κ′ from WENO non-smoothness.
4. **Scheme.** New scheme, plain, production settings; preconditioner production or 6c.
5. **Test problem.** Taylor–Green 128³.
6. **Δt.** 2.04e-3; 5 steps.
7. **Comparison methods.** Production arm (marches); RK3 60.
8. **How it was measured.** Stop clause, inner iterations, ‖G‖/‖G0‖, WALL t_f, answer ratio.
9. **Results.**

   | step | arm | stop clause | inner its per pass | ‖G‖/‖G0‖ | WALL t_f/step | answer ratio |
   |---|---|---|---|---|---|---|
   | 1 | production | 10·floor | 16, 55, 63, 100, 100 | 1.41e-5 | 1289.7 | – |
   | 1 | 6c | 10·floor | 3, 7, 12, 12, 16, 12, 22 | 1.79e-5 | 475.0 | 1.01 |
   | 2 | production | 1e-6 | 16, 48, 69, 79, 100 | 5.31e-7 | 1207.9 | – |
   | 2 | 6c | 1e-6 | 3, 7, 7, 9, 28, 12 | 9.34e-7 | 374.3 | 0.048 |
   | 3 | production | 10·floor | 18, 48, 100, 100 | 2.71e-4 | 1032.8 | – |
   | 3 | 6c | 1e-6 | 4, 11, 19, 11, 9, 13, 9 | 6.31e-7 | 432.6 | 3.21 |
   | 4 | production | 10·floor | 16, 48, 38, 100, 100 | 1.45e-5 | 1174.5 | – |
   | 4 | 6c | 1e-6 | 4, 7, 6, 11, 11, 6, 9 | 3.90e-7 | 316.4 | 1.14 |
   | 5 | production | 10·floor | 16, 39, 66, 100, 100 | 1.51e-5 | 1245.0 | – |
   | 5 | 6c | 1e-6 | 4, 7, 12, 15, 12, 11 … (10 passes) | 8.11e-7 | 592.4 | 3.39 |

   Summary: production 1 of 5 steps by the 1e-6 clause, 9 inner-cap hits, 4.8 passes, 1190 WALL; 6c 4 of 5, 0 inner-cap hits, 7.4 passes, 438 WALL (−63%). Base step-1 inner iterations equal the deciding run's.
10. **Verdict.** A large part of the Taylor–Green stall is the missing κ′ term. Answer ratios > 1 appear only where production is unconverged (0.048 where both met 1e-6). Still 7× RK3's 60 on WALL.

Source: E10_step_reuse/report/E10_report.md "Lever 6 on Taylor–Green"; LOG "Reuse study, 11:30 EDT".

---

## Part 10. Overnight extra tracks (2026-10-07 early)

### 10.1 Order on Taylor–Green 128³ with κ₀/100, and on the weak heater with linear weights (Track S, job 25097017)

1. **Task name.** Order of accuracy on a smooth real problem: Taylor–Green 128³ with the conductivity divided by 100; weak heater 128³ (κ₀/100) with linear-weight reconstruction.
2. **What it is.** RK3 alone and the new scheme (FD and exact slopes) at M = 1, 2, 4, 8 to the same end time, plus one-step errors. The linear-weight arm uses an in-memory subclass of JAX-Fluids' WENO5Base with fixed weights 1/10, 6/10, 3/10 (upwind5.py is an empty file).
3. **Goal.** A real-code demonstration of fourth order (expected RK3 ≈ 3, new scheme ≈ 4).
4. **Scheme.** New scheme, production settings except stop T9 (1e-9, cap 50); slope FD (c = 1e-7) or exact (JVP). Linear-weight arm: exact slope, limiters left on.
5. **Test problem.** Taylor–Green 128³ with κ = 0.0005 T³; weak heater 128³ with κ = 0.00216 T³ and linear weights.
6. **Δt.** Taylor–Green: M = 1, 2, 4, 8 × 1.02e-4, end time t₀ + 64h; max|ΔtL| = 0.0116 … 0.0927. Weak heater: M × 2.31e-5, max|ΔtL| ≤ 0.10. One step from t₀ + 8h (Taylor–Green) and t₀ + 64h (heater).
7. **Comparison methods.** RK3 alone at Δt = M h. References: compensated RK3 at h/16 ("Kahan h/16") and Richardson (h/8 against h/4).
8. **How it was measured.** Scheme-norm errors; reference errors **re-estimated with the observed order p** (coordinator correction): Kahan h/16 error = |h/16 − h/8|/(2^p − 1).
9. **Results.**

   Taylor–Green 128³, κ₀/100, global error at t₀ + 64h against Richardson:

   | | M = 1 | M = 2 | M = 4 | M = 8 | slopes |
   |---|---|---|---|---|---|
   | RK3 alone | 9.80e-11 | 2.19e-10 | 6.61e-10 | 3.21e-9 | 1.16 / 1.59 / 2.28 |
   | new scheme, FD slope | 1.87e-10 | 7.80e-10 | 2.00e-9 | 5.27e-9 | 2.06 / 1.36 / 1.40 |
   | new scheme, exact slope | 1.86e-10 | 7.79e-10 | 1.99e-9 | 5.26e-9 | 2.06 / 1.36 / 1.40 |

   One step (against Richardson): RK3 6.45e-13 / 1.12e-11 / 6.40e-11 / 9.97e-10 (slopes 4.12 / 2.51 / 3.96); new FD 2.29e-12 / 1.46e-11 / 8.86e-11 / 6.41e-10 (2.67 / 2.60 / 2.85).
   Solves: mean passes 3.2–6.9; one exact-slope step at M = 2 hit the 50-pass cap at 1.1e-8.
   **Correction:** the fine reference marches converge at only p ≈ 1.5 (1.07–1.10 early). The original claim that the reference was "more than 100× below every scheme error" was wrong: the global margin is 111× against Kahan h/16 but 53× against Richardson; the M = 1 RK3 one-step error is only 6.6× above the Richardson error (unreliable, weakens the 4.12 slope).

   Weak heater, linear weights (against Richardson): RK3 6.75e-8 / 1.37e-7 / 2.96e-7 / 6.51e-7 (slopes 1.02 / 1.11 / 1.13); new scheme 1.45e-7 / 3.69e-7 / 7.46e-7 / 1.36e-6 (1.35 / 1.02 / 0.87). Reference error 2.9e-8 (Richardson), only 2.3× below the smallest RK3 error: **no number on this case is reliable**. The fine marches lose order between t₀ + 4h and t₀ + 8h (something switches on; a limiter is suspected, unverified).
10. **Verdict.** Taylor–Green is not smooth in time either: RK3 reaches only ≈ 1.2–2.3 and the new scheme ≈ 1.4–2.1, with the new scheme's error 2× RK3's at M = 1. The slope is not the limit (FD = exact to 3 digits). The linear-weight heater test is confounded. Follow-up S2b (entry 12.5). Provenance note: the E8 code on ORCD was changed by another agent after submission; the shas used are in the job log.

Source: E11_overnight_autonomy/report/E11_trackS.md (incl. Correction section); results/trackS/e11s_tables.md; LOG "Track S reported".

### 10.2 Largest Δt on heat-dominated cases (Track D, job 25096776)

1. **Task name.** How large a step the new scheme can take on the weak heater 128³, the strong heater 128³ and the hot conduction bump 64³.
2. **What it is.** 30-step marches at large M (time-capped at 1.5× a 200-step 20× march for the heaters).
3. **Goal.** Find where accuracy, positivity or the solver gives out; cost per unit time against RK3.
4. **Scheme.** New scheme, production settings, S0, FD slope.
5. **Test problem.** Weak heater 128³; strong heater 128³; hot conduction bump 64³.
6. **Δt.** Weak: M = 60, 100, 200, 400 × 2.31e-5 (1.386e-3 … 9.24e-3), cap 6000 h. Strong: M = 200, 500, 1000, 2000 × 2.80e-6 (5.60e-4 … 5.60e-3), cap 6000 h = 1.68e-2, so 30 / 12 / 6 / 3 steps. Bump: M = 200, 500, 1000, 3000 × 3.23e-8, 30 steps.
7. **Comparison methods.** Accumulated RK3 at the case's h_RK3 (own error at step 1: 4e-13 to 1e-10). RK3 cost 3M t_f per step.
8. **How it was measured.** "Converged" = every step finite and stopped by the 1e-6 clause. Costs WALL and COUNTED.
9. **Results.**

   Weak heater 128³:

   | M | steps | z_L | max|z_N| | stopped by 1e-6 / 10·floor / pass cap | inner cap | step-1 error | final error | cost WALL (COUNTED) | RK3 | WALL ÷ RK3 |
   |---|---|---|---|---|---|---|---|---|---|---|
   | 60 | 30/30 | −65.5 | 0.347 | 30 / 0 / 0 | no (max 42) | 4.8e-7 | 1.9e-6 | 272 (236) | 180 | 1.51 |
   | 100 | 30/30 | −109.1 | 0.578 | 0 / 30 / 0 | yes | 8.5e-5 | 1.4e-3 | 1153 (1022) | 300 | 3.84 |
   | 200 | 30/30 | −218.3 | 1.157 | 0 / 30 / 0 | yes | 2.2e-4 | 2.9e-3 | 825 (719) | 600 | 1.37 |
   | 400 | 11/15, non-finite at step 11 | −436.5 | 2.313 | 0 / 10 / 0 | yes | 1.9e-3 | 9.0e-3 (step 10) | 918 (812) | 1200 | 0.76 |

   Hot conduction bump 64³:

   | M | steps | z_L | 1e-6 / 10·floor / pass cap | step-1 error | final error | cost WALL (COUNTED) | RK3 | WALL ÷ RK3 |
   |---|---|---|---|---|---|---|---|---|
   | 200 | 30/30 | −453 | 28 / 1 / 1 | 5.4e-3 | 1.7e-4 | 92 (71) | 600 | 0.15 |
   | 500 | non-finite in step 1 | −1133 | – | 0.55 | – | – | 1500 | – |
   | 1000 | non-finite in step 1 | −2267 | – | 14.8 | – | – | 3000 | – |
   | 3000 | non-finite in step 1 | −6800 | – | 5.1e3 | – | – | 9000 | – |

   Strong heater 128³ (same end time 1.68e-2):

   | M | steps | z_L | 1e-6 / 10·floor / pass cap | step-1 error | final error | cost WALL (COUNTED) | RK3 | WALL ÷ RK3 (COUNTED ÷ RK3) |
   |---|---|---|---|---|---|---|---|---|
   | 200 | 30 | −219.8 | 5 / 24 / 1 | 1.0e-4 | 1.5e-3 | 1564 (1347) | 600 | 2.61 (2.25) |
   | 500 | 12 | −549.5 | 0 / 12 / 0 | 3.0e-5 | 1.9e-4 | 1542 (1349) | 1500 | 1.03 (0.90) |
   | 1000 | 6 | −1099 | 0 / 6 / 0 | 2.4e-4 | 5.2e-4 | 1466 (1298) | 3000 | 0.49 (0.43) |
   | 2000 | 3 | −2198 | 0 / 3 / 0 | 7.5e-4 | 1.6e-3 | 1602 (1408) | 6000 | 0.27 (0.24) |

   - Weak heater first failures: step 1 stopped on 10·floor at ‖G‖/‖G0‖ = 0.022 (100×), 0.27 (200×), 0.50 (400×). 60× → 100× one-step error grows 180× against (100/60)⁵ ≈ 13 for truncation: the solver, not the scheme.
   - Bump 500×+: the first chord pass sends p and T negative at the bump centre; then G(u¹) non-finite.
   - Strong heater: errors not monotone in M (set by how far each unconverged solve stopped).
10. **Verdict.** Largest converged M: weak heater 60 (1.51× RK3 WALL, 1.31× COUNTED); strong heater none of 200–2000 (best known 90× from entry 7.1); bump 200 with two unconverged start steps. Cheaper-than-RK3 cells all failed to converge, so they are not wins. The limit is the heat-only preconditioned solver (later traced to κ′, entry 12.6), and positivity on the bump.

Source: E11_overnight_autonomy/report/E11_trackD.md; results/trackD/trackD_tables.md, trackD_tables_full.md.

---

## Part 11. Blast chord refresh (2026-10-07 morning)

### 11.1 Chord matrix refreshed during the step, shocked blast 64³ at 5× (D2, job 25118675)

1. **Task name.** Refreshing the chord matrix A at the current iterate, shocked blast 64³ at 5 times the RK3 step.
2. **What it is.** Three lockstep arms: (a) A frozen at u_n (production, marches); (b) A refreshed at u^k on every pass; (c) A refreshed once, before pass 3. A refresh reuses f(u^k) from the residual, so it costs no extra f.
3. **Goal.** Is the frozen A what slows the blast's outer contraction (deciding runs)?
4. **Scheme.** New scheme, production settings (option B, exact-L predictor τ_P 1e-3, heat-only M, FGMRES(10), τ_in 1e-3, caps 10/100, S0); only the chord refresh differs.
5. **Test problem.** Shocked blast 64³.
6. **Δt.** 5 × 4.3337e-3 = 2.167e-2; 10 steps (end time t₀ + 11Δt).
7. **Comparison methods.** RK3 at h_RK3 over Δt from the same u_n (true one-step error). RK3 cost 15 t_f per step.
8. **How it was measured.** Stop clause, per-pass contraction ‖G_{k+1}‖/‖G_k‖, cost COUNTED and WALL.
9. **Results.**

   | step | arm | stopped by | passes | final ‖G‖/‖G0‖ | cost COUNTED / WALL | one-step error |
   |---|---|---|---|---|---|---|
   | 1 | a | pass cap | 10 | 2.97e-2 | 242.2 / 363.8 | 4.82e-4 |
   | 1 | b | 10·floor | 6 | 5.33e-4 | 156.3 / 234.6 | 4.93e-4 |
   | 1 | c | 10·floor | 7 | 5.36e-4 | 171.2 / 256.0 | 4.93e-4 |
   | 2 | a | 10·floor | 7 | 1.03e-1 | 173.7 / 261.8 | 6.80e-4 |
   | 2 | b | 10·floor | 6 | 2.24e-3 | 169.5 / 252.3 | 3.91e-4 |
   | 2 | c | 10·floor | 7 | 2.04e-3 | 181.9 / 268.3 | 3.92e-4 |
   | 3 | a | 10·floor | 7 | 1.17e-1 | 187.2 / 284.1 | 7.04e-4 |
   | 3 | b | 1e-6 | 8 | 6.78e-7 | 213.3 / 316.3 | 4.23e-4 |
   | 3 | c | pass cap | 10 | 2.22e-5 | 261.3 / 389.2 | 4.23e-4 |
   | 4 | a / b / c | cap / floor / floor | 10 / 6 / 9 | 3.76e-2 / 1.68e-4 / 1.76e-4 | 234.5 / 159.1 / 232.7 (COUNTED) | 3.57e-4 / 3.62e-4 / 3.62e-4 |
   | 5 | a / b / c | cap / 1e-6 / cap | 10 / 8 / 10 | 2.16e-2 / 2.88e-7 / 1.38e-6 | 226.4 / 197.2 / 234.9 | 3.73e-4 / 3.82e-4 / 3.82e-4 |
   | 6 | a / b / c | cap / floor / floor | 10 / 6 / 6 | 7.34e-3 / 1.08e-3 / 1.07e-3 | 213.5 / 138.0 / 138.0 | 4.06e-4 / 4.08e-4 / 4.08e-4 |
   | 7 | a / b / c | cap / floor / cap | 10 / 9 / 10 | 4.59e-2 / 5.92e-6 / 6.31e-6 | 202.7 / 198.7 / 240.6 | 2.55e-4 / 2.52e-4 / 2.52e-4 |
   | 8 | a / b / c | cap / floor / floor | 10 / 7 / 8 | 1.96e-2 / 9.57e-5 / 9.64e-5 | 189.8 / 147.7 / 162.4 | 3.41e-4 / 3.46e-4 / 3.46e-4 |
   | 9 | a / b / c | cap / cap / cap | 10 / 10 / 10 | 4.12e-2 / 1.29e-6 / 2.52e-5 | 192.1 / 208.4 / 200.1 | 3.26e-4 / 3.14e-4 / 3.14e-4 |
   | 10 | a / b / c | cap / 1e-6 / 1e-6 | 10 / 7 / 9 | 9.22e-3 / 9.79e-7 / 9.84e-7 | 187.0 / 153.0 / 196.1 | 3.16e-4 / 3.20e-4 / 3.21e-4 |

   Clause counts (1e-6 / 10·floor / pass cap): a 0 / 2 / 8; b 3 / 6 / 1; c 1 / 5 / 4. Mean COUNTED cost: a 204.9, b 174.1, c 201.9 (RK3 15). Inner iterations 5–11 per pass. Contraction: (a) 0.38–0.49 → 0.71–0.92; (b) 0.07–0.12 early, then jumps of 2.6–4.9× or stalls at 0.93–0.99 once ‖G‖/‖G0‖ ≈ 1e-4 to 2e-3. Arm (a) reproduces the deciding run's step-1 contraction to 3 digits.
10. **Verdict.** The frozen A slows the linear contraction; refreshing restores fast early contraction but still meets the 1e-6 clause on only 3 of 10 steps, because of a residual floor from non-smooth f (WENO/limiter switching). Under-solving adds 40–70% to the one-step error (2.5e-4 to 7e-4). All arms cost 12–14× RK3 COUNTED. The 128³ follow-on was not triggered.

Source: E8_implicit_slope_first_march/report/E8_D2.md; LOG "2026-10-07 — ORCD back".

---

## Part 12. Jobs launched on the morning of 2026-10-07

Results in this part come from `E11_overnight_autonomy/report/PENDING_RESULTS.md` (fetched 13:03 EDT by another agent), which also holds the full per-step tables (Appendix A1–A7). Five jobs had COMPLETED; two were still RUNNING and are reported as PARTIAL.

### 12.1 Lever 3a rerun: frozen-WENO-weight chord products (job 25166674, COMPLETED)

1. **Task name.** Frozen-WENO-weight chord products, weak heater 128³ at 20×, Taylor–Green 64³ at 2×, blast 64³ at 1×.
2. **What it is.** The chord products J_n v use a JVP with the WENO weights frozen at u_n (exactly linear), on a separate residual object. G unchanged. The float32 arm is not built (guard).
3. **Goal.** Cheaper, linear chord products without changing the answer.
4. **Scheme.** New scheme with per-case reuse (1+2+3+5 heater; 1 Taylor–Green, blast), CG 1e-3, τ_in 1e-3, S0; chord products FD (production, marches) or frozen-weight JVP (lockstep).
5. **Test problem.** Weak heater 128³; Taylor–Green 64³; shocked blast 64³.
6. **Δt.** 4.62e-4 (20 × 2.31e-5); 8.16e-4 (2 × 4.08e-4); 4.33e-3 (1×). 10 steps.
7. **Comparison methods.** Production arm; one-step errors against RK3 at Δt/⌈M⌉ (2.15e-8, 2.33e-10, 2.27e-6). RK3 60 / 6 / 3.
8. **How it was measured.** WALL t_f per step (the counted model has no term for the frozen JVP); answer ratio.
9. **Results.**

   | cell | arm | passes/step | n_f/step | WALL t_f/step | capped | max answer ratio |
   |---|---|---|---|---|---|---|
   | weak 20× | production | 4.6 | 25.1 | 60.6 | 0 | ref |
   | weak 20× | frozen weights | 4.7 | 7.1 | 86.8 (+43%) | 0 | 5.7e-4 pass |
   | Taylor–Green 2× | production | 3.0 | 34.0 | 75.2 | 0 | ref |
   | Taylor–Green 2× | frozen weights | 4.2 | 10.4 | 150.0 (+99%) | 0 | **0.29 FAIL** (9 of 10 steps > 0.1) |
   | blast 1× | production | 4.6 | 38.0 | 78.1 | 0 | ref |
   | blast 1× | frozen weights | 6.1 | 14.2 | 120.0 (+54%) | 0 | 2.7e-5 pass |

   Frozen JVP 2.0–2.3 t_f vs stable JVP 2.4–2.8 t_f. Frozen product linear to 3e-16. No capped or stalled step in any arm.
10. **Verdict.** No cost gain: f falls 3× but every cell is 43–99% slower on WALL. Taylor–Green fails the answer check although both arms converged (absolute gap ≈ 7e-11 vs one-step error 2.3e-10; unreconciled item U-3).

Source: PENDING_RESULTS.md §1, Appendix A1.

### 12.2 Lever 3T rerun: FD-product linearity and the Taylor–Green 128³ stall at 20× (job 25166676, COMPLETED)

1. **Task name.** Production FD chord against frozen-weight chord, Taylor–Green 128³ at 20 times the RK3 step, 10 lockstep steps.
2. **What it is.** As 9.5, now run. Changes A only (production preconditioner, not 6c).
3. **Goal.** Is the FD product's non-linearity what stalls the Taylor–Green solve?
4. **Scheme.** New scheme, production; chord products FD or frozen-weight JVP.
5. **Test problem.** Taylor–Green 128³ (blast 64³ at 5×: not_run:condition, trigger did not fire).
6. **Δt.** 2.04e-3; 10 steps.
7. **Comparison methods.** Production arm; RK3 60 t_f per step.
8. **How it was measured.** Additivity on 5 random pairs; stop clauses; WALL t_f.
9. **Results.** Additivity: FD product up to 9.5e-4 (chord matrix 1.2e-4); frozen product 1.7e-15.

   | arm | stops 1e-6 / 10·floor / cap | passes mean | inner its mean | inner-cap hits | median final ‖G‖/‖G0‖ | WALL t_f/step | n_f / n_jvp per step |
   |---|---|---|---|---|---|---|---|
   | production | 1 / 9 / 0 | 5.1 | 68.6 | 23 | 1.7e-5 | 1338 | 784 / 0 |
   | frozen weights | 7 / 3 / 0 | 6.1 | 50.9 | 9 | 8.5e-7 | 2125 (+59%) | 14 / 686 |

   One-step errors: frozen 1.6e-8 to 4.7e-8; production 2.5e-8 to 5.4e-6. Production step 1 identical to Part H and lever 6 (inner its 16, 55, 63, 100, 100; 1.41e-5; error 2.2534e-7).
10. **Verdict.** Linear products move Taylor–Green from 1 to 7 of 10 steps converged and cut cap hits 23 → 9, so FD non-linearity is part of the stall but not all of it; +59% WALL. The 6c and frozen-product levers have not been combined. Step 2 shows a 1.21× answer difference between near-converged arms (unreconciled U-2).

Source: PENDING_RESULTS.md §2, Appendix.

### 12.3 Step-C confirmation of the cheap combination (job 25166673, COMPLETED)

1. **Task name.** Confirmation of the chosen cheap combination against production, weak heater 128³ at 20× and Taylor–Green 64³ at 2×.
2. **What it is.** 10 lockstep steps per cell before the full rerun.
3. **Goal.** Confirm the cost saving and the answer.
4. **Scheme.** New scheme with per-case reuse (1+2+3+5 heater; 1 Taylor–Green), preconditioner 6c, τ_in 3e-2 (heater) / 3e-3 (Taylor–Green), production chord products, S0. Against the production configuration.
5. **Test problem.** Weak heater 128³; Taylor–Green 64³.
6. **Δt.** 4.62e-4; 8.16e-4. 10 steps.
7. **Comparison methods.** Production arm; RK3 60 / 6.
8. **How it was measured.** WALL t_f (counted not recorded); answer ratio.
9. **Results.**

   | cell | production: passes / n_f / WALL | combination: passes / n_f / WALL | WALL change | stops | capped | max answer ratio |
   |---|---|---|---|---|---|---|
   | weak 20× | 3.0 / 43.8 / 72.9 | 6.1 / 14.3 / 36.7 | −50% | all 1e-6 | 0 | 5.2e-4 pass |
   | Taylor–Green 2× | 3.0 / 40.0 / 85.7 | 3.0 / 23.4 / 74.7 | −13% | all 1e-6 | 0 | 2.0e-2 pass |

   Taylor–Green answer ratio rises from 0.001–0.003 (steps 1–7) to 0.019–0.020 (steps 8–10).
10. **Verdict.** PASS. On the weak heater at 20× the combination costs 36.7 WALL against RK3's 60 (0.61×). Taylor–Green stays 12× RK3. The full rerun (e10r2_chain) is held for review.

Source: PENDING_RESULTS.md §3.

### 12.4 Part H rerun: frozen-weight residual G on Taylor–Green 128³ at 20× and blast 64³ at 5× (job 25166741, COMPLETED)

1. **Task name.** Production G against G with WENO weights frozen at u_n, Taylor–Green 128³ at 20× (10 steps) and blast 64³ at 5× (5 steps).
2. **What it is.** As 8.8, with the portable v2 wrapper and a fail-fast self-check. Lockstep; production preconditioner (not 6c).
3. **Goal.** Is the Taylor–Green stall in G?
4. **Scheme.** New scheme, production; arm (b) resid 'Gwn'.
5. **Test problem.** Taylor–Green 128³; shocked blast 64³.
6. **Δt.** 2.04e-3 (10 steps); 2.167e-2 (5 steps).
7. **Comparison methods.** RK3 at Δt/⌈M⌉ from the same u_n (one-step error).
8. **How it was measured.** Stops, passes, WALL t_f, one-step error, ‖u_Gwn − u_prod‖/error.
9. **Results.** Self-check passed (captured f = production f exactly; fwn at capture 1.5e-13 Taylor–Green, 3e-16 blast; JIT cache stable).

   | cell | arm | stops 1e-6 / 10·floor / cap | passes | inner its | inner caps | median ‖G‖/‖G0‖ | WALL t_f/step | median one-step error |
   |---|---|---|---|---|---|---|---|---|
   | Taylor–Green 20× | production G | 1 / 9 / 0 | 5.1 | 76.8 | 30 | 4.2e-5 | 1495 | 8.3e-7 |
   | Taylor–Green 20× | frozen-weight G | **10 / 0 / 0** | 3.0 | 19.2 | 0 | 2.6e-8 | 388 (−74%) | 2.4e-7 |
   | blast 5× | production G | 0 / 2 / 3 | 8.8 | 7.3 | 0 | 3.8e-2 | 319 | 4.8e-4 |
   | blast 5× | frozen-weight G | **5 / 0 / 0** | 7.0 | 7.9 | 0 | 3.0e-7 | 327 | 1.6e-3 |

   Answer check FAILS in both cells: ratio 0.99–18.3 (Taylor–Green; 0.99 at step 2 where production met 1e-6, frozen error 2.0e-7 vs production 2.4e-8, 8× worse) and 0.99–1.17 (blast; frozen error 3× production's). Weight-lag estimate flagged invalid (tight production solve hit the 20-pass cap at 1.35e-5 / 6.9e-3).
10. **Verdict.** Freezing the weights removes the Newton stall entirely (10/10 by 1e-6, −74% WALL on Taylor–Green), confirming WENO weight switching blocks convergence. But the frozen-weight root lies about one one-step error from the true root, so it cannot replace G as-is (at most a predictor or inner solve followed by a true-G correction). RK3 is 60 / 15 t_f per step.

Source: PENDING_RESULTS.md §4.

### 12.5 Track S2b: is WENO weight switching what makes f non-smooth in time? (job 25167225, COMPLETED; weak-heater group FAILED)

1. **Task name.** Order on Taylor–Green 128³ (κ₀/100) with linear weights, and with WENO-Z ε = 1e-6; weak heater with linear weights and limiters off.
2. **What it is.** One change against Track S per arm, each with its own fresh compensated RK3 reference, plus limiter-activation counts.
3. **Goal.** Prediction: RK3 → order 3 and the new scheme → order 4, beating RK3 at equal Δt.
4. **Scheme.** New scheme, production settings except stop 1e-9 (cap 50), exact slope.
5. **Test problem.** Taylor–Green 128³ with κ = 0.0005T³: arm L = linear weights (1/10, 6/10, 3/10), limiters on; arm Z6 = WENO-Z with ε = 1e-6 (JAX-Fluids default 1e-30). Arm W = weak heater 128³ κ₀/100, linear weights, limiters off.
6. **Δt.** M = 1, 2, 4, 8 × 1.02e-4, end time t₀ + 64h (64/32/16/8 steps); one step from t₀ + 8h. max|ΔtL| = 0.093 at M = 8.
7. **Comparison methods.** RK3 alone at Δt = Mh. References: compensated RK3 h/16, h/8, h/4, h/2 per arm (observed reference order 2.92–3.00 for L; 2.16–3.54 for Z6).
8. **How it was measured.** Scheme-norm error; WALL t_f (n_L not recorded).
9. **Results.** Limiters inactive everywhere (0 limited faces in every sub-step and f call) — excluded as a cause on Taylor–Green.

   Linear weights:

   | | M = 1 | M = 2 | M = 4 | M = 8 | slopes |
   |---|---|---|---|---|---|
   | RK3 global | 4.84e-12 | 3.89e-11 | 3.14e-10 | 2.56e-9 | 3.01 / 3.01 / 3.03 |
   | new scheme global | 3.75e-13 | 1.11e-12 | 5.05e-12 | 6.12e-11 | 1.57 / 2.18 / 3.60 |
   | new ÷ RK3 | 0.08 | 0.03 | 0.02 | 0.02 | |
   | RK3 one step | 1.19e-13 | 1.90e-12 | 3.03e-11 | 4.80e-10 | 4.00 / 3.99 / 3.99 |
   | new one step | 5.2e-15 (unreliable) | 3.08e-14 | 4.59e-13 | 1.40e-11 | (2.57) / 3.90 / 4.94 |

   WENO-Z, ε = 1e-6:

   | | M = 1 | M = 2 | M = 4 | M = 8 | slopes |
   |---|---|---|---|---|---|
   | RK3 global | 4.39e-12 | 3.53e-11 | 2.85e-10 | 2.33e-9 | 3.01 / 3.01 / 3.03 |
   | new scheme global | 1.25e-12 | 4.58e-12 | 1.90e-11 | 9.10e-11 | 1.87 / 2.06 / 2.26 |
   | new ÷ RK3 | 0.29 | 0.13 | 0.07 | 0.04 | |
   | RK3 one step | 1.43e-13 | 2.57e-12 | 2.77e-11 | 4.37e-10 | 4.17 / 3.43 / 3.98 |
   | new one step | 9.28e-13 | 2.92e-12 | 1.10e-11 | 7.67e-11 | 1.65 / 1.91 / 2.81 |

   Every global step stopped on the 1e-9 clause; nothing capped. New-scheme WALL cost 35–36 / 50–51 / 55–56 / 62–63 t_f per step at M = 1 / 2 / 4 / 8, against RK3's 3 / 6 / 12 / 24 (2.6–12×).
   Arm W FAILED: all 8 entries error:context:AssertionError — f at the stored weak-heater state is non-finite with linear weights and limiters off (likely negative face density/pressure at the heater front; not confirmed). Not resubmitted.
10. **Verdict.** RK3 → 3 confirmed in both arms: WENO weight switching at ε = 1e-30 degraded RK3's order. New scheme → 4 only partly: with linear weights the one-step slopes reach 3.90 and 4.94 and the new scheme beats RK3 at equal Δt by 12–50× in global error; with ε = 1e-6 it stays ≈ order 2 (beats RK3 by 3–25×). Global vs one-step slope mismatch at small M is unreconciled (U-4).

Source: PENDING_RESULTS.md §5.

### 12.6 Track D-6c: heaters at large M with the 6c preconditioner (job 25166991) — PARTIAL (job 25166991, successor 25170785 queued)

1. **Task name.** Weak heater 128³ at 60× (control), 100×, 200×, 400×, and strong heater 128³ at 200×, 500×, 1000×, with the 6c preconditioner.
2. **What it is.** Track D repeated with one change: the heat preconditioner is E10's 6c (one exact-L Richardson correction per factor). A 2-step smoke run first (passed).
3. **Goal.** Push the largest converged M once the κ′ term is in the preconditioner.
4. **Scheme.** New scheme, production settings, S0; preconditioner "l6c". Exact-L applications inside the preconditioner added to n_L in the counted cost.
5. **Test problem.** Weak heater 128³; strong heater 128³.
6. **Δt.** Weak: 1.39e-3 (60×, 10 steps), 2.31e-3 (100×, 30), 4.62e-3 (200×, 30), 9.24e-3 (400×, 15; 6000 h cap). Strong: 5.60e-4, 1.40e-3, 2.80e-3 (20 steps each).
7. **Comparison methods.** Accumulated RK3 at h_RK3 (own error 4e-11 to 1e-10). Earlier Track D (production preconditioner, entry 10.2). RK3 3M.
8. **How it was measured.** Stop clauses, cost COUNTED and WALL.
9. **Results (weak heater only; strong-heater cells not yet run).**

   | M | Δt | steps | by 1e-6 | 10·floor | pass cap | inner its median / max | step-1 error | last error | COUNTED / WALL | RK3 | COUNTED ÷ RK3 | WALL ÷ RK3 |
   |---|---|---|---|---|---|---|---|---|---|---|---|---|
   | 60 | 1.39e-3 | 10/10 | 10 (100%) | 0 | 0 | 3 / 4 | 4.76e-7 | 1.33e-6 | 53.4 / 59.2 | 180 | 0.30 | 0.33 |
   | 100 | 2.31e-3 | 30/30 | 29 (97%) | 1 | 0 | 4 / 8 | 1.92e-6 | 5.45e-6 | 87.3 / 96.4 | 300 | 0.29 | 0.32 |
   | 200 | 4.62e-3 | 30/30 | 19 (63%) | 10 | 1 | 7 / 100 | 6.94e-6 | 1.90e-5 | 259.2 / 287.4 | 600 | 0.43 | 0.48 |
   | 400 | 9.24e-3 | 3/15 (running) | 0 | 2 | 1 | 100 / 100 | 4.28e-5 | 6.02e-5 | 2457 / 2744 | 1200 | 2.05 | 2.29 |

   Wiring check: every step records prec = l6c, 40–45 exact-L applications per step at 60×. 60× answers match earlier Track D to 2e-6 – 2e-5 relative (not a direct ‖Δu‖ check). min ρ 0.049–0.064; p, T at floors.
10. **Verdict (partial).** Largest M with every step converged so far: 100 (one 10·floor stop at 100×; 97%), at 0.29× RK3 COUNTED (0.32× WALL). Against the earlier Track D: 60× cost −78%; 100× was 30/30 unconverged at 3.84× RK3 WALL. 200× fails a 90% rule; 400× is back at the inner cap. Strong heater pending in the successor.

Source: PENDING_RESULTS.md §6.

### 12.7 Deciding runs, version 2 (job 25167230) — PARTIAL (job 25167230, successor 25173319 queued)

1. **Task name.** The five deciding runs repeated, both schemes, with Taylor–Green on the 6c preconditioner and the blast with chord refresh at every pass.
2. **What it is.** One solver change per case family, everything else production; verdict rule: a cell counts only if ≥ 90% of its steps meet the 1e-6 clause.
3. **Goal.** A clean stability verdict new vs earlier scheme.
4. **Scheme.** New scheme (production, S0) and earlier scheme (τ_P 1e-6, S0); Taylor–Green cells: preconditioner 6c; blast cells: A refreshed every pass (earlier scheme from pass 2).
5. **Test problem.** Taylor–Green 128³ (20×, 30×), Taylor–Green 64³ (10×), blast 64³ (5×), blast 128³ (10×).
6. **Δt.** As 7.3: 2.04e-3, 3.06e-3 (200 steps); 4.08e-3 (200); 2.167e-2 (50); 1.0115e-2 (50).
7. **Comparison methods.** Accumulated RK3 at h_RK3 (E₄ logged); RK3 3M.
8. **How it was measured.** As 7.3, plus the 90% rule.
9. **Results (partial: cell 1 of 10, new scheme on Taylor–Green 128³ at 20× with 6c, first 50 of 200 steps).**
   - Stops: 37 of 50 (74%) by 1e-6; 13 by 10·floor (steps 1, 3, 6, 15, 19, 25, 28, 33, 40, 45, 47, 49, 50); 0 pass cap.
   - 6 steps with an inner-cap hit (7 hits); inner iterations median 10, max 100; passes 7.5 mean.
   - Final ‖G‖/‖G0‖ 7.9e-8 to 3.4e-5. One-step error 3.3e-8 to 1.55e-7 (RK3 reference own error 2.8e-10).
   - Cost 436 COUNTED (537 WALL) per step against RK3's 60: 7.3× COUNTED (8.9× WALL).
   - Same start as Part H and lever 3T (step-1 ‖G0‖ = 0.18776).
10. **Verdict (partial).** At 74% the 90% rule would currently fail for this cell; floor stops are spread through the march. No verdict until all 200 steps and all 10 cells are done.

Source: PENDING_RESULTS.md §7.

---

## Index

Δt is given as M × h_RK3 of the case (hot bump: × h_cond). "New" = new scheme (implicit slope); "earlier" = earlier scheme (slope at predictor).

| entry | task | case | Δt | scheme | verdict |
|---|---|---|---|---|---|
| 1.1 | slope-weight refit, scalar maps | scalar + measured spectra | z_L ≤ 100, |z_N| ≤ 100 | new (candidates), earlier | option B stable everywhere tested |
| 1.2 | scalar checks at z_L = 0 | scalar | – | new, earlier | waves damped; inner operator indefinite past y = 2√2 |
| 1.3 | joint order conditions, refits | scalar | – | new | option B valid 4th order; adopted |
| 2.1 | formula check, CPU mock | linear test, 8³ toy | 0.37; 1.5–20 h | new, earlier | pass; S0 too loose for order tests |
| 2.2 | GPU smoke | weak heater 64³ | 20 | new S0/S1/S2, earlier | pass |
| 2.3 | weights printed | – | – | new | pass |
| 2.4 | order test | weak heater 128³ κ₀/100 | 1–8 | new | FAIL (≈ 1.8; RK3 itself ≈ 2) |
| 2.5 | FD vs AD | weak heater, Taylor–Green 128³ | 20, 1 | new products | FAIL (random directions) |
| 2.6 | predictor out of the answer | weak heater 128³ | 20 | new | answers agree 6e-14; 1e-9 unreachable |
| 2.7 | three-step march | weak heater 128³ | 20 | new | pass |
| 2.8 | acoustic extremes | all states | 1 | – | recorded; missed diagonal sound modes |
| 2.9 | heater marches | weak 128³/64³, strong 128³ | 10–40 | new | stable; ≈ RK3 cost; 64³ partly unconverged |
| 2.10 | Taylor–Green marches | 64³, 128³ | 1–3 | new | stable; 8–20× RK3 cost |
| 2.11 | blast marches | 64³, 128³ | 0.5–1 | new | finite; some stalled |
| 2.12 | earlier-scheme controls (τ_P 1e-3) | weak heater, Taylor–Green 64³ | 1–30 | earlier | finite; errors 28–1000× larger |
| 2.13 | sound-wave test | wave 16 cells | 1–10 | new | ratios match ρ but steps capped |
| 2.14 | conduction bump (acoustic-limited) | bump 64³ | 20–100 (acoustic) | new | FAILED (past the sound cap) |
| 2.15 | mode-family table | march cells | as marches | scalar | ρ ≈ 1; jumps not growth |
| 2.16 | cost arms S1, S2 | weak/strong heater 128³ | 20, 30 | new S1/S2 | S2 = S0 error at 0.8× cost |
| 2.17 | RK3 + split implicit heat | weak heater 128³ | ≈ 340 | baseline | 230× cheaper, 1580× less accurate |
| 3.1 | toy order test | 8³ toy | 1–8 | new | FAIL (FD slope) |
| 3.2 | slope variants on toy | 8³ toy | 1–32 | new variants | exact slope restores 4th order |
| 3.3 | exact slope on real cases | weak heater κ₀/100, Taylor–Green 128³ | 1–64 | new FD/exact | slope not the limit |
| 3.4 | one step, slope cost | weak heater 128³ | 10–30 | new FD/exact/central | same answer; exact +9–16% |
| 3.5 | FD gate along f | five states | 1–20 | products | pass on heaters/blast 128³; TG fails |
| 3.6 | RK3 order, limiters off | weak heater κ₀/100 | 1–64 | RK3, new | RK3 ≈ 2; limiters not the cause |
| 3.7 | Taylor–Green tight, twice | Taylor–Green 128³ | 2 | new | no instability; jumps follow RK3 |
| 3.8 | AD chord products on waves | waves 16, 4 cells | y 0.35–3 | new | cap not lifted |
| 3.9 | hot bump | hot bump 64³ | 20–100 (cond.) | new | stable to z_L = −227 |
| 4.1 | sound in L, scalar | scalar | – | new + L_ac | ρ > 1 against flow |
| 4.2 | acoustic factor solve | 1D | θ·CFL 1–50 | factor | exact; 2.6–4× heat factor |
| 4.3 | 1D step with sound in L | 1D waves, spot | y 0.35–18 | new + L_ac | FAIL |
| 4.4 | option 1, velocity in L | scalar, 1D | – | new + L_euler | removes instability; costly |
| 4.5 | option 2, new weights | scalar, 1D | – | new, relaxed weights | candidate; not run on GPU |
| 5.1 | sound cap on waves | waves 16/8/4 cells | y 0.05–5 | new | cap at Δt ≈ 0.85–1.4 h_RK3 |
| 5.2 | Taylor–Green to 6× | Taylor–Green 64³ | 2–6 | new | no cap; last step unconverged |
| 5.3 | acoustic extremes re-measured | all states | 1 | – | diagonal sound mode |Im| ≈ 1.9 sets the cap |
| 5.4 | earlier vs new on waves | waves | y 0.5–2.5 | both | earlier grows; new damped but capped |
| 5.5 | floored norm | waves | y 0.5–5 | both | norm not the driver |
| 6.1 | reuse on toy | 8³ toy | 2, 20 | reuse | spec check too lenient |
| 6.2 | reuse gate | weak heater 128³ | 20 | reuse | pass |
| 6.3 | reuse matrix | weak heater, TG 64³, blast 64³ | 1–30 | reuse | −14 to −19% wall; warm start fails on blast |
| 7.1 | strong heater 90× | strong heater 128³ | 90 | new S0/S2/S1 | stable; ≈ RK3 cost; S2 defect |
| 7.2 | fair control (τ_P 1e-6) | weak heater, TG 64³ | 1–30 | earlier | results not on laptop |
| 7.3 | deciding runs v1 | TG 128³/64³, blast 64³/128³ | 5–30 | both | NO clean verdict (unconverged) |
| 8.1 | at-rest blocker variants | 1D | y 0.35–18 | new 1D | blocker in G; frozen G works |
| 8.2 | pilot code on toy | 16³ toy | M 20, 60 | sound-in-L pilot | works; not submitted |
| 8.3 | wave room, diagnostic caps | waves | y 0.5–3 | new | real on converged steps; 1.44 resolved |
| 8.4 | deciding cells vs 2√2 | TG 128³, blasts | 5–30 | – | none beyond 2√2 |
| 8.5 | predictor dependence | 1D | y 1–2 | frozen G forms | u_n-frozen predictor-free |
| 8.6 | order of frozen G | 1D wave, spot | M 1–8 | frozen G forms | 4th order M ≥ 2; lag at M = 1 |
| 8.7 | primal wrapper checks | toy | – | Gwn | verified on laptop copy only |
| 8.8 | Part H first job | TG 128³ | 20 | new vs Gwn | no data (library mismatch) |
| 9.1 | preconditioner CG tolerance | heaters, TG 64³ | 2–20 | new + reuse | keep 1e-3 |
| 9.2 | blast double start | blast 64³ | 1 | new | pinned |
| 9.3 | lever 1, τ_in | weak heater, TG 64³ | 2–20 | new + reuse | −14% heater |
| 9.4 | lever 3 (first, rerun) | three cells | 1–20 | new + products | FAILED (float32 pollution) |
| 9.5 | lever 3T (first) | TG 128³ | 20 | new | FAILED (same) |
| 9.6 | lever 6 | strong 90×, weak 20×/40× | 20–90 | new + 6a/6b/6c | 6c −81% wall at 90× (0.20× RK3) |
| 9.7 | lever 6 on Taylor–Green | TG 128³ | 20 | new + 6c | −63% wall; still 7× RK3 |
| 10.1 | Track S order | TG 128³ κ₀/100; weak heater linear weights | 1–8 | RK3, new | TG not smooth; heater confounded |
| 10.2 | Track D largest Δt | weak/strong heater, hot bump | 60–3000 | new | weak 60 converged (1.5× RK3); solver limit |
| 11.1 | D2 chord refresh | blast 64³ | 5 | new a/b/c | frozen A slows; f-floor remains |
| 12.1 | lever 3a rerun | three cells | 1–20 | new + frozen products | no cost gain; TG answer fail |
| 12.2 | lever 3T rerun | TG 128³ | 20 | new + frozen products | 1 → 7 of 10 converged; +59% wall |
| 12.3 | step-C confirmation | weak heater, TG 64³ | 2, 20 | cheap combination | pass; −50% / −13% wall |
| 12.4 | Part H rerun | TG 128³, blast 64³ | 20, 5 | new vs Gwn | stall removed; root off by ~1 error |
| 12.5 | Track S2b | TG 128³ κ₀/100 | 1–8 | RK3, new | RK3 → 3; new → 4 with linear weights only |
| 12.6 | Track D-6c | weak heater (strong pending) | 60–400 | new + 6c | PARTIAL: 100× converged at 0.29× RK3 |
| 12.7 | deciding runs v2 | TG 128³ cell 1 | 20 | new + 6c | PARTIAL: 74% < 90% so far |

---

## Rulings needed

1. **The stop rule (S0 "10·floor" clause).**
   - Defect: the floor includes ‖G0‖ (e8_step.py:43–45), the clause accepts ‖G‖ ≤ 10·floor (51–52), and the "stalled" label does not reject the step (66–67). Observed acceptances up to 9.5 ‖G0‖; deciding runs v1 have no clean verdict because of it. Third occurrence; a hard flag in the tables (final ‖G‖/‖G0‖ > 1e-4) has been added as the machine check.
   - Proposed fix: take the floor over the passes only; accept on it only if floor ≤ 1e-3‖G0‖; otherwise fail the step.
   - Related: S2's threshold max(0.1·e_est2, floor_S2) can sit below the residual floor (never stops); proposed floor term 10 × floor.
2. **The frozen-weight residual order.**
   - Weights frozen at u_n lag by O(Δt·∂ω/∂t): a global O(Δt) term, so first order as Δt → 0 on a fixed grid (seen at M = 1 on the 1D spot, slope 2.4).
   - The GPU rerun (12.4) also shows the frozen root lies about one one-step error from the true root.
   - Options: accept; freeze at the predictor u^P (lag O(Δt³), weak predictor dependence); re-capture at the converged iterate plus one extra pass; or use the frozen G only as a predictor/inner solve followed by a true-G correction.
3. **Queue hold permission.** `scontrol hold` / `release` (and even `scontrol show job`) were denied by the permission settings, so diagnostics queued behind longer jobs. Approve holding/releasing own queued jobs, or not.

---

## Unreconciled numbers

Items U-1 to U-4 are copied from PENDING_RESULTS.md as instructed; they are not resolved here.

- **U-1. The production arm is not reproducible between jobs after step 1.** Lever 3T and Part H march the same production scheme from the same start. Step 1 is identical. From step 2 they differ: inner iterations [16, 48, 69, 83, 100] against [16, 48, 69, 89, 100]; error 2.55e-8 against 2.43e-8; at step 3, 4 passes against 8, and the trajectories separate. E10 already noted run-to-run scatter in production FGMRES counts (lever 6: step-1 last pass 47 vs 69), so the GPU solve appears non-deterministic. This scatter is the same size as several reported differences between arms.
- **U-2. Lever 3T step 2: answers differ though both arms are near-converged.** Production stopped by 1e-6 (5.5e-7), the frozen-product arm by the floor (2.0e-6), yet the answers differ by 1.21× the one-step error. Frozen products change only the Jacobian, not G, so converged answers should agree well under 0.1×. A frozen-arm residual of 2e-6‖G0‖ may account for it; not shown.
- **U-3. Lever 3a, Taylor–Green 64³ at 2×: answer check fails although production converged.** Products change only the Jacobian, yet the answer ratio is 0.17–0.29. Absolute gap 7e-11 against a one-step error of 2.3e-10 points to solver tolerance rather than a different root. Not verified.
- **U-4. Track S2b, linear weights: global and one-step slopes disagree at small M.** Global M = 1→2 slope 1.57 against one-step 3.90 for M = 2→4. Part is the unreliable M = 1 one-step point; the global M = 1 error (3.7e-13, 63 steps) has not been decomposed into start-up and per-step error.

Further items found while writing this report:

- **U-5. Track D-6c "every step converged at 100×".** PENDING_RESULTS states the largest M "with every step converged" is 100, but its own table shows 29 of 30 steps by the 1e-6 clause and one 10·floor stop at 100×. Either the floor stop met a looser criterion or the sentence is wrong; not checked against the per-step file.
- **U-6. Earlier-scheme imaginary-axis ρ list (E7b §5a).** The claimed list 1.024, 1.23, 1.74, 4.1, 33, 1e3, 3e4, 3e6 is not reproduced beyond |z_N| = 1.5 by any variant tested (computed 1.039 … 4100). Its source configuration is unknown.
- **U-7. E9 Part F, counter-flow wave y = 2 with the relaxed weights.** Measured decay 0.9713 vs linear prediction 0.9608 (1% apart), attributed to a mode-mixing transient without proof.
- **U-8. Gwn pass count through the pilot (Part G).** 10 passes at rest y = 2 against 3 in the 1D step, although the one-step answers agree to 1e-9. Suspected stop-rule / norm interaction; unchecked.
- **U-9. Deciding runs v1 cost measure.** LOG gives 209–889 t_f per step (and 750–1000 interim) without saying WALL or COUNTED; it cannot be put on the same measure as RK3 from the laptop files.

Reconciliations made (not open, listed for traceability):
- Strong heater 90× cost: 252 COUNTED and 293 WALL over 50 steps; 275 WALL over steps 1–10; lever 6's production arm 342 WALL over the same 10 steps (inner-count scatter, see U-1). The 6c saving quoted is −81% WALL (275 → 52.7) against RK3's 270.
- 4-cell wave "1.44 growth" (5.4): ratios of unconverged iterates; converged steps decay 0.806 vs ρ 0.805 (8.3).
- E8 gate FD-vs-AD 0.50 (2.5) vs 7.8e-7 along f (3.5): random white-noise directions vs the slope direction.
- Split baseline RK3 total 3060 vs the new scheme's 3000: 51 vs 50 intervals of 20 h.
- E9 Part A's "h_RK3 is already acoustic" sentence is wrong for Taylor–Green and the heaters (§0.8 note).
- E8 tables count floor stops with floor ≤ 1e-4‖G0‖ as "converged" (weak heater 128³ 20× step 45 at 4.05e-6; E10 30× step 8 at 7.6e-6): labelling, not a numerical contradiction, but those steps are unconverged by the 1e-6 target.
