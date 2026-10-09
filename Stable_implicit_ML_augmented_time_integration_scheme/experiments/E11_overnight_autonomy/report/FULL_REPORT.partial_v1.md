# Full report of every test since the implicit-slope work began (2026-10-05 → 2026-10-07)

Written 2026-10-07 from the files only. Every number below is copied from a file named in the "Source:" line under it. Where a value is in no file, it says "not recorded". Entries whose results had not reached the laptop when this was written say "RESULTS PENDING (job ID)".

**Path conventions in the Source lines.**
- Paths without a prefix are relative to `C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme\experiments\`.
- `SCRATCH/` = `C:\Users\mouza\AppData\Local\Temp\claude\C--Users-mouza-Downloads-qg-closure-Stable-implicit-ML-augmented-time-integration-scheme\4170e779-e36e-4155-92a6-68474833f330\scratchpad\`.
- `LOG` = `E11_overnight_autonomy/LOG.md` (the coordinator's decision log). Some results (the deciding runs, the strong heater at 90× loose arms) exist on the laptop only as the coordinator's summary in LOG; this is said where it applies.

**Order.** Entries are in chronological order of when the work ran (job IDs and report times), grouped by study.

---

## Part 0. Definitions (written once; every entry refers back here)

### 0.1 The split

f(u) = L u + N(u).
- L = the exact heat-conduction Jacobian at the start of the step, ∂(heat term)/∂u at u_n, with κ = κ₀T³. It is rebuilt every step.
- x = Δt L.
- E(x) = (1 − γx)⁵, with γ = 0.2780538411364523 (the root of [x⁵](E eˣ) = 0).
- P(x) = the degree-4 Taylor polynomial of E(x) eˣ = 1 − 0.3902692056823x − 0.1171298199749x² + 0.02969707360308x³ + 0.01143767479676x⁴.
- Each weight is a numerator divided by E. The numerators ("EW") are:
  - EW_{n+1} = 29/48 − 0.6274543117664x + 0.2269162520229x² − 0.01844955068984x³ + 0.001662051569492x⁴
  - EW_n = 5/12 − 0.2792788357009x + 0.02029165429711x²
  - EW_{n−1} = −1/48 + 0.01646394178505x − 0.002536456787138x²
  - EW_d, option B = −1/8 + 0.1154503173769x − 0.03292788357009x² + γ⁵x³, with γ⁵ = 0.0016620515695 (replaces the earlier −0.009775623227265 x³ coefficient).
- Values at x = 0: 29/48, 5/12, −1/48, −1/8.
- Joint residual orders of option B: [5, 3, 3, 2] (m = 0..3). P − E eˣ = O(x⁶). W_d < 0 on all x < 0.

Source: E8_implicit_slope_first_march/spec/E8_stability_confirmation_instructions.md §0.2; E7b_implicit_slope_no_top_rung/report/E7b_report.md §0, §7.1, §7.2; E8_implicit_slope_first_march/results_local/e8_gate.json

### 0.2 New scheme (implicit slope)

**Plain English.** One step solves for u_{n+1} with the nonlinear part N and its time derivative Ṅ (the "slope") both evaluated at the unknown u_{n+1}. There is no fifth-derivative ("top rung") term. The equation is solved by a chord (frozen-matrix Newton) iteration with an inner Krylov solve.

**Equation.**

E u_{n+1} − Δt EW_{n+1} N(u_{n+1}) − Δt² EW_d Ṅ(u_{n+1}) = P u_n + Δt EW_n N_n + Δt EW_{n−1} N_{n−1} ≡ F

- N(u) = f(u) − L u; N_n = f_n − L u_n and N_{n−1} = f_{n−1} − L u_{n−1}, both with this step's L.
- Ṅ(u) = (J − L) f(u), computed as [f(u + ε f(u)) − f(u)]/ε − L f(u), with ε = 1e-7 (1 + ‖u‖)/‖f(u)‖ (the "FD slope", c = 1e-7).

**Solver steps (production settings).**
1. **Predictor.** Exact-L SBDF2: (3/2 I − Δt L) u^P = 2u_n − ½u_{n−1} + Δt(2N̄_n − N̄_{n−1}), N̄ = f − L u. Solved by FGMRES(10) on the energy-row reduction to τ_P = 1e-3, right-preconditioned by the energy-row Jacobi-CG of (I − (2/3)Δt L_κ) at τ_CG = 1e-3. The converged answer does not depend on it (only the start of the iteration).
2. **Residual.** G(u) = −E u + Δt EW_{n+1} N(u) + Δt² EW_d Ṅ(u) + F. Two f evaluations per residual: f(u) and f(u + ε f(u)).
3. **Chord matrix.** A v = E v − Δt EW_{n+1}(J_n v − L v) − Δt² EW_d (J_n − L) J_n v, frozen at u_n for the whole step. J_n v = [f(u_n + ε_v v) − f_n]/ε_v with ε_v = 1e-7(1 + ‖u_n‖)/‖v‖; J_n(J_n v) is a second FD product; the f''[f, v] term is dropped. Two FD products per A·v.
4. **Preconditioner.** Heat only: M = (I − γ Δt L_κ)⁵, applied as five successive energy-row Jacobi-CG solves at τ_CG = 1e-3. L_κ = the heat operator with κ frozen (it omits the κ′ = dκ/dT part of the exact L).
5. **Krylov.** FGMRES(10), inner tolerance τ_in = 1e-3, at most 100 inner iterations per pass. Update u^{k+1} = u^k + δ^k, A δ^k = G(u^k).
6. **Stop rule S0.** Stop when ‖G‖ ≤ max(1e-6 ‖G0‖, 10·floor). Caps: 10 passes per step, 100 inner iterations per pass. As coded, the floor is registered at the first stall (a pass with ‖G_k‖ ≥ 0.9‖G_{k−1}‖) as min‖G‖ so far, and that minimum includes ‖G0‖ itself (e8_step.py:43–45). A step that stops on 10·floor with floor > 1e-4‖G0‖ is only labelled "stalled". **This is the 10·floor defect:** when the first pass fails to reduce G, the floor is ‖G0‖ and any ‖G‖ up to 10‖G0‖ is accepted.

Norm: per field, RMS over cells of (x / max|u_{n,field}|), then RMS over the 5 fields ("scheme norm").

Other stop arms used in places:
- S1: ‖G‖ ≤ 2e-2 ‖G0‖ (τ_in 1e-2 in the E8 cost arms, 1e-3 in the strong heater at 90×).
- S2: ‖G‖ ≤ max(0.1·e_est2, floor_S2), with e_est2 = ‖(7/1440) Δt⁵ N⁽⁴⁾‖ from divided differences of stored N, Ṅ.
- T9: ‖G‖ ≤ 1e-9 ‖G0‖, cap 50 passes (order tests only).

Source: E8_implicit_slope_first_march/spec/E8_stability_confirmation_instructions.md §0.1–0.5; E8_implicit_slope_first_march/STATUS.md; SCRATCH/items23_facts.md §B.3; E9_sound_in_L/report/E9_partG.md §4

### 0.3 Earlier scheme (slope at predictor)

**Plain English.** The same weights, but the slope Ṅ and a top-rung term N⁽⁴⁾ are evaluated once at the predictor u^P and frozen inside the step. Only N is implicit.

Steps as coded:
1. Predictor: the same exact-L SBDF2 predictor. τ_P = 1e-3 in the E8 controls; **τ_P = 1e-6 in the fair version** (fair control, deciding runs, E9 earlier-scheme arm).
2. Slope at u^P: Ṅ^P = [f(u^P + e f^P) − f^P]/e − L f^P.
3. Rungs at u^P: N2 = (−3.5N^P + 4N_n − 0.5N_{n−1})/Δt² + 3Ṅ/Δt; N3 = (−4.5N^P + 6N_n − 1.5N_{n−1})/Δt³ + 3Ṅ/Δt²; u2 = L f^P + Ṅ, u3 = L u2 + N2, u4 = L u3 + N3; top rung N4 = J_FD[u4] − L u4.
4. F = P u_n + Δt EW_n N_n + Δt EW_{n−1} N_{n−1} + Δt² EW_d Ṅ^P + Δt⁵ (7/1440) N4. EW_d here is the earlier numerator, with x³ coefficient −0.009775623227265.
5. Residual G(u) = −E u + Δt EW_{n+1}(f(u) − L u) + F (1 f per pass). Chord A v = E v − Δt EW_{n+1}(J_FD[v] − L v), frozen at u^P, one FD product per A·v.
6. Preconditioner, Krylov and stop: as the new scheme (heat-only M, FGMRES(10), τ_in 1e-3, S0, caps 10/100).

Source: SCRATCH/items23_facts.md §B.4; E8_implicit_slope_first_march/code/e8_paths.py (fair_entries, decide_entries); E9_sound_in_L/report/E9_partA.md "The schemes and the cells"

### 0.4 RK3 reference

SSP-RK3 at h_RK3, the stable explicit step of the case (JAX-Fluids step, CFL 0.5 applied to min(acoustic, viscous, heat) limits). Unless stated, "error" = ‖u_scheme − u_RK3‖ in the scheme norm, where u_RK3 is the **accumulated RK3 march at h_RK3** from the same start (⌈M⌉ substeps of Δt/⌈M⌉ per scheme step). Only step 1 is then a true one-step error from the same state. RK3 cost = 3M t_f per new-scheme step (3 f per RK3 step, L costs not counted).

Source: SCRATCH/dt_limits.md "Conventions"; SCRATCH/e8rep/report/E8_report_tables.md header and §8 item 10; SCRATCH/items23_facts.md §B.0

### 0.5 RK3 + split implicit heat (baseline)

Strang splitting: conduction(Δt/2) – RK3 flow(Δt) – conduction(Δt/2). Flow step = acoustic step at CFL 0.9 (0.9 min dx / max(|u_i| + c)), recomputed every step. Conduction = two-stage L-stable SDIRK (γ = 1 − 1/√2) on the internal energy with ρ, m frozen and κ frozen at the substep start; each stage one energy-row Jacobi-CG solve at τ_CG = 1e-6. Run once, on the weak heater 128³, to the end time of the 50-step 20× march: 3 acoustic steps of mean Δt = 340 h_RK3.

Source: SCRATCH/e8rep/report/E8_report_tables.md §7 and §8 item 11

### 0.6 Cost units

- t_f = wall time of one f evaluation, measured in each job (about 44 ms at 128³, about 6.2 ms at 64³).
- **COUNTED** cost = n_f + 0.055 n_L + 0.012 n_Lk (f evaluations, exact-L applications, frozen-κ L applications).
- **WALL** cost = measured step wall time / t_f.
- The two differ (example: strong heater 90×, 50 steps: counted 252, wall 293; steps 1–10 wall 275). Every cost below says which.

Source: SCRATCH/items23_facts.md §B.0; E10_step_reuse/results/orcd/e8/s90.json (recomputed means); LOG "Lever 6 checks resolved"

### 0.7 Scalar quantities

- z_L = Δt λ_L (largest heat eigenvalue, real ≤ 0). z_N = Δt λ_N (eigenvalue of J − L, complex). y = the frequency × Δt of a wave (z_N = iy on the imaginary axis).
- ρ = spectral radius of the scalar step u_{n+1} = a u_n + b u_{n−1} (roots of ξ² − aξ − b).
- μ = eigenvalue of the inner (preconditioned chord) operator in the scalar model; for the new scheme at z_L = 0, μ = 1 − (29/48)z + z²/8. Re μ = 0 at y = √8 = 2.83 ("2√2").
- E₄ = grid-scale (2-cell) energy of p and ρ, logged in the deciding runs.
- Floored momentum norm: the scheme norm with the momentum scale replaced by max(max|m|, ρ̄c̄).

Source: E7b_implicit_slope_no_top_rung/report/E7b_report.md §0, §5c; E9_sound_in_L/report/E9_partA.md "Floored-momentum norm arm"; E8_implicit_slope_first_march/code/e8_paths.py (decide_entries)

### 0.8 Test problems (cases)

All on the unit periodic box (dx = 1/N), ideal gas, JAX-Fluids WENO5-Z with positivity limiters on unless stated.

| plain name | grid | physics and κ law | start state | h_RK3 | what limits h_RK3 |
|---|---|---|---|---|---|
| weak heater | 128³ | blast with Gaussian heater, power 1.646e-3; γ = 1.667, μ = 1e-6, T₀ = 1e-3; κ = 0.216 T³ | stored state at t = 0.6000004 | 2.3097e-5 | heat (the source run's binding limit was heat on every step) |
| weak heater | 64³ | same | t = 0.6000234 | 9.2677e-5 | heat (same) |
| strong heater | 128³ | same, heater power 1.646e-2; κ = 0.216 T³ | t = 1.1000020 | 2.8021e-6 | heat (binding heat on every one of 218977 source steps) |
| Taylor–Green | 64³ | Taylor–Green vortex, Mach 0.35, ΔT 0.5, γ = 1.667, μ = 1e-6; κ = 0.05 T³ | t = 1.2000025 | 4.0802e-4 | heat (acoustic CFL of h_RK3 only 0.018 per direction at 128³; λ_diff/λ_ac = 9.4 at 64³) |
| Taylor–Green | 128³ | same | t = 1.2000250 (state "not verified by its builder" in E4) | 1.0200e-4 | heat (λ_diff/λ_ac = 18.7) |
| shocked blast | 64³ | point blast, γ = 1.667, μ = 1e-6, T₀ = 1e-3; κ = 0.216 T³, no heater | t = 0.5020681 | 4.3337e-3 | not recorded which limit binds at this state; measured acoustic CFL of h_RK3 = 0.111 per direction |
| shocked blast | 128³ | same | t = 0.5007576 | 1.0115e-3 | not recorded; measured acoustic CFL 0.054 per direction |
| seeded sound wave | 64³ | gas at rest, background = means of the Taylor–Green 64³ state, κ₀ = 0; plane wave along x, amplitude 1e-4, n = 16, 8 or 4 cells per wavelength | built, t = 0 | 1.4316e-2 = 0.9 Δx / c_max | acoustic (CFL 0.8999 at h_RK3) |
| conduction bump (E8) | 64³ | gas at rest, background T and p = medians of the weak heater 64³, Gaussian T bump, peak 4×, σ = 6 cells; κ = 0.216 T³, heater off | built, t = 0 | 0.2232 (acoustic CFL 0.9) | acoustic; the RK3 conduction step 767 was larger (a deviation: M counted from the acoustic step) |
| hot conduction bump (E8b, E11) | 64³ | gas at rest, uniform T_bg = 0.392556 (max T of the weak heater 64³), p = 6.0e-4; Gaussian T bump, peak 4 T_bg, σ = 6 cells; κ = 0.216 T³, no heater | built, t = 0 | h_cond = 3.23e-8 (conduction); h_ac = 1.13e-2 | conduction, by a factor 3.5e5 |
| toy | 8³ | f = real scalar heat term H(T), κ = 0.05 T³, γ = 1.4, plus −0.3 × central difference along axis 1 + 0.01(ρ − 1)²; ρ = 1 + 0.1 sin2πx, T = 1 + 0.5 exp(−(x−0.5)²/0.02), v_x = 0.1 cos2πx | built | 2e-4 (fixed) | not applicable |

The heater initial conditions themselves (blast profile, heater location and width) are not recorded in the files read for this report beyond the case names `blast_g1.667_kappa0.216T3_mu1e-6_T01e-3_Qgauss_P1.646e-3` / `_P1.646e-2`.

Source: SCRATCH/dt_limits.md (P2 rows 16–19, E2 states table); E4_followups/results_local/E4_report.md (L4 state table; Q1a rows); E10_step_reuse/results/orcd/ab/*.json and levers/L6__TGVr_128__x20__n5.json (`unit.h_rk3`, `unit.t_state`, `unit.scalar_kappa`); E9_sound_in_L/results/partA/entries/A3__*.json (`t_state`); E9_sound_in_L/report/E9_partA2.md §A2.5; SCRATCH/e8rep/report/E8_report_tables.md §1 (synthetic states) and §8 items 2–3; E8b_order_diagnosis/report/E8b_report.md Part 4; SCRATCH/items23_facts.md §A.1b

**Reconciliation note on h_RK3 limits.** E9 Part A wrote that "for Taylor–Green, the blast and the heaters, h_RK3 is already the acoustic step". The later Part A2.5 measured acoustic CFLs of 0.018 (Taylor–Green 128³), 0.111 (blast 64³) and 0.054 (blast 128³) per direction at h_RK3, and the source runs of the heaters and Taylor–Green bind on the heat limit. The Part A sentence is therefore wrong for Taylor–Green and the heaters; the measured values are used here.

Source: E9_sound_in_L/report/E9_partA.md §A3 last paragraph; E9_sound_in_L/report/E9_partA2.md §A2.5; SCRATCH/dt_limits.md rows 16–19, 49

---
