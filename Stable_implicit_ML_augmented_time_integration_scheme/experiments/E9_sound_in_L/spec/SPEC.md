# E9: Removing the solver's sound cap — measure it, then move the linearised acoustics into L

(User spec, pasted 2026-10-06, verbatim below. User instruction: run "on top of what is running rn".)

## Coordinator notes (added; the user's text below wins where they differ)

- **Running jobs are untouched.** That means the E8 marches (chains e8_A/B/C) and the E8b order/slope job (25080449 and successors). Do not touch PAUSE_J10.
- **The slope is FD.** The current production code computes the slope J f(u) by one-sided finite differences with c = 1e-7 (e8_step.py:186-188). E8b has shown that this gives an O(ε Δt²) per-step error floor (an accuracy issue, not stability). State "slope = FD (c = 1e-7)" in every E9 report. Do not switch it unless the user rules.
- **Predictor preconditioner.** The predictor with L_tot is solved by GMRES. Its preconditioner becomes the C3 elimination solve of (I − (2/3)Δt(L_κ + L_ac)), replacing the energy-row CG of (I − (2/3)ΔtL_κ). This is my reading of "the predictor and A use L_tot"; list it as a deviation if you implement it differently.
- **Heat inside the elimination.** The exact heat Jacobian L_heat also acts on δρ (through T). The preconditioner factor uses L_κ (energy row, frozen κ), which keeps the scalar equation SPD: δE − θ²Δt²∇·(c²∇δE) − θΔt L_κ-term = rhs. The exact L_heat appears only in E(x), P(x), the weights and the predictor operator, all applied by products, never inverted directly. Report how the energy-row heat term enters the scalar equation, as coded.
- **Discrete symmetry.** With 6th-order central D (skew-symmetric on a periodic grid), −D·c²·D is symmetric positive semi-definite. Its null space includes the 2-cell mode. Verify this numerically in C3.
- **A3 is partly done.** The E8 gate already ran 40-vector Arnoldi on h_RK3(J − L) (report/E8_report_tables.md on ORCD). Reuse it where possible. The new parts are: the largest |Im| reported separately from the largest |Re|, and the cell region of the extreme mode.
- **Folder and rules.**
  - Everything goes in experiments/E9_sound_in_L (code/, results/, report/). E8 code is imported read-only.
  - ORCD only via `wsl ssh orcdw`. Probe once; never retry a failed login.
  - No JAX on the login node.
  - Deploys are sha-checked and atomic, with LF endings and PROVENANCE. Submit detached.
  - No commits, no pushes, delete nothing.
- **Report.** Plain English, no case or experiment IDs: name every case by words and formula.

---

## Why

The implicit-slope scheme has no stability limit of its own. The one remaining limit on Δt (accuracy set aside) is the inner linear solve: on cold sound waves the heat-only preconditioner is the identity, GMRES sees the bare eigenvalue 1 − (29/48)·i·y − y²/8 (y = frequency × Δt of the wave), and that turns indefinite past y = 2√2. With the linear WENO5 dispersion this caps the acoustic CFL (c·Δt/Δx) near 2 (set by the 4-cell sound waves); nonlinear WENO damping may push it to 3–5. No cheap preconditioner fixes this inside the present structure — it is an indefinite-Helmholtz problem.

The structural fix is to stop asking the solver to handle sound: add the linearised acoustic operator to the implicit linear part, L_tot = L_heat + L_ac. Sound then goes through E(x) like heat, each factor (I − γΔt·L_tot) reduces to a scalar SPD pressure equation, and the nonlinear remainder N carries only convective stiffness, which the solver handles in a few iterations.

This study has four parts: A measures the cap we have; B checks the scheme with sound in L in the scalar model (CPU); C derives and prototypes the operator and its factor solve (CPU, 1D); D is the GPU pilot, gated on B and C.

Conventions: double precision; numbers only; failures are results; every deviation listed. Nothing posted publicly. Queue the GPU parts detached. The marches and the slope/order jobs already running are not touched; the slope implementation (FD or exact) is whatever is current in the code — state which in every report.

---

## Part A — measure the present cap (GPU, short; no code change)

The present scheme as specified in E8 (heat-only preconditioner, A frozen at u_n, option-B weights, no top rung).

**A1. Sound-wave tests at three wavelengths.** Uniform gas at rest, κ₀ = 0, 64³, plane wave along x of amplitude 10⁻⁴ of the background, with n = 4, 8 and 16 cells per wavelength. For each n choose the multiples M so that y = (frequency × Δt) covers {0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5} (y = M·y₁ with y₁ measured at the RK3 step by one Arnoldi, or from the linear formula y₁ = (2 sin3θ − 18 sin2θ + 90 sinθ)/60 · CFL_ac,RK3, θ = 2π/n — report both). 20 steps each. Log per step: inner iterations per pass, passes, capped yes/no, amplitude ratio a_{n+1}/a_n, min p.
- Deliverable: a table y → inner iterations, for each n. The cap is the y where iterations exceed 50 or a step caps. Convert to acoustic CFL per n.
- Expected from the linear model: n = 16 passes to y ≈ 2.8; n = 4 fails earlier in CFL terms because its frequency is 1.47·CFL; nonlinear WENO damping of the n = 4 wave may move it.

**A2. Taylor–Green 64³, the present scheme, M = 2, 3, 4, 6**, 10 steps each: inner iterations per pass, passes, capped steps, ‖G‖ history. This is the cap in situ.

**A3. Acoustic extremes** (task C of E7 if done, else now): Arnoldi, 40 vectors, on h_RK3·(J − L) at the stored states of all cases, with the Ritz residual of the extreme pair and the cell region of the extreme mode; also report the largest |Im| eigenvalue separately from the largest |Re|.

---

## Part B — the scheme with sound in L, scalar model (CPU)

Model: u̇ = (λ_L + λ_N)u with L → λ_L now **complex**: z_L = x_h + i·y_ac, x_h ≤ 0 (heat), y_ac real (sound); N → λ_N with z_N the convective eigenvalue, complex, |z_N| ≤ 3. Weights unchanged (E, P, EW_{n+1}, EW_n, EW_{n−1}, option-B EW_d), evaluated at complex x.

**B1. The exponential factor and the weights on the imaginary axis.**
- Scan |R(iy)| = |P(iy)/E(iy)| for y ∈ (0, 200]: required ≤ 1 everywhere (sound damped, never amplified). Expected: max = 1 at y → 0, 0.989 at y = 2, 0.845 at 5, 0.329 at 20, 0.069 at 100.
- Scan |W_{n+1}|, |W_n|, |W_{n−1}|, |W_d| for x = iy and for x = −d + iy (d ∈ {0.5, 2, 5, 22}): required bounded, decaying. Expected at x = iy: |W_{n+1}| 0.60 (y=1), 0.28 (5), 0.06 (10), 0.02 (50); |W_d| 0.12, 0.054, 0.014, 0.0004.

**B2. Stability map.** Characteristic polynomial a ξ² − b ξ − c = 0 with
a = 1 − W_{n+1}(z_L) z_N − W_d(z_L) z_N (z_L + z_N), b = R(z_L) + W_n(z_L) z_N, c = W_{n−1}(z_L) z_N,
over x_h ∈ [−100, 0], y_ac ∈ [0, 100], z_N on the negative real axis, the imaginary axis and the sector between, |z_N| ≤ 3. Report max ρ and the Schur–Cohn margins; also |a| ≥ 1 (no pole). Expected: ρ ≤ 1 everywhere, ρ → 1 only at the origin.

**B3. The inner operator with M = E(z_L) exactly.** μ = a(z_L, z_N) over the same grid. Required: Re μ > 0 for every convective |z_N| ≤ 2 at every z_L. Expected: min Re μ at x_h = 0, z_N = 3i is −0.125 (the convective cap at |z_N| ≈ 2.8 remains — it is now a convective-CFL statement, |z_N| ≤ 2 ↔ convective CFL ≲ 1.4, inside the accuracy range); for |z_N| ≤ 2, Re μ ≥ 0.5.

**B4. Chord iteration.** Unchanged in form; nothing to redo.

**B5. Report**: the three scans, the map, and a one-line verdict: with sound in L, does the scalar model keep ρ ≤ 1 and Re μ > 0 for convective |z_N| ≤ 2? If any scan fails, stop and report where.

---

## Part C — the operator L_ac and the factor solve (derivation + 1D prototype, CPU)

**C1. Definition.** Linearise the Euler fluxes about the local state at the start of the step with the velocity set to zero in the Jacobian (gas-at-rest acoustics with the local ρ, p, T). In conserved variables (δρ, m = δ(ρu), δE), with h = (E + p)/ρ and c² = γp/ρ = (γ − 1)h, both fields frozen at u_n:

  ∂_t δρ = −∇·m
  ∂_t m  = −∇δp,  δp = (γ − 1) δE
  ∂_t δE = −∇·(h m)

Check that this propagates at c: ∂_t² m = (γ − 1)∇(∇·(h m)) → c² = (γ − 1)h. L_ac is this operator; L_tot = L_heat + L_ac, rebuilt every step. The split f = L_tot u + N is still an identity; N = f − L_tot u, Ṅ = (J − L_tot) f, the predictor and A use L_tot, all weights are polynomials in Δt·L_tot. Nothing else in the scheme changes.

**C2. Discretisation — match WENO5's dispersion.** Build ∇· and ∇ in L_ac with the **6th-order central differences**. Reason: WENO5 on smooth data is the 5th-order upwind scheme, whose symbol's imaginary part equals the 6th-order central one, (sin3θ − 9 sin2θ + 45 sinθ)/30. So J − L_tot on a smooth sound wave contains only WENO's dissipation (a real, negative eigenvalue — harmless to the solver, since a real negative z_N only makes |a| larger) and its nonlinear deviations; the dispersive part, which is what makes the solver indefinite, is removed. Do not use 2nd-order differences: at n = 4 they mis-match WENO5's frequency by 30% and leave y ≈ 0.5·CFL_ac of sound in N.

**C3. The factor solve by elimination.** For (I − θΔt·L_ac)(δρ, m, δE) = (r_ρ, r_m, r_E) (θ = γ in the preconditioner, 2/3 in the predictor):
  m = r_m − θΔt (γ − 1) ∇δE
  δE − θ²Δt² ∇·(c² ∇δE) = r_E − θΔt ∇·(h r_m)       ← scalar, symmetric positive definite
  then m from the first line, δρ = r_ρ − θΔt ∇·m.
With the heat part included, the energy row gains the existing frozen-κ conduction term; the scalar operator stays SPD. Solve it with Jacobi-preconditioned CG (or multigrid later). Verify on a 1D prototype (64–256 cells, uniform background, then the heater's radial profile for h and c²): elimination + CG against a direct solve of the full 3×3 system to 10⁻¹²; CG iterations vs θ·CFL_ac ∈ {1, 5, 20, 50}; the 2-cell (checkerboard) mode is not coupled by the central operator — report that it is handled (identity on that mode) and not amplified.

**C4. 1D prototype of the step** (production weights, option-B EW_d, the scalar elimination from C3, A with two FD products, heat-only-plus-acoustic M = E(Δt·L_tot) by five factor solves): a small-amplitude sound wave at y = 0.35 … 18 (acoustic CFL 0.9 … 46): stable, inner iterations per pass flat in y, amplitude ratio per step against |R(iy)| from B1 to 2%. Then a smooth convective test (an advected entropy spot at Mach 0.3) at convective CFL 0.5, 1, 2: inner iterations and passes.

**C5. Report**: operator definition as coded, the dispersion check (symbol of L_ac vs WENO5's linear symbol at n = 3 … 32), the elimination verification, C4 tables, and the estimated cost of one factor solve in units of L_κ applications.

---

## Part D — GPU pilot (only after B and C pass)

Settings of E8 (A frozen at u_n, option-B weights, no top rung, exact-L predictor now with L_tot, τ_P = 10⁻³, FGMRES(10), τ_in = 10⁻³, stop at 10⁻⁶‖G₀‖ or 10× floor, caps 10/100 with capped steps flagged), M_heat replaced by M = (I − γΔt(L_κ + L_ac))⁵ via five scalar SPD solves.

**D1. Sound removed from N.** Arnoldi, 40 vectors, on h_RK3·(J − L_tot) at the stored states of Taylor–Green, the blast and the weak heater: the largest |Im| eigenvalue must drop from the acoustic scale to the convective one (≈ Ma × acoustic); report before/after and the Ritz residuals.

**D2. The factor solve in 3D.** On the weak-heater and Taylor–Green states: residual of (I − γΔt·L_tot) w = r after the elimination + CG, CG iterations and cost in t_f at acoustic CFL 1, 5, 20, 50.

**D3. Sound-wave march with sound in L.** The n = 16 wave of A1 at M = 1, 2, 5, 10, 20, 50 (y = 0.35 … 18), 20 steps: stable, inner iterations per pass against M (expected flat), amplitude ratio against |R(iy)|.

**D4. Taylor–Green 64³ with sound in L**, M = 2, 4, 8, 16, 20 steps each: finite, converged, passes, inner iterations, cost per step in t_f against 3M, error against the reference (logged; not the pass criterion here). Same cells with the present scheme at M = 2 and 4 as control.

**D5. Weak heater 128³, 20×, 10 steps with sound in L**: no regression against the present scheme on the same cell — same errors to within the stopping tolerance, cost per step compared.

**D6. Shocked blast 64³, M = 1 and 2, 10 steps**: finite or not, where positivity fails; expected to bind at M ≈ 1 regardless.

---

## Report

1. Part A: the cap in acoustic CFL per wavelength and per case, measured.
2. Part B: the three scans and the map, verdict.
3. Part C: operator, dispersion match, elimination check, prototype tables, factor-solve cost.
4. Part D: before/after Arnoldi, factor-solve cost in 3D, the three marches, controls.
5. Every deviation and why.

## Don'ts

- No change to the weights, the top rung (none), the slope's placement, or A's structure.
- No 2nd-order differences in L_ac.
- No positivity clipping; no tolerance changes between runs.
- Nothing posted; no pushes; running jobs untouched.

---

## Addendum, 2026-10-06 (user: "yes add"): two logged diagnostics for Part D

These are logging only. They add no f evaluations or L applications, and change no scheme or tolerance.

1. **Checkerboard accumulation.** In D3 (the sound-wave march with sound in L) and D4 (Taylor–Green 64³ with sound in L, plus its controls):
   - Log per step the energy in the 2-cell (odd–even) mode of p and of ρ. For each direction, take the amplitude of the Nyquist mode (−1)^i: |Σ_i (−1)^i q_i| / N_cells, combined over x, y, z (RMS), normalised by the RMS of q − mean(q).
   - Log the same quantity for the RK3 reference at the same times.
   - Pass: the scheme's value does not grow step over step faster than the reference's.
2. **Low-Mach pressure fidelity.** In D5 (weak heater 128³, 20×):
   - Log per step the pressure spread s = RMS(p − mean p)/mean p for the scheme and for the RK3 reference at the same time.
   - Flag if |s_scheme − s_ref| exceeds the step's stopping tolerance in the scheme norm. That flag means the time step is distorting the Ma² pressure.
   - The comparison is against the reference, NOT against perfect uniformity. WENO/Riemann low-Mach dissipation is in f and is shared with RK3.

---

## Addendum, 2026-10-06 (user agreed): Part E, the fix for the opposite-sign instability (laptop, CPU only)

**Background.** Parts B and C found that with L_ac linearised at zero velocity, a convective z_N whose imaginary part has the opposite sign to the sound frequency y_ac gives ρ > 1. That is sound travelling against the flow, when heat is weak (x_h > −2): ρ is 2.10 for |z_N| ≤ 2, and 1.035 per step at Mach 0.3 and y = 2, confirmed in the 1D prototype. There is a second failure: WENO dissipation left in N gives Re μ ≤ 0 from acoustic CFL 8.3.

**Study two fixes, in the scalar model first, then in the 1D prototype.**

**E-a. Linearise about the local velocity.**
- L_tot = L_heat + L_euler, where L_euler is the Euler flux Jacobian about the local state INCLUDING the velocity. In 1D its eigenvalues are i(u ± c)k·σ6 and i·u·k·σ6, with the same 6th-order central differences.
- N then holds only nonlinear deviations and WENO's dissipation/dispersion error.
- **Scalar model:** z_L = x_h + i·y_L, where y_L ranges over (u ± c) and u multiples. z_N is now small (nonlinear remainder) plus WENO dissipation d·|y|, with d = d/y from the WENO5 linear symbol, taken at the actual wavenumber.
- Report:
  - max ρ and min Re μ over the grid x_h ∈ [−100, 0], y_L ∈ [−100, 100], Mach 0–0.9;
  - the dissipation-induced Re μ boundary (in acoustic CFL).
- **Factor solve:** with velocity, eliminating m gives a non-symmetric scalar equation, δE + θΔt u·∇δE − θ²Δt² ∇·(c²∇δE) + … . Derive it exactly in 1D. Solve it with GMRES or BiCGStab, preconditioned by the symmetric (CG) part. Report against θ·CFL_ac ∈ {1, 5, 20, 50} and Mach ∈ {0.05, 0.3, 0.9}:
  - accuracy against a direct solve;
  - iterations;
  - cost in L_κ applications.
- **1D prototype:** rerun the Part C4 tests, plus the Mach-0.3 counter-propagating sound wave, which grew 1.035 per step at y = 2 before.
  - Use the linear-weight WENO and the floored-momentum norm as diagnostic variants, alongside the production settings.
  - Report: stable or not, amplitude ratio against |R(iy)|, inner iterations per pass.

**E-b. Re-derive the weights, keeping L_ac at rest.**
- Find out whether any weight set satisfies BOTH the joint 4th-order conditions (as in the E7b report §7) and ρ ≤ 1 for z_L = x_h + i·y_ac with z_N = −i·Ma·y_ac (Ma ≤ 0.9, all signs). Over x_h ∈ [−100, 0], y_ac ∈ [0, 100].
- Use the free parameters left after the order conditions: higher-degree tails, and γ if needed. Keep the bounded, pole-free requirement on x ≤ 0.
- Report:
  - whether such a set exists;
  - the best margin found;
  - what it costs in accuracy (leading error coefficients) and in the real-axis/heat behaviour, compared with option B.
- If no such set exists within the weight family, say so with the obstruction.

**Report:** report/E9_partE.md. Give one verdict per option: does it remove the instability, and at what cost per step? Then a recommendation for which to take to the GPU.

**Rules:**
- Laptop only. Production weights and formulas are imported, not retyped.
- No commits, delete nothing, E8/E8b/E10 untouched.
- Plain-English report, no case IDs.
