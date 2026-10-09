# E8: Confirming the stability story of the implicit-slope scheme on the real code

## Why this study

The scheme below is, in the linear scalar model, stable for every flow eigenvalue (tested to |z_N| = 100 in every direction) at every heat eigenvalue z_L in [−100, 0]. Today's scheme has windows of 2.98 (dissipation axis) and 0.17 (advection axis) at z_L = 0 and blew up at steps 4–6 on the weak heater at 20×.

The purpose of this study is to confirm that story on the real code and to separate three things that can make a march fail:

1. the scheme itself (nonlinearity, positivity) — what we want to test;
2. the inner solve not converging (a capped solve is a different scheme) — to be kept out of the way, by staying inside the inner-solve cap and by tight tolerances;
3. code errors — caught by the gate.

Nothing in this study tries to make the scheme cheap. Cost is recorded, not optimised.

Conventions: double precision everywhere; numbers only; failures are results; every deviation from these instructions is listed in the report. Nothing is posted publicly. Queue everything detached; report once at the end, with the gate results first.

---

## 0. The scheme to implement (exact specification)

Split f(u) = Lu + N(u), L = ∂G_heat/∂u(u_n), the exact heat Jacobian at the start of the step, rebuilt every step. x := ΔtL.

### 0.1 The equation

E(x) u_{n+1} − Δt (EW_{n+1})(x) N(u_{n+1}) − Δt² (EW_d)(x) Ṅ(u_{n+1}) = F

F = P(x) u_n + Δt (EW_n)(x) N_n + Δt (EW_{n−1})(x) N_{n−1}

with

- N(u) = f(u) − L u
- Ṅ(u) = [f(u + ε f(u)) − f(u)] / ε − L f(u),  ε = 10⁻⁷ (1 + ‖u‖) / ‖f(u)‖   (finite difference; the slope)
- N_n = f_n − L u_n,  N_{n−1} = f_{n−1} − L u_{n−1}, both with this step's L
- **no top rung, no W_4 term**

### 0.2 Weights (numerators; each weight is the numerator divided by E)

E(x) = (1 − γx)⁵,  γ = 0.2780538411364523

P(x) = 1 − 0.3902692056823x − 0.1171298199749x² + 0.02969707360308x³ + 0.01143767479676x⁴

EW_{n+1} = 29/48 − 0.6274543117664x + 0.2269162520229x² − 0.01844955068984x³ + 0.001662051569492x⁴

EW_n = 5/12 − 0.2792788357009x + 0.02029165429711x²

EW_{n−1} = −1/48 + 0.01646394178505x − 0.002536456787138x²

**EW_d (new, "option B") = −1/8 + 0.1154503173769x − 0.03292788357009x² + 0.0016620515695x³**

(the x³ coefficient is γ⁵; it replaces today's −0.009775623227265; everything else is today's).

### 0.3 Residual and chord matrix

G(u) = −E(x) u + Δt (EW_{n+1}) N(u) + Δt² (EW_d) Ṅ(u) + F   (two f evaluations per residual: f(u) and f(u + ε f(u)))

A v = E(x) v − Δt (EW_{n+1}) (J v − L v) − Δt² (EW_d) (J − L) J v,  frozen at u_n for the whole step:

- J v = [f(u_n + ε_v v) − f_n] / ε_v,  ε_v = 10⁻⁷ (1 + ‖u_n‖) / ‖v‖  (finite difference, first product)
- J (J v): the same formula applied to w = J v (second product)
- the term f''[f, v] is dropped (chord)
- polynomials in x applied by Horner with L.

Outer iteration: u^{k+1} = u^k + δ^k, A δ^k = G(u^k).

### 0.4 Predictor (starting guess only)

Heat-implicit with the exact L:

(3/2 I − ΔtL) u^P = 2u_n − ½u_{n−1} + Δt (2 N̄_n − N̄_{n−1}),  N̄ = f − L u (this step's L for both history terms)

solved by GMRES (non-symmetric) to relative residual τ_P = 10⁻³, preconditioned by the energy-row CG of (I − (2/3)ΔtL_κ) as in the existing heat-implicit predictor. Start-up for the first step: as in the existing code.

### 0.5 Inner solve, preconditioner, stopping

- Preconditioner: heat-only, M = (I − γΔtL_κ)⁵, applied as five successive energy-row Jacobi-CG solves at τ_CG = 10⁻³. No flow factor.
- FGMRES(10), inner tolerance τ_in = 10⁻³, at most 100 inner iterations per pass.
- Stopping of the outer iteration: ‖G(u^k)‖ ≤ max(10⁻⁶ ‖G(u⁰)‖, 10 × floor), where floor = the smallest ‖G‖ reached when ‖G‖ stalls (log it). At most 10 passes.
- **A step that ends at any cap (10 passes or 100 inner) is flagged "capped".** The march continues, but capped steps are excluded from the stability verdict and listed separately.
- Norm: RMS over fields of (RMS over cells / max|u_{n,field}|), as before.

### 0.6 What must be logged, every step, every march

finite (yes/no); converged or capped; passes; inner iterations per pass; ‖G(u⁰)‖ absolute; final ‖G‖/‖G(u⁰)‖; floor if reached; ‖u^P − u_{n+1}‖; min ρ, min p, min T with the cell of each, for u^P and for u_{n+1}; the first non-finite cell and the stage (u^P, f(u^P), residual, Krylov solve) if any; error against the reference; the ratio error_n / error_{n−1}; cost counters (f evaluations, L applications, CG iterations, FGMRES iterations, wall time).

---

## 1. Gate (run first, short; the marches are not queued until every gate item is recorded)

**Weights.** Print the code's weight numerators to 12 digits next to Section 0.2. Confirm no W_4 term exists in the step.

**Order on a smooth problem.** On the weak heater at 128³ with κ₀ replaced by κ₀/100 (non-stiff), march 8 steps at Δt_RK3 × {1, 2, 4, 8} to the same end time; error against the tight reference scheme; report the slopes. Expected: ≥ 3.8 between consecutive pairs.

**FD products.** On one stored state of the weak heater at 128³ and one of Taylor–Green: with 5 random unit directions v, compare J_FD[v] and J_FD[J_FD[v]] against forward-mode AD with the stable WENO tangent (jax.jvp, and jvp of jvp). Report relative errors (expected ≤ 10⁻⁵) and the additivity error of A: ‖A(v+w) − Av − Aw‖/‖Av + Aw‖ (expected ≤ 10⁻⁶).

**Predictor out of the answer.** Weak heater 128³, 20×, one step from the same state, solved to ‖G‖ ≤ 10⁻⁹‖G(u⁰)‖, with (a) the exact-L predictor, (b) the explicit predictor u^P = u_n + Δt(3/2 f_n − 1/2 f_{n−1}), (c) u^P = u_n. Report ‖u_{n+1}^{(a)} − u_{n+1}^{(b)}‖, ‖u_{n+1}^{(a)} − u_{n+1}^{(c)}‖ (expected: at the solver tolerance level, about 10⁻⁹ relative) and the passes each needed.

**Three-step march.** Weak heater 128³, 20×, 3 steps: all finite, all converged, errors reported.

**Acoustic extreme per case.** If task C (Arnoldi on Δt(J − L)) has reported, take max |z_N| per case and grid at 1× from it; otherwise compute it now: Arnoldi with 40 vectors on Δt_RK3 (J − L) at the stored states of the weak heater, strong heater, Taylor–Green and the blast, with the Ritz residual of the extreme pair. Then for each case list the multiples M with M × max|z_N|(1×) ≤ 2 ("inside the cap") and ≤ 3 ("at the cap"). These lists decide which multiples below are inside the cap.

---

## 2. Stability marches (detached, overnight). Settings of Section 0 throughout; 50 steps unless stated.

### 2.1 Heaters — the case the old scheme failed

- Weak heater 128³: M = 10, 20, 30; and M = 40 if inside the cap.
- Strong heater 128³: M = 10, 20, 30.
- Weak heater 64³: M = 20, 30 (grid comparison).
- Long march: weak heater 128³ at M = 20, 200 steps (queued after the 50-step one).

Expected: all steps finite and converged, errors growing at most linearly in n (ratio error_n/error_{n−1} → 1 after the first few steps), no capped steps at M ≤ 30.

### 2.2 Taylor–Green — the wave-mode claim

- Taylor–Green 64³: M = 1, 1.5, 2 (inside the cap); M = 3 flagged "at the cap" (10 steps only, to document the cap).
- Taylor–Green 128³: M = 1, 2 (20 steps).

Expected: no growth over 50 steps at M = 1, 1.5, 2. Today's scheme grows 1.04–1.3 per step here (see controls).

### 2.3 Shocked blast — positivity, not linear stability

- Shocked blast 64³: M = 0.5, 1 (50 steps); 128³: M = 1 (10 steps).

Expected: marginal. Report the first negative p or T and the stage where it appears (u^P, f(u^P), u^k, u_{n+1}). This is the positivity limit, not a stability failure; say so in the report.

### 2.4 Controls — today's scheme on the same cells

Today's scheme (slope and top rung at u^P, constant top-rung weight 7/1440, exact-L predictor, heat-only preconditioner, same stopping rule) on: weak heater 128³ at M = 20 and 30; Taylor–Green 64³ at M = 1 and 2. Same logging. This is the comparison that shows the difference.

### 2.5 Linear wave test — the scalar prediction checked directly

A small-amplitude plane sound wave (amplitude 10⁻⁴ of the background) in a periodic box at rest, 64³, no heat conduction (κ₀ = 0), one wavelength along x with 16 cells per wavelength. March 50 steps at M = 1, 2, 3; M = 5 and 10 for 10 steps (documenting the cap). Report per step the amplitude ratio a_{n+1}/a_n and compare with the scalar prediction ρ(iy) for y = M × (measured |z_N| of the wave at 1×, from Arnoldi): 1.000 at y ≤ 1, 0.995 at 1.5, 0.979 at 2, 0.894 at 3, 0.67 at 5, 0.37 at 10. Expected: no growth at any M; ratios within 2% of the prediction where the solve converges.

### 2.6 Conduction test — the heat axis

Gas at rest, uniform pressure, Gaussian temperature bump (peak 4× background, width 6 cells), κ = κ₀T³ as in the heaters, 64³, no flow. March 50 steps at M = 20, 30, 50, 100 (M relative to the RK3 conduction-limited step). Report error against the tight reference and the per-step error ratio. Expected: finite and converged at every M; error ratio → 1.

### 2.7 Mode-family consistency

For each case and M in 2.1–2.3, take the Arnoldi spectrum of Section 1 (both Δt(J − L) and ΔtL at 1×, scaled by M), evaluate the scalar-model ρ of the new scheme on every Ritz pair, and tabulate max ρ next to the measured max per-step error ratio of the march. Expected: max ρ ≤ 1 everywhere, and no march growing where the model says ρ ≤ 1.

---

## 3. Documenting the solver cap (record, do not fix)

For every march: inner iterations per pass against the case's M × max|z_N|(1×). One table across all marches: M·|z_N| on one axis, inner iterations and capped steps on the other. Taylor–Green at M = 3 and the wave test at M = 5, 10 are the deliberate points past the cap.

---

## 4. Cost bookkeeping (secondary) and the baseline

- Per march: mean cost per step in t_f (f evaluations + 0.055 × L applications + 0.012 × L_κ applications, and wall time), against RK3's 3M t_f.
- **Split baseline, one run:** weak heater 128³, RK3 for the flow at the acoustic step (CFL 0.9) with Strang-split conduction treated implicitly on the energy row by a two-stage L-stable SDIRK (γ = 1 − 1/√2) solved by the same energy-row Jacobi-CG at τ_CG = 10⁻⁶; same end time as the 50-step M = 20 march; error against the same reference; cost per acoustic step in t_f. This is the yardstick for the heaters.

---

## 5. Report

1. Gate table (Section 1), every number.
2. Per march: finite, converged steps / total, capped steps, max and final error, max per-step error ratio, min p and min T over the march, mean cost per step, RK3 cost for the same time.
3. New scheme against the controls on the shared cells, side by side.
4. Wave test and conduction test against the scalar predictions.
5. Mode-family table (2.7).
6. Solver-cap table (Section 3).
7. Split baseline against the M = 20 heater march: error and cost.
8. Every deviation from these instructions, and why.

## Don'ts

- No positivity clipping or floors on ρ, p, T anywhere.
- No change of tolerances, caps or weights between marches; if one is needed, it is a new march with its own line in the report.
- No reading of physics into a capped step; capped steps are listed, not interpreted.
- Nothing posted publicly; no pushes.
