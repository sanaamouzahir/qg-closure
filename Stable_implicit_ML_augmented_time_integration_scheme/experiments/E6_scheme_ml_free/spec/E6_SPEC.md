# E6: cost, accuracy and iteration counts of the new scheme (ML-free)

Supersedes the paused E5d/E5e/E5f production. Same conventions as E5:
- double precision, the same JAX-Fluids commit, JAX-Fluids unmodified;
- true residuals only, never a solver's internal estimate;
- costs in t_f (one evaluation of f), measured in the same job;
- failures are results;
- every job resumable;
- numbers only, no conclusions;
- plain-English case names next to the labels.

## 0. Why this study, and what we will eventually build

**The target scheme.** We want an ML-augmented, 4th-order, linearly implicit step for 3D compressible Navier–Stokes with heat conduction (κ = κ₀T³). It should run at 10–30× the RK3 step at a cost per step of order 10 t_f.
- One network pass per step, at the predictor state u^P, gives three things:
  - a Jacobian action J^ML(u^P)[v] ≈ f′(u^P)[v];
  - the remainder R^ML of the top rung;
  - local Jacobian blocks B^ML_d for the flow preconditioner.
- Everything else is exact or a finite difference of the true f:
  - the heat operator L;
  - the stored history;
  - the slope Ṅ^P (an FD of f);
  - the residual G, which always uses the true f.
- The network therefore appears only where its error either costs iterations (the matrix A and the preconditioner) or enters at order Δt⁵ (the top rung). The order of the converged step does not depend on it.

**This study is the same scheme without the network.**
- J^ML(u^P)[v] is replaced by the FD product J_FD[v] = (f(u^P + εv) − f(u^P))/ε.
- R^ML = 0.
- B^ML_d is replaced by Rusanov blocks.
- The study measures, on three representative cases:
  - (1) the cost and the accuracy of each part of the step;
  - (2) the number of inner (Krylov) and outer (correction) iterations.
- These numbers decide where the network must save cost, and whether a matrix frozen at u^P (which is what the network will give) converges in few outer iterations.

**What changed since E5d/E5e, and why the old marches are void**
1. **Weights.** Each N-weight is now a bounded rational function P_m(ΔtL)/E(ΔtL), with E(x) = (1 − γx)⁵.
   - The old weights (polynomial × P/E) grew like |z|³: 315.6 against an exact 0.045 at z = −22.
   - That was the main cause of the blow-ups.
2. **Stopping rule.**
   - At least one solve.
   - Stop on the true residual against the scheme's own error estimate (Section 2.9).
   - The old rule could accept δ = 0, i.e. the explicit predictor.
3. **Preconditioner.**
   - Heat: (I − γΔtL)⁵ by five energy-row CG solves. This replaces ADI heat, which had a 139% splitting error on the clouds and 34% on the heater.
   - Flow: directional Rusanov line solves. HLLC is dropped because it failed its check.
4. **No exact Jacobian product anywhere in the step.** The slope, the top rung and A·v all use FD products of f (1.03 t_f against 2.47 t_f in the E5f smoke test). The exact JVP (stable WENO tangent) is used only as a reference in the accuracy checks.
5. **The iteration.** A chord iteration: A is frozen at u^P, the residual uses the true f, and δ = Zy (no extra M⁻¹ application).

## 1. Execution and approved fixes

- **Approved before the restart:**
  - the missing folder that crashed the old-scheme comparison;
  - the status-list crash;
  - the out-of-memory failures at 128³;
  - reports refreshing in the middle of a job.
- **The NaN on the blast at 64³:** diagnose it on the new scheme (Section 4, P-diagnostics). Do not patch it silently.
- **Stopping rule:** use the rule of Section 2.9. The agents' fixed-floor proposal is run only as the "tight" reference variant (Section 5, T3).
- **Order of work:**
  - Section 3 (weight and implementation gate) first.
  - Remove the pause only if the gate passes.
  - Then queue everything else, **detached, to run unattended overnight**:
    - Section 5, T1 first, then T2–T6;
    - each job resumable;
    - each result written as soon as it is measured;
    - a status file updated as jobs finish (job, state, start and end time);
    - do not stop for interim reports.
- **If the gate fails,** record which check failed and do not queue the rest.

## 2. The scheme to implement (ML-free)

Notation:
- x stands for ΔtL.
- A polynomial in ΔtL is applied to a vector by Horner's rule, one application of L per degree.
- "(EW_m)(ΔtL)" is the numerator polynomial in the table of Section 2.7, applied as one polynomial. It is never a product of two applications.
- Nothing is ever divided by E.

### 2.1 Split
- u̇ = f(u).
- L = ∂G_heat/∂u at u_n: the heat Jacobian, applied as a heat JVP, frozen for the step.
- N(u) = f(u) − Lu.
- The split is an identity, so any fixed linear L keeps the scheme consistent. L only affects stability and cost.

### 2.2 Stored history (two levels)
- u_n, u_{n−1}, f_n = f(u_n), f_{n−1} = f(u_{n−1}).
- N_n = f_n − Lu_n and N_{n−1} = f_{n−1} − Lu_{n−1}, both with the same L at u_n.
- Start every run from two levels taken from the RK3-marched reference, at t₀ − Δt and t₀.

### 2.3 Predictor
- u^P = u_n + Δt( (3/2) f_n − (1/2) f_{n−1} ). This is AB2, with local error O(Δt³).
- f^P = f(u^P).
- N^P = f^P − Lu^P.

### 2.4 Slope at u^P (FD of f, never a JVP)
- Ṅ^P = ( f(u^P + ε f^P) − f^P ) / ε − L f^P.
- ε = 10⁻⁷ (1 + ‖u^P‖) / ‖f^P‖, with norms over all cells and fields.
- Justification: Ṅ = f′(u)[u̇] − Lu̇ with u̇ = f. The one-sided FD of f along f^P gives f′(u^P)[f^P] to O(ε).

### 2.5 Hermite rungs (cubic through N^P, Ṅ^P, N_n, N_{n−1}, derivatives at t_{n+1})
- N⁽²⁾_FD = ( −(7/2) N^P + 4 N_n − (1/2) N_{n−1} ) / Δt² + 3 Ṅ^P / Δt.
  - Error: −(1/6) Δt² N⁽⁴⁾.
- N⁽³⁾_FD = ( −(9/2) N^P + 6 N_n − (3/2) N_{n−1} ) / Δt³ + 3 Ṅ^P / Δt².
  - Error: −(3/4) Δt N⁽⁴⁾.
- Derivation: fit p(s) = N^P + Ṅ^P s + c s² + d s³ with p(−Δt) = N_n and p(−2Δt) = N_{n−1}. Then N⁽²⁾ = 2c and N⁽³⁾ = 6d.
- **Time-derivative ladder** (from u̇ = Lu + N):
  - û⁽¹⁾ = f^P;
  - û⁽²⁾ = L f^P + Ṅ^P;
  - û⁽³⁾ = L û⁽²⁾ + N⁽²⁾_FD;
  - û⁽⁴⁾ = L û⁽³⁾ + N⁽³⁾_FD.

### 2.6 Top rung (ML-free stand-in)
- N̂⁽⁴⁾ = J_FD[û⁽⁴⁾] − L û⁽⁴⁾ + R, with R = 0 in this study.
- J_FD[v] = ( f(u^P + ε_v v) − f^P ) / ε_v, with ε_v = 10⁻⁷ (1 + ‖u^P‖) / ‖v‖.
- In the target scheme, J_FD becomes J^ML(u^P) and R becomes R^ML(u^P, û⁽¹⁾, û⁽²⁾, û⁽³⁾). R holds the higher Fréchet-derivative terms of d⁴N/dt⁴.

### 2.7 Weights

**Derivation.** Start from variation of constants:

u_{n+1} = e^{ΔtL} u_n + ∫₀^Δt e^{sL} N(t_{n+1} − s) ds.

- Expand N(t_{n+1} − s) in the rungs at t_{n+1}.
- This gives the exact weights ψ_m(x) = ∫₀¹ e^{θx} θ^m/m! dθ.
- Replace e^x by P(x)/E(x) and each ψ_m by P_m(x)/E(x). P_m is the Taylor polynomial of E·ψ_m, truncated at degree 4 − m.
- Substitute the Hermite rungs (including their N⁽⁴⁾ error terms) and collect the terms by stored quantity.
- γ = 0.2780538411364523 is the root that makes P/E agree with e^x to order 5.
- Properties:
  - |P/E| ≤ 1 for x ≤ 0, and P/E → 0 as x → −∞;
  - every weight is bounded as x → −∞.

**Coefficients** (constant term first; x = ΔtL):

| polynomial | x⁰ | x¹ | x² | x³ | x⁴ | x⁵ |
|---|---|---|---|---|---|---|
| E(x) = (1−γx)⁵ | 1 | −1.390269205682 | +0.7731393857074 | −0.2149743759298 | +0.02988722548660 | −0.001662051569492 |
| P(x) | 1 | −0.3902692056823 | −0.1171298199749 | +0.02969707360308 | +0.01143767479676 | |
| (EW_{n+1})(x) | 29/48 | −0.6274543117664 | +0.2269162520229 | −0.01844955068984 | +0.001662051569492 | |
| (EW_n)(x) | 5/12 | −0.2792788357009 | +0.02029165429711 | | | |
| (EW_{n−1})(x) | −1/48 | +0.01646394178505 | −0.002536456787138 | | | |
| (EW_d)(x) | −1/8 | +0.1154503173769 | −0.03292788357009 | −0.009775623227265 | | |
| (EW_4)(x) | 7/1440 | +0.0006606569641745 | +0.0008454855957127 | | | |

**Checks:**
- At L = 0 the weights are 29/48, 5/12, −1/48, −1/8 and 7/1440.
- The first three sum to 1.
- Re-derive these coefficients independently (symbolic, ≥ 30 digits) and confirm them to 12 digits before use.

### 2.8 The equation for u_{n+1}

E(ΔtL) u_{n+1} − Δt (EW_{n+1})(ΔtL) ( f(u_{n+1}) − L u_{n+1} )
 = Δt² (EW_d)(ΔtL) Ṅ^P + Δt⁵ (EW_4)(ΔtL) N̂⁽⁴⁾ + P(ΔtL) u_n + Δt (EW_n)(ΔtL) N_n + Δt (EW_{n−1})(ΔtL) N_{n−1}.

**Fixed part** (it does not change during the iteration; compute it once per step):

F = Δt² (EW_d)(ΔtL) Ṅ^P + Δt⁵ (EW_4)(ΔtL) N̂⁽⁴⁾ + P(ΔtL) u_n + Δt (EW_n)(ΔtL) N_n + Δt (EW_{n−1})(ΔtL) N_{n−1}.

### 2.9 Correction loop

- **Residual** (sign convention A δ = G), with the true f:

  G(u^k) = − E(ΔtL) u^k + Δt (EW_{n+1})(ΔtL) ( f(u^k) − L u^k ) + F.

  G(u^k) = 0 is exactly the equation of Section 2.8.
- **Matrix** (frozen at u^P for the whole step):

  A v = E(ΔtL) v − Δt (EW_{n+1})(ΔtL) ( J_FD[v] − L v ).

  J_FD[v] uses the base point u^P and f^P, as in Section 2.6.
- **Derivation:** set u_{n+1} = u^k + δ and use f(u^k + δ) ≈ f(u^k) + J[δ]. The terms linear in δ form A δ, and the terms in u^k go to the right-hand side.
- **Loop:**
  1. Start from u^{(0)} = u^P and f(u^{(0)}) = f^P.
  2. Compute G(u^{(0)}).
  3. For k = 0, 1, …: solve A δ = G(u^k) with right-preconditioned FGMRES (Section 2.10), restart 10, relative tolerance τ_in (default 10⁻²), at most 100 iterations. Recover δ = Zy.
  4. Set u^{k+1} = u^k + δ. Evaluate f(u^{k+1}) with the true f, then G(u^{k+1}).
  5. **Stop** when k + 1 ≥ 1 **and** ‖G(u^{k+1})‖ ≤ min( η e_est , 0.1 ‖G(u^{(0)})‖ ).
     - η = 0.1.
     - e_est = ‖Δt⁵ (EW_4)(ΔtL) N̂⁽⁴⁾‖, the top-rung term of F. This is the size of the scheme's own truncation error, in the same scaling as G.
  6. Cap at 10 outer iterations. If the cap is hit, accept the last iterate, flag the step "not converged" and continue the march.
  7. Accept: u_{n+1} = u^{k+1}. Store f(u_{n+1}) (already computed) and drop level n − 1.
- **Norm** for G, e_est and all reported errors: the RMS over cells of each field divided by its max |·| at u_n, then the RMS over fields. Use the same norm everywhere.

### 2.10 Preconditioner (built once per step)

M⁻¹ v = M_heat⁻¹ ( M_flow⁻¹ v ).

- **M_heat = (I − γΔtL)⁵.**
  - Five successive solves with (I − γΔtL).
  - Each solve is on the energy row only, with unknown ρc_vT and κ frozen at u_n, using the same operator and Jacobi-preconditioned CG as the tolerance study.
  - Linear solve only; no Picard loop.
  - CG tolerance τ_CG (default 10⁻³).
  - The other rows pass through unchanged.
- **M_flow = Π_{d=x,y,z} ( I − (29/48) Δt B_d ).**
  - B_d is the local Rusanov flux Jacobian in direction d, at u^P: 5×5 blocks per cell, with the spectral radius frozen at u^P.
  - Each factor is a set of cyclic block-tridiagonal line solves, one per grid line in direction d (the box is periodic).
  - Justification: at L = 0 the leading part of A is I − (29/48)Δt f′, and the factored product approximates it with an O(Δt²) splitting error.
  - In the target scheme, B_d becomes B^ML_d.

## 3. Gate: weights and implementation (run first)

- **W0 Weights.** For z ∈ [−1000, 0] (200 log-spaced points plus z = −0.1, −1, −5, −22, −100), tabulate each rational weight against its exact counterpart, built the same way with the exact ψ_m.
  - Expected values (rational / exact):

    | z | W_{n+1} | W_n | W_{n−1} | W_d | W_4 | P/E vs e^z |
    |---|---|---|---|---|---|---|
    | −1 | 0.434 / 0.437 | 0.210 / 0.207 | −0.0117 / −0.0117 | −0.0773 / −0.0803 | 0.00148 / 0.0028 | 0.368 / 0.368 |
    | −22 | 0.0389 / 0.0451 | 8.97e−4 / 3.5e−4 | −8.8e−5 / −4.1e−5 | 4.7e−3 / −1.8e−3 | 2.2e−5 / 1.3e−5 | 0.127 / 2.8e−10 |
    | −1000 | 9.93e−4 / 1.0e−3 | 1.2e−8 / 4.0e−9 | −1.5e−9 / −5.0e−10 | 5.8e−6 / −1.0e−6 | 5.0e−10 / 1.7e−10 | 0.0067 / 0 |

  - **Pass:** every weight stays bounded (no growth with |z|), and the values agree with the table to 3 digits.
- **W1 Consistency.**
  - At Δt = 10⁻³ Δt_RK3 on one 64³ state: A ≈ I, so FGMRES converges in 1–2 iterations, and u_{n+1} agrees with one RK3 step of the same Δt to within the expected local truncation difference (of order Δt⁴ or smaller, relative).
  - With the heat term switched off (L = 0), the weights reduce to the L = 0 values above.
- **W2 Order** (single steps, smooth cases only: TGV and heater, at 64³).
  - Δt = Δt_RK3 × {1, 2, 4, 8}.
  - Solve tight (‖G‖ ≤ 10⁻¹⁰ ‖G(u^{(0)})‖).
  - Error against the RK3 reference.
  - Report the observed local order between consecutive Δt. The expected local order is 5 (global 4), apart from the R = 0 error, which is itself of local order 5.
- **Pass** requires W0 and W1. W2 is reported but is not part of the gate.

## 4. Cases, grids, steps

- **Cases** (three different regimes):
  - **Taylor–Green vortex (TGV_k2):** smooth and vortical; stiffness from the flow nonlinearity.
  - **Heater (Q1, the E3 heater, t ≈ 0.6):** heat-stiff and smooth; where E3 measured the 124× accuracy gain.
  - **Blast (B2, the baseline blast, t = 0.5):** a shock plus heat.
- **Grids:** 64³ and 128³ (after the memory fix).
- **Step sizes:** Δt = 10×, 20× and 30× Δt_RK3.
- **March length:** 10 steps.
  - This measures iterations and per-part accuracy; it is not a stability test.
  - One exception: a 50-step march at 20×, heater, 64³, with the baseline configuration.
- **Reference:** RK3 at Δt_RK3, marched from the same state to each t_{n+1}.

## 5. Tests

The baseline configuration is: Section 2 as written, τ_in = 10⁻², τ_CG = 10⁻³, η = 0.1, both preconditioner factors.

### T1 Baseline marches (iterations)
- Every case, both grids, 10×, 20× and 30×: 18 marches of 10 steps, plus the 50-step march.
- **Why:** this measures the outer count m and the inner counts on the configuration we intend to keep.

### T2 Cost of each part (isolated timings, both grids, mean of 10 repeats after a warm-up, in t_f)

| part | what to time |
|---|---|
| history update | N_n, plus L applied to u_n and u_{n−1} |
| predictor | u^P, f^P, N^P |
| slope | Ṅ^P (one f, one L) |
| rungs and ladder | N⁽²⁾_FD, N⁽³⁾_FD, û⁽²⁾ to û⁽⁴⁾ |
| top rung | J_FD[û⁽⁴⁾] − L û⁽⁴⁾ |
| fixed part F | all polynomials in ΔtL (Horner) |
| one A·v | J_FD[v], plus the two polynomials |
| one M_heat⁻¹ | five CG solves; report the CG iterations per factor |
| one M_flow⁻¹ | three directional line solves |
| preconditioner build | B_d at u^P, line factorisations |
| one G evaluation | true f, plus the polynomials |
| FGMRES bookkeeping per iteration | orthogonalisation, Z storage |

- Also report the full step time split by phase inside the T1 marches. Check that the isolated parts add up to the measured step.
- **Why:** this tells us which parts dominate, and so where the network must save cost.

### T3 Accuracy of each part (at step 1 and step 10 of each T1 march)
- **Predictor:** ‖u^P − u_ref(t_{n+1})‖.
- **Slope:** Ṅ^P (FD) against f′(u^P)[f^P] − L f^P with the exact JVP (stable tangent). Repeat with ε ∈ {10⁻⁶, 10⁻⁷, 10⁻⁸}.
- **Rungs:** N⁽²⁾_FD and N⁽³⁾_FD against the true time derivatives of N along the reference at t_{n+1}. Take the true derivatives from a 7-point centred difference of N(u_ref) at spacing Δt_RK3.
- **Top rung:**
  - J_FD[û⁽⁴⁾] against the exact JVP [û⁽⁴⁾];
  - N̂⁽⁴⁾ (R = 0) against the true N⁽⁴⁾. This difference measures the size of the missing R, which is what R^ML must supply.
- **A·v:** J_FD[v] against the exact JVP, for v = δ and for the first three Krylov vectors.
- **M_heat⁻¹:** τ_CG = 10⁻³ against τ_CG = 10⁻¹⁰.
- **Tight reference step:** the same step solved to ‖G‖ ≤ 10⁻¹⁰ ‖G(u^{(0)})‖ (this is the agents' fixed-floor rule, made tight). Report:
  - the solve error ‖u_{n+1} − u_{n+1}^{tight}‖;
  - the scheme error ‖u_{n+1}^{tight} − u_ref‖.
- **Swap test (contribution to the step error):** replace one part at a time by its exact counterpart, redo the step, and report the change in u_{n+1}. Parts: slope (exact JVP), top-rung J (exact JVP), A·v (exact JVP), M_heat (tight CG).
- **Why:** this shows which approximations cost accuracy, and how large the network's errors are allowed to be.

### T4 Preconditioner attribution (64³, all cases, 10×, 20× and 30×, 10 steps)
- Variants: none / heat only / flow only / both (= T1).
- Cap the inner iterations at 300 per solve, and record a "cap hit".
- **Why:** this shows what each factor buys in iterations.

### T5 Tolerance sweeps (64³, all cases, 20×, 10 steps)
- τ_CG ∈ {10⁻¹, 10⁻², 10⁻³, 10⁻⁶}.
- τ_in ∈ {10⁻¹, 10⁻², 10⁻⁴}.
- η ∈ {0.1, 0.01}.
- One factor at a time; the others at baseline.
- **Why:** looser inner solves are cheaper, but may cost outer iterations or accuracy.

### T6 Choice of L (64³, all cases, 20×, 10 steps)
- L = the exact heat Jacobian (baseline), against L = the frozen-κ energy-row operator (0.012 t_f per application instead of 0.055).
- Run W0 and W1 first for this L.
- **Why:** L is applied many times per step, and any fixed linear L keeps the scheme consistent (Section 2.1). The cheaper L also makes M_heat an exact inverse of E(ΔtL).

## 6. Diagnostics to record at every step of every march

- **Outer loop:**
  - m (the number of outer iterations);
  - ‖G(u^k)‖ for every k;
  - the contraction ratio ‖G(u^{k+1})‖ / ‖G(u^k)‖;
  - which stopping criterion fired (η e_est or 0.1‖G(u^{(0)})‖), or "cap hit".
- **Inner loop:** per outer iteration:
  - the FGMRES iterations and restarts;
  - the residual history;
  - the CG iterations for each of the five M_heat factors, for each M⁻¹ application.
- **Error estimate:**
  - e_est;
  - the actual error ‖u_{n+1} − u_ref‖;
  - their ratio.
- **Distances:**
  - ‖u_{n+1} − u^P‖ (the predictor's distance; it sets m);
  - ‖δ‖ per outer iteration.
- **Linearisation error:** ‖f(u^{k+1}) − f(u^k) − J_FD[δ]‖ / ‖f(u^{k+1}) − f(u^k)‖.
- **Size of each term of F:** the five terms separately, and the iteration-dependent terms of G at u^{(0)}.
- **Physical checks:**
  - mass and total energy drift (periodic box, so it should be at round-off);
  - the minimum ρ, p and T, and where they occur;
  - for any non-finite value: the step, the field, the location and the phase of the step where it first appears.
- **Resources:** time per phase and peak memory per job.

## 7. Report

Numbers only:
- **Gate:** the W0 table, the W1 result, and the W2 orders.
- **T1:** per case × grid × multiple — m per step, inner counts per step, cost per step in t_f, cost per unit simulated time against RK3, and the step error.
- **T2:** the cost table, and the sum check.
- **T3:** the accuracy table per part, the solve/scheme error split, and the swap-test table.
- **T4–T6:** iterations, cost and step error per variant.
- The 50-step march: error and ‖u‖ per step.
- Every failure, cap hit and deviation from these instructions, with the reason.

## 8. What not to do

- No learned component. R = 0. The FD product stands in for J^ML.
- No exact JVP inside the step. The exact JVP appears only in the T3 reference checks.
- Do not reconstruct f(u_{n+1}) from Jacobian products. f is always evaluated exactly.
- Do not add history levels.
- Do not divide by E. Apply the numerator polynomials of Section 2.7.
- Do not stop on FGMRES's internal residual estimate. The outer test uses the true G.
- Do not accept a step with zero solves.
- Do not modify JAX-Fluids.
- No conclusions in the report.
