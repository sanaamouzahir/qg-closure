# E6b: heat-implicit predictor and constant top-rung weight — the stabilised step

Amendment to E6. Every E6 convention, definition and diagnostic applies unless changed here:
- double precision; JAX-Fluids unmodified;
- true residuals; t_f measured in the same job;
- failures are results; every job resumable;
- numbers only, no conclusions.

**Do not stop E6.** Its costs (T2) and its step-1 accuracy (T3) remain useful. Its marches use the old step and are expected to fail.

## 0. Why

- **W3 and the early E6 marches agree.** With the AB2 predictor the step is unstable: the blast and TGV are non-finite at 10–30×, and the heater grows at 10× on 64³.
- **Scalar stability model.** The test problem is u̇ = λ_L u + λ_N u, with z_L = Δtλ_L and z_N = Δtλ_N, pushed through the whole step.
  - With the AB2 predictor the growth factor is about 0.76 z_N z_L².
  - The mechanism:
    1. AB2 is explicit in the stiff heat term, so u^P ≈ 1.5|z_L| u_n.
    2. The ladder adds three more powers of L, so û⁽⁴⁾ ≈ 1.5 z_L⁵ u_n.
    3. The top-rung weight W_4 decays only like |z_L|⁻³.
  - With an exact predictor (u^P = e^z u_n), the same step is stable everywhere tested. **The weights are not the problem; the predictor is.**
- **The fix is two changes, needed together:**
  1. A predictor that is implicit in heat (SBDF2). It keeps u^P bounded as z_L → −∞.
  2. A top-rung weight that is a constant over E. It decays like |z_L|⁻⁵ and does not change the order.
- **Model evidence.** Worst growth factor over all modes, with z_L = −1.1·m·s² and z_N = i·1.1·m·s/r for s ∈ (0, 1]. Here r is the heat-to-sound stiffness ratio at the largest wavenumber, and m is the multiple of Δt_RK3.

  | step | r=3, 10× | r=3, 20× | r=3, 30× | r=10, 30× | r=30, 30× | r=500, 30× |
  |---|---|---|---|---|---|---|
  | AB2, old W_4 (E6) | 79 | 1,320 | 5,800 | 1,570 | 520 | 31 |
  | AB2, new W_4 | 1.38 | 11.2 | 25.3 | 6.7 | 2.3 | 0.999 |
  | SBDF2, old W_4 | 3.2 | 24.8 | 72.8 | 6.8 | 1.08 | 0.999 |
  | **SBDF2, new W_4 (E6b)** | 0.99973 | 0.99945 | 0.99918 | 0.99918 | 0.99918 | 0.99918 |
  | exact predictor, old W_4 | 0.99973 | 0.99945 | 0.99918 | 0.99918 | 0.99918 | 0.99918 |

- **What the model leaves out, and what E6b must therefore test:**
  - convection and viscosity;
  - modes on which heat and N do not act together;
  - positivity of u^P near shocks. The predictor is still explicit in acoustics.

## 1. Execution

- **Gate** (Section 3): start it as soon as it can run without stopping or slowing E6.
- **If the gate passes,** queue Sections 4–5 **detached, to run unattended overnight**:
  - each job resumable;
  - each result written as soon as it is measured;
  - the status file and the report regenerated after every group;
  - the stop file honoured;
  - no interim reports.
- **If the gate fails,** record which check failed and do not queue the rest.
- **Order after the gate:** S1 (stability marches), then T1, A1, T2, T3, P1, and then T4–T6 as in E6.

## 2. The two changes (everything else exactly as in E6, Section 2)

### 2.1 Predictor: SBDF2, implicit in heat only

- **Formula:**

  ( (3/2) I − Δt L_κ ) u^P = 2 u_n − (1/2) u_{n−1} + Δt ( 2 N̄_n − N̄_{n−1} ),

  with N̄_n = f_n − L_κ u_n and N̄_{n−1} = f_{n−1} − L_κ u_{n−1}.
- **L_κ** is the frozen-κ energy-row heat operator at u_n (κ evaluated at T_n), the same operator used in each factor of M_heat. Use L_κ here even when the main L is the exact heat Jacobian. The predictor only needs to be second order and bounded:
  - the split f = L_κ u + N̄ is an identity, so the predictor stays consistent;
  - L_κ holds the stiff, second-derivative part of the heat Jacobian.
- **Derivation:** BDF2 applied to u̇ = L_κ u + N̄, with N̄ extrapolated linearly to t_{n+1}.
  - The local error is O(Δt³), the same as AB2.
  - It uses the same stored levels u_n, u_{n−1}, f_n, f_{n−1}, so no new history is needed.
- **How to solve it:** divide by 3/2.
  - The system becomes ( I − (2/3) Δt L_κ ) u^P = (2/3) × (right side).
  - This is exactly one M_heat factor solve, with γ replaced by 2/3 and the same right-side handling: energy row by Jacobi-preconditioned CG, other rows passed through.
  - CG tolerance τ_P = 10⁻⁶ by default (swept in P1).
- **After the solve,** as before: f^P = f(u^P) and N^P = f^P − L u^P, with the **main** L.

### 2.2 Top-rung weight: constant over E

- **The new term** in F, already multiplied through by E(ΔtL):

  Δt⁵ (7/1440) N̂⁽⁴⁾ (replaces Δt⁵ (EW_4)(ΔtL) N̂⁽⁴⁾).

  So the weight is W_4 = (7/1440)/E(ΔtL), and no polynomial in L is applied to N̂⁽⁴⁾.
- **Order unchanged:** the dropped numerator terms are Δt⁵(ΔtL)^k with k = 1, 2, which is O(Δt⁶) per step. The step's local error is already O(Δt⁵).
- **Error estimate:** e_est = ‖Δt⁵ (7/1440) N̂⁽⁴⁾‖, in the E6 norm.

### 2.3 Unchanged

- The slope Ṅ^P (FD of f at u^P).
- The Hermite rungs (they use N^P with the main L).
- The ladder û⁽¹⁾ to û⁽⁴⁾ and the top rung N̂⁽⁴⁾ = J_FD[û⁽⁴⁾] − L û⁽⁴⁾ (R = 0).
- All other weights.
- The matrix A, the residual G, the preconditioner, and the outer loop and its stopping rule (η = 0.1, at least one solve).

## 3. Gate (run first)

### W3b Scalar stability of the new step

- **Model** (Δt = 1, scalar):
  - u_n and u_{n−1} are the two history values; z = z_L + z_N.
  - Predictor: u^P = (2u_n − ½u_{n−1} + 2z_N u_n − z_N u_{n−1}) / (3/2 − z_L).
  - N^P = z_N u^P; Ṅ^P = z_N z u^P.
  - N⁽²⁾ = −(7/2)N^P + 4z_N u_n − ½z_N u_{n−1} + 3Ṅ^P.
  - N⁽³⁾ = −(9/2)N^P + 6z_N u_n − (3/2)z_N u_{n−1} + 3Ṅ^P.
  - Ladder: û⁽²⁾ = z²u^P, û⁽³⁾ = z_L û⁽²⁾ + N⁽²⁾, û⁽⁴⁾ = z_L û⁽³⁾ + N⁽³⁾.
  - Top rung: N̂⁽⁴⁾ = z_N û⁽⁴⁾.
  - Step: [E(z_L) − (EW_{n+1})(z_L) z_N] u_{n+1} = (EW_d)(z_L)Ṅ^P + (7/1440)N̂⁽⁴⁾ + P(z_L)u_n + (EW_n)(z_L) z_N u_n + (EW_{n−1})(z_L) z_N u_{n−1}.
  - This gives u_{n+1} = a u_n + b u_{n−1}, and ρ = max|ξ| over the roots of ξ² − aξ − b.
- **(a) Reproduce the table in Section 0** to 3 digits, for all five rows (the old-step rows check the implementation).
- **(b) Measured spectra.** Repeat with each case's measured spectra at 10×, 20× and 30× on 64³ and 128³:
  - the eigenvalues of L (or L_κ);
  - the extreme Ritz values of J_E, including convection and viscosity, from E2/E6.
  - Report ρ per case, multiple and grid, for the old and the new step.
- **(c) Window map.** Tabulate the largest stable |z_N| on the imaginary and negative real axes for z_L ∈ {0, −1, −11, −100, −10⁴}.
  - Expected for the new step: 0.05/2.98, 2.10/4.24, 10.2/14.9, >40/>40, >40/>40.
- **Pass:** (a) reproduces, and every case in (b) has ρ ≤ 1 at every multiple, or ρ ≤ 1 + 10⁻³ with the mode identified.

### W0b The new weight
- Tabulate (7/1440)/E(z) against the exact W_4 for z ∈ [−1000, 0].
- Expected: equal at z = 0; at z = −22, 2.66×10⁻⁷ against 1.26×10⁻⁵ exact. The difference is O(Δt⁶) and intended.
- Report only.

### W1b Consistency
- As in E6 W1 (Δt → 0, A ≈ I, agreement with RK3), for the new step.

### W2b Order
- As in E6 W2 (TGV and heater, 64³, Δt_RK3 × {1, 2, 4, 8}, tight solve).
- Expected local order 5.
- Report next to E6's W2 numbers.

### P0 Predictor boundedness and positivity (single step, every case, 64³ and 128³, 10×, 20× and 30×)
- For AB2 and for SBDF2, from the same history, report:
  - ‖u^P‖/‖u_n‖;
  - ‖u^P − u_ref(t_{n+1})‖;
  - min ρ, min p and min T of u^P, and the fraction of cells where any is negative, with locations;
  - whether f(u^P) is finite;
  - the predictor CG iterations.
- **Pass:** for SBDF2, ‖u^P‖/‖u_n‖ does not grow with the multiple beyond the reference's own change.
- Positivity is reported, not part of the gate. If the blast's u^P is not positive, its marches still run and are flagged as "expected to fail on positivity".

**The gate passes** if W3b, W1b and P0 pass. W0b and W2b are reported only.

## 4. Tests on the new step

### S1 Stability marches (new)
- 50 steps at 20× on all three cases at 64³, plus 50 steps at 30× on the heater at 64³.
- Record per step: ‖u‖, the error against RK3, m, e_est, and min ρ, p and T.
- Flag any growth faster than the reference's own change.

### T1 Baseline marches
- As in E6 T1: three cases, 64³ and 128³, 10×, 20× and 30×, 10 steps each.

### A1 Ablation (new; confirms that both changes are needed)
- 10-step marches at 64³, at 10× and 20×, on all three cases, for:
  - (i) SBDF2 with the old W_4;
  - (ii) AB2 with the new W_4.
- Compare with T1 (both changes) and E6 T1 (neither change).

### T2 Costs
- As in E6 T2, adding the predictor solve as its own part: CG iterations and time in t_f.
- Report the cost per step next to E6's old step.

### T3 Accuracy
- As in E6 T3, adding:
  - predictor error, AB2 against SBDF2, at 1×, 2×, 10× and 20×;
  - step error of the old and new step at 1× and 2×, where both are stable. This shows whether the change costs accuracy.
- Use the AD time derivatives for the true N⁽ᵏ⁾, as agreed for E6.

### P1 Predictor tolerance sweep
- τ_P ∈ {10⁻³, 10⁻⁶, 10⁻¹⁰}, at 20× on 64³, all three cases, 10 steps.
- Record the predictor CG iterations, the outer count m, the inner counts and the step error.

### T4–T6
- As in E6 (preconditioner attribution, tolerance sweeps, choice of L), on the new step.

## 5. Diagnostics

Record everything in E6 Section 6, and additionally, at every step:
