# Fixing the opposite-sign instability: two options (laptop, CPU)

Date: 2026-10-06. Double precision throughout. The slope in the production code is a finite difference (c = 1e-7), and the 1D prototype copies that.
The production weights and step formulas are imported from the production modules, never retyped. Where new weights were tested, they were substituted into the imported module at run time; no file was edited.
Code is in `code/partE/` and numbers in `results/partE/*.json`. The 1D tables are in `results/partE/tables_E.md`.

Recap of the problem. With the acoustic operator linearised at zero velocity, a convective eigenvalue whose imaginary part has the opposite sign to the sound frequency gives ρ > 1. That is sound travelling against a flow, with weak heat. Separately, the WENO5 dissipation left in N makes Re μ ≤ 0 from acoustic CFL 8.3.

## Verdicts

- **Option 1: linearise about the local velocity.**
  - It removes the opposite-sign instability: ρ ≤ 1 everywhere in the scalar model when N holds only WENO's dissipation. In 1D, the sound wave against a Mach-0.3 flow now decays at the predicted rate (0.9976 per step at y = 2, where it grew 1.035 before).
  - It does not move the dissipation limit; it makes it worse with Mach number. The limit sits at acoustic CFL 8.3/(1 + Ma): 6.4 at Mach 0.3, 4.4 at Mach 0.9.
  - A remaining imaginary part in N (WENO5-Z nonlinear dispersion) still gives mild growth: 1.0009 per step for |δ| = 0.1, 1.27 for |δ| = 1.
  - **Cost:** the factor solve becomes a non-symmetric problem that contains implicit advection. Relative to today's acoustic factor:
    - 2–5× at low Mach number (0.05) or where the local Mach number is small (the heater core);
    - about 20× at Mach 0.3 with θ·CFL = 5, and about 60× at θ·CFL = 20;
    - at Mach 0.9 it does not converge for θ·CFL ≥ 5 with either preconditioner tried.
- **Option 2: re-derive the weights, keeping the acoustic operator at rest.**
  - **The full target is not reachable.** No admissible weight set was found with ρ ≤ 1 on the whole line z_N = −i·Ma·y, |Ma| ≤ 0.9, y ≤ 100.
  - The obstruction is a **pole of the amplification factor** (a zero of the step's leading coefficient a) on that line. Option B has one, at y = 5.37, Ma = 0.66; the exact ψ-weights have 15. Every searched set either keeps a pole (moved to larger y) or trades it for instability elsewhere.
  - **The relaxed target is reachable.** The inner solve already caps |z_N| at about 2, and within that cap the target can be met. A new set of degree-4 numerators, with the same γ, E, P and R(z), gives ρ ≤ 1 on the whole original box with |z_N| ≤ 2 (dense check: max ρ = 1 − 1e-14) and min Re μ = 0.29. It also moves the dissipation limit from acoustic CFL 8.3 to **15.6**.
  - **Cost:** nothing per step (the same operations; only coefficients change). In accuracy it is the same order. The local error is 0.96–2.1× option B's, the order conditions are met with no spare order, and the weights sit farther from the exact ones on the heat axis.
- **Recommendation for the GPU: take option 2 (the relaxed refit).** It is free per step, keeps the symmetric factor solve, removes the instability inside the convective cap, and doubles the dissipation limit. Keep option 1 as the route for high-Mach flow, where the Doppler shift exceeds the cap. It needs an advection preconditioner first (line or ADI solves, or FFT on periodic boxes).
- **Not fixed by either option:** the at-rest solver issues found earlier. These are the finite-difference product through WENO5-Z near flat states, and the production norm scaling momentum by a near-zero field. With the WENO5-Z flux, every march still fails beyond y ≈ 1.

## Option 1: L = Euler flux Jacobian including the velocity

### Scalar model

Each characteristic family (speed u−c, u, u+c) has z_L = x_h ∓ i·σ6(θ)·CFL_a and z_N = −Re G(θ)·CFL_a + δ. Here G is the WENO5 linear-limit symbol and CFL_a = |a|Δt/Δx. The grid was x_h ∈ [−100, 0], |y_L| ≤ 100 (every θ), and CFL_a ≤ 64.

| remainder δ in N | max ρ | min Re μ | first CFL_a with Re μ ≤ 0 at x_h = 0 / −0.5 / −2 / −5 / −10 / ≤ −22 |
|---|---|---|---|
| none (only WENO dissipation) | 1 + 4e-16 | −119 (at CFL_a 64, n = 2.03) | 8.3 / 9.8 / 15.2 / 26.6 / 48.3 / none |
| \|δ\| ≤ 0.1 | 1.0009 (δ = 0.1i) | −119 | 8.1 / 9.6 / 14.8 / 26.6 / 48.3 / none |
| \|δ\| ≤ 0.3 | 1.028 (δ = 0.3i) | −120 | 7.7 / 9.2 / 14.4 / 26.1 / 47.9 / none |
| \|δ\| ≤ 1 | 1.27 (δ = 1i) | −125 | 6.25 / 7.75 / 13.1 / 24.4 / 46.2 / none |

ρ above is quoted only for Re δ ≤ 0. Points with Re δ > 0 are truly growing modes, and there ρ/|e^z| ≤ 1.0009 / 1.028 / 1.27 (the same figures).

Converting to acoustic CFL at x_h = 0 gives 8.3/(1 + Ma): 7.9 at Mach 0.05, 6.4 at 0.3, 4.4 at 0.9. The measured nonlinear WENO5-Z symbols (n ≥ 3) give ρ ≤ 1 and Re μ ≥ 0.64; that set contains no 2–3-cell modes, which is where the dissipation limit sits.

### Factor solve

**Exact derivation (uniform background, sympy-checked).** In primitive variables, det(I + g k A) = (1 + guk)·((1 + guk)² − g²c²k²). Eliminating u′ gives the exact scalar equation

  [1 − g²(c² − u²) D²] p′ + 2gu D p′ = (1 + guD) r_p − gρc² D r_u.

The bracket is SPD for |u| < c and 2guD is skew. The SPD part bounds the skew part by Ma/√(1 − Ma²). Recovering u′ and ρ′ then needs **the advection inverse (1 + guD)⁻¹**. With variable coefficients the elimination does not close (the m-row keeps its own transport operator). The coded factor therefore solves the full 3-field system by FGMRES, preconditioned by the earlier at-rest elimination (Jacobi-CG).

Checks: L_euler at u = 0 equals the at-rest operator to 1e-16. Its spectrum in a uniform Mach-0.3 flow is i(u, u ± c)σ6/Δx to 8e-15.

**Block solve versus a direct 3N × 3N solve**, N = 256. Each cell gives iterations to tolerance 1e-3 → cost in L_κ units, against today's at-rest factor in brackets. All converged cases match the direct solve to ≤ 1.5e-12.

| background | Mach | θ·CFL_ac = 1 | 5 | 20 | 50 |
|---|---|---|---|---|---|
| uniform | 0.05 | 3 → 74 (19) | 5 → 318 (60) | 13 → 2252 (171) | 29 → 7696 (235) |
| uniform | 0.3 | 6 → 148 (19) | 19 → 1171 (60) | 71 → 10604 (171) | 183 → 39639 (240); fails to reach 1e-12 |
| uniform | 0.9 | 19 → 467 | 180 → 10219 | does not converge | does not converge |
| heater, no heat | 0.3 | 2 → 47 (19) | 4 → 223 (54) | 7 → 871 (118) | 12 → 2133 (162) |
| heater, no heat | 0.9 | 3 → 67 | 7 → 384 | 23 → 2824 | 74 → 12065 |
| heater, with heat | 0.3 | 2 → 511 (277) | 4 → 1061 (303) | 8 → 2376 (303) | 25 → 7210 (307) |
| heater, with heat | 0.9 | 3 → 761 | 7 → 2046 | 39 → 11990 | does not converge |

In the heater cases the flow is u = Ma × the ambient sound speed, so the hot core has a small local Mach number.

Cost model, per FGMRES iteration in 3D: one L_euler application (5 L_κ units, plus 1 with heat), 0.5 of vector work, and one preconditioner call (3 + (n_CG + 1)·(2.3 + heat)).

The uniform-flow scalar route at N = 128 isolates the two parts:

| Mach | GMRES iterations on the pressure equation (θ·CFL 1 / 5 / 20 / 50) | advection inverse, unpreconditioned |
|---|---|---|
| 0.05 | 8 / 8 / 8 / 7 | 9 / 17 / 48 / 114 |
| 0.3 | 15 / 15 / 14 / 11 | 19 / 69 / 267 / 663 |
| 0.9 | 57 / 56 / 59 / 40 | 44 / 204 / 802 / 1931 |

The acoustic part is CFL-independent. The advection inverse is what costs. A Galilean-split preconditioner (advection solve, then the at-rest acoustic factor in primitive variables) was no better: 154 iterations against 72 at Mach 0.3, θ·CFL 20.

### 1D prototype

The part-C step was rerun with L_tot = L_euler and the block factor solve. At rest L_euler equals the at-rest operator exactly, and two at-rest cases reproduced the earlier run (ratio 0.99994 at y = 0.35; nonfinite at step 8 at y = 2 with WENO5-Z).

| test (Mach 0.3 flow, n = 16) | y = 0.35 | 1 | 2 | 3.5 | 7 | 18 |
|---|---|---|---|---|---|---|
| against the flow, linear weights + floor: ratio (prediction) | 0.99996 (0.99996) | 0.99984 (same) | **0.99762** (0.99762); before 1.0347 | 0.97617 (0.97617) | 0.85032 (0.85032) | fails |
| inner iterations per pass | 2 | 4.3 | 14 | 31 | 82 (5 capped) | 100 |
| against the flow, linear weights, production norm: ratio | 0.99996 | 0.99984 | 0.99762 | 0.97617 | 0.85032 | fails |
| with the flow, linear weights + floor: ratio | 0.99993 | 0.9983 | 0.97079 | 0.87089 | 0.62264 | fails |
| against the flow, WENO5-Z, production norm | 0.99996, 52 its, capped | nonfinite at step 5 | nonfinite at step 1 | nonfinite at step 6 | nonfinite at step 3 | nonfinite at step 1 |

The measured ratio equals |R(i·y_L)| with y_L = (c ∓ u)·σ6·CFL to within 0.03%, well inside the 2% criterion. Cases at y ≥ 3.5 stopped at the 180 s per-case limit while stable.

Entropy spot at Mach 0.3, comparing option 1 with the earlier at-rest operator:

| flux | convective CFL | outcome | inner its/pass | density error | max\|p − p0\|/p0 | earlier |
|---|---|---|---|---|---|---|
| linear weights | 0.5 | 20 steps | 3.7 | 2.3e-4 | 9e-12 | 8.1 its, 2.7e-4, 1e-5 |
| linear weights | 1 | 20 steps | 18 | 4.8e-4 | 7e-11 | 48 its, 2.4e-3, 1.7e-4 |
| linear weights | 2 | 20 steps (all capped) | 90 | 1.7e-3 | 4e-10 | nonfinite at step 19 |
| WENO5-Z | 0.5 / 1 / 2 | 20 steps (all capped) / nonfinite at step 9 / nonfinite at step 6 | ~90 | — | — | nonfinite at steps 19 / 10 / 7 |

## Option 2: re-derive the weights, acoustic operator at rest

**Family.** E = (1 − γx)⁵ and P = T4(E·eˣ) (both unchanged unless γ is freed), with numerators n_{n+1}, n_n, n_{n−1}, n_d of degree ≤ 4 or ≤ 5, so every weight stays bounded. The joint 4th-order conditions are 10 linear equations. That leaves 10 free parameters at degree 4, 14 at degree 5, and 15 with γ free.

Admissibility: W_d < 0 on x < 0; no growing-mode pole on [−100, 0], checked on 100,000 points; ρ ≤ 1 on the real axis and the left sector.

My library reproduces option B exactly: the conditions hold to 2e-16, the residual orders are [5, 3, 3, 2], and ρ matches production to round-off.

**Full target: ρ ≤ 1 on z_N = −i·Ma·y, |Ma| ≤ 0.9, x_h ∈ [−100, 0], y ≤ 100.**
- Option B: max ρ = 170 (x_h = −0.5, y = 5.9, Ma = 0.725), min |a| = 0.0024. It fails only for the opposite sign; the same sign is ≤ 1.
- Small y: (ρ − 1)/y⁶ = Q(Ma). Q(0) = −5.3e-4 is fixed by γ (the damping of R). Q crosses 0 at Ma ≈ 0.045, which is where the unstable band starts.
  - A linearised LP shows Q ≤ 0 on |Ma| ≤ 0.9 *is* reachable with small changes.
  - But every such point creates a growing-mode pole on the heat axis, because option B sits at the edge of the pole criterion (maximum discriminant −2.3e-5).
- **The obstruction is a pole on the Doppler line.** I counted zeros of a(y, Ma) by winding number around [0, 100] × [0, 0.9]. On the edges y = 0 and Ma = 0, a = 1 for every weight set, so zeros can only leave through Ma = 0.9 or y = 100.

| weight set | zeros on the Doppler line (x_h = 0) | full-grid max ρ | other cost |
|---|---|---|---|
| option B | 1, at (y 5.37, Ma 0.656); leaves through Ma = 0.9 for x_h < −2.1 | 170 | — |
| exact ψ-weights | winding −15 | — | (not a rational set) |
| best degree 4 (full-range search) | 1, at (40.4, 0.225) | 20.5 | pole on the heat axis at x = −15.2: inadmissible |
| best degree 5 | 1, at (17.6, 0.045) | 11.4 (same-sign half) | original box ρ 72; W_{n+1} off exact by 25 |
| best degree 5, γ free (0.373) | none in Ma ∈ [0, 0.9] | 9.2 (same-sign half) | original box ρ 26; \|R(2i)\| 0.912 against 0.989 |

**Verdict on the full target: no admissible set exists in the family as searched.** This is a global search with a hard barrier and dense re-verification, not a proof. The structural obstruction is the pole of the amplification factor that the implicit-N step has on the Doppler line. It is present even with the exact ψ-weights.

**Relaxed target, set by the inner solve's convective cap:** ρ ≤ 1 on the original box restricted to |z_N| ≤ 2 (both signs, x_h ∈ [−100, 0], y ≤ 100). Option B fails it with ρ = 2.10. **Found: a degree-4 set with γ unchanged.** Its numerators, constant term first:
- n_{n+1} = [29/48, −0.6463455772362057, 0.22588703886139386, −0.03437356171091513, −0.0018665435592430675]
- n_n = [5/12, −0.2540904817411566, 0.02549456333303476, 0.016546060641989827, −0.00521226191410728]
- n_{n−1} = [−1/48, 0.010166853295100678, −0.006710152661538307, −0.0006220496209148361, 0.0017463346299188887]
- n_d = [−1/8, 0.12804449435684223, −0.03607236628296522, 0.00978902653112931, 4.6636574992808824e-05]

Full digits are in `results/partE/partE_b4_4_0.json`.

| check | new set | option B |
|---|---|---|
| max ρ, \|z_N\| ≤ 2 box (40 × 2000 × 40 × 73 points) | **1 − 1.4e-14** | 2.106 |
| max ρ, \|z_N\| ≤ 2.5 / ≤ 3 | 1.13 / 1.41 | 3.15 / 6.25 |
| min Re μ, \|z_N\| ≤ 2 | **0.29** | 0.105 |
| Doppler line: smallest \|z_N\| with ρ > 1, at x_h = 0 / −0.5 / −1 / −2 / −5 | 2.12 / 2.65 / 3.04 / 3.55 / 4.14 | 0.0026 / 1.57 / 2.55 / 4.05 / 7.85 |
| dissipation limit (Re μ ≤ 0 on the sound-wave locus) | **acoustic CFL 15.6** | 8.3 |
| W_d < 0, pole-free on [−100, 0] (100,000 points) | yes, yes | yes, yes |
| max ρ, real axis and left sector | 0.9995 | 0.9995 |
| \|R(iy)\| at y = 2 / 5 / 20 | 0.9892 / 0.8445 / 0.3288 (unchanged) | same |
| residual orders (m = 0..3) and leading coefficients | [4, 3, 2, 1]: −7.0e-3, 4.3e-3, −5.7e-3, 4.2e-3 | [5, 3, 3, 2]: 5.3e-4, 1.1e-2, −5.2e-3, −2.4e-4 |
| max \|W − exact\| on x ≤ 0: W_{n+1} / W_n / W_{n−1} / W_d | 0.044 / 0.086 / 0.024 / 0.016 | 0.016 / 0.010 / 0.0004 / 0.0013 |
| local error \|ξ − e^z\|, ratio to option B | 1.0–2.1× on heat+flow points (e.g. 2.1× at z_L = −0.25, z_N = −0.125); 0.96× on imaginary pairs | 1 |

The set still meets the joint 4th-order conditions. The new residual terms are of the same size as the dropped Hermite term (7/1440 ≈ 4.9e-3), so the order is unchanged and the error constant is up to about 2× larger.

A degree-5 set with γ free (γ = 0.263) also meets the relaxed target. It changes R, however (|R(2i)| = 0.9958, |R(5i)| = 0.916), so the degree-4 set is preferred.

**1D check of the new weights** (part-C step, operator at rest, linear weights + momentum floor):

| test | y = 1 | 2 | 3.5 | 5 | 7 | 10 |
|---|---|---|---|---|---|---|
| against a Mach-0.3 flow: ratio (option B) | **0.99912** (1.0011) | **0.9713** (1.0347) | 0.943, 16 capped (1.2323) | — | fails; Doppler \|z_N\| = 2.1, past the cap; prediction 1.148 | — |
| inner its/pass | 9.8 | 60 | 100 | — | — | — |
| at rest: ratio / \|R(iy)\| | — | 0.98891 / 0.98916 | 0.92967 / 0.92987 | 0.84447 / 0.84454 | 0.72863 / 0.72867 | fails |
| inner its/pass (option B) | — | 11 (22) | **34, 0 capped** (70, 18 capped) | 81 (90) | 100 (99) | 100 |

The opposite-sign growth is gone where |z_N| ≤ 2, exactly as the scalar model predicts, and fails where it predicts (y = 7, |z_N| = 2.1). The measured decay at y = 2 against the flow (0.9713) differs by 1% from the linear prediction (0.9608), most likely a mode-mixing transient; it decays in both. At rest the iterations improve but still rise steeply past acoustic CFL ≈ 10.

## Cost per step, side by side

| | option 1 (velocity in L) | option 2 (relaxed refit) |
|---|---|---|
| f evaluations, products, L applications | unchanged count; L is 5 units instead of about 2 | unchanged |
| one factor solve | non-symmetric block FGMRES. Low Mach or heater core: 2–5× today's acoustic factor. Mach 0.3, θ·CFL 5: about 20×. Mach 0.9: no convergence for θ·CFL ≥ 5 | unchanged (symmetric scalar CG) |
| M = five factors | the same multiple, × 5 | unchanged |
| opposite-sign instability | removed for all \|z_N\|; residual growth only from nonlinear dispersion in N | removed for \|z_N\| ≤ 2.12 (the cap); present beyond |
| dissipation limit | 8.3/(1 + Ma) acoustic CFL | 15.6 acoustic CFL |
| accuracy | unchanged weights | same order; local error up to ~2× |

## Deviations

1. Option 1's factor solve is a block FGMRES on the 3-field system, preconditioned by the at-rest elimination. A closed scalar elimination does not exist for variable coefficients. The exact scalar route is derived and tested for uniform flow only.
2. The option-1 scalar model uses the WENO5 linear-limit dissipation for N, plus a remainder δ (|δ| ≤ 1) to stand for the nonlinear part. The measured WENO5-Z symbols cover n ≥ 3 only.
3. Heat is off in all 1D marches (κ = 0), as in part C. Heat is included in the factor-solve tables.
4. Option 2's full target was approached by a global search (differential evolution plus Nelder–Mead) with a hard admissibility barrier, not by proof. The obstruction is evidenced by winding numbers. The first search's optimisation stage (`partE_b.py`) used a too-weak penalty and a too-small grid. Its points are inadmissible and superseded (kept on disk, logged in the incident log).
5. Option 2 was checked in 1D by substituting the new numerators into the imported production weights module at run time. No file was edited.
6. 1D cases stop at 180 s each. Cases that hit the limit were stable when stopped.
