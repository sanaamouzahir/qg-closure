# 1-D benchmark plan: rHEM₂ against the methods it actually competes with

Status: plan for approval (15 Oct, 17:00). No code written yet. Everything below is designed so that the only thing that changes between two runs is the `Integrator` subclass.

---

## 1. What the benchmark has to answer

Four questions, each with one figure as its answer:

| # | Question | Answer figure |
|---|---|---|
| Q1 | **Stability.** For a split method, which pairs (z_L, z_N) are stable, and how large a step survives on each problem? | F1 two-parameter stability regions; F4 largest stable step per scheme and problem |
| Q2 | **Order under stiffness.** What convergence rate does each scheme show at a fixed stiffness ratio, and how does the stiff error constant scale? | F2 Prothero–Robinson stiff order; F3 work–precision slopes |
| Q3 | **Cost at equal error.** At error targets 10⁻², 10⁻³, 10⁻⁶, what does each scheme spend, in one unit? | F3 work–precision; F8 cost table |
| Q4 | **Which ingredient pays.** Of the Ṅ term, the exponential part, the denominator degree, the start, the predictor — which changes the answer? | F7 ablations |

Non-goals: wall time as the primary metric (1-D dense linear algebra would make it meaningless), adaptive step control (constant-step ladders only, step control is a separate study), anything 2-D/3-D.

## 2. Fairness rules (the contract every scheme obeys)

1. **One problem class per test case.** `Problem` exposes exactly: `f(u)`, `L(u)` (the stiff operator the split methods use — the exact Jacobian of the conduction term at u; banded), `jac(u)` (full Jacobian, for Rosenbrock/Enright/Newton), `jvp(u, v)` (exact, via `jac`), `dt_explicit(u)` (the explicit stability limit, from the spectral radius of `jac`), `reference(T)`. Nothing scheme-specific lives in a problem.
2. **One `Integrator` base class.** It owns the counters (`nf`, `njvp`, `nsolve`, `nphi`, `nnewton`, `nfail`), the constant-step driver `advance(problem, u0, dt, T)`, and the start policy. A scheme implements `step()` and, if multistep, `start()`. A scheme may not call anything but the `Problem` interface and the shared `linalg` / `newton` modules.
3. **One nonlinear solver for all implicit schemes.** Newton with the exact Jacobian (dense LU in 1-D), stopping at relative residual 10⁻¹² — "exact solves", so no solver effect contaminates the accuracy or stability results. Counted as `nsolve` (one LU + back-substitution = 1 solve; each additional Newton iteration = 1 solve + 1 `f`). Our scheme runs with the same Newton here; the Newton–chord/GCRO machinery of the 3-D code is *not* part of this benchmark (it is a solver property, Type A).
4. **One linear algebra.** Dense LU (`scipy.linalg.lu_factor/lu_solve`) for every solve; φ-functions by `expm` of the augmented matrix (Sidje) for every exponential method — exact to machine precision. Our rational realisation is run in addition to the exact-φ one, so the "idealised exponential" caveat is made explicit rather than hidden: exact φ is what ETDRK4/exprb43/EAM4 get too.
5. **One start.** In the order study every multistep method gets its history from the reference solution (exact start), so the comparison is of the formulas; in a second pass each gets its *practical* start (ours: HEM-S; BDF/SBDF: lower-order bootstrap; EAM4: ETDRK4 steps) and the difference is reported.
6. **One reference, one norm.** Reference: `solve_ivp(Radau, rtol=atol=1e-12)` on the identical semi-discretisation (cross-checked against SSPRK3 at Δt_exp/64 to ≥ 10⁻⁹). Error: relative L2 of the state at T, max over components.
7. **One cost unit, disclosed.** Primary: counts. Secondary: *equivalent f-evaluations* C = n_f + w_J·n_jvp + w_S·n_solve + w_φ·n_phi with the weights stated on every figure; defaults w_J = 1 (a tangent is one f), w_S = r_heat (the same per-solve weight as the 3-D spec; default 5, swept 2–20 in E8), w_φ = r_heat·d_φ (a φ-action costs what a rational approximation of degree d_φ costs; default d_φ = 5, i.e. the same as a degree-5 heat solve — this is the generous-to-exponential choice). Wall time is recorded but shown only in an appendix.
8. **Absolute quantities only.** Step sizes are the physical Δt (problem time units), cost is the scheme's own count (and equivalent f-evaluations with stated weights), error is the scheme's own error; no normalisation by an explicit limit or by another scheme anywhere on an axis. Δt_explicit is computed and listed in the data files as a reference number, nothing more. "Stability-limited" is marked when a scheme's largest stable step already beats the target (no "not reached" anywhere, as in the 3-D spec). **Every performance plot is one figure with all schemes on it**; a second figure exists only for a second problem or grid, never for a second scheme.
9. **Identity tests before any plot.** (a) every scheme reproduces its classical order on the linear problem to ±0.1; (b) rHEM₂ with exact φ equals HEM₂ to 10⁻¹²; (c) EAM4 equals rHEM₂ with the Ṅ term removed and the node pattern changed (same code path); (d) Enright-2 equals rHEM₂ at L = 0 to 10⁻¹²; (e) conservation of ∫u to round-off for the conservative problems.

## 3. Test problems (1-D)

| id | problem | role | stiffness knob |
|---|---|---|---|
| T1 | linear two-parameter test u′ = (λ_L + λ_N)u, split exactly | stability regions, A(α) angles, sum-stability pictures | (z_L, z_N) grid |
| T2 | Prothero–Robinson u′ = λ(u − g) + g′, g = sin t, in both partitions (λ in L; λ in N with L = 0) | stiff order and the ε vs ε² constants | λ = −10, −10², −10³, −10⁴ |
| P1 | nonlinear conduction u_t = ∂_x(κ₀u³∂_xu) + s(x), periodic, M = 64 and 256 (the heater mirror of c6) | the pure stiff-L case: exponential and Rosenbrock methods at their best | Δt ladder from the explicit limit up by factors of 2 until unstable or e > 1 (Δt in problem units; the explicit limit listed in the data file) |
| P2 | viscous Burgers + nonlinear diffusion u_t + (u²/2)_x = ∂_x(κ₀u³∂_xu) + s, smooth and steep-front initial data, M = 256 | convective N with stiff L: where methods explicit in N lose stability — the sum-stability property in action | Δt ladder as for P1; the convective CFL it corresponds to is listed in the data file |
| P3 (**parked** until the P1/P2 results are in) | 1-D compressible Navier–Stokes (ρ, ρu, E), HLLC + 4th-order central viscous and T³ conduction, heater source; two cases: smooth acoustic pulse + heater (order), strong heater with a pressure jump (the 3-D case's mirror); M = 400 | the real problem: acoustics in N at large acoustic CFL, conduction in L | Δt ladder; the acoustic CFL listed in the data file |
| P4 | linear acoustics + weak stiff diffusion, M = 256 | the "transparent to resolved waves, dissipative for unresolved" claim, measured as amplitude decay per period at CFL 1, 5, 50 | acoustic CFL |

P1 and T1/T2 are cheap and go first; P3 is the one that costs a day (validation on Sod and on a smooth acoustic wave is required before any comparison).

## 4. Schemes (what, why, source of coefficients)

Tier 1 (must have; 13 schemes):

| family | scheme | order | why it is the right comparator | data it uses |
|---|---|---|---|---|
| explicit | SSPRK3 | 3 | the baseline everyone reports; sets Δt_exp | f |
| fully implicit multistep | BDF2 | 2 | the stiff workhorse; what SBDF2 reduces to | f, J |
| fully implicit two-derivative | **Enright k=2** | 4 | our x = 0 limit applied to the full f without splitting — isolates what the exponential part buys | f, J, Ṅ = Jf |
| fully implicit RK | SDIRK3 (Alexander, 3-stage, L-stable) | 3 | the standard L-stable one-step implicit method | f, J |
| IMEX multistep | SBDF2 | 2 | the standard diffusion-implicit/convection-explicit scheme in CFD | f, L |
| IMEX RK | ARK-IMEX3 (ARS(3,4,3), or the tableau the 3-D lane uses) | 3 | your own 3-D comparator | f, L |
| exponential RK | ETDRK4 (Krogstad) | 4 | the best-known exponential integrator for stiff PDEs | f, L, φ |
| exponential multistep | exponential Adams–Moulton 4 (implicit, values-only, L re-formed each step: Hochbruck–Ostermann linearised form) | 4 | same class as ours without the derivative term — the ε² vs ε claim | f, L, φ |
| exponential Rosenbrock | exprb43 (Hochbruck–Ostermann–Schweitzer) | 4 | exponential method that uses the *full* Jacobian; no splitting error | f, J, φ |
| Rosenbrock | ROS3P (Lang–Verwer) | 3 | linearly implicit, one Jacobian per step, L-stable, no order reduction on parabolic problems | f, J |
| ours | rHEM₂(E₃, e = −1/32) | 4 | the candidate | f, L, Ṅ |
| ours | rHEM₂(E₅ locked) | 4 | the fallback | f, L, Ṅ |
| ours | HEM₂ exact-φ | 4 | the decoupling check and the idealised version, on equal footing with the exponential comparators | f, L, φ, Ṅ |

Tier 2 (if time; 5 schemes): BDF4 (A(73°), the natural order-4 multistep), Radau IIA(5) (the gold implicit, 3 solves of size 3M per step), CNAB2, ROS34PW2 (a W-method: tolerates an approximate Jacobian, i.e. our L in place of J — the fair Rosenbrock comparator for the W-property claim), exponential Adams–Bashforth 3 (explicit-in-N exponential multistep; expected to fail P2/P3 stability, which is the point).

Ablations of ours (E7), all through the same class with flags: Ṅ term off (→ values-only two-step exponential Adams–Moulton with the same nodes); L = 0 (→ Enright-2); L = ½J; degree 3 / 5 / exact φ; HEM-S start vs ramp (practical-start pass); Hermite predictor vs SBDF2 predictor (affects Newton count only).

## 5. Experiments

| id | problem | schemes | output |
|---|---|---|---|
| E1 | T1 | all split schemes (SBDF2, ARK3, ETDRK4, EAM4, EAB3, rHEM₂, HEM₂) | F1: for z_L ∈ {−1, −10, −100, −10³} real and at 45°, the stable set in the z_N plane, with the line Re(z_L+z_N) = 0 drawn; table of A(α) angles |
| E2 | T2 | all implicit/exponential schemes | F2: error vs h at λ = −10³ in both partitions, with the stiff-order slopes and the measured ε vs ε² constants (EAM4 vs HEM₂ ratio predicted 2ε/3) |
| E3 | P1, M = 64 and 256 | all | F3: work–precision (error vs C) at Δt/Δt_exp = 10, 10², 10³, 10⁴; slopes = observed order under stiffness; F8: cost at 10⁻², 10⁻³, 10⁻⁶ |
| E4 | P1, P2, P3 | all | F4: largest stable Δt (bisection on "bounded and NaN-free to T", 8 bisections), as a multiple of Δt_exp |
| E5 | P2 | all | F5: work–precision; which explicit-in-N schemes drop out as the convective CFL rises |
| E6 | P3 | tier 1 | F6: work–precision at acoustic CFL 10, 10², 10³ and the stability table; the acoustic pulse case gives the order, the strong heater the cost |
| E7 | P1, P3 | ours + ablations | F7: the same ladders with one ingredient changed at a time |
| E8 | all E3 data | — | cost at equal error as a function of the solve weight r_heat ∈ {2, 5, 10, 20} and of d_φ ∈ {3, 5, 8}: shows where the ranking flips |
| E9 | P4 | BDF2, SDIRK3, ARK3, ETDRK4, rHEM₂ | amplitude decay per period at acoustic CFL 1, 5, 50 (the |ζ| ≥ 0.9995 claim, measured) |

## 6. Code architecture

```
bench1d/
  problems.py      Problem (base) ; Linear2 (T1) ; ProtheroRobinson (T2) ; Conduction1D (P1) ;
                   BurgersConduction1D (P2) ; CompressibleNS1D (P3) ; Acoustics1D (P4)
  linalg.py        lu(), solve(), expm_phi(A, k) [augmented-matrix phi_k], partial_fraction(E) [poles/residues],
                   rational_action(E, num, L, v) [the rHEM weights applied through d complex/real solves]
  newton.py        newton(G, J_of_u, u0, tol) — the one nonlinear solver, with counters
  integrators/
    base.py        Integrator: counters, advance(), start policy, cost model
    explicit.py    SSPRK3
    implicit.py    BDF2, BDF4, SDIRK3, Enright2, Radau5
    imex.py        SBDF2, CNAB2, ARK3
    exponential.py ETDRK4, EAM4, EAB3, EXPRB43
    rosenbrock.py  ROS3P, ROS34PW2
    hem.py         HEM2 (exact phi) and RHEM2 (rational; degree 3/5; flags for the ablations; HEM-S start; predictor)
  coefficients/    hem_coefficients.py (the existing module) + tableaux as data files with their citations
  runner.py        ladders, bisection for the stability limit, reference management, counters -> CSV
  plots.py         the perf_plots conventions (same colours per family; dotted explicit / dashed IMEX / solid implicit-exponential)
  tests/           the identity tests of §2.9 (run before every figure job)
  report.md        the figures with one paragraph each
```

Conventions carried over from the 3-D spec: colours (RK3 #EA6934, IMEX #1AAE7C, ours #2B78D6; exponential family #8E44AD, implicit family #7F8C8D, Rosenbrock #D4AC0D), error targets 10⁻², 10⁻³, 10⁻⁶, "stability-limited" hatching, ladders halving until e ≤ 5·10⁻⁷, no "not reached".

## 7. Order of work and effort

1. Harness + SSPRK3 + BDF2 + T1/T2/P1 + identity tests (½ day). First figures: F1 for SBDF2/ARK3/rHEM₂, F2.
2. Exponential family + Rosenbrock + Enright2 + SDIRK3; E3/E4 on P1 (½ day). This already answers Q1–Q3 on the pure-stiff case.
3. P2 Burgers + E5 (¼ day).
4. P3 compressible 1-D: build, validate (Sod shock tube vs exact; smooth acoustic wave order 4 in space), then E6 (1 day).
5. Ablations E7, cost sensitivity E8, acoustics E9, report (½ day).

Compute is trivial (1-D, dense, M ≤ 400); the time is in getting 18 schemes right, which is why §2.9's identity tests come before any plot.

## 8. Decisions I need from you before coding

1. **Tier 2 in or out** (BDF4, Radau5, CNAB2, ROS34PW2, EAB3)? My recommendation: in, except Radau5 unless you want a "gold implicit" line.
2. **ARK3 tableau**: ARS(3,4,3), or the exact IMEX-RK3 the 3-D lane uses (send its tableau so the 1-D comparator is the same object)?
3. **Cost weights**: r_heat default 5 and d_φ = 5 as above, or the values your 3-D spec settled on?
4. **P3 scope**: the full compressible 1-D (a day, with validation) now, or after the P1/P2 results?
5. **Reference solution** for P3: Radau on the semi-discretisation (my default) — fine with the shock case only if the HLLC flux is smooth enough for Radau's Jacobian; otherwise SSPRK3 at Δt_exp/64 as reference and I say so on the figure.

## 9. Risks, stated now

- Exponential comparators with exact φ are idealised (in 3-D they need Krylov φ-actions); E8's d_φ sweep is the honest handle, and HEM₂-exact sits on the same idealised footing so the within-class comparison is fair.
- Rosenbrock methods (ROS3P) show no order reduction on P1 but can on P3 with its source; that is a result, not a bug.
- Enright-2 and Radau5 need the full Jacobian each step — in 1-D free, in 3-D not; the cost model's w_S makes that visible rather than hiding it.
- P3's shock case: the comparison is at fixed grid with the same flux for everyone; limiter effects are identical across schemes by construction, but the error norm will be dominated by the front position — the acoustic-pulse case carries the order measurement.
- Constant steps only: a scheme whose practical advantage is its estimator (ours) is under-sold here; step control is a separate benchmark once this one is done.


---

## 10. The figures, specified for agreement (17:15)

Conventions for all: **absolute axes only (Δt in problem units, cost as counts/equivalent f-evaluations, error), no normalisation by an explicit limit or by any scheme; one figure per performance plot with every scheme on it**; colours as in the 3-D spec (RK3 #EA6934, IMEX #1AAE7C, ours #2B78D6, exponential #8E44AD, fully implicit #7F8C8D, Rosenbrock #D4AC0D; within a family, shade); line style by family (dotted explicit, dashed IMEX, solid implicit/exponential, dash-dot Rosenbrock); markers only where a point carries information; error = relative L2 at T vs the reference, max over components; targets 10⁻², 10⁻³, 10⁻⁶ as thin horizontal lines; a curve ends with a × at the last stable step and the region beyond is hatched "stability-limited"; every cost axis carries its weights in the axis label; log axes throughout; LaTeX symbols. **Core** figures answer Q1–Q4; **supporting** ones document a claim.

| id | status | question | x | y | panels | series | notes |
|---|---|---|---|---|---|---|---|
| **F1** | core | stability of the split (Q1) | Re z_N | Im z_N | z_L = −1, −10, −100, −10³ (real); optional 5th panel |z_L| = 10 at 45° | boundary curve max|ζ| = 1 for SBDF2, ARK3, ETDRK4, EAM4, EAB3, HEM₂-exact, rHEM₂(E₃), rHEM₂(E₅) | the line Re(z_L + z_N) = 0 in black dashed in every panel: a scheme is "lossless" when its region contains the half-plane left of that line; companion table of A(α) in z_N per z_L |
| **F2** | supporting | stiff order (Q2) | h | global error, Prothero–Robinson λ = −10³ | 2: λ in L; λ in N (L = 0) | all implicit and exponential schemes | slopes printed at the curve ends; caption gives the measured EAM4/HEM₂ ratio against the predicted 2ε/3; schemes unstable in the stiff-N partition shown as × only |
| **F3** | core | work–precision (Q2, Q3) | cost C [equivalent f-evaluations; weights in label] | error | one figure per (problem, grid): P1-64, P1-256 — all schemes on each | all tier-1 (+ tier-2) schemes | a second figure per (problem, grid), **F3′ error vs Δt** (Δt in problem units), all schemes on it, with the fitted slope per scheme printed = observed order; markers at the Δt values actually run |
| **F4** | core | largest stable step (Q1) | scheme (grouped by family) | Δt_max (problem units) | one figure per problem: P1, P2 (P3 later), all schemes on it | bar per scheme | bisection, 8 levels, "bounded and NaN-free to T"; bars that reach the cap (Δt = T/4) are hatched "accuracy-limited"; the explicit limit appears as a thin reference line, not as a unit |
| **F5** | core | the split with convection (Q1, Q3) | C | error | one figure per case: P2 smooth; P2 steep front — all schemes on each | all | the × endings show where explicit-in-N schemes (SBDF2, ARK3, ETDRK4, EAB3) die; Δt at the × printed next to it |
| **F6** | parked with P3 | the real mirror | C | error | one figure per case, all schemes | tier 1 | plus a P3 figure of F4 |
| **F7** | supporting | which ingredient pays (Q4) | C | error | one figure per case (P1-256; P2 steep), all variants on it | ours only: full; Ṅ off (= two-step EAM); L = 0 (= Enright-2); L = ½J; E₃ / E₅ / exact φ; HEM-S vs ramp start; Hermite vs SBDF2 predictor (Newton count) | one colour per variant, our blue for the full scheme |
| **F8** | core | cost at equal error (Q3) | — | — | table (heatmap): rows = schemes, columns = {P1-64, P1-256, P2-smooth, P2-steep} × {10⁻², 10⁻³, 10⁻⁶} | cells = C by interpolation of the ladder; "stability-limited" cells hatched | plus a bar chart of C_scheme/C_ours at 10⁻³ |
| **F9** | supporting | does the ranking depend on the cost weights? (Q3) | r_heat ∈ {2, 5, 10, 20} | C_scheme/C_ours at 10⁻³ | 2: vs r_heat (d_φ = 5); vs d_φ ∈ {3, 5, 8} (r_heat = 5) | all | shows where lines cross 1 |
| **F10** | supporting | acoustic transparency | Δt (problem units; the wave period marked) | amplitude ratio after 10 periods (P4) | 1 figure, all schemes | BDF2, SDIRK3, ARK3, ETDRK4, rHEM₂(E₃) | the |ζ| ≥ 0.9995 claim, measured on a PDE |

Data behind every figure goes to one CSV per figure (`plotted_values_F*.csv`) and an `acceptance_report.txt` (identity tests, reference checks, ladder completeness), exactly as in the 3-D spec.

What I propose to drop if you want fewer: F2 can live in the paper's appendix (its content is already in Theorem C); F9 can be a table. What I would not drop: F1 (the stability story is the novelty), F3/F5 (order and cost), F4, F8.

---

## 11. Implementation decisions, as built (15 Oct, evening)

Environment: PyPI is unreachable from the workspace, so the harness is numpy/scipy (not JAX). Tangents are exact by complex-step differentiation (`Problem.jvp`), Hessian-vector products by complex step on an analytic Jacobian action (`Problem.hvp`); both map one-to-one onto `jax.jvp` for the lanes.

Solver policy (identical for every implicit scheme):
- **Newton**: full Newton with the exact tangent at the current iterate (Jacobian-vector products by complex step; for the two-derivative schemes — ours, Enright, HEM₂-exact — the tangent includes the Hessian term (∂J/∂u·v)f exactly), damped by residual backtracking (at most 5 halvings), stopping rule ‖δu‖ ≤ 10⁻⁹(1 + ‖u‖); initial guess = the scheme's extrapolation if admissible (u > 0 for the conduction problems) else uₙ. A chord variant (Jacobian frozen at uₙ, refreshed when the contraction exceeds ½) exists as an ablation; it diverges at the largest steps on the heater, which is why full Newton is the default.
- **GMRES**: full (no restart), relative tolerance 10⁻⁹, operator from counted tangents; preconditioners: (I − γΔtL)⁻¹ for BDF/SDIRK (one heat solve per application), the factored x = 0 operator (I − (29/48)ΔtL + (Δt²/8)L²)⁻¹ for Enright (two solves), none for the exact-φ exponential multistep methods and for ours, whose W-form operator is already ≈ I.
- **Ours is run in the W-form**: u − ΔtW₁N(u) − Δt²W_dṄ(u) = (P/E)uₙ + ΔtW₀Nₙ + ΔtW₋₁Nₙ₋₁, every rational weight applied by partial fractions (d complex/real factor solves per action, counted). The E-form (E(x)u − ΔtEW₁N − …, preconditioned by E⁻¹) is mathematically identical but has condition number ~|x|^d: at |x| ≈ 2400 with the degree-5 E, cond(E(X)) = 4·10¹³, GMRES reports a preconditioned residual of 10⁻²¹ while the true residual is 150, and the partial fractions of 1/E lose 11 digits; the W-form operator has condition number ≈ 30 for both denominators, independent of x. **This is a finding for the 3-D code.**
- **L at the Hermite predictor**: the step's L is re-formed at the predicted state u^P (free in the theory — the W-property — and it removes the O(1) Jacobian mismatch J(uₙ₊₁) − L(uₙ) at large steps: Krylov vectors per solve 28 → 5–10 on the heater, cost halved, error within 7%). Falls back to L(uₙ) if the predicted-state solve fails. The predictor is guarded (linear extrapolation, then uₙ, if the Hermite extrapolation is inadmissible or moves more than 3× the last step).
- **φ-functions** of the exponential comparators are exact (dense `expm`) and charged as rational actions of degree d_φ = 5 (5 heat solves + 5 L-applications per action); exprb43 and Enright charge n tangents for a dense Jacobian where they form one.
- **Cost unit**: C = n_f + n_J + ½n_L + 5n_S on every figure; raw counters in every CSV.
- **Ladders**: Δt = T/N from N = 4 (the cap T/4) doubling N until the error is ≤ 5·10⁻⁷ after at least two stable points, or N > 8192; "stable" = finite and bounded to T; solver failures are recorded with their message and shown as instabilities only in the sense "did not complete".

Problems as run: P1a heater (M = 128, S = 50, w = 0.4, τ = 0.05, T = 0.3; uₘₐₓ 1 → 3.3, explicit limit 1.5·10⁻³ → 4.2·10⁻⁵), P1b hot spot (M = 128, A = 3, w = 0.4, T = 0.1; explicit limit 2.6·10⁻⁵ at t = 0), P2 Burgers + T³ conduction (M = 128, T = 1): smooth κ₀ = 0.2 (diffusion-dominated, cell Péclet ≈ 0.06), steep κ₀ = 0.2 (plateaus 0.2/2, locally convection-dominated), convective smooth κ₀ = 0.02 (Péclet ≈ 0.6); P4 acoustics (M = 128, ε = 10⁻²). P3 parked.

## 12. The production form of ours, as built (15 Oct, 19:30–20:30) — what changed after the first cost numbers

The first-pass heater figures put ours at 2.9× ETDRK4 at equal accuracy (15 600 vs 4 060 at 2·10⁻⁵). 89% of that cost was shifted linear solves: 174 per step, two-thirds inside the Krylov loop. Two things were wrong with the *implementation*, none with the scheme:

1. **Five separate rational actions where one suffices.** P/E, W₁, W₀, W₋₁, W_d share the denominator E(ΔtL). Every vector that needs weights is now formed as E(X)⁻¹[Σ EW_*(X)v_*]: a Horner pass of cheap L-applications (weight ½) and ONE partial-fraction action (3 solves for E₃). Per step: 1 action for the predictor, 1 per residual, 1 per Krylov vector, 1 for the error estimate. The Krylov vector drops from 6 solves to 3, the residual from 6 to 3, the known right-hand side from ~12 to 0 (it is folded into the residual action). The first implementation is kept as `schemes_v1_separate_actions.py`. Identity tests unchanged (rHEM₂(L = 0) = Enright to 5·10⁻¹⁵, rational → exact 2.9·10⁻¹⁰, all orders nominal).
2. **Solving the nonlinear equation to 10⁻⁹ when the step is accurate to 10⁻³–10⁻⁷.** Production mode ('E1'): Newton corrections stop by the standard CVODE contraction-rate test with the tolerance replaced by θ·e_est: stop when rate·‖δu_k‖ ≤ θ·e_est, rate = ‖δu_k‖/‖δu_{k−1}‖ (for the first correction the rate carried over from the previous step, crate = max(0.3·crate, rate₁), seeded by the first step), θ = 0.1, and e_est = the scheme's own embedded local-error estimate Δt‖E⁻¹EW_ω α‖ of the previous accepted step (sharp form — one action per step; its f and Jf are the next level's, which the step stores anyway, so the estimate costs 3 solves per step). The first step after the start is solved to 10⁻⁹. The bound form EW_ω(0)Δt‖α‖ (no solve) over-estimates by ~10³ on the hot spot (the stiff components of α are not damped) and let the corrections stop too early (error 5× full Newton at N = 16); the sharp estimate tracks the true local error within 0.8–1.3× on the heater and 1.5–2.5× on the hot spot (its violent initial transient).
   - Result: the production mode reproduces the full-Newton error to all printed digits at every N on the heater and the hot spot, at 1 correction per step for N ≥ 32 (2–3 at the coarsest steps), i.e. at the cost of the fixed one-correction mode (PC1) without PC1's failures at the coarsest steps (PC1: 3.7 at N = 4 on the heater, 10× worse than full Newton at N ≤ 16 on the hot spot).
   - Fairness note (stated on the figures): the other implicit schemes are still solved to 10⁻⁹ because this benchmark does not implement their estimators; the full-Newton version of ours is on every figure as the dashed 'full Newton to 10⁻⁹' line so the reader sees the factor this buys (≤ 2×). Nothing else in the solver policy changed; GMRES is still rtol 10⁻⁹ for everyone.
3. History data (f, Jf + f_t at the two levels) are cached across steps — a production code stores them; the first implementation re-evaluated them.

Heater, cost at 2·10⁻⁶ after the change: ours 5 400 (production) / 13 000 (full Newton), ROS3P ≈ 5 800, ETDRK4 ≈ 6 500, EXPRB43 8 600, BDF4 ≈ 11 000, SBDF2 ≈ 12 000. Hot spot at 10⁻⁵: ours ≈ 10 000, ROS3P 7 000, ETDRK4 ≈ 11 000, BDF4 ≈ 16 000, EXPRB43 ≈ 17 000. Burgers steep at 3·10⁻⁶: ETDRK4 ≈ 14 000, SBDF2 ≈ 15 000, ours 20 500, EXPRB43 ≈ 24 000, BDF4 ≈ 26 000; at 1.6·10⁻⁷: ours 28 000, ETDRK4 ≈ 31 000, EXPRB43 ≈ 45 000, BDF4 ≈ 50 000. Ours ties the cheapest fourth-order schemes; its distinguishing property remains the unbounded stability region in the split (F1), which these 1-D problems do not stress enough to turn into a cost advantage.

## 13. Production solver, final (15 Oct, 21:30)

Functional (Picard) corrections with the local contraction test and a Newton–GMRES fallback replaced the Newton–GMRES
corrections of §12 as the production mode; the Newton–GMRES loop with the same stop rule stays as the ablation
`abl-newtonKrylov`. Rationale, measurements and the proposition behind it: `CHEAPER_AND_NOVELTY.md` and
`novelty/SUM_STABILITY_PROOF.md` §10. The IMEX-RK ARK3 is the cheapest scheme on every 1-D case at 10⁻³…10⁻⁶ and the
report (`BENCH1D_REPORT.md`) is written against it, not only against the fourth-order schemes.
