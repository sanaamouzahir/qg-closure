# PART_W: one weight set for stiff heat AND moving gas (laptop, scalar + all-bin linear + 1D marches)

Status: in progress (started 2026-10-08 16:40). Code `code/W/`, numbers `results/W/`. Python 3.12 numpy/scipy, float64.
Every march uses the USER RULING stop rule (`code/tools/stop_rule.RulingRule`).

Conventions (as PART_C for moving gas, as PART_E for heat):
- Moving gas, 1D periodic [0, 1), N = 64, Δx = 1/64, γ = 5/3, ρ = 1, p = 0.6, c = 1. y = c·σ₆(16 cells)·Δt/Δx with
  σ₆(16 cells) = 0.3927, so acoustic CFL = y/0.3927; h_RK3 = 0.9Δx/(|u| + c), so M = Δt/h_RK3 = CFL·(1 + Mach)/0.9.
- Stiff heat (PART_E problems): N = 128, heat binds h_RK3 by 30; M = Δt/h_RK3; acoustic CFL as listed.

## W0. The condition q ≡ 0, what it means, and prior art

The step (digest "Common definitions") is
E(x)u_{n+1} − Δt W_{n+1}N(u_{n+1}) − Δt² W_d Ṅ(u_{n+1}) = P(x)u_n + Δt W_n N_n + Δt W_{n−1}N_{n−1}, W = n/E, x = ΔtL.
L is rebuilt at u_n every step and applied to the whole state. Take a state U with f(U) = 0 (a steady state of the
semi-discretisation). Then N(U) = −L U and Ṅ(U) = 0. U is a fixed point of the step for ANY L if and only if

  q(x) ≡ (E − P)/x + n_{n+1} + n_n + n_{n−1} = 0   ⇔   W_{n+1} + W_n + W_{n−1} = (R(x) − 1)/x,  R = P/E.

(W_d does not enter: Ṅ vanishes at a steady state.) The m = 0 order conditions give q₀…q₃ = 0. So for degree-4
numerators exactly ONE extra linear condition, q₄ = n_{n+1,4} + n_{n,4} + n_{n−1,4} + E₅ = 0, is needed
(E₅ = −γ_E⁵; P has degree 4). For degree d > 4 the extra conditions are Σ n_k = 0 for k = 5…d.
Option B satisfies it; the relaxed set does not (q₄ = −6.99e-3). Linearising the step about a moving or heated
background gives the extra term −q(X)ΔtKδ (PART_C C5; K = derivative of L(u)U with respect to the state). For heat,
K = −L_heat, which is stiff; that is the relaxed set's stiff-heat failure (PART_E, wave at rest with heat,
growth from M = 8; stable to M = 32 once L and M are frozen at the initial state).

Free parameters (numerators n_{n+1}, n_n, n_{n−1}, n_d of degree d, γ_E and P fixed):
| family | unknowns | order conditions | q ≡ 0 rows | free |
|---|---|---|---|---|
| all degree 4 | 20 | 10 | 1 | 9 |
| production-compatible degree 5 (n_{n+1}, n_d ≤ x⁵; n_n, n_{n−1} ≤ x⁴) | 22 | 10 | 2 (forces n_{n+1,5} = 0) | 10 |
| all degree 5 | 24 | 10 | 2 | 12 |
| all degree 6 | 28 | 10 | 3 | 15 |

**Production-formula constraint (found here).** The production step formulas (E8 `e8_formulas.F8`) sum the right side
only to x⁴ (`range(5)`), and `Lhs8`/`A8` only to x⁵. A set with n_n, n_{n−1} or P beyond x⁴, or n_{n+1}, n_d beyond
x⁵, would be truncated silently in every march (1D and GPU), while the scalar and Fourier analyses (which use the full
polynomials) would not see it. Machine check: `w_lin.assert_prod_compatible` runs in every PART_W march driver.
Consequence: with q ≡ 0, a production-compatible degree-5 set gains exactly one free coefficient (n_{d,5}).

**Prior art.** Preservation of equilibria by integrators that rebuild the linear part each step is a known design
condition for exponential integrators: Hochbruck & Ostermann (2010, Acta Numerica, `docs/papers/Hochbruck_Ostermann_2010_ActaNumerica.pdf`,
Sec. 2, eq. (2.21) for exponential Runge–Kutta, and the multistep version: Σ b_i(−hA) + Σ v_i(−hA) = φ₁(−hA)) and
exponential Rosenbrock methods (equilibria preserved under their simplifying assumptions). Our q ≡ 0 is the same
condition with R(x) = P/E in place of e^x: Σ W(x) = (R(x) − 1)/x is the rational analogue of φ₁(x) = (e^x − 1)/x.
The delta (incremental) form of Beam & Warming (1978, shortlist B1), which makes the steady state independent of Δt,
is the same idea for a factored scheme. Differences from both: our N and Ṅ are implicit (u_{n+1}), the weights are
rational with one repeated pole, there is a second-derivative weight W_d (free of the condition), and here q ≡ 0 is used
as a STABILITY requirement (it removes the stiff feedback −q(X)ΔtK when L is rebuilt), not only as a structural
nicety. Durran & Blossey (2012, shortlist D3) tune free IMEX-multistep coefficients for fast-slow (Doppler) stability,
as the relaxed set did; they do not meet the rebuilt-L issue because their linear part is fixed. No novelty is
claimed for the condition itself.

## W1. PART_E's direct test of PART_C's q ≡ 0 set on stiff heat (analysis of PART_E job E_q4; not rerun)

1. **Task name.** Stiff-heat marches with the steady-state-preserving weight set.
2. **Plain English.** PART_E marched the sound-in-L step on its heat problems with three weight sets: option B, the
   relaxed set, and PART_C's q ≡ 0 set. Only the weights change between the arms; L is rebuilt at u_n every step.
3. **Goal.** Does q ≡ 0 remove the relaxed set's stiff-heat failure?
4. **Scheme.** PART_E arm "Sx": digest "Solver steps" with heat in L (exact heat Jacobian at u_n incl. κ′ and the ρ, m → E
   coupling) plus L_ac at rest; G with WENO5-Z weights frozen at u_n; floored norm; predictor FGMRES(10) on the full
   3-field (I − ⅔ΔtL) to 1e-3; M = five EXACT factors (I − γ_EΔt(L_ac + L_heat)), each by FGMRES(10) to 1e-3
   preconditioned by the lac1d elimination; chord + FGMRES(10), τ_in 1e-3, caps 10 passes / 100 inner; FD slope
   c = 1e-7; USER RULING stop rule. Arms: SxB (option B), Sx (relaxed), Sxq0 (q ≡ 0 set); Sq0 = q ≡ 0 with the
   specified (inexact, frozen-κ) M.
5. **Test problems.** (a) Sound wave at rest with uniform heat, N = 128 (Δx = 1/128), right-going wave amplitude 1e-4,
   16 cells per wavelength, κ₀ = 0.1135 (heat binds h_RK3 = 2.343e-4 by 30), T 0 → 0.25.
   (b) Entropy spot (amplitude 0.2, width 0.05) in a Mach-0.3 flow with heat, κ₀ = 0.1475 (heat binds by 30),
   h_RK3 = 1.803e-4, T 0 → 0.5. History u₀ exact, u₁ by RK3 substeps ≤ h_RK3/2.
6. **Δt.** M = Δt/h_RK3 = 4 … 128 (doubling); acoustic CFL listed; y = acoustic CFL × 0.393 (16-cell wave).
   Steps = T/Δt − 1 (wave: 266 at M = 4 … 7 at M = 128).
7. **Comparison.** RK3 at h_RK3/2 reference (PART_E); option B arm (SxB) and relaxed arm (Sx), same Δt.
8. **Measurement.** Error at T (all cells, three fields, relative to field variation), steps failed by the stop rule,
   capped steps, 10·floor acceptances, cost per unit time in f-calls and in wall-time units of t_f (PART_E counting).
9. **Results** (PART_E files `results/E/march_{wave,spot}_{SxB,Sx,Sxq0,Sq0}.json`):

   | problem | M | CFL | relaxed (Sx) | option B (SxB): err / f per unit time / wall per unit time (t_f units) | q ≡ 0 (Sxq0): err / f / wall |
   |---|---|---|---|---|---|
   | wave | 4 | 0.12 | ok 8.3e-6 | 7.72e-6 / 3.26e5 / 2.42e5 | 7.72e-6 / 3.27e5 / 2.37e5 |
   | wave | 8 | 0.24 | fails, step 35 | 1.53e-5 / 2.23e5 / 1.25e5 | 1.53e-5 / 2.23e5 / 0.97e5 |
   | wave | 16 | 0.48 | fails, step 21 | 3.03e-5 / 1.99e5 / 1.05e5 | 3.05e-5 / 2.00e5 / 1.72e5 |
   | wave | 32 | 0.97 | – | 6.01e-5 / 2.00e5 / 0.85e5 | 6.05e-5 / 1.97e5 / 0.90e5 |
   | wave | 64 | 1.88 | – | fails step 1 | fails step 1 |
   | spot | 8 | 0.24 | fails, step 31 | 6.13e-5 / 2.50e5 / 2.24e5 | 6.13e-5 / 2.53e5 / 2.31e5 |
   | spot | 16 | 0.48 | fails, step 16 | 1.26e-4 / 1.92e5 / 2.32e5 | 1.27e-4 / 1.93e5 / 2.24e5 |
   | spot | 32 | 0.96 | – | 3.13e-4 / 2.06e5 / 4.08e5 | 3.09e-4 / 2.08e5 / 3.42e5 |
   | spot | 64 | 1.93 | – | 3.52e-3 / 4.35e5 / 5.36e5 (4 floor acc.) | 2.55e-3 / 4.17e5 / 3.81e5 (3 floor acc.) |
   | spot | 128 | 3.78 | – | fails step 1 (capped) | fails step 1 (capped) |

   No capped step in any listed passing cell. With the specified inexact M (Sq0) the wave passes to M = 16 and fails
   at M = 32 by a capped inner solve: PART_E's preconditioner defect (E2.2), not the weights.
   Independent check: PART_E's frozen-L arm (L and M at the initial state, relaxed weights) is stable to M = 32
   (err 2.9e-4 / 3.0e-3 / 2.5e-2 at M = 8/16/32), so the relaxed failure is the rebuilt-L feedback −q(X)ΔtK;
   q ≡ 0 removes that term identically, and the q ≡ 0 march equals option B to about 3 digits.
   Caveat: the heated spot moves at Mach 0.3, but over its 8–43 steps it does not separate option B from q ≡ 0
   (option B is linearly unstable there from acoustic CFL 1.53, but an entropy spot carries little counter-flow sound);
   the moving-gas discrimination is W3.
10. **Verdict.** Pass. q ≡ 0 is sufficient for stiff heat with L rebuilt at u_n: same Δt range as option B
   (stable to M = 32 on the wave, M = 64 on the heated spot), same or smaller error, same cost. The M = 64 / 128
   step-1 failures are common to option B and are a solver limit (PART_E E2.3: FD-product round-off amplified by the
   stiff heat polynomials), not a weight effect.

## W2. All-bin linear limits in moving gas (q ≡ 0 set against option B and the relaxed set)

1. **Task name.** All-wavenumber stability and inner-operator definiteness of each weight set in a uniform moving gas.
2. **Plain English.** Same analysis as PART_C C1a, with an independent vectorised implementation (`code/W/w_lin.py`):
   the step's 6×6 companion and its preconditioned chord symbol on the exact 3×3 Fourier symbols of every bin.
3. **Goal.** Where does each set become unstable (any bin) or make the inner solve indefinite, per Mach?
4. **Scheme.** Digest "Solver steps", L = L_ac at rest; companion with the −q(X)ΔtK term (zero for q ≡ 0); chord
   symbol A M⁻¹, A = E(X) − n_{n+1}(X)Z_N − n_d(X)Z_N Z_J, M = E(X).
5. **Test problem.** Uniform gas ρ = 1, p = 0.6, c = 1, velocity Mach·c, N = 64, all bins k = 1 … 32 (k = 32 fixed
   here, see the Nyquist incident; it changes no limit).
6. **Δt.** y = 0.1 … 25 (grid of PART_C), acoustic CFL = y/0.3927, M = CFL(1 + Mach)/0.9; no time march.
7. **Comparison.** PART_C's c1_linear outputs for option B and relaxed: my evaluator reproduces their ρ to 3e-10 and
   min Re μ to 1e-6 relative on every (Mach, y) row (`results/W/validate_allbin.json`).
8. **Measurement.** First acoustic CFL with ρ > 1 + 1e-9 in any bin (bin at onset), first with min Re μ ≤ 0; usable CFL
   = the smaller; population all 32 bins, linear-weight (upwind-5) symbols. WENO5-Z symbols (amplitude 1e-4) give the
   same or later onsets (≤ +0.3 CFL).
9. **Results** (`results/W/eval_base.json`). Acoustic CFL: ρ > 1 (bin) / μ ≤ 0 / usable.

   | Mach | option B | relaxed (with K) | q ≡ 0 set (PART_C) |
   |---|---|---|---|
   | 0 | – / 8.4 / 8.4 | – / 15.9 / 15.9 | – / 9.4 / 9.4 |
   | 0.05 | 3.57 (1) / 8.2 / 3.57 | 9.68 (14) / 14.6 / 9.68 | 13.4 (9) / 9.2 / 9.2 |
   | 0.1 | 2.04 (3) / 7.9 / 2.04 | 6.62 (16) / 12.1 / 6.62 | 9.42 (7) / 8.9 / 8.9 |
   | 0.2 | 1.78 (7) / 6.6 / 1.78 | 4.84 (16) / 6.4 / 4.84 | 5.09 (14) / 7.4 / 5.09 |
   | 0.3 | 1.53 (6) / 4.8 / 1.53 | 4.84 (14) / 4.3 / 4.33 | 4.07 (16) / 5.9 / 4.07 |
   | 0.4 | 1.53 (9) / 3.6 / 1.53 | 11.5 (15) / 3.6 / 3.57 | 3.57 (15) / 4.8 / 3.57 |
   | 0.5 | 1.53 (10) / 2.6 / 1.53 | 4.07 (11) / 2.8 / 2.80 | 3.31 (14) / 3.3 / 3.31 |
   | 0.6 | 1.53 (11) / 2.0 / 1.53 | 3.06 (16) / 2.6 / 2.55 | 3.06 (13) / 2.3 / 2.29 |
   | 0.7 | 1.53 (12) / 1.8 / 1.53 | 2.80 (18) / 2.0 / 2.04 | 3.06 (13) / 1.8 / 1.78 |
   | 0.8 | 1.53 (12) / 1.5 / 1.53 | 2.80 (19) / 1.8 / 1.78 | 3.06 (12) / 1.5 / 1.53 |
   | 0.9 | 1.53 (12) / 1.3 / 1.27 | 2.80 (19) / 1.5 / 1.53 | 3.31 (14) / 1.3 / 1.27 |

   Scalar and heat checks (fine grids of PART_C's c2_search, plus the heat axis to x = −1e4):

   | check | option B | relaxed | q ≡ 0 set |
   |---|---|---|---|
   | q₄ | 0 | −6.99e-3 | 1e-18 |
   | max ρ, |z_N| ≤ 2 / 2.5 / 3 | 2.105 / 3.15 / 6.25 | 1.000 / 1.13 / 1.41 | 1.006 / 1.12 / 1.35 |
   | Doppler first |z_N| with ρ > 1 at x_h = 0 / −0.5 / −2 | 0.0026 / 1.57 / 4.05 | 2.12 / 2.65 / 3.55 | 1.96 / 3.25 / 5.37 |
   | dissipation limit (acoustic CFL, scalar WENO locus) | 8.3 | 15.6 | 9.2 |
   | max ρ heat axis x ∈ [−1e4, 0], z_N left sector |z_N| ≤ 3 | 0.993 | 0.993 | 0.993 |
   | W_d < 0 and pole-free on [−100, 0] (spec) | yes | yes | yes |
   | W_d < 0 and pole-free on [−1e4, −100] | yes | NO (W_d > 0 somewhere) | NO (W_d > 0, pole from x = −402) |
   | local error / option B (mean of 9 small-z points) | 1 | 2.03 | 0.47 |
   | production-formula compatible (degrees) | yes | yes | yes |

   Consistency: option B 2.105 and 8.3, relaxed 15.6, q ≡ 0 set 1.006 / 9.2 / 0.47 equal digest A5 / PART_C values.
10. **Verdict (linear).** The q ≡ 0 set is NOT limited like option B. Its any-bin stability limit is close to the
    relaxed set's (better at Mach ≤ 0.2 and ≥ 0.7, worse at 0.3–0.5); its usable limit (incl. the inner operator) is
    9.2/8.9/5.1/4.1/3.6/3.3/2.3/1.8/1.5/1.3 at Mach 0.05/0.1/0.2/0.3/0.4/0.5/0.6/0.7/0.8/0.9, against the relaxed set's
    9.7/6.6/4.8/4.3/3.6/2.8/2.6/2.0/1.8/1.5 and option B's 3.6/2.0/1.8/1.5/…/1.3. Above Mach 0.5 all three sets are
    limited by the inner operator (bins 18–19, 3.4 cells per wavelength), not by stability. What the q ≡ 0 set loses:
    the at-rest dissipation limit (9.4 vs 15.9). One defect: n_{d,4} = +4.0e-6 > 0, so W_d changes sign at x ≈ −400
    and a growing-mode pole appears there (it needs |z_N| ≈ 450, but it is outside what the spec checked); the
    searches below require W_d < 0 and no pole on [−1e6, 0].

    **Run record.** Case: uniform gas Mach 0–0.9, all 32 bins of N = 64 (Δx = 1/64). Scheme: linearised step (companion
    with K, chord symbol with exact M). Δt: y 0.1–25 (acoustic CFL 0.25–64; M = CFL(1+Mach)/0.9). No march (t₀, T, steps
    n/a). Why: Q1 candidate check over all bins. What it does: per-bin spectral radius and min Re μ. Criterion:
    ρ ≤ 1 + 1e-9, Re μ > 0. Result: table. Code `code/W/w_eval.py`, `w_lin.py`; data `results/W/eval_base.json`.

## W3. Broadband 1D marches in moving gas with the q ≡ 0 set

1. **Task name.** Seeded-noise marches (all bins) at cells where option B is unstable.
2. **Plain English.** Every Fourier bin of a uniform moving gas is seeded with relative noise 1e-6; the step runs 30
   steps; each bin's growth over steps 10–30 is compared with the linear prediction (PART_C C1b design, copied).
3. **Goal.** Confirm W2: the q ≡ 0 set is stable where option B is not, and unstable exactly where predicted.
4. **Scheme.** Digest "Solver steps", L = L_ac at rest, residual with the linear-weight (upwind-5) flux (= the
   companion's operator), floored norm, τ_P/τ_in/τ_cg 1e-3, caps 10/100, ruled stop rule; weights switched in memory,
   order conditions and q ≡ 0 asserted (`code/W/wc_common.py`).
5. **Test problem.** N = 64 (Δx = 1/64), ρ = 1, p = 0.6, velocity Mach·c, + noise 1e-6 (seed 3); u₋₁ = u₀.
6. **Δt.** (Mach, y) = (0.3, 1.0) (0.3, 1.5) (0.3, 1.8) (0.1, 3.0) (0.5, 1.2) (0.7, 0.6); acoustic CFL
   2.55/3.82/4.58/7.64/3.06/1.53; M = 3.7/5.5/6.6/9.3/5.1/3.0. t₀ = 0 → 30 steps (T = 30Δt).
7. **Comparison.** Per-bin companion (prediction) and the state-based companion run from the measured state at step 10.
   Option B control at (0.3, 1.0) and (0.1, 3.0) queued.
8. **Measurement.** Per-bin geometric-mean growth, steps 10–30; steps, capped steps, stop clauses; f-calls per step
   (wall: only the item total, 570 s for the six cells incl. predictions, was recorded; later runs record wall per step).
9. **Results** (`results/W/c1_broadband_bbC.json`):

   | Mach, y (CFL) | predicted max ρ (bin) | measured max growth (bin) | state-based prediction, bins 1–22 | steps / capped | inner its/pass | f per step |
   |---|---|---|---|---|---|---|
   | 0.3, 1.0 (2.55) | 1.0000 | 1.019 (2) | equal to 3 decimals | 30 / 0 | 20 | 95 |
   | 0.3, 1.5 (3.82) | 1.0000 | 1.009 (4) | equal | 30 / 0 | 50 | 228 |
   | 0.3, 1.8 (4.58) | **1.1113 (15)** | **1.111 (15)** (bin 32: 1.154, see below) | equal | 30 / 2 | 85 | 393 |
   | 0.1, 3.0 (7.64) | 1.0000 | 1.033 (1) | equal | 30 / **30** | 95 | 685 |
   | 0.5, 1.2 (3.06) | 1.0000 | 1.017 (3) | equal | 30 / 0 | 62 | 280 |
   | 0.7, 0.6 (1.53) | 1.0000 | 1.018 (1) | equal | 30 / 0 | 33 | 155 |

   All steps stopped on the 1e-6 clause (no floor acceptance, no stop-rule failure). Growth slightly above 1 in the
   stable cells is the non-normal transient of the inconsistent start (PART_C saw 1.008–1.012 with the relaxed set);
   the state-based companion reproduces it bin by bin. Bins ≥ 23 decay to the solver-error floor, where measured and
   predicted factors part. Bin 32 (the alternating mode) has true ρ = 0.24–0.61 in these cells; its measured factor
   tracks the floor, which in the unstable cell grows with the unstable bin 15 (hypothesis; amplitude histories are
   recorded from item bb_C2 on to check it).
10. **Verdict.** Pass. Option B's linear limit at Mach 0.3 is acoustic CFL 1.53; the q ≡ 0 set marches 30 steps at
   CFL 2.55 and 3.82 with no growth beyond the transient, and grows at CFL 4.58 exactly in the predicted bin at the
   predicted rate (1.111 vs 1.1113). The inner solve is the practical limit before stability at low Mach: (0.1, 3.0)
   is stable but every step capped (min Re μ > 0 but small).

## W4. Searches for a q ≡ 0 set with the largest all-bin moving-gas limit

1. **Task name.** Hard-barrier search over the steady-state-preserving weight family, objective = the all-bin limit.
2. **Plain English.** The q ≡ 0 condition and the joint 4th-order conditions are linear, so they are built into the
   parametrisation (an affine family; free coordinates scaled by 0.3^k so that high powers are not over-weighted).
   Every candidate is scored by the all-bin linear analysis of W2 itself (not by a scalar Doppler proxy).
3. **Goal.** The largest usable acoustic CFL in moving gas (Mach 0.05–0.9), while keeping stiff heat and at-rest sound
   safe and the accuracy of the step.
4. **Scheme.** Step of the digest with candidate numerators (γ_E, E, P production unless stated).
   Hard barrier (any violation scores −1e3 − violation): W_d < 0 and no growing-mode pole on x ∈ [−1e6, 0] (stricter
   than the spec's [−100, 0]); ρ ≤ 1 + 1e-9 on the real axis and left sector; on the heat axis x ∈ [−1e4, 0] with z_N in
   the left sector |z_N| ≤ 3; on the scalar box with heat (x_h ∈ [−100, −0.5], y ∈ [0, 100], |z_N| ≤ 2 both signs);
   at rest, inner operator definite up to acoustic CFL ≥ 8.4 (option B's value); local error ≤ 1.5× option B.
   Objective: per Mach in {0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9}, CFL* = first acoustic CFL where any bin has
   ρ > 1 + 1e-9 or min Re μ ≤ 0 (coarse scan Δy = 0.2 + 7 bisections), M* = CFL*(1 + Mach)/0.9;
   score "min" = min M* + 0.1 mean M* over Mach > 0; score "ratio" = min over Mach > 0 of CFL*/REF (REF = the better
   of the relaxed and PART_C sets per Mach). Differential evolution (start population: PART_C's set — repaired to
   feasibility under the strict pole check by a violation-only Nelder–Mead — option B, the relaxed set projected,
   random points in a ±0.01 box), then Nelder–Mead; 20-min wall per run; JSON checkpoint every generation.
5. **Test problem.** As W2 (N = 64, all bins, linear-weight symbols) for the objective; final check on W2's fine grids.
6. **Δt.** y ≤ 8 (acoustic CFL ≤ 20.4) in the objective.
7. **Comparison.** Option B, relaxed, PART_C's q ≡ 0 set (W2).
8. **Measurement.** CFL* per Mach, local error, barrier checks; final full evaluation (`w_eval.py`).
9. **Results** (`results/W/search_*.json`, `weights_*.json`). CFL* at Mach 0 / 0.05 / 0.1 / 0.2 / 0.3 / 0.5 / 0.7 / 0.9:

   | family (free coefficients) | score | CFL* | local error / B |
   |---|---|---|---|
   | PART_C set (reference; infeasible under the strict pole check) | 3.22 | 9.35 / 9.06 / 8.69 / 4.87 / 3.99 / 3.23 / 1.66 / 1.22 | 0.47 |
   | degree 4 (9), score "min" | 3.46 | 10.0 / 9.70 / 7.21 / 4.66 / 3.60 / 2.58 / 2.04 / 1.35 | 1.11 |
   | production-compatible degree 5 (10), score "min" | 3.27 | 9.84 / 9.67 / 9.26 / 5.18 / 4.10 / 3.30 / 1.69 / 1.23 | 0.54 |

   The degree-5 run converged to a degree-4 set (n_{d,5} = 0, n_{d,4} = −7.7e-10, n_{n+1,5} = 0 by q ≡ 0). It improves
   PART_C's set at every Mach. The degree-4 "min" run trades Mach 0.1–0.5 for Mach 0.7–0.9: the score is dominated by
   the Mach-0.9 inner-operator limit, which no weight set can move far (item 10).
   **Candidate W1** = that set projected onto n_{d,4} = 0 exactly (change 7.7e-10; `code/W/w_project_nd3.py`):
   `results/W/weights_W_d5p_g0_p0_nd3.json`. Quick checks (full evaluation queued): all-bin limits
   ρ > 1 at acoustic CFL 13.4/9.7/5.35/4.33/3.82/3.31/3.31/3.06/3.06/3.31 (Mach 0.05/…/0.9), μ ≤ 0 at
   9.9 (rest)/9.7/9.4/7.6/6.1/4.8/3.6/2.3/1.8/1.5/1.3; W_d < 0 and pole-free to x = −1e9; heat axis max ρ 0.993;
   local error 0.54× option B; production-formula compatible.

   Coefficients of W1 (constant term first; γ_E, E, P production):
   n_{n+1} = 29/48, −0.66821112, 0.21738347, −0.03496161, 0.00104511;
   n_n = 5/12, −0.22493642, 0.03578522, 0.02196764, 0.00048370;
   n_{n−1} = −1/48, 0.00287834, −0.00849724, −0.00545559, 0.00013324;
   n_d = −1/8, 0.14262153, −0.02935589, 0.00212338, 0 (full precision in the JSON).

10. **Verdict (so far) and two structural results.**
   - (Pole at large stiffness.) For a degree-4 numerator n_d, as x → −∞: W_d ≈ n_{d,4}/(γ_E⁵|x|) and
     b = W_{n+1} + W_d x → −n_{d,4}/γ_E⁵. If n_{d,4} > 0, W_d > 0 there (PART_C's set, from x ≈ −400). If n_{d,4} < 0,
     a = −W_d → 0⁺ while b → |n_{d,4}|/γ_E⁵ > 0, so b² ≥ 4a beyond some x: a growing-mode pole ALWAYS exists far out.
     Hence n_{d,4} = 0 (n_d of degree 3, as in option B), and then the far field is pole-free iff
     (n_{n+1,4} + n_{d,3})² < 4 n_{d,3} γ_E⁵ with n_{d,3} > 0 (W1: ratio 0.71; option B: n_{n+1,4} = n_{d,3} = γ_E⁵, so the
     ratio is exactly 1 — a double root at infinity, on the edge but not crossing).
   - (Inner-operator bound for any weight set.) The order conditions fix W(0): n_{n+1}(0) = 29/48, n_d(0) = −1/8. For a
     slow mode that L does not see (z_L = 0) the chord symbol is μ = 1 − (29/48)z_N + z_N²/8 whatever the weights; with the
     upwind-5 convective symbol z_N = −C_conv G(θ), Re μ > 0 for all θ requires convective CFL C_conv < 2.1 (computed
     here). So no weight set can keep the scalar inner operator definite beyond acoustic CFL 2.1/Mach (2.33 at Mach 0.9,
     3.0 at Mach 0.7). The all-bin μ limits of every set tried (1.27–1.53 at Mach 0.9) sit below this bound; the gap is
     the 3×3 acoustic coupling. This is a scalar-model bound, not a proof for the 3×3 system.

## W5. Candidate W1: full check and marches

### W5a. Full scalar + all-bin evaluation (`results/W/eval_c1.json`)
Same checks as W2. W1: q coefficients ≤ 1.2e-16; order residual < 1e-12; max ρ on |z_N| ≤ 2 = 1.00006 (PART_C set
1.006, relaxed 1.000); min Re μ on |z_N| ≤ 2 = 0.227; scalar dissipation limit acoustic CFL 9.8 (PART_C set 9.2,
option B 8.3, relaxed 15.6); local error 0.54× option B (mean of 9 points, max 1.0); W_d < 0 and pole-free on
[−1e9, 0]; heat axis max ρ 0.993; production-formula compatible.
All-bin usable acoustic CFL (ρ > 1 any bin / μ ≤ 0): Mach 0: – / 9.93; 0.05: 13.4 / 9.68; 0.1: 9.68 / 9.42;
0.2: 5.35 / 7.64; 0.3: 4.33 / 6.11; 0.4: 3.82 / 4.84; 0.5: 3.31 / 3.57; 0.6: 3.31 / 2.29; 0.7: 3.06 / 1.78;
0.8: 3.06 / 1.53; 0.9: 3.31 / 1.27. At every Mach ≥ or = PART_C's set; versus the relaxed set: better at Mach
0.05–0.4 except 0.05 (9.68 = 9.68), equal at 0.4, better at 0.5 (3.31 vs 2.80), worse at 0.6–0.9 by 0.25 (inner
operator); at rest 9.9 vs 15.9.

### W5b. Broadband moving gas, W1 (`results/W/c1_broadband_bbW1.json`) and option-B control (`..._bbB.json`)
Case, scheme, Δt and measurement exactly as W3 (N = 64, Δx = 1/64, linear-weight flux, L_ac at rest, floored norm,
production τ/caps, ruled stop rule, 30 steps from t₀ = 0; growth over steps 10–30).

| Mach, y (acoustic CFL; M) | set | predicted max ρ (bin) | measured, same bin | steps / capped | f per step | wall s per step |
|---|---|---|---|---|---|---|
| 0.3, 1.0 (2.55; 3.7) | option B | 1.0905 (13) | grows: per-step ratio → 1.106 (beating), window mean 1.0853; state-based = measured to 4 digits | 30 / 0 | 105 | 0.76 |
| 0.3, 1.0 (2.55; 3.7) | W1 | 1.0000 | 0.975 (max over bins 1.019 = transient) | 30 / 0 | 93 | 0.45 |
| 0.3, 1.5 (3.82; 5.5) | W1 | 1.0000 | max 1.009 (transient) | 30 / 0 | 213 | 1.25 |
| 0.3, 1.8 (4.58; 6.6) | W1 | 1.0762 (15) | 1.0762 | 30 / 2 | 361 | 2.39 |
| 0.5, 1.2 (3.06; 5.1) | W1 | 1.0000 | max 1.017 (transient) | 30 / 0 | 264 | 1.51 |
| 0.5, 1.4 (3.57; 5.9) | W1 | 1.0283 (14) | 1.0271 | 30 / 30 | 698 | 5.76 |
| 0.7, 0.6 (1.53; 2.9) | W1 | 1.0000 | max 1.018 (transient) | 30 / 0 | 152 | 1.06 |
| 0.1, 3.0 (7.64; 9.3) | option B | 1.0289 (12) | per-step 1.0289 | 30 / 30 | 674 | 6.0 |
| 0.1, 3.0 (7.64; 9.3) | W1 | 1.0000 | max 1.033 (transient) | 30 / 30 | 664 | 7.9 |

State-based companion (run from the measured state at step 10) equals the measured per-bin growth to ≤ 2e-3 in bins
1–22 in every W1 cell. Bins ≥ 23 decay to the solver floor (bin 29 of the Mach-0.3, y = 1.8 cell: 1.5e-5 → 1e-9 by
step 9, then wanders at 1e-9); the large "growth" factors reported there (1.15) are floor noise. This reconciles the
bin-32 reading of W3. All steps stopped on the 1e-6 clause. Verdict: pass; W1 is linearly stable in moving gas where
option B grows, and unstable only where the all-bin prediction says, at the predicted rate. At acoustic CFL ≥ ~3.5
(Mach 0.5) and ~7.6 (Mach 0.1) every step caps the inner solve (100 iterations): the practical limit there is the
inner solver, for option B too.

### W5c. Stiff heat, W1 (`results/W/march_{wave,spot}_SxW_W_d5p_g0_p0_nd3.json`)
Case, scheme, Δt, measurement exactly as W1 (PART_E problems and "Sx" arm, only the weights changed to W1; machine
checks in `wE_stepE.py`). PART_E's RK3 references reused read-only.

| problem | M (CFL) | steps | W1: status / err | option B (SxB) err | PART_C set err | W1 f per unit time | W1 wall per unit time (t_f units) |
|---|---|---|---|---|---|---|---|
| wave | 4 (0.12) | 266 | ok / 7.72e-6 | 7.72e-6 | 7.72e-6 | 3.27e5 | 1.71e5 |
| wave | 8 (0.24) | 132 | ok / 1.53e-5 | 1.53e-5 | 1.53e-5 | 2.24e5 | 1.70e5 |
| wave | 16 (0.48) | 66 | ok / 3.05e-5 | 3.03e-5 | 3.05e-5 | 1.97e5 | 1.51e5 |
| wave | 32 (0.97) | 32 | ok / 6.05e-5 | 6.01e-5 | 6.05e-5 | 1.95e5 | 1.42e5 |
| wave | 64 (1.88) | 1 of 16 | fails step 1 | fails step 1 | fails step 1 | – | – |
| spot | 8 (0.24) | 346 | ok / 6.13e-5 | 6.13e-5 | 6.13e-5 | 2.52e5 | 3.77e5 |
| spot | 16 (0.48) | 172 | ok / 1.27e-4 | 1.26e-4 | 1.27e-4 | 1.95e5 | 1.42e5 |
| spot | 32 (0.96) | 86 | ok / 3.17e-4 | 3.13e-4 | 3.09e-4 | 2.06e5 | 3.26e5 |
| spot | 64 (1.93) | 41 of 42 | **fails step 41** (stall 9.5e-3 G0) | ok 3.52e-3 (4 floor acc.) | ok 2.55e-3 (3 floor acc.) | – | – |
| spot | 128 (3.78) | 1 of 21 | fails step 1 (capped) | fails step 1 | fails step 1 | – | – |

No capped step and no floor acceptance in any W1 passing cell; every step 1e-6. Wall-time units vary with laptop load
(t_f measured 0.6–2.6 ms during these runs); the f-call column is the reliable cost. At M = 64 on the heated spot all
three sets need 6–7 passes on steps 37–40 and stall at step 41: option B and the PART_C set are accepted there on the
floor (1.5e-4 and 1.3e-4 G0), W1 stalls higher (9.5e-3 G0) and fails the ruled rule. Diagnosis queued (replay of step
41 with FD step c = 1e-5 and with the production norm; M = 48 for W1 and option B).
