# X4 numerics lane — report (Opus lead, 2026-10-15)

Scope: plan v2 §5.1 items (a)–(e); Part II items (f), (g) and checks of F1–F3; Part III items (h)–(k) and Theorem D; the
items from Sanaa's 15:30 response ((j′) unrestricted degree search, E_DEG3, the degree-4 candidates, HEM-S naming).

How the work was done:
- All methods were written by the lead. Laptop only, float64 and mpmath/Fractions, no clipping.
- No ORCD calls, launches, deletions or kills.
- Two Sonnet helpers did mechanical work only:
  - S1 checked hashes and ran c1/c3/c4/c5 on a copy of the inputs;
  - S2 made the plots.
- Coefficient files are versioned JSON (`x4n-v1`). Each carries the sha256 of its generating script, of the core module
  and of its inputs.

**Consistency check (L003).** Every verdict below was checked against an independent route:
- exact rational solves against float lstsq (c3_strict, hem_coefficients);
- the boundary locus against direct root moduli;
- exact series against mpmath;
- the joint-linear rank against given-E rank;
- an exact algebraic identity (EW_ω(0) − 24c₅ = 7/60) that ties (c) to the known 7/1440.

No contradiction among our own numbers remains open.

Paths below are relative to `experiments/X4_hem_novelty/numerics/`.

---

## Headline findings (things that contradict or correct the plan)

1. **(a) The production numerators are already exact.**
   - `E27/.../pe_pfloor.json` was built by `o1_design.poly_exact_set` in double precision. Regenerating from the locked
     E reproduces it to 1.4e-16, with exactness defect 2.1e-16.
   - The "6-digit / 5e-6 exactness" problem of plan §4 exists only in the chat transcriptions `common.py` and
     `hem_coefficients.py`. Their defect is 5.3e-6 at function level and 2.45e-6 per coefficient.
   - Nothing needs regenerating in the runner.
   - Hazard: `hem_coefficients.py` (v1 and v3) defaults to `E_LOCKED` = a 6-digit rounding of E (off by 1.4e-6).
     Mixing its default numerators with the production E gives a 1.4e-6 exactness defect. The scheme lane must pass
     the full E.
2. **(b) The degree pattern in c5 is infeasible.**
   - c5 uses (4,4,2,2,3). Exact rank is 20 against 21 augmented: the system is inconsistent, and c5's "unique,
     residual 8.9e-6" is a least-squares compromise.
   - The plan text's pattern (4,4,3,2,3) is right: rank 21 = 21, unique.
3. **(c)/(f) The rational estimator constant at x→0 is 0.11585, not 7/60.**
   - EW_ω = −r₄/x has degree 2 and is not equal to 7/60 at 0. This is exact and expected:
     EW_ω(0) = 7/60 + 24c₅, with c₅ = −3.383e-5 the x⁵ coefficient of P/E − eˣ. The identity holds in exact arithmetic.
   - The free bound 0.1159h‖α‖ is 0.7% below the current estimator at x = 0, not equal to it.
   - F5's x² coefficient 0.0019315 comes from the 6-digit E. The locked E gives 0.00193190.
4. **(d) Theorem 3 holds for real z_L.** For complex z_L, A-stability in z_N fails beyond 86.24°, inside the claimed
   88.8° wedge.
5. **(i) Theorem D (sum-stability) is false at 85°.**
   - It holds only for |arg(−z_L)| ≤ 78.79° (bisection; deficit ≤ 1e-10).
   - At 85° it fails at |z_L| ≈ 3–6. For example, |ζ| = 1.084 at z_L = 5.14e^{i95°}, z_N = 0.376 − 2.229i,
     Re(z_L + z_N) = −0.072.
   - c9 tested only |x| ∈ {1, 10, 100}, which straddle the failure band.
   - For real z_L Theorem D is confirmed: deficit ≤ 2e-12 relative, down to −1e4; |ζ|(−10, 10.1) = 1.1052;
     |ζ|(−1, −1) = 0.1495.
6. **(j′) The minimal degree claims are corrected by exact rank.**
   - k = 2 with stiff decay: degree 2 is infeasible, with an algebraic proof. Degree 3 is feasible and stable.
   - k = 3 with stiff decay: degrees 2 and 3 are infeasible (exact rank). Degree 4 is feasible and stable in P/E, but
     HEM₃ is not A-stable in z_N (Enright k = 3 is not).
   - The "2k+1" statement and the degree-7 result are wrong as "minimal over all E". They hold only for a generic E.
7. **E_DEG3 is verified on every property except two:**
   - "r₄ within 13%" holds on the stiff side only. Near x = 0 the deviation is +27.6%; at −∞ it is +13.6%.
   - Its τ is not the minimax point of its own family: τ = 0.03126 gives sup 9.85e-3, against 1.19e-2.
   - E_DEG3 is sum-stable to at least 88°, wider than the locked E.
8. **(e) Restricted denominators (1−γx)⁵ are 128–1166× worse than pe_pfloor in transient fit.** C4's "100×" is
   optimistic, and pe_run itself is 871×.
   - Side fact: pe_run's γ = 0.27805 makes c₅ ≈ 0, so P/E has order 5 there.
9. **Process note:** the inputs folder got one byte-code file from me, `inputs/novelty/__pycache__/hem_coefficients.cpython-312.pyc`
   (15:04). It came from importing the module for (h). The other .pyc files there predate my runs. Nothing was deleted
   (no-deletion rule). All later runs used `python -I -B`.

---

## (a) rHEM₂ numerators from the locked E

**Formula.** h = 1, t_n = 0, x = hλ, N = u′ − xu, Ṅ = u″ − xu′. The step identity is

E u(1) − EW₁N(1) − EW_dṄ(1) − P u(0) − EW₀N(0) − EW_mN(−1) = 0

It is required as a polynomial identity in x for u = t^k, k = 0..3, plus the x⁰ coefficient for k = 4.

**Method.** Exact Gauss–Jordan over ℚ (`code/x4_exact.py`, `code/x4_ab_numerators.py`). E is converted exactly from
float64.

**Results.**
- Rank 21/21, so the solution is unique.
- P = trunc₄(E eˣ) exactly.
- W(0) = 29/48, 5/12, −1/48, −1/8 exactly.
- The production pattern (4,4,4,4,3) gives the same set: its extra top coefficients are exactly 0.

Differences between coefficient sets:

| comparison | max abs diff |
|---|---|
| regenerated vs production json | 1.4e-16 |
| downloaded c3_strict.solve_numerators_full on the locked E vs exact | 9.2e-16 |
| regenerated vs documented 6-digit set | 1.44e-6 (P), 4.8e-7 (W1), 3.3e-7 (W0), 4.5e-8 (Wm), 2.5e-7 (Wd) |
| c3 on the rounded E vs documented (reproduces the plan's "2e-6") | 2.0e-6 |

Exactness defect (max |coefficient| of the exact residual of the identities):

| set | defect |
|---|---|
| doc6 set with doc6 E | 2.45e-6 |
| doc6 set with locked E | 2.14e-6 |
| regenerated float64 | 1.5e-16 |
| production json | 2.1e-16 |

Function level, sup_x |D_J|, J = 0..3:
- doc6: 4.3e-6 to 5.3e-6 (this is the plan's "5e-6");
- regenerated: ≤ 1.1e-16.

File: `coef/rHEM2_locked_E_numerators_v1.json`.

## (b) HEM-S (one-step start; plan "HEM₁", renamed per Sanaa) for the locked E

**Data:** N₀, Ṅ₀, N₁, Ṅ₁. **Step:** E u₁ − EW₁N₁ − EW_d1Ṅ₁ = P u₀ + EW₀N₀ + EW_d0Ṅ₀.

Exact ranks:

| pattern (P, W1, W0, Wd0, Wd1) | strict only | strict + order 4 |
|---|---|---|
| (4,4,2,2,3) | unique | inconsistent (20 against 21); the lstsq residual 9.1e-6 is not a solution |
| (4,4,3,2,3) | 1-parameter family | unique (21/21) |

For the feasible pattern (4,4,3,2,3):
- W(0) = 1/2, 1/2, 1/12, −1/12 (Obreshkov / Padé(2,2)).
- P is identical to rHEM₂'s P, exactly.
- Exactness defect 5.6e-17.

File: `coef/rHEM1_locked_E_numerators_v1.json` (HEM-S for the locked E).

## (c)/(f) Embedded estimator EW_ω

**Definition** (exactness on the quartic remainder).
- r₄ := E − (4−x)EW₁ − (12−4x)EW_d + (4+x)EW_m. This is E times the step residual on u = t⁴.
- For a quartic N on slow-manifold data the rHEM₂ local error is h(EW_ω/E)α, with EW_ω := −r₄/x.
- α = hṄ_n − p₃′(0) = hṄ_n + ¼N_{n−1} + N_n − (5/4)N_{n+1} + ½hṄ_{n+1}. The coefficients are exact Fractions; F5's α
  is confirmed.

**Result.** EW_ω = 0.115854766469925 − 0.0155229414015034x + 0.00193189915691660x² (degree exactly 2).
- File: `coef/rHEM2_estimator_EWomega_v1.json`.

Checks:
- W_ω^rat(0) = 0.1158548 ≠ 7/60. The difference −8.12e-4 equals 24c₅ exactly. This is the homogeneous part
  (P/E − eˣ)(u_n − u_p) that is absent on slow-manifold data. Enright's 7/1440 is recovered at x = 0 for general data.
- Tail: W_ω^rat ~ −4.0362/x³. The exact W_ω ~ −4/x³ (Laplace: ω₃″(1) = 4). The limit ratio is 1.00905.
- Ratio W_ω^rat/W_ω on [−1e4, 0]: from 0.99304 (at x = 0) to 1.00897, so within 1%. This confirms F5's 1% claim and C4.
  - C4's r₄ ratio is the same function: r₄ = −xW·α-form.
- F5's printed polynomial differs from ours by 5.2e-6, 5.9e-8 and 4.0e-7. It reproduces our construction on the
  6-digit E (0.11585763, −0.01552308, 0.00193149). Its own deviation from exact is 0.88%.
- Bound: sup over x ≤ 0 and over rays to 88.8° of |W_ω^rat| = W_ω^rat(0). So the bound form is valid in the wedge.
- The constant estimator overestimates on stiff modes by (7/60)/|W_ω| = 47.8, 3.05e4 and 2.93e7 at x = −10, −100,
  −1000. The asymptote is 7|x|³/240 = |x|³/34.3; F5's "|x|³/35" is confirmed.

## (d) Theorem 3 on the full two-parameter grid (`code/x4_d_stability.py`, `x4_d_wedge.py`, `x4_d_origin_exact.py`)

**Method.**
- Characteristic polynomial: aζ² + bζ + c, with a = E − z_N EW₁ − z_N(z_L+z_N)EW_d, b = −(P + z_N EW₀),
  c = −z_N EW_m.
- A-stability in z_N for fixed z_L, by subharmonicity of the spectral radius, needs:
  - (i) no zero of a in Re z_N ≤ 0;
  - (ii) |ζ| ≤ 1 on z_N = iy for both signs of y;
  - (iii) EW_d(z_L) ≠ 0.
- Grids: 802 real z_L (0 and −1e-6 to −1e4) × 13,001 imaginary-axis points (y up to 1e7). Points near 1 were decided
  in mpmath at 50 digits.

**Real z_L.**
- A-stable for every z_L: min Re(zero of a) = 2.417 and min |EW_d| = 0.125.
- The largest root is decreasing in |z_L| (monotone, largest step −2.9e-8).
- Values match c4: 0.90697 (−0.1), 0.48194 (−1), 0.21119 (−3), 0.05644 (−10), 0.01738 (−30), 5.05e-3 (−100),
  5.11e-4 (−1e3), 5.13e-5 (−1e4).
- The independent left-half-plane grid agrees.
- The only "violations" are at z_L = 0, y < 7e-4, with |ζ| − 1 ≤ 3e-24. They come from float64 rounding of 29/48 etc.
  With exact x = 0 weights, |ζ(iy)|² − 1 = −y⁶/1152 − 7y⁸/73728 (exact series), which is strictly negative.
- Side fact: |P/E(z_L)| is not monotone (P/E < 0 on −18.3 > z_L > −41.0). The two-parameter radius still is.

**Complex z_L = r e^{i(π−φ)}.**
- A-stable in z_N for φ ≤ φ* = 86.244° (bisection, mpmath-confirmed). The radius is monotone in r for φ ≤ 80° and not
  at 85°.
- **Violations for φ ∈ (86.24°, 88.83°]** occur at r ≈ 5.4–6:
  - max |ζ| = 1.069 (86.5°), 1.240 (87°), 1.869 (88°), 3.47 (88.83°), at z_N ≈ −2.7i to −4.0i.
  - The z_N wedge then shrinks to A(88.25°), A(84.75°), A(76°) and A(63°).
- **So "off-axis A(88.8°)" is true for P/E alone (z_N = 0) but not for the scheme.**

## (e) Restricted denominator E = (1−γx)⁵ (`code/x4_e_gamma.py`)

- Within the scheme's construction P is forced: P = trunc₄(E eˣ), checked exactly for each γ. So the only free
  parameter is γ.
- Over the sweep γ ∈ [0.25, 0.40], step 0.0025:
  - all are A-stable in L (max |P/E(iy)| = 1 at y = 0; |P/E(0.1i)| − 1 < 0 in mpmath);
  - max |P/E| on x ≤ 0 is 1;
  - P/E has a negative lobe up to −0.050 at γ = 0.4.

| γ | sup\|P/E−eˣ\| | × pe_pfloor | principal-error ratio r₄/r₄,exact (x = −1, −10, −100, −1e4; x→0) |
|---|---|---|---|
| 0.25 | 1.71e-1 | 1166 | 0.87, 1.62, 3.02, 3.33; 0.83 |
| 0.27805 (pe_run) | 1.28e-1 | 871 | 0.95, 1.46, 2.50, 2.72; 1.000 (c₅ ≈ 0) |
| 0.30 | 9.19e-2 | 625 | 1.04, 1.32, 2.09, 2.25; 1.23 |
| 0.3547 (best γ) | 1.886e-2 | 128 | 1.36, 0.99, 1.29, 1.36; 2.13 |
| 0.40 | 5.06e-2 | 344 | 1.66, 0.79, 0.89, 0.91; 3.18 |

Theorem-3 spot checks for the restricted E pass (largest root on the imaginary z_N axis < 1 at z_L = −0.1 … −1e4).

**Diagnostic only: "Remez P"** (P freed except k Taylor conditions, minimax by LP, dense re-check). These change the
order and are never to be used as runner sets:
- k = 1: sup 1.3e-3 to 3.5e-3, but max |P/E(iy)| = 1.003–1.056, so it loses A-stability.
- k = 3: sup 4.8e-3 to 8.7e-3.

No restricted denominator approaches 1.47e-4. C4's "transient fit 100× worse" understates it (128× at best γ).
"Accuracy within 1.3–3×" is roughly right on the stiff side; the x→0 ratio reaches 3.18 at γ = 0.4.

## (g)/(k) HEM₃ (k = 3, order 5)

- **With the locked E** (`code/x4_fg_part2.py`): no pattern with deg P ≤ 4 is feasible, across 729 patterns by exact
  rank. This agrees with c10, which tested only the 6-digit locked E with deg P = 4.
  - Reason: strict accuracy on quartics plus order 5 at 0 forces P/E − eˣ = O(x⁶), and the locked E has c₅ ≠ 0.
  - The minimal unique pattern is (5,4,4,3,3,3). It has P/E(−∞) = −0.0707 and max |P/E(iy)| = 1.189, so it is not
    usable.
  - File (diagnostic): `coef/rHEM3_locked_E_numerators_v1.json`.
- **c10's statement "every HEM₃ pattern is infeasible" is true only for that E.** Part III's "needs degree 7" holds only
  for a generic E.
- **Stable degree 4** (`code/x4_k3deg4.py`):
  - The k = 3 stiff-decay family at deg 4 is a 1-parameter affine set (exact). On the τ grid, 56 points are admissible.
  - Chosen τ = −11/4000: poles 2.236 ± 4.160i and 3.794 ± 1.380i.
  - |P/E(iy)| ≤ 1 is certified exactly: |E|² − |P|² = Y³Q(Y) with Q having no positive root and Q(0) > 0.
  - |P/E| ≤ 1 on the negative axis; sup 1.19e-2.
  - W(0) = Enright k = 3 (307/540, 19/40, −1/20, 7/1080, −19/180).
  - **Not A-stable in z_N:** max root 1.061 at z_L = 0. The sampled sum-stability maximum is 1.054. This is consistent
    with Enright k = 3 being only stiffly stable (Daniel–Moore).
  - File: `coef/rHEM3_deg4E_numerators_v1.json`.
- `coef/rHEM3_deg7E_numerators_v1.json` (illustrative E = E_locked·(1 − x/4.157)²) is superseded. Keep it only as a
  feasibility witness.

## (h) Comparison with hem_coefficients.py (`code/x4_h_compare.py`)

Called with the full locked E, the max coefficient differences are:

| quantity | max diff |
|---|---|
| two-step | 9.2e-16 |
| HEM-S | 2.0e-15 |
| estimator | 4.8e-15 |

Called with its default `E_LOCKED` (rounded), the differences are:

| quantity | max diff |
|---|---|
| two-step | 1.9e-6 |
| HEM-S | 2.2e-6 |
| estimator | 2.9e-6 |

The v3 module's `E_DEG3` numerators match ours to 4.8e-15.

## (i) Theorem D, sum-stability (`code/x4_ijk.py`, `x4_i_crit.py`)

**Boundary locus.** For ζ = e^{iθ}, z solves A₂z² + A₁z + A₀ = 0, with
- A₂ = −EW_dζ²,
- A₁ = −(EW₁ + xEW_d)ζ² − EW₀ζ − EW_m,
- A₀ = Eζ² − Pζ.

The deficit is min_θ Re z + Re x. We used 7200 angles with local refinement, plus a direct grid of max |ζ| over
Re z ≤ −Re x and the zeros of a.

**Results.**
- Real x (0 to −1e4): deficit ≤ 2.1e-12 relative; interior max |ζ| ≤ 0.9999; zeros of a outside. **Confirmed.**
- Complex x at 0°, 30°, 60° and 80°, |x| ∈ {1, 3, 5.5, 10, 100}: confirmed on that grid.
- Bisection on a dense r grid gives **φ_D = 78.790°**. At 80° the worst deficit is −2.9e-5 relative; the direct check
  gives |ζ| = 1.000064 at x = 4.3e^{i100°}, z = 0.747 − 3.500i.
- Further failures:
  - at 85°, deficit −0.13 and |ζ| up to 1.17;
  - at 88°, |ζ| up to 2.33.
- Figure: `figs/fig4_sum_stability.png`.

## (j′) Unrestricted minimal degree (`code/x4_jprime.py`, `x4_F1_family.py`, `x4_F1_best.py`)

**Algebra.** The identity system is jointly linear in (E, numerators), with E₀ = 1. So for each deg E = d, the set of
all admissible E (any poles, real or complex) is an exact affine set, and infeasible ⇔ rank A < rank[A|b] (exact,
Fractions).

**Necessary condition (proof).** Take u = Σ_{k≤q} x^k t^k/k!. It is a polynomial solution with
N = −x^{q+1}t^q/q!. Exactness on it gives P/E = eˣ + O(x^{q+1}). The order-(q+1)-at-0 row adds one more power. So
k-step strict accuracy forces P/E − eˣ = O(x^{k+3}). For a type (d−1, d) approximant this needs 2d−1 ≥ k+2.

- **k = 2, d = 2 (stiff decay: deg P = 1) is infeasible.**
  - (Ee^x)₂ = (Ee^x)₃ = (Ee^x)₄ = 0 is 3 equations in (E₁, E₂). The first two force E₁ = −2/3 and E₂ = 1/6; the third
    is then 1/72 ≠ 0.
  - Equivalently, a (1,2) approximant has order ≤ 3.
  - Exact rank: 8 against 9.
- **Without stiff decay (deg P = 2), d = 2 is feasible and unique:** E is the Padé(2,2) denominator (poles 3 ± 1.732i).
  - Then |P/E| = 1 on the whole imaginary axis and P/E(−∞) = 1, with sup|P/E − eˣ| ≈ 1.
  - It passes "|P/E| ≤ 1 on both axes" but has no transient damping. Under the stiff-decay requirement, degree 2 is
    infeasible.
- **k = 2, d = 3** (pattern (2,2,1,0,1)):
  - Exact 1-parameter family E(τ) = 1 − (6τ+½)x + (4τ+1/12)x² − τx³. This is exactly (Ee^x)₃ = (Ee^x)₄ = 0.
  - Stable (poles Re > 0, |P/E| ≤ 1 on both axes) for τ ∈ [0, 0.2] on the scanned grid (the upper end is the grid edge).
  - Best sup is 9.85e-3 at τ = 0.03126. **The minimal stable degree for k = 2 is 3**, which confirms Sanaa's corrected
    lemma.
- k = 2, d = 4: a 3-dimensional E set. d = 5: every E (5-dimensional). d = 6: a 1-parameter family of numerators for
  each E.
- **k = 3, stiff decay:**
  - d = 2: infeasible (exact rank 7 against 8). d = 3: infeasible (14 against 15). These are exact proofs.
  - d = 3 passes the Taylor count, so k = 3 carries one extra condition beyond the Taylor ones for d < 7.
  - d = 4: 1-dimensional E set, with stable members (above).
  - d = 5: 3-dimensional; d = 6: 5-dimensional; d = 7: every E.
  - Given a generic E, d ≤ 6 is infeasible: exact ranks 23 against 24 (d = 5) and 29 against 30 (d = 6), for 3 random
    rational E each. d = 7 is unique (35/35).
  - **So the minimal stable degree for k = 3 is 4. "2k+1" is the minimal degree for an arbitrary E, not over all E.**
- k = 3 with all numerators of degree d: d = 2 is infeasible, and d = 3 is feasible with stable members (P/E not
  decaying).

Note: the transient fits found by this search (Nelder–Mead) are feasibility witnesses, not optima. For example, at
k = 2, d = 4 it found 2.8e-2, while Sanaa's candidates reach 4.1e-3.

## E_DEG3 (Sanaa 15:30) — verification (`code/x4_jprime.py`, `code/x4_sets.py`)

- E_DEG3 lies on the d = 3 family with τ = −E₃ = 0.032761268057629855. The given floats are off the exact family by
  4.3e-15. τ was used exactly.

| property | result |
|---|---|
| strict accuracy + order 4 | unique (11/11); W(0) exact; P = trunc₂(E eˣ) |
| exactness defect with the float E | 4.3e-15 |
| poles | 2.84147, 1.85109 ± 2.70476i, all Re > 0 |
| \|P/E(iy)\| ≤ 1 | **certified exactly**: \|E(iy)\|² − \|P(iy)\|² = 1.0733e-3·y⁶ = e²y⁶ ≥ 0 (corrected from a "y⁸" typo in the first issue); A(90°) |
| \|P/E\| on x ≤ 0 | ≤ 1 (negative lobe −0.0093) |
| sup\|P/E − eˣ\|, [−2000, 0] | **1.192e-2** (claim 1.2e-2) |
| A-stable in z_N for real z_L | yes; monotone; min Re(zero of a) 2.417 |
| sum-stability | real x: deficit ≤ 9e-13; complex: no failure at 30°–88° (scanned to 88°) |
| r₄ ratio (W_ω^rat/W_ω) | 0.957 to 1.276 over [−1e4, 0]: 1.276 at x = 0, 1.139 at −1, 0.959 at −5, 1.134 at −1e3, 1.136 at −∞ |
| EW_ω | the constant 0.1488559, so W_ω = 0.14886/E ~ −4.544/x³ |
| HEM-S for E_DEG3 | pattern (2,2,1,0,1), unique |
| match with hem_coefficients v3 | 4.8e-15 |

- Correction to "within 13%": it holds for x ≤ −1.1 and up to the −∞ limit (13.6%). Near x = 0 the deviation is
  27.6%, with the same 24c₅ mechanism as in (c).
- The minimax τ in this family is 0.03126 (sup 9.85e-3, a 1.21× better fit). This is an option; nothing was changed.
- **File for the scheme lane:** `coef/rHEM2_Edeg3_numerators_v1.json`. It holds the two-step numerators, EW_ω, HEM-S
  numerators, the exact 30-digit values, and the checks.

**The degree-4 candidates (3-digit poles from her table).** These E are off the d = 4 family: (Ee^x)₄ = −3.8e-5 and
−4.2e-6. They were projected by E₄ := −(E₃ + E₂/2 + E₁/6 + 1/24).

| candidate | projected poles | A-stable in L | sup | sum-stable | r₄ ratio |
|---|---|---|---|---|---|
| 3.17 ± 1.17i; 1.61 ± 3.56i | 3.147 ± 1.180i; 1.602 ± 3.573i | **NO**: max\|P/E(iy)\| = 1.00021 (exact certificate fails, Q(0) < 0); A(89.99°) | 4.41e-3 | real x yes; complex up to 85.46° | 0.987–1.046 |
| 5.06, 3.23; 1.90 ± 2.96i | 5.044, 3.235; 1.901 ± 2.961i | yes (certified) | 8.20e-3 | real yes; complex to ≥ 88° | 0.972–1.187 |

- The first candidate's A-stability cannot be confirmed from 3-digit poles. The full-precision E is needed.

## F1–F4 against the originals (c7–c10, smoke outputs in the coordinator's scratchpad)

- **F1 (c7):** the residuals 6.2e-2 / 4.3e-2 / 1.0e-2 are for (1−γx)^m with γ = 0.3 and one general degree-4 E.
  - They are least-squares failures for specific E, not proofs.
  - Our exact joint rank shows degrees 3 and 4 are feasible for special E. Degree 2 is infeasible (proved above).
  - c7's degree-5 "unique" and degree-6 "family 1" agree with ours.
- **F2 (c7):** identical. Our Hermite-integral weights equal an independent order-condition solve for k = 1..4,
  including γ₀ = −1/6, −1/8, −19/180, −3/32 and β = 3133/5760, 47/90, −41/480, 1/45, −17/5760 for k = 4.
- **F3 (c8):** max |ζ| on z_N = iy, z_L = 0:
  - rHEM₂: 0.99955 (y = 1), 0.9789 (2), 0.6666 (5), 0.3677 (10), 0.0911 (50).
  - BDF2: 0.9333, 0.7622, 0.4638, 0.3007, 0.1150.
  - SDIRK2-L: 0.9969, 0.9668, 0.7314, 0.4449, 0.0962.
  - All match c8. c7's "principal root" row (0.042 at y = 5) is a different quantity, since branch tracking switches.
  - Nuance: at z_L = −1 the amplification is not e^{−1} along the acoustic axis. It peaks at 0.482 at y = 3.33. F3's
    "matches e^{z_L}" holds at y = 0 only.
- **F4 (c8):** not independently reproduced, because the nonlinear mirror is out of scope. The c8 output matches the
  numbers quoted in Part II.
- **c9 (B):** agrees with (d). **c10 (b):** agrees with (g).

## Other plan [computed] numbers re-checked

- **C1:** confirmed in exact arithmetic.
  - p(1) = N, p′(1) = hṄ, p″(1) = h²N̈ − (1/6)h⁴N⁽⁴⁾ + (1/10)h⁵N⁽⁵⁾ − ….
  - AM4: p′(1) − hṄ = **−**¼h⁴N⁽⁴⁾. The plan's "+" sign is wrong; Sanaa has now accepted this.
  - The Laplace expansion holds (relative error 1e-74 at −1e4).
  - c1's "coefficient of N/(λ²h) = −0.0362" is cancelled by the (P/E)u_n term on slow-manifold data. It is not a
    defect: rHEM₂'s r₄ ~ 4.036/x² and r₅ ~ 8.036/x², both O(ε²).
- **C3:** confirmed exactly.
  - Strict accuracy alone is a 1-parameter family (rank 20/21); adding order 4 makes it unique.
  - One degree lower is infeasible: rank 16 against 17, even without the order-4 row.
  - All-degree-5 is a 2-dimensional family; P of degree 5 gives a 1-dimensional family.
- **C4:** 0.993–1.009 confirmed (0.99304 to 1.00897). The limits are 0.99304 at x = 0 and 1.00905 at −∞.

## Figures (S2, mechanical), in `figs/`

- fig1: radius against |z_L|.
- fig2: estimator ratio and tails.
- fig3: γ sweep.
- fig4: sum-stability against r.
- Captions are in `figs/CAPTIONS.md`.

## Files

- Code (lead), all in `code/`:
  - `x4_exact.py` (exact core)
  - `x4_ab_numerators.py`
  - `x4_c_estimator.py`
  - `x4_d_stability.py`, `x4_d_wedge.py`, `x4_d_origin_exact.py`
  - `x4_e_gamma.py`
  - `x4_fg_part2.py`
  - `x4_F1_family.py`, `x4_F1_best.py`
  - `x4_h_compare.py`
  - `x4_ijk.py`, `x4_i_crit.py`
  - `x4_sets.py`
  - `x4_jprime.py`
  - `x4_k3deg4.py`
- Outputs: `out/*.json` and logs. `out/x4_jprime_families.json` was parsed from the run-1 log (`out/x4_jprime_run1.log`).
- Coefficient files, all in `coef/`:

| file | contents |
|---|---|
| `rHEM2_locked_E_numerators_v1.json` | rHEM₂ numerators for the locked E |
| `rHEM1_locked_E_numerators_v1.json` | HEM-S for the locked E |
| `rHEM2_estimator_EWomega_v1.json` | EW_ω for the locked E |
| `rHEM2_Edeg3_numerators_v1.json` | E_DEG3: two-step, EW_ω, HEM-S |
| `rHEM3_deg4E_numerators_v1.json` | HEM₃ with a stable degree-4 E |
| `rHEM3_locked_E_numerators_v1.json` | diagnostic |
| `rHEM3_deg7E_numerators_v1.json` | superseded witness |

- Note to X3: `experiments/X3_numerics_lane/NOTE_FROM_X4.md`.
  - Overlaps: item 23 (refit; agree to park it), item 2a (use 78.8° / 86.2°, not 88.8°), item 4 (the F5 mechanism),
    item 5 (HEM-S).
  - No X3 work was stopped.
- Not loaded: `inputs/novelty_v3/E3_candidate.npy`. It is an object array and allow_pickle=False refused it. It was not
  needed, because E_DEG3 is in hem_coefficients v3.

---

## Bundle v4 (Sanaa 16:10–16:20): exact_hem.py, the rational E_deg3, Theorem D″, HEM_SCHEME_v1_1

Code: `code/x4_v2_deg3.py`. Output: `out/x4_v2_deg3.json`. Sanaa's scripts were run only on a copy, with `python -I -B`;
none were edited. Sha256: exact_hem.py `d2b99d76…`, hem_coefficients.py `6549c37b…`.

**1. Why exact_hem.py exits 1 — cause confirmed.**
- The deg5 block runs. Note that it uses the rounded 6-digit `E_LOCKED` (its P₄ is 1.6933e-5, not the production 1.7327e-5).
- The deg3 block fails with "inconsistent system". The float `E_DEG3` violates the two feasibility conditions
  e₀+3e₁+6e₂+6e₃ = 0 and e₀+4e₁+12e₂+24e₃ = 0 by 3.1e-15 and −2.5e-15. `to_fr(repr(·))` makes those floats exact
  decimals, so the exact system is inconsistent.
- **`E_DEG3_RATIONAL` passed as floats fails the same way.** 5/24 is not representable in binary: the conditions are
  off by 4e-17 and 8e-17, and to_fr(5/24) − 5/24 = 6.7e-18.
- It runs cleanly only with Fractions [1, −11/16, 5/24, −1/32]. The result is then P = [1, 5/16, 1/48],
  EW₁ = [29/48, −5/24, 1/32], EW₀ = [5/12, 1/48], EW_m = [−1/48], EW_d = [−1/8, 1/32].
- Suggested fix, for Sanaa to make: pass `Fraction` coefficients, or use `deg3_family(e)` with a Fraction e.

**2. `coef/rHEM2_Edeg3_numerators_v2.json`** (version x4n-v2; the scheme lane switches to it).
- Computed exactly from Fractions, then rounded to float64.
- Two-step numerators: identical to the closed form of D″ at e = −1/32.
- EW_ω = 7/48.
- HEM-S: P = [1, 5/16, 1/48], EW₁ = [1/2, −5/24, 1/32], EW₀ = [1/2, 1/48], EW_d0 = [1/12], EW_d1 = [−1/12, 1/32].
- The file also stores exact strings for every coefficient.
- **Diff against v1** (the lane point e = −0.0327613). These differences come from the different e, as expected:

| quantity | max abs diff |
|---|---|
| E₁, P₁, HEM-S P | 9.07e-3 |
| W1 | 6.05e-3 |
| W0, EW_ω | 3.02e-3 |
| Wd | 1.51e-3 |
| Wm, Wd0 | 0 |

**3. Theorem D″ checked independently. It holds, and the iff is confirmed.**
- **Closed form.** The numerators are affine in e. They equal the exact solve at e = −1/48, −1/10 and −7/3; with
  affinity and uniqueness, that covers every e.
- **Imaginary axis.** |E(iy)|² − |P(iy)|² = e²y⁶ (sympy, symbolic e). So P/E is A-stable for every e ≠ 0.
- **Real-axis sum-stability against e** (boundary-locus deficit, x down to −1e6):
  - e ≤ −1/48: no failure. The residual deficits of −1e-10 to −2e-8 at |x| = 1e6 are round-off; the exact
    certificate below excludes a real failure.
  - e > −1/48: it fails at exactly the predicted t = −x > 1/(1/8+6e):

| e | worst deficit | at x | predicted failure for t > |
|---|---|---|---|
| −0.020733 | −4.3e-6 | −3162 | 1667 |
| −0.020 | −2.8e-4 | −316 | 200 |
| −1/60 | −8.4e-3 | −100 | 40 |
| −0.001 | −0.56 | −56 | 8.4 |

- **Certificate.** We recomputed symbolically the polynomials of the D′ proof: M, EW₁+xM, A, −EW_m, A−D, B₁(−1), EW_ω,
  K(−1) and k₀−k₂.
  - G is exactly divisible by (1−c)², and K is quadratic in c.
  - K(1, x) = ρ₄(A−D)²/6 holds identically.
  - All coefficients in t are ≥ 0 for e = −1/32.
  - **The proof's table used the 6-digit E. The same certificate holds for the PRODUCTION E** (all coefficients
    positive; the smallest, in K(−1) and k₀−k₂, are 1.98e-9 and 1.08e-9). So Theorem D′ holds for the deployed set.
- **Rational E_deg3, e = −1/32:**

| property | result |
|---|---|
| poles | 2.88567, 1.89050 ± 2.74141i |
| A-stability in L | A(90°), certified exactly: \|E\|² − \|P\|² = (1/1024)y⁶ |
| \|P/E\| on x ≤ 0 | ≤ 1 (negative lobe −0.0066) |
| sup\|P/E − eˣ\|, [−2000, 0] | **9.87e-3**; matches the claim and is the minimum on the line (our earlier scan: τ = 0.03126 ≈ 1/32) |
| A-stable in z_N for real z_L | yes, monotone |
| sum-stability, real z_L | yes (exact certificate) |
| sum-stability, complex z_L | no failure at 30°–90°, including 89°, 89.5°, 89.9° and 90° (deficits about −2e-13, round-off) |
| r₄ ratio W_ω^rat/W_ω | **0.965 to 1.250** on [−1e4, 0]: 1.25 at x = 0 (EW_ω = 7/48 against 7/60), 1.167 at −∞ (tail −4.667/x³) |
| HEM-S | unique |

- **HEM₃ with E = Q₂,₃** (her pattern (2,2,1,0,0,1)):
  - Unique (12/12). Our exact numerators match hers: P = [1, 2/5, 1/20], EW₁ = [307/540, −3/20, 1/60],
    EW₀ = [19/40, 1/20], EW₋₁ = −1/20, EW₋₂ = 7/1080, EW_d = [−19/180, 1/60].
  - **Not A-stable in z_N:** the largest root on the imaginary z_N axis is 1.061 at z_L = 0. That is Enright k = 3,
    which is only stiffly stable. So it is not sum-stable either.

**4. HEM_SCHEME_v1_1.md against this report: mismatches.**
1. **§3.2 degree-5 table, its EW_ω row and the §5 HEM-S table are computed from the 6-digit E_LOCKED, not the
   production E.**
   - Example: P₄ = 1.6933e-5 against the production 1.7327e-5 (2.3%); EW_{n+1,1} = −0.2106335 against −0.2106321.
   - The sentence "the table above removes that [5e-6 floor]" is therefore false. Paired with the production E these
     numerators give a 1.4e-6 exactness defect.
   - Use pe_pfloor.json or `coef/rHEM2_locked_E_numerators_v1.json`, `rHEM1_…`, `rHEM2_estimator_…`.
2. **Locked-E complex sum-stability "fails from 78.95°"**: our bisection gives **78.79°** (worst near |z_L| ≈ 4.2;
   at 79.5°, |ζ| = 1.000016). Her own §6 sweep (78° passes, 79° fails) brackets our value.
3. **"Decoupling within 13% (degree 3)"** is false at both cubic points:
   - e = −1/32: 25% at x = 0, 16.7% at −∞;
   - lane point: 27.6% and 13.6%.
   - The cause is the same exact 24c₅ term as in (c).
4. **"EW_ω … reduces to 7/1440 at 0" / "within 1% of 7/60"** holds for the exact weight only. The rational value at 0 is
   7/60 + 24c₅: −0.7% for degree 5, and +25% for e = −1/32 (7/48).
   - The bound form EW_ω(0)·Δt‖α‖ was verified as an upper bound for degree 5 only (§(c)). For degree 3 it is not
     checked here.
5. **"P/E ∼ 2/x" for the cubic**: the tail is (2 + 1/(12e))/x, which is −(2/3)/x at e = −1/32. "2/x" holds only as
   e → −∞.
6. **Feasibility lemma / "HEM₃ minimal degree 3"**: true for her pattern (EW₀ of degree d−2). Under the strict
   stiff-decay pattern (EW₀ of degree d−3, matching the exact W_n ~ 1/x³ for k = 3) the minimum is 4 (our (j′)). The
   statement is pattern-dependent and should name its pattern.
7. **"HEM₃ (Q₂,₃) stability not analysed"**: it is not A-stable in z_N (1.061), as above.
8. **Theorem D′ "proved for the locked E"**: the proof's table is for the 6-digit E. It is confirmed here for the
   production E too (no change of verdict).
- Confirmed with no mismatch: the acoustic |ζ| ≥ 0.9995 for y ≤ 1; sup 1.47e-4; A(88.8°); "67× worse transient fit"
  (9.87e-3/1.47e-4); e = −1/32 is the best fit on the line; |E|² − |P|² = e²y⁶; the iff at λ = 1/2; the HEM₃ Q₂,₃
  numerators; the cubic numerators' closed form.
