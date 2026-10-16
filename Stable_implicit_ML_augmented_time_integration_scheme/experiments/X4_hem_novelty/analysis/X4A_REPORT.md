# X4A analysis report: HEM₂ / rHEM₂ theorems, literature, ledger audit

Date: 15 October 2026. Inputs: `inputs/NOVEL_SCHEME_PLAN_v2.md` (plan v2), `inputs/NOVEL_SCHEME_PLAN_v2_PART_II.md` (Part II, whose §II.5 replaces §5), scripts c1, c2, c4 (and c3/common, which they import).
Scripts c7 and c8 are not on the laptop. Every place that depends on them is marked **[c7]** or **[c8]**.
`main.tex` was not touched. The LaTeX blocks in §12 are ready to paste.

Throughout:
- **Proved** means a complete proof is written below.
- **Proved (computer-assisted)** means a proof that ends in a positivity certificate computed in exact rational arithmetic. The script is in `analysis/cert/`.
- **Checked** means numerical evidence only (grids or samples).

---

## 0. Summary of verdicts

| Item | Verdict |
|---|---|
| Thm 1(a): stiff-limit identity | **Proved.** It is an exact finite identity, not only an asymptotic one (§2.1). |
| Thm 1(a): osculation iff | **Proved** (§2.1). Lemma: no values-only method can satisfy the m = 1 condition for every smooth N (§2.2). |
| Thm 1(b), exact-φ HEM₂ | **Proved**, with a two-sided bound on the slow-manifold defect: \|δ_s\| ≤ h²·max\|N⁽⁴⁾\|/(6\|λ\|³) (§2.3). |
| Thm 1(b), rHEM₂ (locked E) | **Proved** from five Laurent identities, all verified in exact arithmetic (§2.4). c1's rational check is aimed at the wrong target: it leaves out the R(x)uₙ term. Read alone, its output would seem to refute SOSA for rHEM₂. |
| Values-only defect | **Proved:** the defect is +h³N⁽⁴⁾/(4λ²). The plan's sign for p'(1) − hṄ is wrong; it should be −h⁴N⁽⁴⁾/4. |
| Thm 1(c), PR, stiffness in L | **Proved** for exact-φ HEM₂ and EAM4. Error representation is exact; uniform bounds have explicit constants C₁ = 7T·M₅/1440, C₂ = M₄/6 (HEM₂) and C₂' = M₄/4 (EAM4); stiff asymptotics included (§3). |
| PR "1/75 vs 1/70" | **Reconciled.** 1/75 is the ε → 0 leading term. The refined prediction gives 71.68 and C2 measures 71.68. All 15 C2 numbers in tables A and D match the closed forms to within 1.3%. |
| Thm 1(c), PR, stiffness in N | **Proved** for HEM₂: \|e\| ≤ (7/90)ε²h⁵M₅ for ε ≤ 1.48, with asymptotic constant −(8ε²/(1+8ε))(7/1440)h⁵g⁽⁵⁾. EAM4 is unstable there. |
| Thm 1(c), rHEM₂ | **Checked** only: the rational/exact ratio is 0.999–1.005 in C2 and 0.993–1.009 for r₄ in C4. |
| Family theorem F2 (general k) | x = 0 weights **computed exactly** for k = 1..4 and they match the γ₀ quoted in Part II. SOSA and the PR constants for general k are **derived** (§4). The rigorous PR bounds are proved for k = 2 only. Enright 1974 could not be fetched, so the table itself is **unread**. |
| Thm 3: A-stable in z_N for every real z_L ≤ 0 | **Proved (computer-assisted, exact rationals)**, both for the exact numerators and for the documented 6-digit set (§5). |
| Thm 3: max over the left half-plane is attained on the imaginary axis | **Proved** (subharmonicity). |
| Thm 3: spectral radius decreasing in \|z_L\| | **Checked only** (81 grid values, monotone). Not proved. |
| Semilinear convergence (Hochbruck–Ostermann framework) | **Statement plus proof sketch.** One extra commutator-type hypothesis is needed for the h²Ṅ term. The open items are listed in §6. |
| Dallerit–Tokman 2025 | **Read in full.** Explicit Rosenbrock-type schemes; no derivative data at the new level; exact φ; no rational realisation. Thm 1(b) **does not shrink.** φ-order and strict accuracy coincide on the linear class exactly when R = eˣ (bridge proposition, §7.2). |
| Prop 4 (Daniel–Moore) | The hypotheses of WHN 1978 Thm 12 **are met at z_L = 0 only**. The barrier says nothing directly about z_L ≠ 0. Restating Prop 4 at z_L = 0 makes it correct for any number of steps (§7.4). |
| Prop 8 (conservation) | 1ᵀL = 0 holds **structurally** for the E31 energy-row L (file:line in §8). It is not executed. The one-line proof is necessary but not sufficient. Exactness also needs 1ᵀN = 0 and exact linear solves; in practice it holds to solver tolerance. |
| Ledger audit | 18 items reviewed. Over-statements flagged on items 3, 5, 6, 8, 9, 11, 12, 15 and 17, plus a name clash between HEM₁ and k = 1 (§10). |

**Consistency check (L003).**
- Every closed form was compared against an independent measurement: c2's `run`, re-executed. Tables A and D: 15 cells, ratios 0.987–1.010.
- The stiff-limit defect of rHEM₂ was compared against a 60-digit direct step: 0.1558/0.1584/0.1596 measured vs 0.1561/0.1585/0.1596 predicted.
- The Theorem 3 certificate was cross-checked against 20 000 random boundary-locus samples (minimum Re z_N = +1.0e-4) and against Helper N's ρ(z_L) grid: the grid max never exceeds the imaginary-axis max, as the maximum principle requires.
- None of my own numbers contradict each other.

---

## 1. Setting and notation

Linear model: u' = λ_L u + N, with x = hλ_L ≤ 0.

HEM₂ step:
```
u_{n+1} = e^x u_n + h[W_{-1}(x) N_{n-1} + W_0(x) N_n + W_1(x) N_{n+1}] + h² W_d(x) Ṅ_{n+1}
W_j(x) = ∫_0^1 e^{x(1-s)} l_j(s) ds
```
Here l_j is the cubic Hermite basis on the nodes s = −1, 0, 1, plus the derivative at s = 1. The interpolant is p(s) = Σ l_j N_j + l_d·hṄ_{n+1}, with p(1) = N_{n+1} and p'(1) = hṄ_{n+1}.

rHEM₂ replaces eˣ by R = P/E and each W by EW/E.
- E is the locked degree-5 denominator: the documented decimals, read as exact rationals.
- The numerators are the **unique** exact solution of strict accuracy (exact on u = tᵏ, k ≤ 3, identically in x) plus order 4 at x = 0, with degree pattern (P 4, W₁ 4, W₀ 3, W₋₁ 2, W_d 3). Uniqueness is re-established in exact arithmetic by `cert/x4a_thm3_certificate.py`.
- The x = 0 values come out exactly Enright's: 1, 29/48, 5/12, −1/48, −1/8.
- The documented 6-digit set agrees to within 4×10⁻⁷ in absolute terms. In relative terms the top coefficients differ by 2.3%: P₄ is 1.7327e-5 documented vs 1.6933e-5 exact, and W₀,₃ is 1.73e-5 vs 1.6933e-5.

Interpolation-error polynomials:
- ω(s) = (s+1)s(s−1)² ≥ 0 on [0,1] (Hermite).
- ω_A(s) = (s+2)(s+1)s(s−1) ≤ 0 on [0,1] (values-only cubic, EAM4).
- W_ω(x) = ∫₀¹ e^{x(1−s)} ω(s) ds, and W_{ωA} likewise.

Integration by parts, exact for any polynomial q:
```
∫_0^1 e^{x(1-s)} q(s) ds = Σ_{m≥0} [e^x q^{(m)}(0) − q^{(m)}(1)] / x^{m+1}        (I)
```
For x = −y < 0:
```
W_ω  =  4/y³ − 18/y⁴ + 24/y⁵ + e^{−y}( 1/y² + 2/y³ − 6/y⁴ − 24/y⁵ )
W_ωA = −6/y² + 22/y³ − 36/y⁴ + 24/y⁵ + e^{−y}( −2/y² + 2/y³ + 12/y⁴ − 24/y⁵ )
```
Limits at x = 0: W_ω(0) = 7/60 and W_{ωA}(0) = −19/30.

---

## 2. Theorem 1(a), (b): proofs

### 2.1 (a) Stiff-limit identity and the osculation criterion

**Statement.** Take any variation-of-constants (VOC) multistep method whose nonlinear term is replaced by a polynomial p(s) of degree q. For every x ≠ 0, exactly:
```
u_{n+1} = e^x u_n + h Σ_{m=0}^{q} [e^x p^{(m)}(0) − p^{(m)}(1)] / x^{m+1}
```
Consequently, as x → −∞ with the data fixed:
```
u_{n+1} = −Σ_{m=0}^{q} h p^{(m)}(1)/x^{m+1} + O(e^x)
```

**Proof.** Apply (I) with q = p and multiply by h. ∎

This is the plan's C1 formula. It is exact up to the eˣ terms, not merely asymptotic.

**Corollary (osculation iff).** Take the linear forced problem u' = λu + N(t). Its slow manifold is s(t) = −Σ_{m≥0} N⁽ᵐ⁾(t)/λ^{m+1}. The series is exact for polynomial N and asymptotic in 1/λ otherwise.

Write the numerical stiff limit in powers of 1/λ at fixed h, using x = hλ:
```
u_{n+1} ≃ −Σ_m h^{−m} p^{(m)}(1) / λ^{m+1}
```
Expansions in 1/λ are unique. So the coefficient of λ^{−(m+1)} equals −N⁽ᵐ⁾(t_{n+1}) if and only if p⁽ᵐ⁾(1) = hᵐN⁽ᵐ⁾(t_{n+1}).

The derivative is in s, and p(s) approximates N(t_n + sh). ∎

A correction to c1: its comment line uses the sign (−1)^{m+1} in "W_j = Σ(−1)^{m+1} l_j⁽ᵐ⁾(1)/x^{m+1}", and that sign is wrong for odd m. The correct coefficient is −l_j⁽ᵐ⁾(1)/x^{m+1}. Check with l = s: ∫e^{x(1−s)} s ds = φ₂(x) ≈ −1/x − 1/x². c1 only prints l_j⁽ᵐ⁾(1), so its printed numbers are unaffected. The plan's formula is correct.

### 2.2 Lemma: no values-only method has m = 1 osculation

**Lemma.** Suppose p is built only from values N(t_n + c_j h) at finitely many nodes c_j. Then p'(1) = hN'(t_{n+1}) cannot hold for every smooth N.

**Proof.** p'(1) = Σβ_j N(t_n + c_j h) is a linear functional of the node values. Choose a smooth bump N that vanishes at every node and has N'(t_{n+1}) ≠ 0. ∎

Hence no values-only exponential multistep method reproduces the second slow-manifold term for general smooth N. This includes the Dallerit–Tokman and Hochbruck–Ostermann exponential Adams classes, whose nodes c_j carry values of r only. Such a method can still be exact for polynomials up to its degree.

### 2.3 (b) Exact-φ HEM₂, with explicit defect

Hermite conditions at s = 1 give p(1) = N_{n+1} and p'(1) = hṄ_{n+1}. By the corollary, the first two slow-manifold terms are exact.

**Quantitative statement.** The slow manifold s satisfies the VOC formula. So the slow-manifold defect δ_s = s(t_{n+1}) − [step applied to s] is
```
δ_s = h ∫_0^1 e^{x(1-σ)} (N − p)(σ) dσ
    = h ∫_0^1 e^{x(1-σ)} ω(σ) h⁴ N[t_{n-1},t_n,t_{n+1},t_{n+1},t_n+σh] dσ
```
Since ω ≥ 0, the mean-value theorem for integrals gives
```
δ_s = (h⁵/24) W_ω(x) N^{(4)}(ξ)
```
By Lemma 3.1 below, 0 < W_ω(x) ≤ 4/|x|³. Therefore
```
|δ_s| ≤ h² max|N^{(4)}| / (6|λ|³)
```
The third term is also exact up to O(h²/λ³).

The constant is sharp: W_ω·|x|³ → 4. Equivalently, p''(1) = h²N̈(t_{n+1}) − (h⁴/6)N⁽⁴⁾(ξ), because (N − p)''(1) = ω''(1)·D(1) = 4D(1).

For values-only EAM4 (nodes −2, −1, 0, 1): ω_A ≤ 0 on [0,1], and Lemma 3.1 gives |W_{ωA}| ≤ 6/x². Hence
```
δ_s^A = (h⁵/24) W_ωA N^{(4)}(ξ),   |δ_s^A| ≤ h³ max|N^{(4)}| / (4λ²)
```
The leading term is +h³N⁽⁴⁾/(4λ²). The plan's "c" is therefore exactly 1/4.

Sign correction to the plan's C1: p'(1) − hṄ = −h⁴N⁽⁴⁾/4 at leading order, not +. Check with N = s⁴: p = s⁴ − ω_A, so p'(1) = −2 while hṄ = 4.

### 2.4 (b) rHEM₂ (locked E): proof via Laurent identities

Here R(x) = P/E decays only algebraically: R ≈ −0.0354/x with the exact numerators, or −0.0362/x with the documented set. So the term R(x)uₙ is **not** negligible in the stiff limit.

c1 drops it. It then reports "coefficient of N/(λ²h) = −0.036 (target 0)" and "Ṅ/λ² = −0.9639 (target −1)". Put back R(x)uₙ with uₙ = −Nₙ/λ − Ṅₙ/λ²: it contributes +0.0362 N/(hλ²) − 0.0362 Ṅ/λ². The totals become 0 and −1.00006, the residue being the 6-digit rounding. c1's "N̈/λ³ = −2.59 (target −1)" line has the same omission.

**Laurent facts at x = ∞.** These were verified in exact arithmetic by `cert/x4a_thm1_checks.py` and the sympy session. With cₘ(·) denoting the coefficient of x^{−m}:
```
c₀(all weights, R) = 0
c₁(W₁) = −1,   c₁(W₀) = c₁(W₋₁) = c₁(W_d) = 0
c₂(W₁) = c₂(W₋₁) = 0,   c₂(W_d) = −1,   c₂(W₀) = c₁(R) = −635/17949
```
They follow from the degree pattern together with the identities W₁,₄ = −E₅, W_d,₃ = −E₅, W₁,₃ = −E₄ and P₄ = W₀,₃, which are top-degree coefficients of the strict-accuracy identities. In particular c₂(W₀) = c₁(R) follows from E − P + x(W₁ + W₀ + W₋₁) ≡ 0.

**Claim.** For every smooth u, the step residual
```
ρ[u] = u(1) − R u(0) − Σ W_j (u' − x u)(s_j) − W_d (u'' − x u')(1)        (h = 1)
```
has a Laurent expansion starting at x^{−2}.

**Proof.**
- Order x⁰: u(1) + x·(−1/x)u(1) = 0.
- Order x^{−1}: the terms are −c₁(R)u(0), +u'(1) from −W₁u'(1), +c₂(W₀)u(0) from xW₀u(0), and −u'(1) from xW_d u'(1). Their sum is zero.

Both cancellations are pointwise identities in the data, so they hold for every smooth function. ∎

Every Laurent coefficient functional annihilates cubics, because strict accuracy holds for all x. A Peano-kernel bound then gives
```
δ_s = (h⁴/24) s^{(4)} r₄(x) + O(h⁵ s^{(5)} x^{−2})
```
Here r₄(x) is the residual on t⁴, with r₄·x² → 4.0354. Using s⁽⁴⁾ = −N⁽⁴⁾/λ + O(λ⁻²):
```
δ_s ≈ −(4.0354/24) h² N^{(4)} / λ³
```
The first two slow-manifold terms are exact; the third is exact up to O(h²/λ³). This is SOSA for rHEM₂, for every smooth N.

Higher residuals also decay as x^{−2}: the residual on t⁵ has leading coefficient 8.035 and on t⁶ 16.07, as the claim requires.

**Check.** A 60-digit direct step on u' = λu + cos t, with uₙ on the manifold, gives err·λ³/h² = 0.1558, 0.1584, 0.1596 for h = 0.2, 0.1, 0.05. The prediction (4.0354/24)·cos(t_n + 2h/5) gives 0.1561, 0.1585, 0.1596. Output: `cert/thm1_checks.out`, part (iii).

---

## 3. Theorem 1(c): Prothero–Robinson

### 3.1 Lemma: weight-function bounds (all proved)

Define
```
F(x)   := |x| W_ω(x) / (1 − e^x)
F_A(x) := |x| |W_ωA(x)| / (1 − e^x)
```
For all x < 0:

**(i) F(x) ≤ max_{[0,1]} ω = 0.20172** (attained at s = 0.39039) **and F(x) ≤ 4/x².**

**(ii) F_A(x) ≤ max_{[0,1]} |ω_A| = 1** (attained at s = (√5 − 1)/2, since ω_A = q(q − 2) with q = s² + s) **and F_A(x) ≤ 6/|x|.**

Both inverse-power bounds are sharp as x → −∞.

**Proof of the first bounds.** Note (1 − eˣ)/|x| = ∫₀¹ e^{x(1−s)} ds. So F and F_A are averages of ω and |ω_A| under a probability density, and are bounded by the maxima.

**Proof of F ≤ 4/x².** Put y = −x. The claim is equivalent to y³W_ω ≤ 4(1 − e^{−y}). Using the closed form, this is equivalent to H(y) ≤ 0, where
```
H(y) = y³ + 6y² − 6y − 24 + (24 − 18y) e^y
```
Then H(0) = H'(0) = H''(0) = 0 and H'''(y) = 6 − (30 + 18y)eʸ < 0 for y ≥ 0. Integrating three times gives H ≤ 0.

**Proof of F_A ≤ 6/|x|.** This is equivalent to H_A(y) ≤ 0, where
```
H_A(y) = 8y³ − 2y² − 12y + 24 + e^y(−22y² + 36y − 24)
```
Then H_A, H_A', H_A'', H_A''' all vanish at 0 and H_A'''' = −eʸ(22y² + 140y + 144) < 0. ∎

Numerical confirmation on 1401 points in y ∈ [10⁻⁴, 10⁵] (`cert/thm1_checks.out`, part (i)): sup x²F/4 = 0.99996 and sup |x|F_A/6 = 0.99996.

F ≤ 7/60 (the value at x = 0) also holds on the grid, with sup ratio 0.999993. I have not proved it; the proof uses the 0.2017 bound instead.

### 3.2 Theorem PR-L (stiffness in L)

**Setting.** u' = λu + φ(t) with φ = g' − λg and λ = λ_L ≤ 0. This is c2 with λ_N = 0; the exact solution is g. Let x = hλ, ε = 1/|x|, M_j = max_{[0,T]}|g⁽ʲ⁾|, and start exactly (e₀ = e₁ = 0).

**(1) Exact error representation.**
```
e_n = −Σ_{k=1}^{n−1} e^{(n−1−k)x} d_k
d_k = (h⁴/24) W_ω(x) [ h g^{(5)}(ξ_k) + |x| g^{(4)}(η_k) ]
```
Proof:
- The recursion e_{k+1} = eˣe_k − d_k is exact, because λ_N = 0 means there is no feedback through N.
- The defect is d_k = h∫e^{x(1−s)}(φ − p_k).
- φ − p_k = ω·h⁴φ[t_{k−1}, t_k, t_{k+1}, t_{k+1}, t_k + sh], and the divided difference is linear in φ = g' − λg.
- Apply the mean-value theorem for integrals to each part separately; this is valid because e^{x(1−s)}ω ≥ 0.

**(2) Uniform bound.**
```
|e_n| ≤ (h⁴/24) [ M₄ · min(0.2017, 4ε²) + M₅ · min(7T/60, 4hε³) ]
```
Hence the plan's form holds:
```
|e_n| ≤ C₁ h⁴ + C₂ h⁴ ε²,   C₁ = 7 T M₅ / 1440,   C₂ = M₄ / 6
```
Proof:
- The |x|g⁽⁴⁾ part sums to (h⁴/24)M₄F(x); apply Lemma 3.1.
- For the h g⁽⁵⁾ part, Σ e^{jx} ≤ min(n, 1/(1 − eˣ)). Also W_ω(x) ≤ W_ω(0) = 7/60 (since e^{x(1−s)} ≤ 1 and ω ≥ 0), and hW_ω/(1 − eˣ) = hF/|x| ≤ 4hε³.

**(3) Stiff asymptotics.**
```
e_n = −(ε²/6) h⁴ g^{(4)}(η) (1 − 9ε/2 + O(ε²)) + O(h⁵ε³ M₅) + O(e^{−1/ε})
```
The factor 1 − 9ε/2 comes from W_ω = 4ε³ − 18ε⁴ + 24ε⁵.

**EAM4** (exact-φ, values-only, nodes −2..1). Same structure, with W_{ωA} < 0:
```
|e_n| ≤ (h⁴/24) [ M₄ · min(1, 6ε) + M₅ · min(19T/30, 6hε²) ]
      ⇒  C₁' = 19 T M₅ / 720,   C₂' = M₄ / 4
e_n = +(ε/4) h⁴ g^{(4)}(η) (1 − 11ε/3 + O(ε²)) + O(h⁵ε² M₅)
```

**Ratio.** HEM₂/EAM4 → −(2/3)ε. This is the plan's 1/75 at ε = 1/50.

**The 1/75 vs 1/70 gap: three corrections, all computed.**
- The O(ε) factors: (1 − 4.5ε)/(1 − 3.667ε) = 0.983 at ε = 0.02.
- The Peano centres differ. The weight concentrates at s = 1, so the divided difference sits at the mean of its nodes: t_n + 2h/5 for HEM₂ and t_n − h/5 for EAM4. With t_n = T − h, these give g⁽⁴⁾(T − 3h/5) and g⁽⁴⁾(T − 6h/5). At T = 2, h = 0.05 that is a factor 1.066.
- Together: predicted 71.68, measured 71.68. The plan's "70" is a rounded 71.2–71.7.

C2 table D re-executed against these closed forms (`cert/thm1_checks.out`, part (ii-b)):

| h | ε | HEM meas/pred | EAM4 meas/pred | EAM4/HEM measured | predicted | leading 3/(2ε) |
|---|---|---|---|---|---|---|
| 0.2 | 0.005 | 0.9936 | 0.9870 | 190.16 | 191.42 | 300 |
| 0.1 | 0.010 | 0.9990 | 0.9976 | 129.86 | 130.04 | 150 |
| 0.05 | 0.020 | 1.0004 | 1.0003 | 71.68 | 71.68 | 75 |
| 0.025 | 0.040 | 1.0007 | 1.0010 | 37.89 | 37.88 | 37.5 |
| 0.0125 | 0.080 | 1.0009 | 1.0012 | 20.26 | 20.25 | 18.8 |

These rows also explain c2's "order ≈ 2" for HER and "≈ 3" for EAM4 at fixed λ_L. The errors scale as h⁴ε² = h²/λ² and h⁴ε = h³/|λ|.

### 3.3 Theorem PR-N (stiffness in N; λ_L = 0, λ_N = λ < 0, z = hλ, ε = 1/|z|)

The weights are Enright's constants and φ = g'. Hence d_k = (7/1440)h⁵g⁽⁵⁾(ξ_k). The error obeys
```
a e_{n+1} = b e_n + c' e_{n−1} − d_n
a  = 1 + 29|z|/48 + z²/8
b  = 1 − 5|z|/12
c' = |z|/48
```

**Bound.** For |z| ≥ z* = (√5641 − 67)/12 ≈ 0.6755, i.e. ε ≤ 1.48, we have (|b| + |c'|)/a ≤ 1/2. The proof splits at |z| = 12/5 and reduces each side to a quadratic inequality. Hence sup|e| ≤ 2 sup|d|/a, and since a ≥ z²/8:
```
|e_n| ≤ (7/90) ε² h⁵ M₅        (e₀ = e₁ = 0)
```

**Asymptotics.** The characteristic value at ζ = 1 is a − b − c' = (z²/8)(1 + 8ε), and both roots are O(ε). So for slowly varying d:
```
e_n = −(8ε²/(1+8ε)) (7/1440) h⁵ g^{(5)}(T − 5h/7) + O(h⁶ε²)
```
The centre is the ω-weighted node mean of the last defect, s̄ = 3/7.

Re-execution of c2 table A (h = 0.05):

| λ_N | ε | meas/pred |
|---|---|---|
| −10² | 0.2 | 0.990 |
| −10³ | 0.02 | 0.995 |
| −10⁴ | 0.002 | 0.999 |
| −10⁵ | 0.0002 | 1.010 (roundoff level, 3.8e-15) |

The formula also reproduces the "×87, ×98 per decade" of C2: (z²/8 − z) ratios are 44.6, 87.6 and 98.6, against measured 44.4, 87.3 and 97.5.

EAM4 has a bounded real stability interval, (−6, 0), so the comparison has no EAM4 counterpart; C2 shows it exploding.

**Note.** The stiff-in-N error is h⁵ε², one power of h better than the stiff-in-L error h⁴ε². In stiffness in L the forcing φ = g' − λg carries a factor λ. This bears on the division of labour (§9).

### 3.4 rHEM₂ (checked, not proved)

Strict accuracy gives d^r = (h⁴/24)r₄(x)g⁽⁴⁾ + …, with recursion factor R(x) = P/E.

Evidence:
- c4: r₄^rat/r₄^exact ∈ [0.993, 1.009] on [−10⁴, −10⁻³].
- c4: max|P/E| on (−∞, 0] is 0.999.
- c2 RAT/HEM ∈ [0.999, 1.005].

So Theorem PR-L should hold for rHEM₂ with C₂ multiplied by at most 1.009. That multiplier is grid-based and not proved. A proof would need sup_x |x|²|r₄^rat|/(1 − R) ≤ 4.04 on all of (−∞, 0); the endpoint value is 4.035.

---

## 4. Family theorem (Part II F2)

HEM_k is VOC with the Hermite interpolant of degree k+1 through N_{n−k+1}, …, N_{n+1} and Ṅ_{n+1}.

**Exact x = 0 weights**, computed in rational arithmetic (values from oldest to newest; then the weight on hṄ_{n+1}):

| k | weights on N | weight on hṄ_{n+1} |
|---|---|---|
| 1 | 1/3, 2/3 | −1/6 |
| 2 | −1/48, 5/12, 29/48 | −1/8 |
| 3 | 7/1080, −1/20, 19/40, 307/540 | −19/180 |
| 4 | −17/5760, 1/45, −41/480, 47/90, 3133/5760 | −3/32 |

The γ₀ values agree with Part II. I could not compare them with Enright's Table 1, because Enright 1974 could not be fetched: SIAM is behind a challenge and there is no open copy (log item 7). The c7 cross-check is not on the laptop.

**Theorem (family; derived; rigorous bounds for k = 2 only).** Let ω_k(s) = (s − 1)²∏_{j=0}^{k−1}(s + j). It is ≥ 0 on [0,1], so the mean-value argument of §2.3 applies.

(i) Exact-φ HEM_k has local defect (h^{k+3}/(k+2)!)·W_{ω_k}(x)·N^{(k+2)}(ξ). It has order k+2.

(ii) SOSA holds for every k, since p(1) and p'(1) are interpolated. The slow-manifold defect is ~ (2h^k/((k+1)(k+2))) N^{(k+2)}/|λ|³, because ω_k''(1) = 2·k!.

(iii) Asymptotic PR-L constant: e ≈ −(2/((k+1)(k+2)))·ε²h^{k+2}g^{(k+2)}. The values-only (k+1)-step EAM of the same order gives +(1/(k+2))·ε h^{k+2}g^{(k+2)}. The ratio is 2ε/(k+1); at k = 2 this recovers 1/6, 1/4 and 2ε/3.

(iv) A-stability in z_N at z_L = 0 holds only for k ≤ 2. For k ≥ 3 the order k + 2 exceeds 4, so WHN Thm 12 (§7.4) forbids A-stability. This agrees with the "stiffly stable to k = 7" quoted from Enright's Table 2, which I have not read. Theorem 3 is certified for k = 2 only.

**Naming clash to fix in the paper.** Part II's k = 1 member (nodes 0, 1 plus Ṅ₁; order 3; weights 1/3, 2/3, −1/6) is **not** the "one-step HEM₁" of Prop 6 / C5 (data N₀, Ṅ₀, N₁, Ṅ₁; Padé(2,2); order 4). Use different names, for example HEM_k for the family and OHEM₁ for the start.

---

## 5. Theorem 3: two-parameter A-stability

**Statement (proved, computer-assisted).** Consider rHEM₂ with the locked E. Take either the unique exact strict-accuracy numerators or the documented 6-digit numerators. Then for every real z_L ≤ 0:

(a) z_L < 0: every root of the characteristic quadratic
```
[E − z_N W₁ − z_N(z_L + z_N) W_d] ζ² − [P + z_N W₀] ζ − z_N W₋₁ = 0      (numerators at z_L)
```
satisfies |ζ| < 1 for all Re z_N ≤ 0, including z_N → ∞ (where ζ → 0).

(b) z_L = 0: the scheme is Enright's method in z_N. Then |ζ| < 1 for Re z_N ≤ 0 with z_N ≠ 0. At z_N = 0 the roots are ζ = 1 (simple) and 0. So the scheme is A-stable.

(c) ρ*(z_L) := sup_{Re z_N ≤ 0} ρ is attained on the imaginary axis (or at z_N = 0), and ρ*(z_L) < 1 for z_L < 0.

**Proof.**

1. **Sign facts, from exact coefficients.** On z_L = −y ≤ 0, every coefficient of E(−y) and of −W_d(−y) is positive. So E > 0 and ω_d := −W_d > 0, and the leading coefficient of the quadratic in z_N below never vanishes.

2. **Boundary locus.** For ζ = e^{iθ}, the equation is quadratic in z_N. Divide by −W_d ζ² and set w = −z_N:
   ```
   w² + S w + 𝒫 = 0
   ω_d S = (W₁ + z_L W_d) + W₀ ζ̄ + W₋₁ ζ̄²
   ω_d 𝒫 = E − P ζ̄
   ```

3. **Complex Hurwitz criterion for degree 2** (Bilharz/Frank). The polynomial w² + (a₁ + ib₁)w + (a₂ + ib₂) has both roots in Re w < 0 if and only if a₁ > 0 and a₁²a₂ + a₁b₁b₂ − b₂² > 0. A 20 000-sample random test gives 0 mismatches. Clearing ω_d³ > 0, both boundary-locus roots satisfy Re z_N > 0 if and only if
   ```
   A₁ := W₁ + z_L W_d + W₀ c + W₋₁(2c² − 1) > 0
   Q  := A₁²(E − Pc) − A₁(1 − c²)(W₀ + 2c W₋₁) P − ω_d P²(1 − c²) > 0
   ```
   with c = cos θ. The sine enters only squared, so Q is a polynomial in (z_L, c).

4. **Hand check at z_L = 0.** Q = (3 − c)(1 − c)³/576 ≥ 0, with equality only at θ = 0, where the roots are z_N = 0 and z_N = 8. I derived the same factor by hand, as 8(1 − c)³(3 − c)/9 times the normalisation. This is an independent proof of Enright's A-stability.

5. **Certificate.** Substitute z_L = −y and c = 1 − 2v, then v = t/(1+t), and clear (1+t)^{deg_v}. Every coefficient of the resulting polynomials in (y, t) is ≥ 0:
   - A₁: 15 monomials, constant term 1.
   - Q: 67 monomials. The pure-y monomial y¹ and the pure-t monomial t³ are positive.
   - The edge v = 1 (θ = π) is checked separately; all coefficients are positive.

   Hence A₁ > 0 on the closed strip, and Q > 0 on the closed strip except at the single corner (y, θ) = (0, 0). The documented set certifies too; there the lowest pure-t monomial is t¹. Output: `cert/thm3_exact.out` and `cert/thm3_documented.out`.

6. **Continuation.** Fix z_L.
   - For Re z_N ≤ 0, no root lies on |ζ| = 1, except z_N = 0 when z_L = 0.
   - As z_N → −∞, both roots tend to 0.
   - The closed left half-plane is connected. A root could reach |ζ| > 1, or ∞ at a zero of the leading coefficient, only by crossing |ζ| = 1 first. Hence |ζ| < 1 throughout, and the leading coefficient has no zeros there (WHN Prop. 1(ii)).

7. **(c).** log max_i|ζ_i(z_N)| is subharmonic on the half-plane, since the roots are branches of an algebraic function. So its supremum is attained on the boundary (the imaginary axis together with ∞, where it is 0). Compactness plus (a) gives ρ* < 1. ∎

**Only checked:**
- "Spectral radius decreasing in |z_L|": Helper N, `runs/rho_vs_zL.csv`, 81 log-spaced z_L from −10⁻⁴ to −10⁶. Monotone; ρ* = 0.9999 at 10⁻⁴, 0.628 at 0.56, 0.0564 at 10, 5.1e-7 at 10⁶. The grid max never exceeds the imaginary-axis max, consistent with (c).
- A(88.8°) off-axis in z_L: not examined in this lane.

**Acoustic fact F3.** At z_L = 0 on z_N = iy, recomputed here: max|ζ| = 0.999547 at y = 1, 0.97894 at 2, 0.6666 at 5, 0.3677 at 10, 0.0911 at 50. Part II's 0.979, 0.667, 0.368 and 0.091 are correct. Its "1.000 for y ≤ 1" is 0.9995 rounded, and "non-dissipative" overstates it. The defect 1 − |ζ| scales like y⁶: 6.9e-6 at y = 0.5 and 4.5e-4 at y = 1, a ratio of about 2⁶. Suggested wording: "dissipation O(y⁶) per step: 5×10⁻⁴ at one step per radian".

---

## 6. Semilinear convergence (Hochbruck–Ostermann framework): statement and sketch

The problem is u' + Au = g(u), with L = −A held fixed. The scheme is exact-φ HEM₂ with implicit G(u_{n+1}) and with
```
Ġ(v) := g'(v)(−Av + g(v))
```
Citations are to HO 2010, Acta Numerica 19; journal page = PDF page + 208.

**Assumptions.**
- (A1) HO Assumption 2.9 (p. 222): −A generates an analytic semigroup, so ‖e^{−tA}‖ + ‖tᵞAᵞe^{−tA}‖ ≤ C (eq. (2.27), p. 222).
- (A2) HO Assumption 2.10 (p. 222): g: V = D(A^α) → X is locally Lipschitz in a strip along u, with 0 ≤ α < 1.
- (A3) HO Assumption 2.16 (p. 225): u is smooth with values in V, g is smooth, and f(t) = g(u(t)) ∈ C⁴([0,T], X).
- (A4) **New: splitting of the derivative term.** Ġ(v) = −AΓ(v) + Λ(v), with Γ, Λ: V → X locally Lipschitz in the strip. Example: A = −Δ and g(u) = φ(u) pointwise give Γ = φ(u) and Λ = −φ''(u)|∇u|² + φ'(u)φ(u). This needs V ⊂ W^{1,∞}-type control, i.e. α large enough.
- (A5) h·Lip(g) ≤ c₀: N is non-stiff relative to h. This is needed for solvability and Gronwall absorption of the implicit terms.

**Theorem 4 (statement; proof sketch; not fully written).** Assume (A1)–(A5) and starting values with ‖u_j − u(t_j)‖_V ≤ c h⁴ for j = 0, 1. Then
```
‖u_n − u(t_n)‖_V ≤ C h⁴ sup‖f^{(4)}‖
```
uniformly for nh ≤ T.

**Sketch** (the pattern of HO Thm 2.27, p. 237):
- **Defect.** δ = h∫e^{−h(1−θ)A}(f − p)dθ, and f − p = ω h⁴ f[…]. So ‖δ‖ ≤ Ch⁵M₄ and ‖δ‖_V ≤ Ch^{5−α}M₄, using (2.27).
- **Error recursion.** e_{n+1} = e^{−hA}e_n + hΣW_j(−hA)(G_j − f_j) + h²W_d(−hA)(Ġ(u_{n+1}) − ḟ_{n+1}) − δ.
- **The h²W_d term.** By (A4) it equals h·[(hA)W_d(−hA)]·(Γ(u_{n+1}) − Γ(u(t_{n+1}))) + h²W_d(Λ − Λ). The function zW_d(−z) ~ −1/z (because l_d(1) = 0 and l_d'(1) = 1) is bounded and holomorphic on the sector. So ‖(hA)W_d(−hA)‖ ≤ C, and this term is O(h)‖e_{n+1}‖_V.
- **Weights.** ‖A^αW_j(−hA)‖ ≤ Ch^{−α}.
- **Closing.** The implicit e_{n+1} terms carry factors h^{1−α} and are absorbed for h ≤ h₀. Discrete Gronwall (HO Lemma 2.15, p. 225) finishes the argument.

**Open (stated honestly):**
1. **The linearised version.** L_n = J(u_n)-type, re-formed each step, as run in E31 (HO §2.6, Thm 2.29, p. 239). This needs stability of products of varying e^{hJ_n} (HO cite Hochbruck et al. 2009c, App. A). Not done.
2. **The rational realisation.** This needs a sector bound on R and EW/E (A(88.8°) suffices if A's sector is narrower, e.g. self-adjoint heat) and a BCT-type strict-accuracy defect argument. Plausible via BCT Thms 1–3, not done.
3. **Stiff N** (h·Lip large, i.e. B-convergence). Theorem 3 is a linear statement only. Open.
4. **Semilinear analogue of ε² vs ε (conjecture).** If f⁽⁴⁾ = A^β w with w bounded, then ‖δ‖ ≤ Ch^{5−β}‖w‖ for β ≤ 3 for HEM₂, because W_ω(−z) ~ 4/z³. For values-only EAM4 the range is only β ≤ 2, because W_{ωA} ~ 6/z². PR-L is the case β = 1. A proof needs bounded holomorphic calculus on the sector; W_ω is entire and decays on left sectors, so this is plausible but not written.

---

## 7. Literature verdicts (full texts in `docs/papers/`, read by me)

### 7.1 Dallerit & Tokman 2025, BIT 65:23 (34 pp., read in full)

- **Method class.** Ansatz (17), p. 11: y_{n+1} = y_n + φ₁(hJ)hf(y_n) + Σ_{k=3}^{p} φ_k(hJ)Σ_j α_{k,j}·h·r(Z_j), with J = f'(y_n), the full Jacobian recomputed each step (Rosenbrock-type), and r(y) = f(y) − f(y_n) − J(y − y_n) (Thm 4, p. 7).
- **Interpolation view.** Thm 8 (pp. 19–20): this is VOC with a degree-(p−1) polynomial P interpolating R(θ) = h·r(y(t_n + θh)), with P(0) = P'(0) = 0 and P(c_j) = h·r(Z_j).
- **Nodes.** 0 < c_j ≤ 1, with stages explicit from lower-order formulas (§6.1, p. 23); c_j = −j (multistep, §6.2, p. 26, "identical to the methods derived in [4]" = Hochbruck–Ostermann 2011); or −1 < c_j < 0 (multivalue, §6.3, pp. 26–27).
- **Implicitness and data.** No node uses the unknown y_{n+1} implicitly. **No derivative data at the new level.** The only derivative information is at θ = 0 (the old level), through the linearisation that forces P(0) = P'(0) = 0.
- **Functions.** φ functions are exact (Krylov, KIOPS, §5.3, p. 21). No rational approximation is considered anywhere.
- **φ-order conditions.** Def. 4 (p. 10) and Thm 7 (pp. 17–18): φ-order p holds if and only if the classical conditions hold for |t| ≤ p **and** the coefficients of the J-amplified trees [τ]_k = J^kF(τ) are exact. Their solution: Thm 6 (pp. 11–12), α_{k,j} by Vandermonde inversion; Z_j of classical order p − 2.

**Answers to the task questions.**
- **Do their φ-order conditions coincide with our strict accuracy?** On the linear class, partly; see §7.2. φ-order p implies exactness for polynomial forcing of degree ≤ p − 1 for every J (because φ is exact). Our strict accuracy is the BCT condition for the rational realisation, which their paper does not address. In general, no: their conditions are nonlinear B-series conditions for explicit Rosenbrock-type schemes, and ours are linear conditions on rational functions in a W-type (arbitrary L), implicit-in-N setting.
- **Do they include derivative data at the new level?** No. **Theorem 1(b) does not shrink.** By Lemma 2.2, their methods (values of r at nodes c_j ≠ 0) cannot satisfy the m = 1 osculation condition for general smooth data.
- Their paper contains no stiff-limit (negative powers of J) analysis. The statement above is our Theorem 1(a) applied to their form. We should attribute it as ours and not claim it as their deficiency.
- **Positioning sentence.** φ-order does not distinguish HEM₂ from the exponential Adams–Moulton EAM4: both are exact on cubic forcing for every L. The PR theorem does distinguish them (ε² vs ε). So our result is orthogonal to their framework, not contained in it.

### 7.2 Bridge proposition (Part II §II.3), proved

**Proposition.** Consider a two-step VOC-type scheme on the linear class u' = Lu + N(t), with any R(x) and weights. The following are equivalent:

(i) The step is exact for every polynomial forcing N of degree ≤ q, for every initial value and every L (D–T style; φ-order q+1 implies (i) on this class, by their Thm 8).

(ii) The step is strictly accurate of order q+1 in the sense of Brenner–Crouzeix–Thomée (exact whenever the solution is a polynomial of degree ≤ q), **and** R(x) = eˣ.

**Proof.**
- (i) ⇒ (ii): polynomial solutions are a special case of (i). Taking N = 0 gives R(x)u₀ = eˣu₀ for all u₀.
- (ii) ⇒ (i): with N polynomial, every solution is u = s + e^{tL}c, where s is the polynomial slow manifold. The step is affine with the same N-data for both pieces. So it maps s exactly (strict accuracy), and it maps the homogeneous piece by R(x) = eˣ, which is exact. ∎

In words: φ-order / polynomial-forcing exactness is the exact-φ specialisation of BCT strict accuracy. For a rational R ≠ eˣ, (i) is impossible and BCT's notion is the right one.

Sources:
- BCT 1982, RAIRO 16 (numdam PDF, 23 pp.), pp. 6–7: "strictly accurate of order p₀ if the truncation error vanishes for all f and v such that the solution is a polynomial in t of degree at most p₀ − 1"; equivalent to the first p₀ relations in (1.5) holding with zero right-hand side.
- D–T exactness on polynomial forcing for every J follows from their Thm 8: for linear f = Jy + N(t), r depends only on t; R(θ) is then a polynomial of degree ≤ p − 1 with R(0) = R'(0) = 0, and it is interpolated exactly.

Caveat: their framework uses L = J(y_n), the full Jacobian. Ours allows any L with N implicit. The bridge is a statement on the common linear class only.

### 7.3 Other items

- **Dallerit–Tokman–Joseph 2022.** The only located item is arXiv 2207.02439 (LLNL TR, 13 pp.). Pp. 2–3, eqs. (2)–(5), use standard EPI2 and EPIRK4 with Jacobian linearisation: no transformed variable, no derivative data at the new node. The intended "EPIRK, transformed variable" paper was **not located and is unread**.
- **Thenery Manikantan & Schütz 2024** (Appl. Numer. Math. 205, Hermite–Birkhoff predictor–corrector): **not found** (closed access). The plan's description of it is therefore **unverified by this lane**. Two related UHasselt preprints from the same group are saved but were not judged here.
- **Enright 1974:** not found. The ancestry claims in Part II rest on c7 and the quoted Table 1.

### 7.4 Prop 4 (maximality via Daniel–Moore)

Source: WHN 1978, BIT 18:475–489.
- §6 (p. 485): characteristic equation (11), Q(z, R) = Σ Q_r(z)R^{k−r} = 0, under hypotheses (12): Q irreducible, Q₀(0) ≠ 0, ∂Q/∂R(0,1) ≠ 0, deg Q_r ≤ j.
- Order p means e^z − R₁(z) = Cz^{p+1} + … on the principal sheet (eq. (13), p. 486). Consistency means R = 1 is a root at z = 0.
- Thm 12 (p. 487): A-acceptable implies p ≤ 2j, with sign C = (−1)^j when p = 2j.
- Thm 13 (p. 487): |C| ≥ (j!)²/((2j)!(2j+1)!).

**Is the hypothesis met by our variable-coefficient VOC method?**
- **At z_L = 0: yes.** The scheme in z_N has polynomial coefficients of degree ≤ 2 (a = 1 − 29z/48 + z²/8, b, c linear), so j = 2. It is consistent, of order 4, and irreducible (two distinct roots). Hence p = 4 = 2j is maximal. Consistency check: C = +7/1440 > 0 = (−1)², and |C| = 7/1440 ≥ 1/720, the Padé(2,2) bound.
- **For z_L ≠ 0: not as stated.** At z_N = 0 the roots are R(x) and 0, so "R = 1 at z = 0" fails. The order relative to e^{z_N} is not the relevant notion: the principal root approximates e^{z_L + z_N}. The barrier says nothing there.
- Since every member of the class reduces at z_L = 0 to a two-derivative multistep method (any number of steps), the correct statement is: **among methods using N and Ṅ only, A-stability in z_N at z_L = 0 forces order ≤ 4, for any number of steps.** The plan's "two-step" qualifier is unnecessary.
- This also explains why the order-6 Thenery Manikantan & Schütz member can only be A(α), and why HEM_k for k ≥ 3 is not A-stable.

---

## 8. Prop 8: conservation, checked on the E31 code (static reading, not executed)

**Production chain:**
- `e31_run.py` → `o1_gate` → `E27_order4_recovery/code/o1_gpu.py:250–258`.
- `MHeatR2._F` applies L as `ops_._jG(u_n, w)[4]`. That is the energy row only; x = dt·L with L the exact heat Jacobian, including κ' (o1_gpu.py:4).
- `_jG` is the JVP of `RG.f` (`E8_implicit_slope_first_march/code/e6_core.py:203, 208`).
- RG is the residual with term set "G" = heat flux only (`cost_step_count_run_stats/code/e2_wrapper.py:27–29`), built with periodic `wrap` padding (line 98).
- The scalar copy of the same operator (`e6_core.py:95–98`, flux difference at lines 158–163) is the conservative finite-volume flux difference (fl − roll(fl, 1))/dx with uniform dx and asserted periodic boundaries (line 124).

**Hence 1ᵀL = 0.** For every state u, Σ_cells H_i(T(u)) ≡ 0 (telescoping). Differentiating gives zero column sums of the energy-row Jacobian. The other rows of L are zero.

**Corrected proposition.** Assume:
- 1ᵀL = 0, where 1 is uniform cell volume per conserved variable;
- 1ᵀf ≡ 0, i.e. no sources, so 1ᵀJ = 0 and 1ᵀṄ = 1ᵀ(J − L)f = 0;
- exact linear and nonlinear solves.

Then:
```
1ᵀ u_{n+1} = 1ᵀ u_n
```
Proof: 1ᵀE(hL) = E(0)1ᵀ = 1ᵀ gives 1ᵀE(hL)⁻¹ = 1ᵀ. Likewise 1ᵀ(P/E)(hL) = 1ᵀ and 1ᵀ(EW/E)(hL) = W(0)1ᵀ. Then 1ᵀ(step) = 1ᵀu_n + hΣW_j(0)1ᵀN_j + h²W_d(0)1ᵀṄ = 1ᵀu_n. ∎

So the one-line fact "1ᵀr(hL)v = 1ᵀv" is necessary but not sufficient.

**In E31:**
- **Heater states.** The total-energy budget equals Enright's quadrature of the heater integral, which is exact bookkeeping, not conservation.
- **Inexact solves.** The CG factor solves to tolerance τ inside MHeatR2, and the Newton tolerance, leave a conservation residual bounded by Σ‖residuals‖₁. "Exact conservation" should read "exact in exact arithmetic; to solver tolerance in practice".
- **Not measured.** This needs one ORCD run; none was made, per the lane rules.

---

## 9. Division of labour (Part II F4(iii)): the honest paragraph, and a PR finding that sharpens it

**PR finding.** The same linear stiffness λ was placed once in N and once in L (c2 tables A and B, h = 0.05, |λ| = 10⁴):
- In N (Enright-type implicit Hermite): 3.68e-13.
- In L (exponential weights): 1.58e-11.

So **L-placement is 43× less accurate.** Theory (§3.2–3.3) predicts the ratio (30/7)|g⁽⁴⁾|/(h|g⁽⁵⁾|), which evaluates to 42.6 at the Peano centres. The reason: in L the forcing φ = g' − λg carries λ, which costs one power of h/ε. On the nonlinear mirror, F4 reports L = 0 worse by 2.5× **[c8]**, so the sign of the effect is problem-dependent. On neither problem does the exponential part buy order.

**Proposed paragraph** (paste-ready LaTeX in §12.9):
> Accuracy and A-stability in z_N come from the Hermite structure: the derivative datum at the new node gives second-order stiff accuracy (Theorem 1), and the z_N² term gives A-stability for every z_L ≤ 0 (Theorem 3). Neither depends on L. With L = 0 the method is Enright's, of the same order, and on Prothero–Robinson it is even more accurate than the exponential realisation. The matrix coefficients buy three things that the formula alone does not:
> (i) the linear transient eˣ, through P/E, with first-order stiff decay;
> (ii) the conditioning of the implicit problem: the chord operator E − z(EW₁ + xEW_d) − z²EW_d acts on z = h(J − L), so it carries only the residual stiffness J − L, not the full stiffness;
> (iii) the order-4 consistency of the history with a stiff L that is re-formed each step.
> The evidence for (ii) is the Newton–Krylov failure at |x| ~ 10³ with L = 0 **[c8; the measurement must be shown before this sentence goes in]**.

---

## 10. Claims-ledger audit (Part II §II.4)

| # | Ledger status | Audit |
|---|---|---|
| 1 | verified (c7) | **Partly.** x = 0 weights for k = 1..4 recomputed exactly here and they match the quoted γ₀. Enright's table itself is unread and c7 is absent. Add: A-stable only for k ≤ 2. Rename to avoid the clash with Prop 6's HEM₁ (§4). |
| 2 | proved (exact arithmetic), c1 | **Upgrade.** It is an exact identity, proved in §2.1. c1 is a coefficient check, not a proof. Fix c1's comment sign. |
| 3 | proved, c1 | **Over-stated as evidenced.** c1's rational lines contradict SOSA because they omit R(x)uₙ. The proof is now in §2.3–2.4. The values-only defect is c = +1/4, and the sign of the plan's p'(1) − hṄ must flip. |
| 4 | verified numerically; proof to write | **Now proved** for exact-φ in both regimes, with explicit constants. Rational: checked only. "1/70" is 71.2–71.7; the refined prediction gives 71.68. State the bound form C₁h⁴ + C₂h⁴ε² with C₁ = 7TM₅/1440 and C₂ = M₄/6. Note that stiffness in N gives h⁵ε². |
| 5 | verified on grids; proof to write | **A-stability now proved** (computer-assisted). **"Spectral radius decreasing in \|z_L\|" stays grid-only:** say "checked", or drop "decreasing". Maximum on the imaginary axis is proved. |
| 6 | verified, c3 | Uniqueness confirmed in exact arithmetic. "To 2×10⁻⁶" is absolute; P₄ and W₀,₃ differ by 2.3% relative. Theorem 3 holds for both sets. |
| 7 | verified, c4 | Fine as "checked on grid [−10⁴, 0]". Not proved. |
| 8 | verified, c7 | **Over-stated.** Infeasibility for deg E ≤ 4 rests on least-squares residuals over a fixed degree pattern. The general degree-4 E (complex pair) is a nonlinear search, which cannot prove nonexistence. Say "computed: no solution found"; "minimum" holds only under the stated pattern. [c7] |
| 9 | verified on mirror, c8 | **Over-stated.** F4 calls it a "Corollary of Theorem 2", but Theorem 2 has no written proof. The measured order is 3.4–3.8, not 4. Say "observed order 3.4–3.8 for four choices of L (pre-asymptotic)". [c8] |
| 10 | verified, c6 | Not re-run in this lane; no objection. |
| 11 | verified, c8 | The numbers reproduce from c4's quadratic (§5). **"Non-dissipative" is over-stated:** 1 − \|ζ\| = 4.5e-4 at y = 1, O(y⁶). |
| 12 | derived + verified | Derivation confirmed: α = hṄₙ − p₃'(0) with p₃'(0) = −¼N_{n−1} − Nₙ + (5/4)N_{n+1} − ½hṄ_{n+1}; the overestimate factor 7\|x\|³/240 ≈ \|x\|³/34.3 is confirmed. **Flag:** Ṅₙ is "free" only if L is frozen. With L re-formed each step ("history re-formed with L_n"), Ṅₙ = (J_n − L_n)f_n must be recomputed (one extra L application). Otherwise α picks up h(L_n − L_{n−1})f_n = O(h²), which swamps the O(h⁵) estimate. |
| 13 | verified, c5 | Not re-run. Padé(2,2) at x = 0 is standard. Name clash, see item 1. |
| 14 | verified for the weights | SOSA for every ω is a direct corollary of Thm 1(a): the Hermite conditions at 1 are ω-independent. Can be upgraded to "proved". |
| 15 | one-line proof; check pending | **Over-stated as written.** The one-liner also needs 1ᵀN = 0, 1ᵀṄ = 0 and exact solves. In E31, 1ᵀL = 0 is structural (§8); the practical statement is "to solver tolerance"; heaters are budget, not conservation. |
| 16 | literature | Correct at z_L = 0, for any number of steps (WHN Thm 12, p. 487). Do not apply it to z_L ≠ 0 (§7.4). |
| 17 | proposal, untested | α, β = 0.30208 ± 0.18370i confirmed (αβ = 1/8, α + β = 29/48). **Flag:** the factorisation is exact only at x = 0, or when x and z commute. With matrix x = hL ≠ 0 the chord operator E(x) − z(EW₁ + xEW_d) − z²EW_d does not factor into shifted first-order operators. As a preconditioner this is legitimate, as Part II says. |
| 18 | optional | No comment. |

---

## 11. Artefacts and reproducibility

All analysis scripts were run with `python -I` from outside `inputs/`.

- `analysis/cert/x4a_thm3_certificate.py`: exact construction, Hurwitz reduction, positivity certificate, numeric cross-checks. Outputs `thm3_exact.out` and `thm3_documented.out` (pass `--documented` for the 6-digit set). Runtime about 1 minute.
- `analysis/cert/x4a_thm1_checks.py`: Lemma 3.1 sampling; PR closed forms vs re-executed c2 `run`; rHEM₂ slow-manifold defect at 60 digits. Output `thm1_checks.out`.
- Helper N (`analysis/runs/`, runlog in `RUNLOG.md`):
  - c1, c2 and c4 outputs, unmodified (sha256 recorded);
  - `plots/pr_err_vs_eps.png` and `plots/pr_scaled.png`: the HER/h⁵ curves for h = 0.1, 0.05, 0.025 collapse onto one line of slope 2 in ε until roundoff, which confirms the h⁵ε² law of PR-N;
  - `plots/root_loci.png`;
  - `plots/rho_vs_zL.png` with `.csv`.
- Helper L: `docs/papers/X4_FETCH_LOG.md` and the PDFs.
- **Dependence on c7/c8.** Ledger items 1, 8, 9 and 11, and F4(ii)/(iii), cite c7/c8, which are not on the laptop. Items 1 and 11 were independently recomputed here; items 8 and 9 were not.

---

## 12. Paste-ready LaTeX

### 12.1 Theorem 1 (a)–(b)
```latex
\begin{theorem}[Stiff limit and second-order stiff accuracy]\label{thm:sosa}
Let a VOC multistep step replace the nonlinear term on $[t_n,t_{n+1}]$ by a polynomial $p(s)$, $s=(t-t_n)/h$, of degree $q$, and let $x=h\lambda\neq0$.
\begin{enumerate}
\item[(a)] Exactly,
\[
u_{n+1}=e^{x}u_n+h\sum_{m=0}^{q}\frac{e^{x}p^{(m)}(0)-p^{(m)}(1)}{x^{m+1}},
\qquad\text{so}\qquad
u_{n+1}=-\sum_{m=0}^{q}\frac{h\,p^{(m)}(1)}{x^{m+1}}+O(e^{x})\quad(x\to-\infty).
\]
For $u'=\lambda u+N(t)$ the coefficient of $\lambda^{-(m+1)}$ equals that of the slow manifold $-\sum_m N^{(m)}/\lambda^{m+1}$ if and only if $p^{(m)}(1)=h^mN^{(m)}(t_{n+1})$.
\item[(b)] For \hem{} the first two slow-manifold terms are exact, and the slow-manifold defect satisfies
\[
\delta_s=\frac{h^5}{24}\,W_\omega(x)\,N^{(4)}(\xi),\qquad 0<W_\omega(x)\le\frac{4}{|x|^3},\qquad |\delta_s|\le\frac{h^2\max|N^{(4)}|}{6|\lambda|^3},
\]
with $\omega(s)=(s+1)s(s-1)^2$. For the values-only exponential Adams--Moulton method of the same order, $\delta_s^{A}=\tfrac{h^5}{24}W_{\omega_A}(x)N^{(4)}(\xi)$ with $|W_{\omega_A}|\le 6/x^2$, and the leading defect is $+h^3N^{(4)}/(4\lambda^2)$. No method using values of $N$ only can satisfy $p'(1)=hN'(t_{n+1})$ for all smooth $N$.
\item[(c)] The rational realisation \rhem{} with the locked denominator also reproduces the first two terms; its defect is $-\tfrac{4.035}{24}h^2N^{(4)}/\lambda^3+O(h^3\lambda^{-3})$.
\end{enumerate}
\end{theorem}
\begin{proof}
(a) Integrate $\int_0^1e^{x(1-s)}p(s)\,ds$ by parts $q+1$ times; uniqueness of the expansion in $1/\lambda$ gives the criterion.
(b) The slow manifold satisfies the variation-of-constants formula, so $\delta_s=h\int_0^1e^{x(1-\sigma)}(N-p)\,d\sigma$ with $N-p=\omega(\sigma)h^4N[t_{n-1},t_n,t_{n+1},t_{n+1},t_n+\sigma h]$; since $\omega\ge0$ on $[0,1]$ the mean-value theorem applies, and the bound on $W_\omega$ is Lemma~\ref{lem:weights}. A bump function vanishing at the nodes with nonzero derivative at $t_{n+1}$ shows the last claim.
(c) The degree pattern and strict accuracy give the Laurent coefficients $c_1(W_{n+1})=-1$, $c_2(W_d)=-1$, $c_2(W_n)=c_1(P/E)$, all others of orders $0,1$ (and $c_2(W_{n+1}),c_2(W_{n-1})$) zero. The orders $x^0$ and $x^{-1}$ of the step residual then cancel pointwise for every smooth function, including the contribution of $(P/E)\,u_n$. Every Laurent functional annihilates cubics by strict accuracy, so the $x^{-2}$ term is $\tfrac{h^4}{24}s^{(4)}r_4(x)$ with $x^2r_4\to4.035$.
\end{proof}
```

### 12.2 Lemma (weights)
```latex
\begin{lemma}\label{lem:weights}
For $x<0$ let $F(x)=|x|W_\omega(x)/(1-e^x)$ and $F_A(x)=|x|\,|W_{\omega_A}(x)|/(1-e^x)$, $\omega_A(s)=(s+2)(s+1)s(s-1)$. Then
$F(x)\le\min\{\max_{[0,1]}\omega,\,4/x^2\}$ with $\max_{[0,1]}\omega=0.2017$, and $F_A(x)\le\min\{1,\,6/|x|\}$; both inverse-power bounds are sharp as $x\to-\infty$.
\end{lemma}
\begin{proof}
$(1-e^x)/|x|=\int_0^1e^{x(1-s)}ds$, so $F,F_A$ are weighted averages of $\omega,|\omega_A|$. With $y=-x$ and the closed forms from repeated integration by parts, $F\le4/y^2$ is equivalent to $H(y)=y^3+6y^2-6y-24+(24-18y)e^{y}\le0$; $H(0)=H'(0)=H''(0)=0$ and $H'''(y)=6-(30+18y)e^{y}<0$. Likewise $F_A\le6/y$ is equivalent to $H_A(y)=8y^3-2y^2-12y+24+e^{y}(-22y^2+36y-24)\le0$, whose first three derivatives vanish at $0$ and $H_A''''(y)=-e^{y}(22y^2+140y+144)<0$.
\end{proof}
```

### 12.3 Theorem PR
```latex
\begin{theorem}[Prothero--Robinson]\label{thm:pr}
Let $u'=\lambda_Lu+N(u,t)$, $N=\lambda_N(u-g)+g'-\lambda_Lg$, with exact start, $M_j=\max_{[0,T]}|g^{(j)}|$, and exact $\varphi$-weights.
\begin{enumerate}
\item[(a)] (Stiffness in $L$: $\lambda_N=0$, $x=h\lambda_L<0$, $\varepsilon=1/|x|$.) The error is
$e_n=-\sum_{k}e^{(n-1-k)x}d_k$ with $d_k=\tfrac{h^4}{24}W_\omega(x)\,[\,h g^{(5)}(\xi_k)+|x|g^{(4)}(\eta_k)\,]$, and
\[
|e_n|\le\frac{h^4}{24}\Big[M_4\min(0.2017,\,4\varepsilon^2)+M_5\min(\tfrac{7T}{60},\,4h\varepsilon^3)\Big]\le C_1h^4+C_2h^4\varepsilon^2,
\quad C_1=\tfrac{7TM_5}{1440},\ C_2=\tfrac{M_4}{6}.
\]
As $\varepsilon\to0$, $e_n=-\tfrac{\varepsilon^2}{6}h^4g^{(4)}(\eta)\,(1-\tfrac92\varepsilon+O(\varepsilon^2))+O(h^5\varepsilon^3)$.
For the values-only exponential Adams--Moulton method of order four, $|e_n|\le\tfrac{h^4}{24}[M_4\min(1,6\varepsilon)+M_5\min(\tfrac{19T}{30},6h\varepsilon^2)]$, i.e.\ $C_1'=\tfrac{19TM_5}{720}$, $C_2'=\tfrac{M_4}{4}$, and $e_n=+\tfrac{\varepsilon}{4}h^4g^{(4)}(\eta)(1-\tfrac{11}{3}\varepsilon+O(\varepsilon^2))$.
\item[(b)] (Stiffness in $N$: $\lambda_L=0$, $z=h\lambda_N<0$, $\varepsilon=1/|z|$.) For $\varepsilon\le1.48$,
$|e_n|\le\tfrac{7}{90}\varepsilon^2h^5M_5$, and $e_n=-\tfrac{8\varepsilon^2}{1+8\varepsilon}\cdot\tfrac{7}{1440}h^5g^{(5)}+O(h^6\varepsilon^2)$.
\end{enumerate}
\end{theorem}
\begin{proof}[Proof sketch]
(a) With $\lambda_N=0$ there is no feedback, $e_{k+1}=e^xe_k-d_k$ exactly; $d_k$ follows from the Hermite remainder and the mean-value theorem ($\omega\ge0$), applied separately to $g'$ and $g$. Sum the geometric series and apply Lemma~\ref{lem:weights}; $W_\omega\le W_\omega(0)=7/60$ bounds the non-stiff part. (b) The recursion is $a e_{n+1}=be_n+c'e_{n-1}-d_n$ with $a=1+\tfrac{29}{48}|z|+\tfrac{z^2}{8}$, $b=1-\tfrac{5}{12}|z|$, $c'=\tfrac{|z|}{48}$ and $d_n=\tfrac{7}{1440}h^5g^{(5)}(\xi_n)$; for $|z|\ge(\sqrt{5641}-67)/12$ one has $(|b|+|c'|)/a\le\tfrac12$, and $a\ge z^2/8$.
\end{proof}
\begin{remark}
On the test of Table~\ref{tab:pr} the closed forms, evaluated at the Peano centres $T-3h/5$ (Hermite) and $T-6h/5$ (Adams--Moulton), reproduce every measured error to within $1.3\%$; the ratio at $h=0.05$, $\lambda_L=-10^3$ is $71.7$ predicted and measured, against the leading-order value $3/(2\varepsilon)=75$.
\end{remark}
```

### 12.4 Family theorem
```latex
\begin{theorem}[Hermite exponential multistep family]\label{thm:family}
Let \hemk{} interpolate $N_{n-k+1},\dots,N_{n+1}$ and $\dot N_{n+1}$ by a polynomial of degree $k+1$. Then: (i) at $x=0$ it is Enright's $k$-step second-derivative formula (weights on $h\dot N_{n+1}$: $-\tfrac16,-\tfrac18,-\tfrac{19}{180},-\tfrac{3}{32}$ for $k=1,\dots,4$); (ii) the exact-$\varphi$ method has local defect $\tfrac{h^{k+3}}{(k+2)!}W_{\omega_k}(x)N^{(k+2)}(\xi)$, $\omega_k(s)=(s-1)^2\prod_{j=0}^{k-1}(s+j)\ge0$ on $[0,1]$, hence order $k+2$; (iii) it is second-order stiffly accurate for every $k$, with slow-manifold defect $\sim\tfrac{2h^k}{(k+1)(k+2)}N^{(k+2)}/|\lambda|^3$; (iv) it is A-stable in $z_N$ at $z_L=0$ only for $k\le2$.
\end{theorem}
```

### 12.5 Theorem 3
```latex
\begin{theorem}[A-stability in the part not in $L$]\label{thm:twoparam}
Let \rhem{} use the locked denominator $E$ and the numerators of Theorem~\ref{thm:construction}. For every real $z_L\le0$ the roots of
$[E-z_NW_{n+1}-z_N(z_L+z_N)W_d]\zeta^2-[P+z_NW_n]\zeta-z_NW_{n-1}=0$ satisfy $|\zeta|<1$ for all $\operatorname{Re}z_N\le0$, except the simple root $\zeta=1$ at $z_N=z_L=0$. The supremum of $\max|\zeta|$ over $\operatorname{Re}z_N\le0$ is attained on the imaginary axis and is $<1$ for $z_L<0$.
\end{theorem}
\begin{proof}
For $\zeta=e^{i\theta}$ the equation is a quadratic in $w=-z_N$, $w^2+Sw+\mathcal P=0$, with $\omega_dS=(W_{n+1}+z_LW_d)+W_n\bar\zeta+W_{n-1}\bar\zeta^2$, $\omega_d\mathcal P=E-P\bar\zeta$, $\omega_d=-W_d>0$. By the Hurwitz criterion for complex quadratics, both roots have $\operatorname{Re}z_N>0$ iff $A_1>0$ and $Q=A_1^2(E-Pc)-A_1(1-c^2)(W_n+2cW_{n-1})P-\omega_dP^2(1-c^2)>0$, $c=\cos\theta$. At $z_L=0$, $Q=(3-c)(1-c)^3/576$. For $z_L=-y\le0$, the substitution $c=1-2v$, $v=t/(1+t)$ turns $A_1$ and $Q$ into polynomials in $(y,t)$ whose coefficients are all non-negative in exact rational arithmetic, with positive constant term (for $A_1$) and positive pure monomials $y$ and $t^3$ (for $Q$); the edge $\theta=\pi$ is checked separately. Hence the boundary locus lies in $\operatorname{Re}z_N>0$ except at $z_N=0$ for $z_L=0$. The roots tend to $0$ as $z_N\to-\infty$, the closed left half-plane is connected, and roots cannot reach $|\zeta|>1$ without crossing the unit circle; the maximum principle for the subharmonic function $\log\max_i|\zeta_i|$ gives the last statement.
\end{proof}
\begin{remark}
That $\sup_{\operatorname{Re}z_N\le0}\max|\zeta|$ decreases monotonically in $|z_L|$ was checked on $81$ values $|z_L|\in[10^{-4},10^6]$; it is not proved.
\end{remark}
```

### 12.6 Bridge proposition (positioning against Dallerit–Tokman)
```latex
\begin{proposition}\label{prop:bridge}
On the linear class $u'=Lu+N(t)$, a step with amplification $R(x)$ is exact for every polynomial forcing of degree $\le q$, every initial value and every $L$, if and only if it is strictly accurate of order $q+1$ in the sense of Brenner, Crouzeix and Thom\'ee (exact whenever the solution is a polynomial of degree $\le q$) and $R(x)=e^x$.
\end{proposition}
Dallerit and Tokman's $\varphi$-order conditions imply the first property on this class (their Theorem~8: the method interpolates the nonlinear remainder, which is a polynomial when $N$ is). Their schemes are explicit, use the full Jacobian $J(y_n)$, evaluate the $\varphi$-functions exactly, and use values of the remainder at nodes $c_j$ only; there is no derivative datum at the new level. \rhem{} cannot satisfy the first property ($P/E\neq e^x$); it satisfies the second, which is the appropriate notion for rational realisations. Moreover $\varphi$-order does not separate \hem{} from the exponential Adams--Moulton method (both are exact on cubic forcing); Theorem~\ref{thm:pr} does.
```

### 12.7 Proposition 4 (maximality)
```latex
\begin{proposition}\label{prop:maximal}
At $z_L=0$ every method of the class reduces to a linear multistep method using $N$ and $\dot N$ only, whose characteristic polynomial has coefficients of degree at most two in $z_N$. By Wanner, Hairer and N\o rsett (1978, Thm.~12), A-stability in $z_N$ then forces order $p\le4$, for any number of steps; at $p=4$ the error constant is positive and at least $1/720$ in modulus (ibid., Thm.~13). \hem{} attains $p=4$ with error constant $7/1440$. For $z_L\neq0$ the barrier does not apply as stated (the amplification at $z_N=0$ is $P/E\neq1$).
\end{proposition}
```

### 12.8 Proposition 8 (conservation)
```latex
\begin{proposition}\label{prop:conservation}
Let $\mathbf 1$ be the vector of cell volumes of one conserved variable. If $\mathbf 1^{\mathsf T}L=0$ and $\mathbf 1^{\mathsf T}f\equiv0$ (hence $\mathbf 1^{\mathsf T}J=0$ and $\mathbf 1^{\mathsf T}\dot N=0$), then, with exact solves, $\mathbf 1^{\mathsf T}u_{n+1}=\mathbf 1^{\mathsf T}u_n$. With a source, $\mathbf 1^{\mathsf T}(u_{n+1}-u_n)$ equals the step's quadrature of $\mathbf 1^{\mathsf T}f$. With inexact solves the defect is bounded by the solver residuals.
\end{proposition}
\begin{proof}
$\mathbf 1^{\mathsf T}E(hL)=E(0)\mathbf 1^{\mathsf T}=\mathbf 1^{\mathsf T}$ gives $\mathbf 1^{\mathsf T}E(hL)^{-1}=\mathbf 1^{\mathsf T}$, hence $\mathbf 1^{\mathsf T}r(hL)=r(0)\mathbf 1^{\mathsf T}$ for every rational weight $r$; then $\mathbf 1^{\mathsf T}u_{n+1}=\mathbf 1^{\mathsf T}u_n+h\sum_jW_j(0)\mathbf 1^{\mathsf T}N_j+h^2W_d(0)\mathbf 1^{\mathsf T}\dot N_{n+1}$.
\end{proof}
```

### 12.9 Division of labour
```latex
\paragraph{What the exponential part buys.}
Accuracy and A-stability in $z_N$ come from the Hermite structure: the derivative datum at the new node gives second-order stiff accuracy (Theorem~\ref{thm:sosa}), and the $z_N^2$ term gives A-stability for every $z_L\le0$ (Theorem~\ref{thm:twoparam}). Neither depends on $L$: with $L=0$ the method is Enright's, of the same order, and on the Prothero--Robinson problem it is even more accurate than the exponential realisation, because a stiff linear part moved into $L$ reappears as a large forcing $g'-\lambda g$ (Theorem~\ref{thm:pr}: $h^4\varepsilon^2$ against $h^5\varepsilon^2$). What the matrix coefficients buy is the linear transient $e^x$, realised by $P/E$ with first-order stiff decay, and the conditioning of the implicit problem: the chord operator acts on $h(J-L)$ and carries only the residual stiffness.
```

### 12.10 Theorem 4 (semilinear; statement only)
```latex
\begin{theorem}[Semilinear convergence; proof sketched]\label{thm:semilinear}
Let $-A$ generate an analytic semigroup on $X$, $V=D(A^\alpha)$, $0\le\alpha<1$; let $g:V\to X$ be locally Lipschitz and smooth along a solution $u$ with $f=g(u)\in C^4([0,T],X)$ \cite[Ass.~2.9, 2.10, 2.16]{HochbruckOstermann2010}; assume $g'(v)(-Av+g(v))=-A\Gamma(v)+\Lambda(v)$ with $\Gamma,\Lambda:V\to X$ locally Lipschitz, and $h\operatorname{Lip}(g)\le c_0$. If the starting errors are $O(h^4)$ in $V$, exact-$\varphi$ \hem{} with $L=-A$ satisfies $\|u_n-u(t_n)\|_V\le Ch^4\sup_t\|f^{(4)}(t)\|$ for $nh\le T$.
\end{theorem}
\begin{remark}
Open: the version with $L$ re-formed every step, the rational realisation, and stiff $N$ ($h\operatorname{Lip}(g)$ large).
\end{remark}
```

---

## 13. Addendum (L003/L008): is the "measured" 71.68 independent of the prediction?

The case: λ_L = −1000, λ_N = 0, h = 0.05 (x = −50, ε = 0.02), T = 2, exact start.

**Measured.** Source: `c2_pr_scaling.run`, file `inputs/novelty/c2_pr_scaling.py`. The function is defined at line 37. The time-stepping loop starts at line 57, and the implicit update `u[i+1] = rhs/A` is at lines 66 (HER) and 72 (EAM4). The returned value is |u_N − g(T)| (line 73). The weights come from `common.exact_weights` / `eam_weights` via the `phi()` series and recursion.
- HER error 1.455287e-09
- EAM4 error 1.043145e-07
- ratio **71.6797**

**Predicted.** Source: `analysis/cert/x4a_thm1_checks.py`. It uses the closed-form Wpoly (integration-by-parts formula (I)) evaluated at the Peano centres, g⁽⁴⁾(T − 3h/5) for HER and g⁽⁴⁾(T − 6h/5) for EAM4.
- HER 1.454770e-09
- EAM4 1.042785e-07
- ratio **71.6804**

**The code paths are disjoint.** The prediction never calls `run`, `phi` or `exact_weights`. The measurement contains no asymptotic formula; it marches 40 steps. They agree to 1e-5 relative in the ratio, and each error agrees to 3.6e-4.

**The plan's "1/70".** It matches c2.out's 3-digit rounded table entries: 1.04e-07 / 1.46e-09 = 71.23. The unrounded run gives 71.68.


---

# Part III review (Part III theorems A–F; Sanaa's response of 15:30)

This part covers Part III (`inputs/NOVEL_SCHEME_PLAN_v2_PART_III.md`), the response (`inputs/RESPONSE_TO_LANE_REVIEW_20261015.md`), scripts c7–c10 (`inputs/novelty_v3`, run by Helper N, outputs in `analysis/runs/v3_*.out`), and the supplied sources (`docs/papers/sources_for_lane_20261015/`).

Every new claim below is backed by an exact-arithmetic script in `analysis/cert/`, a rerun of the original stepper, or a page in a source I read.

## 14. Theorem C: reconciliation (L003)

**C(i), stiffness in N: the two statements agree.**
- Part III gives the asymptotic form e → −8τ/z². My report gives a rigorous **bound**, (7/90)ε²h⁵M₅, together with the asymptotic −(8ε²/(1+8ε))τ.
- The leading terms are identical: 8·7/1440 = 7/180.
- The factor 2 is the price of the bound. The contraction estimate (|b| + |c'|)/a ≤ ½ gives sup|e| ≤ 2 sup|d|/a. It is not a discrepancy.
- Part III's "+O(z⁻³)" is consistent with my factor 1/(1+8ε) = 1 − 8ε + ….

**Her ratios, rerun from c2's stepper.**
- Her numbers are measured/leading-order-prediction with g⁽ᵏ⁾ taken at t = T:
  - N case: 0.92, 1.05, 1.05.
  - L case, HEM₂: 0.86, 0.81, 0.94.
  - L case, EAM4: 0.82, 0.82, 0.88.
- I reproduce all nine exactly (`runs/v3_c9.out`, and my rerun of c2's `run`).
- With my refined forms (the O(ε) factor, plus g⁽ᵏ⁾ at the Peano centres) the same six cases give:
  - N case: 0.9953, 0.9989, 0.9944.
  - L case, HEM₂: 1.0004, 1.0007, 0.9996.
  - L case, EAM4: 1.0003, 1.0010, 0.9991.
- The 6–19% deficits in her ratios are fully explained.

The leading-order ratios do not stay in 0.81–1.05. Across the c2 sweep they fall to 0.47 (EAM4, h = 0.2) and to 0.25 (stiffness in N, ε = 0.4). Ledger item 4's "confirmed to 0.81–1.05" should therefore cite the refined forms: "0.987–1.010 on all 21 tested cells".

**C(ii): the constants are confirmed.** 1/6 (HEM₂) and 1/4 (EAM4) equal my C₂ and C₂'.

**Over-reach in C.**
- "In both partitions the stiff error of HEM₂ is one power of ε smaller": in the N partition there is no stable values-only comparator. Adams–Moulton methods of order 3 and 4 have real stability intervals (−6, 0) and (−3, 0).
  - Correction to my own §3.3: I wrote (−6, 0) for EAM4. EAM4 is the order-4, k = 3 Adams–Moulton method, and its interval is (−3, 0). The (−6, 0) interval belongs to the order-3 method.
  - Suggested wording: "In the L partition HEM₂ gains a factor (2/3)ε asymptotically. In the N partition the values-only comparators are unstable once |z| > 3 (order 4) or |z| > 6 (order 3)."
- "For every stiff step HEM₂ is better by the factor (2/3)ε. State it exactly this way": this is true only as ε → 0. At h = 0.2 and ε = 0.005 the measured ratio is 190, against 300 from (2/3)ε. Write "asymptotically as ε → 0".

## 15. On 71.68 (Sanaa's response, item "1/70 vs 1/75")

**Agreement with her first point.** Yes. With the exact weights, the closed form is the stepper's defect, so 4-digit agreement is expected. The constants 1/6 and 1/4 are the independent content.

**Disagreement with her attribution of the 4.6% gap to O(1/|x|).** The gap from the leading-order 75 to 71.68 is the product of two factors:
- (1 − 3.667ε)/(1 − 4.5ε) = 1.018. This is the O(1/|x|) part, and it is +1.8%.
- g⁽⁴⁾(T − 6h/5)/g⁽⁴⁾(T − 3h/5) = 0.939. This is an O(h·g⁽⁵⁾/g⁽⁴⁾) Peano-centre shift, and it is −6.1%.

The h-sweep makes the point. At fixed λ, if the correction were O(1/|x|), the ratio should approach 3/(2ε) as |x| grows. Instead the deviation grows with |x|: 190 vs 300 at x = −200. The dominant correction is the O(h) centre shift.

## 16. Corrections accepted in the response: are they right as she phrased them?

| Item | Her phrasing | Verdict |
|---|---|---|
| Sign | p'(1) − hṄ = −¼h⁴N⁽⁴⁾, so the second slow-manifold term is off by +h³N⁽⁴⁾/(4λ²) | **Correct**; matches §2.3. **But** Part III Theorem B still mixes conventions. It writes the HEM₂ m = 2 defect as "−(ω₃''(1)/4!)h⁴N⁽⁴⁾" in the p − hᵐN⁽ᵐ⁾ convention, and the EAM4 m = 1 defect as "+(ω₄'(1)/4!)h⁴N⁽⁴⁾", which is the hᵐN⁽ᵐ⁾ − p convention. Use one convention throughout: p⁽ᵐ⁾(1) − hᵐN⁽ᵐ⁾ = −(ω⁽ᵐ⁾(1)/4!)h⁴N⁽⁴⁾(ξ), i.e. −1/6 (HEM₂, m = 2) and −1/4 (EAM4, m = 1). |
| Naming | HEM-S = the two-point Hermite one-step start; HEM₁ = the k = 1 family member | **Accepted.** HEM_k for the family, HEM-S for the start, rHEM for rational realisations. HEM-S at x = 0 is Obreshkov/Padé(2,2), checked in the `hem_coefficients.py` self-test: EW₁(0) = EW₀(0) = ½, EW_d0(0) = −EW_d1(0) = 1/12. |
| Prop 4 | at x = 0 only, any number of steps; x ≠ 0 is Theorem D | **Correct.** |
| Prop 8 | 1ᵀL = 0, 1ᵀf = 0, to solver tolerance | **Correct.** Uniform cell volume (dx per axis) is also needed; it is satisfied in E31. |
| Item 12 | tangent (Jf)ₙ reused; re-forming costs one application of L_n | **Correct.** |
| Item 11 | \|ζ\| ≥ 0.9995 for y ≤ 1 | **Correct:** min over y ≤ 1 is 0.999547 at y = 1. |
| Item 9 | verified on the mirror, order 3.4–3.8 for L = J, ½J, 0; analytic W-property a sketch | **Correct.** c8 confirms: L = J(uₙ) 1.020e-5 → 7.05e-9; L = 0 2.552e-5 → 1.103e-8; observed orders 3.37–3.77. |

## 17. Theorem D (sum-stability): certificate, and a counterexample to the stated 85° range

**Reduction.** Put ν = z_L + z_N = x + z_N and ζ = e^{iθ}. The characteristic equation becomes a quadratic in ν. Exactness on constants makes ν = 0 a root at θ = 0 for every x: the ζ = 1 equation factors as −(x + z_N)(ΣW + z_N W_d) = 0.

The complex Hurwitz criterion on w = −ν then gives: the boundary locus lies in Re ν ≥ 0 if a₁ > 0 and Δ ≥ 0. Clearing denominators makes these polynomials in (y, k, τ), with x = −y(1 + ik), τ = tan(θ/2) and k = tan(arg(−x)). Δ carries the factor τ⁴, a double contact at θ = 0.

Certificate: Bernstein expansion in exact rationals on the compactified box, with subdivision. Continuation: roots → 0 as ν → −∞, and the half-plane is connected. Script: `analysis/cert/x4a_sumstab_certificate.py`.

**Analytic route.** The strict-accuracy identities give exactly the factorisation at ζ = 1 (the root ν = 0) and the double contact (factor (1 − c)², i.e. τ⁴). They do not give the sign of the cofactor. That sign depends on E: the locked E fails beyond 79°, while E_deg3 holds to 88.8°. *[SUPERSEDED 2026-10-16: 88.8° was a certificate margin, not a limit; the cubic is proved sum-stable on the whole closed half-plane. See §25.]* So a proof from the identities alone is not possible. What can be proved analytically is the x = 0 case: there the cofactor is (3 − c)(1 − c)/576 (§5) and the result is Enright's.

**Results.** Exact numerators throughout.

| E | x-region certified | Output |
|---|---|---|
| locked (deg 5), real axis z_L ∈ (−∞, 0] | **certified:** a₁ > 0; R = Δ/τ⁴ ≥ 0, with R > 0 except at the corner (x = 0, θ = 0) | `sumstab_locked_K0` (console) |
| locked, wedge \|arg(−z_L)\| ≤ 74.88° (k ≤ 37/10) | **certified** | `sumstab_locked_K37.out` |
| locked, wedge 85° | **FALSE** (counterexample below) | numeric scan |
| E_deg3, real axis | **certified** | `sumstab_deg3_K0.out` |
| E_deg3, wedge \|arg(−z_L)\| ≤ 88.8° (k ≤ 47.74) | **certified** | `sumstab_deg3_K1143.out` (85°) and console (88.8°). *[SUPERSEDED 2026-10-16: 88.8° was a certificate margin, not a limit; the cubic is proved sum-stable on the whole closed half-plane. See §25.]* |
| E_deg3, 89.9° | not decided (box budget); a numeric scan up to 90° shows no violation | — |

E_deg3 is the one-parameter degree-3 family member with E₃ = −0.032761268057629855. Solving for E₁, E₂ in exact arithmetic reproduces `hem_coefficients.py` to 4e-15.

**Counterexample to Part III's "|arg(−z_L)| ≤ 85° (tested)" for the locked E.**
- Take z_L = −3e^{i·85°} = −0.26147 − 2.98858i.
- The boundary locus reaches Re ν = −5.38e-3, at ν = −0.005382 − 1.87965i.
- The mode z_N = ν' − z_L with ν' = −0.002691 − 1.87965i has Re(z_L + z_N) = −2.69e-3 < 0, yet ρ = 1.002887 > 1.
- The critical half-angle as a function of |z_L| has minimum 78.95° at |z_L| ≈ 3.85. For |z_L| ≥ 8.8 it is 90°, and for |z_L| ≤ 0.05 it is 90°.

Part III's tested grid (|x| ∈ {1, 10, 100}) skipped the bad band |x| ∈ (2, 6). This is a genuine error in Theorem D as stated.

**The "exactly" claim is also false.** The region strictly contains {Re ν ≤ 0}. It is not equal to it.
- Locked E: z_L = −10, z_N = 20 has Re(x + z) = 10 but ρ = 0.116.
- Enright (z_L = 0) at z_N = 20 has ρ = 0.18.
- Like implicit Euler, the scheme damps unstable modes with large |ν|.

What is true (certified for real z_L): the boundary touches the line Re ν = 0 only at ν = 0. So the scheme is unstable for real ν slightly above 0, as she says. But it is stable again for large Re ν.

Suggested statement: "**contains** {Re(z_L + z_N) ≤ 0}, touching its boundary at z_N = −z_L".

**Documented 6-digit numerators.** These break the exact factorisation: the k = 0 identity holds only to about 1e-6. Q then loses its (1 − c)² factor and has negative coefficients. So the documented set is sum-stable only up to an O(10⁻⁶) defect near θ = 0. Use the regenerated numerators, as the plan already says.

**Novelty claim, over-reach.**
- "A scheme stable exactly when the mode is stable … is new in this setting": every A-stable method applied to the unsplit operator is trivially sum-stable, because it sees only z_L + z_N. Examples: Enright with L = 0, BDF2, the trapezoidal rule.
- The non-trivial content is that **this partition** — L in rational matrix coefficients, N implicit with Hermite data — loses nothing relative to the unsplit A-stable method on the certified region. IMEX methods (explicit N) cannot have this property. The paper should say exactly that.

## 18. Theorem E: what a proof needs, and what the exact ranks show

**What is needed.** Counting conditions against unknowns proves nothing: the d = 5 system has 25 equations for 21 numerators, yet it is consistent. Infeasibility needs rank[A | b] > rank A. Because E enters the identities **linearly** (E·u(1)), the question "does some E of degree d work?" is a single linear system in (E, numerators). It is decided by one exact rank computation; no search over E is needed.

**Exact ranks (sympy, rational arithmetic).** Pattern P d−1, W₁ d−1, W₀ d−2, W₋₁ d−3, W_d d−2; strict accuracy of order 4 plus order 4 at x = 0; E free.

| d | unknowns (E + numerators) | rank A | rank [A\|b] | admissible E | numerators given E |
|---|---|---|---|---|---|
| ≤ 2 | 12 (most permissive decay pattern: all numerators deg ≤ 1) | 12 | 13 | **none (infeasible)** | — |
| 3 | 3 + 11 | 13 | 13 | one-parameter line: E = 1 + (3τ − ¾)x + (¼ − 2τ)x² + (τ/2 − 1/24)x³ | unique |
| 4 | 4 + 16 | 17 | 17 | one linear constraint on E (3-parameter family) | unique |
| 5 | 5 + 21 | 21 | 21 | **every** E with E(0) = 1 | unique |
| 6 | 6 + 26 | 25 | 25 | every E | one-parameter family |

The free parameter τ in the d = 3 line is the x² coefficient of P (τ = 0.0178108 for E_deg3).

Consequences:
- **Theorem E(i) is proved for every degree-5 E**, not only the locked one.
- **E(ii) as stated in Part III ("no denominator of degree ≤ 4") is false.** Degrees 3 and 4 are feasible, as Sanaa's response now accepts.
- **The corrected lemma, "minimal degree 3", is proved on the nonexistence side.** d ≤ 2 is infeasible even for the most permissive stiff-decay pattern (all numerators of degree ≤ 1), by the rank inequality 13 > 12. Degree-1 E is included, since E₂ = 0 is allowed.
- Without stiff decay (numerators of degree 2), d = 2 has the unique solution E = 1 − x/2 + x²/12, P = 1 + x/2 + x²/12. That is Padé(2,2): A-stable, no stiff decay.
- **"Minimal *stable* degree is 3" is correct.** Nonexistence for d ≤ 2 holds regardless of stability. Existence of a stable d = 3 member is proved:
  - E_deg3 poles: 2.84, 1.85 ± 2.70i.
  - |E(iy)|² − |P(iy)|² = 0.0010733·y⁶ ≥ 0 exactly.
  - E(−y) − P(−y) and E(−y) + P(−y) have positive coefficients.
  - So E_deg3 is A-stable in L, and sum-stable as certified above.
- c7's "INFEASIBLE" lines for d = 3 and 4 used restricted denominators. They are superseded, as she says.
- **HEM₃ ("2k+1", degree 7) is withdrawn correctly.** With the permissive decay pattern, k = 3 is infeasible at d = 2 (rank 15 > 14) and feasible and unique at d = 3. The stability and SOSA pattern of that member are unchecked. c10(b)'s "infeasible with the locked E" is consistent: for d = 5, HEM₃ needs a specific E, not the locked one.

## 19. Audit of Theorems A–F and the III.4 ledger

| Theorem | Verdict |
|---|---|
| A | **Correct.** Exact finite identity (my §2.1). |
| B | **Correct up to the sign-convention mix** (§16). The Corollary ("derivative must be at the new node") is right for all smooth N, by the bump lemma (§2.2), provided the three value nodes include s = 1. |
| C | **Correct asymptotically.** Constants confirmed; refined forms in §3/§14; the N-partition comparison is reworded (§14). |
| D | **Certified on the real axis and on \|arg(−z_L)\| ≤ 74.88° for the locked E**, and on 88.8° for E_deg3. *[SUPERSEDED 2026-10-16: 88.8° was a certificate margin, not a limit; the cubic is proved sum-stable on the whole closed half-plane. See §25.]* **False at 85° for the locked E** (counterexample §17). **"Exactly" is false**; the region strictly contains the half-plane. |
| E | (i) proved for every degree-5 E. (ii) false as stated; corrected lemma "minimal degree 3" proved (§18). (iii) withdrawn; HEM₃ is feasible at d = 3 (permissive pattern). |
| F | **Proved without Table 1 values.** Enright's text (p. 326) fixes the form (15): ρ(ζ) = ζᵏ − ζ^{k−1}, γ(ζ) = γ₀ζᵏ, with β and γ₀ "chosen to maximize the order", giving k-step formulas of order k+2. That is k+2 coefficients and k+2 linear order conditions, which have a unique solution (Hermite–Birkhoff interpolation with values at k+1 distinct nodes and one derivative at a node is unisolvent). HEM_k at x = 0 has that form and order k+2. Hence they coincide. Stiff stability for k ≤ 7 and A-stability for orders 3, 4 (k = 1, 2) are read from Enright's p. 326 text and Table 2 (p. 328). The extracted Table 1 is an image and not legible; c7 hard-codes the transcribed values, and my exact computation agrees with them. The k = 1 member equals Liniger–Willoughby's third-order formula (Enright p. 326). |

**III.4 ledger.**

| # | Her status | Audit |
|---|---|---|
| 4 | proved with constants; confirmed 0.81–1.05 | Proved. Cite the refined agreement 0.987–1.010. |
| 5 | sum-stability, computer-assisted | Certified on the regions in §17 only. Change "85°" to "74.9° (locked E), 88.8° (E_deg3)". *[SUPERSEDED 2026-10-16: 88.8° was a certificate margin, not a limit; the cubic is proved sum-stable on the whole closed half-plane. See §25.]* Change "exactly" to "contains". |
| 8 | 2k+1, k = 2 cost-optimal | Withdrawn by her. Replace with the §18 lemma: minimal degree 3, proved; every degree-5 E admissible. |
| 14 | variable step validated | c9(C) at λ_L = −1e3 shows ratio-ignored = proper (history independence for \|x\| ≥ 1). The quoted 4× jump result at λ_L = −2 is not in c9's output, so it is unverified here. |
| 19 | explicit Hermite predictor | c10(a): residual 2.3e-3 vs 8.0e-3 (SBDF2), Newton 2.00 vs 3.00 at h\|λ\| = 75. **Consistent.** At h\|λ\| = 18.8 c10 prints 1.33 vs 2.00, so "lower cost" holds on the mirror only. |
| 20 | HEM₃ needs degree 7 | Withdrawn; see §18. |

**III.3 positioning paragraphs.**
- **IMEX "proper subsets … shrink with the explicit part".** True for explicit N: the explicit component's stability function is polynomial in z_N, so its region is bounded. The two-parameter stability function is Kennedy & Carpenter's eq. (16)–(17), NASA TM p. 10.
  - Ascher–Ruuth–Wetton 1995 was not fetched, so that citation is unread here.
  - The comparison is apples to oranges unless it says HEM₂ is implicit in N. The relevant contrast is §17's "this partition costs nothing".
- **Krylov "grow with the stiffness".** Over-reaches as written.
  - For polynomial Krylov this is right: for Hermitian negative semidefinite A with spectrum in [−4ρ, 0], Hochbruck–Lubich 1997, Thm 2 / eq. (3.1), needs m ≳ √(4ρτ) before superlinear convergence. That is growth like √(h‖L‖), not linear.
  - Shift-and-invert / rational Krylov has error bounds "independent of the norm of A … independent of the mesh width" (van den Eshof–Hochbruck 2006, abstract and §2). It costs shifted solves of exactly our kind.
  - Our "five solves, stiffness-independent count" is matched by that class. Each solve's inner CG count also grows unless the preconditioner is stiffness-robust.
  - Fair wording: "the number of shifted solves is fixed (5, or 3 with E_deg3); polynomial Krylov needs O(√(h‖L‖)) iterations; rational Krylov removes that growth with shifted solves of the same kind".
- **Ostermann–Roche.** Neither OR 1993 (SINUM) nor OR 1992 (Math. Comp.) could be fetched, so they are unread here. From the titles, both concern order reduction ("fractional orders of convergence") for PDEs, not inexact Jacobians. The standard reference for order under inexact Jacobians, the W-method framework, is Steihaug–Wolfbrandt 1979, which is in `docs/papers/`. **Likely mis-cited**; check before submission.
- **Multirate (Schütz et al. 2026).** "No substeps are needed for the stiff component" follows from SOSA in the stiff limit. The heater-regime judgement (10³) is a modelling claim, not a theorem. Fine as positioning.
- **TMS 2S-HBPC(6).** I checked the weights in exact arithmetic (quintic Hermite quadrature on nodes −1, 0, 1 with values and derivatives): b⁽¹⁾ = (11, 128, 101)/240 and b⁽²⁾ = (3, 40, −13)/240. **Confirmed.** Order 6, with derivatives at all nodes. A(α) only is consistent with WHN Thm 12 (j = 2 ⇒ A-stable order ≤ 4). Her notes say constant coefficients, no VOC, A(α) up to 89.99°, no two-step order-4 member. These come from her fetch; the 2024 paper itself remains unread by me.

## 20. Division of labour, after c8

**c8, `runs/v3_c8.out`.** L = 0 (Enright, all stiffness in N): 2.552e-5 → 1.103e-8, orders 3.70–3.77. L = J(uₙ): 1.020e-5 → 7.05e-9, orders 3.37–3.65. Ratio 2.5 at h|λ| = 75, falling to 1.56 at 9.4.

**What c8 supports.** "The exponential part does not buy order, and buys at most 2.5× accuracy here."

**What c8 does not support.** It does not back the **solvability** claim. c8 uses dense direct Newton (`m.newton`) at h|λ| ≤ 75. It does not record iteration counts or failures, and it has no Newton–Krylov runs at |x| ~ 10³. The L = 0 row shows that L = 0 *is* solvable on this problem. Sanaa's response cites the L = 0 row for solvability; it is accuracy evidence only.

**Revised paragraph** (replaces §12.9):
```latex
\paragraph{What the exponential part buys.}
Accuracy and A-stability in $z_N$ come from the Hermite structure: the derivative datum at the new node gives second-order stiff accuracy (Theorem~\ref{thm:sosa}), and the $z_N^2$ term gives A-stability for every $z_L\le0$ (Theorem~\ref{thm:twoparam}). Neither depends on $L$. With $L=0$ the method is Enright's: on the nonlinear test it has the same observed order ($3.7$--$3.8$) and is at most $2.5\times$ less accurate, and on the Prothero--Robinson problem it is more accurate than the exponential realisation, because a stiff linear part moved into $L$ reappears as a large forcing $g'-\lambda g$ (Theorem~\ref{thm:pr}). What the matrix coefficients add is structural: the linear transient $e^x$ realised by $P/E$ with stiff decay, and a chord operator acting on $h(J-L)$ that carries only the residual stiffness. Whether the latter is decisive for the Newton--Krylov solve at $|x|\sim10^3$ is a measurement we report separately.
```
The last sentence stays until a Newton–Krylov iteration-count run at |x| ~ 10³ with L = 0 vs L = J exists. No such run is on the laptop.

## 21. Paste-ready LaTeX (Part III)

*[SUPERSEDED IN PART 2026-10-16: the sentence "For the degree-three denominator E_3 the same holds on W_{88.8°}" in the theorem below is retired. Use §25's statement instead.]*

```latex
\begin{theorem}[Sum-stability]\label{thm:sum}
Let $\mathcal W_\phi=\{z_L:\ |\arg(-z_L)|\le\phi\}\cup\{0\}$. For \rhem{} with the locked denominator and its strictly accurate numerators, and for every $z_L\in\mathcal W_{74.88^\circ}$, all roots of the characteristic equation satisfy $|\zeta|\le1$ whenever $\operatorname{Re}(z_L+z_N)\le0$; for real $z_L\le0$ the boundary locus meets the line $\operatorname{Re}(z_L+z_N)=0$ only at $z_N=-z_L$. For the degree-three denominator $E_3$ the same holds on $\mathcal W_{88.8^\circ}$. For the locked denominator the statement fails on $\mathcal W_{85^\circ}$: at $z_L=-3e^{i\,85^\circ}$ there are modes with $\operatorname{Re}(z_L+z_N)<0$ and $|\zeta|>1$.
\end{theorem}
\begin{proof}[Proof (computer-assisted)]
With $\nu=z_L+z_N$ and $\zeta=e^{i\theta}$ the characteristic equation is quadratic in $\nu$; exactness on constants makes $\nu=0$ a root at $\theta=0$ for every $z_L$. The complex Hurwitz criterion for $w=-\nu$ reduces the claim to $a_1>0$ and $\Delta\ge0$, polynomials in $y=|{\operatorname{Re}}\,z_L|$, $k=\tan\arg(-z_L)$ and $\tau=\tan(\theta/2)$; $\Delta=\tau^4R$. Bernstein expansion in exact rational arithmetic on the compactified domain, with subdivision, shows $a_1>0$ and $R\ge0$ on the stated wedges. The roots tend to $0$ as $\nu\to-\infty$ and the half-plane is connected, so no root leaves the closed unit disc.
\end{proof}
\begin{remark}
The stability region strictly contains $\{\operatorname{Re}(z_L+z_N)\le0\}$ (e.g.\ $|\zeta|=0.12$ at $z_L=-10$, $z_N=20$). Sum-stability is automatic for any A-stable method applied to the unsplit operator; the content of Theorem~\ref{thm:sum} is that the partition into rational matrix coefficients in $L$ and implicit Hermite data in $N$ loses nothing on the certified region, which no method explicit in $N$ can achieve.
\end{remark}

\begin{proposition}[Denominator degree]\label{prop:degree}
Impose strict accuracy of order four for every $x$, order four at $x=0$, and stiff decay ($\deg$ numerators $<\deg E$). Then: no denominator of degree $\le2$ is admissible; for degree $3$ the admissible denominators form the line $E=1+(3t-\tfrac34)x+(\tfrac14-2t)x^2+(\tfrac t2-\tfrac1{24})x^3$; every degree-five $E$ with $E(0)=1$ is admissible; and in each admissible case the numerators are unique. There are A-stable degree-three members, e.g.\ $t=0.0178108$, for which $|E(iy)|^2-|P(iy)|^2=1.0733\times10^{-3}y^6$.
\end{proposition}
\begin{proof}
$E$ enters the defining identities linearly, so admissibility is a linear system in the coefficients of $E$ and of the numerators; the claims are exact rank statements ($\operatorname{rank}[A\,|\,b]=13>12=\operatorname{rank}A$ for degree two; full numerator rank in degrees $3$--$5$).
\end{proof}

\begin{theorem}[Hermite family]\label{thm:family2}
At $x=0$, \hemk{} coincides with Enright's $k$-step formula $y_{n+1}=y_n+h\sum_{r=0}^{k}\beta_rf_{n+1-r}+h^2\gamma_0f'_{n+1}$ of order $k+2$, for every $k\ge1$.
\end{theorem}
\begin{proof}
Both have the stated form and order $k+2$; the $k+2$ order conditions for $(\beta_0,\dots,\beta_k,\gamma_0)$ form a nonsingular system, since Hermite--Birkhoff interpolation with values at $k+1$ distinct nodes and one derivative at a node is unisolvent.
\end{proof}
```

**Artefacts (Part III).**
- `analysis/cert/x4a_sumstab_certificate.py`, with outputs `sumstab_locked_K37.out`, `sumstab_deg3_K0.out` and `sumstab_deg3_K1143.out`.
- `analysis/runs/v3_*.out` (Helper N).
- The rank computations for §18 are reproduced in-line in `cert/x4a_degree_ranks.py`.
- **Literature:** Enright 1974, BCT 1982 and Cash/Liniger are from Sanaa's text extractions; Kennedy–Carpenter (NASA TM), Hochbruck–Lubich 1997 and van den Eshof–Hochbruck 2006 were fetched by Helper L. Still unread: Ascher–Ruuth–Wetton 1995, Ostermann–Roche 1992/1993, and Thenery Manikantan–Schütz 2024 itself (only her notes).


---

## 22. Reconciliation with the numerics lane (L003), and audit of bundle_v4 (D′, D″, feasibility lemma, c13)

### 22.1 HEM₃ minimal degree: no arithmetic contradiction; the two lanes used different degree patterns

Both lanes solve the same constraint set:
- strict accuracy on t⁰..t⁴ for every x;
- exactness on t⁵ at x = 0 (order 5);
- E unknown, entering linearly;
- exact rank in rational arithmetic.

The only difference is the degree of the W₀ numerator (weight on N_n). Pattern order is (P, W₁, W₀, W₋₁, W₋₂, W_d). Script: `cert/x4a_hem3_patterns.py`, output `cert/hem3_patterns.out`.

| pattern | used by | d = 3 | d = 4 |
|---|---|---|---|
| (d−1, d−1, d−3, d−3, d−3, d−2) | X4N `x4_jprime.py` "A" | rank 14 < 15: **infeasible** (reproduces X4N exactly) | 1-dimensional set |
| (d−1, d−1, d−2, d−2, d−2, d−2) | SOSA-necessary: c₁(W_j) = 0 for j ≠ n+1, c₁(W_d) = 0 | 17 = 17: **unique** | 2-dimensional |
| (d−1)⁶ | X4A §18 (permissive) | 21 = 21: **unique**, same solution | 2-dimensional |

The unique d = 3 solution has actual degrees (2, 2, 1, 0, 0, 1). So W₀ has degree d−2 = 1, which X4N's pattern forbids. It is

E = Q₂,₃ = 1 − 3x/5 + 3x²/20 − x³/60,  P = 1 + 2x/5 + x²/20

that is, the L-stable subdiagonal Padé(2,3) pair. Its properties:
- poles 3.638 and 2.681 ± 3.050i;
- |E(iy)|² − |P(iy)|² = y⁶/3600 exactly;
- max |P/E| on (−∞, 0] is 0.999;
- the SOSA Laurent identities hold: c₁(W₁) = −1, c₂(W_d) = −1, c₁(W₀) = 0, c₂(W₀) = c₁(R) = −3.

Sanaa's bundle_v4 (§5) obtains the same Q₂,₃ with pattern (2, 2, 1, 0, 0, 1). X4N's "one extra condition beyond the Taylor count" is an artefact of its W₀ ≤ d−3 restriction. SOSA requires only W₀ ≤ d−2.

**Settled statement.** With the SOSA-compatible pattern (P, W₁: d−1; W₀, W_d: d−2; older history: d−3):
- HEM₃ is infeasible at d = 2;
- HEM₃ is feasible and unique at d = 3, with E = Q₂,₃;
- the minimal degree for HEM₃ is 3.

With X4N's stricter pattern the minimum is 4. Both rank computations are correct for their own patterns.

**Agreed by both lanes.** HEM₃ is **not A-stable in z_N** for any E, because its z_L = 0 member is Enright k = 3: stiffly stable only, by Enright's Table 2 and WHN Thm 12. X4N's root 1.06 is consistent with that. Q₂,₃'s own z_N-stability has not been analysed by either lane.

### 22.2 Critical angle of Theorem D for the locked E

- My 78.95° at |z_L| ≈ 3.85 came from a coarse |z_L| grid: 60 log-spaced points.
- Refined run (`cert/x4a_crit_angle.py`; 71 values of |z_L| in [2.5, 6], 4000 locus angles, 22 bisections): **78.790° at |z_L| = 4.250**. This agrees with X4N's 78.79° and with bundle_v4 (minimum at |z_L| ≈ 4.25).
- **Certified number: 74.88°** (`cert/sumstab_locked_K37.out`, exact rational).
- **78.79° is numerical**: an upper estimate of the true critical angle, not certified.

### 22.3 c13: the identity "G = (1−c)³K" is false, and c13's verdict does not check it

Audit script: `cert/x4a_audit_c13.py`, output `cert/audit_c13.out`; c13, c15 and c16 rerun outputs in `cert/v4_c13.out`, `v4_c15.out`, `v4_c16.out`.

**What c13 computes.**
- c12 defines G = (1−c)H exactly.
- c13 then divides H by (1−c) **twice** and discards the second remainder.
- That remainder is not zero: it equals K(1,x) = −x·EW_ω(A−D)²/6, whose x-coefficient is −EW_ω(0)/6 = −0.019310 (printed in full in `audit_c13.out`).
- So c13's "K" is a linear polynomial that is not a factor of G, and "G = (1−c)³K" is a **false identity**. It is not a near-zero-denominator artefact:
  - absolute error up to 2.3e12;
  - relative error 1.00 measured against the actual locus quantity, on the set where it is nonzero.
- The correct identity of the proof document, G = (1−c)²K with K = H/(1−c) quadratic, holds to relative error 3.7e-8 on the same 2000 samples.

**Does "ALL PROVED" depend on it?** No:
- c13's verdict is computed **before** the identity check and never consults it.
- Worse, c13's K(±1) checks test the wrong linear polynomial.
- **So c13 is not a proof of anything about K.** As L008 requires, the identity check must gate the verdict.

**Is D′ affected? No.** The certificate D′ actually rests on is **c15**:
- one exact division by (1−c), with the remainder asserted zero;
- the quotient asserted quadratic;
- Bernstein coefficients K(−1), k₀ − k₂ and K(1) (the middle coefficient checked by hand: b₁ = k₀ − k₂);
- the exact identity K(1,x) − ρ₄(A−D)²/6 ≡ 0.

c15 reruns clean for the locked E and E_deg3: "ALL UNIVARIATE INEQUALITIES PROVED: True"; minimum Re s on the locus is −2.6e-17; no violations at random points.

**Recommended actions.**
- Fix c13: divide once, and AND the identity check into the verdict, with an absolute tolerance on exact rationals.
- Until then, cite c15, not c13.

### 22.4 Audit of D′, D″ and the feasibility lemma

- **D′ (real z_L, locked E and the cubic family): correct.**
  - The proof logic is sound:
    - (i) the leading coefficient has no zero in Re s ≤ 0;
    - (ii) Re(s₁ + s₂) > 0 by concavity of B₁, and Re s₁·Re s₂ > 0 by Bernstein positivity of the quadratic K;
    - (iii) continuation.
  - Lemma 2 (the root form of Routh–Hurwitz) checks by expansion.
  - It agrees with my independent certificate of §5 / §17: the same (1−c)² factor and the same touching point.
- **D″ (cubic line E_e = Q₂,₂ + e·x(x² − 4x + 6), sum-stable iff e ≤ −1/48).**
  - **Line:** identical to mine (§18) and to X4N's under the reparametrisations e = τ/2 − 1/24 (mine) and e = −τ (X4N).
  - **Sufficiency: independently confirmed.** `cert/x4a_deg3_family_check.py` uses its own strict-accuracy solve, with e = −1/48 − u. All nine certificate polynomials (M, EW₁ + xM, A, −EW_m, A − D, B₁(−1), EW_ω, K(−1), k₀ − k₂) have non-negative coefficients in (t, u), and K(1,x) = ρ₄(A−D)²/6 holds identically.
  - **Necessity: rigorous only partly.** A − D = 1 − (6e + 1/8)t becomes negative for e > −1/48. The θ = 0 locus root s₂ = (A−D)/M then lies in Re s < 0, where |ζ| = 1. That proves the closed half-plane is not inside the region of |ζ| < 1. The strict |ζ| > 1 nearby is numerical (c16; |ζ| up to 25). State "iff" with that qualification, or prove the transversal crossing.
  - (a) "|E(iy)|² − |P(iy)|² = e²y⁶": consistent with my exact 1.0733e-3·y⁶ at e = −0.032761 (e² = 1.0733e-3).
- **Feasibility lemma.**
  - Exact for the cases both lanes computed:
    - HEM₂, d = 2..6: identical ranks and dimensions to mine;
    - HEM₃, d = 3: unique Q₂,₃ (same as mine).
  - The dimension formula 2d − k − 3 and the minimal degree ⌈(k+3)/2⌉ match every computed case.
  - The general-k statement is labelled a conjecture in her text. That label is correct.
  - **The pattern must be stated with the lemma.** Under X4N's stricter W₀ pattern the HEM₃ numbers change (d = 3 infeasible, d = 4 one-dimensional).

### 22.5 Paste-ready LaTeX

```latex
\begin{remark}[Order-five member]
With the degree pattern of Theorem~\ref{thm:construction} ($P,EW_{n+1}$: $d-1$; $EW_n,EW_d$: $d-2$; older history: $d-3$), the order-five member \hemk[3] admits a strictly accurate rational realisation of degree three, and only one: $E=1-\tfrac35x+\tfrac3{20}x^2-\tfrac1{60}x^3$, the denominator of the $(2,3)$ Pad\'e approximant, with $|E(iy)|^2-|P(iy)|^2=y^6/3600$. No realisation of degree two exists. Like Enright's $k=3$ formula, to which it reduces at $x=0$, it is not A-stable in $z_N$.
\end{remark}
```


---

## 23. Audit of bundle_v5: Theorem D‴ (cubic family, complex z_L), the e = −1/48 boundary, D″ necessity, fixed c13

Independent script: `cert/x4a_Dtriple_check.py`, output `cert/Dtriple_check.out`. It uses its own strict-accuracy solve, checks Lemma 1 against the characteristic polynomial symbolically, computes F, Δ, P and D, and counts real roots exactly with Sturm/sympy.

Her c13, exact_hem, c18 and c19 were rerun from bundle_v5 with `python -I` (outputs `cert/v5_*.out`).

### 23.1 Theorem D‴, step by step

1. **Affine cancellation: verified.**
   - For E_e, the quantities M = 1/8 + ex, xM + EW₁ = 29/48 + (1/24 + 4e)x, A = 1 + (6e + 5/48)x, D = −x/48 and EW₀ = 5/12 + (1/12 + 2e)x all have degree 1 in x, for every e tested.
   - The locus quadratic is exactly Φ₀(s) + xΦ₁(s). The check is symbolic: χ(ζ; z_N = s − x) − (Φ₀ + xΦ₁) ≡ 0.
   - For degree 5 these quantities are cubic in x, which confirms her structural explanation of the 78.8° wedge.
2. **(2,2) structure: verified.**
   - Φ₀ and Φ₁ are quadratics in s, and Φ₁'s s² coefficient is eζ² ≠ 0.
   - g_θ = −Φ₀/Φ₁ → −1/(8e) as |s| → ∞; this limit is 4 at e = −1/32.
   - At θ = 0 the common zero s = 0 cancels, leaving g₀ = 4(8 − s)/(2 − s) = 4[1 + 6/(2 − s)], so Re g₀ > 4 on Re s ≤ 0.
3. **Positive-real reduction: valid.** The exact lemma used is the minimum principle for bounded harmonic functions on a half-plane (Poisson representation): Re g_θ ≥ min(inf over the axis, value at ∞). Its hypotheses are met:
   - g_θ is analytic on Re s < 0, since Φ₁ has its zeros in Re s > 0 for θ ≠ 0 (C-i);
   - g_θ is continuous to the axis;
   - g_θ has a finite limit at ∞.

   For θ ≠ 0, F > 0 on the axis together with the limit 4 gives Re g_θ > 0 on Re s ≤ 0.
4. **F(y, θ): her exact formula 2304F = 9y⁴ + … + 96(1−c)(4−c) is verified identically** at e = −1/32.
5. **Quartic criterion.** "A real quartic with positive leading coefficient has no real zero iff Δ > 0 and (P > 0 or D > 0)" is Rees's classification, used correctly. Δ, P and D are even in σ, because y → −y flips σ, so they are polynomials in c. At e = −1/32:
   - Δ = (1−c)⁵q, with q free of roots on [−1, 1]: q(1) = 47/695784701952 and q(−1) > 0 (exact).
   - P has no roots on [½, 1] and P(½) > 0.
   - D has no roots on [−1, ½] and D(−1) > 0.
   - Endpoint c = 1: 2304F = 9y⁴ + 144y², which vanishes only at y = 0 (the tangency), and g₀ is handled by step 2.
6. **Leading coefficient.** −Re[a₀(iy)·conj(a₁(iy))] = y⁴/256 + 5y²/576 + 1/12: verified by hand. The zeros of a₁ are 4/3 ± (√8/3)i.
7. **(C-i): her displayed formula is wrong; the conclusion stands.**
   - Her "(2/27)(1−c)[(8−2c)²(3−2c) + 6(1+c)(5−2c)]" does not match the root form of Lemma 2 numerically: at θ = 0.7 the root form gives 0.2314 and her formula 1.712.
   - The correct value is (4/27)(1−c)²(12c² − 52c + 61) (equivalently (2/27)(1−c)[(8−2c)²(3−2c) + 2(1+c)(5−2c)(4c−7)]). It matches the root form to 1e-14, and it is positive for c < 1 because 52² < 4·12·61.
   - So the zeros of Φ₁ do lie in Re s > 0. Please fix the displayed expression.
8. **Members tested.** Both my check and her rerun c19 give PROVED for e = −1/32, −0.0327613 (lane point), −1/24 (Q₁,₃), −1/16, −1/8 and −1/40. The certificate does **not** pass at e = −1/48 or at −1/60.

**Verdict.** Theorem D‴ at e = −1/32 is **proved**: strict, for the whole closed left half-plane in z_L. The only defect is the C-i display error.

### 23.2 The e = −1/48 boundary: exact statement

- **D″ (real z_L): sum-stable iff e ≤ −1/48, inclusive, and strict at −1/48.**
  - At u = 0 (e = −1/48) all nine certificate polynomials still have non-negative coefficients (A − D ≡ 1, K(−1) and k₀ − k₂ have positive constants), and K(1,x) = −xEW_ω(A−D)²/6 > 0 for x < 0.
  - So D′ applies: |ζ| < 1 for Re s ≤ 0 except at s = 0.
  - For every e > −1/48 instability is proved, at least on part of the range (§23.3).
- **D‴ (complex z_L): proved, strict, for each tested e < −1/48.** At e = −1/48 the certificate fails, but **not because of instability.**
  - Δ acquires (1−c)⁸, q has a root on [−1, 1], P(½) < 0, and F(θ = 0) = y⁴/384 has no y² term.
  - The two zeros of Φ₁ coalesce at s = 0 at θ = 0, so for small θ, g_θ has a pole near the axis.
  - Re g_θ(iy) dips to −0.0208 (θ = y ≈ 0.0152, |z_L| ≈ 65). Hence there are complex z_L with Re z_L < 0 and **|ζ| = 1 on Re(z_L + z_N) = 0 at s ≠ 0**: a loss of strictness.
  - At interior points the 60-digit amplification stays below 1: two float hits of 1.0017 and 1.0000007 at |z_L| ≈ 10⁵ were roundoff, and recompute to 0.999999.
  - **So e = −1/48 is marginal for complex z_L.** The non-strict statement (|ζ| ≤ 1 on the closed region) is plausible numerically but unproved. Her "fails at −1/48 as it must" should read "fails strictness at −1/48".

### 23.3 D″ necessity, "rigorous for e ≤ −1/96"

**The algebra χ(1; s) = s[sM − (A−D)] is verified.** a + b + c = (E − P) − zΣW − zsW_d with z = s − x. Then (I0) gives E − P = −xΣW, and (I1) gives ΣW + xM = A − D.

**The argument is correct.** For s ∈ (s₂, 0) with s₂ = (A−D)/M < 0: χ(1; s) = sM(s − s₂) < 0. A real quadratic whose value at ζ = 1 has the opposite sign to its leading coefficient has a real root > 1, so a(s) > 0 suffices.

**What "e ≤ −1/96" means.** It is the sub-range **−1/48 < e ≤ −1/96** of the *unstable side*, where the witness can be made rigorous. It is not a new threshold. Precisely:
- The condition is xM + EW₁ = 29/48 − (1/24 + 4e)t > 0 for all t, which holds iff e ≤ −1/96.
- Her parenthesis "all three coefficients positive" overstates it. A = 1 − (6e + 5/48)t is positive for all t only when e ≤ −5/288.
- For −5/288 < e ≤ −1/96 one must take t in the window 1/(1/8 + 6e) < t < 1/(6e + 5/48), where A − D < 0 < A. The window is non-empty.
- Then a(s) = Ms² + |s|(xM + EW₁) + A > 0 on (s₂, 0), and the argument closes.

**Statement to use.** "Necessity is proved for −1/48 < e ≤ −1/96 (taking t in the window above when e > −5/288), and confirmed numerically for −1/96 < e < 0."

### 23.4 Fixed c13 and exact_hem

- **c13 (bundle_v5):** a single division; identity G = (1−c)²K with maximum scaled error 2.14e-11 → PASS; the printed verdict is "ALL PROVED (univariate inequalities AND identity check): True".
  - The identity now gates the verdict, so c13 can be cited as a check.
  - The **proof** remains c15 (exact). c13's identity check is floating-point, so cite it as a consistency check, not as a proof step.
- **exact_hem.py self-test:** Fraction E. The u = 1 and u = t identity residuals are exactly 0 for the locked E and for e = −1/32; the numerators agree with mine (e.g. the cubic P = 1 + 5x/16 + x²/48). **Citable.**
- c19 uses the truncated lane point e = −327613/10⁷, not the 16-digit value. Harmless: my check at the full value also passes.

### 23.5 Paste-ready LaTeX

```latex
\begin{theorem}[Sum-stability of the cubic for complex $z_L$]\label{thm:Dtriple}
Let $E_e=1-\tfrac x2+\tfrac{x^2}{12}+e\,x(x^2-4x+6)$ with $e=-\tfrac1{32}$ and its strictly accurate numerators. For every $z_L$ with $\operatorname{Re}z_L\le0$ and every $z_N$ with $\operatorname{Re}(z_L+z_N)\le0$, both characteristic roots satisfy $|\zeta|\le1$, with equality only at $z_L+z_N=0$. The same holds for $e\in\{-\tfrac1{40},-\tfrac1{24},-\tfrac1{16},-\tfrac18\}$. At $e=-\tfrac1{48}$ the equality case is no longer confined to $z_L+z_N=0$.
\end{theorem}
\begin{proof}[Proof sketch]
For this family $M$, $xM+EW_{n+1}$, $A$, $D$ and $EW_n$ are affine in $x$, so with $s=z_L+z_N$ and $\zeta=e^{i\theta}$ the characteristic equation reads $\Phi_0(s)+x\,\Phi_1(s)=0$ with quadratics $\Phi_0,\Phi_1$. For $\theta\neq0$ the zeros of $\Phi_1$ lie in $\operatorname{Re}s>0$ (Lemma~2: $\operatorname{Re}b=\tfrac{8-2\cos\theta}3>0$ and $b_1^2c_1+b_1b_2c_2-c_2^2=\tfrac4{27}(1-\cos\theta)^2(12\cos^2\theta-52\cos\theta+61)>0$), so $g_\theta=-\Phi_0/\Phi_1$ is analytic and bounded on $\operatorname{Re}s\le0$ with $g_\theta(\infty)=-1/(8e)$. Its real part on the imaginary axis is $F(y,\theta)/|\Phi_1(iy)|^2$ with an explicit quartic $F$; its discriminant equals $(1-\cos\theta)^5q(\cos\theta)$ with $q>0$ on $[-1,1]$, and the invariants $P$, $D$ are positive on $[\tfrac12,1]$ and $[-1,\tfrac12]$ respectively (Sturm, exact arithmetic), so $F>0$ for $\theta\neq0$. By the minimum principle for bounded harmonic functions, $\operatorname{Re}g_\theta>0$ on $\operatorname{Re}s\le0$, i.e.\ no root lies on the unit circle for $\operatorname{Re}x\le0$, $\operatorname{Re}s\le0$, $s\neq0$. The case $\theta=0$ is explicit ($g_0=4(8-s)/(2-s)$), the leading coefficient does not vanish by the same argument applied to $-a_0/a_1$, and continuation from $s\to-\infty$ completes the proof.
\end{proof}

\begin{proposition}[Real axis, cubic family]
For real $z_L\le0$ and $e<0$, rHEM$_2(E_e)$ is sum-stable for every $e\le-\tfrac1{48}$ (inclusive, with $|\zeta|=1$ only at $z_L+z_N=0$), and not sum-stable for $-\tfrac1{48}<e\le-\tfrac1{96}$ (proved) and for $-\tfrac1{96}<e<0$ (numerically). In the proved range: $\chi(1;s)=s\,[sM-(A-D)]<0<a(s)$ for $s\in((A-D)/M,0)$, which is non-empty once $A-D<0$, so a real root exceeds one.
\end{proposition}
```


---

## 24. Audit of SUM_STABILITY_PROOF_v1b (Sanaa's corrections)

Source: `inputs/bundle_v5/SUM_STABILITY_PROOF_v1b.md`, sha256 384de0ce…2e17e, recorded in MANIFEST.

The diff against the bundle_v5 version has **exactly three hunks**. There is nothing else new.

1. **C-i formula (line 138).** It now reads (4/27)(1−cos θ)²(12cos²θ − 52cos θ + 61). This **matches §23.1(7) exactly.** The added note "the quadratic has no real root" is correct: 52² − 4·12·61 = −224.
   - The "merging of Φ₁'s zeros" explanation is attached to the e = −1/48 sentence (line 146), not to C-i. That placement is correct.
   - At e = −1/32 the zeros of Φ₁ at θ = 0 are 0 and 2; they do not merge. The (1−c)² factor comes from the single zero at s = 0.
2. **e = −1/48 (line 146).** "Fails on strictness … marginal for complex z_L and included for real z_L" **matches §23.2.**
   - **One over-statement to fix.** "There the scheme is still stable (interior points have |ζ| < 1, lane check to 60 digits)" claims more than was checked.
   - What was checked: sampled interior points, of which only the two float hits were re-evaluated at 60 digits.
   - Non-strict stability at −1/48 for complex z_L is **not proved**.
   - Suggested wording: "interior points sampled numerically have |ζ| < 1 (two candidate violations re-evaluated at 60 digits are roundoff); non-strict stability at −1/48 is not proved."
3. **D″ necessity (line 117).** **Correct; matches §23.3.**
   - e ≤ −5/288: A = 1 − (6e + 5/48)t ≥ 1 for all t ≥ 0.
   - −5/288 < e ≤ −1/96: use the window 1/(1/8 + 6e) < t < 1/(6e + 5/48). It is non-empty because 1/8 + 6e > 6e + 5/48 > 0. On it, A − D = 1 − (1/8 + 6e)t < 0 < A = 1 − (6e + 5/48)t.
   - Also M = 1/8 − et > 0, and xM + EW₁ = 29/48 − (1/24 + 4e)t > 0 because 1/24 + 4e ≤ 0.
   - So a(s) = Ms² + |s|(xM + EW₁) + A > 0 on (s₂, 0), and χ(1; s) < 0 there.
   - **−1/96 < e < 0 is still marked "confirmed numerically only".** Good.
   - **Minor.** Her worked example (e = −1/60, x = −300, s = s₂/2) has t = 300, outside the window (40, 240). There A = −0.25 < 0. The example remains valid by direct evaluation: a(s) = 6.950 > 0, with roots 1.650056 and 0.543832, which reproduces her numbers. It should not be presented as an instance of the window argument; use, e.g., t = 100.

---

## 25. Correction (2026-10-16): the "88.8° for the cubic" sentence is retired

Full analysis: `analysis/SUMSTAB_C3_20261016.md`. Scripts: `cert/x4a_sumstab_c3.py` and `cert/x4a_sumstab_c3_mp.py`, with outputs `cert/sumstab_c3*.out` and `.json`.

**What was wrong.**
- §17, §19 and §21 say the cubic (E_deg3) "holds to 88.8°". That figure was only the widest wedge on which the exact Bernstein certificate was run: k = 47.74, console run; the record holds k = 11.43, i.e. 85°.
- It is not an instability boundary. Placed next to the locked E's genuine 79°, it reads like one.
- §23 (Theorem D‴) had already superseded it, but the earlier sentences were never marked. They are marked now.

**Corrected statement.**
- For E = 1 − (11/16)x + (5/24)x² − (1/32)x³ (e = −1/32), and for the lane's member e = −0.0327613, rHEM₂ is sum-stable for every z_L with Re z_L ≤ 0.
- For all z_N with Re(z_L + z_N) ≤ 0, |ζ| ≤ 1, with equality only at z_L + z_N = 0.
- This is proved (Theorem D‴). No instability exists beyond 88.8°.

**Search for a witness (Sanaa's order, §C.3).** None found. The search space ran to |z_L| = 10⁸ and covered the imaginary axis exactly:
- about 2.8·10⁸ float points;
- a Nelder–Mead search whose objective was evaluated in mpmath;
- a 60–100-digit recheck of every candidate.
- Every float64 value above 1 (up to 1.03) is cancellation roundoff at |z_L| ≳ 10⁵. Each recomputes below 1.
- Near s = 0 the supremum behaves like max |ζ| ≈ 1 − δ = e^{Re s} on Re s = −δ. Sanaa's 0.99999999 is this.

**Unchanged, with witnesses rechecked at 60 digits (locked degree-5 E):**
- Sum-stability: certified to 74.88° (certificate margin); numerical boundary 78.79°.
  - Witnesses: |ζ| = 1.0000024 at 79°, 1.000129 at 80°, and 1.002887 and 1.084127 at 85° (the latter two from §17 and from the numerics lane).
- A-stability in z_N (Re z_N ≤ 0): fails beyond 86.244°. **This is a real failure, not a certificate limit.**
  - Witnesses: |ζ| = 1.01434 at 86.3°, 1.06915 at 86.5°, 1.24022 at 87°. At 86.2° the maximum found is 0.98923.
  - It applies to the locked E only. For the cubic it holds on the whole half-plane, by D‴.
- P/E alone: A(88.83°) is genuine (|P/E| = 1.01628 at 89°). This is the only legitimate "88.8°" in the record.

**Consistency (L003).** The nested regions force P/E-alone ≥ A-in-z_N ≥ sum ≥ certified.
- Locked E: 88.83 ≥ 86.24 ≥ 78.79 ≥ 74.88. Holds.
- Cubic: 90 = 90 = 90. Holds.
