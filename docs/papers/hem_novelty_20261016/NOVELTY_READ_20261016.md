# HEM novelty read — supervisor reading of the 6-paper shortlist (2026-10-16)

Doctrine §7 step 3–4 (read, not triaged). Material: `SHORTLIST.md` + 6 PDFs in this folder, text extracted
with `pdftotext -layout`. Claims tested: `novelty/HEM_SCHEME_v1_2.md` §9 items 1–8 (bundle
`bench1d_bundle_v2.zip`; identical copy in `Downloads/new_bundle_v2/`) and `bench1d/CHEAPER_AND_NOVELTY.md` §4
items 1–6.

**Mapping note.** `NOVELTY_POSITION.md` (the two ▲ items) was not found. Verdicts are mapped onto the §9 /
§4 claim numbers. Re-map when the two ▲ items are named. Likeliest ▲ candidates: §9.1 and §9.3.

**Vocabulary.** No verdict says "new". The verdicts are: *prior art covers it*; *differs in X; not found in the
checked set*; *cannot judge — needs <paper>*. "Checked set" means these 6 PDFs only. HO-BIT-2011 was not read
(abstract only).

---

## 0. What each paper is (one line each)

| paper | class | Hermite / derivative data? | implicit in N? | operator-valued weights? |
|---|---|---|---|---|
| Hochbruck–Ostermann, Acta Numer. 19 (2010) | survey; exp. RK / Rosenbrock / multistep / GLM | no | multistep: no (explicit Adams, §2.5–2.6). Implicit variants are only cited (Certaine 1960, Beylkin et al. 1998, Friesner et al. 1989) | yes (φ_k(−hA), φ_k(hJ_n)) |
| arXiv:2507.01245 ETDRK4RDP | one-step ETDRK4 with a real-distinct-pole rational in place of exp | no | no | yes, rational, shared denominator |
| arXiv:2607.24592 Huo | one-step two-derivative implicit RK-type, Padé-closed | **yes** (L and L̇ at every node) | fully implicit, no split | **no** (scalar coefficients) |
| arXiv:2011.00670 Buvoli | exp. polynomial block methods (GLM); includes exp. AB/AM as special cases | no for N (Lagrange in N values; Hermite only on y via full f) | implicit EPBMs mentioned, "outside the scope" | yes |
| arXiv:2303.12139 Zoto–Bowman | explicit exp-RK embedded pairs, "robust" low-order estimate | no | no | yes |
| arXiv:2608.22162 Hu–Wang | variable-step explicit 2-step exp. Adams, a-posteriori estimates | no | no | yes |

---

## 1. Passages that carry the verdicts

- **H-O §2.5, eq. (2.69):** "we replace the nonlinearity in (2.1) by its interpolation polynomial at the points
  (t_{n−k+1}, g(t_{n−k+1},u_{n−k+1})), …, (t_n, g(t_n,u_n)) … we obtain an explicit exponential Adams method,
  u_{n+1} = e^{−hA}u_n + h Σ_{j<k} γ_j(−hA)∇^jG_n." Values only. Explicit.
- **H-O §2.5, after Ex. 2.26:** "A variety of explicit and implicit schemes is given in Beylkin, Keiser and
  Vozovoi (1998). Related methods using rational approximation of the arising matrix functions are presented in
  Lambert and Sigurdsson (1972) and Verwer (1976)."
- **H-O §2.6, Ex. 2.28 / (2.72), Rem. 2.30:** linearized exp. two-step u_{n+1} = u_n + hφ_1(hJ_n)F(u_n) −
  2hφ_3(hJ_n)(g_n(u_n) − g_n(u_{n−1})). This is history re-formed with the current Jacobian, i.e. the device HEM
  §2 tags [K]. "Higher-order linearized exponential multistep methods can be constructed systematically … We
  will discuss details elsewhere."
- **H-O §6 (Historical):** "Certaine (1960) … suggested using the exponential Euler scheme (2.29) as a predictor
  for implicit exponential one- and two-step methods."
- **H-O §2.4 (after (2.46)):** "Implicit methods combined with fixed-point iteration and Krylov subspace
  approximations have been proposed by Friesner, Tuckerman, Dornblaser and Russo (1989)."
- **ETDRK4RDP §3.2, eq. (15):** R(z) = (1+a_1z+a_2z²+a_3z³)/Π_{i=1}^4(1−b_iz), Voss–Khaliq 1996, real distinct
  poles, L-acceptable. **§3.3, eqs. (22), (26)–(28):** e^{−kA} is replaced by R(−kA) *inside the closed-form
  φ-combinations* P_1, P_2, P_3. "We factor out the product of the matrix inverse and simplify". Every weight
  becomes Σ_i c_i(I+b_ikA)^{−1} over the one shared denominator. §3.4: four real shifted solves per stage.
- **Huo, abstract + §1 (iii)–(v), §10:** "2s Hermite moment conditions … The two remaining coefficients in each
  stage row are fixed by the second-subdiagonal Padé approximant … a Padé–Hermite basis theorem proves that the
  closure is unique, preserves all moment conditions" … "achieved by proving that the truncated products
  Q_s(z)e^{c_jz} generate a polynomial basis" … "The construction separates accuracy, stability, and node
  placement."
- **Buvoli Def. 3.1–3.2:** dataset {(τ_j, y_j, r f_j, r N_j)}. a_j(b) for j>0 come from "differentiating
  polynomial approximations of the nonlinear derivative component … l_j a Lagrange interpolating polynomial".
  §4 (Table 1): "implicit EPBMs can be created … however, a detailed discussion … is outside the scope". §5:
  generalized Dahlquist test y′ = λ_1y + λ_2y, stability region S of M(z_1,z_2); slices at fixed z_1.
- **Zoto–Bowman abstract:** "the pair be robust: if the nonlinear source function has nonzero total time
  derivatives, the order of the low-order estimate should never exceed its design value."
- **Hu–Wang eq. (2.4):** U^n = e^{−k_nA}U^{n−1} + k_nφ_1(−k_nA)B^{n−1} + k_n r_n φ_2(−k_nA)(B^{n−1}−B^{n−2}), with
  r_n = k_n/k_{n−1}. Variable-step exp. Adams weights, values only, explicit. §1: "Dahlquist stability properties
  of s-step (explicit) exponential Adams methods were analyzed in [14]" (Coudière–Douanla-Lontsi–Pierre).

---

## 2. Own calculation that changes a verdict (§9.4)

The rational HEM weights were checked against the **substitution device** of ETDRK4RDP §3.3. Steps: take
R = P/E with P = the degree-(d−1) Taylor truncation of E(x)e^x. Run the φ-recurrence φ_0 = R,
φ_{k+1} = (φ_k − 1/k!)/x. Form W_{n+1} = (5/4)φ_2 + φ_3 − (9/2)φ_4, etc.

- **Cubic E (e = −1/32), exact sympy:** W^R_• − EW_•/E ≡ 0 for all four weights. R − e^x = (7/5760)x⁵ + O(x⁶).
- **Degree-5 E (table, 6 digits):** the truncation P reproduces the table's P to every printed digit. The
  substituted numerators reproduce EW_{n+1}, EW_n, EW_{n−1}, EW_d to every printed digit (10 d.p.).

So the "unique strictly-accurate realisation given E" **equals** "substitute the order-≥4 rational
R = [Ee^x]_{≤d−1}/E into the φ-recurrence". The feasibility lemma ("Ee^x has no Taylor terms of orders d..4")
is then the condition that R has order ≥ 4. The stiff-decay degree pattern comes out automatically.
Decoupling follows because the φ-recurrence (hence exactness on polynomials) is preserved. Script:
scratchpad `subst.py`, `subst5.py`. Population: the coefficient tables in `HEM_SCHEME_v1_2.md` §3.2.

Numerical cross-checks of other stated numbers (all reproduced):
- E5 sup|P/E(iy)| = 1.1273 at y = 4.581.
- E3 sup|P/E| = 1.000, sup|W_d| = 0.1253, sup|W_1| = 29/48.
- EW_ω(0) = 7/60 + 24C_5 holds for E3: 7/48. It also holds for (1−0.5728x)⁴: 0.7704, against the stated 0.771.

---

## 3. Verdicts — HEM_SCHEME_v1_2 §9

**§9.1 Class membership (Hermite datum at the new level, VoC multistep, weights = matrix functions of a partial
operator, implicit in N).**
- Closest: H-O §2.5–2.6 (explicit, values, φ(hJ_n) with re-formed history). Certaine 1960 and Beylkin et al. 1998,
  cited in H-O §2.5/§6, are implicit exponential multistep with values. Buvoli implicit EPBMs are mentioned only.
  Huo has Hermite data, but in a one-step method with scalar coefficients. HO-BIT-2011 abstract: "possibly rough
  linearization" covers the partial operator.
- Each ingredient is covered separately: implicit-in-N exponential multistep; partial/rough L; re-formed history.
  The combination is not covered: VoC weights W_d(x) multiplying h²Ṅ(u_{n+1}), with Ṅ = Jf − Lf from a
  forward-mode tangent. That is, the step u_{n+1} − hW_{n+1}(x)N_{n+1} − h²W_d(x)Ṅ_{n+1} = e^x u_n + hW_nN_n
  + hW_{n−1}N_{n−1}, which reduces to Enright k=2 at x=0.
- **Verdict:** differs in the derivative datum h²W_d(hL)Ṅ(u_{n+1}) inside exponential multistep weights; not
  found in the checked set. The doc's own "not claimed" list is consistent with the passages: it does not claim
  the first implicit exponential multistep. **Cannot close** without Mäkelä–Nevanlinna–Sipilä 1974 and
  Beylkin–Keiser–Vozovoi 1998 (§5).

**§9.2 Second-order stiff accuracy / stiff-limit theorem / Prothero–Robinson ε² vs ε.**
- Closest: H-O Thm 2.27 and 2.29 give stiff convergence order k for values-only exponential Adams, uniform in
  stiffness. That is a different statement. Neither shows reproduction of the slow-manifold terms −L⁻¹N − L⁻²Ṅ.
- **Verdict:** differs in exact reproduction of the m=0,1 slow-manifold terms, δ_0 = δ_1 = 0 (values-only order-4
  methods have δ_1 = h³N⁽⁴⁾/(4λ²)); not found in the checked set. The mechanism is plausible in any method with
  a Ṅ datum. **Cannot judge** the multiderivative-IMEX literature without Thenery Manikantan–Schütz 2024 and
  Dallerit–Tokman 2025.

**§9.3 Sum-stability (region ⊇ {Re(z_L+z_N) ≤ 0}; proved for real z_L; cubic proved for all complex z_L).**
- Closest: Buvoli §5 uses the same two-parameter test and plots slices of S(z_1,z_2) for explicit EPBMs, EAB and
  ERK. There is no half-plane containment statement, and explicit methods cannot have one. H-O has no linear
  two-parameter stability analysis of multistep methods.
- **Verdict:** differs in the containment theorem for an implicit-in-N exponential/rational multistep; not found
  in the checked set. **Cannot close** without Beylkin et al. 1998 (implicit ELP schemes; stability regions) and
  Dallerit–Buvoli–Tokman–Gaudreault ROSEXP 2024 (partitioned implicit-exponential; "a new linear-stability
  visualization"). The z_L = 0 slice is A-stability of Enright k=2, which is [K]. Jeltsch's multiderivative
  A-stability results bear on that slice only.

**§9.4 Construction theorem (uniqueness given E) + decoupling + degree-3 realisation.**
- Closest: ETDRK4RDP §3.3, eqs. (22), (26)–(28), and the ETD-Padé papers it cites. The procedure is: put a rational
  R into the φ-combinations; the weights then share one denominator; apply partial fractions. Huo's Padé–Hermite
  basis theorem is the one-step analogue: closure unique via truncated products Q_s(z)e^{c_jz}, and accuracy is
  separated from stability. P = truncation of E·e^x is Nørsett's prescribed-denominator / restricted
  approximation (the doc itself cites Laguerre zeros).
- §2 above shows the HEM realisation **is** that substitution: exactly for E3, to all printed digits for E5.
- **Verdict:** prior art covers the construction mechanism and decoupling. What remains: (a) the formal
  uniqueness statement with the per-weight stiff-decay degree pattern, in the two-step Hermite setting; (b) the
  feasibility characterisation (minimal degree 3, the cubic line E_e = λQ_{2,2} + (1−λ)Q_{1,3}). These differ only
  in setting (two-step, Ṅ weight); not found in the checked set.
- **Recommendation:** retag §9.4 from [N] to [K→N]. Cite ETDRK4RDP §3.3, Huo §5 and Nørsett restricted
  approximations. Auzinger–Łapińska 2012 (rational Adams–Padé) is likely to cover the multistep version of the
  substitution outright.

**§9.5 Embedded stiffness-consistent estimator (W_ω(x), Hermite–Birkhoff, from the reused tangent).**
- Closest: Zoto–Bowman. Their low-order exp-RK estimate is built from φ-combinations, x-dependent and robust in
  stiff order. Hu–Wang give a residual reconstruction estimator for exp. Adams-2.
- **Verdict:** prior art covers the principle of an x-dependent φ-weighted embedded estimate (one-step). It
  differs in the multistep Hermite–Birkhoff interpolant difference α with weight W_ω(x) ~ −4/x³; not found in the
  checked set.

**§9.6 Self-start with HEM-S + variable-step weights.**
- Variable step: Hu–Wang (2.4) gives variable-step exp. Adams weights with ratio r_n. **Prior art covers**
  variable-step VoC multistep weights. The Hermite node set (−ω, 0, 1, 1′) differs; not found in the checked set.
- HEM-S (two-point Hermite exponential one-step, Obreshkov at x=0): not found in the checked set. **Cannot
  judge** without "Exponential Taylor methods" (CAMWA, multiderivative exponential) and Dallerit–Tokman 2025.

**§9.7 Explicit Hermite predictor.**
- Closest: Certaine 1960 (H-O §6) uses an exponential predictor for implicit exponential one- and two-step
  methods. **Prior art covers** the predictor–corrector structure. The quadratic Hermite extrapolation of N
  differs; not found in the checked set. This is a low-weight item.

**§9.8 Application ([K→N]).** No prior-art claim beyond the combination. Not judged. ETDRK4RDP applies an
RDP-rational ETD with A = diffusion matrix to reaction–diffusion, the nearest application analogue.

---

## 4. Verdicts — CHEAPER_AND_NOVELTY §4

**§4.1 Proposition W.**
- Closest: Friesner et al. 1989 (H-O §2.4: implicit exponential methods with fixed-point iteration). Buvoli §4:
  iterators "converge to the stages and outputs of a fully implicit exponential collocation method". Standard
  argument: fixed-point contraction ≈ h·Lip(N)·sup|weight|, stiffness-independent.
- **Verdict:** principle covered (cannot fully judge without Friesner 1989). It differs in the explicit constants
  29/48 and 0.1253 from max-principle sups of the rational weights, and in the Ṅ term; not found in the checked
  set.
- **Consistency flag (rule 3, not a prior-art issue):** the bound's second term is Δt²‖(J−L)J + H f‖ with
  J = L + (J−L). Hence ‖(J−L)J‖ ≤ ‖J−L‖²+‖(J−L)L‖ grows with Δt‖L‖. It is ~Δt‖J−L‖·Δt‖L‖ unless (J−L) is small,
  or commutes with L so that sup|xW_d| = 0.314 can absorb X. The statement "The bound does not involve ‖L‖" (and
  consequence 3, β ≈ (29/48)Δt‖J_conv‖) does not follow as written for convective J−L. It holds in the
  conduction case only because J−L = L′[δ] is small. Repair before any claim.

**§4.2 Local contraction test (ρ from one tangent, Picard vs Newton).**
- Not found in the checked set. Likely close to classical rate monitoring (Hairer–Wanner IV.8, CVODE).
- **Cannot judge** from this set. Low claim weight.

**§4.3 Real-pole members ((1−γx)⁴, γ = 0.5728; min error constant over 3+1 and 2+2 patterns).**
- Closest: ETDRK4RDP §3.2 (Voss–Khaliq four distinct real poles, L-acceptable, order 4, real shifted solves).
  Restricted Padé / Laguerre zeros (Nørsett) are classical.
- **Verdict:** prior art covers real-pole rational realisations of exponential integrators. It differs in
  selection by sum-stability inside the Hermite two-step family; not found in the checked set.
- **Gap:** the scan covered 3+1 and 2+2 patterns only, not 1+1+1+1 or 2+1+1. Check: the Voss–Khaliq denominator
  is HEM-feasible (x⁴ coefficient of De^x = 1e−16). Its EW_ω(0) by the doc's formula is ≈ 1.016 > 0.771. So it
  does not beat the 4-fold pole, but "minimum over all real-pole patterns" is not established. Its sum-stability
  is unchecked.

**§4.4 Locked E₅ not A-stable in L.** An internal property, not a literature claim. Reproduced
(1.1273 at y = 4.581). Consistent with v1.2 "A(88.8°)".

**§4.5 P5 regime.** Empirical; no novelty claim to test.

**§4.6 Sharp embedded estimate as a rational action.** Same verdict as §9.5.

---

## 5. Unread leads — ranked by power to overturn a claim

1. **Mäkelä–Nevanlinna–Sipilä 1974 (BIT), exponentially fitted multistep by generalized Hermite–Birkhoff
   interpolation** → §9.1 (and §9.6). A Hermite–Birkhoff datum inside exponentially fitted (matrix-valued?)
   multistep weights would remove the main differentiator. Highest risk.
2. **Beylkin–Keiser–Vozovoi 1998 (JCP 147), implicit and explicit ELP schemes** → §9.3 (two-parameter
   stability regions of implicit exponential multistep) and §9.1. New lead from H-O §2.5, not on the fetch list.
3. **Dallerit–Tokman 2025 (BIT), stiffness-resilient exponential integrators and order conditions** → §9.2
   (stiff-limit accuracy) and §9.1. ROSEXP 2024 is the companion for §9.3.
4. Thenery Manikantan–Schütz 2024 → §9.2/§9.3 (multiderivative IMEX; asymptotic behaviour in the stiff limit).
5. Auzinger–Łapińska 2012 (rational Adams–Padé) → §9.4. Likely full coverage of the multistep substitution;
   §9.4 is already downgraded.
6. Lambert–Sigurdsson 1972, Verwer 1976 (cited in H-O §2.5) → §9.1. Check that the matrix-coefficient rational
   multistep has no derivative term, as §9.1 asserts.
7. "Exponential Taylor methods" (CAMWA) → §9.6 HEM-S, §9.1 (multiderivative exponential, one-step).
8. Jeltsch 1976–77 → the z_L = 0 slice of §9.3 only. Zhan et al. 2022 Hermite node → §9.1 (probably a value
   node). Calvo–Palencia 2006 → explicit, low risk. Friesner et al. 1989 → CHEAPER §4.1.

HO-BIT-2011 (exponential Adams, full text) should also be read before citing H-O for the partial-operator point.
Its abstract is the only source used here.


---
---

# Round 2 (2026-10-16, later the same day): verdict updates

Material: `round2/` (CARDS.md + full texts, commit 660ec4df). I read the passages myself (`pdftotext -layout`;
line numbers refer to that output). Round 1 above stands as written except where this section overrides it.
Record-only, so not read: Mäkelä–Nevanlinna–Sipilä 1974; Lambert–Sigurdsson 1972; Verwer 1976 (journal
version; its CWI precursors were read).

## R2.1 Passages that carry the updates

- **Beylkin–Keiser–Vozovoi 1998 (BKV), eq. (2.10)** (l.260–263), implicit ELP, l=1:
  u_{n+1} = e^{qΔt}u_n + Δt(γN_{n+1} + Σ_{m<M} β_m N_{n−m}).
  - The coefficients are exact functions of qΔt. They are derived using u^(k) = q^k u + Σ_j N^(j) q^{k−1−j}
    (eq. 2.13), but the scheme uses N **values** only.
  - l.88–96: "Implicit ELP schemes do not involve the linear term and typically the fixed-point iteration is
    sufficient."
- **BKV §4.1, eq. (4.3)** (l.596–612): test problem u_t = −qu + μu. The family of stability boundaries is
  plotted in the (μ_rΔt, μ_iΔt) plane at fixed qΔt.
  - §4.1 (l.630–640) gives the interpretation for advection–diffusion: q = νk² > 0, μ = ikU. **q is real and
    ≥ 0 throughout.**
- **BKV §4.2** (l.718–735), implicit ELP l=1:
  - Second order with bare coefficients (Fig. 5): "The region of absolute stability includes the entire left
    half-plane and also a part of the right half-plane." This is read off a plot.
  - Modified coefficients γ̃ = β̃_0 = Q_1/2 (Fig. 6): "Such schemes have the same stability regions as the
    differential equation (4.3) … the solution decays for μ_r − q < 0 … The A-stability of this scheme is shown
    analytically in Appendix D."
  - Third order (Fig. 7): "at qΔt = 2 the stability boundary turns into a straight (vertical) line, and for
    qΔt > 2 all the left half-plane and a part of the right half-plane become stable." Fourth order:
    "super-stable for qΔt > 4.26". Both are read off plots.
- **BKV Appendix D** (l.1087–1125): proof for (D.1) u_{n+1} = e^{−qΔt}u_n + μΔt(Q_1/2)(u_{n+1} + u_n), with
  Q_1 = (1 − e^{−qΔt})/(qΔt). The boundary locus is μ_rΔt = qΔt, a vertical line. This is a boundary-locus proof.
- **ROSEXP 2024 §4** (l.408–470):
  - Test y′ = λ_1y + λ_2y; one-step methods give R(z_1, z_2), the two-step SBDF2ERE gives roots of
    w² + R_1w + R_0.
  - A(α)-stability is computed with one of z_1, z_2 fixed and the other varying over the left half-plane.
  - "A-stable" means α = 90° for z_1 and z_2 both in C⁻. It is proved by product structure: "the stability
    function … is a product of two A-stable functions in z_1 and z_2".
  - All schemes are second order and linearly implicit; the z_1 part is (I − hJ_1/2)^{−1}.
- **Thenery Manikantan–Schütz 2024, Remark 2** (l.167–177): the quadrature fits a Hermite–Birkhoff interpolant of
  (Φ, Φ̇) through t_{n+1}, t_n, …, t_{n+1−m} and integrates it from t_n to t_{n+1}; q = 2(m+1).
  - The coefficients b^(1), b^(2) are scalars (Tab. 1). The whole f is used, with no split. The update is
    predictor–corrector, and stability uses the scalar test z (l.307–348).
- **Hochbruck–Ostermann 2011 BIT, §3, eqs. (3.4)–(3.7)** (l.285–330): "we can now exploit the relations
  g_n(t_n,u_n) = 0, ∂_u g_n(t_n,u_n) = 0 by approximating g_n … by a Hermite interpolation polynomial p_n …
  satisfying p_n(t_n) = 0".
  - The derivative condition sits at the **old** level t_n. It is a structural zero from the linearization, not
    computed Ṅ data. The scheme is explicit.
- **Auzinger–Łapińska 2012, §3, eqs. (3.2)–(3.4)** (l.255–275): rational Adams methods.
  - R(z) replaces e^z inside the recursion of the exponential-Adams coefficients:
    γ̃_0 = z^{−1}(R − 1), γ̃_k = z^{−1}(Σ_{j<k} γ̃_j/(k−j) − 1).
  - **Remark 3.1:** "the γ̃_k(z) are analogous linear combinations of the corresponding 'rational φ̃_j-functions',
    again satisfying an analogous recursion with R(z) instead of e^z … lower order approximations with a common
    denominator polynomial."
  - **Lemma 3.1:** well-definedness needs R − e^z = O(z^{q+1}) with q ≥ p − 1; then γ̃_k = P̃_k/(z^{k+1}Q).
  - Intro (l.42–50) credits Verwer: "The coefficients of the method are obtained by solving certain Vandermonde
    systems derived from the consistency conditions."
  - §2 (after Remark 2.1): "Fully nonlinear-implicit versions (analogous to Adams–Moulton schemes …) … are not
    further considered".
- **van der Houwen–Verwer, GLM I (CWI NW 10/75, first printing 1974)**:
  - §1: "coefficients of the integration formula are functions of the Jacobian matrix" with "a prescribed
    stability function".
  - §2, eqs. (2.7)–(2.8): "Formulas satisfying these conditions remain consistent of order p when the Jacobian
    matrix is inaccurately evaluated." This is the W-property for operator-coefficient multistep methods.
  - §4, eqs. (4.1)–(4.5): given R, the coefficient functions B_ℓ(z) are solved from a Vandermonde-type system
    whose right side is the recurrence D_1 = (R − 1)/z, D_{j+1} = (jD_j − 1)/z. That is the φ-recurrence with R.
  - The formulas are explicit (β_0 = 0) and use values only.
- **Dallerit–Tokman 2025, §3** (l.366–390): φ-order conditions "enable derivation of schemes that, as a minimum,
  do not include powers of J in the leading term the error … do not exhibit order reduction".
  - §6.2 (l.1416–1426): the multistep members are explicit with values at negative nodes, "identical to the
    methods derived in [4]" (Hochbruck–Ostermann).
  - §5.4 (l.1121–1152): embedded lower-order methods for error estimation.

## R2.2 Answers to the four questions

**(a) §9.3 against BKV and ROSEXP.**

*Is BKV's test the same as HEM's?* Same test family, narrower parameter set.
- BKV's −q + μ is the two-parameter test with z_L = −qΔt, but restricted to **real** z_L ≤ 0.
- BKV's linear part enters through **exact** exponential coefficients, not rational matrix coefficients. Its
  z_N = μΔt is implicit with **values only**: there is no h²W_dṄ term.
- HEM's "sum-stability" means the stability region contains {Re(z_L + z_N) ≤ 0}, i.e. Re μ ≤ q in BKV
  variables. That is the property BKV Fig. 6 describes as "the same stability regions as the differential
  equation".

*Proof or observation, and for which methods?*
- **Proof:** only for the modified second-order implicit ELP (exponential trapezoid in N, γ̃ = β̃_0 = Q_1/2),
  real q ≥ 0, by boundary locus (App. D).
- **Observation from plots:** the second-order bare-coefficient scheme ("includes the entire left half-plane"
  means Re μ ≤ 0, which is weaker than Re μ ≤ q), and the third- and fourth-order schemes. As worded, the
  third-order scheme contains the whole left μ-half-plane only for qΔt > 2. So it is **not** sum-stable at
  small qΔt, unless Fig. 7 says otherwise; I could not inspect the figure in text form.

*ROSEXP R(z_1, z_2):* the same two-parameter test.
- Its A-stability is the **product** set {Re z_1 ≤ 0} × {Re z_2 ≤ 0}, proved because R factorises. This is
  strictly weaker than sum-stability: it says nothing about Re z_N > 0 with Re(z_L + z_N) ≤ 0.
- For example, PartRosExp2 has R = ((2 + z_1)/(2 − z_1))e^{z_2}. At z_1 = 1.9, z_2 = −2 we get |R| ≈ 5.3 although
  Re(z_1 + z_2) < 0. The methods are second order, linearly implicit and one-step (one two-step member).

**Verdict change §9.3:**
- Round 1 said "not found in the checked set". It is now **prior art covers the concept and the lowest-order
  case**:
  - BKV 1998 states and proves sum-stability, for real z_L, for the order-2 implicit ELP trapezoid with exact
    exponential coefficients (App. D).
  - BKV's own plots indicate that higher-order implicit ELP schemes lose it at small qΔt.
- HEM's §9.3 **differs in**: (i) order 4, two-step, with the Hermite datum h²W_d(x)Ṅ_{n+1}; (ii) rational
  coefficients P/E, EW/E instead of exact exponentials; (iii) a proof for **complex** z_L over the whole closed
  half-plane (cubic E, Theorem D‴) and a real-z_L proof for both denominators. These are not found in the checked
  set.
- **Action:** §9.3 must cite BKV 1998 (test (4.3), App. D) for the concept. The sentence "sum-stability … is not
  [automatic] for exponential multistep methods" should be narrowed: BKV show it holds for the order-2 implicit
  ELP and appears to fail for their order-3 scheme at small qΔt.

**(b) §9.1 against Thenery Manikantan–Schütz and HO 2011.**
- Thenery Manikantan–Schütz Remark 2 covers Hermite–Birkhoff data, derivative values included, **at the new
  level t_{n+1}** in a multistep quadrature. Their coefficients are scalar and there is no split. This is the
  constant-coefficient side that §9.1 already labels known, now with a 2024 citation besides Enright 1974.
- HO 2011 §3 covers Hermite interpolation inside exponential multistep weights, but at the **old** level. Its
  derivative condition is the structural zero ∂_u g_n(t_n,u_n) = 0, not computed Ṅ data, and the scheme is
  explicit.
- BKV (2.10) and Auzinger–Łapińska cover implicit-in-N exponential multistep methods with values only. van der
  Houwen–Verwer cover operator-coefficient multistep methods with a prescribed stability function, explicit and
  values-only.

**Verdict §9.1 (narrowed, unchanged in kind):** differs in combining a **computed** derivative datum at the new
level, h²W_d(x)Ṅ(u_{n+1}) with Ṅ = Jf − Lf, with operator-valued (exact or rational) VoC weights implicit in N.
This is the BKV implicit ELP family (2.10) extended by an Ṅ_{n+1} column. Not found in the checked set.
- Still load-bearing and unread: **Mäkelä–Nevanlinna–Sipilä 1974** (exponentially fitted multistep built from
  generalized Hermite–Birkhoff interpolation; the highest remaining risk) and **Lambert–Sigurdsson 1972**
  (variable matrix coefficients; vdH–Verwer list it as a special class of generalized LMM; whether it includes a
  derivative term or an implicit level is unknown).

**(c) §9.4 against Auzinger–Łapińska: closed.**
- Auzinger–Łapińska §3 and Remark 3.1 give the device: substitute R into the coefficient recursion, which yields
  rational φ̃_j with a common denominator Q; Lemma 3.1 gives well-definedness under an order condition on R.
- van der Houwen–Verwer GLM I §4 give the earlier form: prescribe R, then solve the consistency (Vandermonde)
  system through the recurrence D_{j+1} = (jD_j − 1)/z.
- Round-1 §2 showed that HEM's numerators are exactly this substitution. Therefore:
  - The "construction theorem": **prior art covers it** for values-only multistep methods (vdH–Verwer 1974/75;
    Verwer 1976 as cited; Auzinger–Łapińska 2012).
  - Decoupling: **prior art covers it**. Both papers state that accuracy is fixed by the consistency conditions
    while R is free; Auzinger–Łapińska prove that the Padé version converges like the exponential one.
  - Feasibility lemma: **prior art covers the mechanism** (Lemma 3.1, order condition q ≥ p − 1). HEM needs
    order ≥ 4 because it also imposes exactness on t⁴ at x = 0; this is a minor variant.
- What remains is a **corollary-level** item: the extra Ṅ weight W_d^R = −½φ̃_2 + 3φ̃_4 and the explicit cubic
  line E_e = λQ_{2,2} + (1−λ)Q_{1,3} (minimal degree 3). Not found in the checked set.
- **Recommendation (stronger than round 1):** retag §9.4 from [N] to [K]. Keep only "degree-3 family" as
  [K→N]. Cite vdH–Verwer, Verwer 1976 and Auzinger–Łapińska.

**(d) §9.2 against Dallerit–Tokman.**
- Dallerit–Tokman's stiffness resilience means no powers of J in the leading error term, hence no order
  reduction. Their multistep members are explicit, use values only, and reproduce H-O's methods.
- HEM's §9.2 is a different statement: the first two slow-manifold terms −L⁻¹N − L⁻²Ṅ are reproduced exactly as
  x → −∞ (δ_0 = δ_1 = 0), together with the Prothero–Robinson ε² constant. Neither Dallerit–Tokman nor HO 2011
  (stiff order k for k-step, uniform in stiffness) makes it.
- **Verdict unchanged:** differs in exact slow-manifold reproduction through the new-level Ṅ datum; not found in
  the checked set.

## R2.3 Other updates triggered by round 2

- **§2 W-property (tagged [K→N] in HEM):** van der Houwen–Verwer GLM I eqs. (2.7)–(2.8) already state that
  operator-coefficient multistep formulas built this way stay order p with an inaccurate Jacobian. Cite them next
  to Steihaug–Wolfbrandt. Verifying the property for HEM is all that remains.
- **§9.5 estimator:** Dallerit–Tokman §5.4 gives embedded lower-order exponential methods, adding to Zoto–Bowman.
  The verdict is unchanged: the principle is covered; the multistep Hermite–Birkhoff W_ω(x) form is not found.
- **§9.6 variable step:** Auzinger–Łapińska Remark 1.1 ("All schemes considered can also be implemented with
  variable step size, and such approaches have been suggested in the literature"), Dallerit–Tokman (variable
  stepping) and Hu–Wang all cover variable-step VoC multistep weights. The Hermite node set is not found.
- **CHEAPER §4.1 Proposition W:** BKV l.88–96 adds direct prior art for the principle: implicit ELP, "typically
  the fixed-point iteration is sufficient" because the linear term is absent from the iteration. The verdict
  becomes **principle covered**. The explicit constants are not found. The round-1 consistency flag (the
  Δt²‖(J−L)J‖ term grows with ‖L‖) still stands.
- **CHEAPER §4.3 real-pole members:** no change.

## R2.4 Summary table (round 1 → round 2)

| claim | round 1 | round 2 |
|---|---|---|
| §9.1 class | differs (Ṅ_{n+1} in operator-valued implicit weights); not found | unchanged in kind, narrowed: BKV implicit ELP + Thenery–Schütz/Enright Hermite at new level each cover one half; the combination is not found |
| §9.2 stiff accuracy | differs; not found | unchanged (Dallerit–Tokman is about order reduction, not the slow manifold) |
| §9.3 sum-stability | differs; not found | **concept and order-2 real-z_L proof covered (BKV 1998 App. D)**; differs in order 4 + Hermite + rational + complex-z_L proof |
| §9.4 construction/decoupling | partly covered (ETDRK4RDP, Huo); retag [K→N] | **covered (vdH–Verwer 1974/75, Auzinger–Łapińska 2012)**; retag [K]; only the cubic line is [K→N] |
| §9.5 estimator | principle covered | unchanged (+ Dallerit–Tokman §5.4) |
| §9.6 variable step / HEM-S | variable step covered; HEM-S cannot judge | unchanged (+ A-Ł Rem. 1.1, Dallerit–Tokman) |
| §2 W-property | not assessed | covered for operator-coefficient LMM (vdH–Verwer (2.7)–(2.8)) |
| CHEAPER §4.1 | principle covered (pending Friesner) | principle covered (BKV l.88–96); gap flag stands |

## R2.5 Still unread and load-bearing (ranked)

1. **Mäkelä–Nevanlinna–Sipilä 1974, BIT 14** → §9.1. Hermite–Birkhoff data in exponentially fitted multistep
   methods: the last plausible overturn of the §9.1 differentiator. Paywalled; needs library access.
2. **Lambert–Sigurdsson 1972, SIAM J. Numer. Anal. 9** → §9.1. Matrix-coefficient multistep: does any member
   carry a y″ (derivative) term or an implicit new level? Paywalled.
3. **BKV ref. [7]** (Alpert–Beylkin–Gines–Vozovoi, adaptive multiwavelet solver) and the BKV figures themselves
   → §9.3. Needed to confirm from the figure (not the text) that the order-3 implicit ELP fails sum-stability at
   small qΔt, and whether [7] states any higher-order sum-stability.
4. Verwer 1976, Numer. Math. 27 → §9.4. Already closed by the precursors; read only for the citation.
5. Thenery Manikantan–Schütz 2026, CiCP (two-derivative low-Mach) → §9.2/§9.3, low risk. Jeltsch 1976–77 → the
   z_L = 0 slice only.
