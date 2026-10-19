# SANAA (rHEM₂-E₃) — novelty position after the literature pass of 16 Oct 2026

I searched for the closest prior work; the honest position is below. I cannot be 100% sure of novelty from a web pass — nobody can — and I recommend the lanes' library pass on the four items marked ▲ before anything is written as "new".

**Closest prior art.**
- *ETD / ETDRK with rational approximations of the exponential and φ-functions*: Padé (0,2), (2,2), (0,4) and real-distinct-pole approximants inside Cox–Matthews ETDRK4 — Voss & Khaliq (1996, RDP approximants), Yousuf (2009, ETDRK4-Padé(2,2)), Khaliq, Wade, Kleefeld and co-workers (2009–2016), Asante-Asamani, Kleefeld & Wade (2020, 2025), and the 2025 arXiv paper 2507.01245 (ETDRK4 with a quartic real-distinct-pole denominator: 16 shifted solves per step, explicit in N, L-acceptability by the maximum-modulus argument). **Same idea at the kernel level** (replace φ by rational functions → shifted solves) — **different scheme**: Runge–Kutta, explicit in the nonlinearity (bounded stability region in z_N), degree ≥ 4 denominators chosen to approximate e^x/φ to the scheme's order, 8–16 solves per step.
- *Exponential multistep methods*: Nørsett (1969), Calvo & Palencia (2006), Hochbruck & Ostermann (2011, Adams-type, including implicit Adams–Moulton-type variants) — exact φ-functions, no rational realisation, values-only data (no Ṅ).
- *Second-derivative / Hermite–Obreschkoff multistep*: Enright (1974), Hojjati et al.; our x = 0 limit is Enright's k = 2 formula exactly. Fully implicit, no splitting, no exponential/rational weights.
- *Restricted Padé / single-real-pole approximants*: Nørsett (1974), Nørsett–Wolfbrandt; our R₄ member has its γ at a zero of the Laguerre polynomial L₄ exactly as in that theory.
- *REXI / uniform-in-time rational approximants with shared poles* (Haut et al. 2016; Börner & Güttel 2025 for linear Maxwell): rational approximation of the exponential for linear problems, no multistep time stepping, no nonlinear term.

**What is new, as far as this pass can tell.**
1. ▲ The construction: a two-step Hermite exponential multistep formula (N at three levels + Ṅ at the new level) whose weights are rational functions with **one shared denominator fixed by the formula's own strict order conditions** (feasibility lemma: degree 3 minimal, a one-parameter family, Laguerre structure for real-pole members) — rather than by approximating e^x or the φ's separately. I found no rational-weight exponential *multistep* method in the literature, and none implicit in N.
2. ▲ **Theorem D‴**: for the cubic member, stability on the split scalar test equals the unsplit problem's half-plane for every complex z_L with Re z_L ≤ 0. For IMEX multistep (Frank–Hundsdorfer–Verwer 1997, Ascher–Ruuth–Wetton 1995) the regions are bounded in z_N; for ETD-Padé/RDP schemes likewise; I found no split-stability result of this form for an order-4 scheme implicit in N.
3. **Proposition W** and the production solver built on it: the W-form operator is within (29/48)Δt‖J − L‖ of the identity independently of ‖L‖; functional corrections with a one-tangent local contraction test and a Newton–GMRES fallback; the sharp embedded estimate as a rational action. (Estimator-coupled stopping itself is CVODE practice — not claimed.)
4. Side results: the locked degree-5 denominator is not A-stable in L (|P/E| = 1.127 on the imaginary axis), the cubic family has no real-pole member, and R₄ (one 4-fold real pole) exists at 1.1–1.5× the cost.

**What is explicitly not claimed**: replacing φ-functions by rational functions with shifted solves (Khaliq et al.); exponential multistep methods (Hochbruck–Ostermann); second-derivative multistep formulas (Enright); restricted Padé denominators (Nørsett); estimator-coupled Newton stopping (CVODE).

**Before "novel" is written anywhere**: the lanes should (i) check the two ▲ items against Hochbruck–Ostermann 2011 §5 (implicit exponential Adams–Moulton) and against any "exponential Hermite" or "two-derivative exponential" paper after 2015, (ii) check whether anyone has proved an "unsplit half-plane" stability result for a scheme implicit in N (search terms: *stability of exponential integrators under splitting*, *IMEX exponential*, *exponential Rosenbrock stability region*), and (iii) read 2507.01245 §3 closely — if a reviewer will see us as "ETD with rational functions", the paper must open with the difference (multistep, implicit in N, minimal degree, Theorem D‴).


## Sources consulted (16 Oct)
- Attipoe, Kleefeld, Asante-Asamani, *A fourth-order exponential time differencing scheme with real and distinct poles rational approximation for solving non-linear reaction-diffusion systems*, arXiv:2507.01245 (2025) — ETDRK4 with a quartic RDP denominator, 16 shifted solves per step, explicit in N; cites Voss & Khaliq (1996), Yousuf (2009), Khaliq–Wade–Kleefeld (2009–2016), Asante-Asamani–Kleefeld–Wade (2020, 2025).
- Börner & Güttel, *Fast parallel transient electromagnetic modeling using a uniform-in-time approximation to the exponential*, arXiv:2506.11657 (2025) — rational approximants with a common denominator for a linear problem, no time stepping.
- Hochbruck & Ostermann, *Exponential multistep methods of Adams-type*, BIT 2011 (and the Acta Numerica 2010 review) — exponential Adams–Bashforth/Moulton with exact φ-functions.
- Enright, *Second derivative multistep methods for stiff ODEs*, SINUM 1974 — our x = 0 limit.
- Nørsett (1974/1978), Nørsett–Wolfbrandt — restricted Padé approximants with one real pole (the structure of R₄).
- Frank, Hundsdorfer & Verwer (1997), Ascher, Ruuth & Wetton (1995) — IMEX multistep/RK stability (bounded regions in z_N).

## Envelope (added after the P5 test, 16 Oct)
The scheme's unconditional stability is in L (the heat operator) and in the split; stiffness that sits in N (acoustics in a
compressible code) is handled by the Newton fallback — stable, but not economical without an acoustic solver, and the
unresolved acoustic ringing floors the error on the full state. Positioning therefore: **conduction-stiff problems with a
nonlinear remainder** (heaters, hot bump, Taylor–Green at low Mach / acoustic CFL ≲ 1.6), against IMEX-RK as the primary
competitor; not acoustics-dominated steps. See LANES_RESPONSE_v1.md §G.4.
