# Literature shortlist: HEM novelty pass (2026-10-16)
Fetch only. No novelty judgment here; an Opus/supervisor reader judges.

## Provenance note (read first)
- `NOVELTY_POSITION.md` was NOT found (searched Downloads, the Stable_implicit repo, and all zips via `unzip -l` of bench1d_bundle_v2.zip, novelty_calculations*.zip, sources_for_lane.zip). No triangle marker appears in any novelty/ or bench1d/ file. The order is quoted in `Stable_implicit.../experiments/E31_lock_scheme/spec/E31_rulings.md` line 240.
- Nearest claim lists: `novelty/HEM_SCHEME_v1_2.md` section 9 (items 1-8, each tagged [N]) and `bench1d/CHEAPER_AND_NOVELTY.md` section 4 (items 1-6). Cards below address the claim "Hermite data at the new level inside variation-of-constants multistep weights, matrix functions of a partial operator, implicit in N" (v1_2 s9.1) and "sum-stability / Proposition W" (v1_2 s9.3 / CHEAPER s4.1), the likeliest triangle candidates. Re-map once Sanaa names the two items.
- The order says "Hochbruck-Ostermann 2011 section 5". In Acta Numerica 19 (2010), section 5 is "Applications" (p.273). The multistep content is sections 2.5-2.6.

## A. Named in the order

1. Hochbruck & Ostermann, "Exponential integrators", Acta Numerica 19 (2010) 209-286. PDF: `acta_HO2010.pdf` (https://na.math.kit.edu/download/papers/acta-final.pdf).
   Class: survey; exponential one-step and multistep methods.
   s2.5 "Exponential multistep methods": "we replace the nonlinearity in (2.1) by its interpolation polynomial at the points t_{n-k+1}, g(t_{n-k+1},u_{n-k+1}), ..., t_n, g(t_n,u_n)" (values only, explicit Adams type; Certaine 1960, Norsett 1969).
   s2.6 "Linearized exponential multistep methods": Ex. 2.28 (Tokman 2006, eq. 39): u_{n+1}=u_n+h phi_1(hJ_n)F(u_n)-h(2/3)phi_2(hJ_n)(g_n(u_n)-g_n(u_{n-1})). Rem. 2.30: "Higher-order linearized exponential multistep methods can be constructed systematically following this approach. We will discuss details elsewhere." s6 Historical remarks. Reference list includes Calvo-Palencia 2006.

2. Hochbruck & Ostermann, "Exponential multistep methods of Adams-type", BIT Numer. Math. 51 (2011). Record only (no OA PDF found): https://publikationen.bibliothek.kit.edu/1000041812 ; https://portal.mardi4nfdi.de/wiki/Exponential_multistep_methods_of_Adams-type
   Class: explicit exponential Adams, built on phi-functions of a linearization of the vector field.
   Abstract (via search record): "related to explicit Adams methods, but ... use the exponential and related matrix functions of a possibly rough linearization of the vector field"; stiff error analysis in an abstract semigroup framework; starting values; Krylov evaluation; s-step method has order s. Full text not read.

3. Attipoe, Kleefeld, Asante-Asamani, "A fourth-order exponential time differencing method built on rational approximations with real and distinct poles for nonlinear reaction-diffusion systems" (ETDRK4RDP), arXiv:2507.01245 (1 Jul 2025). PDF: `arxiv_2507.01245.pdf`.
   Class: one-step ETDRK4 with a non-Pade real-distinct-pole (RDP) rational replacing exp.
   s3 = "Development of ETDRK4RDP scheme": 3.1 Background (Cox-Matthews/Kassam-Trefethen ETDRK4, eq. 9-14); 3.2 "Real and distinct pole rational function of the matrix exponential": "fourth-order RDP rational approximation to e^z developed by D. A. Voss and A. Q. M. Khaliq [18] in 1996 ... R(z)=N(z)/D(z)=(1+a1 z+a2 z^2+a3 z^3)/((1-b1 z)(1-b2 z)(1-b3 z)(1-b4 z))"; 3.3 derivation; 3.4 algorithm (four real shifted solves (I+b_i kA)J_i = ... per stage). Also: "Pade (0,4) rational functions are L-acceptable they have complex poles ... Pade (2,2) rational functions are only A-acceptable". No derivative/Hermite/multistep content (text grep: none). Relevant to the single real-pole (1-gamma x)^4 / real-pole member (CHEAPER s4.3).

## B. Shortlist, post-2015 and adjacent

4. Huo, "Arbitrary-Order Pade-Closed Anchored Two-Derivative Time Discretizations: s Active Stages, Order 2s, and L-Stability", arXiv:2607.24592 (27 Jul 2026). PDF: `arxiv_2607.24592.pdf`.
   Class: implicit two-derivative ONE-STEP (Hermite anchor), Pade-closed; not exponential.
   Abstract: "At each information node the method uses both the vector field and its first total time derivative ... closure fixed by the second-subdiagonal Pade approximant [s-1/s+1]e^z ... R_s(z)=P_s(z)/Q_s(z) ... L-stable (and therefore A-stable) for every positive integer s."

5. Buvoli, "Exponential Polynomial Block Methods", arXiv:2011.00670 (2021). PDF: `arxiv_2011.00670.pdf`.
   Class: exponential general linear / block methods from polynomial interpolation; compared with exponential linear multistep methods. Values only. Abstract: "improved stability compared to existing exponential linear multistep methods."

6. Zoto & Bowman, "Robust Exponential Runge-Kutta Embedded Pairs", arXiv:2303.12139 (2023). PDF: `arxiv_2303.12139.pdf`.
   Class: explicit exp-RK embedded pairs; H-O stiff order conditions solved via phi-combinations. Relevant to the embedded-estimator claim (v1_2 s9.5): "A key requirement is that the pair be robust: if the nonlinear source function has nonzero total time derivatives, the order of the low-order estimate should never exceed its design value."

7. Hu & Wang, "A posteriori error estimates for the two-step explicit exponential Adams method for parabolic equations", arXiv:2608.22162 (23 Aug 2026). PDF: `arxiv_2608.22162.pdf`.
   Class: variable-step 2-step explicit exponential Adams; cites H-O order s and Dahlquist-stability analysis of exponential Adams. Relevant to variable-step weights (v1_2 s9.6) and to stability statements for exponential multistep methods.

8. Dallerit, Buvoli, Tokman, Gaudreault, "Second-order Rosenbrock-exponential (ROSEXP) methods for partitioned differential equations", Numer. Algorithms 96 (2024) 1143-1161. https://link.springer.com/article/10.1007/s11075-023-01698-4 (abstract page only).
   Class: partitioned implicit-exponential one-step (implicit in one part, exponential in the other). Relevant to the split "exponential in L, implicit in N" (sum-stability, v1_2 s9.3). Abstract: "a new framework for deriving partitioned implicit-exponential integrators for stiff systems", plus a new linear-stability visualization. Full text not read.

9. Dallerit & Tokman, "Stiffness resilient exponential integrators and order conditions", BIT Numer. Math. (online 6 May 2025). Record only: citation seen in a search; abstract not retrieved. Likely the "Dallerit-Tokman" the HEM docs cite; v1_2 s9.1 asserts it is explicit in N and values only. Unverified here; needs a read.

10. "Exponential Taylor methods: Analysis and implementation", Comput. Math. Appl. (ScienceDirect pii S0898122112004348; authors not verified by me). Record only.
    Class: multiderivative exponential integrators: "based on a Taylor series expansion of the semilinearity about the numerical solution, and the required derivatives are computed by automatic differentiation." Closest "multiderivative exponential" hit; one-step, explicit.

11. Zhan et al., exponential multistep methods for stiff delay differential equations (Axioms, Apr 2022; https://doaj.org/article/2c6912250ec04be180df019a4e6352f4 ; ResearchGate 360075853). Record only.
    Class: exponential Rosenbrock multistep (linearization along the numerical solution). Search record: interpolation uses "a Hermite node at the beginning of each step", stiff order k+1 for k steps. Passage to check: the construction of the Hermite node (does it carry derivative data?).

12. Auzinger & Lapinska, "Convergence of rational multistep methods of Adams-Pade type", BIT 52 (2012) (pre-2015, context). https://pub.pg.edu.pl/pl/publication/128082/ Record only.
    Class: rational Adams-type schemes from A-acceptable Pade approximations to exp, related to exponential multistep methods; convergence result. Closest prior art for rational (Pade) denominators in a multistep setting.

## Not found
- No paper located described as "exponential Hermite", "two-derivative exponential multistep", "exponential Obreschkoff", or "linearly implicit two-derivative multistep with Pade denominator" (standard and extended searches, several phrasings). Absence in a web search is not proof. Classical leads cited in search records, unread: Makela-Nevanlinna-Sipila 1974 BIT (exponentially fitted multistep by generalized Hermite-Birkhoff interpolation); Jeltsch 1976-77 (A-stability of multistep multiderivative); Enright 1974 and Cash 1981 (both in sources_for_lane.zip); Thenery Manikantan-Schutz 2024.
- Calvo & Palencia 2006, Numer. Math. 102, 367-381, "A class of explicit multistep exponential integrators for semilinear problems": in the H-O reference list, not fetched.
