# Round 2 passage cards (fetch only; quotes, no judgement). 2026-10-16
Line refs are to `pdftotext -layout` of the file named (re-run to reproduce). Files are in this folder.

## 1. Makela, Nevanlinna, Sipila (1974)
- Citation: M. Makela, O. Nevanlinna, A. H. Sipila, "Exponentially fitted multistep methods by generalized Hermite-Birkhoff interpolation", BIT 14 (1974) 437-451, DOI 10.1007/BF01932540 (Helsinki Univ. of Technology). Earlier report HTKK-MAT-A31 (1973), titled "...constructed by generalized Hermite-Birkhoff interpolation".
- Link: https://link.springer.com/article/10.1007/BF01932540
- Access: BIBLIOGRAPHIC RECORD ONLY (Springer page redirects to login; no open preprint found; abstract not retrieved).
- Secondary citations: Skelboe BIT 1980 (https://link.springer.com/article/10.1007/BF01932778); J. Sci. Comput. 2009 (https://link.springer.com/article/10.1007/s10915-008-9245-1).

## 2. Beylkin, Keiser, Vozovoi (1998)
- Citation: J. Comput. Phys. 147 (1998) 362-387, "A New Class of Time Discretization Schemes for the Solution of Nonlinear PDEs". File `BeKeVo1998.pdf` (26 pp). https://amath.colorado.edu/faculty/beylkin/papers/BE-KE-VO-1998.pdf
- Access: FULL.
- Abstract: "We study the stability of these schemes and show that both explicit and implicit ELP schemes have distinctly different stability properties if compared with known implicit-explicit schemes. For example, we describe explicit schemes with stability regions similar to those of typical implicit schemes used for solving advection-diffusion equations."
- Two-parameter stability (BeKeVo1998.txt l.596-612): "The proposal of [14] is to compute a family of curves (boundaries of stability regions) for a more general test problem, u_t = -q u + mu u, (4.3), where different curves correspond to different values of q. The point is that the first and second terms on the right-hand side of (4.3) may be discretized using different schemes. For example, these two terms may represent linear and nonlinear parts of the differential equation. ... Let us fix the parameter q dt and plot the family of boundaries of stability regions in the complex plane (mu_r dt, mu_i dt)."
- Implicit ELP, half-plane (l.718-721): "Implicit ELP schemes (l = 1). ... the stability diagram for the second-order scheme (l = 1, M = 1; see Table I). The region of absolute stability includes the entire left half-plane and also a part of the right half-plane. In the limit q -> 0 the stability region coincides with the left half-plane."
- Implicit coefficient tables: l.369 "Coefficients of Implicit ELP Schemes for l = 1", l.437 "... l = 2". Sec. 2 (l.114): "we introduce new multistep methods where the linear part is treated exactly". l.88-96: implicit ELP "do not involve the linear term"; the approximation is used only for the nonlinear term.

## 3a. Dallerit and Tokman (2025)
- Citation: V. Dallerit, M. Tokman, "Stiffness resilient exponential integrators and phi-order conditions", BIT Numer. Math. 65:23 (2025), DOI 10.1007/s10543-025-01062-z. File `Dallerit2025_springer.pdf`. Access: FULL (open, US Gov work).
- Abstract: "We develop stiffness resilient methods of various types such as exponential Runge-Kutta, multistep and multivalue schemes and explain how they are related to the interpolation integrators."
- Stiff order / error structure (l.366-390): "the stiff order conditions are typically difficult to solve, particularly if higher order methods have to be constructed. ... The phi-order conditions are stronger than classical ones since they preserve a particular structure of the error in terms of phi functions ... methods derived with phi-order conditions can yield schemes that do not exhibit order reduction unlike classical schemes."
- Multistep (l.1416-1426, Sec. 6.2): "Exponential multistep methods use the values of the previous iterations to approximate the value at the new step. ... y_{n+1} = y_n + phi_1(hJ) h f(y_n) + phi_3(hJ)^2 h r(y_{n-1}). ... The methods obtained in this way are identical to the methods derived in [4]" ([4] = Hochbruck-Ostermann).
- Multivalue (l.1432-1440): nodes -1 < c_j < 0, "closer to the current value".

## 3b. Dallerit, Buvoli, Tokman, Gaudreault (2024) ROSEXP
- Citation: Numer. Algorithms 96 (2024) 1143-1161, "Second-order Rosenbrock-exponential (ROSEXP) methods for partitioned differential equations", DOI 10.1007/s11075-023-01698-4. File `ROSEXP_springer.pdf`. Access: FULL.
- Abstract: "a new framework for deriving partitioned implicit-exponential integrators ... forcing term is comprised of several additive nonlinear terms ... a novel approach to visualizing the linear stability of the partitioned schemes ... A-stable, second-order methods that require only one call to the linear system solver and one exponential-like matrix function evaluation per time step."
- Two-parameter stability (ROSEXP_springer.txt l.408-447): "Any one-step method applied to (15) reduces to y_{n+1} = R(z1, z2) y_n where z1 = h lambda1, z2 = h lambda2 ... stable if |R(z1,z2)| <= 1." Multistep: "y_{n+1} + R1(z1,z2) y_n + R0(z1,z2) y_{n-1} = 0 ... stable when w1 and w2, the roots of w^2 + R1 w + R0, satisfy the root condition. Because both z1 and z2 are complex-valued, the stability regions for both one-step and multi-step methods are challenging to visualize." A(alpha)-stability defined with z1 fixed / z2 fixed (l.449-470).
- Ansatz (l.328-342): RosExp2: Q_{1,1} = Q_{1,2} = (I - 2z)^{-1}, Q_{2,*} = phi_1(z); y_{n+1} = y_n + (I - 2hJ_1)^{-1} phi_1(hJ_2) h f(y_n).

## 4. Thenery Manikantan and Schutz (2024)
- Citation: "Multi-Step Hermite-Birkhoff Predictor-Corrector Schemes", Appl. Numer. Math. 205 (2024) 281-295, DOI 10.1016/j.apnum.2024.07.011; preprint UHasselt UP-24-02 (11 Mar 2024). File `ThenerySchutz2024_UP-24-02.pdf`. Access: FULL (author preprint).
- Title ambiguity: the order said "two-derivative / multiderivative"; this is the only Thenery Manikantan-Schutz 2024 item found. A 2026 pair "Two-derivative schemes for low-Mach flows" (CiCP 40(4)) is record-only, not fetched.
- Abstract (l.18): "We conduct stability analysis up to order eight and optimize the schemes to achieve A(alpha)-stability for large alpha."
- Remark 2 (l.167-177): "The quadrature rule for the mS-HBPC(q,kmax) scheme is derived by fitting a Hermite-Birkhoff polynomial interpolant through the uniformly spaced time instances t_{n+1}, t_n, t_{n-1}, ..., t_{n+1-m} and integrating the result from t_n to t_{n+1}. ... The m+1 points gives the Hermite-Birkhoff polynomial of order 2m+1 ... q = 2(m+1)."
- Stability (l.307-348): "Stability Region = {z in C : |R_max(z)| <= 1}"; "the stability regions are bounded. To harness the advantage of an unconstrained time-step condition offered by an implicit scheme, it is crucial to possess a stability region that extends ..." (scalar test equation, one parameter z; scalar coefficients).

## 5. Auzinger and Lapinska (2012)
- Citation: BIT Numer. Math. 52(1) (2012) 3-20, "Convergence of rational multistep methods of Adams-Pade type", DOI 10.1007/s10543-011-0353-1. File `AuzingerLapinska2012_springer.pdf` (15 pp). Access: FULL.
- Abstract: "Rational generalizations of multistep schemes, where the linear stiff part of a given problem is treated by an A-stable rational approximation, have been proposed by several authors, but a reasonable convergence analysis for stiff problems has not been provided so far. In this paper we directly relate this approach to exponential multistep methods ... we consider schemes of rational Adams type based on A-acceptable Pade approximations to the matrix exponential."
- Intro (l.42-50): "The basic idea is to incorporate an A-stable rational approximation R(hA) to e^{hA}, where h is the step size and A is the matrix representing the leading stiff part of the problem. This approach leads to rational versions of multistep schemes, of semi-implicit type. In particular we refer to the work of Verwer [20] ... The coefficients of the method are obtained by solving certain Vandermonde systems derived from the consistency conditions." And: "What has been missing is a stiff convergence theory, i.e., a priori global error bounds of the form C h^p with error constants independent on the stiffness."
- Reference list: [13] Lambert and Sigurdsson 1972; [20] Verwer, Numer. Math. 27(2) 143-155 (1976).

## 6a. Lambert and Sigurdsson (1972)
- Citation: J. D. Lambert, S. T. Sigurdsson, "Multistep methods with variable matrix coefficients", SIAM J. Numer. Anal. 9(4) (1972) 715-733, DOI 10.1137/0709060 (pages verified via Auzinger-Lapinska ref [13]). https://epubs.siam.org/doi/10.1137/0709060
- Access: CITATION ONLY (SIAM returned 403; no open copy found). Sigurdsson Dundee PhD 1973 "Multistep Methods with Variable Matrix Coefficients for Systems of Ordinary Differential Equations" (Math Genealogy record, not fetched).

## 6b. Verwer (1976) and CWI precursors
- Citation: J. G. Verwer, "On generalized linear multistep methods with zero-parasitic roots and adaptive principal root", Numer. Math. 27(2) (1976) 143-155 (from Auzinger-Lapinska ref [20]). Access: CITATION ONLY for the journal paper.
- Free CWI precursors (FULL text):
  - `CWI_12618D.pdf` van der Houwen and Verwer, "Generalized linear multistep methods I: Development of algorithms with zero-parasitic roots", NW 10/75 (1st printing 1974). Abstract: "the authors propose a special class of generalized linear multistep methods. Such integration methods originate from the classical linear multistep method by replacing the coefficients of the integra[tion formula ...]" (text continues in file).
  - `CWI_9057D.pdf` Verwer, "Generalized linear multistep methods II: Numerical applications", NW 12/74. Abstract: "a third order formula for the numerical integration of stiff systems of ordinary differential equations. This formula belongs to a special class of generalized linear multistep formulas, i.e. linear multistep formulas of which the scalar coefficients are replaced by operator coefficients. An ALGOL-60 implementation of our method is presented. This procedure supplies the additional starting values and performs stepsize control."
  - `CWI_9054D.pdf` (Verwer, NW 15/75) and `VdHouwenVerwer_9059D.pdf` (NW 10/74): only first pages read; see file front matter.
- No source found stating Hermite-type data for Verwer 1976 (not located, not asserted absent).

## 7. Hochbruck and Ostermann (2011)
- Citation: BIT Numer. Math. 51(4) (2011) 889-908, "Exponential multistep methods of Adams-type". File `HO2011_BIT_KIT_manuscript.pdf` (author manuscript, 9 Dec 2011; https://publikationen.bibliothek.kit.edu/1000041812/3153431). Access: FULL (manuscript version).
- Abstract: "These methods are related to explicit Adams methods but, in contrast to the latter, make direct use of the exponential and related matrix functions of a (possibly rough) linearization of the vector field. This feature enables them to integrate stiff problems explicitly in time. A stiff error analysis is performed in an abstract framework of linear semigroups ..."
- Hermite data (l.285-298, Sec. 3, linearized methods): "In contrast to exponential Adams methods, we can now exploit the relations g_n(t_n,u_n) = 0, dg_n/du (t_n,u_n) = 0 (3.4) by approximating g_n in (3.3) by a Hermite interpolation polynomial p_n of degree k satisfying p_n(t_n) = 0 and interpolating in the points (t_{n-k+1}, g_n(t_{n-k+1},u_{n-k+1})), ..., (t_n, g_n(t_n,u_n))." (Hermite data at the old level t_n; explicit.)
- Error analysis (l.640-652): "we consider the Hermite interpolation polynomial p_n through the exact data (t_{n-k+1}, f_n(t_{n-k+1})), ..., (t_n, f_n(t_n)), satisfying p_n(t_n) = f_n(t_n)."
- Round-1 companion: Acta Numerica 2010 s2.5-2.6 (see ../SHORTLIST.md).
