# Literature shortlist: the methods tested in E13 ("sound in L")

Compiled 2026-10-07 by the E13 literature agent (read-only research). It follows the protocol of
`sound_in_L_shortlist.md` in this folder and does not repeat any entry of that file (Turkel 1987, Giraldo, Kelly &
Constantinescu 2013, Ullrich & Jablonowski 2012, Steihaug & Wolfbrandt 1979 and the others stay there).

**How each citation was checked.** Every record was pulled from the Crossref API (`api.crossref.org/works/<DOI>`):
authors, title, journal, volume, issue, pages and year. The raw records are stored in
`experiments/E13_sound_in_L_team/results/L/crossref.json` (script `code/L/crossref_check.py`). A paper marked
**VERIFIED** has a Crossref record that matches every field given here. The year is the year of the printed issue.
Abstracts came from OpenAlex (stored in the same JSON), or from the first page of the PDF where we saved one.
Where neither was available, the entry says so in a **Caution** line, and the summary rests on the paper's standard
content as cited in the literature. Those summaries must be checked against the paper before they are quoted.

**Saved PDFs** (this folder; every one is a legal open copy):

| File | Source |
|---|---|
| `Gottlieb_Mullen_Ruuth_2006_JSC_authorcopy.pdf` | author's page, Brown University (cfm.brown.edu/people/sg) |
| `Puppo_Semplice_Visconti_2023_arXiv2102.00741.pdf` | arXiv preprint |
| `Puppo_Semplice_Visconti_2024_arXiv2307.14685.pdf` | arXiv preprint |
| `Albi_Pareschi_2021_arXiv2001.03974.pdf` | arXiv preprint |
| `Koren_1988_JCP_CWIrepository.pdf` | CWI institutional repository (ir.cwi.nl/pub/9869) |
| `Bohmer_Hemker_Stetter_1984_CWIrepository.pdf` | CWI institutional repository (ir.cwi.nl/pub/1831) |
| `Birken_2015_arXiv1309.7766.pdf` | arXiv preprint |
| `Frank_Hundsdorfer_Verwer_1997_CWIrepository.pdf` | CWI institutional repository (ir.cwi.nl/pub/119) |
| `Rosales_Seibold_Shirokoff_Zhou_2017_arXiv1609.04130.pdf` | arXiv preprint |
| `Seibold_Shirokoff_Zhou_2019_arXiv1804.06900.pdf` | arXiv preprint |

**Open copies we did not save** (the legal source refused a scripted download, or the copy is not the paper):
- Durran & Blossey 2012 and Bénard 2003: AMS free PDFs (URLs in the entries). Scripted download returned an empty file.
- Boscarino, Filbet & Russo 2016: HAL copy hal-00983924 (bot check blocked the download).
- Persson & Peraire 2008: MIT DSpace hdl.handle.net/1721.1/52444 (download returned HTML).
- Weller, Lock & Wood 2013: ScienceDirect lists an open PDF; download returned HTML.
- SUNDIALS: OSTI has only a 2002 workshop preprint (UCRL-JC-149711), not the TOMS paper.
- Hairer's RADAU5 source code (unige.ch/~hairer/prog/stiff/radau5.f) was read for the stop rule in entry C1.

We did not use subscription-only copies.

---

## What "our scheme" means in this file

Vocabulary as in `experiments/E13_sound_in_L_team/spec/digest.md`, "Common definitions". Three methods are
compared with prior art in every entry:

- **(a) Frozen weights.** The WENO5-Z nonlinear weights are captured at u_n and held fixed inside the residual
  G(u) = −E u + Δt W_{n+1} N(u) + Δt² W_d Ṅ(u) + F of a 4th-order implicit multistep step with rational weights
  W(x) = numerator/(1 − γ_E x)⁵. Ṅ(u) is a finite-difference product through the frozen-weight flux. The step is
  converged by a chord (simplified Newton) iteration whose matrix A is frozen at u_n, with FGMRES(10).
  E13 PART_A tests remedies: re-capture at the answer, true-residual passes after the frozen solve, an adaptive
  switch, and extrapolated weights w(u_n) + (w(u_n) − w(u_{n−1})).
- **(b) Sound in L.** L_ac is the acoustic operator linearised about the gas at rest, discretised by a 6th-order
  central difference, with the local h and c² frozen each step. The chord preconditioner is
  M = (I − γ_E Δt L_tot)⁵: five solves with one factor, each reduced by velocity elimination to a scalar SPD
  pressure/energy equation solved by Jacobi-CG. The relaxed weight set re-derives the four numerators so that
  the scalar amplification factor ρ ≤ 1 when the Doppler-shifted N eigenvalue z_N has the opposite sign to the
  acoustic one (counter-flow), for |z_N| ≤ 2. E13 PART_C tests advection preconditioners for the "velocity in L"
  alternative.
- **(c) Proposed stop rule.** Production rule: stop when ‖G‖ ≤ max(1e-6‖G0‖, 10·floor). Proposed fix: the floor is
  the smallest ‖G‖ over passes only (G0 excluded); accept on the floor only if floor ≤ 1e-3‖G0‖; otherwise the step
  fails. E13 PART_B also tests a Hairer–Wanner contraction-rate rule and a rule tied to the scheme's error estimate.

---

## A. Frozen or lagged nonlinear weights inside implicit steps; defect correction

### A1. Gottlieb, Mullen & Ruuth (2006) — VERIFIED (closest prior art for (a))
S. Gottlieb, J. S. Mullen, S. J. Ruuth. *A Fifth Order Flux Implicit WENO Method.* Journal of Scientific Computing
**27**(1–3), 271–287 (2006). DOI: 10.1007/s10915-005-9034-z.
URL: https://link.springer.com/article/10.1007/s10915-005-9034-z (author copy saved)

**What it does.** It writes the WENO derivative as L(u) = W(u)F(u): a matrix of nonlinear weights times the fluxes.
The method is "flux implicit": the weight matrix is taken from an already known state, and only F is implicit. In
the predictor version the weights come from an explicit predictor ũ; in the predictor-free version
u_{n+1} = u_n + Δt W(u_n) F(u_{n+1}) they are frozen at u_n. Past terms keep their own exact weights, e.g.
AM3 corrector: u_{n+1} = u_n + Δt[5/12 W(ũ)F(u_{n+1}) + 8/12 W(u_n)F(u_n) − 1/12 W(u_{n−1})F(u_{n−1})]. The authors
argue that a predictor one order lower than the corrector suffices, because the predicted weights enter multiplied
by Δt. Tests: scalar linear advection and Burgers, time orders 1–3, with MATLAB's Jacobian-based solver. They feared
that weights frozen at t_n would cross a shock at t_{n+1}; in their tests both first-order variants behaved alike.
Stability depended strongly on the time integrator (BDF3 corrector oscillated above CFL 0.5).

**Relation to our scheme.**
- (a) This is the same idea: weights frozen at a known state, the implicit solve then sees a weight-free flux. Our
  "frozen at u_n" variant is their predictor-free variant, applied to the new-time terms N(u_{n+1}) and Ṅ(u_{n+1})
  of a 4th-order step. Their "frozen at a predictor" is our "frozen at u^P".
- Differences: our step is 4th order with rational weights in x and an Ṅ term; we solve by chord iteration with
  FGMRES on the Euler equations, not a scalar Jacobian solve. By their own "one order lower" argument, weights
  frozen at u_n (a zeroth-order predictor) cost one order in the weight-lag part of the error; that is the first-order
  lag E13 PART_A measures. Their 3rd-order table (method 3a) shows erratic observed orders (6.07, 3.01, 2.08, 2.48,
  2.67), so their own data do not cleanly show full order either.
- (b), (c): no acoustic operator, no preconditioner, no stop rule discussed.

### A2. Puppo, Semplice & Visconti (2023) — VERIFIED
G. Puppo, M. Semplice, G. Visconti. *Quinpi: Integrating Conservation Laws with CWENO Implicit Methods.*
Communications on Applied Mathematics and Computation **5**(1), 343–369 (2023; online 2022).
DOI: 10.1007/s42967-021-00171-0. URL: https://arxiv.org/abs/2102.00741 (saved)

**What it does.** A low-order implicit predictor (composite backward Euler at the DIRK abscissae) is computed first.
It sets the nonlinear CWENO weights of a third-order reconstruction, and it serves for limiting in time
(a-posteriori blending of the predictor and the third-order solution). With the weights fixed, the third-order DIRK
stages are linear in the reconstruction; for a linear conservation law each stage is a banded linear solve. The
authors contrast this with Gottlieb et al. (2006), whose explicit predictor fails at large Courant numbers; the
implicit predictor is stable, so the predicted weights stay reliable at high CFL. Third-order convergence is shown
on smooth scalar problems; tests are scalar linear and nonlinear conservation laws.

**Relation to our scheme.**
- (a) Same aim (remove the weight nonlinearity from the implicit solve), but the weights are frozen at an implicit
  low-order predictor at each stage time, not at u_n. Closest published analogue of our "frozen at u^P" variant.
- Differences: DIRK, not multistep; 3rd order; scalar; time limiting replaces our chord/FGMRES convergence of a
  fully implicit residual. No acoustic splitting, no preconditioner, no stop rule.

### A3. Puppo, Semplice & Visconti (2024) — VERIFIED
G. Puppo, M. Semplice, G. Visconti. *Quinpi: Integrating Stiff Hyperbolic Systems with Implicit High Order Finite
Volume Schemes.* Communications in Computational Physics **36**(1), 30–70 (2024). DOI: 10.4208/cicp.oa-2023-0199.
URL: https://arxiv.org/abs/2307.14685 (saved)

**What it does.** Extends Quinpi to systems. A first-order implicit predictor freezes the nonlinear coefficients of
the essentially non-oscillatory reconstruction and assists limiting in time. It adds a conservative, flux-centred
a-posteriori time limiter: high-order fluxes at troubled cells, detected by numerical entropy indicators, are
replaced by low-order fluxes. Tests are classical and artificially stiff problems for the Euler equations.

**Relation to our scheme.**
- (a) The only systems-level (Euler) frozen-weight implicit scheme we found. Weights frozen at a predictor, as in A2.
- (b) Stiffness is handled by fully implicit Euler stages, not by splitting off an acoustic operator; no
  physics-based preconditioner. (c) Not discussed.

### A4. Boscarino, Filbet & Russo (2016) — VERIFIED
S. Boscarino, F. Filbet, G. Russo. *High Order Semi-implicit Schemes for Time Dependent Partial Differential
Equations.* Journal of Scientific Computing **68**(3), 975–1001 (2016). DOI: 10.1007/s10915-016-0168-y.
URL: https://hal.science/hal-00983924 (HAL open copy; not saved, see header)

> **Caution:** not read in this session. Summary from the description in Albi & Pareschi (2021, A5), which builds on it.

**What it does.** For systems u' = H(t, u, u) that cannot be split additively into stiff and non-stiff parts, it
treats the first argument explicitly and the second implicitly, by rewriting the system as a partitioned one and
applying high-order IMEX Runge–Kutta methods. When H is linear in the implicit argument, each stage is a linear
solve.

**Relation to our scheme.** (a) The general framework behind "evaluate the nonlinear coefficient (here: the WENO
weights) at an explicit state, keep the flux implicit" at high order, with order conditions. Our frozen-at-u_n
variant is the first-order member of this family; the extrapolated-weights remedy is a higher-order member. Ours is
multistep and keeps a fully nonlinear implicit flux (convection) in G, so it is not linearly implicit.

### A5. Albi & Pareschi (2021) — VERIFIED
G. Albi, L. Pareschi. *High Order Semi-implicit Multistep Methods for Time-Dependent Partial Differential Equations.*
Communications on Applied Mathematics and Computation **3**(4), 701–718 (2021). DOI: 10.1007/s42967-020-00110-5.
URL: https://arxiv.org/abs/2001.03974 (saved)

**What it does.** It builds high-order semi-implicit linear multistep methods for u' = H(t, u, u), stiff only in the
last argument. The first-order prototype is u_{n+1} = u_n + Δt H(t_{n+1}, u_n, u_{n+1}). Via the partitioned form
(u' = H(u, v), v' = H(u, v)) it uses IMEX multistep order conditions, which are simpler than in the additive case.
It analyses stability for linear advection–diffusion and in the strong-stability-preserving (SSP) setting. Tests:
nonlinear reaction–diffusion and convection–diffusion.

**Relation to our scheme.**
- (a) Closest multistep prior art for the extrapolated-weights remedy: the explicit argument is extrapolated from
  past steps to the order of the method, so the lag does not cost order. Weights frozen at u_n are exactly their
  first-order prototype applied to the weights.
- Differences: they treat the stiff argument linearly; our N(u_{n+1}) is fully nonlinear and implicit, and our
  denominators are rational (1 − γ_E x)⁵. No acoustic operator or preconditioner. No stop rule.

### A6. Koren (1988) — VERIFIED
B. Koren. *Defect correction and multigrid for an efficient and accurate computation of airfoil flows.* Journal of
Computational Physics **77**(1), 183–206 (1988). DOI: 10.1016/0021-9991(88)90162-3.
URL: https://ir.cwi.nl/pub/9869/9869D.pdf (saved)

**What it does.** For the steady 2D Euler equations, the second-order (limited) discretisation is solved by
iterative defect correction: each cycle solves a robust first-order Osher discretisation by nonlinear multigrid
(symmetric Gauss–Seidel smoothing), with the second-order defect on the right-hand side. Five second-order schemes
are compared on NACA0012 cases. Convergence is grid-independent and needs no parameter tuning.

**Relation to our scheme.**
- (a) Remedy "frozen solve, then passes on the true residual": this is defect correction. A cheaper operator (here:
  the frozen-weight residual and chord matrix) drives the iteration; the true residual defines the answer. Koren
  shows it works for non-smooth (shocked) problems.
- Differences: steady state, second order, first-order operator as the approximate inverse; ours is a time step of
  a 4th-order implicit multistep method with FGMRES.

### A7. Böhmer, Hemker & Stetter (1984) — VERIFIED
K. Böhmer, P. W. Hemker, H. J. Stetter. *The Defect Correction Approach.* In: Defect Correction Methods,
Computing Supplementum **5**, 1–32 (1984), Springer. DOI: 10.1007/978-3-7091-7023-6_1.
URL: https://ir.cwi.nl/pub/1831/1831D.pdf (saved)

**What it does.** An introductory survey that sets the unifying frame for defect correction: define the defect of
an approximate solution, use it in a simplified version of the problem to get a correction, iterate.

**Relation to our scheme.** (a) The general reference for remedies R3/R4 (re-capture weights at the answer, or
correct with the true residual). Our "simplified problem" is the frozen-weight residual with a chord matrix frozen
at u_n. (Crossref gives the book series title, not the volume number; "5" is from the PDF's first page.)

### A8. Knoll, Chacón, Margolin & Mousseau (2003) — VERIFIED
D. A. Knoll, L. Chacón, L. G. Margolin, V. A. Mousseau. *On balanced approximations for time integration of
multiple time scale systems.* Journal of Computational Physics **185**(2), 583–611 (2003).
DOI: 10.1016/s0021-9991(03)00008-1. URL: https://doi.org/10.1016/s0021-9991(03)00008-1 (no open copy found)

> **Caution:** no abstract available (publisher elides it). Summary from the paper's standard content; check before quoting.

**What it does.** It studies the accuracy of time integration for multiple-time-scale systems when terms are
split or their nonlinear coefficients are lagged (linearised about the old time level). Such approximations can be
first order and unbalanced even when each piece is formally second order. It argues for nonlinearly consistent
(fully converged, e.g. JFNK) time steps.

**Relation to our scheme.** (a) The reference for "lagging a nonlinear coefficient costs order": the first-order
global lag that PART_A measures for weights frozen at u_n. Our remedies (re-capture, true-residual passes,
extrapolation) are ways back to a consistent step without dropping the frozen-weight solver.

---

## B. Preconditioners for implicit advection and for acoustic-implicit Newton–Krylov solves

### B1. Beam & Warming (1978) — VERIFIED
R. M. Beam, R. F. Warming. *An Implicit Factored Scheme for the Compressible Navier-Stokes Equations.* AIAA Journal
**16**(4), 393–402 (1978). DOI: 10.2514/3.60901. URL: https://arc.aiaa.org/doi/10.2514/3.60901

**What it does.** A second-order, noniterative, spatially factored (approximate factorisation / ADI) implicit scheme
for compressible Navier–Stokes in conservation form. Cross derivatives are explicit. It is written in delta form
(increments of conserved variables and fluxes), which makes the steady state independent of Δt. It is
unconditionally stable (linear analysis) and is shown on a shock–boundary-layer interaction.

**Relation to our scheme.** (b)/PART_C: the source of option (c) in PART_C, (I − θΔt A_adv)(I − θΔt L_ac) with the
O(Δt²) splitting error. In Beam–Warming the factorisation is the scheme. Ours would be only a preconditioner inside
FGMRES, so the splitting error affects iterations, not accuracy. Our factors split by physics (advection vs
acoustics), not by coordinate direction.

### B2. Briley & McDonald (1977) — VERIFIED
W. R. Briley, H. McDonald. *Solution of the multidimensional compressible Navier-Stokes equations by a generalized
implicit method.* Journal of Computational Physics **24**(4), 372–397 (1977). DOI: 10.1016/0021-9991(77)90029-8.
URL: https://doi.org/10.1016/0021-9991(77)90029-8 (no open copy found)

> **Caution:** no abstract available. Summary from standard content.

**What it does.** A linearised block implicit (LBI) scheme: the nonlinear terms are linearised by Taylor expansion
about the old time level, and the multidimensional block system is split by ADI into block-tridiagonal solves
along coordinate lines.

**Relation to our scheme.** (b) Same lineage as B1, contemporary and independent. Like B1, the factorisation is
the update and is direction-split; ours is a physics-split preconditioner. (a) Its linearisation about t_n is the
"lagged coefficient" idea of A8 applied to the whole flux.

### B3. Pulliam & Chaussee (1981) — VERIFIED
T. H. Pulliam, D. S. Chaussee. *A diagonal form of an implicit approximate-factorization algorithm.* Journal of
Computational Physics **39**(2), 347–363 (1981). DOI: 10.1016/0021-9991(81)90156-X.
URL: https://doi.org/10.1016/0021-9991(81)90156-X (no open copy found)

> **Caution:** no abstract available. Summary from standard content.

**What it does.** It diagonalises the flux Jacobians inside each approximate-factorisation factor by their
eigenvector matrices, so the block-tridiagonal solves become scalar (penta)diagonal solves, one per
characteristic field. The steady state is unchanged; time accuracy is reduced.

**Relation to our scheme.** (b) The reference for decoupling a 1D Euler factor into scalar wave-family solves. Our
at-rest elimination instead reduces the acoustic factor to one scalar SPD equation for pressure/energy. A
characteristic (diagonal) factor would include the velocity (u, u ± c), which is the "velocity in L" route of PART_C.

### B4. Yoon & Jameson (1988) — VERIFIED
S. Yoon, A. Jameson. *Lower-upper Symmetric-Gauss-Seidel method for the Euler and Navier-Stokes equations.* AIAA
Journal **26**(9), 1025–1026 (1988). DOI: 10.2514/3.10007. URL: https://arc.aiaa.org/doi/10.2514/3.10007

**What it does.** LU-SGS: an approximate Newton relaxation for steady Euler and Navier–Stokes that needs no flux
splitting and only scalar diagonal inversions. The Jacobians are approximated by their spectral radii, giving
forward and backward sweeps. It is vectorisable, unconditionally stable in the linear sense, and used as a multigrid
smoother; shown on transonic flow.

**Relation to our scheme.** (b)/PART_C option (d), flow-direction Gauss–Seidel / LU-SGS sweeps on the advection part.
Differences: LU-SGS approximates the whole Jacobian (acoustics included) by spectral-radius diagonals, and it is a
steady-state relaxation. Ours would apply sweeps only to the advection part, inside a preconditioner whose acoustic
part is the exact at-rest elimination.

### B5. Wright, Candler & Bose (1998) — VERIFIED
M. J. Wright, G. V. Candler, D. Bose. *Data-Parallel Line Relaxation Method for the Navier-Stokes Equations.* AIAA
Journal **36**(9), 1603–1609 (1998). DOI: 10.2514/2.586. URL: https://arc.aiaa.org/doi/10.2514/2.586

**What it does.** A Gauss–Seidel line-relaxation method modified for massively parallel computers (DPLR). Implicit
block-tridiagonal solves along body-normal lines, relaxation in the other directions. It converges fast, also on the
high-aspect-ratio grids of high-Reynolds-number flows, at the cost of more memory.

**Relation to our scheme.** (b) The line-implicit reference for PART_C. Lines would carry advection in the flow
direction; our acoustic part already has an exact (eliminated) inverse. DPLR is a steady-state relaxation of the full
Jacobian, not a preconditioner for a time-accurate step.

### B6. Persson & Peraire (2008) — VERIFIED
P.-O. Persson, J. Peraire. *Newton-GMRES Preconditioning for Discontinuous Galerkin Discretizations of the
Navier–Stokes Equations.* SIAM Journal on Scientific Computing **30**(6), 2709–2733 (2008).
DOI: 10.1137/070692108. URL: http://hdl.handle.net/1721.1/52444 (MIT open copy; not saved)

**What it does.** Implicit BDF time stepping of compressible Navier–Stokes with 4th-order DG; Newton with
preconditioned GMRES at every step. Block Jacobi and Gauss–Seidel with multilevel schemes lack robustness at low Mach,
on stretched grids and at high Reynolds number. They propose a coarse-scale correction with block-ILU(0)
post-smoothing, and find that ILU(0) depends critically on element ordering; a greedy minimum-discarded-fill ordering
is proposed.

**Relation to our scheme.** (b) The time-accurate, high-order Newton–GMRES analogue of our solver. Their finding
that low Mach breaks generic preconditioners is the motivation for our physics-split acoustic factor. Their ordering
result is the matrix-based version of "sweep in the flow direction" (PART_C (d)). Differences: matrix-based (they
store the Jacobian), BDF, DG; ours is matrix-free (FD products) with a 4th-order rational-weight step.

### B7. Mousseau, Knoll & Reisner (2002) — VERIFIED (closest prior art for the preconditioner in (b))
V. A. Mousseau, D. A. Knoll, J. M. Reisner. *An Implicit Nonlinearly Consistent Method for the Two-Dimensional
Shallow-Water Equations with Coriolis Force.* Monthly Weather Review **130**(11), 2611–2625 (2002).
DOI: 10.1175/1520-0493(2002)130<2611:AINCMF>2.0.CO;2.
URL: https://journals.ametsoc.org/view/journals/mwre/130/11/1520-0493_2002_130_2611_aincmf_2.0.co_2.xml

**What it does.** A fully implicit, nonlinearly consistent (all unknowns at the new level, solved together, no
splitting error) second-order method for 2D shallow water, allowing gravity-wave and advection CFL above one. The
nonlinear solve is JFNK. **The preconditioner is a semi-implicit step**: its height (Helmholtz) matrix is solved by
multigrid. It is compared with a traditional semi-implicit method; with a modified-equation analysis, the consistent
method keeps accuracy when the time step resolves the dynamical time scale.

**Relation to our scheme.** (b) This is our preconditioner idea: the fast-wave semi-implicit operator, reduced by
elimination to one scalar elliptic equation, used inside Newton–Krylov rather than as the update. Differences:
- Our time integrator is a 4th-order multistep step with an Ṅ term and the repeated factor (1 − γ_E x)⁵; theirs is
  second order.
- Our preconditioner is five solves of one factor; our scalar equation is solved by Jacobi-CG to 1e-3, theirs by
  multigrid.
- Ours is Euler with acoustics (and implicit heat in L), not shallow water; our L_ac is linearised at rest with local
  h and c², and also enters the scheme's weights W(x), not only the preconditioner.

### B8. Reisner, Mousseau, Wyszogrodzki & Knoll (2005) — VERIFIED
J. M. Reisner, A. Mousseau, A. A. Wyszogrodzki, D. A. Knoll. *An Implicitly Balanced Hurricane Model with
Physics-Based Preconditioning.* Monthly Weather Review **133**(4), 1003–1022 (2005). DOI: 10.1175/mwr2901.1.
URL: https://journals.ametsoc.org/view/journals/mwre/133/4/mwr2901.1.xml

**What it does.** A fully implicit ("implicitly balanced") compressible Navier–Stokes hurricane model with
simplified differentiable microphysics, solved by JFNK with a physics-based preconditioner. It allows CFL > 1 for
advection, gravity and sound waves; the dynamical time scale must still be respected for accuracy. On a precipitating
moist bubble it reaches a given accuracy more cheaply than first-order and leapfrog semi-implicit schemes.

**Relation to our scheme.** (b) Compressible (sound-carrying) version of B7: physics-based preconditioning of a fully
implicit step with acoustics. Same differences as B7 (order, factor structure, Ṅ term). The abstract does not state
the preconditioner's exact form; we did not read the body.

### B9. Park, Nourgaliev, Martineau & Knoll (2009) — VERIFIED
H. Park, R. R. Nourgaliev, R. C. Martineau, D. A. Knoll. *On physics-based preconditioning of the Navier–Stokes
equations.* Journal of Computational Physics **228**(24), 9131–9146 (2009). DOI: 10.1016/j.jcp.2009.09.015.
URL: https://doi.org/10.1016/j.jcp.2009.09.015 (no open copy found)

> **Caution:** no abstract from OpenAlex or the publisher; summary from a search-engine copy of the abstract. Body not read.

**What it does.** A fully implicit JFNK solver for compressible Navier–Stokes in conservative form at low to
intermediate Mach number, where slow advective modes coexist with fast acoustic modes. The physics-based
preconditioner transforms the equations to primitive-variable form in the preconditioning step, where the stiff
acoustic part can be isolated and approximately inverted.

**Relation to our scheme.** (b) The closest compressible-flow analogue of our acoustic factor. Differences to check
when the body is read: whether their acoustic part keeps the velocity (our L_ac is at rest), how their scalar
pressure equation is solved, and their time integrator (ours is 4th-order multistep, one repeated factor).

### B10. Mousseau, Knoll & Rider (2000) — VERIFIED
V. A. Mousseau, D. A. Knoll, W. J. Rider. *Physics-Based Preconditioning and the Newton–Krylov Method for
Non-equilibrium Radiation Diffusion.* Journal of Computational Physics **160**(2), 743–765 (2000).
DOI: 10.1006/jcph.2000.6488. URL: https://doi.org/10.1006/jcph.2000.6488 (no open copy found)

> **Caution:** no abstract available. Summary from standard content.

**What it does.** Introduces "physics-based preconditioning": an operator-split, semi-implicit (linearised) version
of the physics is used as the preconditioner of a JFNK solve of the fully implicit system, so the converged answer
has no splitting error. Applied to non-equilibrium radiation diffusion.

**Relation to our scheme.** (b) The origin of the term. Our preconditioner is physics-based in this sense: L_tot
(at-rest acoustics + frozen heat) is the simplified physics. Our heat part (frozen-κ, symmetrised K_sym) is close to
their diffusion setting.

### B11. Knoll & Keyes (2004) — VERIFIED
D. A. Knoll, D. E. Keyes. *Jacobian-free Newton–Krylov methods: a survey of approaches and applications.* Journal of
Computational Physics **193**(2), 357–397 (2004). DOI: 10.1016/j.jcp.2003.08.010.
URL: https://doi.org/10.1016/j.jcp.2003.08.010 (no open copy found)

> **Caution:** no abstract available. Summary from standard content.

**What it does.** The standard review of JFNK: finite-difference Jacobian–vector products (choice of perturbation),
inexact Newton forcing terms, globalisation, and preconditioning (incomplete factorisations, multigrid,
physics-based / semi-implicit preconditioners), with applications across fluids, plasma, radiation and geophysics.

**Relation to our scheme.** (b), (c) General reference for our FD products (c = 1e-7), for semi-implicit
preconditioning, and for inexact-Newton tolerances. Our chord matrix is frozen at u_n (a simplified, not full, Newton
method), and our residual uses frozen weights, so standard JFNK convergence theory applies only to the frozen problem.

### B12. Weiss & Smith (1995) — VERIFIED
J. M. Weiss, W. A. Smith. *Preconditioning applied to variable and constant density flows.* AIAA Journal **33**(11),
2050–2057 (1995). DOI: 10.2514/3.12946. URL: https://arc.aiaa.org/doi/10.2514/3.12946

**What it does.** Time-derivative preconditioning for all speeds and for variable- and constant-density fluids,
unifying low-Mach preconditioning and artificial compressibility. Coupled with dual time stepping in an explicit
multistage scheme for time-accurate flow on unstructured adaptive meshes. Shown for transonic and low-speed flows and
unsteady incompressible flow.

**Relation to our scheme.** (b) All-speed preconditioning in the "continuous system" sense (like Turkel 1987 in the
existing shortlist). It changes the pseudo-time dynamics; ours is a linear-algebra preconditioner of a
time-accurate implicit step, and does not alter the equations being solved.

---

## C. Stopping criteria for (simplified) Newton inside implicit integrators

### C1. Hairer & Wanner (1996), Section IV.8 — VERIFIED (closest prior art for (c))
E. Hairer, G. Wanner. *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*, 2nd
revised ed. Springer Series in Computational Mathematics **14**, Springer (1996). DOI: 10.1007/978-3-642-05221-7.
(Crossref gives title without subtitle and no series number.) URL: https://doi.org/10.1007/978-3-642-05221-7

> **Caution:** the book was not available; the rule below was checked against the authors' RADAU5 code (radau5.f), not the book text.

**What it does.** Simplified Newton for implicit Runge–Kutta (RADAU5). With increments ΔZ^k and contraction estimate
Θ_k = ‖ΔZ^k‖/‖ΔZ^{k−1}‖ (in RADAU5 the geometric mean of the last two ratios), the iteration stops when
η_k‖ΔZ^k‖ ≤ κ·Tol with η_k = Θ_k/(1 − Θ_k); the norm is scaled by the error tolerance. RADAU5's constant is
FNEWT = max(10·uround/rtol, min(0.03, rtol^{1/2})). If Θ_k ≥ 0.99 the step is rejected and h halved. If the
predicted error after the remaining allowed iterations, η_k‖ΔZ^k‖Θ_k^{k_max−1−k}, still exceeds the tolerance, the
step is rejected early and h reduced by a factor computed from that prediction.

**Relation to our scheme.** (c) This is PART_B's "S-HW" rule; prior art. Differences from our proposed rule:
- HW tests **increments** against the **integration error tolerance**; ours tests the **residual** ‖G‖ against a
  fixed relative reduction (1e-6) and a floor.
- HW detects divergence by Θ ≥ 1 and predicts failure early; ours detects failure only by the floor test
  (floor > 1e-3‖G0‖) or the pass cap.
- HW always responds to failure by step rejection and a smaller h; ours (as proposed) fails the step, and
  rejection/retry with Δt/2 is optional (PART_B).
- Our production "10·floor" clause has no counterpart in HW: HW never accepts an iterate whose estimated error
  exceeds the tolerance.

### C2. Shampine (1980) — VERIFIED
L. F. Shampine. *Implementation of Implicit Formulas for the Solution of ODEs.* SIAM Journal on Scientific and
Statistical Computing **1**(1), 103–118 (1980). DOI: 10.1137/0901005. URL: https://epubs.siam.org/doi/10.1137/0901005

**What it does.** Studies the tasks every implicit-formula code must handle: the choice of basic variable, the test
for convergence of the iteration for the implicit equations (and how to make it reliable), and when to form a new
Jacobian or iteration matrix.

**Relation to our scheme.** (c) Classic analysis of the convergence test and of when to refresh the iteration
matrix (our chord matrix is frozen at u_n for the whole step and never refreshed within it). Ours tests the
residual, not the increment, and our tolerance is not tied to the local error test.

### C3. Dembo, Eisenstat & Steihaug (1982) — VERIFIED
R. S. Dembo, S. C. Eisenstat, T. Steihaug. *Inexact Newton Methods.* SIAM Journal on Numerical Analysis **19**(2),
400–408 (1982). DOI: 10.1137/0719025. URL: https://epubs.siam.org/doi/10.1137/0719025

**What it does.** Defines inexact Newton methods: the Newton equation is solved only to ‖r_k‖/‖F(x_k)‖ ≤ η_k. With
η_k uniformly below one the methods converge locally; the order is characterised by the rate at which η_k → 0.

**Relation to our scheme.** (c) Theory for our inner FGMRES tolerance (τ_in = 1e-3 relative). Our outer iteration is
a chord method on a frozen-weight residual, so the inner tolerance only needs to be small relative to the chord's
own contraction.

### C4. Eisenstat & Walker (1996) — VERIFIED
S. C. Eisenstat, H. F. Walker. *Choosing the Forcing Terms in an Inexact Newton Method.* SIAM Journal on Scientific
Computing **17**(1), 16–32 (1996). DOI: 10.1137/0917003. URL: https://epubs.siam.org/doi/10.1137/0917003

**What it does.** Proposes adaptive forcing terms η_k for ‖F(x_k) + F'(x_k)s_k‖ ≤ η_k‖F(x_k)‖, based on how well the
linear model predicted the last residual reduction, analyses their local convergence, and shows practical gains in
efficiency and robustness.

**Relation to our scheme.** (c) Our τ_in = 1e-3 is a fixed forcing term. Eisenstat–Walker forcing could cut inner
iterations in early passes (where E13 sees 50–100 inner iterations per pass at large y). Not a stop rule for the
outer iteration.

### C5. Brown, Byrne & Hindmarsh (1989) — VERIFIED
P. N. Brown, G. D. Byrne, A. C. Hindmarsh. *VODE: A Variable-Coefficient ODE Solver.* SIAM Journal on Scientific and
Statistical Computing **10**(5), 1038–1051 (1989). DOI: 10.1137/0910062. URL: https://epubs.siam.org/doi/10.1137/0910062

**What it does.** Variable-coefficient Adams–Moulton and BDF in Nordsieck form. Among its improvements: saving and
reusing the Jacobian in the Newton matrix, and relaxing the modified Newton iteration by a scalar factor when the
scalar coefficient in the Newton matrix is out of date.

**Relation to our scheme.** (c) Multistep-code practice for a reused (frozen) iteration matrix, which is our chord
matrix frozen at u_n. VODE's convergence test (as CVODE's, C7) is on increments relative to the error tolerance.

### C6. Brown, Hindmarsh & Petzold (1994) — VERIFIED
P. N. Brown, A. C. Hindmarsh, L. R. Petzold. *Using Krylov Methods in the Solution of Large-Scale
Differential-Algebraic Systems.* SIAM Journal on Scientific Computing **15**(6), 1467–1488 (1994).
DOI: 10.1137/0915088. URL: https://epubs.siam.org/doi/10.1137/0915088

**What it does.** DASPK: DASSL's BDF integration with preconditioned GMRES inside an inexact Newton method instead of
direct linear solves. It outlines the strategies (including the linear-versus-nonlinear tolerance ratio) and
develops preconditioners for a class of DAEs.

**Relation to our scheme.** (c) Closest multistep-code precedent for a Krylov solver inside the implicit-step Newton
iteration, with the linear tolerance tied to the nonlinear one. Ours fixes τ_in = 1e-3 independently of the outer
stop test.

### C7. Hindmarsh et al. (2005), SUNDIALS — VERIFIED
A. C. Hindmarsh, P. N. Brown, K. E. Grant, S. L. Lee, R. Serban, D. E. Shumaker, C. S. Woodward. *SUNDIALS: Suite of
Nonlinear and Differential/Algebraic Equation Solvers.* ACM Transactions on Mathematical Software **31**(3), 363–396
(2005). DOI: 10.1145/1089014.1089020. (Crossref title field is "SUNDIALS" only.)
URL: https://doi.org/10.1145/1089014.1089020; CVODE mathematics documentation (read):
https://sundials.readthedocs.io/en/latest/cvode/Mathematics_link.html

**What it does.** Describes KINSOL, CVODE and IDA: inexact Newton–Krylov solvers, linear multistep integrators, and
modular preconditioning. The current CVODE documentation states its nonlinear test: with correction δ_m, rate
R ← max(0.3R, ‖δ_m‖/‖δ_{m−1}‖) (R reset to 1 when the matrix or preconditioner is updated), stop when
R‖δ_m‖ < 0.1·ε, where ε ties the test to the local error test. At most 3 iterations; divergence when
‖δ_m‖/‖δ_{m−1}‖ > 2. On failure the step size is cut (factor 0.25 by default) and the matrix/preconditioner is
refreshed; after 10 consecutive failures the integration stops. The iterative linear solver tolerance is 0.05 of the
nonlinear one.

**Relation to our scheme.** (c) The production multistep counterpart of HW (C1). Same differences: increments, not
residuals; tolerance from the local error test; failure means a smaller step, never acceptance. Our cap of 10 passes
is far above CVODE's 3: a sign that our chord matrix is weaker than CVODE's Newton matrix, or that our tolerance
(1e-6 relative) is tighter than the error test needs. PART_B's error-estimate rule (S-est) is the CVODE-style
choice.

### C8. Brenan, Campbell & Petzold (1995) — VERIFIED
K. E. Brenan, S. L. Campbell, L. R. Petzold. *Numerical Solution of Initial-Value Problems in
Differential-Algebraic Equations.* SIAM Classics in Applied Mathematics (1995). DOI: 10.1137/1.9781611971224.
URL: https://epubs.siam.org/doi/book/10.1137/1.9781611971224

> **Caution:** OpenAlex gives only the table of contents; the chapter on DASSL was not read.

**What it does.** Theory and numerics of DAEs; chapter 5 documents the algorithms and strategies of DASSL (BDF,
Newton iteration and its convergence test, error and step control).

**Relation to our scheme.** (c) Documentation of DASSL's convergence test and step-failure handling, the multistep
reference PART_L was asked to cite. Same contrast as C7.

### C9. Birken (2015) — VERIFIED
P. Birken. *Termination criteria for inexact fixed-point schemes.* Numerical Linear Algebra with Applications
**22**(4), 702–716 (2015). DOI: 10.1002/nla.1982. URL: https://arxiv.org/abs/1309.7766 (saved)

**What it does.** Nested iterations x = F(S(x)) where the inner solve S is inexact. If the outer iteration converges,
it converges to the exact solution regardless of the inner tolerance, provided a nonstandard relative termination
criterion is used for the inner solves; standard relative and absolute criteria do not have this property. Applied
to Picard iteration and partitioned fluid–structure interaction.

**Relation to our scheme.** (c) Warning relevant to our nested solve (outer chord, inner FGMRES, innermost Jacobi-CG
in each factor): a fixed relative inner tolerance can produce a floor in the outer residual. That may be one source of
the "floor" our stop rule reacts to. Differences: Picard/fixed-point setting, not a time-integrator step.

### C10. Kelley (1995) — VERIFIED
C. T. Kelley. *Iterative Methods for Linear and Nonlinear Equations.* SIAM Frontiers in Applied Mathematics (1995).
DOI: 10.1137/1.9781611970944. URL: https://epubs.siam.org/doi/book/10.1137/1.9781611970944

> **Caution:** OpenAlex returned only front matter. Summary from standard content.

**What it does.** Textbook on Krylov methods and on Newton, chord, Shamanskii, inexact Newton and Newton–GMRES
methods, with residual-based termination ‖F(x)‖ ≤ τ_r‖F(x_0)‖ + τ_a and convergence theory for chord iterations.

**Relation to our scheme.** (c) The textbook form of our test: a relative residual reduction with an absolute
floor. Our "floor" is not an a-priori τ_a but an observed stagnation level, which is the defect PART_B examines.

---

## D. IMEX multistep stability with explicit advection and implicit acoustics

### D1. Ascher, Ruuth & Wetton (1995) — VERIFIED
U. M. Ascher, S. J. Ruuth, B. T. R. Wetton. *Implicit-Explicit Methods for Time-Dependent Partial Differential
Equations.* SIAM Journal on Numerical Analysis **32**(3), 797–823 (1995). DOI: 10.1137/0732037.
URL: https://epubs.siam.org/doi/10.1137/0732037

**What it does.** Systematic analysis of IMEX multistep schemes (first to fourth order) for diffusion implicit and
convection explicit. Linear stability analysis for advection–diffusion; new schemes proposed; weakly damping schemes
such as CN/AB2 are discouraged because they cause extra multigrid iterations and aliasing.

**Relation to our scheme.** (b) Foundational IMEX multistep reference. Their implicit part is dissipative (real
eigenvalues); ours is acoustic (imaginary eigenvalues), and our "explicit" part N(u_{n+1}) is in fact implicit with
rational weights. Their concern about weak damping of high modes matches our |R(iy)| check.

### D2. Frank, Hundsdorfer & Verwer (1997) — VERIFIED
J. Frank, W. Hundsdorfer, J. G. Verwer. *On the stability of implicit-explicit linear multistep methods.* Applied
Numerical Mathematics **25**(2–3), 193–205 (1997). DOI: 10.1016/S0168-9274(97)00059-7.
URL: https://ir.cwi.nl/pub/119/0119D.pdf (saved)

**What it does.** Linear stability of second-order IMEX multistep methods (extrapolated BDF, Crank–Nicolson
leapfrog, a class of Adams methods) on the scalar test equation w' = λw + μw with decoupled eigenvalues: λ explicit,
μ implicit. It derives CFL restrictions for advection discretisations (λ from central or upwind advection).

**Relation to our scheme.** (b) The method of our scalar map (digest A1): ρ over (z_N, z_L) with the two eigenvalues
treated independently. Differences: their implicit eigenvalue is mostly real (stiff diffusion/chemistry); ours is
imaginary (sound) plus real (heat), and the dangerous case is z_N and z_L with opposite imaginary signs, which a
decoupled analysis covers only if both signs are scanned.

### D3. Durran & Blossey (2012) — VERIFIED (closest prior art for the relaxed weights in (b))
D. R. Durran, P. N. Blossey. *Implicit–Explicit Multistep Methods for Fast-Wave–Slow-Wave Problems.* Monthly
Weather Review **140**(4), 1307–1325 (2012). DOI: 10.1175/mwr-d-11-00088.1.
URL: https://journals.ametsoc.org/view/journals/mwre/140/4/mwr-d-11-00088.1.xml (AMS free PDF:
https://journals.ametsoc.org/downloadpdf/journals/mwre/140/4/mwr-d-11-00088.1.pdf; not saved)

**What it does.** IMEX multistep methods for problems with a fast, low-amplitude wave (sound) that need not be
accurate and a slow wave/advection that must be. Trapezoidal-implicit/leapfrog-explicit is compared with Adams and
backward schemes, and two new families (Adams-based, backward-based) with good fast-slow stability are proposed:
optimised either for 3rd-order accuracy of the explicit part or for a good implicit part. Analysis on the oscillation
equation q' = iω_L q + iω_H q (the authors' 2011 slides show the stability maps over ω_LΔt ∈ [−4, 4], ω_HΔt ∈ [0, 4],
i.e. both relative signs) and on linearised stratified compressible flow with a mean flow; nonlinear tests of gravity
waves from a localised source in shear flow.

**Relation to our scheme.** (b) The same design problem as our relaxed weight set: choose free coefficients of a
multistep IMEX family so that ρ ≤ 1 on the two-frequency (Doppler) plane, including opposite signs, while keeping
the accuracy of the slow part. Differences:
- Their schemes are classical IMEX (explicit slow part); our N(u_{n+1}) and Ṅ(u_{n+1}) are implicit with weights
  rational in x, so our stability function and pole obstruction (digest A5) have no counterpart there.
- Ours is 4th order with one repeated real pole; theirs are 2nd–3rd order.
- The relaxed set is found by a numerical global search with a hard barrier; theirs by one-parameter families
  (e.g. c = 3b − 1 for the Adams family, per the slides).

### D4. Rosales, Seibold, Shirokoff & Zhou (2017) — VERIFIED
R. R. Rosales, B. Seibold, D. Shirokoff, D. Zhou. *Unconditional Stability for Multistep ImEx Schemes: Theory.*
SIAM Journal on Numerical Analysis **55**(5), 2336–2360 (2017). DOI: 10.1137/16m1094324.
URL: https://arxiv.org/abs/1609.04130 (saved)

**What it does.** High-order linear ImEx multistep schemes with large regions of *unconditional* stability, for
splittings where both parts are stiff (e.g. variable coefficients split into a simple implicit operator plus a stiff
explicit remainder). It introduces an unconditional stability region and computable quantities (e.g. a numerical
range) that guarantee unconditional stability for a proposed matrix splitting. Coefficients up to 5th order.

**Relation to our scheme.** (b) The theory for "a simplified implicit operator (at-rest L_ac) and a stiff remainder
(the Doppler part in N)": the counter-flow problem is exactly a splitting with a stiff remainder. Differences: their
remainder is explicit; ours is implicit through W_{n+1}(x) and W_d(x). Their numerical-range test could be adapted to
bound ρ for the at-rest/moving split.

### D5. Seibold, Shirokoff & Zhou (2019) — VERIFIED
B. Seibold, D. Shirokoff, D. Zhou. *Unconditional stability for multistep ImEx schemes: Practice.* Journal of
Computational Physics **376**, 295–321 (2019). DOI: 10.1016/j.jcp.2018.09.044. URL: https://arxiv.org/abs/1804.06900 (saved)

**What it does.** Strategies to choose the ImEx splitting and a free time-stepping parameter so that unconditional
stability is reached with the smallest error. Shows limitations of semi-implicit BDF (SBDF) and enables higher-order
unconditionally stable stepping; applied to nonlinear diffusion and incompressible channel flow.

**Relation to our scheme.** (b) A practical recipe for the trade-off we face: relaxed weights (stability on the
Doppler line) cost up to about 2× in error constant (digest A5). Same difference as D4: explicit remainder.

### D6. Weller, Lock & Wood (2013) — VERIFIED
H. Weller, S.-J. Lock, N. Wood. *Runge–Kutta IMEX schemes for the Horizontally Explicit/Vertically Implicit (HEVI)
solution of wave equations.* Journal of Computational Physics **252**, 365–381 (2013). DOI: 10.1016/j.jcp.2013.06.025.
URL: https://doi.org/10.1016/j.jcp.2013.06.025

**What it does.** Most IMEX accuracy/stability studies cover parabolic advection–diffusion. This one applies
Runge–Kutta IMEX schemes to hyperbolic wave equations, semi-implicitly or HEVI, and proposes a new HEVI splitting
(UfPreb) that greatly improves accuracy and stability for gravity waves in stratified flow. Stability limits are found
and schemes tested on compressible Boussinesq vertical slices.

**Relation to our scheme.** (b) The hyperbolic-wave IMEX study; implicit operators with imaginary eigenvalues, as
ours. Differences: Runge–Kutta, and the split is by direction (vertical implicit), not by physics (acoustics at rest).

### D7. Lock, Wood & Weller (2014) — VERIFIED
S.-J. Lock, N. Wood, H. Weller. *Numerical analyses of Runge–Kutta implicit–explicit schemes for horizontally
explicit, vertically implicit solutions of atmospheric models.* Quarterly Journal of the Royal Meteorological Society
**140**(682), 1654–1669 (2014). DOI: 10.1002/qj.2246. URL: https://doi.org/10.1002/qj.2246

**What it does.** Von Neumann analysis of RK IMEX HEVI schemes on two linear systems, including an acoustic system
whose three eigenvalues are tracked across frequency space and attributed to the physical modes. It checks
preservation of the non-divergent mode, spurious reversal of group velocity, and asymmetric damping of the two
acoustic modes.

**Relation to our scheme.** (b) The mode-tracking analysis that PART_C's item C5 (projection onto the companion
matrix's eigenvectors: both acoustic families and the entropy mode) needs. Their "asymmetric damping of the acoustic
pair" is the RK analogue of our with-flow vs against-flow ratios.

### D8. Colavolpe, Voitus & Bénard (2017) — VERIFIED (closest prior art for the counter-flow instability)
C. Colavolpe, F. Voitus, P. Bénard. *RK-IMEX HEVI schemes for fully compressible atmospheric models with advection:
analyses and numerical testing.* Quarterly Journal of the Royal Meteorological Society **143**(704), 1336–1350 (2017).
DOI: 10.1002/qj.3008. URL: https://doi.org/10.1002/qj.3008

**What it does.** Analyses three RK-IMEX HEVI schemes on a linear fully compressible system with gravity, acoustic
waves **and advection**, each in the UFPreF and UFPreB variants. Gravity waves are well represented, but **advection
makes all UFPreB variants unstable**, although they were more stable without advection. The instability is analysed in
1D and a new class of schemes (four Butcher tableaux, no extra cost) is proposed to remove it.

**Relation to our scheme.** (b) The published finding closest to ours: adding advection to an acoustic-implicit IMEX
scheme destroys stability that held at rest, analysed in 1D, cured by re-deriving coefficients at no cost. That is
our counter-flow result and the relaxed-weight cure. Differences: Runge–Kutta (ours multistep with rational weights),
advection explicit (ours implicit in N), HEVI split (ours at-rest acoustics in all directions).

### D9. Skamarock & Klemp (1992) — VERIFIED
W. C. Skamarock, J. B. Klemp. *The Stability of Time-Split Numerical Methods for the Hydrostatic and the Nonhydrostatic
Elastic Equations.* Monthly Weather Review **120**(9), 2109–2127 (1992).
DOI: 10.1175/1520-0493(1992)120<2109:TSOTSN>2.0.CO;2. URL: https://journals.ametsoc.org/view/journals/mwre/120/9/1520-0493_1992_120_2109_tsotsn_2_0_co_2.xml

**What it does.** Stability of time-split schemes for the 2D acoustic–advection system (equivalent to linearised
shallow water). The interaction between propagating and advecting acoustic modes can severely restrict the time step;
filtering removes the restriction. Also analyses semi-implicit schemes (fast modes implicit, slow explicit).

**Relation to our scheme.** (b) Early identification of the advection–acoustic interaction as a stability limit,
with both relative signs. Ours is not time-split (one step, one Δt) but shows the same coupling in z_N vs z_L.

### D10. Bénard (2003) — VERIFIED
P. Bénard. *Stability of Semi-Implicit and Iterative Centered-Implicit Time Discretizations for Various Equation
Systems Used in NWP.* Monthly Weather Review **131**(10), 2479–2491 (2003).
DOI: 10.1175/1520-0493(2003)131<2479:SOSAIC>2.0.CO;2. URL (AMS free PDF):
https://journals.ametsoc.org/downloadpdf/journals/mwre/131/10/1520-0493_2003_131_2479_sosaic_2.0.co_2.pdf (not saved)

**What it does.** Analyses the stability of the classical semi-implicit scheme and of iterative centred-implicit
schemes, in which the centred-implicit nonlinear equation is solved by a fixed-point iteration **preconditioned by a
simple, time-constant linear operator**. A general analytical method for canonical problems (unbounded atmosphere,
spatially continuous) applies to shallow-water and fully compressible Euler systems.

**Relation to our scheme.** (b) The closest analysis of our structure: a fully implicit equation, iterated with a
simplified linear operator (our at-rest L_tot) as the preconditioner. It shows how the number of iterations and the
reference-operator mismatch decide stability, which bears on our capped chord iteration (a capped iteration is a
different scheme than the converged one). Differences: 2nd-order centred-implicit, fixed-point iteration, not
4th-order multistep with chord + FGMRES.

### D11. Simmons, Hoskins & Burridge (1978) — VERIFIED
A. J. Simmons, B. J. Hoskins, D. M. Burridge. *Stability of the Semi-Implicit Method of Time Integration.* Monthly
Weather Review **106**(3), 405–412 (1978). DOI: 10.1175/1520-0493(1978)106<0405:SOTSIM>2.0.CO;2.
URL: https://journals.ametsoc.org/view/journals/mwre/106/3/1520-0493_1978_106_0405_sotsim_2_0_co_2.xml

**What it does.** The semi-implicit scheme linearises the gravity-wave terms about a reference profile. When the
actual temperature deviates from it, the stability criterion is much more stringent than the simple analysis
suggests; instability arises where the actual static stability differs strongly from the reference. Cures: a
different reference profile, or a change of the time averaging of the gravity-wave terms.

**Relation to our scheme.** (b) The classical "reference state mismatch" instability. Our L_ac is linearised at rest
with local h and c² (no thermodynamic mismatch), but the velocity is left out: the moving-gas mismatch is our
counter-flow problem. Their two cures map to ours: change the reference (velocity in L, PART_C) or change the time
weights (relaxed weights).

---

## Candidates considered and not entered
- Huang & Arbogast (2018), *An Implicit Eulerian–Lagrangian WENO3 Scheme for Nonlinear Conservation Laws*, J. Sci.
  Comput. 77(2), 1084–1114, DOI 10.1007/s10915-018-0738-2 (Crossref record checked): no open copy or abstract; its
  weight treatment could not be read.
- Venkatakrishnan (1995), *Convergence to Steady State Solutions of the Euler Equations on Unstructured Grids with
  Limiters*, J. Comput. Phys. 118(1), 120–130, DOI 10.1006/jcph.1995.1084 (Crossref record checked): standard
  reference for limiter-induced convergence stall in steady Newton/implicit solves; not read, so whether it discusses
  limiter freezing was not confirmed.
- Hundsdorfer & Ruuth (2007), *IMEX extensions of linear multistep methods with general monotonicity and boundedness
  properties*, J. Comput. Phys. 225(2), 2016–2042, DOI 10.1016/j.jcp.2007.03.003 (Crossref record checked): SSP/TVD
  IMEX multistep; not read; peripheral to the stability questions here.
- Durran & Blossey 2011 slides (CMMAP, hogback.atmos.colostate.edu/cmmap/research/docs/aug11/bo-df-blossey.pdf):
  used only to describe the stability maps of D3; not a citable paper.

---

## How we differ (draft paragraph; cites only entries verified above)

**Frozen weights (a).** Freezing the nonlinear WENO weights so that the implicit solve sees a weight-free flux is
prior art: Gottlieb, Mullen & Ruuth (2006) freeze them at t_n or at an explicit predictor; Quinpi (Puppo, Semplice &
Visconti 2023, 2024) at a low-order implicit predictor, also for the Euler equations. Treating a nonlinear coefficient
at an explicit (extrapolated) state at high order is the semi-implicit framework of Boscarino, Filbet & Russo (2016)
and, for multistep methods, Albi & Pareschi (2021). Correcting a frozen solve with the true residual is defect
correction (Böhmer, Hemker & Stetter 1984; Koren 1988). What we have not found in print: weights frozen inside a
fully nonlinear implicit residual of a 4th-order multistep step with rational weights and a second-derivative term
Ṅ(u_{n+1}), converged by a chord iteration with FGMRES, and the measurement of the resulting first-order lag and of
its remedies on that step.

**Sound in L (b).** Using a fast-wave semi-implicit operator, reduced by elimination to one scalar elliptic equation,
as the preconditioner of a fully implicit Newton–Krylov step is the physics-based preconditioning of Mousseau,
Knoll & Rider (2000), applied to shallow water by Mousseau, Knoll & Reisner (2002) and to compressible flow by
Reisner et al. (2005) and Park et al. (2009). Our variant differs in: the 4th-order multistep step whose single
repeated factor (1 − γ_E Δt L_tot) gives five solves with one operator; the acoustic operator at rest with local h,
c² and implicit heat in the same factor; and L_tot entering the scheme's weights W(x), not only the preconditioner.
That advection destabilises an acoustic-implicit IMEX scheme which is stable at rest is known for Runge–Kutta HEVI
(Colavolpe, Voitus & Bénard 2017) and for time-split schemes (Skamarock & Klemp 1992); reference-state mismatch is
the classical semi-implicit instability (Simmons, Hoskins & Burridge 1978); iterated centred-implicit schemes with a
constant preconditioning operator were analysed by Bénard (2003). Designing multistep IMEX coefficient families for
stability on the two-frequency plane is the method of Durran & Blossey (2012), with Rosales et al. (2017) giving
theory for stiff remainders. Our relaxed weights apply this design to a scheme whose "slow" part is implicit with
rational weights, where a pole of the amplification factor on the Doppler line is the obstruction.

**Stop rule (c).** Production integrators (RADAU5: Hairer & Wanner 1996; CVODE: Hindmarsh et al. 2005; DASSL/DASPK:
Brenan, Campbell & Petzold 1995, Brown, Hindmarsh & Petzold 1994) stop the Newton iteration on increments, scaled by a
contraction estimate, against a fraction of the local error tolerance, and answer non-convergence by rejecting the
step. Our production rule stops on a residual reduction with an observed-floor clause that can accept iterates no
better than G0; no integrator we read accepts on stagnation. The proposed fix (floor over passes only, accepted only
below 1e-3‖G0‖, else fail) moves toward that practice but keeps a residual test with a fixed, not error-derived,
threshold. A floor in the outer residual can come from fixed inner tolerances in nested solves (Birken 2015).
