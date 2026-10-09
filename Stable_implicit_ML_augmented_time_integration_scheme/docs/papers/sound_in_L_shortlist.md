# Literature shortlist: sound in the implicit linear operator

Compiled 2026-10-06 (literature protocol, read-only research).

**How each citation was checked.** Every bibliographic record was pulled from the Crossref API
(`api.crossref.org/works/<DOI>`), which gives authors, title, journal, volume, issue, pages and year.
Abstracts came from OpenAlex, the publisher page, or the first page of the PDF where we saved one.
A paper marked **VERIFIED** has a Crossref record that matches every field given here. Any other
status is stated in its entry.

**Saved PDFs** (this folder; every one is a legal open copy):

| File | Source |
|---|---|
| `Cordier_Degond_Kumbaro_2012_arXiv1108.2876.pdf` | arXiv preprint |
| `Noelle_etal_2014_arXiv1412.1606.pdf` | arXiv preprint |
| `Boscarino_Russo_Scandurra_2018_arXiv1706.00272.pdf` | arXiv preprint |
| `Boscarino_Qiu_Russo_Xiong_2022_arXiv2106.02506.pdf` | arXiv preprint |
| `Luan_Pudykiewicz_Reynolds_2019_arXiv1805.02144.pdf` | arXiv preprint |
| `Hochbruck_Ostermann_2010_ActaNumerica.pdf` | authors' institute page (KIT) |
| `Dumbser_Casulli_2016_AMC_preprint.pdf` | submitted manuscript, Univ. Trento repository (IRIS) |
| `Turkel_1987_NASA_report.pdf` | NASA CR-178086 / ICASE 86-14, the report version of the JCP paper (NASA NTRS) |
| `Steihaug_Wolfbrandt_1979_MathComp.pdf` | AMS; Math. Comp. articles become free after 5 years |

**Open copies we did not save.** The legal source refused a scripted download, so the URL is given
in the paper's entry:
- Gaudreault & Pudykiewicz 2016 (CC-BY on ScienceDirect).
- Ullrich & Jablonowski 2012 (AMS free access).
- Hochbruck & Ostermann 2011 (KIT repository copy).
- Dimarco, Loubère & Vignal 2017 (HAL copy).

We did not use subscription-only copies.

---

## A. Pressure-based semi-implicit methods (acoustics implicit, a scalar pressure or energy equation)

### A1. Casulli & Greenspan (1984) — VERIFIED
V. Casulli, D. Greenspan. *Pressure method for the numerical solution of transient, compressible fluid flows.*
International Journal for Numerical Methods in Fluids **4**(11), 1001–1012 (1984). DOI: 10.1002/fld.1650041102.
URL: https://onlinelibrary.wiley.com/doi/10.1002/fld.1650041102

**What it does.** It extends the incompressible pressure method to compressible flow. The authors first study the
mass, momentum and energy equations from a characteristic point of view. They then discretise them semi-implicitly
with finite differences, so that stability does not depend on the speed of sound. The method is aimed at subsonic
flow and is demonstrated on a von Kármán vortex street.

**Relation to our scheme.** This is the founding "pressure implicit, advection explicit" idea. We take the same
route in our preconditioner: eliminating velocity reduces each factor to a scalar pressure/energy equation. The
differences are as follows.
- In Casulli & Greenspan the implicit treatment is the time-discretisation itself, first order and semi-implicit.
- In our scheme the acoustic operator appears only inside the linear operator L_tot of a 4th-order multistep step.
- In our scheme the scalar pressure/energy solve is a preconditioner factor inside FGMRES. It is not the update itself.

### A2. Klein (1995) — VERIFIED (title corrected)
R. Klein. *Semi-implicit extension of a Godunov-type scheme based on low Mach number asymptotics I: One-dimensional flow.*
Journal of Computational Physics **121**(2), 213–237 (1995). DOI: 10.1016/S0021-9991(95)90034-9.
URL: https://www.sciencedirect.com/science/article/abs/pii/S0021999195900349

The candidate list called this "multiple pressure variables". That is the method's name (MPV), not the paper's title.

**What it does.** A single-time-scale, multiple-space-scale asymptotic analysis of the low-Mach limit drives the
scheme design. An explicit higher-order shock-capturing scheme is extended with multiple pressure variables, plus
large-scale differencing and averaging. Advection and acoustic wave propagation are discretised explicitly and
upwind. Only one scalar elliptic pressure-correction equation is solved implicitly per step. In the low-Mach limit
the time step is set essentially by the flow velocity.

**Relation to our scheme.** Klein's method splits the pressure by scale and solves one scalar elliptic equation.
Our factor solve is also one scalar elliptic (Helmholtz) equation per factor. The construction differs:
- Klein's comes from asymptotics and a pressure split.
- Ours comes from exact algebraic velocity elimination in (I − γΔt·L_tot), with the velocity frozen at zero.
- We use no multiple-pressure decomposition and no asymptotic-preserving (AP) design target.

### A3. Munz, Roller, Klein & Geratz (2003) — VERIFIED
C.-D. Munz, S. Roller, R. Klein, K. J. Geratz. *The extension of incompressible flow solvers to the weakly compressible regime.*
Computers & Fluids **32**(2), 173–196 (2003). DOI: 10.1016/S0045-7930(02)00010-5.
URL: http://publications.imp.fu-berlin.de/527/

**What it does.** It extends incompressible solvers such as SIMPLE to weakly compressible flow. The extension uses
the single-time-scale, multiple-space-scale asymptotics of the vanishing-Mach limit. Multiple pressure variables
separate three effects: thermodynamics, acoustic propagation, and the balance of forces.

**Relation to our scheme.** This is the pressure-correction lineage. It solves a pressure equation sequentially
inside a SIMPLE-type loop. We instead solve the coupled linear system with FGMRES and use the pressure equation
only as a preconditioner.

### A4. Dumbser & Casulli (2016) — VERIFIED (extra candidate)
M. Dumbser, V. Casulli. *A conservative, weakly nonlinear semi-implicit finite volume scheme for the compressible
Navier–Stokes equations with general equation of state.* Applied Mathematics and Computation **272**, 479–497 (2016).
DOI: 10.1016/j.amc.2015.08.042.
URL (open preprint, saved): https://iris.unitn.it/bitstream/11572/148704/5/Casulli_Submitted2.pdf

**What it does.**
- Staggered-grid semi-implicit finite volume scheme for compressible Euler and Navier–Stokes with a general EOS.
- The discrete equations give a mildly nonlinear pressure system: the nonlinearity is diagonal (from the EOS) and
  the rest is symmetric positive semi-definite.
- The system is solved by a nested Newton method.
- The CFL condition depends on the fluid velocity, not the sound speed. The scheme is conservative and handles shocks.

**Relation to our scheme.** This is the closest structural match on the solver side, for two reasons.
- Our factor reduces to a symmetric positive definite (SPD) pressure/energy Helmholtz equation, which we solve with Jacobi-CG.
- Our outer Newton-chord loop handles the nonlinearity.

The differences:
- Dumbser & Casulli use a staggered grid. Ours is collocated, with 6th-order central differences.
- Their time scheme is low order and semi-implicit. Ours is a 4th-order multistep step with a repeated pole.
- Their nonlinearity sits inside the pressure system. Ours sits in N(u_{n+1}) and Ṅ(u_{n+1}) and is handled by the
  outer Newton-chord loop.

### A5. Cordier, Degond & Kumbaro (2012) — VERIFIED
F. Cordier, P. Degond, A. Kumbaro. *An Asymptotic-Preserving all-speed scheme for the Euler and Navier–Stokes equations.*
Journal of Computational Physics **231**(17), 5685–5704 (2012). DOI: 10.1016/j.jcp.2012.04.025.
URL: https://arxiv.org/abs/1108.2876 (PDF saved)

**What it does.** A semi-implicit, asymptotic-preserving all-speed scheme. The acoustic part is treated implicitly.
The convective and diffusive parts are treated explicitly. Combining the momentum and energy equations gives an
elliptic equation for the pressure. The time step does not depend on the Mach number. The scheme is conservative
and works with a general EOS.

**Relation to our scheme.** The acoustic/convective split is the same idea as ours, and the elliptic equation again
comes from combining momentum and energy. Two contrasts:
- **Diffusion.** Cordier et al. keep diffusion explicit. We put the exact heat-conduction Jacobian (κ ∝ T³) into
  L_tot, so conduction is implicit together with sound.
- **Accuracy.** Their scheme is first order in time and AP-targeted. Ours is a 4th-order multistep method and is not
  designed as AP.

### A6. Noelle, Bispen, Arun, Lukáčová-Medviďová & Munz (2014) — VERIFIED
S. Noelle, G. Bispen, K. R. Arun, M. Lukáčová-Medviďová, C.-D. Munz. *A Weakly Asymptotic Preserving Low Mach
Number Scheme for the Euler Equations of Gas Dynamics.* SIAM Journal on Scientific Computing **36**(6), B989–B1024
(2014). DOI: 10.1137/120895627.
URL: https://arxiv.org/abs/1412.1606 (PDF saved)

The candidate list called this a "low-Mach IMEX". The title says "weakly asymptotic preserving low Mach number
scheme". The arXiv metadata misspells the second author as "Binev"; the PDF and Crossref both give Bispen.

**What it does.** It combines Klein's stiff/non-stiff flux decomposition with the Cordier et al. explicit/implicit
time discretisation. The result is a scalar second-order PDE for the pressure, solved iteratively. A chosen
reference pressure makes the stiff subsystem hyperbolic and the pressure PDE elliptic. The scheme needs
stabilisation at low Mach number. That stabilisation makes its asymptotic consistency non-uniform, so the result
is only "weakly" AP.

**Relation to our scheme.**
- **The reference state.** It is the closest published analogue of how we build L_tot. Their stiff part is
  linearised about a reference pressure. Ours is linearised with velocity set to zero and local h and c² frozen
  each step.
- **A warning we should heed.** Their finding is that stability of the stiff/non-stiff split must be checked
  separately from consistency. This matches our own experience: the choice of frozen state decides stability.

### A7. Dimarco, Loubère & Vignal (2017) — VERIFIED (extra candidate)
G. Dimarco, R. Loubère, M.-H. Vignal. *Study of a New Asymptotic Preserving Scheme for the Euler System in the Low
Mach Number Limit.* SIAM Journal on Scientific Computing **39**(5), A2099–A2128 (2017). DOI: 10.1137/16M1069274.
URL: https://hal.science/hal-01297238 (open copy; scripted download refused)

**What it does.** An all-Mach AP scheme for compressible Euler that stays stable and consistent from compressible
to incompressible regimes. Its stability limit depends only on the flow speed. It offers two space discretisations,
with 1D and 2D tests.

**Relation to our scheme.** It is more AP background. Like the other AP schemes, it is first or second order in time.

### A8. Boscarino, Russo & Scandurra (2018) — VERIFIED
S. Boscarino, G. Russo, L. Scandurra. *All Mach Number Second Order Semi-implicit Scheme for the Euler Equations of
Gas Dynamics.* Journal of Scientific Computing **77**(2), 850–884 (2018). DOI: 10.1007/s10915-018-0731-9.
URL: https://arxiv.org/abs/1706.00272 (PDF saved)

**What it does.** A staggered-grid finite volume AP scheme for isentropic and full Euler. The staggered grid gives a
natural central discretisation in the low-Mach limit. The time discretisation is a semi-implicit IMEX (S-IMEX)
Runge–Kutta scheme. It produces an elliptic equation for the pressure (isentropic case) or for the energy (full
Euler), which is linear, so no nonlinear iteration is needed. The CFL condition depends on the fluid velocity.

**Relation to our scheme.**
- **Same unknown.** For full Euler they also land on an elliptic equation for the energy, just as our velocity
  elimination yields a pressure/energy Helmholtz equation.
- **How the nonlinearity is handled.** They linearise by freezing coefficients at explicit stages. We freeze
  h and c² once per step and converge the full nonlinear step with Newton-chord.
- **Order.** Theirs is 2nd order; ours is 4th.

### A9. Boscarino, Qiu, Russo & Xiong (2022) — VERIFIED (extra candidate; the IMEX-WENO + pressure-solve match)
S. Boscarino, J.-M. Qiu, G. Russo, T. Xiong. *High Order Semi-implicit WENO Schemes for All-Mach Full Euler System of
Gas Dynamics.* SIAM Journal on Scientific Computing **44**(2), B368–B394 (2022). DOI: 10.1137/21M1424433.
URL: https://arxiv.org/abs/2106.02506 (PDF saved)

There is also an isentropic companion paper: J. Comput. Phys. 392, 594–618 (2019), DOI 10.1016/j.jcp.2019.04.057
(Crossref-verified).

**What it does.** A high-order semi-implicit scheme for all-Mach full Euler.
- Material waves are explicit and acoustic waves implicit, using the IMEX-RK framework.
- Space uses finite-difference WENO with characteristic-wise reconstruction, adapted to the semi-implicit stages.
- Type-A IMEX schemes handle ill-prepared data.
- The scheme is proved AP and asymptotically accurate, and the time-discrete scheme is proved divergence-free.

**Relation to our scheme.** This is the nearest published neighbour: WENO explicit part, acoustics implicit, and an
elliptic solve each stage. The differences:
- **Integrator.** Multistage IMEX-RK versus our single-step 4th-order multistep with one repeated pole and a
  derivative term Ṅ.
- **Spatial operator.** Their implicit acoustic operator uses the same family of discretisations as the explicit
  part. Ours is a separate 6th-order central operator, tuned to match WENO5's dispersion.
- **Conduction.** Their scheme has no implicit conduction.

### A10. Toro & Vázquez-Cendón (2012) — VERIFIED
E. F. Toro, M. E. Vázquez-Cendón. *Flux splitting schemes for the Euler equations.* Computers & Fluids **70**, 1–12
(2012). DOI: 10.1016/j.compfluid.2012.08.023.
URL: https://www.sciencedirect.com/science/article/abs/pii/S0045793012003398 (no open copy found)

**What it does.** It gives a general framework for flux splitting. For Euler it introduces a new split into an
"advection system" and a "pressure system". Numerical fluxes are derived for each subsystem and tested on problems
with reference solutions.

**Relation to our scheme.** The split is conceptually the same as our N versus the acoustic part of L_tot.
- **Caveat.** We did not read the full text. We cannot confirm from the abstract exactly which velocity terms the
  T–V pressure system keeps. Our acoustic operator explicitly sets velocity to zero.
- **Usage differs.** T–V use the split explicitly for flux construction, not as an implicit operator.

---

## B. Semi-implicit methods in numerical weather prediction (the original "sound or gravity waves in L")

### B1. Kwizak & Robert (1971) — VERIFIED
M. Kwizak, A. J. Robert. *A semi-implicit scheme for grid point atmospheric models of the primitive equations.*
Monthly Weather Review **99**(1), 32–36 (1971). DOI: 10.1175/1520-0493(1971)099<0032:ASSFGP>2.3.CO;2.
URL: https://journals.ametsoc.org/view/journals/mwre/99/1/1520-0493_1971_099_0032_assfgp_2_3_co_2.xml

**What it does.** It adapts a semi-implicit scheme, tested earlier in a spectral model, to a grid-point
primitive-equation model. Forecasts compare favourably with the explicit model. The semi-implicit model runs about
four times faster, and 5-day forecasts differ by less than 20 m.

**Relation to our scheme.** This is the origin of putting the fast linear wave terms, linearised about a reference
state, into the implicit operator, with elimination to a Helmholtz equation.
- **Reference state.** Robert-type schemes use a constant (horizontally uniform) reference state. Ours freezes the
  local, spatially variable h and c² each step.
- **Use of the Helmholtz equation.** It is our preconditioner, not the update.

### B2. Robert's semi-implicit papers
- **A. J. Robert (1969).** *The integration of a spectral model of the atmosphere by the implicit method.* Proc.
  WMO/IUGG Symposium on Numerical Weather Prediction, Tokyo, 26 Nov–4 Dec 1968, Japan Meteorological Agency,
  pp. VII-19–VII-24.
  - **Status: VERIFIED ONLY THROUGH SECONDARY REFERENCE LISTS.** It is a conference proceedings with no DOI. The
    reference appears in the PCMDI/AMIP documentation (https://pcmdi.llnl.gov/mips/amip/home/Documentation/30ntu_fn.html).
  - This is the spectral-model test that Kwizak & Robert cite.
- **A. Robert, J. Henderson, C. Turnbull (1972).** *An Implicit Time Integration Scheme for Baroclinic Models of the
  Atmosphere.* Monthly Weather Review **100**(5), 329–335. DOI: 10.1175/1520-0493(1972)100<0329:AITISF>2.3.CO;2. VERIFIED.
- **A. Robert (1981).** *A stable numerical integration scheme for the primitive meteorological equations.*
  Atmosphere-Ocean **19**(1), 35–46. DOI: 10.1080/07055900.1981.9649098. VERIFIED. It is the semi-Lagrangian
  semi-implicit follow-on.
- **M. Tanguay, A. Robert (1986).** *Elimination of the Helmholtz Equation Associated with the Semi-Implicit Scheme in a
  Grid Point Model of the Shallow Water Equations.* Monthly Weather Review **114**(11), 2154–2162.
  DOI: 10.1175/1520-0493(1986)114<2154:EOTHEA>2.0.CO;2. VERIFIED (Crossref only; abstract not read).
  - It is relevant because the Helmholtz solve is exactly our cost centre. We have not read how they eliminate it.

### B3. Giraldo, Kelly & Constantinescu (2013) — VERIFIED
F. X. Giraldo, J. F. Kelly, E. M. Constantinescu. *Implicit-Explicit Formulations of a Three-Dimensional Nonhydrostatic
Unified Model of the Atmosphere (NUMA).* SIAM Journal on Scientific Computing **35**(5), B1162–B1194 (2013).
DOI: 10.1137/120876034.
URL: https://epubs.siam.org/doi/10.1137/120876034 (no open copy found)

**What it does.** It derives an IMEX formalism for 3D Euler covering mesoscale (Cartesian) and global (spherical)
nonhydrostatic regimes. The formalism admits both single-stage multistep methods (Adams, BDF) and multistage
additive Runge–Kutta methods, so one set of model machinery serves all of them. It builds 1D (vertical-only) and
fully 3D IMEX variants, introduces a new 2nd-order IMEX-RK method, and compares accuracy and efficiency on buoyant
convection and inertia-gravity waves.

The paper's own terms are "1D IMEX" and "3D IMEX". The "HEVI/HEVE" labels in the candidate list are common
community names for those, not the paper's terms.

**Relation to our scheme.** It is the closest atmospheric analogue of an acoustic-implicit IMEX that covers
multistep methods. Like ours, the linear operator holds the acoustic/gravity terms about a reference state.
The differences:
- We use one repeated pole: every implicit factor is the same (I − γΔt·L_tot), so one preconditioner is reused.
- We add a second-derivative term Ṅ at the new state.
- We include implicit nonlinear heat conduction.

### B4. Ullrich & Jablonowski (2012) — VERIFIED (extra candidate)
P. Ullrich, C. Jablonowski. *Operator-Split Runge–Kutta–Rosenbrock Methods for Nonhydrostatic Atmospheric Models.*
Monthly Weather Review **140**(4), 1257–1284 (2012). DOI: 10.1175/MWR-D-10-05073.1.
URL (AMS free access): https://journals.ametsoc.org/downloadpdf/journals/mwre/140/4/mwr-d-10-05073.1.pdf

**What it does.** It discretises the nonhydrostatic Euler equations with an unstaggered upwind finite-volume
scheme. An A-stable, linearly implicit Rosenbrock method handles the vertical terms. A traditional explicit
Runge–Kutta method handles the horizontal. Interleaving the two gives up to 3rd order in time, and the time step
is limited only by horizontal grid spacing and wave speed.

**Relation to our scheme.** It is linearly implicit on the acoustic stiff part, with an upwind finite-volume
explicit part, much like our WENO5 explicit part. It splits by direction, not by physics. It is Rosenbrock (no
nonlinear iteration), whereas we converge the nonlinear step.

---

## C. Exponential integrators and rational approximations of the exponential

### C1. Hochbruck & Ostermann (2010), Acta Numerica — VERIFIED
M. Hochbruck, A. Ostermann. *Exponential integrators.* Acta Numerica **19**, 209–286 (2010).
DOI: 10.1017/S0962492910000048.
URL: https://na.math.kit.edu/download/papers/acta-final.pdf (PDF saved)

**What it does.** A review of how exponential integrators are built, analysed, implemented and applied. It covers
two stiff classes: parabolic problems, and highly oscillatory problems with imaginary eigenvalues. It covers
exponential Runge–Kutta, Rosenbrock and multistep methods and the evaluation of φ-functions.

**Relation to our scheme.**
- **Our operator.** It is a stiff linear part plus a nonlinear remainder. The acoustic part of L_tot is oscillatory
  (near-imaginary eigenvalues). The heat Jacobian is parabolic. So both classes in this review are present.
- **Our step as a rational exponential integrator.** Our E(x) = (1 − γx)⁵ and the rational weights EW are
  rational stand-ins for e^{x} and the φ-type weights. This review gives the order-condition framework against
  which our "joint order conditions" should be stated.

### C2. Hochbruck & Ostermann (2011), BIT — VERIFIED
M. Hochbruck, A. Ostermann. *Exponential multistep methods of Adams-type.* BIT Numerical Mathematics **51**(4),
889–908 (2011). DOI: 10.1007/s10543-011-0332-6.
URL: https://link.springer.com/article/10.1007/s10543-011-0332-6; open repository copy:
https://publikationen.bibliothek.kit.edu/1000041812 (not saved: the repository page is script-driven)

**What it does.** It builds, implements and analyses exponential multistep methods. These are related to explicit
Adams methods but use the exponential and related matrix functions of a linearisation of the vector field, which
may be rough. It gives error analysis for such linearisations.

**Relation to our scheme.** It is the closest structural relative of our *multistep* form. Our step also weights
past nonlinear values N_n and N_{n−1} with operator-valued coefficients. The differences:
- Our coefficients are bounded rational functions of x with the single repeated pole (1 − γx), not φ-functions.
- Our step is implicit in N(u_{n+1}) and has a Ṅ(u_{n+1}) term. Theirs is explicit (Adams-Bashforth-type).
- Their "possibly rough linearisation" analysis is directly relevant: our frozen h, c² with velocity set to zero
  is exactly a rough linearisation.

### C3. Gaudreault & Pudykiewicz (2016) — VERIFIED
S. Gaudreault, J. A. Pudykiewicz. *An efficient exponential time integration method for the numerical solution of the
shallow water equations on the sphere.* Journal of Computational Physics **322**, 827–848 (2016).
DOI: 10.1016/j.jcp.2016.07.012.
URL (CC-BY open access): https://www.sciencedirect.com/science/article/pii/S0021999116302911

**What it does.** It makes exponential propagation practical for shallow water on the sphere. The Arnoldi process
is replaced by the Incomplete Orthogonalization Method. The initial Krylov size is taken from previous steps,
since the Jacobian changes slowly. On a geodesic icosahedral grid the method matches semi-implicit methods in
efficiency, while staying accurate and mass-conserving.

**Relation to our scheme.**
- **Same linearisation.** They exponentiate the full Jacobian, gravity waves included. We put only the acoustic
  plus heat parts into L_tot.
- **Reusing information across steps.** Their reuse of Krylov information because "the Jacobian does not change
  rapidly" parallels our freezing h, c² per step and reusing the factor preconditioner across Newton-chord iterations.

### C4. Luan, Pudykiewicz & Reynolds (2019) — VERIFIED
V. T. Luan, J. A. Pudykiewicz, D. R. Reynolds. *Further development of efficient and accurate time integration schemes
for meteorological models.* Journal of Computational Physics **376**, 817–837 (2019). DOI: 10.1016/j.jcp.2018.10.018.
URL: https://arxiv.org/abs/1805.02144 (PDF saved)

The candidate list called this "exponential integrators for atmospheric/shallow-water dynamics". The actual
methods are exponential *Rosenbrock* methods.

**What it does.** It tests exponential Rosenbrock methods of order 4 and 5 (exprb42, pexprb43, exprb53) on shallow
water on the sphere. It modifies the phipm/IOM2 algorithm to evaluate the φ_k for multistage methods. At much
longer steps the methods are more accurate than the earlier epi3 method, and the efficiency gain grows with
nonlinearity and with tighter error targets.

**Relation to our scheme.** These are 4th/5th-order methods whose linear part is the full Jacobian, re-evaluated
every step. Our L_tot is a deliberately partial Jacobian (heat exact, acoustic frozen with velocity set to zero),
and our method is multistep, not multistage. Both papers here (C3, C4) show the cost lies in the linear-algebra
kernel: Krylov φ for them, repeated-pole Helmholtz for us.

### C5. Nørsett — restricted Padé (repeated real pole) approximations — VERIFIED (dates corrected)
The candidate list said "Nørsett (1970s), restricted Padé". The verified papers are:
- **S. P. Nørsett (1974).** *One-step methods of Hermite type for numerical integration of stiff systems.* BIT **14**(1),
  63–77. DOI: 10.1007/BF01933119.
- **S. P. Nørsett (1975).** *C-polynomials for rational approximation to the exponential function.* Numerische
  Mathematik **25**(1), 39–56. DOI: 10.1007/BF01419527.
- **S. P. Nørsett, A. Wolfbrandt (1977).** *Attainable order of rational approximations to the exponential function with
  only real poles.* BIT **17**(2), 200–208. DOI: 10.1007/BF01932291.
- **S. P. Nørsett (1978).** *Restricted Padé Approximations to the Exponential Function.* SIAM Journal on Numerical
  Analysis **15**(5), 1008–1029. DOI: 10.1137/0715066. **This is the paper titled "restricted Padé".**

**What it does (1978 abstract).** Standard Padé approximants to exp(−q) have distinct denominator zeros, at most
one of them real. Some stiff solvers instead correspond to approximants whose denominator is a repeated real
linear factor. The paper settles existence, non-uniqueness, the smallest error constant and convergence for that
class. The 1977 paper bounds the order attainable with only real poles. The C-polynomials paper (1975) gives the
construction tool.

**Relation to our scheme.** Our E(x) = (1 − γx)⁵ is exactly a restricted (repeated-real-pole) denominator. These
papers give two things:
- the attainable order and error constant for a given γ and pole multiplicity, to check our 4th-order choice
  against;
- the reason all five implicit factors are the *same* operator (I − γΔt·L_tot), so one preconditioner serves all.

### C6. Moret & Novati (2004) — VERIFIED
I. Moret, P. Novati. *RD-Rational Approximations of the Matrix Exponential.* BIT Numerical Mathematics **44**(3),
595–615 (2004). DOI: 10.1023/B:BITN.0000046805.27551.3b.
URL: https://link.springer.com/article/10.1023/B:BITN.0000046805.27551.3b (no open copy found)

Follow-on, also VERIFIED: I. Moret, *On RD-rational Krylov approximations to the core-functions of exponential
integrators*, Numer. Linear Algebra Appl. **14**(5), 445–457 (2007), DOI 10.1002/nla.532. That paper is the
φ-function case named in the candidate list.

**What it does.** It builds restricted-denominator (RD) rational approximations to the matrix exponential. They
interpolate at points tied to Krylov subspaces of a rational transform (I − γA)^{-1} of the matrix. The paper gives
convergence analyses and experiments on discretised differential operators.

**Relation to our scheme.** RD rational methods need only one shifted operator (I − γA) to solve with. That is the
same economy our repeated pole gives: five solves, all with the same factor. Moret & Novati use that operator to
build a Krylov basis for e^{A}. We use it as a preconditioner for a nonlinear multistep step.

### C7. Steihaug & Wolfbrandt (1979) — VERIFIED (extra candidate)
T. Steihaug, A. Wolfbrandt. *An attempt to avoid exact Jacobian and nonlinear equations in the numerical solution of
stiff differential equations.* Mathematics of Computation **33**(146), 521–534 (1979). DOI: 10.1090/S0025-5718-1979-0521273-8.
URL: https://www.ams.org/journals/mcom/1979-33-146/S0025-5718-1979-0521273-8/ (PDF saved)

**What it does.** It introduces linearly implicit methods (W-methods) that need only an occasional Jacobian while
keeping stability. It designs and tests a stable 2nd-order method with automatic step-size control.

**Relation to our scheme.** W-methods are built to tolerate an approximate Jacobian, which is what L_tot is: the
acoustic part is approximated by freezing velocity at zero and h, c² per step. The difference is that a W-method
builds the approximation into its order conditions and needs no nonlinear iteration. We iterate Newton-chord to
convergence, so order does not depend on how accurate L_tot is; only convergence speed does.

---

## D. Multiderivative (Ṅ) time-stepping for low Mach

### D1. Manikantan & Schütz (2026) — VERIFIED (extra candidate; very recent)
A. T. Manikantan, J. Schütz. *Two-Derivative Schemes for Low-Mach Flows.* Communications in Computational Physics
**40**(4), 1019–1052 (2026). DOI: 10.4208/cicp.OA-2025-0035.
URL: https://www.global-sci.com/cicp/article/view/24542 (no open copy found)

**What it does.** It analyses two-derivative IMEX schemes on isentropic Euler, from weakly compressible (ε ≪ 1) to
fully compressible (ε ≈ 1). Space uses a discontinuous Galerkin spectral element method (DGSEM). With the
Degond–Tang (2011) splitting the schemes are proved AP. Experiments show they are stable and convergent under a
convective CFL condition that does not depend on ε.

**Relation to our scheme.** It is the only verified work found that combines a time-*derivative* term with an
acoustic-implicit IMEX split, much like our Δt²·EW_d·Ṅ(u_{n+1}) term. The differences:
- Theirs is multistage, isentropic and DG. Ours is multistep, full Navier–Stokes with T³ conduction, and finite
  difference (WENO5).
- They prove AP. We do not claim it.

---

## E. Low-Mach accuracy and collocated-grid pressure decoupling

### E1. Guillard & Viozat (1999) — VERIFIED
H. Guillard, C. Viozat. *On the behaviour of upwind schemes in the low Mach number limit.* Computers & Fluids **28**(1),
63–86 (1999). DOI: 10.1016/S0045-7930(98)00017-6.
URL: https://www.sciencedirect.com/science/article/pii/S0045793098000176 (no open copy found)

Sequels: Guillard & Murrone, Comput. Fluids 33(4) 655–675 (2004), DOI 10.1016/j.compfluid.2003.07.001. VERIFIED.

**What it does.**

> **Caution:** we have no abstract for this paper (OpenAlex has none). The summary below follows its standard
> citation in the field; it was not checked against the full text.

- The analysis shows that upwind (Roe-type) schemes give pressure fluctuations of the wrong order, O(M) instead of
  O(M²), in the low-Mach limit. That is why accuracy is lost.
- Low-Mach (Turkel-type) preconditioning of the numerical dissipation restores the correct scaling.

**Relation to our scheme.** Our explicit N uses WENO5, which is upwind-biased. Making sound implicit removes the
acoustic *time-step* limit. It does not by itself fix the low-Mach *accuracy* problem of upwind dissipation in N.
This should be stated as a limitation, or tested, whenever we claim low-Mach regimes.

### E2. Turkel (1987) — VERIFIED (preconditioning reference for item 13)
E. Turkel. *Preconditioned methods for solving the incompressible and low speed compressible equations.* Journal of
Computational Physics **72**(2), 277–298 (1987). DOI: 10.1016/0021-9991(87)90084-2.
URL (NASA report version, saved): https://ntrs.nasa.gov/api/citations/19860016597/downloads/19860016597.pdf

**What it does.** It introduces local preconditioning of the time-derivative for incompressible and low-speed
compressible equations, so that wave speeds are comparable and pseudo-time convergence improves.

> **Caution:** the summary above comes from the title and the report cover; the body was not read.

**Relation to our scheme.** Turkel preconditions the *continuous system*, for steady-state or pseudo-time
convergence. Ours is a *linear-algebra* preconditioner (factor solves) inside a time-accurate implicit step. It is
useful for contrasting the two meanings of "low-Mach preconditioning".

### E3. Rhie & Chow (1983) — VERIFIED
C. M. Rhie, W. L. Chow. *Numerical study of the turbulent flow past an airfoil with trailing edge separation.* AIAA
Journal **21**(11), 1525–1532 (1983). DOI: 10.2514/3.8284.
URL: https://arc.aiaa.org/doi/10.2514/3.8284 (no open copy found)

**What it does.** A finite volume method for 2D incompressible, steady Navier–Stokes in general curvilinear
coordinates on a collocated grid, applied to turbulent airfoil flow with and without trailing-edge separation.

> **Caution:** the abstract does not mention the momentum-interpolation technique. That technique, which
> suppresses checkerboard pressure on collocated grids, is the paper's standard attribution in the field; it was
> not checked against the full text.

**Relation to our scheme.** In each factor solve, eliminating velocity on our collocated grid composes two
first-derivative central operators, D·(1/ρ)D. That gives a wide-stencil Laplacian whose null space includes the
odd–even (checkerboard) mode, which is the decoupling that Rhie–Chow interpolation was built to cure.
- **In our scheme** the elimination lives only in the *preconditioner*. So decoupling should hurt preconditioner
  quality (more FGMRES iterations), not the converged solution.
- **To be confirmed:** this is our inference and needs testing (FGMRES iteration counts against grid
  oscillation content).

---

## How we differ (draft paragraph; it cites only entries verified above)

Implicit treatment of sound in a compressible solver has two main lineages. The first is the pressure-based
semi-implicit lineage, from Casulli & Greenspan (1984) through Klein (1995), Munz et al. (2003), Cordier, Degond &
Kumbaro (2012), Noelle et al. (2014), Dumbser & Casulli (2016) and Boscarino and co-authors (2018, 2022). The second
is the semi-implicit lineage of numerical weather prediction, from Kwizak & Robert (1971) to Giraldo, Kelly &
Constantinescu (2013). In both, the acoustic (or gravity-wave) terms are implicit and the advection explicit, and
eliminating velocity leaves a scalar elliptic equation for pressure or energy that is solved at every step or
stage. In that literature the scalar equation *is* the update. The time integrators are first order, second order,
or IMEX Runge–Kutta (high order in the case of the WENO scheme of Boscarino et al., 2022). Diffusion is explicit
(Cordier et al., 2012). The linearisation uses a constant or reference state (Robert-type schemes; Noelle et al.,
2014).

Our scheme differs on four counts.
1. **The implicit operator.** L_tot couples the linearised acoustic operator with the *exact* Jacobian of the
   κ ∝ T³ heat flux, so sound and nonlinear conduction are implicit together. The acoustic part sets velocity to
   zero but freezes the *local*, spatially variable h and c² each step, rather than a global reference state. It is
   discretised by a 6th-order central operator whose dispersion matches the WENO5 explicit part.
2. **The time integrator.** It is a 4th-order linear multistep step. Its denominator E(x) = (1 − γx)⁵ is a
   restricted-Padé, repeated-real-pole form (Nørsett 1974, 1975, 1978; Nørsett & Wolfbrandt 1977). It has bounded
   rational weights on past nonlinear terms, structurally close to exponential Adams methods (Hochbruck &
   Ostermann 2011) but with no φ-functions. It also has a second-derivative term Ṅ evaluated at the new state;
   the nearest published analogue is the multistage, isentropic two-derivative IMEX work of Manikantan & Schütz
   (2026).
3. **The nonlinear solve.** N(u_{n+1}) and Ṅ(u_{n+1}) are *implicit*. The step is converged by a Newton-chord
   iteration with FGMRES. It is not linearly implicit as in Rosenbrock and W-methods (Steihaug & Wolfbrandt 1979;
   Ullrich & Jablonowski 2012) or semi-implicit pressure schemes. As a result the accuracy of L_tot affects
   convergence speed, not order.
4. **The scalar solve.** The pressure/energy Helmholtz equation appears only as a *preconditioner*: five solves,
   all with the same factor (I − γΔt·L_tot), each reduced by velocity elimination to an SPD equation solved by
   Jacobi-CG. The single repeated pole is what makes one operator serve all five. It is the economy that
   motivates restricted-denominator rational methods (Moret & Novati 2004), here used to precondition rather than
   to build a Krylov basis for the exponential.

**Limitations to state plainly.**
- The scheme is not designed to be asymptotic-preserving (AP).
- The upwind-biased explicit part may keep the low-Mach accuracy defect that Guillard & Viozat (1999) identified.
- The collocated velocity elimination is open to odd–even decoupling (cf. Rhie & Chow 1983) inside the preconditioner.
