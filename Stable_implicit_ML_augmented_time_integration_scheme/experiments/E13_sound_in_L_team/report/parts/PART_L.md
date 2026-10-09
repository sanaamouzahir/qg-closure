# PART_L: literature shortlist for the E13 methods

Full shortlist: `docs/papers/E13_shortlist.md` (repo root `Stable_implicit_ML_augmented_time_integration_scheme`).
It follows the protocol of `docs/papers/sound_in_L_shortlist.md` and repeats none of its entries.

## The task
1. **Task name.** Literature shortlist for the methods E13 tests.
2. **Plain English.** Find the published work closest to each of our methods, check every citation, and say exactly
   how our methods differ.
3. **Goal.** No novelty claim in E13 without a checked "closest prior art".
4. **Method.** DOIs found with OpenAlex and web search; every record checked against the Crossref API
   (`code/L/crossref_check.py`, raw records in `results/L/crossref.json`); abstracts from OpenAlex or the PDF's first
   page; only legal open copies saved (arXiv, CWI repository, author page). No compute.
5. **Population.** 44 DOIs checked against Crossref; 0 lookup failures. 41 entered, 3 checked but
   not entered. All 41 entered records are VERIFIED (every field given matches Crossref). 10 PDFs saved.
6. **Verdict.** Each of our three methods has close prior art. None of the prior art combines it with our step
   (4th-order multistep, rational weights, implicit N and Ṅ, chord + FGMRES). Details per topic below.

## Papers per topic, with the one-line "how we differ"

**A. Frozen / lagged nonlinear weights in implicit steps; defect correction**
- Gottlieb, Mullen & Ruuth 2006 (VERIFIED). Flux-implicit WENO, weights frozen at t_n or at an explicit predictor.
  *We differ:* 4th-order multistep with rational weights and Ṅ, chord + FGMRES on the Euler equations.
- Puppo, Semplice & Visconti 2023, 2024 (VERIFIED). Low-order implicit predictor freezes CWENO weights (scalar, then
  Euler). *We differ:* frozen at u_n (or u^P), multistep, fully nonlinear implicit residual, no time limiter.
- Boscarino, Filbet & Russo 2016; Albi & Pareschi 2021 (VERIFIED). High-order semi-implicit methods with the
  nonlinear coefficient at an extrapolated explicit state. *We differ:* their implicit argument is linear; ours is the
  full convective N(u_{n+1}). Prior art for the extrapolated-weights remedy.
- Koren 1988; Böhmer, Hemker & Stetter 1984 (VERIFIED). Defect correction. *We differ:* time-accurate 4th-order step;
  the "cheap operator" is the frozen-weight residual. Prior art for the true-residual and re-capture remedies.
- Knoll, Chacón, Margolin & Mousseau 2003 (VERIFIED; abstract unavailable). Lagged coefficients cost order.
  *We differ:* we measure that lag on our step and test cures that keep the frozen solver.

**B. Preconditioners for implicit advection and for acoustic-implicit Newton–Krylov**
- Beam & Warming 1978; Briley & McDonald 1977; Pulliam & Chaussee 1981 (VERIFIED). Approximate factorisation / ADI /
  diagonal form. *We differ:* factorisation only as a preconditioner inside FGMRES, split by physics not direction.
- Yoon & Jameson 1988 (LU-SGS); Wright, Candler & Bose 1998 (line relaxation); Persson & Peraire 2008 (block ILU,
  ordering) (VERIFIED). *We differ:* sweeps would act on advection only; acoustics keep the exact at-rest elimination.
- Mousseau, Knoll & Rider 2000; Mousseau, Knoll & Reisner 2002; Reisner et al. 2005; Park et al. 2009; Knoll & Keyes
  2004 (VERIFIED). Physics-based (semi-implicit) preconditioning of JFNK. *We differ:* 4th-order multistep, one
  repeated factor solved five times, acoustics at rest + implicit heat in the factor, L_tot also in the weights W(x).
- Weiss & Smith 1995 (VERIFIED). All-speed time-derivative preconditioning. *We differ:* linear-algebra
  preconditioner of a time-accurate step; equations unchanged.

**C. Stopping criteria for Newton in implicit integrators**
- Hairer & Wanner 1996 IV.8 (VERIFIED; rule checked in RADAU5 code); Hindmarsh et al. 2005 SUNDIALS/CVODE (VERIFIED;
  CVODE docs read); Brenan, Campbell & Petzold 1995; Brown, Byrne & Hindmarsh 1989; Brown, Hindmarsh & Petzold 1994;
  Shampine 1980 (VERIFIED). Increment test with contraction estimate against a fraction of the local error tolerance;
  failure means step rejection. *We differ:* our rule tests the residual against a fixed 1e-6 reduction and an
  observed floor; the production 10·floor clause accepts iterates no integrator would.
- Dembo, Eisenstat & Steihaug 1982; Eisenstat & Walker 1996; Kelley 1995 (VERIFIED). Inexact Newton forcing terms,
  residual-based termination. *We differ:* fixed τ_in = 1e-3; outer iteration is chord on a frozen-weight residual.
- Birken 2015 (VERIFIED). Fixed relative inner tolerances in nested iterations can floor the outer iteration.
  *Relevance:* a possible source of our residual floor (chord → FGMRES → Jacobi-CG).

**D. IMEX multistep stability, explicit advection with implicit acoustics**
- Ascher, Ruuth & Wetton 1995; Frank, Hundsdorfer & Verwer 1997 (VERIFIED). IMEX multistep linear stability with
  decoupled eigenvalues. *We differ:* our implicit eigenvalue is imaginary (sound), and our "slow" part is implicit
  with rational weights.
- Durran & Blossey 2012 (VERIFIED). Coefficient families for fast-wave/slow-wave stability on the two-frequency plane.
  *We differ:* same design goal as the relaxed weights, but explicit slow part, 2nd–3rd order, no pole obstruction.
- Rosales et al. 2017; Seibold et al. 2019 (VERIFIED). Unconditional stability for splittings with a stiff explicit
  remainder. *We differ:* our remainder (Doppler part) is implicit.
- Weller, Lock & Wood 2013; Lock, Wood & Weller 2014; Colavolpe, Voitus & Bénard 2017 (VERIFIED). RK-IMEX for wave
  equations; Colavolpe et al. find that advection makes acoustic-implicit HEVI schemes unstable and fix it by new
  coefficients. *We differ:* multistep, implicit N, at-rest acoustics in all directions.
- Skamarock & Klemp 1992; Bénard 2003; Simmons, Hoskins & Burridge 1978 (VERIFIED). Advection–acoustic interaction;
  iterated centred-implicit schemes with a constant preconditioning operator; reference-state mismatch instability.
  *We differ:* 4th-order multistep with chord + FGMRES; mismatch is the velocity, not the thermodynamic profile.

## Strongest closest prior art per method
- **(a) Frozen-at-u_n weights:** Gottlieb, Mullen & Ruuth 2006 (predictor-free variant = ours); for remedies,
  Albi & Pareschi 2021 (extrapolated explicit argument in multistep), Koren 1988 (defect correction).
- **(b) At-rest acoustics in L with elimination preconditioner:** Mousseau, Knoll & Reisner 2002 (semi-implicit
  elimination as JFNK preconditioner); compressible: Park et al. 2009. Counter-flow instability: Colavolpe, Voitus &
  Bénard 2017. Relaxed weights: Durran & Blossey 2012.
- **(c) Proposed stop rule:** Hairer & Wanner 1996 IV.8 (RADAU5) and CVODE (Hindmarsh et al. 2005).

## What works
- Every entered record verified against Crossref (41/41). Ten legal PDFs saved.
- Each E13 method has a named closest prior art and an explicit list of differences.

## What did not
- Abstracts unavailable for 8 Elsevier/book entries (Knoll et al. 2003, Briley & McDonald, Pulliam & Chaussee,
  Mousseau et al. 2000, Knoll & Keyes, Park et al. 2009, Kelley, Brenan et al.); their summaries carry a Caution line.
- AMS, HAL, MIT DSpace and ScienceDirect refused scripted downloads; URLs given instead.
- First Crossref batch lost to a cp1252 write crash (incident logged; fixed, re-run).

## Rulings needed
- None from PART_L. For the paper: the novelty claim for (a) should be limited to "frozen weights inside a 4th-order
  multistep implicit residual with Ṅ and chord/FGMRES, with measured lag and remedies"; the frozen-weight idea itself
  is Gottlieb et al. 2006.

## Unreconciled
- None. Note: Gottlieb et al.'s own 3rd-order table shows erratic observed orders (6.07 to 2.08), so it does not
  establish that predictor-frozen weights keep full order; do not cite it for that.
