# Brief: stream T2 + T3 (1D marches; what binds next). Read COMMON_RULES.md first.

## Dependencies
- The shared library code/e28_precond.py is built by the T1 stream (states, linear-weight f, chord, H / F1 / F2 / F3,
  controls, GCRO(10)). Wait for "T1 LIB READY" in experiments/E28_acoustic_factor_F123/LOG.md before marching with it
  (poll the LOG between preparatory tasks; never block on a foreground sleep). Import it read-only; if you need an API
  change, ask by writing a "[T2 -> T1 request]" line in the LOG and work around it meanwhile.
- While waiting, build everything that does not need it (below: references, RK3, corrected split, driver, tables).

## Read first
- experiments/E18_candidate_A_acoustic_factor/code/march_a.py, stepA.py, tables_a.py; report sections 2, 2b.
- experiments/E27_order4_recovery/code/e27_step1d.py (READ-ONLY): linear recon + the E25 guard (E1Guard1D) in 1D.
- The corrected split: find its definition and any 1D implementation (experiments/E23_fair_split_curves,
  experiments/E26_linear_weights_fair/spec, E11 ALL_RUNS_TABLE rows 226-230: "corrected split (kappa per SDIRK2
  stage, CG 1e-10)"). READ-ONLY; port to 1D in code/ if no 1D version exists, on the SAME linear-weight f.
- experiments/U1_weno_stable_tangent_upstream (the stable-tangent slope, for T3).

## T2: 1D marches
- States: the T1 states (wave at rest heat 0/30/1000, heated spot, flowing wave Mach 0.3/0.7 heat 0/30, heated moving
  spot). 30 steps each (state the start time / start procedure; as E18: same start for every arm).
- Scheme: the adopted step mirrored in 1D with linear weights, guarded E1 (E1 accepts only if ||G_k|| <= 1e-3 ||G0||,
  ruled fail-safe), caps 10/100, GCRO(10), with the preconditioner = H (parent), F1, F2, F3(k=2) (and k=1,3 where
  cheap), plus controls: pure adiabatic (w = 0), pure isothermal (w = 1), reversed order.
- Ladder: acoustic CFL (c+|u|) in {0.25, 0.5, 1, 2, 4, 8, 16, 32}; state each as M x dt_RK3 and absolute.
- Comparators on the same f: RK3 (at its own stable dt and at the ladder dts where stable) and the corrected split.
- Reference: RK3 at dt_RK3/4 (or finer; check self-convergence) to the same end time.
- Outputs: per cell error at the end (and at checkpoints), f-calls, wall, inner iterations per pass, passes per step,
  stop clauses. Deliverable: cost-at-target-error table (one row per target error, e.g. 1e-2, 1e-3, 1e-4, 1e-5:
  cheapest f-calls and wall among the stable cells of each scheme, our arms vs RK3 vs corrected split), and the
  largest guarded step per (state, arm). Results results/T2/, report/T2.md.

## T3: what binds next
- Classify every early stop or failed step: inner cap / guard / floor / non-finite (and pass cap). Per state and arm,
  the first failing CFL and its mechanism with numbers (G/G0 history, inner its, e_est).
- Slope floor vs stable-tangent slope: at the failing cells, compare the FD-slope residual floor with the
  stable-tangent slope (U1) floor; one change (the slope), stated.
- Sod no-harm check: Sod shock tube, the arms above, show F1/F2/F3 do no harm vs H (error, cost, stops).
- Deliverable: the next limiter named per state (report/T3.md).
Rerunnability: one command reruns T2/T3 with E28_WEIGHTS=<E27 json>; write it in report/T2.md.
