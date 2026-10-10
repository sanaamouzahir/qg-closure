# E27 LOG — recover order 4 on the heat-dominated cases (Sanaa's "E21")

Append-only. Times EDT, laptop clock.

- 2026-10-09 ~16:10 brief received. Folder E27 (E21 already used by experiments/E21_e16_item2_off). Spec saved verbatim to
  spec/E27_spec.md with a folder note on top.
- Read: E8 weights (e8_weights.py, e6_weights.py + json, e8_gate.py, e7b_joint_weights.json), E18 stepA.py (1D adopted
  heat-only step mirror, E1 rule), E13 stepE.py / euler1dh.py / problems.py, E26 e26_gpu.py + e26_guard.py, E10 e10_reuse.py
  (StepR), E8 e8_step.py.
- A1 (code/a1_exact_weights.py, results/A1/a1_exact_weights.json): sympy derivation of the exact weights from the cubic
  Hermite interpolant (nodes s = -1, 0, 1 + slope at 1). PASS: x -> 0 values 29/48, 5/12, -1/48, -1/8 exactly; the four
  joint moment conditions, multiplied by E = (1 - gamma x)^5, vanish IDENTICALLY (symbolic, gamma free) for the exact
  weights; agreement with E6's psi-combination formulas 0.0 relative; Hermite remainder weight at x = 0 = 7/1440 (so the
  e_est constant is the Hermite one, unchanged by any weight change that keeps the interpolant). Running numerators match
  E x exact through x^1 individually (first mismatch at x^2 for each; joint orders [5,3,3,2] as on record); running P
  matches E e^x through x^5. Table of rational vs exact on the stiff axis: P/E = 0.112 at x = -34 vs e^x = 1.7e-15;
  0.0111 vs 0 at -600 (P/E ~ -6.9/x); W_n, W_{n-1} rational 3x the exact at x <= -34; W_{n+1}, W_d within 1-12 %.
- A2 code: code/e27_step1d.py (Step27 = E18 StepA + linear reconstruction weights + E25 guard 1e-3 + switchable weights),
  code/a2_ladder.py (driver), code/a2_scalar.py (scalar Prothero-Robinson model).
  Problems: entropy wave with conduction = E13 'spot' (rho = 1 + 0.2 exp(-(d/0.05)^2), u = 0.3, p = 0.6), heated pulse =
  E13 'pulse'; N = 128, dx = 1/128; kap0 chosen so |x|_max = 600 falls at acoustic CFL 0.5 (ewave kap0 2.351, pulse 0.707;
  heat ratio h_ac/h_heat = 478; h_RK3 = 1.13e-5 / 1.20e-5). Ladder |x|_max = 2, 8, 34, 150, 600 = 0.89, 3.5, 15, 66,
  265 x h_RK3 (acoustic CFL 0.002 ... 0.5).
- Implementation check: dense-matrix rational weights reproduce the production Horner step to 1.5e-13 (3 steps).
- INCIDENT (own code, caught before any number was used): the halving pair used 40 steps at dt/2 from u(dt/2), ending at
  20.5 dt instead of 21 dt -> order_pair values of -10..-18. Fixed (2n+1 steps); outputs moved to
  results/A2/superseded_halfstep_bug/. Same fix in the scalar model (assert on the end time added).
- DEVIATION (declared): the spec's reference (SSP-RK3 at h_RK3/4) had errors 1.9e-10 / 1.2e-9 at |x| = 2, i.e. at the
  level of the scheme errors (1e-9 .. 4e-10). Reference upgraded to classical RK4 at h_RK3/32 (self-error vs h_RK3/16
  <= 3e-14); the RK3 h/4 error is still computed and reported per cell. RK3-reference outputs moved to
  results/A2/superseded_rk3ref/.
- Scalar Prothero-Robinson model (lamL = -1e4, lamN = 0 and 0.3i, solution cos(omega t), omega = 1 and 10): running
  weights error 1e-8 .. 6e-4 (omega 1) with pair orders 3.1, 2.0, 0.6, 0.1, 0.02 at |x| = 2..600 (fixed-T orders 2.3, 1.0,
  0.2, 0.03): the classic stiff order collapse, error flat ~5e-4 independent of dt for |x| >= 34. Exact weights: errors
  1e-16 .. 2e-12 (omega 1), 6e-14 .. 6e-8 (omega 10), 4-8 decades below the running weights; pair order 3.8 at |x| = 2
  falling to 2.0 at |x| >= 150 (omega 10). The order-2 tail is the exact integrator's own PR behaviour: local error
  ~ dt^5 N^(4) / |x|^3 = dt^4 / x^2 (uniformly O(dt^4) and smaller), so at fixed lamL the slope in dt is 2 but the error
  constant falls as 1/x^2. Consequence for the read-out: in the stiff range the ORDER criterion alone cannot separate the
  two weight sets on a PR problem; the error level does (4-8 decades). Recorded as a reading rule for A3.
- Krylov code for A4: code/e27_krylov.py (phi-combination by Arnoldi on the augmented matrix [[X, W], [0, J]], scaled
  inner product, Expokit time stepping, Saad error estimate, tol 1e-10, m <= 60). test_krylov.py vs dense: PASS in the
  UNMULTIPLIED form (worst 9e-11 at |x| = 2..600, both cases). In the E-multiplied form it FAILS at large |x| (5e-2 at
  600): E(X) amplifies the 1e-10 Krylov error by |E| ~ (1 + gamma|x|)^5 = 1e11. The same amplification hits the dense
  E-multiplied exact runs (expm absolute error x |E|). Decision: the exact arms run the UNMULTIPLIED form with the right
  preconditioner M_u^-1 = M^-1 E(X) (so A_u M_u^-1 = E^-1 (A M^-1) E, similar to production); an arm 'rational_u'
  (running weights, unmultiplied form) isolates the form change from the weight change. The first E-multiplied exact
  runs were stopped (no cell recorded).
- Tight-solve diagnostic: 1e-10 |G0| unreachable in 1D (FD slope floors |G| at ~1.5e-7 |G0|; probe at |x| = 8: 15 passes x
  300 inner, wall limit). Tight redefined as: accept at 1e-10, or within 2x the registered floor when floor <= 1e-5 |G0|.
- Probe |x| = 8 one step: rational_u and exact_u both converge in 2 passes, 1 inner iteration each (E1 clause);
  production form needs 2-3 passes with more inner iterations.
- ~17:00 Performance: exact-weight dense matrix functions now use the block identity phi_k([[0,0],[C,D]]) =
  [[I/k!, 0],[phi_{k+1}(D) C, phi_k(D)]] (L acts on the energy row only): 12x faster, max difference 2e-14 vs the full
  augmented expm. exact_u jobs restarted (cells resume from json).
- A4 deployed (deploy_e27.sh: DEPLOY OK 9 files; ORCD test_chain_rules TEST PASS; e26_gpu.py sha equal laptop/ORCD
  9b3b9a5c...). Chain e27_A4 job 25433033 (nice 100), pending on the per-user GPU limit (e26_T and e25_R running).
  Entries: SMOKE|KRY (Krylov identity / tolerance / rational checks on the real 128^3 operator), SMOKE|STEP x20 kex,
  ratu; then A4 cells rat / kex / ratu at 20x and 10x. The first sbatch call printed no id and created no job
  (squeue-verified); resubmitted once (JOBS file annotated).
- E26 order diagnostic (read-only, ORCD entries, rational weights, adopted solver, Taylor-Green 128^3): error at 400 h
  = 1.58e-10 (2x), 3.66e-10 (5x), 2.75e-9 (10x), 1.48e-8 (20x) -> slopes 0.92, 2.91, 2.43 (= E17). eps x10 identical to
  4 digits (FD epsilon is not the floor). The tight 1e-10 arm FAILS at its first step at every M (pass cap; 1e-10 below
  the FD floor, as in my 1D probe). Observation: at 10x / 20x the FIRST scheme step after the RK3 start carries 1/3 of
  the final error (10x: 1.3e-11 after the start, 9.2e-10 after step 1, 2.75e-9 at 400 h).
- Part B prep (b_design.py): Route 1 (E = (1 - gamma x)^5, P fixed by the order condition P = T4(E e^x)) cannot reach
  1e-3: min over gamma of sup|P/E - e^x| on [-2000, 0] = 1.9e-2 (gamma = 0.355); running gamma 0.278 gives 0.128. With
  the LP-optimal numerators the joint sup error is 0.153 (gamma 0.278) / 0.198 (0.355). Running set: P 0.128, W1 0.144,
  Wn 0.78, Wm 0.18, Wd 0.094 (relative, floor 1e-3).
- 1D READ-OUT (A3, first full pass; report/A3_tables.md): exact phi-weights give the SAME errors as the running weights
  at every rung (tight solve: ewave 1.60e-11 vs 1.74e-11 at |x| = 2, 1.94e-9 vs 1.77e-9 at 8; adopted solver: hpulse
  3.46e-10 vs 3.67e-10 (2), 1.43e-8 vs 1.31e-8 (8), 4.62e-7 vs 3.83e-7 (34), 7.71e-6 vs 6.53e-6 (150); ewave 1.30e-7 vs
  1.03e-7 (34), 4.04e-6 vs 4.65e-6 (150)). Pair orders exact / rational: hpulse 3.60/3.65, 3.25/3.25, 2.31/2.36, 1.54/1.58;
  ewave (tight at 2, 8) 2.14/2.23, 3.49/3.45, (adopted) 2.46/2.34, 2.60/2.83. The form change alone (rational_u) moves
  nothing (<= 15 %). => in 1D the weights are NOT the limiting error; both arms lose order the same way.
  Side finding: with the adopted solver the 1D ewave error at |x| = 2 is 60x the time error (1.05e-9 vs 1.7e-11): the
  S0 1e-6 |G0| clause accepts a solve error far above the truncation error when G0 (predictor residual) is large.
- Attribution diagnostic launched (labelled, one change): constant conductivity kappa = kap0 Tmax^3 (heat linear in T;
  T(u) unchanged), tight solve, running vs exact weights, ewave + hpulse, |x| = 2, 8, 34, 150.
- ~17:05 COORDINATOR MESSAGE (Sanaa rulings 2026-10-09, for Part C only; Parts A/B unchanged), recorded verbatim in
  substance: (1) hot bump 64^3 now = start from u^0 = u_n, item 2 off, E1 + guard |G_k| <= 1e-3 |G0| (E25: converged
  50-1000 dt_cond, failed 3000) -> Part C gets a hot-bump cell set 50/100/200/500/1000/3000 dt_cond, 30 steps, new weights
  beside current weights, same configuration. (2) ruled floor fail-safe tolerance band (E25 e25_guard.py option, laptop):
  floor in (1e-3, 2e-3]|G0| -> one rescue pass with tau_in/10, accept if |G| <= 1e-3|G0| after it or E1+guard accepts,
  else fail; use it in Part C with the new weights, and run experiments/E25_e1_guard/spec/BAND_VALIDATION_TODO.md
  (strong heater 1000 h x4 replicas, 64^3 blast 2 h, spot regression cells) alongside Part C. Note: strong heater's
  reproducible largest step under current weights = 450 h_RK3 (1000 h converged in 1 of 4 replicas, GPU
  non-determinism). Applies only if Part C is reached (outcome-dependent).
- ~17:30 1D diagnostics (tight solve, running vs exact weights):
  * Krylov code path in the 1D step (krylov_u) = dense exact_u to 4 digits (hpulse 1.429e-8 at |x| 8, 4.625e-7 vs 4.623e-7
    at 34): the A4 Krylov arm is the exact-weight scheme.
  * constant kappa (kappa(T) nonlinearity removed): pair orders 3.85/3.55/3.07 (ewave), 4.00/3.66/2.97 (hpulse) at |x| =
    2/8/34 vs 2.1-2.2/3.5/2.6-2.7 and 3.6/3.25/2.35 with kappa = kap0 T^3: partial recovery; exact = running again.
  * LINEAR heat (constant kappa and T = E/(rho0 c_v) in the heat term: L exact, N = flow only): orders 3.9/3.7/3.0 at
    |x| 2/8/34 for BOTH weight sets (ewave 7.8e-13/1.5e-10/1.5e-8; hpulse 1.5e-11/2.9e-9/3.0e-7); exact = running to 5 %.
  * start interval as in 3D (RK3 at h_RK3): exact = running (|x| 8: 1.96e-9 vs 1.79e-9 ewave; 1.40e-8 vs 1.27e-8 hpulse).
  => in 1D the weights never matter (|x| <= 150); the order falls with |x| for both, partly from the heat nonlinearity
  and partly even with linear heat (order 3.0 at |x| = 34).
- A4 3D (Taylor-Green 128^3, |x|max = 19.9 at 20x, 10.0 at 10x by power iteration; smoke PASS: Krylov identity 5.7e-10,
  tol 1e-10 vs 1e-12 1.6e-11): rat reproduces E26 exactly (2.7506e-9 at 10x, 1.4838e-8 at 20x; order 2.43). kex: 1.575e-10
  (10x), 1.596e-9 (20x), order 3.34; 17x / 9.3x smaller error than rat. The first scheme step carries the difference
  (20x: 9.6e-10 kex vs 4.6e-9 rat at 40 h). kex accepts every step by E1 at 20x (rat: 3 E1, 16 S0 1e-6).
  STOP-AND-RECONCILE: 1D says the weights do not matter, 3D says they gain 9-17x. Isolating arm ratu (running weights,
  same unmultiplied Krylov form and E-first preconditioner) is running: ratu ~ kex => form/solver effect; ratu ~ rat =>
  the weights.
- ~18:00 RECONCILED (3D): ratu x20 (running weights in the SAME unmultiplied Krylov form, same E-first preconditioner,
  same clauses as kex: 19 x E1) = 1.4820e-8 vs rat 1.4838e-8 vs kex 1.596e-9. The form / solver path changes nothing;
  the 9.3x gain of kex at 20x is the WEIGHTS. 1D vs 3D: in 1D (smooth analytic initial data, error dominated by the
  heat remainder and the flow) the weights never matter; in 3D the gain sits in the first scheme step (20x: 4.6e-9 rat vs
  9.6e-10 kex after one step; kex's error then DECAYS over the window at 10x, 4.3e-10 at 20 h -> 1.6e-10 at 400 h).
  Working hypothesis (not proven): the 3D start state (WENO-Z lane state at t0, run with linear weights) carries a
  stiff initial-layer component that P/E (~0.1 at x = -10..-20) damps only ~10x per step while e^x removes it; smooth
  1D data have no such layer. Recorded for Sanaa, not acted on.
- B1 Route 1 (E = (1 - gamma x)^5, LP-optimal numerators under the joint conditions, W_d <= 0): best joint sup error
  0.143 (degrees 4,2,2,3; gamma 0.269), 0.091 (4,3,3,3; 0.481), 0.070 (4,4,4,3; 0.431); P/E alone >= 1.9e-2. Route 1
  cannot reach 1e-3. B2 Route 2 (distinct poles) search running (Nelder-Mead x 10 starts per layout, LP inside).
- ~19:30 A4 complete (6 cells; end job 25444332 submitted by the chain; successor 25436363 will find nothing to do).
  ratu x10 = 2.748e-9 (rat 2.751e-9): order rat 2.43, ratu 2.43, kex 3.34. Fetched to results/A4/entries;
  report/A4_tables.md.
- 1D |x| = 150 / 600 rungs: exact vs running pair orders ewave 2.60/2.70-2.83, 1.45/1.50; hpulse 1.54/1.58,
  1.37/1.36 (tight). Linear heat at 150: 1.86/1.91 (ewave), 1.78/1.81 (hpulse). Adopted solver fails the floor rule at
  600 in several arms (running and exact): hpulse running step 7, exact step 1; ewave running step 3.
- B2 Route 2 floor of P/E (P fixed by the order condition): 1.47e-4 (2 complex pairs + 1 real), 6.1e-4 (1 pair + 3 real),
  1.9e-2 (5 real). Focused search from the floor poles: joint sup 4.19e-3 (4223), 1.94e-3 (4333), 1.24e-3 (4443);
  all keep x -> 0 values, rho <= 1 on the option-B map extended to zL = -2000 (b3_checks.json). Scalar PR model with
  the 4443 set: no gain over running at |x| >= 34 and worse at |x| = 2 (3.4e-6 vs 1.9e-8): per-weight minimax is the
  wrong objective; the step defect (joint moment residuals R_m/E) is what the exact set zeroes.
- STOP before B4 / Part C (report/E27_report.md): B3's pass criterion (1D order >= 3.8) is unattainable even with exact
  weights; candidates can only be judged in 3D; objective and B' need Sanaa's ruling. Some 1D tight jobs still running
  on the laptop (write into results/A2 when they finish; not in this commit).

## Part B′ — lane O2 (weekend program, 2026-10-09 evening)
- ~20:30 lane O2 started (WEEKEND_ORDERS_20261009.md). Part B′ spec finalised: spec/E27_PartBprime_spec.md (the DRAFT
  file is kept unchanged as history). Hypotheses (a) stiff start component, (b) history start values, (c) solve / FD /
  stop floor, (d) κ′ frozen at u_n in L, (e) reference convergence, (f) 64³ resolution.
- (c1) RESOLVED from the E26 tight step records (read-only, /orcd/pool/005/sanaamz/E26/results/steps/DIAG__*tight*):
  at step 1 the Newton updates fall to round-off (20×: |d| = 1.7e-4, 2.4e-7, 1.5e-10, 1.3e-13, then 9.3e-14 flat) while
  the true residual stalls at 4.8e-10 |G0| (8.2e-11 absolute): that floor is the rounding noise of the FD slope inside
  the residual, not an unconverged iterate. 1e-10 |G0| lies below it at every M (floor/G0 = 3.4e-10, 1.2e-9, 9.6e-10,
  4.8e-10 at M = 2, 5, 10, 20), so the pass cap ends the step as a failure. The tight step-1 error equals the adopted
  step-1 error to 3 digits (M = 5: 1.6879e-10 vs 1.6880e-10; 10: 9.241e-10 vs 9.243e-10; 20: 4.608e-9 vs 4.623e-9):
  the solve is not the step-1 error.
- A4 per-step records (results/A4/steps): kex 10× steps 9–11 were accepted after 2 passes (S0 1e-6 clause) with a
  last update of 1.7e-7 (the next one would have been ~5e-10); the error rose 2.01e-10 → 2.65e-10 over those steps and
  then decayed again. A converged-solve arm (stop on update round-off) measures this share (stage S1C).
- RK3 at h_RK3 has error 1.33e-11 at 10 h and 1.48e-12 at 20 h on 128³ (64³: 4.8e-9 at 1 h, 3.0e-10 at 10 h, 8.9e-11 at
  20 h): every method's early error decays — a fast transient in the start state (the t0 state was evolved with WENO5-Z
  weights; f switches to linear weights at t0). The first scheme step reads N_{n−1} = N(u0) inside that transient.
- Code: code/o2_gpu.py (entries DERIV / CELL; variants base, dconv, Lpred, Lmid, Lref1; band split of every error),
  code/o2_job.slurm (chain, one process per entry, o2_ job names). Deployed (DEPLOY OK, sha256 equal). Smoke job
  o2_SMK 25452588 (64³: derivative profile, one L-at-predictor cell, one exact-weight converged-solve cell).

## Lane O1 (new weights; weekend orders 2026-10-09)
- ~20:00 brief received (lane O1). Read the weekend orders, E27 report/tables/LOG/spec, code, E25 SPEC/BAND TODO, E26
  LOG/code, memory notes, lessons registry. Sub-spec: spec/O1_design_spec.md.
- Code: code/o1_gpu.py (A4 cell with ONE change = weight set from results/O1/sets/<name>.json, applied in the production
  Horner form by swapping the e8_weights attributes in memory; heat preconditioner follows the denominator: real 6c
  factor per real pole, ONE complex 6c solve per pole pair by partial fractions, COCG + complex Jacobi + exact-L
  Richardson with L(complex) = L Re + i L Im); o1_job.slurm (chain), deploy_o1.sh, fetch_o1.sh, o1_tables.py,
  test_o1_prec.py (laptop, numpy stand-ins: pf vs product 4.5e-17, E(dtK)M^-1 v = v 2.6e-14, 6c quality of the Route-2
  apply 3.1e-2 vs production 5-factor 3.4e-2 against the dense exact inverse: TEST PASS).
- INCIDENT (caught, no effect): first sbatch through `wsl ssh orcdw '<cmd>'` printed no id: WSL's shell expanded $USER /
  $(sbatch ...) LOCALLY (squeue -u foam). No job created (squeue --me verified). Every remote command now goes through
  `wsl ssh orcdw 'bash -s' <<'EOF'` (stdin, quoted heredoc). JOBS annotated. Resubmitted: job 25452609.
- 3D r2_4443 (B2 Route-2 per-weight minimax set, 2 complex pairs + 1 real pole): smoke PASS (partial fractions vs
  product form 2.8e-13 at tau 1e-12; E(X_k) M^-1 v = v 2.6e-10; one step S0 1e-6). Cells: 10x 1.385e-10, 20x 1.674e-9,
  ORDER 3.60 (rat 2.43, kex 3.34); f raw 1039 / 663, wall 94 / 62 s (rat 977 / 667, 79 / 56 s). The 1D/scalar models
  predicted no gain for this set (scalar PR worse than running) -> again 3D disagrees with the scalar ranking.
- DESIGN FINDING (laptop, o1_design.py): define the local defect on polynomial-in-time solutions D_J(x) (u = s^J,
  N = u' - Lu). Exact weights: D_0..D_3 == 0 for every x. Running set: D_0 == 0 (steady states exact) but D_1..D_3 up
  to 0.15-0.20 at |x| = 5..20; r2_4443: D_0..D_3 ~ 1e-3 (D_0 no longer zero). Requiring E D_J == 0 as POLYNOMIALS
  (J = 0..3) plus the x->0 values is a square linear system (24 x 24, rank 24) for degree-5 E: for EVERY E there is
  exactly one "polynomial-exact" set, P = T4(E e^x) automatically, joint conditions automatically, and every weight
  error is proportional to R_P = P/E - e^x (R_m = beta_m(x) R_P). Degree 4 E is inconsistent; degree 6 leaves one free
  parameter. Scalar PR model: polynomial-exact sets reproduce the exact-weight errors (running E: within 2.6x;
  4443 E: identical), 4-8 decades below the running and r2_4443 sets. rho <= 1 on the option-B map to zL = -2000 for all.
- Queued (one change each vs rat): pe_run (polynomial-exact, RUNNING denominator: same E, P, preconditioner as
  production -> isolates polynomial exactness), pe_r2 (polynomial-exact, 4443 denominator -> vs r2_4443 isolates the
  numerators), pe_pfloor (polynomial-exact, the denominator minimising sup|P/E - e^x| on [-2000,0]: sup|R_P| 1.47e-4,
  sup|R_m| <= 3.7e-5).
- ~20:55 3D results (job 25452609, all cells ok): pe_run 1.422e-10 / 1.777e-9 order 3.64 (f 987/665, wall 79/55 s =
  production); pe_r2 1.290e-10 / 1.590e-9, 3.62; pe_pfloor 1.289e-10 / 1.627e-9, 3.66. All four new sets within noise.
  pe_run vs rat isolates the numerators: P, E, preconditioner identical -> the 3D gain is polynomial exactness, NOT P/E
  damping of a start layer (the A4 hypothesis is refuted). Reported to main.
- Coordinator items (21:00): stability of pe_run on the option-B map to zL = -2000 and the imaginary zN axis to 1000:
  max rho over zL < 0 = 0.9901 at zL = -0.01, zN = 0.5i (physical root; same as running); per-zL maxima in
  results/O1/design/stability_per_zL.json (code/o1_stab.py). PR ladders 2-600: results/O1/design/pr_scalar_pe_run.md.
- GATE: set = pe_run (cheapest of sets within noise). spec/O1_gate_spec.md, code/o1_gate.py (E26 cells unpaused with the
  weight set; band ON via code/e25_guard_band_copy.py = byte copy of E25's e25_guard.py, sha asserted; deterministic XLA
  flag on every cell; chain stops on any code error). Chains: A 25454278 (TGV 128^3 ladder 2..150 + locks 10/40, TGV
  64^3 20x, weak heater ladder + locks 20/90), B 25454279 (determinism quartet, strong heater ladder + locks 90/450,
  hot bump ii5g 50..3000).
- ~21:15 negative result (code/o1_quartic_probe.py): exactness on QUARTIC-in-time solutions (E D_J == 0, J = 0..4) with
  the same step data is solvable (unique weight functions, any deg E >= 5) but the weights have a real pole at
  x = -2.906 (R = 971 at -2.906): unusable. One more order of stiff accuracy would need one more datum (e.g. N_{n-2}),
  i.e. a step-structure change -> idea recorded for Sanaa, not acted on.
- Gate chains A/B pending on QOSMaxGRESPerUser (two O2 jobs hold the user's 2 GPUs). Gate tables wrapper
  code/o1_gate_tables.py (E26 table code on E26 comparator entries fetched to results/GATE/e26_comparators + gate entries,
  hot bump arm ii5g) tested on the empty set.
- ~21:30 coordinator: O1's polynomial-exact set with the running denominator (pe_run, production form) gives 1.42e-10 /
  1.78e-9 (order 3.64), as good as the exact φ-weights, with P/E unchanged → start-layer hypothesis (a) deprioritised;
  remaining arms re-planned onto pe_run (o2_gpu arm "pe" = o1_gpu.install_set("pe_run"), read-only import). ~22:00
  coordinator: the gate chains have priority on the 2-GPU per-user limit → my two PENDING successors cancelled
  (25454291, 25453048; running jobs left alone), rat small-M converged-solve cells deferred to group S1R; no new
  submissions until both gate chains run, then ≤ 2 GPUs.
- RESULTS so far (Taylor–Green 128³, linear weights; o2 tables):
  * (e) reference: RK3 h/8 vs h/4 differ by 2.5e-14 (40 h) and 8.5e-14 (400 h) ⇒ h/4 reference error ≈ 1e-13, three
    decades below the smallest scheme error (1.2e-10). 64³: 2.2e-12 / 2.9e-12, = RK3(h) error / 63. RESOLVED: not a floor.
  * (a1) derivative norms: |u'''| = 5.6e3 at t0 → 78 at 10 h → 53 at 20 h → 27 at 400 h (high-band share 1.00 → 0.08);
    |u''''| 3.6e7 → 1.4e4 at 20 h. A fast heat-stiff transient is real (t0 state from WENO5-Z, f switched to linear
    weights) and decays in ~10–20 h_RK3. 64³ the same (|u'''| 2.2e3 → 48 at 20 h).
  * (a2) developed start (reference state at t0 + 100 h, window 300 h): running weights 2.71e-10 / 2.02e-9 / 1.10e-8 at
    5× / 10× / 20× (orders 2.90, 2.44; from t0: 2.43); pe 1.17e-10 / 1.43e-9 at 10× / 20× (order 3.61; from t0 3.64);
    exact weights 1.22e-9 at 20× (t0: 1.60e-9). The start costs ≤ 25 % of the error and does not change the order.
    (a) CLOSED as an order explanation.
  * (c2) converged solve, pe 20× from t0: 1.593e-9 vs 1.777e-9 adopted (−10 %), 19/19 steps by update round-off.
  * Band split (|k|∞ ≤ 8 / 8–32 / > 32): the LOW band error is the same for running and pe weights (developed start:
    4.6e-11 vs 4.9e-11 at 10×, 2.5e-10 vs 2.3e-10 at 20×; order ~2.2) and is 10× smaller where steps are accepted by E1
    (kex 2.1e-11) or by the converged solve (pe dconv 1.9e-11) instead of the 1e-6 |G0| clause: a solve-tolerance share.
    pe developed-start orders per band: low 2.21, mid 3.62, high 3.81.
- 2026-10-09 ~22:45 EDT [approx.; committed 23:13] RESULTS (c2 complete): pe_run with every step converged to update round-off: 1.929e-11 / 1.248e-10 / 1.593e-9
  at 5× / 10× / 20× from t0 (orders 2.69, 3.67); adopted solver 3.135e-11 / 1.42e-10 / 1.78e-9. From t0 the 5× and 10×
  errors are still DECAYING at 400 h (start remnant: 1.1e-10 after the first 5× step); from the developed start they
  accumulate: pe 2.85e-11 / 1.17e-10 / 1.43e-9 (orders 2.04, 3.61). Small-Δt floor fits e ≈ A Δt² + B Δt⁴
  (A ≈ 3.7e-13 per M², B ≈ 8e-15 per M⁴), high-k dominated: next = FD-slope ε test (group S5).
- S5 submitted behind the gate: first at default nice, it OUTRANKED the gate successors (gate jobs run at nice 100) →
  cancelled and resubmitted at nice 1000; o2_job.slurm now sets #SBATCH --nice=1000 and passes it to its successors
  (25455646). Rule recorded in INCIDENT_LOG.
- ~23:00 coordinator (high priority): E28's 1D "kept-space drift" lead (GCRO(10) recycling: |AU − C|/|C| grows over
  passes on heated chords; the true residual exceeds τ while GCRO's estimate says within τ; resetting the kept space
  at every solve fixed a 1D step). Implemented in o2_gpu.py (install_gcro / install_tight): variant "drift" = the
  path-neutral instrument (per pass: |A U_i − C_i|/|C_i| on ≤ 12 kept vectors + one random combination, true linear
  residual |b − Aδ|/|b| beside GCRO's estimate; diagnostic operator, own f counter, time excluded from the step wall),
  "reset" (kept space emptied at every solve), "recomp" (C = A U recomputed with the counted production operator at
  every solve, re-orthonormalised), "tight" (accept only at 1e-10 |G0|, τ_in 1e-8, cap 30). Group SD: strong heater
  128³ 1000 h_RK3 (running weights, where the 1.03e-3 floors were seen), weak heater 128³ 300 h_RK3, Taylor–Green 128³
  10× / 20× (pe_run); then reset / recomp arms, pe on the heaters, tight (+reset). Job o2_SD 25456293 (nice 1000), S5
  25456294 after it.
- ~21:35 GATE first results (pe_run, deterministic flag on): Taylor-Green 128^3 ladder 2x 1.572e-10 (solver floor; =
  E26 rat 1.58e-10), 5x 3.135e-11, 10x 1.422e-10, 20x 1.777e-9, 40x 4.839e-8, 80x 2.56e-7, 120x 6.91e-7 (at 360 h);
  orders 10->20 3.64, 20->40 4.77; 5x/10x are floor-affected (10x error ~ the 2x floor). 150x FAILED at scheme step 1
  (floor 7.7e-3 |G0| > band, 1 guard refusal) -- E17 (running weights, no guard) completed 150x. Ceiling diagnostics
  added: ALT 150x with running weights and with pe_pfloor (one change each).
- Determinism quartet (strong heater 1000 h): flag-on pair bitwise identical (G0 404.6852414600889, G/G0
  0.02025451079335811); flag-off pair differs (0.020223496736 vs 0.020223421739) -> the XLA flag works and matters.
  Strong heater 1000 h with pe_run FAILS at step 1 (floor 0.020 |G0|); running-weight twin queued (DIAGRUN).
- INCIDENT (own): DIAGRUN counter bug + empty-successor spiral (4 empty jobs); fixed, see INCIDENT_LOG.
- 21:59 (date) Gate reconciliation (coordinator heartbeat): (1) the 4.77 pair is 20x->40x (1.777e-9 -> 4.839e-8,
  4.4-5.0 at every common checkpoint); 40->80 2.40, 80->120 2.16; reference self-error ~4e-12 (not it); TGV 40x answer
  check 3/10 (ratios 0.002-7.2, median 2.0) -> 40x error carries solver error (likely cause, ALTLOCK running 40x queued);
  2x error 1.57e-10 = solver floor (E26 rat 1.58e-10). (2) pe_pfloor wiring verified from the runs' own records (E[1]
  -0.700609 vs pe_r2 -0.689180, different poles and set shas); 10x errors differ 7e-6..5e-4 relative: the polynomial-
  exact sets are insensitive to P/E. (3) TGV 150x, same config, one change: pe_run FAIL (floor 7.7e-3, 3 passes, f 1061,
  112 s), running weights E1 (4 passes, 1.03e-6, f 1263, 142 s), pe_pfloor E1 (4 passes, 8.77e-7, f 1263, 164 s) -> the
  weights (pe_run's pointwise weight errors) lower the TGV ceiling to [120, 150); bisection cell 135x queued. Strong heater
  1000 h fails with running weights too in this config (DIAGRUN, floor 0.021) -> gate ceiling 450 h (coordinator).
- 2026-10-09 23:13 EDT [stamp corrected, commit ba3036d1] S5 (Taylor–Green 128³, pe_run, developed start t0 + 100 h, every step converged to update round-off):
  2× 1.743e-12, 5× 1.320e-11, 10× 9.031e-11, 20× 1.210e-9 → orders 2.21 / 2.77 / 3.74. Fit e = A M² + B M⁴:
  A ≈ 1.96e-13, B ≈ 7.07e-15 (predicts 9e-13 / 9.3e-12 at 2× / 5×; observed 1.7e-12 / 1.3e-11, so the low-order part is
  if anything slightly steeper than M² at small M). Without the M² part, 10× would be 7.07e-11 and the 10→20 order 4.1:
  the remaining loss at 10→20 is ONE low-order error term of size ~2e-11 at 10×, 70–90 % in |k|∞ > N/4.
  FD slope ruled out for that term: ε × 0.1 → 1.315e-11 (5×), 9.028e-11 (10×) (identical to 3 digits, every band);
  ε × 10 → 1.647e-11 at 5× (adds a LOW-band error 6.5e-12 only; high band unchanged 1.142e-11).
  Next: (d) L placement in the same clean setting (group S2 re-pointed to c100, M = 5/10/20, Lmid / Lpred, oracle
  Lref1 at 10/20), job o2_S2 25462558 after SD.
- 2026-10-10 ~00:20 EDT [stamp corrected; committed 00:24] 1D mechanism check (laptop, code/o2_1d_dev.py; entropy wave, N = 128, exact φ-weights dense, tight solve,
  DEVELOPED start = RK4 h/32 reference marched 100 h_RK3, exact start history, fixed window 160 h_RK3, M = 16/8/4/2,
  |x|max = 36/18/9/4.5; reference self-error 3e-15):
  * κ = κ0 T³ (production): 2.244e-9 / 1.688e-10 / 1.315e-11 / 2.254e-12 → orders 3.73 (8→16), 3.68 (4→8), 2.54 (2→4):
    the 3D pattern (order falling at small Δt) reproduced in 1D.
  * κ constant (heat linear in T, κ′ = 0; T(u) gas law): 1.857e-9 / 1.395e-10 / 9.566e-12 / 6.304e-13 → 3.74, 3.87,
    3.92: the small-Δt loss is GONE. ⇒ the M² term is the κ(T) nonlinearity carried in N with L frozen (hypothesis d),
    not the stiff-mode (Prothero–Robinson) tail and not the solve.
  * Argument why moving L will not cure it: N⁽⁴⁾ of the remainder ½ H''[δu, δu] contains 8 H''[u', u'''] + 6 H''[u'', u'']
    independent of the linearisation point; only 2 H''[δu, u''''] moves. S2 (GPU) tests Lmid / Lpred / oracle.
- 2026-10-10 ~00:20 EDT [stamp corrected; committed 00:24] FD-product accuracy, strong heater 1000 h (fdacc2: 4th-order central reference at ε = 1e-7, self-check vs
  1e-6 = 3e-8 … 1.3e-6; the first instrument's ε = 1e-5 reference was O(1)-inconsistent and is superseded): one-sided
  product error 1.7e-6 … 1.4e-5 along kept (recycled) directions vs 7.0e-6 along random ones; ε/10 → 10× smaller
  (truncation-limited); central 4e-9 … 8e-9. No recycled-direction pathology on the GPU heater. The 1000 h step fails by
  a chord stall (G does not drop from pass 1 to 2) with honest linear solves (true 9.30e-3 / 2.99e-2 vs claimed 9.29e-3
  / 2.93e-2).
- 23:40 heater diagnostics. Strong heater: pe_run = running weights to 5 digits at 10x (1.58e-6) and 20x
  (3.1068e-6); ladder pe_run 10x 1.58e-6, 20x 3.11e-6, 50x 7.79e-6, 90x 1.42e-5, 450x 7.05e-5 (completed, no failed
  step up to the 450 h ceiling); 1000x fails at step 1 for BOTH weight sets in this config. Answer check 90x: 10/10
  (ratios <= 3.5e-3). RK3's own order on the case (h vs h/2 vs the h/4 ref): ratio 0.33 at 10-20 h (h/2 worse!),
  0.56-0.88 later -> RK3 itself is ~first order here. Regions (pre-registered, reference T): the error sits in the
  front band 1.05-20 T_bg (6.6e-8 rms at 1000 h vs hot 3e-14, cold 4e-11), RK3 order there 0.6-0.9. Limiter counter
  along the reference: ~40 000 interpolation-limited faces at every state (0.6 % of faces), flux limiter 0; T_bg =
  1e-3 is the INITIAL background (1.2M of 2.1M cells), not a clamp; T_min dips to 0.9976e-3 near the front. ->
  the strong heater's order is limited by the case (degenerate-kappa front + active positivity interpolation limiter)
  for every method.
- INCIDENT: sbatch --export comma split -> TGV 64^3, weak heater, hot bump never queued; resubmitted (A2 25464139,
  C 25464140). See INCIDENT_LOG.
- 2026-10-10 ~00:20 EDT [stamp corrected; committed 00:24] 1D, continued (same setting): fully LINEAR heat (constant κ, T = E/(ρ0 c_v) in the heat term): 1.011e-10 /
  7.632e-12 / 5.261e-13 / 4.003e-14 → 3.73, 3.86, 3.72. L placement with κ = κ0 T³: oracle L at the reference
  midpoint u_ref(t_n + Δt/2): 2.256e-9 / 1.692e-10 (vs 2.244e-9 / 1.688e-10 with L at u_n); extrapolated midpoint
  1.5 u_n − 0.5 u_{n−1}: 2.257e-9 / 1.693e-10 / 1.317e-11 (vs 1.315e-11): NO effect, as the derivative argument
  predicted. Per-wavenumber split (o2_1d_spec.py, κ0 T³): the 2→4 loss sits in NON-stiff modes (x_k < 0.1 at M = 2:
  order 2.35, 87 % of the error); stiff modes keep 3.2–3.6. ⇒ the small-Δt term is the κ(T) nonlinearity of the heat
  operator carried by N (frozen-L remainder), independent of where L is frozen, of the weights, the start, the solve,
  the FD slope and the reference. Heated-pulse repeat (nl, kconst) running.
- 00:52 EDT (date) NOTE on timestamps (coordinator): lane O1 entries marked "~HH:MM" were estimated, not read
  from date; they are bounded by the O1 commits d7e18202 (20:54 EDT) and 89caf448 (21:11 EDT) and are within ~15 min.
  From 21:59 on, O1 entries carry the output of `date` (EDT). The "~04:00"/"~04:30" entries above are lane O2's (not
  edited here). ORCD log stamps are UTC (EDT + 4 h).
- 00:52 EDT weak heater (gate chain A2): pe_run 10x FAILED at step 198 (floor 0.43|G0|), 20x FAILED at step 19
  (pass-1 |G| = 138|G0|), 50x ok 5.75e-5, 90x ok 1.01e-4 (one floor acceptance). Running weights, same cells (one
  change): 10x FAILS identically (step 198, same errors), 20x FAILS at step 121; errors identical to pe_run through
  360 h. -> the weak-heater failures and errors are config properties, not weight effects (at 20x pe_run fails
  earlier). Errors ~1e-5..1e-4 ~ the corrected split's (6e-6 .. 5.6e-5), slope ~1 like the strong heater.
- 2026-10-10 00:56 EDT CLOCK CORRECTION (coordinator): the stamps "2026-10-10 ~03:30", "~04:00", "~04:30" above (and "~23:00",
  "~22:45" for the drift setup) were not read from `date`; they were estimates carried over from ORCD's UTC log stamps
  and are WRONG. Every entry from "~22:45 RESULTS (c2 complete)" to here was written between 2026-10-09 ~22:40 EDT and
  2026-10-10 00:55 EDT. The content is unchanged. From this entry on every time is `date` output (EDT; ORCD log
  stamps are UTC and labelled so).
- 2026-10-10 01:19 EDT 1D quartic-with-Ṅ_n variant (code/o2_h5.py, driver --interp h5; exactness machine check 2e-14): errors 26–56×
  below the production cubic at M = 16…2 with ε = 1e-8 (table in report/PartBprime_findings.md item 7); with ε = 1e-7
  it floors at ~1e-12 (∝ ε). 3D S2: L at the midpoint / predictor = L at u_n to 4 digits (patch active, G0 differs) —
  (d) as "where L is frozen" closed. Heated pulse 1D: κ0 T³ orders 4.20/3.90/3.75, constant κ 3.93/3.86/3.73 (the M²
  term hidden below a 100× larger 4th-order error). Drift arms finished; tight 1e-10 + reset fails as expected
  (Taylor–Green 20×: FD residual floor; strong heater 1000 h: chord stall at step 2).
- 2026-10-10 01:34 EDT SD complete. Tight 1e-10 solve: Taylor–Green 20× pe fails at the pass cap with or without reset (updates at
  round-off 9.3e-14 from pass 5; residual FD floor 4.67e-10 |G0|) — reset does not help, as the floor is FD noise.
  Strong heater 1000 h (running weights) with tight + reset: the Newton updates converge to round-off
  (1.5e-4, 1.7e-5, 1.7e-7, 2.6e-9, 1.1e-10, 6e-12, 6.5e-13) where production stalls at pass 2 (floor 2.09e-2 |G0|) —
  the step fails only because 1e-10 lies below the FD floor. ⇒ the strong-heater floor failure at 1000 h is a
  loose-inner-tolerance chord stall (τ_in 3e-2); one-change test τ_in 3e-3 / 3e-4 with the GATE configuration (pe_run,
  band, deterministic) added to code/o2_cg.py (entries TI|H1_128|x1000|… and x450, before the heat-CG cells).
  Quartic Ṅ_n variant: 3D exact-weight Krylov arm 'k5' (code/o2_krylov5.py; laptop machine check test_krylov5.py vs
  dense: worst 6.7e-11, PASS) queued as group S6 (job o2_S6 25471552, nice 1000). Heated pulse 1D quartic: 3.80e-8 /
  1.47e-9 / 4.76e-11 / 3.13e-12 vs cubic 8.37e-7 / 6.23e-8 / 4.16e-9 / 2.26e-10 (22–87×; orders 4.69 / 4.95 / 3.93).
- 2026-10-10 01:35 EDT conditional-reset arm (reset kept space only after a pass with |G_k| > 0.9 |G_{k-1}|, firings counted) added as group SD2 on the SD cells, job o2_SD2 25471662 (nice 1000). Caveat recorded: the production E1 rule registers a floor at that same condition and ends a heater step when floor > 1e-3 |G0| (2e-3 with the band), so the arm can only act on stalls below that.
- 01:42 EDT weak-heater failure diagnosis (coordinator STOP). 20x replay arms (one change each, full march): base,
  baselog, gcroreset, bandoff, nodet, tform all fail at step 19 identically; noitem3, noitem5, unstart get past 19
  and fail at step 122 (where the running weights fail). GCRO claimed linear residual = true residual in every solve
  (1.0-2.0e-3). Production heat-preconditioner check (A1's finding) CONFIRMED on the production GPU path, weak heater
  20x every step: |E(X)Hv - v|/|v| rho-noise 3.8-4.3 (T form 2-3e-3), m-noise 3.5e-2 (8e-5), E-noise 3-5e-4 (same),
  all 1.8 (1e-3). Limiter log: within normal steps every iterate has the same limited-face count; at failing step 19
  the pass-1 iterate has 48 fewer (14472 -> 14424, |G| jumps to 138|G0|); at step 122 (running) the count flips
  14376 -> 14328 -> 14376 while |G| stalls at 2e-2|G0| -> f non-smooth (positivity interpolation limiter flips) +
  the rule's floor registered on the first stalled pass. Stop-rule CANDIDATES floor2 / gabs queued (not rulings).
  Hot bump 1000 dt_cond: pe_run fails (pass cap), running weights complete (E1 30) -> second ceiling loss of pe_run;
  pe_pfloor arms queued (chain C2 25471085). TGV PRECCHK + temperature-form ceiling arms on chain D 25469818.
- 01:56 EDT stop-rule candidates on weak heater 20x: floor2 -> second pass at step 19 NON-FINITE; gabs -> accepts
  step 19 (d <= 0.1 e_est), step 20 NON-FINITE: the post-flip iterate is genuinely bad; neither rescues. TGV 128^3
  heat-preconditioner check (production path): rho-noise 3.2 (20x) / 3.4e4 (135x), T form 4e-5 / 2.7e-2; m 0.12 / 1.2e3
  vs 1.5e-6 / 7e-4; E identical. Temperature-form 6c (one change): TGV 150x with pe_run PASSES (E1, 3 passes, 8.78e-7,
  1053 f, 124 s; production 6c failed); strong heater 450 h 7.052e-5 both forms (1566 vs 1580 f). Coordinator decision
  (provisional, flagged for Sanaa): gate candidate = pe_run + 6c in temperature form; the gate cells rerun in
  results/GATE_T (config heat_form T, kinds NEW/LOCK): chains T1 25473067 (TGV 128^3, hot bump, TGV 64^3), T2 25473068
  (strong heater), T3 25473069 (weak heater). First submission 25473005-07 cancelled before start (kinds filter not
  applied: an edit had silently missed its anchor -- now asserted).
- GPU visibility: chain C2's first job recorded its two hot-bump pe_pfloor cells as error:context "not an L40S: 'cpu'"
  (JAX saw no GPU); entries moved to results/GATE/superseded, requeued (C3 25472925). Every gate job now asserts at
  start that JAX sees a GPU and refuses to run otherwise (o1_gate_job.slurm).
- 2026-10-10 02:13 EDT stall2 (floor registered only after TWO consecutive no-progress passes; gate configuration
  otherwise, pe_run, band, deterministic ops): strong heater 128³ 1000 h_RK3 COMPLETES 8/8 steps (5 deferred stalls;
  231 f raw, 55 s; error 1.43e-4 at 9000 h_RK3) where the gate cell fails at step 2; 450 h identical to the gate (0
  deferrals, 227 f, 39 s, 7.05e-5). Heat-CG 1e-5, Taylor–Green 20×: 600 f vs 665, wall 73 s vs 55 s, error 1.64e-9 vs
  1.78e-9. Coordinator cap now 1 O2 GPU: pending O2 jobs cancelled (25472190, 25471662, 25471552, 25469511 — own,
  pending only), running o2_CG 25468579 restricted to its stall2/τ_in cells (results/O2/KINDS_25468579), one serial
  chain after it: o2_S6 25474141 → SD2 → heat-CG cells → S2 → S64 (o2_job.slurm chain mode, nice 1000, afterany on the
  previous link; sbatch --export kinds use "+" not ",").
- 2026-10-10 02:29 EDT stall2 cells done (table in report/PartBprime_findings.md item 9): strong heater 1000 h and weak heater 400 h rescued (gate fails at step 2 in both), no change where no stall occurs (TG 20/120×, H1 450 h identical), TG 150× still fails.
- 2026-10-10 02:45 EDT weak-heater floor (20× step 122, 10× step 198) handed to O2 by the coordinator. code/o2_stall.py:
  SAVE = march the failing cell (running weights, gate configuration: E26 arm g, band, deterministic ops) and save the
  full step history entering the failing step to /orcd/pool/005/sanaamz/E27/O2/stall; REP = replay that step alone,
  one change per arm (base, nofloor [floor never registered, cap 15], eps×10, eps×0.1, kept-space reset, τ_in 3e-4).
  Instruments in every arm (path-neutral): per pass true |G|, |δ_k|, contraction, GCRO claimed vs true linear residual;
  at every Newton iterate the positivity-limiter masks (o1_frozen capture: limited / newly limited / released faces,
  selftest bitwise) and HLLC wave-speed / branch selection codes per face (cell-centred indicator) with changes vs
  the previous iterate. Chain re-headed: o2_STALL 25475617 → S6 → stall2 follow-ups → SD2 → heat-CG → S2 → S64 (1 GPU,
  nice 1000, behind GT1–GT3 / GC3).
- 2026-10-10 03:18 EDT RAM request (coordinator): O2 has NO laptop python process running (all 1D runs o2_1d_dev / o2_h5_stab finished; the python processes present are E28 t7_recheck/t8_march and E29 p4_ladder/p5_inner_diag — not touched). O2's laptop footprint = idle bash/ssh polling loops (few MB). RAM freed by O2: 0 (nothing to stop).
- 2026-10-10 03:29 EDT stale wait loops (coordinator): closed 7 O2 background waiters by task id (nested 'until' polls on the STALL start); from now on ONE O2 watcher at a time, 10-min poll.
- 03:38 EDT GATE_T (pe_run + T-form 6c): answers = production within solver tolerance [rewritten 04:00 EDT on coordinator request]: TGV
  within 0.13 % (2x), 0.94 % (5x), 0.32 % (10x), 0.76 % (80x), 0.41 % (120x); 20x and 40x differ by 7.8 % and 15 % because
  the T form reduces production's solve error: 20x 1.638e-9 vs 1.777e-9 (tight-solve trajectory 1.593e-9), 40x 4.10e-8
  vs 4.84e-8 (tight 2.318e-8); T-form PRODUCTION order 20->40 = 4.65 (> 4 from the same solve error; not a scheme order); strong heater 10-90x identical to 4-5 digits; hot bump
  50-500 within 0.4 %), cost within +-10 % f; TGV answer checks 10x 5/10 (max 0.17), 40x 9/10; TGV 150x and 200x PASS
  (200x: 1.48e-6, 2019 f, 260 s; largest M the 400 h window allows). Hot bump 1000 still FAILS (pass cap, identical to
  production 6c: at rest e_T = c_v T drho only) -> pe_pfloor + T form reserve launched (results/GATE_TP, chain
  25478687). Laptop RAM request: no O1 python processes on the laptop; one stale O1 wait loop killed (bash 16580/28692);
  big users are E29's p5_inner_diag (419 MB) / p4_ladder (174 MB).
- 2026-10-10 13:10 EDT ORCD socket DOWN (laptop slept ~04:00–13:05; coordinator): all O2 polling loops stopped; one
  deploy attempt at ~13:06 EDT hit the dead socket (1 failed login) before the stop order arrived. NOT DEPLOYED yet (deploy
  first when ORCD_DOWN is removed): o2_gpu.py with S6 EMPTIED (else the queued chain would run the θ = 1 quartic cells
  after STALL — wasted GPU, nothing harmful), o2_cg.py with stall2g (divergence guard: FAIL at once if |G_k| > 10 |G0|
  or non-finite; follow-up cells switched to stall2g), o2_stall.py with the stall2g arm and O1's step-19 pe_run case
  (tag x20pe).
- Ṅ_n stability map (scalar model u' = (λ_L + λ_N)u, converged step, exact weights; z_L ∈ {0} ∪ −[1e-3, 2000], z_N on
  rays 90°…180° with |z_N| ∈ [0.01, 1000]): blend θ·quartic + (1 − θ)·cubic → max ρ = 1.000 for θ ≤ 0.7, 1.19 (θ 0.8),
  1.45 (0.9), 1.59 (0.95), 1.75 (θ = 1, imaginary axis |z_N| = 1000, z_L = 0; negative real axis 1.73). The full quartic is
  unstable where the unheated acoustic modes live (coordinator: blocker). The stable blend θ = 0.7 keeps the cubic
  exactness (4th order) and shrinks the leading error by ≈ (1 − θ); 1D accuracy runs at θ = 0.7 started (laptop).
- stall2 vs O1 floor2: not identical — floor2 hides only the FIRST stall of a step; stall2 defers every stall not
  immediately preceded by another stall.
- 13:26 EDT (date) ORCD socket back (Sanaa re-auth); synced: all chains complete (GATE 87, GATE_T 35, GATE_TP 20
  entries). pe_pfloor + T form holds every ceiling of pe_run + T form plus hot bump 1000 (E1 30, 4.53e-5, 3368 f, 31 s):
  recommended adopted set (coordinator accepted, for Sanaa). Cost decomposition (report/GATE_cost_decomposition.md: units
  per scheme step, start excluded, check sums exact); start interval = 85-90 % of the large-M heater / hot-bump cells.
  Cost at equal error in three accountings (report/GATE_cost_equal_error.md): FAIL in all, gap with start excluded TGV
  1.5-2.5x f, strong heater 2.2-3x, weak heater 5-6x, hot bump 3.3-3.7x (at 9-17x better accuracy). TGV inner-iteration
  baseline for the acoustic factor: report/O1_tgv_inner_profile.md. Band TODO and E26 unpause DEFERRED (coordinator).
  GATE_STATUS: FAIL-BEST (provisional) with decisions for Sanaa listed.
- 2026-10-10 13:30 EDT ORCD back; deploy now goes through O1's orcd_call.sh (deploy_e27.sh patched; one deploy before the patch used the
  direct call successfully). The whole O2 chain ran during the outage (04:50–07:40 EDT): STALL (weak-heater floor
  replays) → S6 (θ = 1 quartic, the emptying was not deployed) → stall2 follow-ups → SD2 → heat-CG → S2 → S64.
  * Weak-heater floor VERDICT: period-2 positivity-limiter cycle (48 faces toggle every pass; |G| and |δ| constant;
    ε, reset, τ_in no effect; GCRO honest) — findings item 11, report/O2_STALL_tables.md.
  * stall2 (no guard) follow-ups: strong heater 1500 h OK (5/5, 178 f, 50 s, 2.164e-4), 2250 / 3000 h fail step 2;
    weak heater 540 h OK (4/4, 313 f, 81 s, 5.624e-4), 900 h fails; hot bump 200 OK, 1000 / 3000 fail (pass cap) — as
    the gate; replicas r2 bit-identical (deterministic ops).
  * Heat-CG tolerance (gate config): weak heater 400 h OK with τ_cg 1e-5 (121 f, 27 s, 4.185e-4) and 1e-7 (119 f, 31 s)
    where the gate (1e-3) fails at step 2; TG 120×: 428 f vs 488 (wall 79 s vs 73); TG 20×: 600 vs 602 f, wall 73 vs 67 s;
    hot bump 200: 309 f either; 1000: fails as the gate; weak heater 20×: fails at step 19 as the gate.
  * Conditional reset: never fired (the floor rule ends the step first); results = carry within nondeterminism.
  * 3D quartic (θ = 1, exact weights by Krylov, developed start, converged solve): 7.194e-12 / 3.629e-11 / 1.746e-10 at
    5 / 10 / 20× vs exact cubic 9.022e-11 (10×) / 1.209e-9 (20×): 2.5× / 6.9× smaller, order only 2.3 (small-Δt floor,
    likely the FD slope products as in 1D). Unstable (ρ 1.75) → recorded as an order finding, not pursued.
  * S64 + S2 Lref1: void (no GPU on the node), requeued.

## C1 — cost on heat-dominated cases (weekend lane C1, started 2026-10-10 afternoon)
- 2026-10-10 13:35 EDT decomposition (fetched data only, no cluster): report/C1_cost_decomposition.md, code/c1_decomp.py (agrees with
  O1's report/GATE_cost_decomposition.md digit for digit). Finding: the RK3 start interval (3M f) is 81–98 % of our f on
  the large-step heater / hot-bump cells (strong heater 450 h: 1353 of 1566 f, 72 of 108 s). Per scheme step: 7 f floor
  at 10–90 h (3 residual f + 2 slope f + 2 chord products; 1 chord product = 1 f since J(Jv) is lagged; inner its/pass
  = 1.0), 11–20 f at 450 h / weak 300 h / hot bump. Wall per step: f 37–47 %, heat block (exact L + heat CG + vector ops)
  45–60 %, GCRO linear algebra 2–6 %. Candidates ruled out with numbers: analytic heat JVP (heat = 1.6 % of f), chord
  reuse (0 f), one-pass acceptance (guard blocks it at >= 50 h), better predictor (hot bump only; u_n start ruled).
  Estimates reconciled with O1's code/o1_cost_equal.py (accounting b + 2 f + one extra scheme step).
- 2026-10-10 13:35 EDT starter arms TS1 / TS2 (design approved by the coordinator): code/c1_gate.py (o1_gate dispatch; only the start of
  march15 / march16 replaced), code/c1_job.slurm (1 GPU, nice 1000). Folders results/C1_pf_ts1, C1_pf_ts2 (pe_pfloor +
  T form = phase-2 base, baseline GATE_TP) and C1_ts1, C1_ts2 (pe_run + T form, baseline GATE_T); cells hot bump 500 /
  1000 Δt_cond, strong heater 450 / 90 / 1000 h, weak heater 300 / 90 h. Deployed sha-checked (deploy_o1.sh); remote
  o1_gate / o1_gpu / e27_gpu / e26_gpu / pe_run identical to the laptop. Job 25508413 submitted then cancelled while
  pending (own job; resubmitted with the pe_pfloor folders after the PHASE-2 base change) -> job 25508503.
- 2026-10-10 13:44 EDT PHASE 2: stall2g guarded steps done (19 pe_run: guard fails cleanly at pass 1; 122 / 198: fail with one extra pass); guard never fires in the stall2 cells (max |G_k|/|G0| 0.92) ⇒ stall2g = stall2 bitwise there ⇒ ADOPTED into the provisional base (WEEKEND_ORDERS line 13:43). Cost split + equal error recorded (findings item 12). Chains moved to mit_preemptable (o2_job.slurm: -p mit_preemptable --requeue; attempts ≤ 3 in o2_cg / o2_stall; partition and node in every record): A 25508752 (STALL rest: s2gfz → S64 → S2 → S7 θ=0.7 3D), B 25508753 (P2 stall2g on pe_pfloor + T-form base + PC τ_cg 1e-5). Normal-GPU STALL 25508149 yielded after its entry; its duplicate successor 25508754 cancelled (pending, own).
- 2026-10-10 13:45 EDT provisional base (GATE_TP) as recorded by O1: TG 150× ok (8.77e-7), 200× ok (1.48e-6, 1 step each), strong heater 1000 h FAIL, weak heater 400 h FAIL, hot bump 1000 ok, 3000 FAIL step 2. Long Taylor–Green window added for TG > 200×: case TGVL_128L (1600 h_RK3 from t0, own RK3 h/4 reference in /orcd/pool/005/sanaamz/E27/O2/ref, self-check vs E17's 400 h state), stall2g cells 300/400/600/800× on the base; queued via results/O2/CHAIN_APPEND (o2_cg.py:CG:TR+TL).
- 2026-10-10 14:06 EDT STARTER RESULTS (pe_pfloor + T form vs GATE_TP; report/C1_starter_tables.md, code/c1_tables.py):
  ts1 on the heaters: strong heater 450 h 216 f / 51.1 s (RK3 start 1562 f / 122.1 s), error 7.20e-5 vs 7.05e-5 (+2.1 %);
  90 h 713 f / 110.7 s (977 / 124.6), error unchanged (1.42e-5); weak heater 300 h 172 f / 40.8 s (1049 / 82.0), error
  +2.4 %; 90 h 267 / 45.0 (524 / 57.0), +0.7 %. Ceiling unchanged: strong heater 1000 h fails (step 1 with ts1, step 2
  with the RK3 start). ts2 (redo of the first step) gives the same end error as ts1 (7.20e-5 at 450 h) for 20 more f:
  no gain, ts1 preferred. Cost at equal error (o1_cost_equal, start included): strong heater 2.34x f / 4.37x wall (450 h),
  2.98x / 5.11x (90 h); weak heater 4.76x / 7.20x (90 h), 7.40x / 11.6x (300 h) the split.
  Hot bump (t0 = 0, start layer): ts1, ts0, tsl all FAIL step 1 by the floor rule; G0 = 2090 (500) / 65044 (1000)
  IDENTICAL for the three histories, vs 0.069 for the gate's step from the RK3 state: the failure is the first Newton
  solve from u0 across the start layer, not the history. ||dt Jf0|| / ||f0|| = 33 (500) / 66 (1000) on the hot bump vs
  0.05 on the strong heater (so tsl kept th = 1 there: identical to ts1). New arm tsr (geometric ramp with the scheme's
  own step: hr, hr, 2hr, ..., dt/2, hr <= 8 dt_cond, N_{n-1} = N(t0) exactly in every ramp step) submitted (C1d
  25511095, preemptable). Wall lever (1) heat-CG tolerance 1e-2 (folder C1_pf_ts1_cg2): first job preempted after 3
  steps (incident logged), rerun 25511110 on mit_normal after the main chain. Profile (C1_prof, cProfile, strong heater
  90 h): 84 heat-preconditioner factor solves in 7 steps (12 per step, 3 per application with pe_pfloor) carry ~3 s of
  host-blocking time, the largest non-compile item; compile time (18 s) only in the warm-up.
- 2026-10-10 14:31 EDT pe_run + ts1 (C1_ts1 vs GATE_T): strong heater 1000 h now COMPLETES (9/9 steps, 164 f / 33.8 s, error 1.51e-4;
  the RK3-start cell fails at step 2; O2's stall2 cell with the RK3 start: 1.433e-4, consistent); 450 h 228 f / 38.1 s
  (vs pe_pfloor + ts1 216 f / 51.1 s, SAME error 7.20e-5): pe_run's heat block is ~25 % cheaper in wall on the heaters.
  Equal error vs the split (start included, ts1 start = 2 f): 2.47x f / 3.26x wall (450 h), 2.75x / 3.84x (1000 h); weak heater 4.80x / 5.86x (90 h).
- 2026-10-10 14:31 EDT wall lever (1) heat-CG tolerance 1e-3 -> 1e-2 (C1_pf_ts1_cg2 vs C1_pf_ts1): REJECTED. 450 h: inner its 87 -> 231,
  passes 53 -> 59, f 216 -> 372, wall 51.1 -> 98.3 s (error 7.19e-5, unchanged); 90 h: f 713 -> 1001, wall 110.7 ->
  146.2 s. CG its per solve fall (complex 36 -> 27) but the weaker block multiplies the inner count. Opposite arm
  tau_cg 1e-4 at 450 h / weak 300 h queued (C1_pf_ts1_cg4); no-Richardson arm (C1_pf_ts1_norich) queued, expected worse.
  pe_run ts2 folder (C1_ts2) skipped before running (ts2 = no gain).
- 2026-10-10 14:56 EDT RAMP (tsr, C1_pf_tsr vs GATE_TP): hot bump 200 / 500 / 1000 dt_cond complete: 403 / 455 / 519 f, 10.4 / 12.9 /
  16.7 s (RK3 start 915 / 1833 / 3368 f, 12.4 / 18.7 / 31.2 s); end error +15 / +21 / +28 %; ramp K = 5 / 6 / 7 steps,
  14-37 f each, no failure, G0 of the first ramp step 8e-4 (vs 2090 at full dt). ADOPTED for the hot-bump family
  (WEEKEND_ORDERS line, E25 registry). Follow-up h_ramp 2 queued (C1i). Equal time vs the split cell: 4.3-5.6x f, 7-10x
  more accurate. Report sections 6-7 updated; tables code generalised to every C1 folder.
- 2026-10-10 15:17 EDT heat block WITHOUT the 6c Richardson correction (C1_pf_ts1_norich, pe_run + ts1, vs C1_ts1): REJECTED.
  Strong heater 450 h FAILS at step 8 (775 f / 158 s spent); 90 h 1775 f / 225 s vs 718 / 94 (error same); weak heater
  300 h 800 / 155 vs 181 / 31; 90 h 496 / 63 vs 269 / 37. Same lesson as tau_cg 1e-2: the block's accuracy is what keeps
  inner its at ~1 per pass; any cheaper-but-weaker block loses 2-5x.
- 2026-10-10 15:17 EDT Taylor-Green order check, ts2 (C1_pf_tgv_ts2 vs GATE_TP): end errors at 400 h 1.74e-9 / 3.16e-8 / 2.85e-7 at 20 /
  40 / 80x (RK3 start 1.60e-9 / 4.26e-8 / 2.54e-7); slopes 4.18 / 3.17 (RK3 start 4.73 / 2.58): no order loss
  visible (both pairs move within the solve-error noise of these cells). First-interval error 3.1e-9 / 5.6e-8 / 2.0e-7
  (start layer at t0) is damped. Cost: 664 / 590 / 494 f vs 665 / 611 / 577 f, wall 87.2 / 89.4 / 87.7 s vs 83.3 /
  80.2 / 73.4 s: on Taylor-Green the RK3 start is cheap in wall (0.054 s per f vs ~0.13 s per scheme f) and small at
  <= 80x, so ts2 saves <= 14 % f and LOSES wall; not proposed for Taylor-Green at the current ladder. tsr / ts1 pending.
- 2026-10-10 15:29 EDT heat-CG tolerance 1e-3 -> 1e-4 (C1_pf_ts1_cg4, pe_run + ts1, vs C1_ts1): strong heater 450 h 203 f / 34.5 s vs
  228 / 38.1 (error identical, 7.20e-5); weak heater 300 h 155 / 27.9 vs 181 / 30.8 (3.46e-4 vs 3.45e-4): -11..-14 % f,
  -9..-10 % wall. Extended to 90 h / 1000 h; 1e-5 arm (C1_ts1_cg5) queued (C1j 25516932).
- 2026-10-10 15:29 EDT Taylor-Green ramp (C1_pf_tgv_tsr vs GATE_TP): end errors at 400 h 1.61e-9 / 4.27e-8 / 2.58e-7 at 20 / 40 / 80x
  vs 1.60e-9 / 4.26e-8 / 2.54e-7: the ramp keeps the error and the order (slopes 4.73 / 2.60 vs 4.73 / 2.58). Cost
  672 / 590 / 476 f vs 665 / 611 / 577, wall 87.0 / 86.1 / 77.6 s vs 83.3 / 80.2 / 73.4: f falls with M, wall does not
  (RK3 steps are cheap in wall on Taylor-Green). Not proposed for Taylor-Green below 120x; to A1 as an option.
- 2026-10-10 15:31 EDT coordinator: high-value single-entry jobs on mit_normal_gpu at nice 500 (code/o2_one.slurm; preemptable chains stay queued; first record wins, later duplicates go to entries/dups): freeze full marches weak heater 20× / 10× (o2_stall MARCH) and R1's blast 64³ 1× (code/o2_e30.py, thin read-only wrapper of E30's driver, R1's reference, outputs in results/O2/E30) — jobs 25516999-25517001; provisional-base ceiling cells P2 strong heater 1000/1500/2250 h, weak heater 400/540/675/900 h, hot bump 1000/3000 — 25517002-25517010; long Taylor–Green reference TR 25517011 and TL 300/400/600/800× (afterok) 25517012-25517015. R1 note read: the blast fails at step 12 by new limiting of 48 faces then a 2-cycle at 0.30‖G0‖; O1's frozen-v3 re-captures per base state (explained, findings item 12).
- 2026-10-10 15:41 EDT heat-CG 1e-4 extension (C1_pf_ts1_cg4, gate stop rule): 90 h 713 f / 97.9 s vs 718 / 93.6 (+4.6 % wall), weak 90 h
  270 / 39.2 vs 269 / 36.6 (+7 % wall); strong heater 1000 h FAILS at step 1 (the 1e-3 cell completes): MIXED, not
  adopted. Rerun on the full adopted heater base (stall2g) queued: C1_hb (pe_run + ts1 + T form + stall2g; 450 / 1000 /
  1500 / 90 h, weak 300 / 540 / 90 h) and C1_hb_cg4 (one change: 1e-4), job C1k 25518542. c1_gate.py gained the
  stall2g option (verbatim copy of o2_cg.make_stall2(guard=True)).
- 2026-10-10 15:41 EDT Taylor-Green order check complete (10 / 20 / 40 / 80x, end error at 400 h; GATE_TP = RK3 start):
  RK3 start 1.30e-10 / 1.60e-9 / 4.26e-8 / 2.54e-7; ts1 4.82e-10 / 3.75e-9 / 5.16e-8 / 3.67e-7 (one-step O(dt^3)
  defect visible: 3.7x at 10x); ts2 1.67e-10 / 1.74e-9 / 3.16e-8 / 2.85e-7; tsr 1.33e-10 / 1.61e-9 / 4.27e-8 /
  2.58e-7 (= RK3 start to 1-2 %). tsr is the order-safe starter; on Taylor-Green it saves f (577 -> 476 at 80x) but
  not wall at <= 80x.
- 2026-10-10 15:55 EDT one-pass diagnostic first attempt void: context OOM on preemptable node4402 (incident logged; entry quarantined;
  rerun in 25519378 on mit_normal). Labels added to the two ratio lines the coordinator flagged (start included).
- 2026-10-10 15:55 EDT accept-tolerance arms (R1's lever via the coordinator; smooth cases at small M are solve-limited): c1_gate.py gained
  starter "rk3" (the gate's own start, for non-starter arms), "s0_rel" / "e1_fac" (one change of the S0 relative clause
  1e-6 or the E1 factor 0.1, patched on the ORIGINAL E15 rule under the guard), and the Taylor-Green P3 64^3 case
  (definition copied from E30, references in E30's pool). Folders C1_tgv_s07 / C1_tgv_e1f03 (TGV 128^3 10 / 20 / 5x vs
  GATE_TP; job C1n 25519609) and C1_tgvm_s07 / C1_tgvm_e1f03 (TGV P3 64^3 2 / 5 / 1 / 10x vs E30 OURS; C1m 25519608).
- 2026-10-10 16:01 EDT pending diagnosis (coordinator): QOS limits are per partition (mit_normal_gpu: 2 GPU / 32 CPU / 515G per user; mit_preemptable: 4 GPU), not cross-partition. O2's 13 normal jobs wait on QOSMaxGRESPerUser because A1 + C1 hold both normal GPUs and C1 always has a pending job at higher priority (257022 vs 256622); preemptable: fair-share priority ~46k vs ~400k for other users. Options (a) one normal slot for O2, (b) nice 100, (c) wait — sent to main for decision.
- 2026-10-10 16:10 EDT coordinator decision: freeze entries at nice 0 one at a time (25520735 fz20 → 25520736 fz10 → 25520737 blast), later single entries nice 100 (ceilings 25520738-46, TR 25520747, TL 25520748-51 afterok TR); the 17 pending nice-500 jobs cancelled (own, pending).
- 2026-10-10 16:11 EDT ADOPTED HEATER BASE measured whole (C1_hb = pe_run + ts1 + T form + stall2g + band): bit-identical to C1_ts1
  where no stall (450 / 1000 / 90 h, wall within 1-4 %); NEW ceilings: strong heater 1500 h completes (6 steps, 136 f /
  33.9 s, error 2.35e-4), weak heater 540 h completes (5 steps, 182 f / 36.9 s, 6.0e-4). Cost at equal error vs the
  split (start included, o1_cost_equal): strong heater 2.47x f / 3.29x wall (450 h, best), 2.75x / 3.87x (1000 h),
  2.96x / 4.48x (1500 h), 3.00x / 4.40x (90 h): larger steps do not help at equal error (the split's error slope 1.7
  vs our 1.0 at large steps).
- 2026-10-10 16:11 EDT heat-CG 1e-5 (C1_ts1_cg5): 450 h 201 f / 37.1 s vs 228 / 38.1 (-12 % f, -3 % wall); 90 h +9 % wall; weak 300 h
  171 f / 33.6 s vs 181 / 30.8 (+9 % wall): no. 1e-3 stays.
- 2026-10-10 16:11 EDT ramp h_ramp 2 (C1_pf_tsr2): end error +20 / +27 % as with h_ramp 8 (3.58e-5 at 500, 5.75e-5 at 1000), 21 / 20 f
  more: the start penalty is not the first ramp step; h_ramp 8 stays.
- 2026-10-10 16:11 EDT FFT preconditioner for the frozen-kappa heat CG built (c1_gate heat_pc "fft": COCG verbatim, M^-1 = Wh^-1 A^-1 Wh^-1,
  A = constant-coefficient operator at mean face kappa / mean D, its Fourier symbol exact for constant kappa (numpy
  check 1.5e-15), Wh = sqrt(diag S / diag A)). Numpy model (32^3 / 64^3, kappa = 0.216 T^3 with a hot spot T x3 / x9,
  real and complex factors, tol 1e-3): Jacobi 14-69 its -> FFT 4-21 its at stiff settings, equal at mild ones. GPU arms:
  C1_hot_fft (hot bump 500, smoke, C1p 25520711), C1_hb_fft (strong heater 450 / 90 / 1000, weak 300 / 90 vs C1_hb),
  C1_tgv_fft (TGV 128^3 120 / 40x vs GATE_TP).
