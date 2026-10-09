# E16 — positivity in the first chord pass (hot conduction bump) and the heat limit (strong heater)

Written 2026-10-08 ~18:10 EDT by the E16 coordinator. Part A and Part B are the user's blocks, verbatim (binding).
Part C holds the coordinator notes as handed over (binding). Part D holds the concrete choices made to execute them;
where Part D interprets or deviates, it says so and why.

## Part A. Block A (user's spec, verbatim)

Case A — hot conduction bump, 64³, Δx = 1/64: gas at rest, uniform background T = 0.392556 and p = 6.0·10⁻⁴, Gaussian temperature bump of peak four times the background and width six cells, κ = 0.216 T³, no heater, built state at t = 0. Step unit Δt_cond = 3.2305·10⁻⁸ (the RK3 conduction step, 0.9 × 2.51/|λ_max| with λ_max = −6.99·10⁷); the acoustic step is 1.13·10⁻². Scheme: the adopted configuration — implicit slope, option B weights, FD slope, κ′ preconditioner, chord matrix frozen at u_n (no shock), GCRO(10) with the heater reuse set and τ_in = 3·10⁻², E1 acceptance with the ruled fail-safe, caps of 10 passes and 100 inner iterations, pass cap counted as failure. Three arms, identical except for how each step's chord iteration starts: (i) production — u⁰ = u^P from the SBDF2 predictor, full first pass; (ii) u⁰ = u_n, no predictor, full first pass; (iii) damped first pass — u¹ = u⁰ + λδ⁰ with λ the largest of 1, 1/2, 1/4, …, 1/64 that keeps ρ, p and T strictly positive in every cell, later passes undamped. Ladder: Δt = 200, 500, 1000, 3000 Δt_cond, 30 steps each or until failure, each from the built state. Record per step: stop clause, passes, inner iterations per pass, the true ‖G‖/‖G⁰‖, the minimum of ρ, p and T after the predictor and after every pass, and λ. Reference: RK3 at Δt_cond over the same window, its own error reported; error in the scheme norm at the end of each step. Cost: measured f-calls and wall seconds per step, and RK3's measured wall over the same window. A cell counts if no step fails and at least 90 % of its steps are accepted by E1. Report the largest Δt that completes in each arm and, for every failure, the step, the pass, the field and the cell where positivity was lost. One change per arm; all tolerances written out as in block A.

## Part B. Block B (user's spec, verbatim)

Case B — strong heater, 128³, Δx = 1/128, stored state at t₀ = 1.1000020, Δt_RK3 = 2.8021·10⁻⁶ (RK3 at CFL 0.5, heat-limited). Scheme: the adopted configuration as in block A, chord matrix frozen at u_n. Ladder: Δt = 1500 Δt_RK3 = 4.203·10⁻³ and 2000 Δt_RK3 = 5.604·10⁻³, 20 steps each from t₀; the existing 1000 Δt_RK3 run (20 steps) is the control. If 1500 completes and 2000 fails, add 1750; if both fail, add 1250. Before the ladder, a 40-vector Arnoldi on Δt_RK3·(J − L) at u_n from random and checkerboard start vectors, reporting the largest |Im| and |Re| Ritz values, scaled by M for each cell; the prediction to test is that the inner iterations begin to grow where Δt·|λ_N| reaches about one to two. Record per step: stop clause, passes, inner iterations per pass (median and maximum), true ‖G‖/‖G⁰‖, inner-cap hits. Reference: RK3 at Δt_RK3 over the same window with its own error reported, for comparability with the 1000 Δt_RK3 run. Cost: measured f-calls and wall seconds per step, RK3's measured wall. Report the largest Δt completed under the 90 % rule and the Δt·|λ_N| at which the inner iterations start to grow.

## Part C. Coordinator notes as handed over (binding)

- Arm (iii) is damping, not clipping. No state is ever clipped or modified to be positive; only the step length λ of the
  first chord update is reduced. Positivity is checked with np.isfinite plus strict > 0 on ρ, p, T in every cell.
- Block B control. The "existing 1000 Δt_RK3 run" was made with production + κ′ and the old stop rule (E11 Track D-6c,
  row 157c of ALL_RUNS_TABLE.md), not with the adopted configuration. Re-run the 1000 Δt_RK3 control with the adopted
  configuration in the same job, so the comparison is like-for-like. Report the old run alongside it.
- Block B reference window. RK3 at Δt_RK3 over 20 × 2000 Δt_RK3 = 40 000 steps; run once to the longest window, with
  checkpoints at every multiple of the ladder's Δt values.
- Block A reference. RK3 at Δt_cond over 30 × 3000 Δt_cond = 90 000 steps at 64³; run once, with checkpoints.
- Priority lower than E15: submit with --nice=200 unless the GPU quota is free.

## Part D. Concrete choices

### D1. Scheme under test (one configuration; every tolerance written out)
The adopted configuration exactly as E15 runs it on the heaters (E15 SPEC Part B, B1 and B2; E15 code imported
read-only, which imports E12, E10, E8 read-only):
- New scheme (implicit slope), option-B weights, no top rung. FD slope and FD chord products with
  ε = 1e-7 (1 + ‖u‖₂)/‖v‖₂, base f reused.
- Predictor: exact-L SBDF2, (3/2 I − Δt L) u^P = 2u_n − u_{n−1}/2 + Δt(2N̄_n − N̄_{n−1}), energy-row reduction,
  FGMRES(10) to τ_P = 1e-3, preconditioned by energy-row Jacobi-CG to τ_CG,pred = 1e-3.
- True residual G with full WENO5-Z (2 f per evaluation: f(u) and f(u + e f(u))).
- Chord matrix frozen at u_n (E12 arm a) on both cases (no shock in either).
- κ′ preconditioner (E10 arm 6c): five factors, each a frozen-κ Jacobi-CG to τ_CG = 1e-3 plus one exact-L correction.
- GCRO(10), heater reuse set: items 1 (kept Krylov space across passes), 2 (linear residual between true residuals),
  3 (one FD product per A application, the Δt² term lagged), 5 (pass-0 slope extrapolated from stored FD quotients);
  τ_in = 3e-2; kept-space budget 10 GB.
- E1 stop inside the loop: d_k = ‖u_k − u_{k−1}‖ (scheme norm of u_n); ρ_k = d_k/d_{k−1};
  ŝ_k = ρ_k/(1 − ρ_k)·d_k if ρ_k < 0.9 (else no E1 stop at that pass); accept (clause "E1") at the first true-residual
  evaluation where ŝ_k ≤ 0.1·e_est,k, e_est = ‖(7/1440) Δt⁵ N⁽⁴⁾‖ at u_k (raw estimate).
- Ruled fail-safe: accept at ‖G‖ ≤ 1e-6‖G0‖ ("S0_rel1e-6"); floor = min ‖G_k‖ over the passes only, registered at the
  first stall (‖G_k‖ ≥ 0.9‖G_{k−1}‖); accept at ‖G‖ ≤ 10·floor only if floor ≤ 1e-3‖G0‖ ("S0_floor_passes"); a floor
  > 1e-3‖G0‖ fails the step ("FAIL_floor_gt_1e-3"); the pass cap (10) without acceptance fails the step ("cap_hit"); a
  non-finite iterate or residual fails the step ("nonfinite"; "nonfinite_before_solve" if G0 is non-finite). Inner cap
  100 new vectors per pass (ends that inner solve only). A failed step ends the march.
- float64 throughout (asserted). No positivity clipping anywhere.

### D2. Case A arms (one change each, relative to arm i)
- Arm i (production): u⁰ = u^P, full first pass. Exactly the D1 scheme.
- Arm ii: the predictor call is replaced by u⁰ = u_n (no predictor solve; its cost is zero; pass 0 then evaluates the
  residual at u_n with the same item-5 extrapolated slope). Everything else identical.
- Arm iii: u⁰ = u^P; after the first inner solve, u¹ = u⁰ + λδ⁰ with λ the largest of 1, 1/2, 1/4, 1/8, 1/16, 1/32,
  1/64 such that every component of u⁰ + λδ⁰ is finite and ρ, p and T are strictly > 0 in every cell. The linear
  residual handed to the next pass is the exact one of the damped update, b − A(λδ⁰) = (1 − λ)b + λr (no f, no extra
  product). The kept Krylov space is unchanged (A U = C does not depend on λ). Passes ≥ 2 are undamped. The E1 update
  norm of pass 1 is d₁ = ‖λδ⁰‖ (the actual update).
  Interpretation (declared): if no λ in the list keeps positivity, λ = 1/64 is used and the step is flagged
  "no_positive_lambda"; the march then continues under the unchanged stop rule (the residual of that state decides).
  The λ search is counted as scheme cost (wall); it uses no f.
- Implementation: no E8/E10/E12/E15 file is edited. Arm ii replaces the predictor function in StepR's module
  namespace (the E12 shim) by a wrapper that returns u_n for arm ii and calls the original predictor otherwise. Arm iii
  wraps the GCRO solver class (as E12 arm b and E15 do) and rescales the first update.

### D3. Records (both cases)
Per step: stop clause, passes, inner iterations per pass, true ‖G‖ per evaluation and ‖G‖/‖G0‖ at the end, inner-cap
hits; min ρ, p, T with their cells after the predictor (arm ii: at u_n) and after every pass (diagnostic, timed and
subtracted from the wall); λ and every candidate tried (arm iii); the first stage (predictor or pass k) where
positivity was lost, with the field (ρ, p or T; or the first non-finite conserved field) and the cell; error in the
scheme norm against the RK3 reference at the end of every step (and at the start interval); E1 log (d_k, ρ_k, ŝ_k,
e_est per evaluation). Cost per step: counted f calls n_f; the f-equivalent count = n_f + 0.055 (n_L + predictor
energy-row products) + 0.012 n_Lκ (E15 B7, weights unchanged; the job's measured t_L/t_f and t_Lκ/t_f listed); wall
seconds after an untimed warm-up step, device sync before each timer stop, diagnostics excluded. t_f of every job.

### D4. March design (both cases)
As E15 B3: u_{n−1} = the stored (or built) state, u_n = RK3 at the step unit over the first interval (M substeps,
counted f), then the new scheme for intervals 2 … N+1. "30 steps" (case A) and "20 steps" (case B) are 30 resp. 20
scheme steps after the RK3 start interval, so the window is (N+1)·M step units: case A 31·M Δt_cond, case B 21·M Δt_RK3
(declared: the start interval is RK3, as in E15, Track D and the old 1000 Δt_RK3 run). One untimed warm-up step
precedes the timed steps. A cell counts if no step fails and at least 90 % of its planned steps (27 of 30; 18 of 20)
are accepted by the E1 clause itself (literal reading; the count by E1 or 1e-6 is listed too).

### D5. References
- Case A: RK3 at Δt_cond (= h_RK3 of the built state, 3.2304790e-8) from t = 0 to 31 × 3000 = 93 000 Δt_cond,
  states saved at every multiple j·M (M ∈ {200, 500, 1000, 3000}, j ≤ 31). Own error: (8/7)‖u_h − u_{h/2}‖ (scheme
  norm of the h/2 state) at the same points up to 6000 Δt_cond (the first two intervals of the longest cell; declared:
  a sub-window, because RK3's own error is orders below the scheme errors in Track D; the full-window h/2 run would
  cost another 53 min).
- Case B: RK3 at Δt_RK3 from t₀ to 21 × 2000 = 42 000 Δt_RK3, states saved at every j·M (M ∈ {1000, 1250, 1500, 1750,
  2000}, j ≤ 21; 1250 and 1750 saved whether or not they run). Own error as case A up to 4000 Δt_RK3 (declared).
- The RK3 step is E12's instrumented RK3 (counted f; per-call count traced and verified at run time); wall per
  checkpoint (stepping only, sync before every timer stop, after a warm-up; saving excluded). RK3's wall over a cell's
  window = the cumulative wall at (N+1)·M.
- Error = scheme norm (per field RMS over all cells divided by max|u_ref,field|, then RMS over the 5 fields) of
  u − u_ref at c = j·M.

### D6. Case B Arnoldi
E9 Part A2.5 code reused unchanged (e9aD_gpu.run_X and arn_from, e9a_gpu.region; module globals set in memory):
40-vector Arnoldi on Δt_RK3·(J − L), J and L both by FD products at the stored state u(t₀) (E9's operator: L = the
heat part f_heat), from (a) a random start (seed 9001) and (b) a checkerboard start with 1e-2 random noise (seed 9002).
Reported per start: the Ritz values of largest |λ|, |Re λ| and |Im λ| with residuals and the cell region of each Ritz
vector; scaled by M for every ladder cell: M·|Im|, M·|Re|, M·|λ| = Δt·|λ_N|. Declared: "at u_n" is read as the stored
state at t₀ (the first step's u_{n−1}; the chord point u_n of the first step is one RK3 interval later and differs
per M).
Growth criterion (declared, for "the Δt·|λ_N| at which the inner iterations start to grow"): per cell, the median over
its steps of the per-step maximum inner iterations per pass; growth starts at the smallest ladder Δt whose median is
≥ 1.5 × that of the 1000 Δt_RK3 control (also listed: the mean over all passes). Both numbers are tabulated against
M·|λ_N| so the reader can apply any other threshold.

### D7. Case B ladder and gate
Entries in order: Arnoldi, reference, 1000 Δt_RK3 (control, adopted configuration), 1500, 2000; then 1750 if 1500
counts and 2000 does not, or 1250 if neither counts; nothing otherwise. The old run (E11 Track D-6c, production + κ′,
old stop rule, row 157c) is read from its stored entry and listed beside the new control.

### D8. Jobs and safety
- Smoke first (job e16_smoke, results/smoke): case A REF to 3 × 3000 with the h/2 run to 400, arms i, ii, iii at
  200 Δt_cond for 2 steps and arms i and iii at 3000 Δt_cond for 2 steps; case B Arnoldi (40 vectors), REF to
  3 × 1000 with h/2 to 1000, the control at 1000 Δt_RK3 for 2 steps; then the tables and plots scripts on the smoke
  results. Writes results/SMOKE_PASS or SMOKE_FAIL.
- One chain per case (L40S, 6 h, guard 5 h, --nice=200, afterok on the smoke and the SMOKE_PASS marker; one successor at
  a time, generation cap 8; no scancel anywhere; a successor with nothing left exits at once; --remaining counts the
  case B gate as unfinished work until it resolves). The long RK3 reference checkpoints at the guard; a march that is
  interrupted is rerun from its start (at most 2 attempts, then recorded as wall_limit_or_crash).
- The chain that finds both cases done submits the final CPU job (atomic marker) that builds report/E16_tables.md and
  report/plots on ORCD.
- Nothing is written into E8–E15 folders or pools; their module-level output paths are redirected in memory to E16.
  The hot-bump state is read from E11 Track D's states folder (read-only; its state.npy sha256 is checked against the
  builder's record 66e4703a…, which equals E8b's build).
