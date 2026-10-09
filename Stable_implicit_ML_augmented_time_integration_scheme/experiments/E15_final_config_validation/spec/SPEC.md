# E15 — validation run of the adopted final scheme configuration

Written 2026-10-08 ~16:45 EDT by the E15 coordinator (resumed after the first coordinator stopped; it had left no folder,
no files and no ORCD job — see LOG.md). Part A = the plan as handed over (binding). Part B = the concrete choices made
to execute it. Where Part B deviates or interprets, it says so and why.

## Part A. The plan (binding, as handed over)

**Adopted "final config"** (adopted pending this validation):
1. New scheme (implicit slope), option-B weights, no top rung, FD slope with ε = 1e-7(1 + ‖u‖)/‖f‖.
2. Exact-L SBDF2 predictor, τ_P = 1e-3.
3. True G with full WENO5-Z (no frozen weights).
4. Chord matrix frozen at u_n on the heaters; rebuilt every pass on the blast (E12 arm b, clearing the kept Krylov space).
5. κ′ preconditioner (6c): five factors, each a frozen-κ Jacobi-CG to τ_CG = 1e-3 plus one exact-L correction.
6. GCRO(10). Heaters: reuse items 1+2+3+5, τ_in = 3e-2. Blast: item 1, τ_in = 3e-3.
7. E1 stop INSIDE the loop: stop when the contraction-corrected estimated solve error ≤ 0.1 × the scheme's truncation
   error estimate (exact definition from E14). Fail-safe: the ruled floor rule (floor over the passes only; accept on the
   floor only if floor ≤ 1e-3‖G0‖, else the step fails and the march ends). Caps: 10 passes and 100 inner iterations;
   the pass cap fails the step.

Runs:
- A. Final config vs the E12 current best, same start states, ladders, common end times and h/4 reference as E12
  (re-use E12 reference files if sha-matched): weak heater 128³ at 10, 20, 50, 90, 100 h + a probe; strong heater 128³ at
  10, 20, 50, 90, 450 h + a probe; blast 128³ at 1 h and 2 h; blast 64³ at 1 h and 2 h.
- B. Missing strong-heater comparisons: RK3 at h, and RK3 + split heat on the ladder and at its own max step,
  instrumented, to the E12 end time of 9000 h.
- C. Fair split curve: RK3 + split heat with conduction τ_CG = 1e-10 (vs the old 1e-6) on the weak heater (ladder + own
  max), the strong heater (ladder + own max), Taylor–Green 128³ (2, 5, 10, 20 h + own max). Add smaller Δt (1, 2, 5 h)
  as needed for the curves to overlap. Error vs Δt at both tolerances (Strang should go as Δt²). Cost-at-equal-error and
  error-at-equal-cost by log–log interpolation, in both cost columns.
- D. Answer check: 10-step lockstep cells (weak heater 20 h and 90 h, strong heater 450 h, blast 128³ 2 h) against a
  tight true-G solve (E14 code). Criterion ‖u − u_tight‖ ≤ 0.1 × the one-step error. Record the scatter.

Measurement standards, ORCD rules and general rules: as handed over (two measured cost columns; errors against the h/4
reference with the observed order and reference-limited flags; per-step stop clause, passes, inner iterations, true
‖G‖/‖G0‖, raw and guarded estimates; every run states case, scheme, Δt as M × h_RK3 and absolute, Δx, t₀ → T and step
count, why, what, criterion, result; RK3 comparisons are equal-time, the split curve gives the equal-error comparison).

## Part B. Concrete choices

### B1. The E1 stop (exact definition taken from E14)
E14 code/e14_tables.py `replay(rule="E1")`, the rule E14 Track B evaluated offline, now applied online:
- d_k = ‖u_k − u_{k−1}‖ (scheme norm of u_n), the update of pass k; u_0 = u^P. In StepR, d_k = ‖δ_k‖ of the pass's
  GCRO solve (no f).
- ρ_k = d_k / d_{k−1} (needs k ≥ 2). ŝ_k = ρ_k/(1 − ρ_k) · d_k if ρ_k < 0.9, else ŝ_k = ∞ (no E1 stop at that pass).
- e_est,k = ‖(7/1440) Δt⁵ N⁽⁴⁾‖ at u_k (e8_formulas.eest2_vec; steps ≥ 2 nodes 0, 0, −1, −2, −3 with N_{n−2}; first step
  nodes 0, 0, −1, −1, −2 with Ṅ_n from the start history; all N with this step's L). RAW estimate, no guard — exactly
  E14's E1. (The S2 guard e_g = max(e_raw, max of the last 3 steps' final e_raw, 1e-7‖G0‖) is computed and recorded per
  pass as the "guarded" estimate, but it does not enter the rule. Raw is the conservative choice: a small raw estimate
  only makes the E1 stop harder to reach.)
- Accept with clause "E1" at the first true-residual evaluation where ŝ_k ≤ 0.1 · e_est,k.
- Otherwise the ruled rule (E12 S0Ruling, verbatim logic) is the fail-safe, as in E14's replay: accept at ‖G‖ ≤
  1e-6‖G0‖ (clause S0_rel1e-6); floor = min ‖G_k‖ over the passes only, registered at the first stall (‖G_k‖ ≥
  0.9‖G_{k−1}‖); accept at ‖G‖ ≤ 10·floor only if floor ≤ 1e-3‖G0‖ (S0_floor_passes); a floor > 1e-3‖G0‖ FAILS the step
  (FAIL_floor_gt_1e-3); the pass cap (10) without acceptance FAILS the step (cap_hit); a non-finite iterate fails. A
  failed step ends the march. Inner cap 100 new vectors per pass (ends that inner solve only).
- Order: E1 is tested before the ruled clauses at each evaluation (as E14's replay).
- Heaters (item 2, the linear residual between true residuals): the true G (2 f) is evaluated when the linear residual
  meets the ruled threshold (as StepR) OR when the E1 test on the update norms passes with the latest available estimate
  (from the last true-residual evaluation; pass 0 uses the item-5 extrapolated slope). E1 is then confirmed with the fresh
  e_est at u_k. Implementation: the rule object's `rel` attribute, which StepR reads right after each inner solve to form
  its linear threshold, returns 1e300 when that E1 test passes (forcing the true evaluation); the 1e-6 clause itself uses
  the fixed 1e-6. Declared approximation: the E1 candidate test between true residuals uses the previous e_est (E14 data:
  e_est changes < 1 % between passes).
- Cost of the estimate: one extra exact-L history product per step (L u_{n−2}, or L f_n at the first step) counted in
  n_L; the products L u_n, L u_{n−1} that StepR already computes are reused (E12 make_s2_class cache).
- Implementation without editing E8/E10/E12: e12_gpu.make_step_classes (arm a / arm b) → e12_gpu.make_s2_class (e_est
  machinery) → StepE15 (a GCRO wrapper that records d_k; the rule swapped into StepR's module global S8.S0Rule).

### B2. Scheme under test = E12's configuration + the E1 stop (one change)
- Heaters: e10_reuse.StepR, items {1, 2, 3, 5}, τ_in 3e-2, 6c, chord at u_n (E12 arm a), cfg = e8_paths.cfg(NEW,
  tau_in=3e-2) (τ_P 1e-3, τ_CG,pred 1e-3, τ_CG 1e-3, restart 10, caps 10/100).
- Blast: StepR items {1}, τ_in 3e-3, 6c, chord rebuilt at the iterate every pass with the kept space cleared (E12 arm b).
- The only change vs E12 is the stop rule (ruled S0 → E1 with the ruled rule as fail-safe). The E12 comparison arm is
  E12 arm a on the heaters (the only heater arm) and E12 arm b on the blast (the same chord treatment; arm a is listed too).
- Diagnostics: StepR's uncounted diagnostic true-G evaluations (diag_true, item-5 pass-0 check) are kept exactly as in
  E12 (same algorithm), but their time is measured and SUBTRACTED from the E15 wall (column "wall s"); the raw wall and
  the diagnostic time are listed. E12's heater walls include these diagnostics (stated next to every E12 wall).

### B3. Step sizes, end times, errors (Run A)
- Same start states, h_RK3, K (T_end = t₀ + K h_RK3) as E12: weak heater K = 2700, strong heater K = 9000, blast 128³
  K = 200, blast 64³ K = 120 (read from E12 results/plan_<case>.json at run time).
- Ladders: weak heater {10, 20, 50, 90, 100}; strong heater {10, 20, 50, 90, 450}; blast 128³ and 64³ {1, 2}.
- Probe (heaters only, "plus a probe"): E12's bisection on the E12 grid (1–10; steps of 5 to 50; of 10 to 200; of 50 to
  1000), 20 new-scheme steps after the RK3 start interval. Pass = no failed step and ≥ 18 of 20 steps accepted by a
  converged clause (E1 or 1e-6) — the E12 criterion with "by 1e-6" widened to "by E1 or 1e-6", because E1 replaces
  1e-6 as the normal stop (declared). Early end at the first failed step or the third step not accepted by a converged
  clause. M_obs = the largest passing grid value.
- If M_obs does not divide K, the long march uses M_run = the largest grid value ≤ M_obs that divides K (declared, so
  that the march ends on the common end time). M_run joins the ladder if new.
- Start: u_{n−1} = the stored start state, u_n = RK3 at h_RK3 over the first interval (M substeps); interval 1 of every
  march is RK3. One untimed warm-up step precedes the march.
- Errors: scheme norm (per field RMS over every cell of x / max|u_ref,field|, then RMS over the 5 fields; no mask),
  against the stored E12 RK3 h/4 reference, at the intervals whose end lies on an E12 reference checkpoint (E12 plan "C"),
  thinned to ≤ 50 plus the first and last; T_end is always a checkpoint.
- Reference re-use check (entry REFCHK): recompute the h/4 and h/2 marches to the first E12 checkpoint from the stored
  start in the E15 job and compare with the stored files (bitwise equality and max relative difference); record the
  sha256 of every E12 reference file E15 reads (manifest). Re-use iff bitwise equal or max |Δ|/max|u| ≤ 1e-12 per field.
  If the check fails, E15 recomputes its own h/4 and h/2 references (entries REF4/REF2, stored in the E15 pool) and uses
  those.
- Certificate: d₁ = ‖u_{h/2} − u_{h/4}‖ (E12 REF2 rows, or E15's), d₂ = ‖u_h − u_{h/2}‖ (RK3 entry), observed p =
  log₂(d₂/d₁), e_ref = d₁/(2^p − 1) if p > 0.3 else d₁; a cell is reference-limited (RL) when e_ref > 0.1 × the error.

### B4. Run B (strong heater)
- RK3c|H1_128: RK3 at h_RK3 to 9000 h, instrumented f counter (traced per call, verified at run time), wall per interval
  end of every M, errors and observed order at the checkpoints (E12 run_rk3c logic).
- Split at τ_CG = 1e-6 (the E12 setting) on the ladder ∪ {1, 2, 5} (one substep per interval while M h ≤ its own max
  step, subdivided otherwise and flagged) and at its own max step (CFL 0.9 recomputed every step), instrumented (E12
  run_split / run_splitfree logic with τ_CG as a parameter).

### B5. Run C (fair split curve)
- Split at τ_CG = 1e-10 on: weak heater ladder ∪ {1, 2, 5} + own max; strong heater ladder ∪ {1, 2, 5} + own max;
  Taylor–Green 128³ {1, 2, 5, 10, 20} + own max. The 1e-6 curve: E12 entries (weak heater ladder, own max; Taylor–Green
  {2, 5, 10, 20}, own max) + E15 entries at the added Δt (weak heater {1, 2, 5}; Taylor–Green {1}) + Run B (strong
  heater). Choice: 1, 2 and 5 h are added on all three cases at both tolerances (cheap) rather than "as needed".
- Error vs Δt at T_end at both tolerances; local slopes log(e₂/e₁)/log(Δt₂/Δt₁) (Strang ⇒ 2).
- Cost-at-equal-error and error-at-equal-cost: log–log interpolation on each split curve (τ 1e-10 and τ 1e-6, ladder
  points + own max) at every new-scheme point (E15 final config on the heaters; E12 flow config on Taylor–Green, which E15
  does not rerun), in both cost columns. RK3 (one point) is listed separately as an equal-time comparison.

### B6. Run D (answer check)
- Cells: weak heater 128³ at 20 and 90 h_RK3, strong heater 128³ at 450 h_RK3, blast 128³ at 2 h_RK3; 10 steps each.
- Lockstep (E14 design): every step starts from the same history, carried by the tight answer. Tight solve = E14 code
  (e14_gpu.make_step_class, arm "T": true G, FD chord at u_n, target 1e-9‖G0‖, 50-pass cap, ends after 8 passes without
  a 10 % gain; answer = the iterate of smallest true ‖G‖; heaters items {1, 3}, blast items {1}, as E14). Run twice at
  steps 1 and 2 (run-to-run spread).
- Production = the E15 final-config step (B2) from the same history (heater item-5 memory from the tight answers' FD
  quotients, as E14).
- One-step error = ‖u_tight − u_RK3(h/2)‖ (RK3 at h_RK3/2 from the same u_n); RK3's own error (8/7)‖u_RK3(h) −
  u_RK3(h/2)‖ recorded.
- Criterion per step: ‖u − u_tight‖ ≤ 0.1 × one-step error. Scatter: min / median / max of the ratio over the 10 steps,
  and the tight spread / one-step error. A step is "not judgeable" if the tight spread > 0.1 × one-step error.

### B7. Cost columns (measured)
- f-count: RK3 = counted f calls (instrumented); split = counted f calls + f_heat calls × (t_fheat/t_f measured in the
  job) + 0.012 n_Lκ (CG iterations + 1 per solve, as returned by the CG); new scheme = n_f (counted) + 0.055 (n_L + the
  predictor's exact energy-row applications) + 0.012 n_Lκ, n_L including the 6c exact-L products and the E1 estimate's
  history product. Weights 0.055 and 0.012 as before; the job's measured t_L/t_f and t_Lκ/t_f are listed next to them.
  Raw counts in an appendix.
- Wall: plain seconds, L40S, after an untimed warm-up, device sync before every timer stop; diagnostics excluded (B2).
  t_f of every job is reported.

### B8. Jobs and safety
- Smoke first (job e15_smoke, 64³: weak heater 64³ at 10 h with a 2-step probe, blast 64³ at 2 h arm b, E12 smoke2
  references re-used through REFCHK, RK3c, split at both tolerances, a 2-step lockstep cell each). Writes
  results/SMOKE_PASS or SMOKE_FAIL. Case chains: afterok on the smoke AND the SMOKE_PASS marker.
- One chain per case (L40S, 6 h, guard 5 h, one successor at a time, generation cap 12, resumable, fresh process per
  entry, per-case atomic lock). Chains NEVER cancel any job (no scancel anywhere; test code/test_chain_rules.sh checks it
  and checks that --remaining counts unfinished gated work). A successor with nothing left exits at once.
- The chain that finds every case done submits the final CPU job (atomic marker) that builds report/E15_tables.md and
  report/plots on ORCD.
- float64 asserted (x64 on, stored references float64). No positivity clipping. E8/E10/E12/E14 code imported read-only;
  their in-memory output paths redirected; nothing written into their folders or pools.

## Part C. User order of 2026-10-08 ~17:25 EDT (binding): tight-CG split runs on both blast grids
- Add RK3 + split implicit heat with conduction τ_CG = 1e-10 on the blast, same start states, end times and h/4
  references as E12:
  - blast 128³ (Δx 1/128, h_RK3 = 1.0115e-3, t₀ = 0.5007576 → 0.7030576, 200 h_RK3): Δt = 1, 2, 5, 10 h_RK3 + own max;
  - blast 64³ (Δx 1/64, h_RK3 = 4.3337e-3, t₀ = 0.5020681 → 1.0221121, 120 h_RK3): Δt = 1, 2, 3, 5 h_RK3 + own max.
- Instrumented as B4/B5 (measured f calls; wall seconds). Error vs Δt at both tolerances (τ_CG 1e-6 = E12's SPLc/SPLFc
  entries; 1e-10 = E15). The blasts join the cost-at-equal-error / error-at-equal-cost readouts against the final
  config's blast points (E15 NEW at 1 and 2 h_RK3).
- Implementation: entries SPLc|B2_*|xM|t10 and SPLFc|B2_*|t10 added to the blast plans (a stale plan is rebuilt when its
  split list differs). They run in the blast chains after Run A and Run D entries, i.e. behind the current work; the
  blast chains had not started when the code was redeployed. Weak/strong-heater plans are unchanged.

## Part D. User order of 2026-10-08 ~17:35 EDT (binding): the full adopted configuration on Taylor–Green 128³
- Case/window: Taylor–Green 128³, Δx 1/128, h_RK3 = 1.0200e-4, t₀ = 1.2000250 → 1.240825 (400 h_RK3); same start,
  window and h/4 reference as E12 (REFCHK as B3).
- Ladder: Δt = 2, 5, 10 h_RK3 + a 20-step probe for M_obs (B3 rules: E12 grid, pass = no failed step and ≥ 18 by E1 or
  1e-6; M_run = largest grid value ≤ M_obs dividing 400).
- Scheme: adopted configuration with flow settings: 6c, GCRO(10) item 1, τ_in 3e-3, chord frozen at u_n (E12 arm a),
  E1 stop with the ruled floor fail-safe, caps 10/100. (Declared: this flow arm-a + E1 combination was not in the smoke;
  its pieces were — heater arm a + E1, flow item-1 settings, blast arm b + E1.)
- Compare: E12 cheap-variant Taylor–Green cells (arm a, 1e-6 ruled stop), RK3 at h (E12 RK3c), the split curves at
  τ_CG 1e-6 (E12) and 1e-10 (E15). Both cost columns, errors, stop clauses, passes, true ‖G‖/‖G0‖. Taylor–Green joins the
  equal-error readouts (E15 points and, separately, E12's points).
- Implementation: CASES TGVr_128 arm "a", ladder [2, 5, 10], probe on (entry PROBE|TGVr_128|a first, then the plan is
  rebuilt with Ms_new). Runs in the Taylor–Green chain, which had not started at the redeploy.

## Part E. Coordinator decision of 2026-10-08 ~18:25 EDT: diagnostic arm c on the heaters (declared, one change)
- Finding that triggered it (Run D, weak heater 128³): the final config fails the answer check, ‖u − u_tight‖ / one-step
  error = 2.6–7.1 at 20 h_RK3 (steps 2–10) and 3.1–3.9 at 90 h_RK3, every step stopped by E1 after 2–3 passes.
- Mechanism (from the step records): with reuse item 2 the passes between true residuals solve the SAME chord system
  further from the linear residual; their update d_k shrinks by ~τ_in regardless of the nonlinear error (strong heater
  10 h: d = 1.4e-4, 2.1e-8, 7.0e-8 while ‖G‖/‖G0‖ = 8e-4 at pass 2). So ρ_k = d_k/d_{k−1} measures the inner tolerance,
  not the outer contraction, and ŝ underestimates the solve error by orders of magnitude. E14 measured E1 with the true G
  at every pass (items {1, 3}), where ρ is the outer contraction.
- Arm c = the final config with reuse item 2 OFF (heater items 1+3+5, τ_in 3e-2, 6c, chord at u_n, E1 + ruled
  fail-safe). One change vs arm a. Entries NEW|<heater>|xM|c on the heater ladders (incl. M_run) and LOCK|<heater>|xM|c on
  the Run D cells. Listed before the split runs in the heater chains. Not a replacement of the adopted config: it
  tests whether E1 needs the true G at every pass.
