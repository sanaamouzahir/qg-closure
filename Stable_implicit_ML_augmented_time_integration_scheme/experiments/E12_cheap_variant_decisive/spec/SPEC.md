# E12 — decisive runs of the cheap variant with κ′ in the preconditioner

Written 2026-10-07 by the E12 coordinator. Part A is the user's request as handed over (verbatim). Part B lists the
concrete choices made to execute it. Where Part B deviates from Part A, it says so and why.

## Part A. Request (verbatim)

### What to run (user's words, binding)
"All the decisive runs with the cheap variant with κ′ in the preconditioner, at 10, 20 and 50 h_RK3, as well as the max Δt they can run at according to the theory (the cheap variant of the new scheme with κ′ in the preconditioner at its own CFL Δt). Next to these runs: RK3 run at its own CFL Δt with the wall time recorded every MΔt (to make the comparison fair); the same for RK3 with implicit heat at its own CFL Δt; and the error for each at every MΔt."

That is:
- our scheme takes one step of M·h_RK3;
- RK3 takes M steps of h_RK3, and we record its wall time and error;
- RK3 + implicit heat takes x steps of its own max Δt, and we record its wall time and error. Here x = (M·h_RK3) / Δt_split,max.

Also: "a record of the iteration stop criteria (tolerance) and all the tolerances involved."

### Cases
The decisive-run cases, all from the same stored start states as the deciding runs (e8_paths decide_entries):
1. Taylor–Green 128³.
2. Taylor–Green 64³.
3. Shocked blast 64³.
4. Shocked blast 128³.

### Scheme under test: "cheap variant + κ′"
- New scheme (implicit slope), option-B weights, the exact-L SBDF2 predictor (the converged answer is independent of it).
- κ′ preconditioner (6c).
- Reuse item 1 on these flow cases.
- τ_in = 3e-3.
- τ_CG = 1e-3.
- FD chord products, FD slope c = 1e-7.
- Production S0 stop rule and caps 10/100.

Exactly the step-C configuration for flow cases (E10). Verify against the E10 step-C code; record its sha in PROVENANCE.

Blast cases only: run TWO arms — (a) the cheap variant as above; (b) the same plus the chord matrix refreshed every pass (E8 chord_refresh). Declare this bundled choice in the spec. Everything else is one change at a time.

Do NOT change tolerances, caps or weights between marches. Do not fix the 10·floor stop-rule defect: it awaits the user's ruling. But log, for every step:
- which clause fired;
- the final ‖G‖/‖G0‖;
- whether the step would FAIL under the proposed fix (floor over passes only; accept on the floor only if floor ≤ 1e-3‖G0‖).

### Step sizes
For each case:
- M = 10, 20, 50.
- M_th = the theory limit of the new scheme. The scalar step is unconditionally stable (windows > 100), so the binding limit is the inner operator turning indefinite at y = 2√2.
  - M_th = 2√2 / max|Im z_N|, using the random/checkerboard Arnoldi values per h_RK3 (E9 Part A2.5): Taylor–Green 128³ 0.0401, blast 64³ 0.247, blast 128³ 0.124.
  - Taylor–Green 64³: 0.078 (E9 A3; residuals 2–28%).
  - Re-measure with the same Arnoldi on the GPU if cheap. State the values used.
  - If M_th coincides with 10/20/50, still list it separately.
- Run M = 20 and 50 even where they exceed M_th (e.g. blast 64³). Record the outcome.

End time:
- One common end time per case for all M and all methods: T_end = t₀ + 20·max(M used)·h_RK3, so the largest M gets ≥ 20 steps.
- If that is unaffordable (> ~6 GPU-h per case), reduce to ≥ 10 steps at the largest M and state it.

### Comparison methods (record wall time and error at every multiple of M·h_RK3)
- **RK3** at h_RK3 (its own CFL step), M substeps per interval.
- **RK3 + split implicit heat** (Strang: conduction Δt/2, RK3 flow Δt, conduction Δt/2; SDIRK2 L-stable, Jacobi-CG τ_CG = 1e-6), at its own max step = acoustic CFL 0.9 recomputed every step.
  - Per interval: ceil(x) equal substeps landing exactly on the interval end.
  - If x < 1 (its max step exceeds our step), ALSO run it once at its own max step to T_end and report the error at the common times its steps hit. Flag this.
  - Record x per interval.
- **Wall time:** measured per interval on the same GPU type (L40S) in the same job where possible. Also give t_f-normalised wall and the counted cost (n_f + 0.055 n_L + 0.012 n_Lk) for our scheme. RK3 counted = 3 per step.

### Error reference
- A fine RK3 reference at h_RK3/4, stored at every multiple of the smallest M·h_RK3 interval used.
- Certify it: compare with h_RK3/2 at the same times. Report the reference's own error estimate (state the observed order; do NOT assume p = 3 — earlier this was wrong; observed p was ≈1.5–2 on these cases).
- Require reference error ≤ 0.1 × the smallest error it is used to measure. Otherwise flag the cell "reference-limited".
- Error norm: the scheme norm (per-field RMS of x/max|u_n,field|, then RMS over the 5 fields; all cells, no mask). State the population.

### Outputs
- results/ JSON per run.
- report/E12_report.md. For each case × M, with the Δt in absolute units AND as M·h_RK3:
  - the full per-interval tables;
  - steps converged by 1e-6 / 10·floor / pass cap, and capped/stalled counts;
  - would-fail-under-fix counts;
  - wall per interval and counted;
  - errors of all three methods at every interval, plus cost-at-equal-error and error-at-equal-cost summaries after the full tables;
  - grid-scale energy E₄ per step;
  - min ρ, p, T.
- A "Tolerances and stop criteria" section listing EVERY tolerance: τ_P; τ_in; τ_CG of the preconditioner; the 6c correction; the S0 stop (1e-6 relative, 10·floor); caps (passes, inner); FGMRES restart; FD ε for the slope and chord; the predictor FGMRES/CG tolerances; split-heat τ_CG; reference settings.
- No pooled-only numbers. Field plots (slices of p, T, ρ at T_end for each method, imshow interpolation='gaussian', cmap='seismic' for differences) in report/plots/ as PNG.

(Binding operational rules — socket use, Slurm only, no JAX on the login node, sha-checked LF deploys, no deletions,
no commits, leave other jobs alone, smoke test first, reuse every f/L evaluation, no positivity clipping, float64,
one waiter, incident log, consistency before verdicts, plain-English style — are as handed over and are not repeated
here.)

## Part B. Concrete choices

### B1. Scheme under test, verified against the E10 step-C code
- Step class: `e10_reuse.StepR` (E10, sha eef2943b…da55), reuse variant "V1" = item 1 only (GCRO(10) with the Krylov
  space kept across restart cycles and passes of one step; no cross-step memory). This is `CONFIG.json`
  `per_case.TGVr = per_case.B2 = "V1"` of E10 `results/rerun_best2` (the step-C configuration).
- Preconditioner: `e10_prec.install("l6c")` → `e10_lev6.make_mheat` arm `("6c", "richardson", None)`: per factor
  (I − γΔt L), w0 = M_κ⁻¹ r, w = w0 + M_κ⁻¹(r − (I − γΔt L) w0), L = exact heat JVP at u_n (κ′ included), M_κ = the
  production frozen-κ energy-row Jacobi-CG at τ_CG = 1e-3. Five factors.
- Configuration dict: `e8_paths.cfg(e8_paths.NEW, tau_in=3e-3)` = {arm S0, pred exactL_pc, τ_P 1e-3, τ_CG,pred 1e-3,
  τ_in 3e-3, inner cap 100, pass cap 10, restart 10, τ_CG 1e-3}. Same as `CONFIG.json` `tau_in.TGVr = tau_in.B2 =
  0.003`.
- Weights: option B (`e8_weights`, sha f5d7a35c…b3fa), FD slope and chord ε = 1e-7(1 + ‖u‖₂)/‖·‖₂ (e8_step.EPS_C).
- The E10/E8 code on ORCD was sha-compared with the laptop copy at the probe of 2026-10-07 15:25 EDT: all equal.
- E12 code imports E8 and E10 read-only and never edits them.

### B2. Blast arm (b): chord refresh every pass (declared bundled choice)
- Arm (b) = arm (a) + the chord matrix A re-linearised at the current iterate u^k at the start of every pass,
  including pass 1 (u^P), exactly as E8 `chord_refresh = "every"`: J v = [f(u^k + ε v) − f(u^k)]/ε, f(u^k) reused from
  that pass's residual (no extra f). L (heat Jacobian at u_n) and the preconditioner are unchanged.
- Consequence for reuse item 1 (declared): the kept GCRO space satisfies A_old U = C; after a refresh it is no longer
  valid for the new A. Arm (b) therefore CLEARS the kept space at every refresh, so item 1 keeps vectors only across
  the restart cycles of one pass. This is a forced consequence of the bundled change, not an extra change.
- Implementation: a subclass of `StepR` whose FD product uses the chord point (as `e8_step.Step8.jfd_n`), and a GCRO
  wrapper that refreshes A and clears the kept space before each pass's solve.

### B3. Step sizes
- M_th = 2√2 / max|Im z_N| with the values handed over, ROUNDED DOWN to an integer so that every method lands exactly
  on the interval ends (RK3 takes M steps of h_RK3; the h/4 and h/2 references land on every interval end):

  | case | max|Im z_N| per h_RK3 (source) | 2√2 / value | M_th used |
  |---|---|---|---|
  | Taylor–Green 128³ | 0.0401 (E9 A2.5) | 70.53 | 70 |
  | Taylor–Green 64³ | 0.078 (E9 A3) | 36.26 | 36 |
  | shocked blast 64³ | 0.247 (E9 A2.5) | 11.45 | 11 |
  | shocked blast 128³ | 0.124 (E9 A2.5) | 22.81 | 22 |

- The Arnoldi is re-measured on the GPU at the start of each case's reference job (40 vectors, random seed 9001 and
  checkerboard + 1e-2 noise seed 9002, operator h_RK3 (J − J_heat) by FD products, as E9 A2.5). It is reported next to
  the values used; it does not change M_th after the fact (the runs are already queued).
- M used per case: {10, 20, 50, M_th}.

### B4. End time (deviation, declared)
- T_end must be a common multiple of every M used, so that the last interval of every M lands on T_end. The request's
  20·max(M)·h_RK3 is not a common multiple in three of the four cases. Choice: T_end = t₀ + K·h_RK3 with K the smallest
  common multiple of the M's that is ≥ 20·max(M):

  | case | M used | 20·max(M) | K (T_end = t₀ + K h_RK3) | steps at M = 10 / 20 / 50 / M_th |
  |---|---|---|---|---|
  | Taylor–Green 128³ | 10, 20, 50, 70 | 1400 | 1400 | 140 / 70 / 28 / 20 |
  | Taylor–Green 64³ | 10, 20, 36, 50 | 1000 | 1800 | 180 / 90 / 36 / 50 |
  | shocked blast 64³ | 10, 11, 20, 50 | 1000 | 1100 | 110 / 55 / 22 / 100 |
  | shocked blast 128³ | 10, 20, 22, 50 | 1000 | 1100 | 110 / 55 / 22 / 50 |

  (Last column order: M = 10, 20, 50, M_th.) Every largest-M march has ≥ 20 steps.
- Budget estimate (upper bound with every step at the caps): Taylor–Green 128³ ≈ 3 GPU-h, blast 128³ (two arms)
  ≈ 4 GPU-h, the 64³ cases < 1 GPU-h. Within the ~6 GPU-h per case limit; no reduction.

### B5. How the new scheme starts (as the deciding runs)
- u_{n−1} = the stored start state at t₀; u_n = RK3 at h_RK3 over the first interval (M substeps). So interval 1 of the
  new scheme IS RK3 at h_RK3 (its wall is recorded as "start interval, RK3") and the new scheme's own steps are
  intervals 2 … K/M. One untimed warm-up step (compilation) from the start history precedes the march and is
  discarded, as in E8.
- No positivity clipping anywhere. float64 throughout.

### B6. Comparison methods
- RK3 at h_RK3: marched in the reference job, in lockstep with the h/2 and h/4 marches, synchronised at every
  checkpoint; its wall is timed per segment (only its own RK3 steps inside the timer). Counted cost 3 per RK3 step.
- RK3 + split implicit heat: the E8 `run_SPLIT` building blocks copied verbatim (RK3 on f − f_heat, Strang
  conduction Δt/2 with two-stage L-stable SDIRK, γ = 1 − 1/√2, energy row, ρ and m frozen, κ frozen at the substep
  start, each stage one energy-row Jacobi-CG solve at τ_CG = 1e-6). Max step Δt_ac = 0.9·min Δx / max(|u_i| + c).
  Per interval of length M h_RK3: x = M h_RK3 / Δt_ac(u at the interval start), n = ceil(x) equal substeps. Before
  each substep Δt_ac is recomputed; if the substep exceeds it, the remaining part of the interval is re-divided into
  more equal substeps (so no substep exceeds the current max step; the count is recorded). Counted cost per substep
  3(1 + t_fheat/t_f) + 0.012 n_Lκ (E8 convention).
- Own-max-step run of the split method: always run once per case (cheap), Δt = Δt_ac recomputed every step, the last
  step clipped to T_end. Errors are reported at T_end and at any checkpoint its steps hit to 1e-12 relative. Flagged
  as relevant to every M where some interval had x < 1.

### B7. Reference
- RK3 at h_RK3/4 (stored, float64, on /orcd/pool/005/sanaamz/E12), h_RK3/2 and h_RK3 marched in lockstep from t₀;
  checkpoints = every multiple of 10 h_RK3 and of M_th h_RK3 up to T_end (covers every M used).
- At every checkpoint: d₁ = ‖u_{h/2} − u_{h/4}‖, d₂ = ‖u_h − u_{h/2}‖; observed order p = log₂(d₂/d₁); reference
  error estimate e_ref = d₁/(2^p − 1) when p > 0.3, else e_ref = d₁ (conservative; flagged).
- A cell (method, M, interval) is "reference-limited" when e_ref > 0.1 × the error it measures.
- Error norm: the scheme norm with the field scales of the reference state at that time,
  ‖x‖ = sqrt(mean over the 5 fields of mean over all cells of (x_field / max|u_ref,field|)²). Population: every cell of
  the periodic box, no mask, all five conserved fields. The same norm for all methods.

### B8. Stop-rule logging (no fix applied)
- Per step: the clause that fired (S0_rel1e-6 / S0_10x_floor / cap_hit / nonfinite), passes, inner iterations per pass,
  final ‖G‖/‖G0‖, the floor and floor/‖G0‖ as coded (includes ‖G0‖), capped/stalled flags as coded.
- Would-fail-under-the-proposed-fix: floor' = min(‖G_1‖ … ‖G_s‖) over passes only, s = the first stall pass
  (‖G_k‖ ≥ 0.9‖G_{k−1}‖); the step would be accepted iff ‖G_final‖ ≤ 1e-6‖G0‖, or (floor' exists, floor' ≤ 1e-3‖G0‖
  and ‖G_final‖ ≤ 10·floor'). Otherwise it is counted as would-fail. Computed post hoc on the recorded sequence; the
  march itself follows the coded rule unchanged.

### B9. Jobs
- One smoke job (Taylor–Green 64³ at 10×, 2 steps, arm (a); blast 64³ at 10×, 2 steps, arm (b); a 3-interval
  reference, split runs) must pass before the case chains run (Slurm afterok dependency + a pass marker).
- One chain per case (L40S, 6 h limit, one successor at a time, resumable, a fresh process per run). Runs of one case
  share a job where the time limit allows; job id and node are recorded per run. A new-scheme march checkpoints its
  history to the pool and resumes in the successor if the job's guard time is reached.

### B10. Cost reporting (user order received 2026-10-07 ~16:05 EDT; binding for every E12 table)
Every method and every interval gets exactly two cost columns:
1. **Theoretical cost in f evaluations (a count, not a timing).**
   - RK3: 3 per RK3 step, exactly.
   - RK3 + split heat: 3 per flow step + 0.012 per frozen-κ L application of the conduction CG solves
     (n_Lκ = CG iterations + one initial residual per solve; 4 solves per substep).
   - New scheme: n_f + 0.055 n_L + 0.012 n_Lκ, every iteration counted (passes × inner iterations × 2 FD products,
     residuals at 2 f each, predictor, exact-L applications inside the 6c preconditioner added to n_L).
   - Weights 0.055 (exact L) and 0.012 (frozen-κ L) as handed over; the same job's re-measured t_L/t_f and t_Lκ/t_f
     (Ctx timing) are reported next to them. Raw counts (n_f, n_L, n_Lκ, passes, inner iterations, CG iterations) go
     in an appendix.
2. **Plain measured wall time in seconds**, no t_f normalisation. All methods of a case run in the same Slurm job
   chain on L40S with the same code base; the job and node of every run are recorded. JIT compilation is excluded:
   every method does an untimed warm-up first (RK3 and the references: one step at each step size; split: one substep;
   new scheme: one full step from the start history).
The separate "wall in t_f" column is dropped. Both columns appear in the cost-at-equal-error and error-at-equal-cost
summaries. (No code change was needed: the runs already record the wall seconds and the raw counts.)

## Part C. User rulings and plan changes of 2026-10-07 ~16:15 EDT (binding; they REPLACE B3, B4, B8 and parts of B6, B7)

### C1. Stop rule (user ruling) — replaces B8
- Floor = min ‖G_k‖ over the passes only (never ‖G0‖), registered at the first stall (‖G_k‖ ≥ 0.9‖G_{k−1}‖ between
  consecutive true-residual evaluations).
- Accept: ‖G‖ ≤ 1e-6‖G0‖; or, once a floor is registered with floor ≤ 1e-3‖G0‖, ‖G‖ ≤ 10·floor.
- FAIL: a floor registered with floor > 1e-3‖G0‖ (the step fails at that pass); or the pass cap (10) reached without
  acceptance; or a non-finite iterate. A failed step ENDS the march; the failed step number and the reason are
  recorded. Caps unchanged (10 passes, 100 inner iterations; an inner-cap hit only ends that inner solve).
- Implemented by swapping the stop-rule class that e10_reuse.StepR resolves through its module global (no E8/E10
  file is edited).

### C2. M_th arm dropped; 20-step probe M_obs (run BEFORE the long marches)
- Per case (and per blast arm): bisection on M. Criterion for a pass: 20 new-scheme steps from the stored start
  (after the RK3 start interval), ≥ 18 of them (90%) accepted by the 1e-6 clause, and no failed step. A probe march
  ends early at the first failed step or at the third step not accepted by the 1e-6 clause.
- Search grid (declared resolution): integers 1–10; multiples of 5 up to 50; of 10 up to 200; of 50 up to 1000.
  Start at the largest ladder M; double (snapped up to the grid) while passing, halve while failing; then bisect on
  the grid between the largest pass and the smallest fail. M_obs = the largest passing grid value (none if M = 1
  fails). Cap 1000.

### C3. Cases, ladders, configurations (heaters first)
| case | M ladder | configuration |
|---|---|---|
| weak heater 128³ | 10, 20, 50, 100 + M_obs | heater cheap: reuse items 1+2+3+5, τ_in 3e-2, 6c |
| strong heater 128³ | 10, 20, 50, 90 + M_obs | heater cheap: reuse items 1+2+3+5, τ_in 3e-2, 6c |
| Taylor–Green 128³ | 2, 5, 10, 20 + M_obs | flow cheap: item 1, τ_in 3e-3, 6c |
| Taylor–Green 64³ | 1, 2, 5 + M_obs | flow cheap |
| shocked blast 64³ | 1, 2, 3, 5 + M_obs(arm) | flow cheap; arms a and b (b = + chord rebuild every pass) |
| shocked blast 128³ | 1, 2, 5, 10 + M_obs(arm) | flow cheap; arms a and b |
The heater configuration is E10 CONFIG.json per_case Q1a = H1 = "V1235", tau_in 0.03, prec l6c. Item 5 carries the
stored FD quotients across steps (initialised from the start history, as E10).

### C4. End time — replaces B4
- One common end time per case: T_end = t₀ + K h_RK3 with K the smallest common multiple of every M used (ladder ∪
  M_obs of every arm) that is ≥ 20 × max(ladder ∪ M_obs). (The grid of C2 keeps K moderate.)
- Affordability: if the reference ladder (h/4, h/2, h: 21 K f) would exceed ~4 GPU-h, K drops to the smallest common
  multiple ≥ 10 × max (stated in the report).
- Errors are recorded at every interval for M with ≤ 50 intervals; otherwise at every s-th interval (s = ceil(n/50))
  plus the last (declared sampling, to bound reference storage); wall time and the f-count are recorded at EVERY
  interval.

### C5. Split method on the same ladder — replaces part of B6
- RK3 + split implicit heat runs on every M of the case (ladder ∪ M_obs) whose M h_RK3 ≤ its own max step at t₀
  (one substep per interval; if a later interval has x > 1 it is subdivided and flagged), AND once at its own max
  step to T_end. Cost–error curves per method; cost-at-equal-error and error-at-equal-cost by log-log interpolation on
  the curves, in both cost columns.

### C6. Reference — replaces part of B7
- Three separate resumable entries: h/4 (stored at the error checkpoints), h/2 (stored at the same checkpoints; d₁ =
  ‖u_{h/2} − u_{h/4}‖), h (= the RK3 comparison method, timed; d₂ = ‖u_h − u_{h/2}‖, error ‖u_h − u_{h/4}‖).
- Observed order p = log₂(d₂/d₁) per checkpoint, never p = 3; e_ref = d₁/(2^p − 1) (p > 0.3), else d₁.
- Margin e_ref / error per case, per M and per interval; "reference-limited" if > 0.1. The strong heater at M = 10
  (errors ≈ 3e-10) is flagged for attention in the report whatever the margin.

### C7. Heater preconditioner test arms past the cap
- Weak heater 128³ at the first probed M where a 6c step capped (pass cap or inner cap); 200 if none (Track D-6c).
- 10 steps, lockstep: 6c (marches) vs (a) 6c with a second exact-L Richardson correction per factor; (b) 6c with the
  δρ, δm → δT coupling inside the CG factor (right side z_E + γΔt·L_κ[δT(δρ, δm)], as the predictor's energy-row
  reduction; same scalar CG). One change each. Compared: passes, inner iterations, stop clauses, cost, and the
  answer check |u_arm − u_6c| ≤ 0.1 × the 6c one-step error (RK3 at h_RK3 over Δt from the same u_n).

### C8. Priority and jobs
- Priority: heaters (probe, test arms, reference, RK3, split ladder, new-scheme ladder), then Taylor–Green, then the
  blast. One resumable chain per case.

## Part D. User decision of 2026-10-07 evening (binding): repaired-S2 arm on the heaters
- The ruled stop rule (C1) stays for every E12 march; no running or queued march is changed.
- EXTRA arm, weak heater 128³ and strong heater 128³ only, same M ladder (ladder ∪ M_obs), end time and reference,
  same heater cheap configuration (items 1+2+3+5, τ_in 3e-2, 6c). Entry ids NEWS2|case|xM|a.
- Repaired S2 stop: accept when ‖G‖ ≤ max(0.1·e_g, floor_S2).
  - e_raw = ‖(7/1440) Δt⁵ N⁽⁴⁾‖ (scheme norm) from the divided differences of stored N and Ṅ (FULL_REPORT §0.2;
    e8_formulas.eest2_vec): steps ≥ 2 nodes 0, 0, −1, −2, −3; first step nodes 0, 0, −1, −1, −2 with Ṅ_n from the start
    history. All N with this step's L. Evaluated at every true-residual evaluation (pass 0: with the item-5 extrapolated
    slope).
  - Guard against WENO-switching noise: e_g = max(e_raw, max of the final e_raw of the last 3 accepted steps,
    1e-7‖G0‖). Raw and guarded values recorded per pass and per step.
  - floor_S2 = 10 × the ruled pass floor (min ‖G_k‖ over the passes only, registered at the first stall; never ‖G0‖).
  - Fail-safe: accepting on the floor term with floor > 1e-3‖G0‖ FAILS the step. The pass cap fails the step. A failed
    step ends the march. (No separate 1e-6 clause in this arm.)
  - StepR's linear-residual threshold (item 2) follows the same rule: max(0.1·e_g, 10·floor).
  - Reuse: the history products L u_n, L u_{n−1} already computed by the step are reused (cached); the one extra history
    product (L u_{n−2}, or L f_n at the first step) is counted in n_L.
- Recorded per step: clause, passes, final ‖G‖/‖G0‖, e_raw and e_g, f-count and wall seconds, error vs the h/4
  reference. Reported next to the ruled-rule arm with error and cost ratios per M (at the last common error checkpoint).
- Smoke first (weak heater 64³, inside the smoke2 plan, job e12_smoke3). The S2 entries are listed for the case chains
  only once results/SMOKE3_PASS exists; heater chains that have already finished are resubmitted after it, at the same
  priority (i.e. after the main heater marches).

## Part E. User order (binding): every cost is MEASURED
- f-evaluation column = counted calls, never the formula:
  - RK3 (entry RK3c) and the new scheme's start interval: f is wrapped by an instrumented counter; the invocations
    per jitted step are counted while it is traced, multiplied by the number of executed steps, and verified at run
    time with a jax.debug.callback counter in every f call (outside every timer). Boundaries, limiter passes and the
    heater source are inside f (JAX-Fluids residual); a fixed-step RK3 has no dt computation.
  - Split (entries SPLc, SPLFc): f and f_heat calls of the flow step counted the same way; CG iterations as returned
    by the CG; per substep the dt computations, conduction half steps, energy-row builds and CG solves are counted and
    listed. f-count = n_f + n_fheat × (t_fheat/t_f measured in the job) + 0.012 n_Lκ.
  - New scheme: n_f counted by the step's own f wrapper (each call one jitted f execution), n_L by the L counter
    (plus the 6c preconditioner's exact-L products), n_Lκ = CG iterations + one initial residual per solve, plus the
    predictor's exact energy-row operator applications (now counted as exact-L, listed separately).
- Wall column = elapsed seconds per interval in the same job, after a warm-up, block_until_ready before every timer
  stop. The RK3 wall per step, t_f measured in that job and their ratio are reported.
- The formula-count entries RK3 / SPL / SPLF of the weak heater recorded before this order are kept on disk as
  superseded; the instrumented entries replace them in every table.
