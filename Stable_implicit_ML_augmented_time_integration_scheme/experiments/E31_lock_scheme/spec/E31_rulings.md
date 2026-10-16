# E31 — Sanaa's rulings

Rulings recorded here supersede the cited lines of `spec/E31_spec.md`. The spec itself is Sanaa's verbatim text and is not edited.

## Rulings 2026-10-12 (Sanaa) — supersede the cited spec lines

### 1. Hermite start (supersedes §5.4's "within 2 % of the oracle" for the Hermite candidate, and the §5.2 1D check "within 1 % of the oracle start")
**Accepted.** The 1 %-of-oracle rule is wrong for a one-step start: the oracle has zero start error, and any one-step method of order 4 must commit one local error O(Δt⁵).
- Measured: the Hermite start's local error is 0.22–0.44 of a regular step's local error (theory: (1/720)/(7/1440) = 2/7 = 0.29).
- Its relative share grows ∝ Δt: 0.3 % at M = 2, 14 % at M = 16 with nine steps.

**New rule:**
- (i) the excess over the oracle scales as Δt⁵ (measured: yes);
- (ii) it is at most one regular step's local error (measured: 0.22–0.44);
- (iii) the 3D Stage-1 tables decide against ts1 / ts2 / ramp.

The oracle comparison stays as a measurement, not pass/fail.

### 2. pe_pfloor quartic numerators (note to §8.2)
**Keep as derived; do not change P.** The 1.0e-3 shift of the x = 0 values (vs 1/120, 8/15, 7/60, 11/24, −1/15) is the price of quartic exactness from a P with P/E − eˣ = O(x⁵): the numerators absorb the x⁵ defect. Order (cubic exactness) is intact on both sets. Changing P to degree 5 would reopen the P-floor optimisation and Stage 2. If Stage 2 picks pe_run (values match exactly), the question disappears.
**Record:** the x = 0 numerator values of pe_pfloor are shifted by 1.0e-3 from (1/120, 8/15, 7/60, 11/24, −1/15).

### 3. Blend θ (amends §8.3)
θ = 0.7 is too close to its stability edge for production: θ* = 0.7193 (pe_pfloor), 0.7143 = 5/7 (pe_run); margin 0.014–0.019.
**Stage 4 carries θ = 0.6 AND θ = 0.7 side by side on every case**, with the ρ-map margin (θ* − θ) printed next to each. θ = 0.6 keeps about three quarters of the gain with margin 0.11–0.12.

### 4. Complex solves (§6.3, B2b) — closed by the prep lane
COCG in complex arithmetic is the cheapest form: 7 / 13 / 17–19 iterations, vs 9–29 for the GMRES form and 21–103 for MINRES, at equal cost per iteration at τ 1e-3. So pe_pfloor's extra heat-block cost vs pe_run is intrinsic to two complex pole pairs, not an implementation handicap; pe_run's 12–25 % wall advantage is a real property of the set. The GPU timings (prep job) only put numbers on it.

## Rulings 2026-10-12, ~16:50 EDT (Sanaa, relayed by the coordinator; recorded by lane R)

### 5. Oracle states for every rung (Stage 0 references; feeds Stage 1)
Every Stage-0 reference saves its state at t0 and at t0 + M·Δt_RK3 for every rung M of the case's ladder (Δt_cond on the hot bump). The runner's oracle-start mode (Stage 1 comparator, spec §5.2) reads exactly these two states: history u(t0), u(t0 + Δt) and their f, march from t0 + Δt.

### 6. Two extra columns per Stage-1 cell
Every Stage-1 table carries, per cell (case, reconstruction, start, M):
- r = e_cand / e_oracle (errors at the common end time);
- p_start = log2[(e_cand − e_oracle)|_{2M} / (e_cand − e_oracle)|_{M}]; where the next rung is not 2M, p_start = ln(ratio)/ln(M2/M1), labelled with the pair used.

## Orders 2026-10-12, ~18:40 EDT (Sanaa, relayed by the coordinator; recorded by lane R)

### 7. Step-size reset audit of the runner (before any Taylor–Green 128³ 120× failure is recorded)
Verify by code reading AND an instrumented check that every Δt-dependent piece of state is reset at every change of step size (between ramp steps; at the end of the ramp when the march switches to Δt): GCRO kept space (U, C); stored slope products / quotients of item 5 and the slope extrapolation; the history N_n, N_{n−1} re-formed with the new L and x = Δt L; the weight polynomials at the new x; heat-block factor caches; E1's e_est / divided-difference history and the floor state. Each logged with file:line and its reset point. A missing reset is a runner defect: fix, log the incident, rerun every affected cell (incl. Taylor–Green 128³ 120× and WENO5-Z Kelvin–Helmholtz lowest stiffness 10×).

### 8. Scheme-order columns of Table B: converged solve replaces the tight target
The tight mode's ‖G‖ ≤ 1e-9‖G⁰‖ target (unreachable: FD-slope floor) is replaced by the E27 O2 "dconv" rule: accept when ‖δ_k‖ ≤ 1e-12 (scheme norm), or when stalled with ‖δ_k‖ ≤ 1e-9 and ‖δ_k‖ ≥ 0.5‖δ_{k−1}‖; cap 50 passes. Runner mode `--solve conv` (id suffix `+conv`). Old tight cells superseded (quarantined, not deleted); lanes S and K rerun their M = 2, 5, 10 cells with it.

## Rulings 2026-10-12, ~19:45 EDT (Sanaa, on the v2.2 runner audit; relayed by the coordinator; recorded by lane R). Spec v2.3 will fold them in; the spec file is not edited here.

### 9. No predictor switch inside the ramp
SBDF2 stays on ramp steps. Reasoning: the ramp nodes are t0, t0+h_r, t0+2h_r, t0+4h_r, …, so every ramp step's history node is t0 at a spacing equal to that step; SBDF2's 4/3·u_n − 1/3·u_{n−1} and 2N_n − N_{n−1} are therefore correctly spaced. The v2.2 implicit-Euler clause targeted a defect this runner does not have. RAMP_PREDICTOR stays off by default (code kept, unused). No deviation, no rerun.

### 10. The Taylor node in e_est on the first ramp step: keep as coded
Rule (iii) (first-step fallback as coded) wins; rule (ii) is withdrawn. Reasoning: the first step's error is dominated by the ts1 history defect δ = −½h_r²N̈, which puts h_r³‖N̈‖/96 into u_1; the same δ enters the fourth divided difference with weight 1/(4h_r⁴), giving e_est ≈ (7/480)h_r³‖N̈‖ = 1.4 × the committed error — the honest estimate (verified by the coordinator).

### 11. The coded e_est is kept on every step
Its data are equally spaced by the ramp's construction, so the uniform formula is exact; v2.2's "five most recent accepted nodes" mis-described the estimator. Bit-identity preserved. (The "no f / wall added" conflict of v2.2 is moot under ruling 9.)

## Rulings 2026-10-13, ~12:30 EDT (Sanaa: Stage 0 signed off and approved; relayed by the coordinator; recorded by lane R)

### 12. Stage 0 signed off
Stage 0 is signed off. Addenda: the ramp re-check of §4.3(b) for lanes R and K, the Taylor–Green 64³ 5× flag explained, and per-step and acoustic-CFL columns in the generated tables. Lane R's parts are done; lanes K and S owe theirs.

### 13. Reconstruction locked: linear upwind-5 on every case
Locked by elimination. WENO5-Z stays as an arm, but with no FD-product ladders: one exact-JVP confirmation cell only, the shocked cloud at 1× with WENO5-Z (lane K).

### 14. WENO5-Z Kelvin–Helmholtz references: robustness-only for now
The Δt_RK3/8 references are run anyway (lane DS), so the error bar exists when an exact-product arm runs.

### 15. Complex-solve GPU timing job skipped
§6.3 is closed on the laptop counts; Stage 2's C1 wall is the measurement that matters.

### 16. Stage 1 launched
Oracle converged cells first. With Stage 0 signed off, the "provisional" label is dropped for new Stage-1/2 cells. Existing provisional cells with an identical configuration count as Stage-1/2 cells.

### 17. Slope ε under suspicion for the order deficit
Noted; no arm yet.

## Ruling 2026-10-14 (Sanaa; relayed by the coordinator; recorded by the Opus code lane). The spec file is not edited here.

### 18. Stage 1 as trimmed, on the exact-product base
"Stage 1 runs as trimmed, E31 2.4 §5.0, on the exact-product base (E36 §1): accuracy block = Taylor–Green P3 64³, hot bump 64³, slab 64³, full ladders; cost block = Taylor–Green 128³ at 120× and 200×, Kelvin–Helmholtz largest Mach at 100× and 173×. Candidates: ramp (default), Hermite one-step + ramp fallback, ts2, two Hermite half-steps (new arm — Opus writes it with the §5.2 machine checks logged before hand-over), oracle as comparator. If the laptop clause was not a size effect, replace the half-step arm by the arm that addresses the clause and say so before launching. Reading rule §5.4. The exact-base full Stage-1 chain is stopped; the oracle cells already in are kept."

## Rulings 2026-10-14, evening (Sanaa; relayed by the coordinator; recorded by the Opus code lane, WINS). The spec file is not edited here.

### 19. Cheap wins across every case before Stage 1 — approved
"Run E1 factor 1 (and 0.3) and the FFT heat preconditioner across every case on the GPU, on the exact base, before Stage 1. They're the only candidates that could lock."

### 20. Item 5 — approved
"Drop item 5"

### 21. Chord-kept arm — approved
"Leave the chord-kept arm as superseded"

### 22. Block orthogonalisation
Parked until after Stage 1.

### 23. Start
Start to use: Ramp.

### 24. Placement on the GPU
These runs launch on GPU for all cases, alongside the WENO fix options on the WENO-needing cases and the spatial convergence checks. Spatial convergence checks have priority over the WENO fixes.

### 25. Pre-Stage-1 base and FD-equivalent accounting
"Before stage 1: the convergence checks, weno fixes, and adding the approved cheap wins to the scheme (which becomes our new base scheme), with exact products and measuring the wall time and f calls /3 since jvp costs 3 f instead of 1 [for] fd. … Once the pre stage 1 runs complete and their results [are] approved > move to stage 1 with that locked scheme and continue evaluating results and add-ons."
- Coordinator's reading (to be corrected by Sanaa if wrong): every JVP tangent counts as ONE FD-equivalent f; the JVP wall share is divided by 3. Implemented (WINS lane) as f_eq3 = f_true + n_tan and W_eq3 = W_true - n_tan t_tan + n_tan t_tan / 3, with t_tan the cell's own measured median tangent wall (11 interleaved timings, same GPU). Raw and FD-equivalent columns are both reported.
- Lock rule (unchanged): a win joins the new base only if it wins on every case. New base = locked scheme + exact products + locked wins + the WENO fix (once approved).

## Rulings 2026-10-14 (Sanaa, binding; relayed by the coordinator; recorded by the Opus code lane, WRES). The spec file is not edited here.

### 26. (R-a) Locked base with exact products, wall as if FD
"Adopt the full locked scheme with the exact products, but the wall time measured as if we had used FD." The exact-product base (+e36) is the locked base. Every table reports wall time as FD-equivalent (the existing FD-eq columns).

### 27. (R-b) WENO first, before Stage 1
"We have to fix the WENO issue before Stage 1: the residual trial, the spatial convergence tests, and the frozen-weight tests go first." The spatial test (cloud at 128³) is already being launched by another lane.

### 28. Reconstruction during the WENO fix; FD-equivalent accounting (14 Oct, late)
"Yes weno gets fixed and in the meantime the cases approved with linear weight run with that with the pre stage 1 fixes and once weno is fixed it gets the same pre stage1 addons. So everything but the cloud blast slab and weak heater must get weno fixed for them or convergence fixed if the issue comes from that, the rest gets linear weights. Everybody gets exact products, but the wall and f count should count as if we had FD not exact JVP."
- Coordinator's application: pre-Stage-1 runs use linear upwind-5 on every case (`+e36+lin` on cloud, blast, slab, weak heater); the WENO5-Z versions of those four get the same add-ons once the WENO fix is approved (held queue). Accounting = the E36 §3 FD-equivalent rule already coded (`e36_accounting` / `fd_equiv`: the family's FD f-law on the run's own n_p, n_K; wall with the tangents' time replaced by FD-f time). This SUPERSEDES the coordinator's earlier reading under ruling 25 ("one tangent = one f, tangent wall / 3"), which is withdrawn.

## Autonomous Opus verdicts 2026-10-15 ~13:30 EDT (pre-Stage-1 items; overnight orders 2026-10-14 criteria 1a/1b/1c). Not Sanaa rulings: judge decisions under the orders' delegation, Sanaa may overturn any. Full per-cell tables: report/PRES1_LANDED_20261015.md.

### 29. Pre-Stage-1 verdicts
Consistency checks first (L003):
- identity n7/n8/n9/n21 = 5.218646823913908e-9 / 5.344722958653048e-9 / 5.484508254404822e-9;
- in-run vs offline scoring agree (weak heater 400x Hermite: 6.08e-5 vs 6.0785e-5);
- WINS 90 recorded + 23 missing = 113 queued (124 = 90 + 34 base cells);
- cloud WENO5-Z 50x / 100x bit-identical last-good error 1.8629e-4 at unit 100, explained by the fixed 6.25-unit ramp (same node sequence).
- No contradiction, no STOP.

- **(a) WENO fix, criterion 1c (APPROVED only if the previously failing WENO5-Z rungs complete AND the worst ratio vs live WENO5-Z over common saved units is <= 1.10):**
  - **APPROVED arm = `+fwr_fix`** (weights frozen from the predictor + one live-weight correction pass) on:
    - shocked cloud 64^3, 1x/2x/5x/10x: ratios 1.011 / 0.999 / 1.031 / 1.083; FD-eq f 9241 / 4645 / 2301 / 1217, raw f 2407 / 1207 / 487 / 247;
    - blast 64^3, 1x/2x/5x: ratios 1.053 / 1.055 / 1.034; end errors vs the WENO5-Z ref 5.73e-6 / 3.87e-5 / 2.66e-4;
    - slab 64^3, 10x: ratio 1.013, on one common unit; end error 5.24e-4.
  - **REJECTED on the weak heater 128^3:**
    - every arm fails 1c. fwr_fix completes 400x ext (9/9 steps, err 2.59e-4 at 4000), but is 3.553x worse than live WENO5-Z at unit 1600 (2.1645e-4 vs 6.0913e-5);
    - the excess arises at the first regular step;
    - the weak heater keeps linear upwind-5, and its WENO5-Z version stays held.
  - All other arms (fwr_p, fwr_n, sweno6, sweno4) fail 1c everywhere: ratios 2-8600x, or rungs still failing.
  - **Coverage limit:** the approval holds only on the tested rungs. Untested and still failing live: cloud 20-100x, blast 10/20x, slab 20/32/50x, weak heater 540-900x.
  - **Cost of the fix:** about 1.5x FD-eq f per step vs live WENO5-Z where both ran (cloud 1x 23.2 vs 16.0; blast 1x 23.8 vs 15.9).
- **(b) Cloud 128^3 grid check, criterion 1a: documented; RESOLUTION-LIMITED, not a clean PASS.**
  - dx_diff 20/20 rows, restriction identity 3.5e-16.
  - d = R(u_128) - u_64: scheme norm 5.6e-3 to 9.9e-3 (linear) / 4.8e-3 to 7.2e-3 (WENO5-Z). Per variable: transverse momenta 16-25 %, density 2.3-3.4 %, energy 2.4-5.8 %.
  - d is already 5.8e-3 at t0 (independent 128^3 spin-up) and does not grow.
  - d exceeds our temporal error at every completing 64^3 rung: 8.6-12x at the 62x ceiling (8.26e-4), up to 7.9e6x at 1x.
  - The grid moves the ceiling in step-ratio units: 75x fails at 64^3 and completes at 128^3 (7.23e-5).
  - **The cloud's WENO fix is "WENO residual", not "resolution":** live WENO5-Z still fails at 128^3 (1x step 863/1761, 2x 712/880, 5x 27/351, cap_hit). The finer grid delays the failure but does not cure it.
  - Meaning: cloud 64^3 numbers are time-integration error vs the same-grid reference, never PDE error.
  - No Stage-1 effect (the cloud is not in the trimmed Stage 1). A later cloud stage runs at 128^3 or labels it.
- **(c) Taylor-Green late window 64^3/128^3 grid check: PASS (provisional), confirmed from dx_diff_TGVL.json.**
  - Scheme norm 9.6e-4 to 1.44e-3, monotone; per variable <= 8.4e-3; 97-145x our 64^3 ceiling error 9.94e-6.
  - Provisional because:
    - only units 0-300 of the 600-unit 64^3 extended window are covered (the ceiling ends at unit 588);
    - there are no paired scheme cells across the grids;
    - the 128^3 verdict is inferred (no 256^3);
    - the state-admission re-check is deployed, not submitted.
- **(d) Cheap wins, criterion 1b: NO switch locks.** The Stage-1 base gains none.
  - e1f1: LOSS on TGV P3 64^3 (150x fails at its last step; the base completes), TGV late 64^3 (98x error 1.18x) and KH lowest stiffness.
  - e1f03: LOSS on TGV P3 64^3 (150x fails), TGV late 64^3 (98x error 1.13x), KH lowest stiffness and the hot bump.
  - fftpc: LOSS on 9 cases, e.g. heaters at FD-eq wall 1.20-1.26x and TGV P3 150x fails. It wins only on Taylor-Green late.
  - The TGVm_64 10x FD-eq wall ratios 0.686 / 0.732 / 1.056 are confirmed.
  - The 23 missing cells (ceilings: the WINS successor job never ran) cannot change any lock verdict.
  - The judge printed PENDING because wins_tables.py ranked PENDING above a recorded LOSS. This is a judge precedence defect, not a data contradiction. It is fixed in this commit (unit 6/6, judge unit 20/20); the per-cell verdicts are unchanged.
- **(e) Stage 1:**
  - **READY:** Taylor-Green P3 64^3 (accuracy), KH largest Mach 64^3 (cost reading; accuracy columns provisional until the KH dx difference lands), Taylor-Green 128^3 (cost), slab 64^3 linear (accuracy).
  - **HOLD:** slab 64^3 WENO5-Z + fwr_fix. The judge says weno-ready; this verdict overrides it, because the fix is verified at 10x only while its Stage-1 queue includes 20/32/50x. Run the three fwr_fix cells at 20/32/50x first.
  - **NOT READY:** hot bump 64^3. Its only open item is the grid check (DXA refs deployed, not submitted); the orders put convergence checks first, so wait, and launch on a pass.
  - Base: exact products, FD-eq accounting, linear upwind-5, ramp start, no wins. WENO5-Z versions: + fwr_fix on the cloud, blast and slab within the verified rungs.
  - Queues regenerated by s1_percase.py --from-verdicts. Nothing launched.
- **(f) Addendum on Sanaa's two analysis requirements for the cheap wins** (report §4A / §4B):
  - The 0.686x headline is Taylor-Green P3 **64^3**, rung 10. Its equal-error ratio is 0.688.
  - At equal error (log-log interpolation along the factor-0.1 ladder, no extrapolation) every same-rung verdict stands. TGV late 98x has no equal-error point: the E1 errors 1.17e-5 / 1.12e-5 exceed every completing factor-0.1 cell. On the slab the error is non-monotone in M, so the same-rung ratio is the meaningful one.
  - Heaters: E1 is not the binding test. At acceptance s_hat/e_est = 1e-2 to 1e-4, and G/G0 at acceptance and the errors are identical at factors 0.1 / 0.3 / 1.
  - Strong heater, sum(e_est)/error = 1.28 / 0.62 / 0.48 at 90 / 450 / 2250x: e_est mildly under-estimates (~2x) at large dt, with >= 100x margin to the factor.
  - Strong heater observed order at factor 0.1: p = 0.98 / 1.00 / 1.02 / 1.00 (10-450x) and 1.06 / 0.93 / 0.67 (1000-2600x), i.e. first order already (the ruling-17 order deficit). At factors 0.3 / 1 there is only one pair, 90->450, p = 0.998 = base.
  - WINS lacks the rungs to fit an order at the loosened factors. Queue written, NOT launched: `code/queue_R_wins_h1order.txt` (sha256 8fbd1814..., identity n23, 14 cells, dry run 0 refused).
  - FFT PC: heat-block (M^-1) share of the wall is 21-55 % on heaters, 23-47 % elsewhere. Heater CG per M^-1: Jacobi -> FFT 83.6 -> 81.6 and 169.5 -> 154.8 (strong), 73.3 -> 73.1 and 89.6 -> 88.5 (weak). FFT loses on the heaters (wall 1.20-1.26), so the preconditioner is not the remedy and the heater-cost hypothesis (item 1) is wrong as tested. It wins only on Taylor-Green late, so a per-family switch is not justified either.
  - **PROPOSED RULING for Sanaa (not locked):** keep Jacobi; optionally allow FFT as a per-case switch on near-uniform-conductivity cases with Jacobi CG > ~40 per M^-1; close the heaters with the missing 2250x / 400x cells.

## Sanaa ruling 2026-10-15 ~18:00 — cost reporting
- Sanaa (verbatim): "I still think in terms of the counts it should always have a per f count option and then plain wall time (experiment)"
- **Coordinator's reading (not Sanaa's words):** every cost table reports (1) the function-evaluation count f per cell, the machine-independent cost, with the FD-equivalent f available as an option beside it; and (2) the plain measured wall time of the experiment, not re-priced. The FD-equivalent re-priced wall (E36 §3) is no longer the headline.
- Evidence: experiments/GPU_DISCREPANCIES_20261015.md shows the FD-equivalent wall magnifies wall noise by about 1.2–1.8x and flips cheap-wins labels.
- Supersedes the 2026-10-14 FD-equivalent-headline ruling for wall time; pending Sanaa's confirmation of this reading.
- Confirmed by Sanaa 2026-10-15 ~18:00 ('Yes')

## Sanaa ruling 2026-10-15 ~19:00 — denominator direction
- The A-stable degree-5 Remez refit (pe_x3r, X3 items 3+2b, error 2.48e-4) is SHELVED: not locked, and not kept as an insurance arm.
- The target denominator is E_deg3 (cubic, e = −1/32, E = [1, −11/16, 5/24, −1/32]; 3 solves; A-stable in L; sum-stable on the whole closed left half-plane by Theorem D‴), decided by the hot-bump queue (job 26002023).
- If E_deg3 fails on transients, the fallbacks are the degree-4 two-real-pole candidate (fit 8.2e-3, A-stable) or the locked E. Not the refit.
- Sanaa's words: "yes i agree with your recomendation".
- Sanaa 2026-10-15 ~19:10 ("agreed"): X3 item 2a ORCD spectrum job (x3_spectrum.slurm, ~1.5 GPU-h; weak heater + fine-grid growth modes) is HELD, not launched. Run it only if the hot bump (job 26002023) rejects E_deg3 and the locked E is kept; drop it if E_deg3 is adopted.

## Sanaa ruling 2026-10-15 ~19:35 — X4 strong-heater ladders and Taylor–Green P9 approved (after the running jobs)
- Sanaa (verbatim): "i mean since i am going to leave, this cna go after the currently running ones - the strong-heater estimator ladders and the Taylor–Green P9 queue"
- APPROVED, to start after 26002022 / 26002023 / 26002024 / 26002025 (afterany): the strong-heater embedded-estimator ladders (+embnd / +embest, queue_R_x4_embest_dedup.txt, 21 ids: the 32 E1-factor ids already in the submitted tolerance ladder 26002024 removed) and the Taylor–Green P9 + hpred queue (queue_R_x4_tgv.txt, 19 ids, as is). Both on the versioned runner e31_run_x3.py.
- Lifts the 2026-10-15 hold on these two queues only. The X3 spectrum job and the A-stable refit stay held.

## Sanaa rulings 2026-10-16 ~14:10 EDT (relayed by the coordinator; recorded by the Sonnet clerical lane). The spec file is not edited here.
- NOTE: the §A–§G agent spec file Sanaa refers to ("the spec for the agents": §A run triage, §B ten decisions, §C sum-stability, §F, §G, §3–§7, §10) has not yet been located in the repo; when found, it governs. Numbering below continues after ruling 29 (the later unnumbered 15 Oct rulings carry no numbers).
- Sanaa's framing (verbatim): "The spec for the agents — §A triages every run in their list (keep / superseded / stop, with reasons) and §B answers all ten open decisions. The headline decisions: run the W-form 'round 1' first and in the production form (functional corrections, one shared action, L at the predictor, two-half-step start, inner tolerance tied to the estimate); keep the cubic ceiling run; drop the E-form tolerance ladder and left-preconditioning check (the E-form is retired); stop spending on the shocked cases (blast, cloud, slab, WENO fix, replays) — they are outside the envelope. Start = two half-steps, ramp on the hot bump; stop rule stays the contraction-rate one (theirs costs the same in the W-form and is kept as an ablation)."
- Sanaa's reading of the report (verbatim): "The key reading: every production number they have is still the E-form with L at uₙ — the stalls, the x^2.5 accepted error, the 7–11× wall gap (45–60% tangents) are that formulation's. Confirmed: cubic ≥ locked on the hot bump, degree 3 minimal, multigrid solvability (3–5 CG per solve), the sharp estimator (0.99), one-correction accuracy, the Padé(2,2) start, and the raw-f advantage where the split's step is limited. Changed: the start (one Hermite step withdrawn), the inner tolerance rule, the predictor's multigrid, the tangent weight (2.3 f), and — the largest — the positioning for compressible flow."

### 30. Start rule
- Sanaa (verbatim): "The lanes' ramp (Δt/2⁴, Δt/2⁴, Δt/2³, Δt/2², Δt/2 with the one-step member) reproduces the reference start to 1–2% on the hot spot, where the two half-steps carry 1.2–1.7× the error; on the heater every start is within 2%. K = 6 buys nothing over K = 4. Rule: ramp on transients (hot bump), two half-steps on smooth starts, damped full Newton for the start solves — a functional-first start loop was tried and failed on the hot spot, so it stays out."
- Operational: default start = two half-steps; ramp K = 4 on the hot bump; K = 6 not used; start solves by damped full Newton; no functional-first start loop. The one-step Hermite start is withdrawn.

### 31. Stop rule
- Stop rule stays the contraction-rate one, measured against the sharp embedded estimate (W-form). The lanes' own stop rule costs the same in the W-form and is kept as an ablation.

### 32. E-form retired
- The E-form is retired. All production numbers so far (stalls, x^2.5 accepted error, 7–11x wall gap with 45–60% tangents) are the E-form with L at u_n and are not the W-form's.

### 33. Envelope: acoustic CFL ≲ 1.6
- Sanaa (verbatim): "Envelope: SANAA is a conduction-stiff scheme; in the compressible code run it at acoustic CFL ≲ 1.6 (§G.4). Do not spend GPU-hours chasing the acoustic ceiling without an acoustic solver."

### 34. Shocked cases stopped (out of envelope)
- Blast, cloud, slab, the WENO-fix rerun and the replays are outside the envelope: no further spending on them.

### 35. Round 1 goes first, in the production form (spec §4–§7, §F)
- Sanaa (verbatim): "Round 1 goes first, in the production form (spec §4–§7, §F): W-form, one shared E⁻¹ action per vector, L at the predictor, functional corrections with the local contraction test and Newton–GMRES fallback, stop rule against the sharp embedded estimate, inner heat-solve tolerance per spec §3 (10⁻³ is not enough — it is the operator now), predictor on the multigrid, start = two half-steps (ramp K = 4 on the hot bump), start solves by damped full Newton. Keep your four ablations. Log the counters of spec §10 plus the measured tangent weight."
- Pre-check (verbatim): "Before anything else, check one line of code (§G.3): how N_{n−1} and Ṅ_n are formed. They must be re-formed every step with the current L_n from stored f and Jf + f_t — never stored as N or Ṅ from the previous step."

### 36. Cubic ceiling run kept, in the W-form
- Sanaa (verbatim): "Cubic ceiling run: keep, but in the W-form."

### 37. Stops list
- Sanaa (verbatim): "Stop: the E-form tolerance ladder, the left-preconditioning check, the positivity-damping follow-up, the FD cost arms, the WENO-fix rerun, the blast replays, the slab start move (all superseded or out of envelope — reasons in §A)."

### 38. Estimator cadence rejected
- Sanaa (verbatim): "Estimator cadence — tried and rejected. Refreshing the error estimate every second step saves 5–11% on the conduction problems with errors unchanged to four digits, but moves the error by 37% at one point of the Burgers steep front. By the two-digit rule it is not adopted; the production line keeps one estimate per step."

### 39. Sum-stability demand and the "88.8°" disagreement
- Sanaa's numbers (verbatim): "their '88.8°' is a certificate margin; 99 099 points within 2° of the imaginary axis and on it give max|ζ| = 0.99999999."
- Demand (verbatim): "Sum-stability (§C.3): either send one (z_L, z_N) with Re(z_L + z_N) < 0 and |ζ| > 1 + 10⁻⁹, or retire the '88.8°' sentence."

### 40. Literature gate
- Sanaa (verbatim): "Literature pass (NOVELTY_POSITION.md, the two ▲ items): Hochbruck–Ostermann 2011 §5, any 'exponential Hermite / two-derivative exponential' paper after 2015, and arXiv:2507.01245 §3. Nothing gets written as 'new' before that."

### 41. Pending on Sanaa's side
- Sanaa (verbatim): "Decisions 1–10 are answered in §B; nothing else is pending on my side except Sanaa's approval of the TG P3 150× command." The Taylor–Green P3 150x command is NOT approved; it awaits Sanaa's own approval and must not be launched by any lane.
