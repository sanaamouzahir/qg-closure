# E26 log (background agent events; times EDT, laptop clock)

- 2026-10-09 14:30 brief received (Sanaa rulings 2026-10-09: cancel 25410133 / 25414956; guard = ‖G_k‖ ≤ c‖G0‖ alone;
  start-from-u_n dropped on the heaters; new study E26). Coordinator E17 audit received ~14:45 (items 1–5).
- 14:35 ruling 1 executed (both jobs verified empty, cancelled; E11 autonomy log). 14:40 ruling 2: E25 guard amended on
  the laptop only (docs + config + unit test; ORCD E25 chains keep their combined-form copy; decisions identical).
- 14:45 E17 laptop copy synced read-only from ORCD (coordinator item 5).
- Read for E26: E17 e17_gpu.py (UPWIND5, LinState, counted f, split, references), E25 e25_gpu.py/e25_guard.py, E23
  e23_gpu.py (corrected split loop), E19 make_cond_nl, E16 march16/make_ctx/run_ref16, E15 march15/run_lock/split_tools,
  E12 helpers, E10 StepR outer loop (stop-rule interface, FD ε locations).
- Findings used in the design: (1) E17's split froze κ per half step (coordinator item 1) → E26 uses E19 arm ii's
  conduction (make_cond_nl) with E15's flow step and subdivision loop, as E23; (2) E1's own test needs ρ < 0.9, so the
  amended guard decides identically to the combined form; (3) the FD ε lives in e8_step.EPS_C (production residual / FD
  slope) and in StepR's S8 shim (Krylov products) — the diagnostic arm (b) scales both; (4) TGV 64³ h_RK3 = 4.0802e-4 =
  4 h_RK3(128³): window chosen 200 h (twice the 128³ physical window; the 40 h cell then has 4 scheme steps);
  (5) heaters' and Taylor–Green's lane limiters are "on" (registry and state.json), asserted per context.
- ~15:00 code written: e26_gpu.py, e26_guard.py (copy of the amended E25 guard), test_e26_guard.py (incl. the E17 150 h
  refusal pattern, coordinator item 3), e26_job.slurm, e26_end.slurm, submit_e26.sh, deploy_e26.sh, test_chain_rules.sh,
  spec/SPEC.md. Laptop: guard test ALL PASS; entry order check OK.
- ~15:05 e26_tables.py written; tested on an empty set and on a fake set built from E17's entries (TGV 128³ arm a →
  'gt', E17 split cells): no crash, slopes reproduce E17's (0.92, 2.91, 2.43 at 400 h), equal-cost interpolation works.
- 14:56 deployed (deploy_e26.sh: DEPLOY OK, 11 files, sha256 equal). The imported E12/E14/E15/E16/E17/E19/E10 code is
  sha-equal laptop vs ORCD. ORCD login node: test_chain_rules.sh TEST PASS (compile, guard unit test, order check).
  E17 reference on ORCD: 40 h4 + 40 h2 files.
- 14:57 submitted (submit_e26.sh, nice 400): smoke e26_S 25428338; chains e26_T 25428339, e26_W 25428340, e26_H
  25428341, e26_B 25428342 (afterok smoke). Queue at submission: e25_H 25422247 and e25_T 25422249 running (per-user GPU
  limit 2), e25_W 25423274 / e23_gpu 25410129 pending on the quota with higher priority, E26 behind them by design.
- 15:05 Sanaa ruling relayed by the coordinator: order-4 recovery first. Before any E26 entry ran (smoke 25428338 still
  pending, results/ held only JOBS): SCHEME_PAUSED = True — every NEW ladder cell and LOCK answer check removed from the
  entry lists (nothing to label: no scheme cell had been written); comparators (RK3, corrected split ladder + own max,
  references, hot-bump setup) kept; the Taylor–Green 128³ order diagnostic kept, moved right after the reference check,
  with a 'base' variant added (the frozen scheme inside the arm, so the arm is self-contained); results/order_diag/
  (order_diag.md, order_diag.json, DONE) written by e26_tables.py --order-diag at the end of every group-T job and by
  the end job. Smoke gating relaxed accordingly (scheme step gates only on TGV 128³). Spec amended.
- 15:22 smoke 25428338 COMPLETED (14 min, node3501): SMOKE_PASS. Identity check vs E17: 40 RK3 h/4 steps with E26's f
  reproduce E17's h4_000010 BITWISE (max rel. diff 0 on all 5 fields); E17 reference complete (40 checkpoints, sha
  manifest recorded). Recon flag UPWIND5 / (0.1, 0.6, 0.3) / limiters on in every context. Measured weights (TGV 128³):
  exact L / f = 0.0635, frozen-κ L / f = 0.0123, f_heat / f = 0.0262 (t_f 36.7 ms). One scheme step each: TGV 128³ 10 h
  E1 (3 passes, 1.8e-8), TGV 64³ 4 h E1, weak heater 100 h E1 (G/G0 7.6e-4 < c), strong heater 90 h E1 (1.3e-5); hot
  bump 200 Δt_cond FAIL_floor_gt_1e-3 at step 1 (G/G0 0.53) — the known predictor-start failure at ≥ 200 Δt_cond
  (E16/E21/E25), recorded, not gating (scheme cells paused). RK3 step and split substep finite on all five. Hot bump:
  f_lin equals the stored WENO-Z f to 2.6e-18 at t0 (quiescent), as anticipated by the recorded-not-asserted check.
  Chain e26_T 25428339 started 15:22 (successor 25431582 queued); W/H/B pending on the GPU quota.
- (ORCD record, from the job logs) chains ran 15:22–19:34: T 25428339 (+25431582), W 25428340 (+25432031), H 25428341
  (+25441697), B 25428342 (+25444343); the gen-2 jobs found nothing left. End job 25450427 at 19:35: tables built, 0
  STOP items, FINAL_DONE. Every comparator entry recorded (T 40/40, W 10/10, H 9/9, B 10/10). Two own-largest-step
  runs of the split ended non-finite (strong heater, hot bump); the four tight-tolerance Taylor–Green arms failed a step.
- 21:52 sync agent (laptop clock, `date`): ORCD reached via the WSL socket. 21:53 data-only copy (tar over the socket,
  one call) of entries/ (75 cell JSONs), order_diag/, attempts/, the tight-arm per-step JSONs, the status files and
  report/E26_tables.md into results/ and report/ here (no raw fields; slices/*.npz and the per-step JSONs of the 16
  non-tight arms left on ORCD). Job logs copied to logs/ (git-ignored).
- 21:55 consistency check (laptop, from the entry files; script logic: recompute every adjacent slope from its error
  pair at the latest common checkpoint, check raw f = 3 × substeps / 3 × steps, wall sums = totals, cost present per
  cell). Result: every split slope equals the table (TGV 128³ 1.83/1.96/1.94/1.92; TGV 64³ 1.98/2.00/1.98/1.93; weak
  heater 1.03/0.95/1.09/0.83/1.38/1.56; strong heater 0.99/1.10/1.31/1.70/1.68; hot bump 1.84/1.75/1.64/1.53/1.42);
  diagnostic-arm slopes re-derived (base at 400 h: 0.92, 2.91, 2.43); RK3 wall per step × steps = totals; every cell has
  raw f and wall s. No contradiction among the numbers. Two LABEL defects (words, not numbers):
  (i) the tables' "split at its own largest stable step … mean Δt" is window ÷ number of steps: strong heater says 4500
  h_RK3 but its one completed step was 2898 h_RK3 and the second step never got a valid size; hot bump says 93000
  Δt_cond, which is the window cap (the acoustic limit there was 348746 Δt_cond), not a stability limit.
  (ii) the tight arm's fail_reason text reads "pass cap (10)" although the arm's cap was 30 and 30 passes ran.
  Also noted (not a contradiction): the corrected split is only about first order on both heaters (slopes ≈ 1 at
  small M) while it is second order on Taylor–Green; on the heaters the SDIRK2 fixed-point loop missed its 1e-10
  target in many stages from M = 20 on ("Picard stages > tol" column) — recorded, not investigated here.
- 21:56 INVESTIGATION (a) strong heater, split at its own largest step. What the record shows: step 1 used Δt = dt_ac(u0)
  = 0.9·Δx/max(c+|v|) = 2898 × h_RK3 = 8.12e-3 (h_RK3 = 2.8021e-6), i.e. exactly the acoustic CFL 0.9 limit, ONE RK3
  substep inside; it ended with a finite state (16 CG solves, 1590 CG its, 14 κ evaluations). Step 2: the acoustic step
  computed from that state was NaN (dt_over_h NaN, 0 CG its) — the sound speed √(γp/ρ) is NaN only where p/ρ < 0, so
  step 1 produced finite but non-physical cells (negative pressure / internal energy, or negative density); the NaN
  step size then made every field NaN at once in step 2 (no clipping, by rule). So: failure at Δt = 2898 h_RK3 (8.12e-3),
  created in step 1, first visible as a NaN acoustic step size; all 5 fields go non-finite together in step 2. Which
  sub-part made the negative cells (conduction half, RK3 stage 1/2/3, second conduction half) cannot be read from the
  record. Context: the split ladder at 1000 h_RK3 (2.80e-3, also one RK3 substep per step) completed all 9 steps, so the
  split's real largest stable step on this case lies between 1000 and 2898 h_RK3. A sub-part replay was written
  (code/e26_splf_diag.py + e26_splf_diag.slurm: same context, same step, state after each sub-part with per-field
  finite counts, min ρ / p / T / internal energy with location, Picard record; plus RK3-alone at Δt, Δt/2, Δt/4 and
  conduction-alone arms) and deployed (DEPLOY OK, sha equal). GPU job 25457845 (nice 400) is PENDING on the per-user
  GPU limit behind the E27 chains; a CPU twin 25457959 failed by design (the context asserts an L40S). Output, when it
  runs: /orcd/pool/005/sanaamz/E26/results/splf_diag/{H1_128,HOT_64}.json.
  Hot bump, same mechanism class: one step of 93000 Δt_cond = 3.00e-3 (the whole window; acoustic limit 1.13e-2), went
  non-finite inside that single step (12 CG solves, 1067 CG its, 10 κ evaluations); the ladder up to 3000 Δt_cond
  (9.69e-5, 31 steps) completed. Sub-part attribution: same pending replay.
- 21:58 INVESTIGATION (b) tight-tolerance Taylor–Green arms (accept only at ‖G‖ ≤ 1e-10‖G0‖, τ_in 1e-8, cap 30). All
  four (2, 5, 10, 20 × h_RK3 = 2.04e-4 … 2.04e-3) fail at the FIRST scheme step (j = 2), by the pass cap, not by
  divergence. ‖G‖ falls fast and then stalls flat from pass 3–4 on, for 26 more passes: M = 2: G0 5.41e-5 → 2.35e-9 →
  2.59e-14 → 1.82e-14 (floor / G0 = 3.4e-10); M = 5: floor/G0 1.2e-9; M = 10: 9.6e-10; M = 20: 4.8e-10. The floor sits
  3–12 × above the 1e-10 target, so the target is unreachable: it is below the accuracy with which ‖G‖ itself can be
  evaluated in float64 (residual round-off / finite-difference floor), not a solver failure. The base arm accepts the
  same first step at 2e-8 … 5e-8 · G0 (S0 rule / E1), well above the floor, and the ε ×10 / ×0.1 arms give identical
  errors, so this floor does not limit the scheme's answer. Raw f / wall to the failure: 371 / 36 s, 500 / 50 s,
  631 / 63 s, 891 / 92 s.
- 22:44 RESOLVED (a): sub-part replay GPU job 25457845 ran 22:39–22:43 (node3512, 3 min); results/splf_diag/{H1_128,
  HOT_64}.json synced. The manual RK3 stages reproduce the production RK3 step to 4e-16 (replay is faithful).
  ANSWER: the CONDUCTION SDIRK2 sub-solve makes the non-physical cells, NOT the explicit RK3 part.
  * Strong heater, Δt = 2898 h_RK3 = 8.12e-3: conduction half 1 fine (Picard converged to 4e-6 / 1e-6 in its 3
    updates); RK3 stages 1–3 on f − f_heat stay positive (min p 5.9e-4, max T rises 0.58 → 1.92 from the heater);
    conduction half 2 (h_c = 4.06e-3) on that heated state: Picard NOT converged in its 3 updates (last relative change
    4.0e-4, 9.4e-3 vs the 1e-10 target) and the result has 208 cells with negative temperature / pressure (min T
    −0.374, min p −0.0123, at the box centre (64,64,64)); density stays positive (min 0.0548). Step 2's acoustic step
    √(γp/ρ) is then NaN → every field NaN. Isolation arms: RK3 alone at Δt, Δt/2, Δt/4 stays positive (min p 5.9e-4);
    conduction alone (two halves from u0) stays positive — the failure needs the heated state inside the step.
  * Hot bump, one step 93000 Δt_cond = 3.00e-3: conduction half 1 (h_c = 1.5e-3) already gives 480 cells with negative
    T / p (min T −0.668 at the centre (31,31,31); max T 1.56 → 0.45; Picard last change 2.9e-2, not converged); the
    first RK3 stage's f on that state is non-finite in 744 cells in all 5 fields at once (then 2000–5280 cells by stage
    3, energy most). RK3 alone at Δt, Δt/2, Δt/4 stays finite and positive. Conduction alone reproduces the 480 negative
    cells.
  Plainly: the split's conduction solve (SDIRK2, at most 3 fixed-point κ updates) under-shoots below zero temperature
  at large conduction steps when κ(T) ∝ T³ changes strongly inside the step; the explicit part is inside its limit.
- 00:50 (date) heartbeat check: results/splf_diag/{H1_128,HOT_64}.json re-verified against ORCD (sha256 identical:
  462d978c…, 4b422f36…); the 22:44 verdict stands (strong heater: conduction half 2 makes the 208 negative-T/p cells;
  hot bump: conduction half 1 makes the 480; RK3 stages positive in both; density never negative). Nothing else to sync.
