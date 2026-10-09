# E25 — the E1 guard, with reuse item 2 off whenever E1 is used

Written 2026-10-09 ~13:40 EDT by the E25 background agent, from Sanaa's two rulings of 2026-10-09 (both approved).

## Rulings (binding)
1. **Item 2 OFF whenever the E1 stop is used.** Item 2 = the linear-residual update G̃ = G − Aδ between true residuals in
   the GCRO(10) reuse. Items 1, 3, 5 stay on. Default for every heater configuration that uses E1: items (1, 3, 5) (= E15
   arm c). Code: `code/e25_guard.py`, `e1_items()` raises when item 2 is combined with E1 unless `allow_item2=True` is
   passed explicitly; the E25 step wrapper asserts it at every step (machine check).
2. **E1 guard (combined form).** E1 may accept a step at pass k only if θ_k < 1 (θ_k = ρ_k = ‖δ_k‖/‖δ_{k−1}‖, the
   contraction estimate of ŝ = ρ/(1−ρ)‖δ‖) and ‖G_k‖ ≤ c‖G⁰‖. c = 1e-3 on heaters and Taylor–Green, 1e-2 (provisional)
   on blasts. If the guard fails the pass continues to the ruled clauses, unchanged: accept at 1e-6‖G0‖; or at 10·floor
   (floor over passes only) only if floor ≤ 1e-3‖G0‖, else the step fails and the march ends; pass cap 10 = failure;
   inner cap 100.
   - Declared choice: the hot conduction bump is a conduction case and takes c = 1e-3 (heater family).
   - Note: E1's own test already sets ŝ = ∞ for ρ ≥ 0.9, so θ < 1 never binds when E1's test passes; it is kept
     explicitly as ruled. The binding part is ‖G_k‖ ≤ c‖G0‖.

## Amendment (Sanaa ruling 2026-10-09, afternoon)
- The guard is **‖G_k‖ ≤ c‖G0‖ ALONE**; the θ_k < 1 half is dropped (inert: E1's test already needs ρ < 0.9).
- `code/e25_guard.py` on the laptop now defaults to the amended form (`GUARD["theta_clause"] = False`; True reproduces
  the combined form). `test_e25_guard.py` checks the two forms give identical decisions on 2000 random real-E1 sequences.
- The E25 chains already on ORCD (smoke 25422245, e25_H/W/T submitted 13:39) run the combined-form copy; it is NOT
  redeployed under them (behaviour identical, sha continuity kept). E26 carries the amended form in its own copy.

## Implementation
- `code/e25_guard.py` (pure python): `E1GuardRule` = subclass of `e15_gpu.E1Rule`; E1's test unchanged; when it would
  accept and the guard fails, the clause falls through to the ruled clauses in E1Rule's order. Config option: the guard
  constant `c` (family default from the state: Q1a/H1 heater, TGVr Taylor–Green, B2 blast, HOTCOND hot bump; explicit
  override `install(F, state, c=...)`). Per pass, the E1 log gets `guard_c`, `guard_theta`, `guard_ok`,
  `e1_test_passed`, `guard_refused`. Per step: `e1_guard` (c, refusals, the refused passes with θ, ‖G‖/‖G0‖, reason),
  `theta_at_accept`, `G_over_G0_at_accept`, `guard_refusals`, `items`.
- `code/e25_gpu.py`: driver. Imports E15/E16 read-only (E16's import, then every E15/E16 output path redirected to
  E25, as E24 does); wraps E15's arm_conf / class_arm / run_step only. Arms: `g` = heater, E15 arm c conf + guard;
  `gb` = blast, E15 arm b + guard; `i5g` / `ii5g` = hot bump, E16 arms i (predictor start) / ii (u⁰ = u_n), items
  1+3+5 (E21's patch), guard.
- `code/test_e25_guard.py`: laptop unit check (CPU, no jax): refuses when θ ≥ 1 or ‖G‖ > c‖G0‖; ruled fall-through
  (floor > 1e-3 fails); identical to E1Rule on 2000 random sequences where the guard is satisfied; ruling-1 check.

## Cells (one fresh python process per entry)
- Smoke (job group S): one step of the weak heater at 300 h_RK3 (arm g) vs E15 arm c's stored step 2 (G0 to 1e-6);
  one step of the hot bump at 200 Δt_cond (arm i5g) vs E21 arm i5's stored step 2. Writes SMOKE_PASS / SMOKE_FAIL.
- Group H (strong heater 128³, Δx 1/128, h_RK3 = 2.8021e-6, t₀ = 1.1000020, K = 9000): reference check, ladder 10,
  20, 50, 90, 450, 1000 h_RK3 (E15 ladder incl. the probe-derived 450 and M_run = 1000), answer check at 450.
- Group W: weak heater 128³ (Δx 1/128, h_RK3 = 2.3097e-5, t₀ = 0.6000004, K = 2700): reference check, ladder 10, 20, 50,
  90, 100, 300 (M_run of E15's probe), answer checks at 20 and 90; blast 128³ (Δx 1/128, h_RK3 = 1.0115e-3, K = 200) at 1
  and 2 h_RK3 + answer check at 2; blast 64³ (Δx 1/64, h_RK3 = 4.3337e-3, K = 120) at 1 and 2 h_RK3.
- Group T: hot conduction bump 64³ (Δx 1/64, Δt_cond = 3.2305e-8, t₀ = 0, 30 steps after one RK3 start interval):
  own RK3 reference at Δt_cond for 50 and 100 (E16 has 200 / 500 / 1000 / 3000; the overlap is compared bitwise with
  E16's files), then arms i5g and ii5g at 50, 100, 200, 500, 1000, 3000 Δt_cond.
- Errors, references, answer checks, cost columns: exactly E15 (heaters, blasts) and E16 (hot bump). Reference re-use
  check = E24's procedure (E15 REFCHK must read matched; every needed E12 h/4 file re-hashed against E15's manifest).
- Expectations stated before the runs: heaters identical to E15 arm c with zero refusals (E15 arm c max ‖G‖/‖G0‖ at an
  E1 acceptance 5.4e-4 < 1e-3); blast 64³ at 2 h_RK3 likely refused (E15 recorded 1.06e-2 > 1e-2); hot bump ≥ 200
  Δt_cond fail outright.
- Every difference from E15 / E24 numbers is a STOP-and-reconcile item (tables section 4), not a finding.

## Jobs
- `e25_job.slurm` (L40S, 6 h, nice 100, guard 5 h): one chain per group (`-J e25_<G>`, `E25_GRP=<G>`), self-resubmit
  (afterany) once per generation, cap 4; group S is the smoke (exit 1 without SMOKE_PASS, so the afterok chains never
  start). The job that sees every group done submits `e25_end.slurm` once (CPU: tables, STATUS.md, FINAL_DONE).
- No job cancelled, no scontrol, no data deleted, float64 asserted, no positivity clipping. Results live on
  /orcd/pool/005/sanaamz/E25 (results symlink). The patched WENO tangent (e2_weno_tangent.py sha256 7b17c953…0799) is
  not touched; its sha is logged by every job and in every record's provenance.
