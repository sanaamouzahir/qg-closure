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

## Rulings of 2026-10-09 (evening, Sanaa) — recorded 2026-10-09 by the E25 band agent (laptop only)

### Ruling A — the floor fail-safe must not be a round-off cliff (tolerance band)
Context: GPU run-to-run non-determinism (step-2 G0 differs by up to 2.4e-8 relative between processes); strong heater
128³ at 1000 h_RK3 converged in 1 of 4 runs, the other 3 failed at step 2 on floor 1.029e-3‖G0‖ (> 1e-3 by 2.9 %).
Rule (implemented in `code/e25_guard.py`, option `BAND["on"]`, **default ON for new studies**; `set_band(False)` or
`install(F, state, band=False)` reproduces the E25 runs exactly):
- floor ≤ 1e-3‖G0‖: unchanged (accept at ≤ 10·floor).
- 1e-3 < floor ≤ 2e-3‖G0‖ (the band): ONE rescue pass with the inner tolerance τ_in/10 (inner cap unchanged); accept
  if ‖G‖ ≤ 1e-3‖G0‖ after it (clause `S0_band_rescue`) or if E1 + guard accepts it (clause `E1`); otherwise the step
  fails (clause `FAIL_floor_gt_1e-3`, band outcome `rescue_failed`).
- floor > 2e-3‖G0‖: the step fails (unchanged).
Declared implementation choices: the rescue pass is an ordinary pass of the same outer loop (it counts against the pass
cap 10; band armed on the cap pass → no rescue, the step fails on the cap, outcome `armed_not_run`); τ_in/10 reaches
the inner solver through `install_band_solver(e10_reuse)` (GCRO subclass multiplying tol by `BAND["tau_scale"]`, 1
except during the rescue pass; arming without the patch raises); `S0_band_rescue` is a fail-safe acceptance like
`S0_floor_passes` (not in e15 CONVERGED, not a failure). Logged per step: `rec["band"]` = on, fired, floor/‖G0‖,
armed pass, rescue pass, rescue ‖G‖/‖G0‖, τ factor, outcome; per pass `band_armed` / `band_rescue_pass`; per row
`band_on`, `band_rescue_solves`.
Laptop unit tests: `code/test_e25_band.py` (exec'd by `python test_e25_guard.py`; 59/59 PASS incl. the E25 guard
checks). Offline replay of logged floors: `code/e25_band_replay.py` → `report/E25_band_replay.md` (replay, not a run).
GPU validation: deferred until order 4 is recovered, entries in `spec/BAND_VALIDATION_TODO.md`. Nothing queued.

### Ruling B — hot conduction bump configuration ADOPTED
u⁰ = u_n (no predictor; E16 arm ii, E25 arm `ii5g`) + reuse item 2 off (items 1, 3, 5) + E1 with guard
‖G_k‖ ≤ 1e-3‖G0‖ (E25: converges at 50/100/200/500/1000 Δt_cond with 0/1/2/7/12 refusals, errors 3.5e-6 … 5.2e-5;
fails at 3000). Now the hot-bump family default in the registry `FAMILY_DEFAULTS` of `code/e25_guard.py`
(`default_start("HOTCOND") == "u_n"`, `default_arm("HOTCOND") == "ii5g"`; `e25_gpu.HOT_DEFAULT_ARM`). Heaters keep the
predictor start (`default_start("H1"/"Q1a") == "predictor"`); the u_n start is dropped on heaters. To be rechecked with
the new weights once order 4 is recovered. Note: E26's own copy (`E26_linear_weights_fair/code/e26_guard.py`, CASES
HOT_64 arm `i5g`) is a running/paused study and was NOT edited; it must take `ii5g` when its scheme cells are unpaused.
