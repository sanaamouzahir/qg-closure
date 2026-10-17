# Hot bump, W-form cubic ceiling: verdict (2026-10-16, Opus judge)

Data: fetch commit 0110c3b0, one ORCD job on one L40S. That is 4 hot-bump entries plus the identity smoke, their per-step records, and the local job log `E31_lock_scheme/logs/e31_X4r2c.26101337.log`.
- Code: runner sha 4387a0d5, adapter `x4_re31_v2.py` 668a5960, step `x4_rhem2_v2.py` 11526ba5. The laptop files match these shas.
- Scheme: rHEM₂(E₃), W-form, production form. That means one shared E⁻¹ action, L at the predictor, functional corrections with the ρ ≤ 0.5 test and a Newton–GMRES fallback, the contraction-rate stop, and ramp K = 4 on the hot bump.
- E-form twins are the locked E (L at u_n, ramp K = 8, M-independent schedule 7.8 → M/2 units), from the earlier jobs 25751400 / 25879404. The exact-history twins are E-form `oracle+conv`, from job 25792798.
- **Every W-vs-E number below is cross-formulation.** The same error function, the same same-grid h/4 reference and the same upwind-5 f are used (RHEM2_ROUND1_REFERENCE §0).
- Read-only analysis. Nothing was launched or edited except this file.

## 0. Verdict

**ACCEPT under the pre-registered rule.**
- 64³ 2000× and 2450× both complete with no halving.
- The 2000× error is 6.0936e-5 at unit 62000, the window end. The bar is 1.1 × 8.583e-5 = 9.441e-5, and the E-form's 8.583e-5 is at the same unit 62000.
- 3000× on 64³ also completes with no halving. Both the locked E-form and the one-step-start W reference failed there.
- 128³ 2450× halved once, at the first two-step step after the ramp, so it is NOT complete at 2450×. That cell is informational under the rule.
- Identity: the smoke reads 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09 at units 10 / 20 / 30. That is exact, and the job log re-prints it unchanged after every entry.
- Consistency (L003): every check in §7 coheres. **No contradiction, no STOP.** Two bookkeeping gaps are flagged in §6 and §8; neither changes a number used in the verdict.

## 1. Per-cell table (never pooled)

- f is the raw f count. The W-form counts J·v and H[v]w separately, as n_J and n_H.
- Wall is the plain measured sum of step walls, split into start (ramp), the tight first two-step step, and regular steps.
- Entry wall is the whole cell. For W cells it includes about 125–135 s of unit-cost timing on 64³.

| cell | status | halvings | error | f (start + tight + regular) | n_J / n_H | march wall s (start + tight + regular) | regular step wall | entry wall s |
|---|---|---|---|---|---|---|---|---|
| 64³ 2000× | ok | 0 | **6.0936e-5 at the window end (unit 62000)**; max 7.855e-4 at unit 4000 | 91 (22 + 5 + 64) | 534 / 136 | 38.0 (19.5 + 8.9 + 9.6) | 0.330 s × 29 | 171.3 |
| 64³ 2450× | ok | 0 | none: no reference unit falls on this cell's grid (§6) | 91 (22 + 5 + 64) | 534 / 136 | 39.5 (20.7 + 8.7 + 10.1) | 0.347 s × 29 | 165.9 |
| 64³ 3000× | ok | 0 | **7.1974e-5 at the window end (unit 93000)**; max 9.019e-4 at unit 6000 | 93 (24 + 5 + 64) | 596 / 156 | 43.0 (24.2 + 8.6 + 10.2) | 0.352 s × 29 | 170.4 |
| 128³ 2450× | **ok_halved: NOT complete at 2450×** | 1, at j = 6 | none: no reference unit falls on this cell's grid | 164 (38 + 4 + 122), failed attempt not counted (§8) | 597 / 123 | 214.2 (120.5 + 13.7 + 80.1), failed attempt not counted | 1.380 s × 58 (at Δt/2) | 455.5 |

Evidence:
- `row.status`, `row.halvings`, `row.final_err` / `final_err_label`, `row.max_err`, `row.totals`, `row.totals_start`, `row.per_step_regular`, `row.entry_wall_s` in `E31_lock_scheme/results/R/entries/RHEMP__HOT_*`.
- The splits were re-summed from `row.steps[*]`. The sums equal `totals` exactly (f, wall and C, in all 4 cells).

## 2. Q1: the pre-registered rule, applied exactly

| clause | needed | found | evidence |
|---|---|---|---|
| 2000× completes, no halving | yes | status ok, halvings [] | `RHEMP__HOT_64__x2000__base.json` row.status / row.halvings |
| 2450× completes, no halving | yes | status ok, halvings [] | `RHEMP__HOT_64__x2450__base.json` row.status / row.halvings; last_valid j = 35 at unit 75950 = the window end |
| 2000× error ≤ 9.441e-5 | yes | 6.0936e-5 | row.final_err, label "at the window end", last_valid unit 62000 |

**Same unit? Yes.** The locked E-form's 8.583e-5 is `row.err_end` = `row.errs["62000"]` in `OURS__HOT_64__x2000__base+e36.json` (end_units 62000). Both windows are 31 intervals of 2000 units (start + 30 steps).

Comparison at every common unit (both cells carry errors at every multiple of 2000, 31 units in common):

| unit | W | locked E | W/E | E exact-history start | W / E-exact |
|---|---|---|---|---|---|
| 2000 (end of each start) | 2.1755e-4 | 6.9828e-4 | 0.312 | 0 (exact) | — |
| 4000 (first step after the start) | 7.8546e-4 | 1.0092e-3 | 0.778 | 7.4230e-4 | 1.058 |
| 6000 | 5.5055e-4 | 8.3095e-4 | 0.663 | 5.8859e-4 | 0.935 |
| 20000 | 1.8853e-4 | 2.6884e-4 | 0.701 | 1.9518e-4 | 0.966 |
| 40000 | 9.4431e-5 | 1.3333e-4 | 0.708 | 9.7118e-5 | 0.972 |
| 62000 | 6.0936e-5 | 8.5834e-5 | 0.710 | 6.2554e-5 | 0.974 |

- W/E stays between 0.663 and 0.778 after the start, and is 0.710 at the end.
- Where the gain comes from (cross-formulation inference): W sits within 2.6–6.5 % of the E-form exact-history start from unit 6000 on (0.935–0.974). The locked E carries a +37 % start excess at the end (8.583 / 6.255).
  - So W beats the bar mainly because its ramp4 start is about 3× more accurate at the end of the start (2.18e-4 vs 6.98e-4 at unit 2000).
  - It is not mainly a W-vs-E scheme difference.
- This agrees with ruling 30's 1-D numbers: the ramp is within 1–2 % of the exact start.

## 3. Q2: why the first two-step step is tight Newton with ρ unrecorded

**This is the designed start treatment, not a deviation from production.**

Code path:
- The 3-D adapter calls `S, rec = sch.step(S, dt, tight=first_two)` (`x4_re31_v2.py:463`). `first_two = True` is set after every (re)start.
- `step()` then branches (`x4_rhem2_v2.py:546–550`):
  ```
  if tight:
      u1, ninfo = self.newton(uP, t1, dt, r, C["EW1"], C["EWd"], True, None, crate_n)
      for c in ninfo["corr"]:
          c.setdefault("mode", "tight_newton")
  else:
      u1, ninfo = self.corrections(uP, ..., S.get("e_prev"), crate_p, crate_n)
  ```
- `newton(tight=True)` (`:374`) is damped full Newton with residual backtracking. It never computes ρ, so the record's `rho` is `c.get("rho")` = None.
- The ρ test lives only in `corrections()`: ρ at `:472`, the switch at `:477`. `n_switch` is incremented only there, so n_switch = 0 on the tight step is **structural**. It does not mean "ρ was small".

Why it cannot be the production loop:
- `corrections()` asserts a lagged estimate: `assert e_prev is not None and e_prev > 0.0, ("functional corrections need the lagged estimate", e_prev)` (`:452`).
- After a start, `e_prev = None` (`start_rule` sets it at the ramp branch, `:628` onward).
- Its stop rule `rate·|d| ≤ θ·e_prev` has no reference value before the first two-step estimate.

What the documents say:
- The spec text recorded in the entry (`row.declared.first_steps_tight`) reads: "the start step AND the first two-step step after it are solved to |du| ≤ 1e-9 (1 + |u|) … e_prev does not exist before the first two-step estimate".
- The same entry reads (`row.declared.start`): "the first regular two-step step is also solved tight and seeds crate_N".
- Seeding crate_N (the Newton contraction rate) implies Newton corrections. That is `:566`: `crate_n = cs[1].du / cs[0].du`.
- Build doc §1 lists it as "start solves by damped full Newton; the first regular step is tight and seeds crate_N — kept / extended".

One caveat for Sanaa:
- Ruling 30 says "damped full Newton for the start solves". Counting the first two-step step as a start solve is the build's (documented) reading, not the ruling's literal text.
- It is also exactly the step where 128³ fails (§5).

## 4. Q3: where max_err sits, and whether it is start-coupled

- **2000×:** the maximum, 7.855e-4, is at unit 4000 (j = 6). That is the first two-step step, the tight one, at full Δt.
  - Before it, the ramp end at unit 2000 reads 2.18e-4.
  - After it, the error falls monotonically to 6.09e-5 at unit 62000 (checked strictly decreasing, every value finite).
  - max / end = 12.89.
- **3000×:** the same pattern. The maximum, 9.019e-4, is at unit 6000 (j = 6), and max / end = 12.53.

E-form twins:

| cell | max (unit) | end | max / end |
|---|---|---|---|
| W 2000× | 7.855e-4 (4000) | 6.094e-5 | 12.89 |
| locked E 2000× (ramp K = 8) | 1.0092e-3 (4000) | 8.583e-5 | 11.76 |
| E 2000× exact-history start | 7.423e-4 (4000) | 6.255e-5 | 11.87 |
| E 3000× exact-history start | 8.635e-4 (6000) | 7.420e-5 | 11.64 |

Reading:
- **Not start-coupled in the sense of a start defect.** The exact-history start (zero start error) peaks at the same unit, at 94.5 % of W's value (2000×) and 95.7 % (3000×).
- The peak is the first full-size step across the bump's steep early transient. Its error then decays like a damped perturbation in both formulations.
- It is "start-phase-located" only because the first full step comes right after the start.
- The ~13× ratio is that decay over 29 steps, and it matches the E-form's 11.6–11.9×.

## 5. Q4: the 128³ 2450× halving

What the records show:
- Log: `RHEMP|HOT_128|x2450|base StepFail at j=6: gmres stagnation at correction 2 (rel 0.0176)`.
- Entry: `row.halvings = [{at_j 6, t_last_accepted_over_unit 2450.0, dt_before 1.979e-5}]`.
- The 5 ramp steps at full Δt all passed: units 153 → 2450, 3–4 tight corrections each, 4–7 Krylov vectors per correction.
- j = 6 was the first two-step step, tight Newton at the full Δt = 2450 h₁₂₈.
- Correction 2's unpreconditioned outer GMRES hit `GMRES_MAX = 60` vectors at relative residual 0.0176 > `GMRES_STAG = 1e-6` (`x4_rhem2_v2.py:93–94`, `:369–370`, `:390`).
- The run halved, then restarted at unit 2450 with the same ramp4 at Δt/2 (`x4_re31_v2.py:447`, `:483–491`). Steps j = 6–10 are that second ramp.
- The tight first two-step step at Δt/2 (j = 11, unit 4900) passed: 3 corrections with 4 / 4 / 4 vectors.
- 58 regular steps followed, all functional, with ρ ≈ 1.1–2.3e-6 on the first correction and at most 3.6e-4 on the second, and n_switch 0.

**Start-coupled? Yes, by location. No, by start error.**
- It is the same step class as the round-1 reference's failures: the first full-size two-step step in tight full Newton with unpreconditioned GMRES.
  - Round 1, 1000× from exact history: stagnation at correction 2.
  - Round 1, 2000×: stagnation at correction 10.
- The round-1 1000× failure came from an exact state, so this failure mode does not need a start error. It is tied to the tight-Newton first step, not to what the start hands it.
- On 64³ the same step needs 11–12 vectors at 2000–3000× (`step_00006.json` newton.corr: gmres_its 5 / 12 / 12 / 12, rel ≤ 9.5e-10). That is far from the cap.

Against the E-form 128³ failure (cross-formulation):
- The locked E failed in its ramp at ramp step 9 (size 612.5 h₁₂₈, ending at unit 1225) on the floor clause (`OURS__HOT_128__x2450__base+e36.json`).
- W passed a 612.5-unit step (ramp step 4) and a 1225-unit step (ramp step 5, and the tight step at Δt/2).
- **So the W-form moves the 128³ ceiling for a single tight step from below 612.5 to between 1225 and 2450 h₁₂₈.**
- It is still grid-dependent: 64³ passes the tight step at 3000 h₆₄. In physical time, 2450 h₁₂₈ = 1.98e-5, and 64³ passes 9.69e-5.

**Inference (labelled):** the production functional loop would very likely take this step without GMRES, since ρ on 128³ regular steps is ~1e-6. It is only the tight-Newton rule for the first step that brings in unpreconditioned GMRES. Not tested.

## 6. Q5: why 3000× on 64³ completes (INFERENCE, labelled)

Facts:
- W production 3000×: the ramp ends at unit 3000 with error 3.44e-4. The tight first two-step step (guess u_n, the predictor was guarded out) converges in 4 corrections with 5 / 11 / 12 / 12 vectors. All 29 regular steps are functional, ρ ≤ 0.081, n_switch 0.
- W one-step-start reference 3000× (`RHEM__HOT_64__x3000__base`): the start error is 0.163 at unit 3000. The first two-step step then fails at backtracking, correction 2, and the run halves.
- Locked E 3000×: its ramp ends with 8.63e-4 at unit 3000. It fails at step 3 (cap_hit), after two accepted full steps.
  - The E-form exact-history start also fails at step 3. Only E's converged-solve exact start (`oracle+conv`) completes, at 7.420e-5.

**Inference vs the W reference:** ramp4 is the likely cause.
- The failing step is solved the same way in both W runs: tight damped Newton, the first two-step step.
- What changed is the state it starts from: 473× less error (3.44e-4 vs 0.163).
- The other v1 → v2 changes (functional corrections, the c₁ round-off fix) do not touch that step.

**Inference vs the E-form:** the ramp is NOT the likely cause.
- E also had a ramp, and its exact start fails too.
- The completion is better credited to the formulation: W-form, L at the predictor, solves converged to 1e-10. E's `oracle+conv` arm points the same way.
- W 3000× ends at 0.970× the E exact-history start's error (7.197e-5 vs 7.420e-5, unit 93000).

## 7. Q6: cost per cell, cross-formulation and cross-job (never pooled)

The unit cost of f is the same on both jobs (7.02 vs 7.08 ms on 64³), so the walls are comparable across jobs. f is not fully comparable: W counts J·v and H[v]w separately (n_J / n_H in §1).

| multiple | W f (start / two-step steps) | E f (start / steps) | W march wall s (start phase / two-step steps) | E march wall s (start / steps) | note |
|---|---|---|---|---|---|
| 64³ 2000× | 91 (22 / 69) | 163 (40 / 123) | 38.0 (19.5 / 18.5) | 38.8 (12.5 / 26.3) | both complete |
| 64³ 2450× | 91 (22 / 69) | 167 (44 / 123) | 39.5 (20.7 / 18.8) | 41.3 (14.8 / 26.5) | both complete |
| 64³ 3000× | 93 (24 / 69) | 61 (43 / 18), **failed step 3** | 43.0 (24.2 / 18.8) | 29.6 (15.3 / 14.3), failed | no complete E twin. E exact-start + converged solves: f 248, wall 53.8 s, no start phase |
| 128³ 2450× | 164 (38 / 126), halved | 43 (43 / 0), **failed in the ramp** | 214.2 (120.5 / 93.7), halved | 866.7 (start only), failed | no complete E twin |

- The W "two-step steps" column includes the tight first step: 5 f and 8.6–8.9 s on 64³. That one step costs about 27 regular steps of wall.
- The W start phase (ramp + tight step) is 28.4 / 29.4 / 32.8 s on 64³. That is 75–76 % of the march wall. Regular steps are 0.33–0.35 s and C = 58.5–79 each.
- Matched complete cells (2000×, 2450×): W is −44 % / −46 % in raw f. Its march wall is about equal (−2 % / −4.5 %). W's dearer start (+7 / +6 s) cancels its cheaper steps (18.5 vs 26.3 s).
- The W entry wall is about 2× the E entry wall. That is the per-cell unit-cost timing, which is not part of the scheme.

## 8. Consistency checks (L003) and bookkeeping flags

Checks, all cohering:
1. **Totals equal the record sums.** In every cell, Σ steps f, wall and C equal `row.totals` exactly. Start + tight + regular equals the total in f and wall (e.g. 2000×: 22 + 5 + 64 = 91; 19.53 + 8.88 + 9.58 = 37.99 s).
2. **Cost formula.** Regular step: C = n_f + n_J + ½n_L + 5n_S = 2 + 3 + 8.5 + 45 = 58.5, which equals the record.
3. **Ratio identity.** (W / E-exact) ÷ (E-locked / E-exact) = 0.974 / 1.372 = 0.710, which equals W/E-locked at unit 62000.
4. **Independent diagnostic: scaling between rungs.**
   - W 2000× vs 3000× at common units gives p = 1.22 / 1.28 / 1.39 / 1.40 (units 6000 / 12000 / 30000 / 60000).
   - The E-form exact-history pair gives 0.95 / 1.34 / 1.41 / 1.42.
   - The late-window scaling is the same across formulations. The early difference at unit 6000 is the start, as expected.
5. **Grid.** On 128³, t_f is 61.6 ms vs 7.1 ms on 64³ (8.7×, volume 8×). h₁₂₈ = h₆₄ / 4, and Δt₁₂₈ = Δt₆₄ / 4 at the same multiple.
6. **Identity.** The three smoke numbers are exact, the log re-prints them after each entry, and every error is finite.

Flags, which change no verdict number:
- **(a) The failed attempt's cost is not recorded.** In the 128³ halved cell, the j = 6 attempt (tight Newton, at least 1 + 60 GMRES vectors) produces no step record. `prob.take()` discards it at `x4_re31_v2.py:482`, and j is reset at `:491`. So f 164 and wall 214 s under-count the cell. Its share of the 241 s non-march entry wall cannot be separated from the unit-cost timing.
- **(b) The 2450× label is wrong in kind.** `final_err_label = "not reached"` (`:500`), but the window end was reached (last_valid unit 75950). The label means "no reference unit there". The twin locked-E 2450× also has no error at any unit.
  - Inference: the reference is stored on the multiples of the planned rungs. Unit 49000 is the only 1000-multiple on the 2450 grid, and it lies beyond 1000×'s window of 31000.
- **(c) Small correction to the fetcher's summary.** The second-correction ρ reaches 0.081 (3000×, j = 8), not only 0.04–0.05. That is still ≪ 0.5.

## 9. For Sanaa

- **Decision:** the pre-registered rule says ACCEPT. The W-form cubic clears 2000× and 2450×, and also 3000×, on 64³. That is one rung above the locked E-form.
- **Open (not a STOP):** the 128³ ceiling sits in the tight first two-step step, which is damped full Newton with unpreconditioned GMRES.
  - Two options would each be one change:
    - (i) preconditioned outer GMRES on tight solves;
    - (ii) solve the first step with functional corrections and a TIGHT absolute stop (no e_prev needed), with Newton only on a ρ switch.
  - (ii) departs from the build's reading of ruling 30, so it needs her ruling.
- The cost split shows the start phase is 75 % of the W march wall on these 31-interval windows. For short windows, the ramp and the tight step dominate.

## ADDENDUM (2026-10-17, Opus code lane): the predictor on the tight first two-step step

Appended after the round-1 production verdict (`ROUND1_PRODUCTION_VERDICT_20261017.md` §2). Nothing above is edited.

**Finding.** The round-1 judge found that all three 64³ ceiling cells took their tight first two-step step (j = 6) with the predictor guarded out, not only 3000×.
- Re-checked here in the fetched entries and step files (`RHEMP__HOT_64__x{2000,2450,3000}__base`, `step_00006.json`): `guard = "u_n"` in all three, at units 4000 / 4900 / 6000. Krylov vectors per correction 5 / 12 / 12 / 12, 5 / 11 / 12 / 12, 5 / 11 / 12 / 12.
- `guard = "u_n"` is the last fallback of `x4_rhem2_v2.py:529–538`. The Hermite predictor was rejected (inadmissible, or |u^P − u_n| > 3|u_n − u_{n−1}| + 0.5|u_n|), and the linear extrapolation 2u_n − u_{n−1} was inadmissible. v2 does not record which test rejected the Hermite predictor; v3 does (`guard_detail`).
- So on that step the Newton guess was u_n and L was L(u_n). That is the +nopred configuration, which also passes at 1000× with the same Krylov counts.
- §6 above flagged this for 3000× only ("guess u_n, the predictor was guarded out"). The same holds at 2000× and 2450×.

**Correction to §6, "Inference vs the W reference: ramp4 is the likely cause" (3000×).**
- That inference compared two runs of the failing step and credited the difference to the start state (3.44e-4 vs 0.163, 473× less error).
- A second difference was not counted: the production run started tight Newton from u_n with L(u_n), because the guard rejected the Hermite predictor.
- Round 1 shows this matters on its own. Every Hermite-guess attempt at this step on the hot bump failed (500× and 1000×, all arms but +nopred), and the u_n guess passed (+nopred 1000×, and the ceiling cells at 2000–3000×).
- **Qualified reading:** the ramp4 start remains a likely cause, and the u_n Newton start is a co-factor. The data cannot separate the two. The W reference's guard on its failing 3000× step (j = 2, full Δt) is not recorded: it was a failed attempt, and `x4_re31.py:398–401` keeps no record of one. Its restart tight step at Δt/2 (j = 3) recorded `hermite`.
- §0's ACCEPT verdict is unchanged. It rests on completion and error, not on the cause. But the ceiling acceptance says nothing about the Hermite predictor on the tight step.

**What would separate them (one change each, not queued):** the ceiling cell with the tight-step guess forced to u_n *and* the one-step start, or ramp4 with the Hermite guess forced through. Both need Sanaa's ruling on the hot-bump predictor (round-1 verdict §9 item 1). v3 records every attempt, including the guard decision and its numbers on failed attempts (`scheme/READY_v3_failed_attempt_logging.md`).
