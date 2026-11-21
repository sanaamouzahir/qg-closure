# hermLOCKED 3-D: every rule of Sanaa's table, today against hermLOCKED

Spec: `experiments/spec/HERM_LOCKED_spec_20261118.md` (binding, not edited).

**Today** = the 3-D HERM as the cs16 sweep ran it. That is `integrators/scheme/rhem3.py` with preset g10p, rules g7.
The blob is identical on cs-20261116, benign-v1-20261118 and at the sweep commits 833a6f88 / 8d9b61a4. Line numbers below
are of that blob. The same line numbers appear in the step-by-step audit of 17 Nov.

**hermLOCKED** = `integrators/scheme/hermlocked.py` (`make`, `install`, `patch_nof_core`), on branch
hermlocked-3d-20261118, made from cs-20261116. No existing file is edited. Each change has its own flag. All flags off
reproduces rhem3 g10p bit for bit (test (2)).

## Full step

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | Matches table? |
|---|---|---|---|---|
| L: L(u_k), re-formed before every pass; r rebuilt | rhem3.py:2531-2538 (L at u_P), 3113 (re-formed at every iterate) | same code (hermlocked.py does not touch it) | no | yes |
| Predictor: **rational on every full step** (ruling 5, 18 Nov evening; supersedes R6 / O3; was: quintic, rational on the first step after the start) | rhem3.py:2231-2302 (pmode = o['pred'], 2232; g10p sets 'quintic'; 2233-2234 rational when e_prev is None and not after a fallback) | rhem3's option pred = 'rational' on the instance (hermlocked.py install, flag `predictor_rational`): the production rational_pred path (rhem3.py:2216-2229) on every full step, no re-implementation | **yes** (flag `predictor_rational`) | yes |
| Predictor guard: replace u_P if inadmissible or ‖u_P − u_n‖ > 3‖u_n − u_(n−1)‖ + 0.5‖u_n‖; replacement 2u_n − u_(n−1), else u_n (as 1-D) | rhem3.py:2265-2296 (guard 2267-2273; with the rational predictor free_pred is False, so the quintic-to-rational branch 2281-2285 is unreachable and a fired guard goes to 2u_n − u_(n−1) if admissible, else u_n, 2287-2294) | same code | no | yes (identical to the 1-D rule: no STOP) |
| Order of tests: non-finite, threshold accept, rate reject, θ accept, exit, cap | rhem3.py:3076-3079 / 3088-3091 (non-finite), 2999-3012 (_v3_decide: threshold, rate, θ), 3119-3121 (cap). No exit. | the same, plus the exit test inside the wrapped _v3_decide, after rhem3's three tests and before the cap: hermlocked.py:115-130 (exit_decide, hermlocked.py:77-88) | yes (exit added) | yes |
| Non-finite: ‖d_k‖, q_k or u_(k+1) not finite → reject | rhem3.py:3076-3079 (rate_nonfinite), 3088-3091 (diverged) | same code | no | yes |
| Threshold accept: ‖d_k‖ ≤ τν from k = 0, τ = 3e-10 | rhem3.py:3005, 3033 (floor = newton_tol = 3e-10, g10p rhem3.py:371-377) | same code (hermlocked.py:37 TAU = the g10p value, asserted by the test) | no | yes |
| Rate reject: q_k > 1 from k = 2 | rhem3.py:3007-3009 | same code | no | yes |
| θ accept: F(q_k)‖d_k‖ ≤ θ e_ref from k = 2 (F = fac_g7, clip 0.98) | rhem3.py:3010-3011, fac_g7 rhem3.py:703-709 | same code | no | yes |
| Carried rate c: not used | not read by _passes_v3 | same | no | yes |
| Exit rule: from k = 2, when no test decided; T = max(τν, θ·e_ref/F(q_k)), F clipped at q̃ = min(0.98, q) (R1, 18 Nov); j = ⌈ln(‖d_k‖/T)/ln(1/q_k)⌉; reject if k + j > 19; full steps only | none (in the 4-arm job only: experiments/S5_3d/nn2_inloop1/cs16/r4_rules.py at 631b422c, with the unclipped target θe_ref·(1−q)/q) | hermlocked.py: passes_needed / exit_decide / _log / install_exit_rule verbatim from r4_rules.py (test checks); exit_target = the clipped target (exit_target_table, R1); the 4-arm body kept as exit_target_4arm (record only); installed with B = 19 | **yes** (flag `exit_rule`) | yes |
| Slow-pass rule: none | none under v3 | none | no | yes |
| Cap: no decision at k = 59 → reject | rhem3.py:95 (PASS_CAP 60), 3119-3121 | same code | no | yes |
| No e_ref yet: only the threshold accepts; the exit uses T = τν | rhem3.py:3010 (θ only when e_ref exists), 3019 | same; exit_target returns floor·ν with no e_ref (hermlocked.py:69-74) | no (the exit part is new with the exit rule) | yes |

## After the step

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | Matches table? |
|---|---|---|---|---|
| Accept guard: u finite, ‖u‖ ≤ 1e6(1 + ‖u_n‖), admissible; else fallback | rhem3.py:1452-1458 | same code | no | yes |
| α = −(1/36)N_(n−2) + ¼N_(n−1) + ¼N_n + ½hṄ_n − (17/36)N_(n+1) + (1/6)hṄ_(n+1) | rhem3.py:2392-2393 (alpha_parts, ALPHA3) | same code | no | yes |
| Estimate e = (3/10)h‖α‖; also record ‖h E(X)⁻¹(3/10)α‖, not used, not charged | rhem3.py:2396, 2414-2416 (bound used); exact estimate not recorded | bound unchanged; exact estimate recorded at hermlocked.py:151-210 (step record `e_exact_rec` and `sch.hl_est_log`). The ledger, counters, audit, warm-start stores, solve log and timers are restored after the action, so nothing is charged and nothing is traced. | **yes** (flag `exact_est_record`) | yes |
| e_ref ← e after every accepted full step; a fallback does not change it | rhem3.py:1468-1474 (accepted steps only), 3019 | same code (test (4) checks that fallbacks leave e_ref unchanged) | no | yes |
| Retry: none | rhem3.py:2531-2538 (one attempt, no retry) | same | no | yes |

## Fallback

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | Matches table? |
|---|---|---|---|---|
| Schedule: Δt/2 + Δt/2 with HERM₁; a failed piece halves down to Δt/32; past that the run stops as failed | rhem3.py:441 (halves), 1528-1548, 1695-1705 (depth ≥ 4 → StepFail; depth 0 = Δt/2, depth 4 = Δt/32), march3.py:73-76 (run fails) | same code (hermlocked.py:42 MAX_DEPTH = 4, documented; test (4) forces a failing piece: smallest h = Δt/32, then StepFail) | **no: today's depth-4 limit already equals Δt/32** | yes |
| Piece solve: L(u_k) every pass; accept ‖d_k‖ ≤ τν; reject q_k > 1 from k = 2, 60 passes, non-finite | rhem3.py:1725 → _piece_v3 3129-3241 | same code (the exit rule is not installed on pieces: test (3)/(4)) | no | yes |
| After a fallback: the next step is a full step | rhem3.py:376 (skip_after_fallback off), 1584-1599 | same | no | yes |

## Start-up

| Rule | Today (file:line) | hermLOCKED (file:line) | Changed? | Matches table? |
|---|---|---|---|---|
| Ramp: Δt/16, Δt/16, Δt/8, Δt/4, Δt/2, then Δt/2 + Δt/2 twice | rhem3.py:2112-2148 | same code | no | yes |
| Sub-step solve: accept min(1, q_k)‖d_k‖ ≤ τν (was 1e-7ν) | rhem3.py:437 (START_TOL_1D 1e-7), 829 (floor_knobs start_tol), 1745, 1830 | rhem3's own option start_tol = 3e-10: hermlocked.py:220-231 (construction), 245-246 (driver-built instances). Pieces do not read it under v3 (rhem3.py:1725 returns to _piece_v3 first), so nothing is split. | **yes** (flag `start_tol`) | yes |
| Cost: excluded | rhem3.py:2127 (component "start"), nof.py:505-509 | same | no | yes |

## Changes made against Sanaa's list (3-D: "Exit rule added. Start tolerance 1e-7 → 3e-10. Exact estimate recorded")

| Her item | Flag | Made |
|---|---|---|
| Exit rule added | `exit_rule` | yes (the 4-arm job's code, B = 19, full steps) |
| Start tolerance 1e-7 → 3e-10 | `start_tol` | yes |
| Exact estimate recorded | `exact_est_record` | yes (not used, not charged) |
| Rational predictor on every full step (ruling 5, 18 Nov evening) | `predictor_rational` | yes |
| u_Q not formed and not charged (Sanaa, 18 Nov evening, as 1-D ruling 5) | `no_quintic` | yes |

No other rule differs. No STOP.

## Exit-rule target: R1 (Sanaa, 18 Nov) applied

Until eda35cef the 3-D exit rule used the 4-arm job's target θ·e_ref·(1 − q)/q with the unclipped q. Ruling R1 (campaigns spec v2, 3.1): both codes use the clipped F. hermlocked.py `exit_target` now returns `exit_target_table` = max(τν, θ·e_ref/fac_g7(q)), the same formula as 1-D `hermlocked.exit_target` (test: bit-equal T, equal j and verdict on 2,700 points against the 1-D code at 60e071a3).

- For 0.98 < q < 1 the clipped T is larger (fewer passes predicted): at q = 0.99 it is θe_ref/49 against 0.0101·θe_ref.
- For q ≤ 0.98 the two are the same number in exact arithmetic but **not always to the last bit**: θe_ref/(q/(1−q)) and θe_ref·(1−q)/q round differently, at most 2 ulp apart (1,463 of 4,116 grid targets differ). j and the verdict were identical at every grid point. Spec 3.1 asked for equality "to the last bit"; that cannot hold (the G1 STOP). **Ruling (Sanaa, 18 Nov evening): keep θ·e_ref/fac_g7(q) (the 1-D form, as implemented); test 3.1(d) is "within 2 ulp of the 4-arm target, with identical j and verdict at every grid point"** — it passes (≤ 2 ulp; 0 j differences over 16,464; 0 verdict differences over 296,352).
- Measured effect on stored records (4.1): 0 flipped verdicts over 2,535 exit tests with 0.98 < q < 1.

## Record-only additions (R2, spec 3.2)

`integrators/scheme/hermlocked_rec.py` (new): instance wrappers that only read. Recorded: exit values (T, j, k + j, acted) on every exit test of a full step (would-be values on the control arm); the bound and the exact estimate of every accepted full step; GMRES per pass (real and complex iterations, tolerance, warm tried/used, solves at the cap) from the problem's solve log; start-pass rows; ledger deltas per step / attempt / piece / start sub-step. Test: records on == records off bit for bit (states, counters, ledger, e_log, v3 counters, pass sequences, pieces, accepted states, floor knobs, exact-estimate log, start and piece logs, pass_hook stream), flags on / off / exit acting, with and without forced rejections.

## Run driver (spec 3.3)

`experiments/S5_3d/hermlocked/hl_driver.py` (+ `hl_tables.py`, `section9.py`): the production path (wp_solver → nof → hfa / march3) with the Part I case wired as ltj job 'hl', `patch_nof_core` with the arm's flags, the recorder, and the Section 9 files written after the run. Refuses a preset other than g10p, any flag set other than all on (arm locked) or all off (arm control), another case, and a run folder that already has records. Writes the plan row before any import. The plan table (`plan_TGC_64.csv`): 32 rungs × 2 arms = 64 rows (rulings 18 Nov evening: the 6 PT5_64 rungs are included; the 7.2 control arm is triggered, item 11 marks the stored runs invalid). B stays 19 (R7). Not executed beyond unit tests (the dry run is Section 5).

## The differences from today are exactly the listed changes

Listed: the exit rule with the clipped target (flag `exit_rule`), the start tolerance 3e-10 (flag `start_tol`), the exact estimate recorded (flag `exact_est_record`, not used, not charged), the rational predictor on every full step (flag `predictor_rational`, ruling 5), u_Q not formed and not charged (flag `no_quintic`); plus the record-only additions above. All flags off reproduces rhem3 g10p bit for bit (test_hermlocked (2), rerun in test_hermlocked_g1); the records change no state, counter or ledger entry (test_hermlocked_g1 3.2).

## Tests

`integrators/tests/test_hermlocked.py`: 49/49 pass on the laptop (48 at eda35cef; the copy check now excludes the target, and one check of the clipped target was added). `integrators/tests/test_hermlocked_g1.py`: 57/57 (3.1(d) as amended by the 18 Nov evening ruling; 56/57 at fd7febf4 under the strict form). It uses the 24-point numpy toy marched by the
production march3. It covers:
- the copy of the exit-rule code;
- the pure formulas;
- flags off equal to rhem3 g10p bit for bit (4 runs, with and without injected rejections, plus the pass_hook event stream);
- each flag alone;
- the table rules (test timing per pass, e_ref under fallbacks, piece depth Δt/32 then StepFail, start tolerance at every
  ramp solve).

The recorded exact estimate equals, to the last bit, the e of the same first step under est_mode 'sharp'.

## Ruling 5 (18 Nov evening): the rational predictor — cost and records

- With the flag on, every full step's predictor is rhem3's own rational path, the one that today serves only the first step after the start. Its cost is charged exactly as today's rational path. The ledger keys charged before pass 0 of an accepted step, on the toy, are: L_form[3d] (L at u_n, and the pass-0 L at u_P); solve_r and solve_c with gmres_it_r/c, solve_setup_r/c and the info keys vcycle_r/c and warm_resid_r/c (the one E⁻¹ action); L_apply, axpy, scale and vop (the N combinations and the Horner sums); norm and admissible (the guard).
- The quintic kernel is still evaluated and charged inside component `pred` (5 axpy + 1 scale), exactly as on today's first step. Its result is not used.
- Records: steps.csv `predictor` shows the branch (rational | linear | u_n), and `guard_fired` shows whether the guard replaced it.
- Test (test_hermlocked_g1, ruling 5): with this flag alone, every full step is rational, while today's run is quintic after the first step. The first counted step is identical bit for bit (rational in both). The options differ only in `pred`, and nothing else of the lock is switched. All flags off is still g10p bit for bit.
- The Section 7.5 pilot is dropped.

## Job steps (campaigns spec v2 Sections 5 and 7; rulings 2, 3 and 5)

`hl_job.py`, `hl_v2price.py`, `hl_cpu.slurm`, `hl_gpu.slurm`, `hl_code_files.txt`; `hl_driver.py identity`.

1. **Stage (CPU):** the only job that reads /orcd/pool. Every copy is checked by sha256 (source = copy). The setup record's pool paths are moved to the copies (only those strings). The V2 inputs and the price-root layout of hfa_report are staged.
2. **Reference rebuild (GPU):** ltj.py ref, lean job 1's own command. Every one of a8b44bab's 292 state sha256s, and the start's, must match. Otherwise STOP, with no fallback.
3. **Dry run (GPU):** 3 steps after the start. The price-key check uses the V2 report's rule and cost3d's rule; hfa_report.flat_run is run on the staged root; and the V2 protocol must be reproduced. The run is on the GPU because the price tables are per GPU model, so a CPU run cannot be priced by the production path.
4. **Smoke (GPU):** the Section 10 record checks, the V2 price, and the measured peak memory.
5. **Campaign (GPU):** the identity run first, alone. Then 52 runs, longest first. Caps are 1.8 × the smoke peak, Σ ≤ 0.9 × card, at most 10 processes. Then the V2 pricing (rcs.py's own quad_tables / cost_feq_q; it reproduces the published V2 HERM table, 12 of 12 numbers).

## Two added rungs and the re-stamp (Sanaa, 18 Nov evening)

- **Rungs N 284 and 310** are added (Sanaa: "about 290 and 315"; the sweep's cheapest HERM run sat in the 260 → 339 gap). There are now **56 runs**: 28 rungs × the locked and control arms.
  - Both ladders the plan merges are geometric in Δt: the stored TGC ladder steps by a factor of 1.4, the spec list by √2.
  - So the gap is split into three equal Δt ratios: N = round_half_up(260·(339/260)^(i/3)), i = 1 and 2, giving 284 and 310 (ratio 1.0925 per step).
- **Re-stamp under a newer code tree** (`hl_cpu.slurm` with HL_RESTAGE=1):
  - The old stamps (TREE_hl.txt, CODE_SHA256_hl.txt, STAGED_SHA256.txt, done/stage.json, done/ref_check.json) are moved to done/prev_tree_<old>/. They are kept, never overwritten.
  - Stage re-verifies every staged file in place: identical bytes copy nothing, and a difference is a STOP.
  - `hl_job.py refcheck` re-compares the existing rebuilt reference with a8b44bab, with all 292 sha256 required. It never rebuilds.

## no_quintic (Sanaa, 18 Nov evening, as 1-D ruling 5)

- Today, rhem3 forms u_Q on every full step, even when the predictor is rational (rhem3.py:2237-2240): it charges 5 axpy + 1 scale in component `pred`, then calls the quintic kernel.
- Under stop rule v3 with the rational predictor, nothing reads u_Q. The retry that would read it (rhem3.py:2570-2578) is unreachable, because v3 returns at 2531-2539.
- Flag `no_quintic` (hermlocked.py `install_no_quintic`, instance wrappers, rhem3 untouched):
  - each full-step attempt arms the skip;
  - the first two charges of component `pred` must be exactly (axpy × 5, scale × 1), in that order, or an AssertionError is raised; they are swallowed;
  - the next quintic kernel call returns None and computes nothing.
- The flag requires `predictor_rational`, and the all-on set includes it.
- Test (test_hermlocked_g1), with predictor_rational on, flag on against flag off, with and without records and forced rejections:
  - states, counters, e_log, pass sequences, pieces and exact estimates are bit-identical;
  - the ledger differs by exactly 5 axpy + 1 scale in `pred` per full-step attempt.
- The predictor ledger keys listed for ruling 5 above therefore lose those 6 vector operations per step.

## Sanaa's GO after the dry-run STOP (18 Nov evening)

- **(b)** For the locked arm only, nof's scheme check now skips exactly the lock's two option changes, `pred` and `start_tol` (`hl_driver.declare_lock_overrides`). The control arm's list is untouched (tested).
- **(a)** In-run pricing is off for this case: G10P_PRICE_ROOT is unset in hl_gpu.slurm and in every run's environment. nof then records rc 6 ("not priced"), which is accepted. All costs come from hl_v2price, which uses the V2 report's own code.
  - The reason: the case's V2 per-key table has negative linear solve intercepts, and the production in-run pricer refuses negative prices.
  - Dry-run check (c) is now the V2 key coverage plus the V2 reproduction.
- **Done marker:** a run counts as done only when its `hl_records/runs.csv` exists and nof's rc is 0 or 6. A step-limited dry or smoke run is also accepted at rc 5, but only when "cost priced" is the one failed smoke check. Anything else, rc 2 included, is a failed run and is listed in `done/price.json`.

## Rulings 6 and 7 (Sanaa, 19 Nov): the final 3-D lock and HERMES on it

- **Ruling 6: the final 3-D HERM lock** is the named flag set `lock6` (hermlocked.FLAGSETS):
  - ON: exit rule (clipped F, B = 19, full steps), start tolerance 3e-10, exact estimate recorded;
  - OFF: rational predictor and no_quintic, so the predictor is today's quintic, and rational only on the first step after the start.
  - New run column `steps_stopped_pass0`: accepted full steps that stopped at pass 0.
- **Ruling 7: HERMES on the lock.**
  - `hermlocked.install(..., allow_net=True)` puts the same lock changes on the production HERMES scheme: rhem5 via il_gen_nocap's IL2 arm, gate k ≥ 2 and min(1, q_Φ) > 0.2, uncapped, net in pieces, piece floor reads d, zero-mean projection.
  - The net path is not touched. Without `allow_net`, a pass net is still refused.
  - Arms (hl_driver.ARMS7):
    - herm_lock6 and hermes_lock6;
    - hermes_rational (the flag set of job 29607797);
    - herm_rational (trained case only, to complete the 2 × 2).
  - Cases:
    - the Part I case (28 rungs);
    - the trained conduction Taylor–Green vortex, κ(T) = 0.05 T³ (TGVL_64), at 12 rungs: 20, 33, 65, 130, 260, 520 and 1040, plus the gap fill 147, 184, 220, 284 and 310.
    - 132 runs in total.
  - nof's scheme check skips exactly the options the flag set changes: lock6 → {start_tol}; rational → {start_tol, pred}; all off → nothing.
  - **Gate (i)** (laptop toy, real rhem5): HERMES with the gate never opening equals HERM for all three flag sets. States, accepted states, ledger, e_log, counters, and pass and piece sequences are equal. rhem5's own gate counter and the `net_on` record field are set aside.
  - **Gate (ii)** (job): HERM and HERMES with all flags off reproduce the stored cs16 runs at κ₀ 0.1, N 73, bit for bit.
- **Prices (ruling 7), the case's own:**
  - **Part I case:** the rcs2 V2 cost, plus net calls × (net price − the table's axpy price). Net price = feq_measured + norm + axpy from the price-only table timed alone (`hl_table.py` = wp_table.py unchanged).
  - **Trained case:** the work-precision report's own code (wp_report.price_run + wp_report2's projection rule, C_measured_nn) on its own tables. Stage7 reproduces the published WP costs from the stored runs, or STOPs.
  - In-run pricing is off.
  - New run columns: `net_calls`, `net_fire_share`, `C_net`.
