# Admissibility guard on the Newton initial guess (X4 scheme lane, 2026-10-15 ~20:00)

Trigger: Sanaa's finding (~19:20): a first step of a violent transient at 10³× the explicit limit gives inadmissible
predictor states (u < 0, so κ = κ₀T³ < 0). Every Newton-based scheme needs an admissibility guard on its initial guess.
She attributes the hot-spot failures at the two largest steps to exactly this, not to instability.

Scope here: the 3-D production code (`E31_lock_scheme/code/e31_run.py`, and the versioned copy `e31_run_x3.py` that runs
the X4 switches). Nothing was launched. No ORCD call was made. Nothing was killed or deleted.

## Bottom line

1. **There is no guard on the guess in the production code.** Every Newton solve forms its guess, then evaluates the
   residual G(guess) at once. The only test is that G0 is finite. A guess with p < 0 makes G0 non-finite (the Euler flux
   needs a sound speed), and the step stops with clause `nonfinite_before_solve` after 0 passes. There is no fallback.
2. **On the hot bump the guess is u_n itself, at every step, by construction.** This has held since E16 (arm ii, 2026-10-09).
   It covers the ramp, the Hermite step, the HEM-S step and the march. u_n is the accepted state, so it is admissible.
   **The recorded hot-bump failures are not inadmissible-guess failures.** Every failed step on record (34 failed step
   records: march, ramp, Hermite and trial steps, in all hot-bump entries of every lane, 64³ and 128³) had an admissible
   guess (`e16.pos_u0.positive = true`; min T = 0.393 at step 1). Zero exceptions.
   - At the two largest steps (2450× and 3000×), the cells failed at step 3 with `cap_hit` (10 passes without acceptance).
     The guess was admissible and **positivity was never lost** in any pass.
   - The non-finite failures (Hermite step 1 at 1000×, 2000×, 2450×; the ts1 start at 1000× to 3000×) lost positivity
     **in a later Newton iterate**: after pass 5, 8, 10 (Hermite) and 3, 9, 10, 9 (ts1). The guess itself was fine.
   - E16 already measured the SBDF2 predictor on the hot bump (arm i). Its output was **admissible** at 500×, 1000× and
     3000× (min p 4.2e-4, 4.0e-4, 3.6e-4). Positivity was lost in **pass 1**, i.e. in the first Newton update.
   So in this code the failure mechanism is the Newton update overshooting out of the admissible set, not the guess.
   If the 19:20 finding comes from another code (the laptop step study, or the JAX-Fluids lane), it does not transfer
   to E31 as stated. This is a contradiction between the finding and our records. I report it; I do not override it.
3. **The submitted hot-bump queue (job 26002023) cannot fail for this reason on its target arms.** E_deg3 + HEM-S, HEM-S,
   E_deg3, pe_run and the locked-E controls all start every solve from u_n. Only the predictor arms (`+hpred`, the X4
   Hermite predictor; `+psbdf2`, the SBDF2 predictor on the hot bump) can produce an inadmissible guess.
4. **I built the guard anyway (`+admguard`), off by default.** It is needed for the predictor arms and for the non-hot
   cases, where `nonfinite_before_solve` already sets ceilings (cloud 75×/100×, blast 10×/20×, slab 50×; X2 IDEAS
   add-on 1). Unit and static checks pass. An 11-cell add-on queue is prepared, not launched.

## Task 1. Where the initial Newton guess is formed

All steps go through one solver step (E10's step class): `E10_step_reuse/code/e10_reuse.py`.
- Line 377: `uP0 = S8.pred_exactL_pc(...)`, the guess. The name is looked up at call time, so every wrapper below changes it.
- Line 384: optional shift (item 4b; not used in Table 1).
- Lines 437 / 443: pass-0 residual G0 at the guess (`geval_extrap` with item 5, else `geval_cat`). This is the first f and
  the first slope tangent.
- Line 463–464: if G0 is not finite, the pass cap is set to 0 and the step ends with `nonfinite_before_solve`.
  **This is the only check.** No ρ, p, T test happens before line 437.

The guess-producing functions, innermost first (the wrapper order is set at install time):

| guess | where | what it returns | admissibility check |
|---|---|---|---|
| SBDF2 predictor, exact L | `E8_implicit_slope_first_march/code/e8_step.py:117` | solves (I − (2/3)dt L) u^P = SBDF2 right side by FGMRES with the heat block | none |
| hot-bump shim (E16) | `E16_positivity_and_heat_limit/code/e16_gpu.py:294` (arm test at 299) | arm ii: **u^P = u_n** (no solve); arm i: the SBDF2 predictor | none. It **records** `pos_info(u^P)` (line 308) for the step record. Diagnostic only. |
| implicit-Euler ramp predictor | `e31_run_x3.py:968` (`install_ramp_predictor`, installed at 2847) | on ramp steps with `+rampie`, and on every Hermite / HEM-S step (HERM on): (I − hL)u^P = u_n + hN_n via the SBDF2 solver with dt := 1.5h. On the hot bump it calls the E16 shim, so it still returns u_n. | none |
| X4 Hermite predictor P10 (`+hpred`) | `X4_hem_novelty/scheme/code/x4s_switch.py:368` (installed at `e31_run_x3.py:2849`, outermost) | u^P = E(X)⁻¹[F + h EW_{n+1} N^P + h EW_d (h Ṅ^P)], one heat-block application (line 401). Replaces u_n on the hot bump on march and ramp steps; inactive on the Hermite / HEM-S step. | none. It records `pos_info(u^P)` (line 412). Diagnostic only. |
| `+psbdf2` (hot bump only) | `e31_run_x3.py:637` | selects E16 arm i: the SBDF2 predictor instead of u_n | none, **and no record**: `post_step` writes `rec.e16` only for arm ii (`e31_run_x3.py:788–789`) |

The starts (each step inside them uses the table above):
- HEM-S start: `hems_start`, `e31_run_x3.py:1207`. One step through `hermite_step` (1068). Guess: u_n on the hot bump
  (the step record says so: `hermite.predictor = "u0 = u_n (hot bump)"`). No fallback: a failed HEM-S step is a failed start.
- Hermite start: `hermite_start`, 1113 (ramp fallback on failure). Two half-steps: `herm2_start`, 1143.
- Ramp start: `ramp_start`, 2234. The history comes from the Taylor formula (`taylor_hist`, 918: u₋₁ = u₀ − s f₀); each
  ramp step's guess is the predictor above (u_n on the hot bump).
- ts1 / ts2 / oracle: 2311 / 1233 / 2324 (history only; the guess is again the predictor).
- `e31_run.py` has the same code; its line numbers are 5 lower (only the header differs).

**What happens when the guess is inadmissible:** f(guess) has p < 0 (so T < 0 and κ < 0) and a NaN sound speed. G0 is
non-finite. The step stops at once with `stop_fired = "nonfinite_before_solve"`, 0 passes. No cap, no floor, no fallback.
On the march this fails the cell. On a ramp or HEM-S step it fails the start. With `+hermite` / `+herm2` it triggers
the ramp fallback. Evidence that p < 0 gives a non-finite residual in this code: Hermite step 1 at 1000×, pass 5 reached
min p = −0.0118, and the next true residual is NaN (`G_norms_true[5] = nan`).

## Task 2. The recorded hot-bump failures

Source: `E31_lock_scheme/results/R/entries/*HOT_*` (lane R). Every hot-bump step record carries `e16.pos_u0` (min ρ, p,
T of the guess) and `e16.pos_per_pass` (the same after each Newton pass). So the question is answered from records; no
reproduction is needed.

Hermite step 1 (the "fails at every rung" result), 64³:

| M | clause | guess admissible? (min p, min T) | first positivity loss |
|---|---|---|---|
| 50 | cap_hit | yes (6.0e-4, 0.393) | never |
| 100 | floor | yes | never |
| 200 | floor | yes | never |
| 500 | floor | yes | never |
| 1000 | non-finite | yes | after pass 5: p = −0.0118 at [38,39,25] |
| 2000 | non-finite | yes | after pass 8: p = −1.5e-3 at [25,36,22] |
| 2450 | non-finite | yes | after pass 10: p = −2.1e-3 at [23,24,34] |
| 3000 | floor | yes | never |

The cells that did not complete (status `failed_step` / `failed_start`), failing step only:
- 2450× and 3000× (base, base+e36, +hermite, +oracle): step 3, `cap_hit`, guess admissible (min p 2.4e-4), no loss.
- ts1 start at 1000×, 2000×, 2450×, 3000×: step 1, non-finite, guess admissible, loss after pass 3, 9, 10, 9.
- 128³ at 2450×, 9800×, 12000×: ramp step 9, floor, guess admissible, no loss.

E16 (`E16_positivity_and_heat_limit/report/E16_report.md`, table 2.1) measured the SBDF2 predictor itself (arm i):
min p of u^P = 4.23e-4 (500×), 4.03e-4 (1000×), 3.63e-4 (3000×), all admissible. Loss came after pass 1.

Laptop reproduction: not done, and not needed (the quantity is recorded). Also not possible now: the restored save
HOT64_x2450 is still queued in E35 (not on disk), and WSL had 0.8 GB available (an E35 replay held 7.7 GB). The RAM
rule (MemAvailable ≥ peak + 1.5 GB) forbids any JAX run.

Consistency check (lesson L003): three independent sources agree. (a) The code: arm ii returns u_n, `e16_gpu.py:299`.
(b) The step records: `pos_u0` positive in every failed hot-bump cell, min T 0.393 = the background state. (c) E16's
separate measurement of the predictor. The 19:20 statement contradicts all three for this code, so it is reported as a
contradiction, not adopted.

## Task 3. The guard: `+admguard`

**Choice: the largest θ ∈ (0, 1] with u_n + θ(u^P − u_n) admissible.** Not the fixed fallback order.
- The admissible set {ρ > 0, p > 0} is convex in the conserved variables. (ρe = E − |m|²/(2ρ) is jointly concave for
  ρ > 0, because |m|²/ρ is the perspective of a convex function.) So along the segment from the admissible u_n, the
  admissible θ form one interval [0, θ*), with θ* > 0. Bisection finds θ*. Checked numerically: 300 random pairs, no
  exception (U8).
- θ → 0 is exactly u_n (u_n + 0·du == u_n, bitwise; U5). So the fallback order's last resort is contained in the rule.
- It keeps the predictor's direction. The order-based rule throws it away, and its middle option (SBDF2) costs a new
  FGMRES solve with the heat block. θ costs no f and no tangent: one fused reduction when silent, ≤ 62 when it fires.
- It is the rule of E35's R3 arm (`E35_robustness_cost_arms/code/e35_arms.py`, `bisect_theta`), so the laptop study and
  production use one definition. The bisection is copied, not imported (the deployed runner must not depend on another
  study's folder); U7 checks it equals E35's on 200 cases, bitwise.

**Admissible** = the E16 predicate the hot-bump records already use (`e16_gpu.pos_ok`): every component finite and
ρ > 0, p > 0, T = p/(ρR) > 0 in every cell. So κ = κ₀T³ > 0. Single source: the runner passes `pos_ok` itself.

**Code.**
- `X4_hem_novelty/scheme/code/x4s_admguard.py`: pure core `guard(un, uP, ok, xp)`, and `install(R31)`. The install adds
  the outermost wrapper of the step's predictor (after the ramp predictor and after `+hpred`), so it sees the guess the
  step will really use. Later X3 wrappers pass the guess through unchanged. Silent: returns the same array object.
  Fired: logs one line, puts the guarded guess into the E16 diagnostic state (so `e16.pos_u0` and the per-pass records
  follow the guess actually used), and adds the check time to `t_diag` (subtracted from the step wall, as the E16
  diagnostics are).
- Records: per step `rec.admguard` = {fired, theta, theta_bracket_hi, nonfinite_masked, source, raw (min ρ/p/T of the
  predictor output), guarded (same, after the guard), t_s}. Ramp, Hermite and HEM-S start steps carry it too (KEEP_RAMP
  gets the key). Row key `x4g` = rule + counters.
- Runner: `E31_lock_scheme/code/e31_run_x4g.py` (sha256 61f881fe...), built by `build_runner_x4g.py` from the committed
  `e31_run_x3.py@0ba042d5` (151f52a4...). 15 changed lines: header, the token, one install block, one row key. Chain
  script `e31_job_x4g.slurm` (6ea14984...). Job 26002023 runs `e31_run_x3.py`, which is untouched.

**Off = bit-identical.** Without the token the module is never imported, and the runner runs the same statements as
`e31_run_x3.py` plus `admg_info = None`. With the token and an admissible guess, the step receives the same object, so
the arithmetic is unchanged.

**Checks** (`code/x4_admguard_unit.py`, numpy only, Windows python, 2.4 GB free; WSL was not RAM-eligible) →
`checks/admguard_unit.json`: **PASS 11/11.**
- U1 silent: the same object comes back.
- U2 p < 0 in one cell (energy overshoot −50×): θ = 0.0196078 = the exact root of p(θ) = 0 (closed-form quadratic),
  bracket width ≤ 2⁻⁵². Raw min p −0.0415, guarded min p 1.5e-19.
- U3 ρ < 0: θ = the first root of ρ(θ) or p(θ) (p vanishes first here: 0.2499986 vs 0.25).
- U4 NaN / inf entries in the guess: masked (no move there), 2 counted, result finite and admissible.
- U5 θ* < 2⁻⁶⁰: θ = 0, result = u_n bitwise.
- U6 an inadmissible u_n is refused.
- U7 bisection = E35 R3's, bitwise (200 cases).
- U8 the admissible θ form one interval (300 random pairs, 2001-point grid).
- U9 wiring with a fake runner: outermost wrapper; silent → same object and `admguard.fired = false`; fired → the step
  gets the guarded guess, the E16 diagnostic state follows it, `t_diag` grows, `post_step` writes the record,
  `KEEP_RAMP` gets the key once, and a second install does nothing.
- S1 `e31_run_x4g.py` = the builder's output; the diff is exactly the 15 allowed lines.
- S2 fresh-process parse (X3 harness): OFF ids never import the guard and replace no function object; ON ids pass the
  option check. All 11 queue ids also parse (reach the setup stub, before jax).
- Not run: the CPU runner identity (TGV 10× with the token, bitwise vs the previous runner). It needs ~1.6 GB plus the
  1.5 GB reserve in WSL. The GPU identity cells head the queue instead.

**Caveat (declared, not changed).** The largest admissible θ puts the guess on the edge of the set: in U2 the guarded
min p is 1.5e-19, so T ≈ 0 and κ ≈ 0 in that cell. The next Newton update can leave the set again. A fraction-to-boundary
rule (e.g. 0.9 θ*) is the obvious follow-on. It would be a second change, so it is not in this arm.

**Limit of scope.** The guard acts on the guess only. The recorded hot-bump losses happen inside Newton (pass 1 in E16,
passes 3–10 in E31). That needs a different change: a positivity-damped Newton update. E16's arm iii tried it on pass 1
only, and pass 2 undid it because item 2 rebuilt the undamped update from the kept Krylov space. In E31's exact base
(`+e36`) item 2 is off, so a per-pass damping would not be undone that way. This is the change that addresses the
recorded failures. It is not built here.

## Task 4. The hot-bump queue (job 26002023) and the add-on

**Can the submitted arms fail from an inadmissible guess?**
- E_deg3 + HEM-S, HEM-S, E_deg3, pe_run (+ HEM-S), locked E: **no.** Every solve starts from u_n (arm ii), including
  the HEM-S step (`hermite_step` passes through the E16 shim; the ramp-predictor wrapper calls it with HERM on).
- `+hpred` (10 cells): **yes, possible.** The P10 guess replaces u_n on ramp and march steps. Recorded: `e16.pos_u0`.
- `+psbdf2` (5 cells): **possible**, though E16 found the SBDF2 output admissible at 500–3000× from an RK3 history (the
  E31 start differs: ramp + Taylor history). **Not recorded**: `rec.e16` is written only for arm ii.

**How to read the results when they land.** Yes, separate three failure classes. For each failed cell, take the failing
step's record (the march step, or `start.ramp_steps[i]`, or `start.hermite_step` for HEM-S / Hermite):
1. **Inadmissible guess:** `e16.pos_u0.positive == false`, equivalently `e16.first_positivity_loss.stage` starting with
   `"u0"`. For `+psbdf2` (no `e16` record): `stop_fired == "nonfinite_before_solve"` with `passes == 0`.
2. **Newton update leaves the set:** `e16.first_positivity_loss.stage == "after pass k"` (then a non-finite clause).
3. **Genuine non-convergence with admissible iterates:** `cap_hit` / `FAIL_floor_gt_1e-3` and
   `e16.first_positivity_loss == null`.
Only class 1 is a guess problem. Class 2 is a Newton globalization problem. Class 3 is the solver/scheme question. Every
recorded hot-bump failure so far is class 2 or 3.

**Add-on queue (prepared, NOT launched):** `E31_lock_scheme/code/queue_R_x4g_admguard.txt` (copy in
`scheme/queues/`), sha256 2f9d5910..., 11 ids, about 0.26 GPU-hours on an L40S.
- Identity first: `SMOKE|TGVm_64|x10|n43` (off path, fresh id) must read 5.218646823913908e-09 / 5.344722958653048e-09 /
  5.484508254404822e-09 at units 10/20/30, else STOP. Then `SMOKE|TGVm_64|x10|n3+admguard` (on path, guard silent): the
  same three numbers. Then one hot self-check with the guard on a predictor arm.
- Block A (asked for): E_deg3 + HEM-S and locked E at 1000× and 750×, with `+admguard`. **Prediction: the guard is silent
  at every step, and these 4 cells equal their X4hot twins bitwise in every error.** They test the guard's identity on
  the hot bump, not the scheme. If the coordinator wants to save GPU time, these 4 can be dropped.
- Block B (where the guard can act): `+hpred` and `+psbdf2` at 1000× and 750×, with `+admguard`. The `+psbdf2` cells
  also gain the guess-positivity record they lack today.
- Deploy first (sha-checked, `deploy_e31.sh`): `code/e31_run_x4g.py`, `code/e31_job_x4g.slurm`,
  `code/queue_R_x4g_admguard.txt`, `../X4_hem_novelty/scheme/code/x4s_admguard.py`.
- Launch line (for the coordinator, after Sanaa):
  `sbatch -J e31_X4g -p mit_normal_gpu --nice=200 --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_x4g_admguard.txt,E31_NICE=200 e31_job_x4g.slurm`

## Files
- `X4_hem_novelty/scheme/code/x4s_admguard.py` (c18d0658...), `build_runner_x4g.py`, `x4_admguard_unit.py`
- `X4_hem_novelty/scheme/checks/admguard_unit.json`, `admguard_unit.log`
- `E31_lock_scheme/code/e31_run_x4g.py`, `e31_job_x4g.slurm`, `queue_R_x4g_admguard.txt`; `X4_hem_novelty/scheme/queues/queue_R_x4g_admguard.txt`
- READY note: `E31_lock_scheme/LOG.md`, section `[X4G READY 2026-10-15 ~20:00]`.

**Update ~21:00.** The coordinator decided not to launch +admguard for now; it is kept ready. `e31_run_x4g.py` was then
rebuilt with a second token (+posdamp, see POSDAMP_20261015.md): new sha256 61dcd185..., 22 changed lines. Both unit
suites were re-run on it: PASS. The 11 ids of the +admguard queue still parse.
