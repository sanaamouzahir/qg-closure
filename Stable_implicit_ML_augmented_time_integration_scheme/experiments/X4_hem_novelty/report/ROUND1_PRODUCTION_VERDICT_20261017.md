# Production W-form, round 1: verdict (2026-10-17, Opus judge)

Data: fetch commit 5757af6c, ORCD job 26097951, one L40S. That is 21 entries (`E31_lock_scheme/results/R/entries/RHEMP__*` plus `SMOKE__TGVm_64__x10__n72`), the first two-step step and the last step JSON per id, and the job log `E31_lock_scheme/logs/e31_X4r2.26097951.log`. The full step sets were not fetched; every entry carries its own per-step records, which were enough.
- Code: runner `e31_run_x4r2.py` 4387a0d5, adapter `x4_re31_v2.py` 668a5960, step `x4_rhem2_v2.py` 11526ba5. The laptop files match these shas, and the log reports "sha ok" for all three.
- Comparators: the locked E-form (`OURS|…|+e36`, L at u_n, ramp K = 8), the E-form cubic (`+e36+edeg3`), the E-form exact-history start (`+e36+oracle+conv`), the cancelled full-Newton W reference (`RHEM|…`, job 26018473), and the W-form ceiling cells (job 26101337). Same error function and same same-grid reference throughout.
- **Every W-vs-E number is cross-formulation.**
- Read-only analysis. The only tool run was `x4r2_rescore_v1.py --plan` (no jax, no writes). Nothing was launched, edited or deleted, except that this file was written.

## 0. Verdict

**Round 1 does not deliver production numbers at the nominal rungs. 17 of the 20 non-identity cells halved at least once (the fetcher said 16), and two of those failed outright.**
- Only three cells ran at their nominal Δt end to end:
  - hot bump 64³ 200× (4 intervals);
  - strong heater 128³ 1500×;
  - hot bump 64³ 1000× +nopred, which is not the production predictor.
- Halving is permanent (§2). So a halved cell's error is the error of a different, smaller-step run that also re-ramps mid-window. It is not the nominal rung's error.
- The failures fall into three classes (§3, every failing attempt classified):
  1. **The tight first two-step step with the Hermite predictor as the Newton guess.** This hits the hot bump at 500× and 1000× (6 cells). It is the same mechanism as the E-form's `+hpred` failures.
  2. **Functional corrections on regular steps that fail to converge in 10 corrections.** This hits the strong heater at 450 / 1000 / 2600 / 3000× and the weak heater at 300×: 10 of the 17 first halvings. The full-Newton W reference completed the heater at 1000 / 1500 / 2600× and the weak heater at 300×.
  3. **Tight Newton backtracking that stalls at |G| ≈ 1.3e-6 or 5e-6, just above the floor-accept threshold 1e-6·(1 + |u|).** This hits 128³ restarts and the weak heater at 540×.
- Identity: n72 reads 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09 at units 10 / 20 / 30. That is bit-exact, and the log re-prints it after every entry.
- Other checks hold:
  - every converged shifted solve has rel_true ≤ 5.0e-11;
  - every error is finite;
  - the tangent weight is 2.324–2.364 f;
  - n_switch is 0 and there are 0 Newton corrections on every *accepted* regular step;
  - the regular-step ρ maximum is 0.198 (weak heater 300× and hot bump +nopred).

**One STOP (§4, Q3):** failing attempts leave no record, so the correction loop's conformance to ruling 35 on the failing steps cannot be judged. It is not a numerical contradiction. It does block any verdict on the functional-correction loop.

## 1. Fetcher's headline facts: verified, with corrections

| claim | verdict | evidence |
|---|---|---|
| 16 of 20 non-identity cells halved | **WRONG: 17** (15 `ok_halved` + 2 `failed_step`). The fetcher's list omits the weak heater 300× (halved at j5) | `row.status` / `row.halvings` |
| Hot bump 500× / 1000× (base, +embnd, +gstop, +nohess, +oracle) halved at j6 (oracle j2), from GMRES stagnation or backtracking failure | correct. 500×: backtracking at correction 3, \|G\| 6.45e-3. 1000×: stagnation at correction 2, rel 2.33e-3 (+nohess: correction 3, rel 1.15e-3; +oracle: correction 2, rel 1.99e-3) | log lines 172, 239, 306, 543, 647, 714 |
| +nopred 1000× did not halve, error 5.53e-5 vs 3.29e-6 for the halved base | correct numbers, wrong comparison: the two are not like for like (§2) | 5.5308e-5 and 3.2946e-6, both at the window end, unit 31000 |
| Heater: 450× halved at j8, 1000× 3×, 2600× / 3000× at j4, only 1500× clean | correct. 2600× n3 also halved at j4 | §3 |
| Weak heater 540× failed_step with 4 halvings, from j0 | correct. Never took a two-step step; last valid unit 202.5 | |
| +gstop heater 1000× failed_step | correct (4th halving at j39, a regular step at Δt/8, unit 10875) | |
| n_switch 0, rel_true max 5.0e-11, tangent 2.32–2.36 f | correct, **on accepted steps only** (§4) | |

Also, the fetcher's `an_r1.py` has a split bug. It takes "first2" = the first step with `modes`, and puts every later tight step into "regular". In halved cells this mixes re-start tight steps into the regular sums: the heater 1000× j15 alone is 40.2 s and 7 tight corrections. The splits below classify each step by `start` / `tight`, and they re-sum exactly to `row.totals` (f and wall, every cell).

## 2. Q1 + Q2: why the ceiling passed at 2000–3000× and round 1 halves at 500–1000×; permanent halving

**The configurations are identical.**
- Same entry kind RHEMP, same three files (same shas), same `parse_opts` defaults.
- Same start rule: `start_rule()` gives ramp4 on `HOT_CASES` (`x4_re31_v2.py:97–101`).
- Same tight first two-step step: `sch.step(S, dt, tight=first_two)` at `:463`, then `newton(..., tight=True)` (`x4_rhem2_v2.py:546–550`).
- Same GMRES cap: `GMRES_MAX = 60` and `GMRES_STAG = 1e-6` (`:93–94`).
- Same predictor and multigrid predictor (`:526–528`).
- The queue lines differ only in M:
  - round 1: `RHEMP|HOT_64|x500|base`, `RHEMP|HOT_64|x1000|base`;
  - ceiling: `RHEMP|HOT_64|x2000|base`, `x2450|base`, `x3000|base`.
- Both queues declare the production form of ruling 35 (ceiling: ruling 36, "the same RHEMP entry kind as queue_R_x4r2_round1.txt").
- So both jobs are the production configuration as built. The only reading open to question remains the one flagged in the ceiling verdict §3: is the first two-step step a "start solve" (damped full Newton)?

**What differs at run time: the predictor guard.** `step()` (`x4_rhem2_v2.py:529–538`) checks the Hermite predictor u^P against `lim = 3|u_n − u_{n−1}| + 0.5|u_n|`. If u^P exceeds that, it falls back to linear extrapolation, then to u_n. L is then set at the chosen u^P (`:540`).

| cell | tight first two-step step: guard recorded | Krylov vectors per correction | result |
|---|---|---|---|
| ceiling 64³ 2000× | `u_n` | 5 / 12 / 12 / 12 | pass |
| ceiling 64³ 2450× | `u_n` | 5 / 11 / 12 / 12 | pass |
| ceiling 64³ 3000× | `u_n` | 5 / 11 / 12 / 12 | pass |
| round 1, 1000× +nopred (u^P = u_n by construction) | `nopred_u_n` | 5 / 12 / 13 / 13 | pass |
| round 1, 200× n4 | `hermite` | 7 / 15 / 19 / 21 / 22 | pass (rising toward the cap) |
| round 1, 500× / 1000× (all arms but nopred), full Δt | **not recorded** (the attempt failed) | — | fail |
| the same cells' restart tight step at Δt/2 | `hermite` | 4 / 4 / 4 (3 / 3 / 3 nohess) | pass |

- **Reading (inference, labelled):** at 2000× and above, the Hermite u^P is rejected by the norm guard, so the tight step starts from u_n with L(u_n). That is exactly the +nopred configuration, and it passes with the same Krylov counts. At 500× and 1000×, u^P passes the guard, and tight Newton from that guess fails.
- This is the same mechanism the hot-bump E_deg3 verdict found in the E-form: "+hpred … make the guess worse than u_n on this case" (`HOTBUMP_EDEG3_VERDICT_20261016.md` §1, line 95). There every `+hpred` cell failed at 200–1000×, while the u_n guess passed 50×–2450×.
- The full-Newton W reference shows the same picture. Its exact-history 1000× cell fails the same step (stagnation at correction 2, rel 1.98e-3, guard `hermite`).
- **No contradiction: no STOP.**
- One correction to the ceiling verdict: all three 64³ ceiling cells, not only 3000×, took their tight step with the predictor guarded out. The ceiling acceptance therefore says nothing about the Hermite predictor on that step.

**Halving is permanent.**
- In the code, `dt *= 0.5; S = None` (`x4_re31_v2.py:489–490`), and nothing restores dt.
- The restart re-runs the start rule at the halved Δt (`:447`). On the hot bump that is a *second ramp4*, starting at unit 1000 (1000×) or unit 500 (500×).
- In the records, every regular step after a halving carries `dt/dt0` = 0.5, or 0.125 on the heater 1000× (from unit 7750).

| cell | first halving at (unit) | Δt after | share of the window run at the nominal Δt |
|---|---|---|---|
| hot bump 500× | 500 (tight step) | 250× + re-ramp | the first start only |
| hot bump 1000× (base, nohess, embnd, gstop) | 1000 | 500× + re-ramp | the first start only |
| hot bump 1000× +oracle | 1000 (exact) | 500× + ramp | none |
| heater 450× | 2700 | 225× | 2700 / 9000 |
| heater 1000× (base, nohess, embnd, gstop) | 7000 → 7500 → 7750 | 125× from unit 7750 | 7000 / 13000 |
| heater 1000× +nopred | 2000 | 500×, then 125× from unit 7750 | 2000 / 13000 |
| heater 2600× (n3 and ext) | 5200 | 1300× | 5200 / 13000 |
| heater 3000× | 6000 | 1500× | 6000 / 12000 |
| weak heater 300× | 900 | 150× | 900 / 2700 |

**Like-for-like comparisons that the data allow (same unit, same step size throughout):**
- **Hot bump 1000× +nopred vs the E-form, at unit 31000** (+nopred has L at u_n, like the E-form):

  | | +nopred error | ratio |
  |---|---|---|
  | E-form cubic `+e36+edeg3`: 5.3671e-5 | 5.5308e-5 | **1.031** |
  | locked E `+e36`: 5.7273e-5 | 5.5308e-5 | 0.966 |
  | E exact-history start: 4.4464e-5 | 5.5308e-5 | 1.244 |

  - The fetcher's "5.37e-5" is the cubic E-form at the same unit 31000.
  - Against the cubic E-form the ratio stays 1.024–1.036 at every unit from 4000 to 31000. With L in the same place, W ≈ E to within 3.6 %.
- **Errors before a halving are genuine nominal-Δt errors**, because a later halving cannot change an earlier state. That gives the heater 1000× up to unit 7000 and the 3000× up to unit 6000 (used in §7).
- **No nominal-rung production twin exists for any halved cell.** The 3.29e-6 of hot bump 1000× is not a 1000× number, and not even a clean 500× number. Most of its gain comes from the second ramp: at unit 2000, the halved cell reads 5.79e-5, while the nominal-Δt +nopred reads 6.43e-4 (11.1×). The ceiling verdict §4 already showed that the first full-size step across the bump transient sets the error peak. The halved cells skip that step.
- Consistency check: nopred's maximum is 6.43e-4 at unit 2000 and its end value 5.53e-5, so max/end = 11.6. That matches the ceiling cells' 12.5–12.9 and the E-form's 11.6–11.9. The halved cells read 38 (1000×) and 19.5 (500×), because their history is different. The numbers cohere.

## 3. Every failing attempt, by step class (31 attempts in 17 cells)

| class | attempts | cells (first halving) | messages |
|---|---|---|---|
| tight first two-step step, full Δt, hot bump 64³ | 6 | 500×, 1000× base / nohess / embnd / gstop / oracle | GMRES stagnation at correction 2–3 (rel 1.15e-3 – 2.33e-3); 500×: backtracking at correction 3, \|G\| 6.45e-3 |
| regular functional step | 12 | heater 450× j8, 1000× j9 (×4 arms), +nopred j4 / j16, 2600× j4 (×2), 3000× j4, +gstop j39, weak heater 300× j5 | "no convergence in 10 corrections" |
| tight first two-step step after a 128³ restart | 9 | heater 1000× j11 / j13 (×4 arms), +nopred j18, weak heater 540× j3 / j5 | backtracking at correction 6–9, \|G\| 1.27e-6 / 1.32e-6 (heater), 5.43e-6 / 1.25e-6 (weak heater); nopred j18 "no convergence" |
| start solve (half2) | 2 | weak heater 540× (first start, Δt then Δt/2) | no convergence; backtracking \|G\| 4.99e-6 |

The first halving in each cell: 6 on the tight step (all hot bump), 10 on regular functional steps (all heater and weak heater), 1 in the start (weak heater 540×).

**The residual floor in tight Newton (class 3).**
- The heater 3000× tight step at full Δt (`steps/…x3000__ext/step_00003.json`) shows quadratic convergence down to |du| 7.2e-6. After that, backtracking cuts λ to 0.5, 0.5, 0.125, 0.0625, then 0.0039, and the step finishes as `tight_floor` at |G| = 1.063e-6. That is accepted, because the code's test is |G| ≤ 1e-6·(1 + |u|), at `x4_rhem2_v2.py:415`.
- The failing heater restarts stop at |G| 1.27e-6 and 1.32e-6, within 25 % of that accepted floor.
- **Inference:** these halvings come from the floor-accept threshold, not from divergence. In each heater 1000× arm, 2 of the 3 halvings are of this kind, and they cost two of the three Δt halvings (1000× → 125×).
- The floor's source is not determined. Two candidates, both untested:
  - the active positivity limiters (the row records `limiters: on`), which make f non-smooth;
  - the inner-solve residual (1e-10 relative) amplified by the stiff weights.
- The +gstop failure at j39 fits the same picture. There the stop target 0.1·e_prev ≈ 1.5e-7 sits below the |G| levels of about 1e-6 seen in Newton. The base rule multiplies by the lagged rate (0.0081 in j55), so it passes where gstop cannot.

**The full-Newton W reference completed the same heater rungs.**
- `RHEM|H1_128|x1000|ext`, `x1500|ext` and `x2600|ext`, and `RHEM|Q1a_128|x300|base`, all have status ok and no halvings.
- Production halves at heater 1000× / 2600× / 3000× and weak heater 300×, and the first failure is always a regular functional step, 1–6 steps after the start.
- The two builds differ in two things: the loop (functional vs Newton every correction) and the start (half2 vs one-step).
- Ruling 30 puts every heater start within 2 % of the exact start. **Inference:** the functional loop is the likely cause. The one-change test is `+newtonk`, which is built but not queued.

## 4. Q3 (STOP): n_switch = 0 everywhere, yet corrections fail. Is the Newton fallback reached?

The code explains why the two facts do not contradict each other:
- On a StepFail, the failing step's record is never built. `rec` is created only on return from `step()` (`x4_rhem2_v2.py:567–571`).
- The counters live in `self.cnt` and are reported only as a difference from the snapshot at step start (`rec.update(self.cnt.diff(s0))`). The next step takes a fresh snapshot.
- The adapter then discards the attempt's solve log (`prob.take()` at `x4_re31_v2.py:482`) and resets j (`:491`).
- So `n_switch = 0` is a statement about accepted steps only. **No failing attempt's ρ, switch, correction count or rate history exists anywhere** (entries, steps or log).

Is the fallback reachable? Yes:
- The switch is at `:477`: if ρ > 0.5, mode becomes newton and `n_switch += 1`.
- The 1-D bench fired it: Burgers 6 / 8 switches, hot spot N = 16 one switch (build doc §3 (d), (burg)).
- On the accepted 3-D steps, ρ ≤ 0.198, so no switch was due.

Whether it was reached on the 12 failing functional steps cannot be determined. Note that "no convergence in 10 corrections" is raised by both `corrections()` (`:511`) and `newton()` (`:443`) with the same text.

Against ruling 35's "functional corrections with the local contraction test and Newton–GMRES fallback":
- The loop is built as specified (rev 21:10 §5, line for line with bench1d).
- The switch fires only on the *predicted* contraction ρ. A functional iteration that stagnates with ρ ≤ 0.5 (for example at a residual floor) never reaches Newton; it fails at 10 corrections and halves Δt.
- That is a design gap, not a coding error against the text. Closing it with an observed-rate trigger departs from spec §5 and needs Sanaa's ruling.
- **The bookkeeping defect (failed attempts unrecorded) must be fixed before any re-run**, or the next round will be just as unreadable.

## 5. Q4: units, and the c-rounding rescore plan

Every error below is labelled with its unit. The window ends are 800, 7800, 15500, 31000, 9000, 13000, 13500, 12000, 2700 and 3780. Cross-cell comparisons appear only at a common unit.

`x4r2_rescore_v1.py --plan --glob 'RHEMP__*'` (no jax) lists **125 checkpoints dropped by the c rounding**, all at `c = N.000000001`:

| entry | dropped | window end among them |
|---|---|---|
| heater 450× | 4 (8325, 8550, 8775, 9000) | **9000** |
| heater 1000× | 30 (9375 … 13000) | **13000** |
| heater 1000× +nohess | 30 | **13000** |
| heater 1000× +embnd | 30 | **13000** |
| heater 1000× +nopred | 18 | **13000** |
| heater 1000× +gstop | 13 | none (failed at 10875) |

- `--apply` can recover only the **5 window-end errors**. On non-hot cases the state is saved only at the window end: `save_all = cfg["allst"] or case in R31.HOT_CASES` (`x4_re31_v2.py:418`, `:469`).
- The 120 intermediate checkpoints have no saved state. `--apply` would mark them UNRECOVERABLE and exit 2. Most of them also fall on units that carry no reference (e.g. 8325 = 37 × 225, while the references sit on the planned rungs' multiples).
- All 5 recoverable cells are halved. So even rescored, none of them is a nominal-rung error.
- `--apply` was not run.

## 6. Per-cell table and ablations (never pooled)

- f is the raw f count. Wall is the plain measured sum of step walls.
- "S / T / R" = start records (every start and re-start) / tight first two-step steps (every one, including re-starts) / regular steps.
- The cost of failed attempts is NOT included anywhere (§4), so every halved cell under-counts.
- Entry wall includes about 130–300 s of unit-cost timing.

| cell | status | error | f S / T / R | wall s S / T / R | entry wall s |
|---|---|---|---|---|---|
| hot 64³ 200× n4 | ok | 1.6213e-4 at the window end (unit 800) | 21 / 7 / 6 | 11.9 / 15.4 / 0.9 | 148.4 |
| hot 64³ 500× | ok_halved ×1 (250× after unit 500) | 1.9383e-6 at the window end (unit 15500), halved run | 38 / 4 / 122 | 20.8 / 2.6 / 15.5 | 181.5 |
| hot 64³ 1000× | ok_halved ×1 (500×) | 3.2946e-6 at the window end (unit 31000), halved run | 38 / 4 / 122 | 23.8 / 2.7 / 16.5 | 177.8 |
| hot 64³ 1000× +oracle | ok_halved ×1 | 8.3367e-7 at the window end (unit 31000), halved run | 16 / 4 / 122 | 6.2 / 2.6 / 16.4 | 158.7 |
| hot 64³ 1000× +nohess | ok_halved ×1 | 3.2946e-6 at the window end (unit 31000) | 44 / 4 / 122 | 22.5 / 1.8 / 16.6 | 182.2 |
| hot 64³ 1000× +nopred | **ok** | **5.5308e-5 at the window end (unit 31000)** | 22 / 5 / 87 | 17.8 / 9.3 / 11.9 | 158.7 |
| hot 64³ 1000× +embnd | ok_halved ×1 | 3.2940e-6 at the window end (unit 31000) | 38 / 4 / 122 | 24.0 / 2.6 / 12.1 | 172.8 |
| hot 64³ 1000× +gstop | ok_halved ×1 | 3.4895e-6 at the window end (unit 31000) | 38 / 4 / 148 | 23.9 / 2.7 / 18.9 | 181.2 |
| heater 128³ 450× | ok_halved ×1 (225× after unit 2700) | 4.4825e-5 at unit 8100 (window end 9000 dropped by c rounding) | 16 / 7 / 67 | 46.2 / 28.2 / 41.6 | 292.7 |
| heater 128³ 1000× | ok_halved ×3 (125× after unit 7750) | 1.2471e-4 at unit 9000 (end 13000 dropped) | 30 / 35 / 100 | 90.1 / 65.5 / 61.5 | 513.4 |
| heater 128³ 1000× +nohess | ok_halved ×3 | 1.2471e-4 at unit 9000 | 30 / 35 / 100 | **65.8 / 49.8** / 61.5 | 438.5 |
| heater 128³ 1000× +nopred | ok_halved ×3 (different halvings) | 8.2541e-5 at unit 10500 (end dropped) | 31 / 38 / 168 | 96.6 / 100.5 / 102.4 | 539.7 |
| heater 128³ 1000× +embnd | ok_halved ×3 | 1.2471e-4 at unit 9000 | 30 / 35 / 100 | 90.3 / 65.3 / 55.3 | 501.4 |
| heater 128³ 1000× +gstop | **failed_step** (4th halving, unit 10875) | 1.2472e-4 at unit 9000 | 30 / 36 / 85 | 90.3 / 66.0 / 48.8 | 502.2 |
| heater 128³ 1500× | **ok** | **2.7951e-4 at the window end (unit 13500)** | 9 / 5 / 21 | 40.1 / 48.6 / 15.2 | 270.0 |
| heater 128³ 2600× n3 | ok_halved ×1 (1300×) | none: no reference at unit 7800 | 19 / 10 / 0 | 104.2 / 125.5 / 0 | 401.0 |
| heater 128³ 2600× | ok_halved ×1 (1300× after unit 5200) | 2.9695e-4 at the window end (unit 13000), halved run | 19 / 10 / 12 | 104.3 / 125.5 / 8.7 | 410.1 |
| heater 128³ 3000× | ok_halved ×1 (1500× after unit 6000) | 3.4148e-4 at the window end (unit 12000), halved run | 21 / 41 / 6 | 140.0 / 226.0 / 4.3 | 541.8 |
| weak heater 128³ 300× | ok_halved ×1 (150× after unit 900) | 2.0167e-4 at the window end (unit 2700), halved run | 40 / 10 / 34 | 118.6 / 96.1 / 22.1 | 412.0 |
| weak heater 128³ 540× | **failed_step** (4 halvings; last valid unit 202.5) | none | 14 / 0 / 0 | 43.1 / 0 / 0 | 490.0 |

**Ablations, each arm against base in the same cell.** Hot 1000× arms share base's halving and dt history (except +nopred); the heater 1000× arms share it through j13 (except +nopred).
- **+nohess.**
  - Errors equal base to 6–7 digits (hot: 3.294633e-6 both; heater 1.247061e-4 at unit 9000 both). This agrees with the 1-D finding ("error identical") and with the round-1 reference.
  - It saves wall in Newton-heavy phases: heater start 65.8 vs 90.1 s (−27 %), tight 49.8 vs 65.5 s (−24 %); hot tight 1.8 vs 2.7 s.
  - Regular steps are unchanged, because the functional loop takes no tangent: 61.5 vs 61.5 s.
  - On the hot start it costs +6 f (44 vs 38) at −1.3 s.
- **+embnd.**
  - Error 0.9998× (hot, unit 31000); identical at heater unit 9000.
  - Regular wall −27 % (hot 12.1 vs 16.5 s) and −10 % (heater 55.3 vs 61.5 s).
  - Same f; C 6054 vs 6939 (hot).
  - The spec's "5× worse" is again not seen.
- **+gstop.**
  - Error 1.059× (hot, unit 31000).
  - Regular f +21 % (148 vs 122) and wall +15 %.
  - On the heater it fails (failed_step), where base completes.
  - The contraction-rate rule (ruling 31) is confirmed as the better choice.
- **+nopred.**
  - Hot: the only nominal-1000× completion (because the tight step's guess is u_n, §2).
  - Heater: worse than base. It halves at j4, regular f 3.43 vs 2.22 per step, regular wall 2.09 vs 1.37 s per step.
  - Its error is not comparable to base's (different dt history).
- **+oracle.** Exact history does not rescue the tight step: it fails at j2, which is the same class as base.

**Cost of the one clean production heater cell, 1500× (cross-formulation, same unit 13500, the window end):**
- W: f 35, march wall 103.9 s, error 2.7951e-4.
- Locked E: f 66 (30 + 36), march wall 134.7 s (21.4 + 113.3), error 2.7979e-4. So W is 0.999× in error, −47 % in f and −23 % in wall.
- Full-Newton W reference: f 32, wall 242.6 s, error 2.9078e-4. So production is 0.961× in error and −57 % in wall.
- W regular steps cost 2.17 s each, against 14.2 s for the E-form. The W start and tight step take 85 % of the W march wall: the tight step alone is 48.6 s, about 22 regular steps.

## 7. Q7: strong-heater order

- Only one heater cell, 1500×, is clean end to end. Too few clean cells exist for a ladder.
- Checkpoints before the first halving are nominal-Δt errors (§2). They give 3 usable pairs at common units:

  | pair | unit | observed p |
  |---|---|---|
  | 1000× vs 1500× | 3000 | 0.749 |
  | 1000× vs 1500× | 6000 | 0.950 |
  | 1500× vs 3000× | 6000 | 0.781 |
  | 1000× vs 3000× | 6000 | 0.844 |

- Identity: 1.4700 × 1.7185 = 2.526, which equals the 1000→3000 ratio. It holds.
- The 3000× checkpoint at unit 6000 is a tight step that ended at the residual floor (|G| 1.06e-6). That is negligible against an error of 2.8e-4.
- The full-Newton W reference gave 1.01–1.06 for the same 1000→1500 pair at 3000 / 6000, and the E-form 0.80–1.02.
- **First order on the strong heater: confirmed qualitatively, and not changed by the production form.**
- Independent check: before a halving, W tracks the locked E within 0.999–1.025 at every heater checkpoint after the start (heater 450× to unit 2700, 1000× to 7000, 1500× everywhere). After a halving the ratio falls steadily: 450× reaches 0.680 at unit 8100. That is what first order predicts when Δt halves.

## 8. Other consistency notes

- Hot bump 200× n4: W with the Hermite predictor is **1.306× the locked E** at unit 800 (1.473× the E exact-history start).
  - This agrees in direction with the 1-D ablation: the hot spot with L at u_n is 1.50 / 1.25 / 1.13× more accurate than with L at the predictor (build doc §3 (abl)).
  - So it is not a contradiction. But the production placement of L costs accuracy on the hot bump, in 3-D too, and the round has no nominal-rung production cell above 200× on the hot bump to size it.
- Weak heater 300× before its halving: W/E 0.987–0.992 at units 600 and 900.

## 9. For Sanaa: decisions, one change each

1. **Hot-bump tight first two-step step.** Recommended: Newton guess = u_n on the tight step only. This needs no ruling if read as a guard choice.
   - Evidence that it works: ceiling 2000–3000× (guard u_n), +nopred 1000×, and the E-form u_n-guess ramp at 50–2450× all pass this step. Every Hermite-guess attempt at 500–1000× failed, in both formulations.
   - It is a narrower change than the ceiling report's options: (i) a preconditioned outer GMRES; (ii) a functional first step. Re-test on hot bump 500× / 1000× and on 128³ 2450×.
   - L placement on that step is a separate question: the ceiling cells had L(u_n) because of the guard.
2. **Record failed attempts** (the STOP). Write a step record with ρ, modes, rate, |G| and du per correction on every StepFail, and count its cost in the totals. This is required before any re-run, and it is the machine check for this class.
3. **Heater functional loop.** Queue `+newtonk` (built, OFF) on heater 1000× / 2600× / 3000× and weak heater 300×. That separates the loop from the start, against the full-Newton reference that completed these rungs. Whether to add an observed-rate trigger for the Newton fallback needs your ruling (it departs from spec §5).
4. **Tight-solve floor.** The floor-accept test |G| ≤ 1e-6·(1 + |u|) sits right at the observed 128³ floor (accepted at 1.06e-6, failed at 1.27–1.32e-6). Record |u| and the floor source first; changing the threshold is one change and needs a ruling on the tolerance.
5. **Rescore `--apply`.** It recovers 5 window-end errors, all on halved cells. Low value; do it only alongside the next GPU job.
6. **Ablation readings (none ruled yet).** Keep the contraction-rate stop (gstop is worse and fails on the heater). nohess is error-neutral and saves 24–27 % of Newton-phase wall. embnd is error-neutral and saves 10–27 % of regular wall.
