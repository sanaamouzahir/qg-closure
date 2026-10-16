# rHEM₂(E₃) W-form, production form — round 1 + W-form cubic ceiling (2026-10-16)

Opus code lane. Orders: E31 rulings 30–41 (Sanaa, 16 Oct ~14:10), mainly ruling 35 (production-form round 1) and ruling 36
(cubic ceiling in the W-form). Spec: `inputs/RHEM2_DEPLOY_SPEC_rev2110_20261015.md`. It is a read-only byte copy of
`Downloads/RHEM2_DEPLOY_SPEC (1).md`, rev. 21:10 "functional corrections", sha256 ba3dda80…bd1; it is recorded in
`inputs/MANIFEST.md`. The 1-D reference is `bench1d_bundle_v2.zip` (sha256 76f3aed4…). It was unpacked into the
scratchpad and run with `python -I`. Its `core.py`, `schemes.py` (class `RHEM2`) and `run_ours.py` were read.

Nothing was launched, no running file was edited, and nothing was deleted. Sanaa's §A–§G agent spec is not on the laptop
(see §8).

## 1. What changed vs the round-1 runner (job 26018473: e31_run_x4r.py / x4_re31.py / x4_rhem2.py)

The round-1 files are untouched, because the running job imports them (L017). Everything new is in versioned files.

| file | sha256 | what |
|---|---|---|
| `scheme/code/x4_rhem2_v2.py` | 11526ba5… | the step; a copy of x4_rhem2.py@d1ee3112, with every change marked `[v2]` |
| `scheme/code/x4_re31_v2.py` | 668a5960… | the 3-D adapter, entry kind **RHEMP**; a copy of x4_re31.py@16eb352b |
| `E31/code/e31_run_x4r2.py` | 4387a0d5… | the runner. It is the deployed e31_run_x4r.py (21f0cf68) plus kind RHEMP: 13 changed lines, built by `scheme/code/build_runner_x4r2.py`. The old kind RHEM still dispatches to the v1 modules. |
| `E31/code/e31_job_x4r2.slurm` | see §7 | one job, no successor, `-t 3 h`, five gates |
| `E31/code/queue_R_x4r2_round1.txt`, `queue_R_x4r2_ceil.txt` | see §7 | the two queues; each starts with its identity cell |
| `E31/code/payload_X4r2_round1.sh`, `payload_X4r2_ceil.sh` | see §7 | ORCD deploy + preflight + sbatch, written by `scheme/code/make_x4r2_deploy.py` |
| `scheme/code/x4_rbench1d_v2.py` (+ `_run.sh`), `x4_rtoy_v2.py` (+ `_run.sh`) | — | the laptop checks (§3, §4) |

The production-form features of ruling 35, with where each one lives:

| feature (ruling 35 / spec rev 21:10) | status | where |
|---|---|---|
| W-form; one shared E⁻¹ action per weighted vector (Horner, then 3 solves) | kept from v1 | x4_rhem2_v2.py:235 (`einv`), :243 (`weighted`) |
| L at the predictor; the multigrid operator is rebuilt there | kept | :540 (`setL(uP)`); x4_re31_v2 `L3D` |
| predictor on the multigrid (its action uses L(u_n) and the same converged MG-GMRES solve) | kept | :528 |
| **functional corrections u ← u − G(u) with the local contraction test ρ = (29/48)Δt‖(J−L)δ_P‖/‖δ_P‖ ≤ 0.5, Newton–GMRES fallback for the rest of the step** | **new** | `corrections()` :446. ρ is computed at :472; the switch at :477 |
| stop rule rate_k‖δ_k‖ ≤ 0.1·e_prev against the sharp embedded estimate. rate₁ = max(min(1, crate_P), ρ) for a functional first correction and min(1, crate_N) for a Newton one. One crate per mode, updated after the 2nd correction (ruling 31) | **new** (line for line as bench1d `RHEM2.corrections`) | :484, :499, :505. More than 10 corrections → StepFail at :511 |
| one estimate per step (ruling 38), sharp form, one action | kept | :558 |
| inner shifted solves to TRUE relative residual 1e-10 (spec §3(1)) | kept (the E-form's 1e-3 is not used anywhere) | x4_re31_v2.py:65 `SOLVE_TOL` |
| **start = two half-steps (one-step member at Δt/2, twice); ramp K = 4 on the hot bump** | **new** | `start_rule()` :610. half2 at :619; ramp at :629 |
| start solves by damped full Newton (residual backtracking); the first regular step is tight and seeds crate_N | kept / extended | `newton(tight=True)` :374; :546, :564 |
| restart after a StepFail with the same start rule at Δt/2 | **new** | x4_re31_v2.py:447 / :489; `march()` :674 |
| envelope guard, acoustic CFL ≤ 1.6 (ruling 33): such an entry is not run | **new** | x4_re31_v2.py:63, :404 |
| linear upwind-5 only; WENO5-Z is refused (ruling 34) | **new** | x4_re31_v2.py:550 |
| counters of spec §10 plus the measured tangent weight (ruling 35) | **extended** | :113 Counters (+ functional / Newton / switches / ρ); x4_re31_v2 `_unit_costs` :322 (t_Jv/t_f, t_Hv/t_f, t_L/t_f, solve f-equivalents; 3 interleaved rounds of 11 timings), `_cost_measured` :365 |
| the four ablations (nohess, nopred, embnd, gstop = the lanes' \|M⁻¹G\| stop) | kept, one change each | constructor flags; `gstop` inside `corrections()` |
| `newtonk` (Newton–GMRES at every correction = the round-1 loop) | new option, OFF, not queued | `corrections()` |
| zeroth moment of 1/E exact in float: c₁ = 1 − 2 Re c₂ | **new** (numerical fix, see §3a) | :135 |

## 2. A ruling-30 detail decided by the 1-D numbers: which ramp

"Ramp (Δt/2⁴, Δt/2⁴, Δt/2³, Δt/2², Δt/2 with the one-step member)" can be read in two ways:
- (i) every ramp step is taken by the one-step member;
- (ii) the first ramp step is taken by the one-step member and the rest by the two-step formula with u_{n−1} = u₀, which is
  exactly one step back because the sizes double (the structure of the E31 lanes' ramp).

On the 1-D hot spot, only (i) reproduces the ruling's numbers (§3e): 1.4–1.9 % above the exact-history start, and K = 6 is
no better than K = 4. Reading (ii) carries 1.20–1.23×. So **ramp4 = (i)** is the hot-bump default. (ii) is kept as the
option `ramp4ts`, for the record only.

## 3. Laptop identity cells (spec §9, rev 21:10) — `x4_rbench1d_v2.py`, results in `checks/x4r2/cell_*.json`

These ran in WSL CPU (numpy 2.5.3 / scipy 1.18.1) under a systemd-run scope with MemoryMax 1000M. The gate was
MemAvailable ≥ 2048 MB. Peak memory was < 0.3 GB.

**(a) L = 0 vs an independent Enright k = 2:** max |diff| is 8.4e-15 (N = 32) and 1.02e-14 (N = 64; relative 3.1e-15).
**PASS.**
- Before the c₁ fix, both v1 and v2 gave 7.3e-14 and 1.46e-13, and they agreed bit for bit. The v1 file re-run today gives
  the same numbers, although it recorded 5.1e-15 on 15 Oct under other library versions.
- Cause: the polished float weights give c₁ + 2 Re c₂ = 1 + 8.9e-16. That bias multiplies u at every step (2.9e-15 per
  step).
- Fix: c₁ := 1 − 2 Re c₂. The weight changes by less than 1e-14 relative (asserted), and its sum is now exactly 1.
- The running v1 code carries this 4-ulp-per-step bias. It is harmless next to the scheme's error, but it is not zero.

**(b) Linear amplification:**
- The companion polynomial matches the corrected rev-21:10 table in all 9 cells to 6 digits (|Δ| ≤ 2.3e-7).
- The step code (4×4 step map, pole-wise route) matches the companion polynomial to ≤ 5.6e-10 relative. **PASS.**
- This closes the v1 report's "8/9 cells disagree" flag: the old table was the stale-cache bug the spec now notes.

**(c) Heater, exact start, production loop.**

| N | error (ours) | spec | bench1d (run here) | solves / step: ours (spec) [bench] | functional / Newton per regular step | max ρ |
|---|---|---|---|---|---|---|
| 16 | 2.3773e-5 | 2.38e-5 | 2.3773e-5 (Δ 9e-10 rel) | 15.8 (15.4) [16.4] | 2.0 / 0 | 0.145 |
| 32 | 2.0046e-6 | 2.00e-6 | 2.0046e-6 (Δ 2e-8) | 13.5 (13.4) [13.8] | 2.0 / 0 | 8.4e-3 |
| 64 | 1.4079e-7 | 1.41e-7 | 1.4079e-7 (Δ 3e-7) | 12.4 (12.3) [12.5] | 2.0 / 0 | 3.8e-4 |
| 128 | 9.194e-9 | 9.2e-9 | 9.195e-9 (Δ 9e-6) | 10.2 (10.1) [10.2] | 1.33 / 0 | 6.4e-6 |

**PASS** on all three counts: errors to 2 digits, solve counts within ±20 % (they are in fact within 3 %), and no Newton
fallback on regular steps.

The ablation `newtonk` (the round-1 loop) gives 45.2 / 23.1 / 21.2 solves per step against the spec's 48 / 25.5 / 24 (within
20 %), at errors 2.47e-5 / 2.00e-6 / 1.41e-7. **The production loop cuts the solves per step 2.9× / 1.7× / 1.7×.**

**(d) Hot spot, exact start:**
- Errors 1.6692e-4 / 3.7681e-5 / 8.2612e-6 / 1.6670e-6 (N = 16 / 32 / 64 / 128), against the spec's 1.67e-4 / 3.76e-5 /
  8.25e-6. **PASS.**
- They equal bench1d to ≤ 4e-10 relative.
- N = 16 has one switch to Newton (ρ_max 0.59), as bench1d does (1 switch).

**(e) Starts (ruling 30).** Error ratio to the exact-history start, at N = 16 / 32 / 64 / 128:

| start | heater | hot spot | start solves (hot spot, N = 32) |
|---|---|---|---|
| half2 (two half-steps) | 1.0008 / 1.0002 / 1.0001 / 1.0000 | 2.25 / 1.97 / 1.62 / 1.34 | 189 |
| **ramp4** (every step one-step member) | 1.0004 / 1.0001 / 1.0001 / 1.0000 | **1.014 / 1.016 / 1.019 / 1.020** | 315 |
| ramp6 | 1.0004 / 1.0001 / 1.0001 / 1.0000 | 1.010 / 1.015 / 1.019 / 1.020 | 390 |
| ramp4ts (two-step variant) | 1.0013 / 1.0004 / 1.0002 / 1.0001 | 1.235 / 1.229 / 1.201 / 1.160 | 441 |
| onestep (withdrawn) | 1.013 / 1.004 / 1.002 / 1.001 | 6.34 / 6.34 / 5.32 / 3.98 | 171 |

- The ruling's numbers are reproduced:
  - ramp within 1–2 % on the hot spot, and K = 6 no better than K = 4;
  - two half-steps at 1.97 / 1.62 / 1.34× for N = 32 / 64 / 128, inside her "1.2–1.7×" from N = 64 on (2.25× at
    N = 16);
  - every start on the heater within 2 %.
- The ramp's extra start cost on the hot spot is 315 vs 189 solves at N = 32, i.e. about 10 regular steps.

**(mg) 1-D multigrid as the shifted solver (converged to 1e-10):**
- Errors equal the direct solves to ≤ 6e-5 relative (3 digits). **PASS.**
- V-cycles per solve: mean 4.6–6.7, max 7.
- Solve counts are unchanged.

**(burg) Burgers–conduction, convective N, the fallback path.** Our problem was written independently from bench1d's
docstring.
- The errors equal bench1d's where both complete:
  - steep front, N = 32 / 64 / 128: 1.554e-4 / 2.984e-6 / 1.668e-7 (bench 1.5540e-4 / 2.9837e-6 / 1.6681e-7);
  - convective case κ₀ = 0.02, N = 8 / 16 / 32 / 64: 8.933e-5 / 6.594e-6 / 4.311e-7 / 2.614e-8 (bench identical to 4 digits).
- The switches to Newton agree:
  - convective case: 6 at N = 8 and 8 at N = 16, 0 from N = 32 on. That is the spec's "fallback engages at Δt ≥ T/16";
  - steep front: 2 at N = 32.
- At the steep front's N = 16, bench1d blows up (no halving in the bench). Ours hits an inadmissible Newton iterate, halves
  Δt once (spec §4 step 7) and completes with error 1.60e-4.
- The production loop solves less than newtonk wherever no switch fires: 13.9 vs 30.5 at steep N = 128. Where switches
  fire on the convective case it solves more: 347 vs 200 at N = 8, 119 vs 82 at N = 16. Those are the Newton-from-a-
  functional-iterate steps, a convective-CFL regime outside this round's cases.

**(abl) The four ablations on the production loop:** C per step at N = 16 / 32 / 64, and error.

| arm | heater | hot spot |
|---|---|---|
| spec | 104 / 89 / 81; 2.377e-5 / 2.005e-6 / 1.408e-7 | 208 / 118 / 81; 1.669e-4 / 3.768e-5 / 8.261e-6 |
| nohess | 124 / 89 / 81; error identical | 238 / 117 / 84; error identical to 4 digits |
| nopred (L at u_n) | **731 / 521 / 124**; 2.27e-5 / 1.89e-6 / 1.34e-7 | 295 / 188 / 132; 1.11e-4 / 3.02e-5 / 7.34e-6 |
| embnd | 89 / 74 / 66; error identical | 173 / 94 / 61; error 1.00–1.01× |
| gstop | identical to spec (heater) | 199 / 124 / 92; error 1.01–1.03× |

- nopred is a different scheme (L moves), so its error differs. Its cost is 1.5–7×, because ρ exceeds 0.5 with L frozen at
  u_n and the steps switch to Newton.
- The spec's "bound form: 5× worse on the hot spot" is again not reproduced in 1-D (≤ 1.01×). This is still flagged.

## 4. 3-D toy on the full E31 stack (8³ E8b context, versioned runner e31_run_x4r2 → x4_re31_v2.run) — `x4_rtoy_v2.py`

Results are in `checks/x4r2/toy_rhem_v2.json` and `toy_*.json`. It ran in WSL CPU under a scope with MemoryMax 1500M.
The ruling-33 guard is lifted on the toy only, and that is recorded.

| check | result |
|---|---|
| T1: every arm completes, solve residuals | 18 runs, every one `ok`. Max true relative residual of the converged solves 4.9e-11 (≤ 1e-10). V-cycles per solve: mean 4.0 (κ 0.05) and 6.0 (κ 5), max 7. |
| T2 (L008): 3-D shifted solve vs a dense direct solve | γ₁ 4.0e-11 / 5.9e-11, γ₂ 2.5e-11 / 4.2e-12. Rows ρ, m are identity. Same as v1, since L3D is unchanged. |
| T3 (L008): W-form tangent vs central difference | 2.3e-7 → 2.3e-9 (κ 0.05) and 2.1e-5 → 2.1e-7 (κ 5) for ε 1e-3 → 1e-4: O(ε²) |
| T6: production loop on the 3-D stack | Regular steps take **2 functional corrections and 0 Newton**. Per regular step: n_S 12 (4 actions: predictor, 2 residuals, estimate), n_f 3, n_J 5, n_krylov 0, C = 79. ρ is recorded per correction. The start has 2 records (half2) and 5 (ramp4). `tangent_weight_f` is present (toy CPU: 2.5–4.3, noisy at 8³; the GPU number is the one that counts). |
| T6, newtonk (round-1 loop) on the same toy | 1 Newton correction, 4 Krylov vectors, n_S 21, C = 137: **the production loop is 1.7× cheaper per step** |
| T7: production vs newtonk final state | relative difference 2.7e-8; last e_est 6.9e-7 |
| T4: self-convergence, M = 40/20/10/5/2.5 (half2 start) | successive differences 5.4e-5 / 7.4e-6 / 1.2e-6 / 1.4e-7; orders 2.86 / 2.65 / 3.09 |
| T4, the same ladder with newtonk | **identical** orders 2.86 / 2.65 / 3.09, and differences equal to 3 digits |

The functional stop rule is therefore not what sets the toy's observed order. The order is pre-asymptotic on the stiff
toy. v1's 3.16 → 3.55 came from a different window (80 instead of 120 units) and the one-step start. All 4 ablation arms
complete; nopred also stays functional here, because the toy's ρ is small.

## 5. Counters logged per step and per entry (spec §10 + ruling 35)

Per step (`steps/…/step_*.json` and the row's `steps`):
- n_f, n_J (Hessian included), n_H, n_L;
- n_S, with a complex solve counted 2, plus n_S_real and n_S_cplx separately;
- the V-cycles of every shifted solve, plus solves_summary with its mean, max and true relative residual;
- n_actions, n_krylov;
- corrections in total, functional, Newton and switches, the ρ of every correction, the stop reason, crate_P and crate_N;
- e_est;
- wall;
- the acoustic CFL at u_n;
- cost C = n_f + n_J + ½n_L + 5n_S (spec weights), and C with the measured weights.

Per entry:
- unit walls of f, J v, H[v]w and L v, plus one real and one complex converged solve, as f-equivalents. These are 3
  interleaved rounds of 11 timings each, taking the median;
- **`tangent_weight_f` = t_Jv / t_f** (Sanaa's reading is 2.3 f);
- totals, start totals, regular per-step means, the V-cycles summary, the acoustic CFL at u0 and its maximum.

## 6. GPU-h estimates

There is no measured 3-D W-form wall yet: the round-1 job has not landed locally. The estimates use the laptop-twin solve
counts (15–19 V-cycles per solve at |x| = 10³–10⁴, 4 actions = 12 solves per regular step) and the locked scheme's
recorded 128³ walls (10–14 s per step).

| launch | entries | estimate | cap |
|---|---|---|---|
| round 1 (`queue_R_x4r2_round1.txt`) | identity + 2 smokes + 18 cells | 1.8–2.6 GPU-h | 3.0 (job `-t 03:00:00`; no entry starts after 9000 s; the ablations sit at the tail) |
| ceiling (`queue_R_x4r2_ceil.txt`) | identity + 4 cells | 0.4–0.8 GPU-h | 3.0 |

The start dominates the short ext windows: two damped-Newton half-steps plus the tight first step cost about 15 regular
steps.

Queue changes vs the round-1 queue:
- **dropped** Q1a_128 x900, because its acoustic CFL is 1.72 > 1.6 (ruling 33);
- **added** Q1a_128 x540 ext (CFL 1.03, the production ceiling rung);
- **dropped** the +tcyc4 cells (tangent-solve fallback; the production loop takes no tangent solves on conduction steps);
- moved HOT_64 x2000 / x3000 to the ceiling queue, so each entry id appears in one job only.

## 7. Launch files and READY commands

Shas are written by `make_x4r2_deploy.py`. See the READY line in `E31_lock_scheme/LOG.md`.

All launch files are written by `scheme/code/make_x4r2_deploy.py` (new names only):

| file | sha256 |
|---|---|
| E31 code/e31_run_x4r2.py | 4387a0d51d0d136604bfa5e82c403d7c6425d7bedb8f4ba589faaa8b429f139f |
| E31 code/e31_job_x4r2.slurm | 6f41ed512999167bbdc3584443b9eb1ac361f0260c631f99591d972de37e2d07 |
| E31 code/queue_R_x4r2_round1.txt | d2d1988fcb546902e0a90cbe8ca4287811ff4a530ae3a633a0de2b148a03ea59 |
| E31 code/queue_R_x4r2_ceil.txt | 8fad8e0c1732f8aae8ef80d1cc3f2eb2387612c4400fc4de0c9a2717aa04576a |
| E31 code/payload_X4r2_round1.sh | cdb278a1e1f26039098babdbb7c5bb5d04192a4044c1037065637bb7df8a3353 |
| E31 code/payload_X4r2_ceil.sh | bc3199607ed842d68b539a6ed3b73aaa4e5cacafebb37f572087273a88f7093d |
| X4 scheme/code/x4_re31_v2.py | 668a59603e2a3ac09bd67ed61e50ab56cf8cb109a02fe17500886b9cb943d8b7 |
| X4 scheme/code/x4_rhem2_v2.py | 11526ba59b8a0c1d5004ace8a6a53a6f738287331d39c58555ca701b214eee42 |
| preconditions on ORCD (read back, payload refuses on mismatch) | x3_heatpc.py 3151edd6…, gatecfg/config.json f3c31e54…, e31_run_x4r.py 21f0cf68…; preflight_queue.py f59774e9… (written if absent) |

Checks done before READY:
- preflight_queue.py on the laptop, jax blocked: round 1 21/21 PASS, ceiling 5/5 PASS.
- 5 negative controls are refused: +weno5z, two start options, oracle + start, a bare `tcyc`, an unknown kind.
- The old kind RHEM still dispatches in e31_run_x4r2.py.
- The job-script module-import gate runs jax-free.
- Both payloads' put lines were decoded in scratch directories, and every sha matched.
- `bash -n` passes on the job script and both payloads.

READY commands (the Sonnet launcher, from the repo root, one ORCD call each, at least 30 min apart per the lane rule):

    ORCD_LANE=R bash experiments/E27_order4_recovery/code/orcd_call.sh < experiments/E31_lock_scheme/code/payload_X4r2_round1.sh
    ORCD_LANE=R bash experiments/E27_order4_recovery/code/orcd_call.sh < experiments/E31_lock_scheme/code/payload_X4r2_ceil.sh

Each payload:
1. reads back the preconditions;
2. refuses if its job name (e31_X4r2 / e31_X4r2c) exists, or if its identity id (n72 / n73) is recorded;
3. writes the new files only if absent, verifying each sha;
4. preflights 2 ids on the login node, jax blocked;
5. submits one job: nice 200, `-t 03:00:00`, no successor.

## 8. Places where Sanaa's §A–§G agent spec may differ (not on the laptop; built against rev 21:10 + rulings 30–41)

1. **§3 inner heat-solve tolerance.**
   - Built: TRUE relative residual 1e-10 for every shifted solve (rev 21:10 §3(1)), the predictor's included.
   - Sanaa's 14:10 framing says "inner tolerance tied to the estimate", and ruling 35 says "per spec §3 (10⁻³ is not
     enough — it is the operator now)". If §3 of the new spec ties the tolerance to e_est (e.g. tol = c·e_est/‖u‖), that
     is a looser, adaptive rule. It is not built.
   - A one-line switch in `L3D.solve` would carry it; not done without the text.
2. **§10 counters.** Built: everything in rev 21:10 §10 plus the tangent weight. If §10 asks for more (e.g. f-equivalents of a
   V-cycle rather than of a solve, or wall per primitive inside the run rather than unit walls), the row would need an
   addition.
3. **§F** (named in ruling 35 next to §4–§7). Its content is unknown. If it changes the correction loop (e.g. a different
   ρ threshold, a cap on functional corrections, or Eisenstat–Walker GMRES in the fallback), the build follows rev 21:10
   §5 instead.
4. **§G.3 / §G.4.** G.3 (N_{n−1}, Ṅ_n re-formed with the current L every step) holds in v2 as in v1: unchanged lines, see
   the G3 audit. G.4 (acoustic CFL ≲ 1.6) is enforced as a hard refusal at u0. If §G.4 means a per-step cap, or a
   different CFL definition (e.g. max over the run, or the sound speed only), the guard would need to change.
5. **§7 start.**
   - The ramp reading (i) was chosen by the 1-D numbers (§2).
   - "Two half-steps" is built as two one-step-member half-steps (E31's +herm2 structure). If §7 means one half-step by
     the one-step member followed by a two-step half-step: that variant (ramp1) gives 2.35 / 2.11 / 1.76× on the hot spot.
     It is also not the ruling's 1.2–1.7×, and it is not built as an option.
6. **§B decisions / §C.3.** Not code items. Ruling 39's demand (one (z_L, z_N) with |ζ| > 1 + 1e-9, or retire "88.8°")
   belongs to the analysis lane.
7. **Halving rule.** Built: at most 3 halvings, and a halved ceiling cell counts as NOT complete for the pre-registered rule.
   The new spec may define a different failure policy.

## 9. Open items / flags

1. The running v1 code (26018473) has the 4-ulp zeroth-moment bias (§3a). It is negligible against the step error, but the
   two builds differ at round-off level from step 1.
2. The bound-form penalty (spec §5: 5×) is not reproduced in 1-D (≤ 1.01×), as in the v1 report.
3. The production loop is costlier than Newton-every-correction where ρ > 0.5 fires repeatedly (convective Burgers
   N ≤ 16). The round's cases are conduction-limited (ρ ≪ 0.5 expected), but the hot bump's first steps may switch: watch
   `n_switch`.
4. The ceiling comparison is cross-formulation (locked E in the E-form, L at u_n, ramp K = 8, against E₃ in the W-form,
   ramp K = 4). This is stated in the queue header.
5. The round-1 job 26018473 was CANCELLED at 1:41:05 (heartbeat 15:14). Its successor 26084743 is not in sacct. Any RHEM
   entries it recorded stay usable only as a full-Newton, one-step-start reference (G3 audit). The RHEMP ids never collide
   with them.
