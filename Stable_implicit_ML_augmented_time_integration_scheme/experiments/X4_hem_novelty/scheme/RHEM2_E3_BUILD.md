# rHEM₂(E₃) W-form build for the 3-D lanes (2026-10-15)

Lead: Opus numerics agent. Spec: `inputs/RHEM2_DEPLOY_SPEC.md` (Sanaa, copied from Downloads, sha256 38a7bc92…6ff2).
The truncated chat copy is kept as `inputs/RHEM2_E3_DEPLOY_SPEC_partial.md`; the full file replaces it. `bench1d/` and
`hem_coefficients.py`'s newer copy were not in Downloads; `new_bundle/hem_coefficients (2).py` is the bundle_v4 file the
numerics lane already used (sha 6549c37b…, same as the v2 coefficient file's input). No ORCD call, no deletion, no kill.

## 1. Spec consistency checks (L003) — `code/x4_rspec_checks.py` → `checks/x4r/spec_checks.json`

| item | result |
|---|---|
| Coefficients vs `numerics/coef/rHEM2_Edeg3_numerators_v2.json` | **all match exactly** (E, P, EW₁, EW₀, EW₋₁, EW_d, EW_ω = 7/48, and every one-step numerator of §7 = our HEM-S v2) |
| Partial fractions (poles, residues, γ, c) | match the printed 9-digit values to ≤ 6.7e-9 (rounding) |
| c₁ + 2 Re c₂ = 1/E(0) = 1 | exact at 40 digits (−3e-40); the printed values give 1 + 3e-9 (rounding) |
| 1/E(−3) | exactly 32/185 = 0.172972973; partial-fraction sum identical |
| x = 0 reduction | Enright k = 2 with the spec's signs; order 4 (exact on t⁰…t⁴, defect at t⁵) |
| P/E − eˣ | 7x⁵/5760 + …: strictly order 4 |
| Large-|x| limits | W₁ → −1/x ✓, P/E → −2/(3x) ✓, **W_d → −1/x², not −1/x (spec §2 MISMATCH, refuted)**; also W₀ → −2/(3x²), W₋₁ → 2/(3x³) |
| "stable **exactly** on Re(z_L+z_N) < 0" (§0, §11) | **REFUTED as stated.** Theorem D‴ proves stability ON the closed half-plane (sufficiency). Stable points exist with Re z_L ≤ 0 and Re(z_L+z_N) > 0, e.g. (0, +1000): max\|ζ\| = 0.013; (0, +100): 0.042; (−10, +1000): 0.0070 (over-stability, as for any A-stable implicit method). §11's "stability region exactly the unsplit half-plane" must not be claimed; "contains the half-plane, strictly" is what is proved. |
| §9(b) amplification table | **8 of 9 values disagree with the spec's own formula** (see §3 cell b). Only (−1000, +999) → 0.322873 matches. The x = 0 rows contradict §2 directly: at L = 0 the scheme is Enright-2, whose \|ζ\| at z = −1, Δt = 1 is 0.36992 (≈ e⁻¹, as order 4 requires), not 0.610109. Not reproduced by the locked-E or v1 sets either. **STOP-level flag on the table, not on the scheme**: our value comes from the step code AND agrees with an independent companion polynomial. |

## 2. What was built (all OFF by default; nothing in production changes)

- **`code/x4_rhem2.py` — the step (backend-generic: numpy or jax).**
  - W-form residual G(u) = u − E⁻¹[r + Δt EW₁N(u) + Δt² EW_dṄ(u)], r = P u_n + Δt EW₀N_n + Δt EW₋₁N_{n−1}.
  - ONE E⁻¹ action per weighted vector: group by power of X, one Horner pass, then c₁(I−γ₁ΔtL)⁻¹ + 2Re[c₂(I−γ₂ΔtL)⁻¹] (3 solves).
  - Exact tangent at the current iterate (spec §4 step 6), Hessian term by the problem's nested product (default ON; `nohess` option).
  - Hermite predictor + guard (§4 step 4), L re-formed at u^P (§4 step 5).
  - Newton: unpreconditioned GMRES, no restart, rtol 1e-9; stop rule §5 exactly (rate₁ = min(1, crate), crate carried and updated after the 2nd correction, θ = 0.1·e_prev); start step and first two-step step tight to 1e-9(1+‖u‖) with residual backtracking.
  - Sharp embedded estimate §6 (one action). One-step start §7. Failure → halve Δt, restart from the last accepted state with the one-step start.
  - Counters per step: n_f, n_J (Hessian included), n_H, n_L, n_S (complex = 2), V-cycles per solve, corrections, Krylov vectors, cost C = n_f + n_J + ½n_L + 5n_S, wall.
  - Declared choices the spec leaves open are listed in `DECLARED` and written into every row (start predictor, GMRES details, inner product, f_t, Hessian).
  - Options (OFF): `polewise` (same 3 solves with per-pole right sides), `tcyc<m>` (tangent solves by m stationary V-cycles = the spec 3(1) fallback, a fixed linear operator), and the X4N ablations `nopred`, `embnd`, `gstop`.
  - No E-form anywhere in the step. The E-form appears only in the laptop comparison cell.
- **`code/x4_re31.py` — the 3-D problem and march** (entry kind `RHEM|case|xM|mode[+opts]`).
  - f = ops._f (heater frozen at the state time, so f_t = 0); J v = ops._jC (exact tangent).
  - H[v]w by nested jax.jvp; FD of the exact tangent as a recorded fallback if nesting cannot be traced.
  - L = exact heat Jacobian ops._jG at the predicted state.
  - Shifted solve: energy-row reduction on the SAME operator (exact_5field family), right-preconditioned GMRES (complex128 for γ₂) with one X3 V-cycle (x3_heatpc.jax_kernels mg_apply, production constants) per iteration, to true relative residual ≤ 1e-10. V-cycles recorded per solve.
  - Fixed field-weighted norm of u0 everywhere. Admissible = finite, ρ > 0, p > 0.
  - Unit costs measured once per entry (t_f, t_jvp, t_hvp, t_L, one real and one complex solve → f-equivalents of a solve, §10).
- **Versioned runner `E31/code/e31_run_x4r.py`** (sha 21f0cf68…), built by `code/build_runner_x4r.py` from e31_run_x4e.py@51b78a9c (c1885da9…), with chain `e31_job_x4r.slurm` (28b88fab…).
  - 12 changed lines: the header, `RHEM` in parse(), and one early dispatch in run_entry.
  - Every other kind runs the e31_run_x4e.py statements unchanged.
- **Reuse:** the spec's coefficients equal the existing pieces:
  - +edeg3 (E set);
  - +hems (one-step numerators = §7);
  - +hpred (the predictor formulas are identical to §4 step 4);
  - +embest's EW_ω (7/48 for E₃).
  - The production step code itself is E-form with a chord tangent frozen at u_n (spec §8 "do not" twice), so the W-form step is new code. Its predictor, start and estimator formulas are the same as those pieces (verified above).
  - +posdamp / +adaptcorr / x4s_newton's stop are not part of the spec. X4N's |M⁻¹G| ≤ 0.1 e_est stop is the ablation `gstop` (Sanaa rules).

## 3. Laptop identity cells (spec §9) — `code/x4_rbench1d.py`, results in `checks/x4r/`

| cell | result | verdict |
|---|---|---|
| (a) L = 0 heater vs an independent Enright-2 (dense Newton, assembled Jacobian) | max \|diff\| 5.1e-15 (N = 32), 1.07e-14 (N = 64; relative 3.2e-15) | PASS |
| (b) amplification, step code (4×4 step map) vs companion polynomial | 7 cells agree to ≤ 4e-11. The two cancellation cells z_N ≈ −z_L = 1000 agree only to 2e-6 / 5e-5 on the Horner route: Newton stops at the residual's round-off floor, and the solution sensitivity there is 1e5. With `polewise` they agree to 1e-11 / 6e-10. | step code PASS; **spec table FAILS (8/9 cells, §1)** |
| (c) heater, exact start: errors 2.471e-5 / 2.000e-6 / 1.409e-7 (spec 2.47e-5 / 2.00e-6 / 1.41e-7) | 3 digits | PASS |
| (c) solves per step 45.2 / 23.1 / 21.2 (spec 48 / 25.5 / 24); corrections 2.07 / 1.06 / 1.02 (spec 1.9 / 1.0 / 1.0) | within 6–12 % | PASS (±20 %) |
| (c) one-step start: 2.501e-5 / 2.008e-6 / 1.411e-7 | second digit at N = 16 only | as the spec says |
| (d) hot spot, exact start: 1.669e-4 / 3.762e-5 / 8.246e-6 (spec 1.67e-4 / 3.76e-5 / 8.25e-6) | 3 digits | PASS |
| (d) hot spot, one-step start: 1.06e-3 / 2.39e-4 / 4.39e-5 | **5–6× worse at every N** | spec §7's "does not change the error curve" holds on the heater, NOT on the hot spot: the start step's own error from the violent initial state is 3.5e-2 / 1.4e-2 / 4.4e-3 (heater start: 3.3e-5 → 3.2e-9, local order 5). The hot bump queue therefore also runs `+oracle`. |
| order, Prothero–Robinson, one-step start | λ = −10: 3.80, 3.90, 3.95, 3.98, 3.99; λ = −1e4: errors ≤ 7.6e-12 at every N (at the solve floor) | order 4 |
| W-form vs E-form at large \|x\| (hot spot, one step, same Newton–GMRES rtol 1e-9; reference = dense W in resolvent form) | \|x\| 435 / 7.1e3 / 1.05e4: W error 2.8e-15 / 4.4e-14 / 2.0e-14; E-form GMRES stagnates at 60 vectors (residual 0.1–1), E error 7.7e-4 / 8.1e-2 / 7.5e-2 | spec §1/§8 confirmed |
| inexact solves (relative residual ε in the highest grid mode) | Horner route: ≤ 3e-14 at ε = 1e-10 and 1e-8, every \|x\|; polewise: 2e-11 / 1e-12 (ε = 1e-10), 2e-9 / 1e-10 (ε = 1e-8) | the spec's Horner route is the robust one under inexact solves; it keeps the default. Its one weakness is the round-off floor in the cancellation cells of (b) (2e-6 to 5e-5 in ζ). Polewise stays an option. |
| 1-D multigrid as the solver (converged 1e-10) | errors identical to the direct solves (3 digits, every N, both problems); V-cycles per solve mean 4.7–6.8, max 7 (≤ 8) | PASS |
| fixed-cycle tangent `tcyc` (spec 3(1) fallback) | heater: m = 1–4 match to 3 digits; hot spot: m = 1–2 (and 3 at N = 16) hit a step failure → halving; m = 4 matches everywhere | use m ≥ 4 |

**Ablations on the W-form step** (cell abl; one change each; N = 8/16/32/64):

| arm | heater error | hot-spot error | cost C per step |
|---|---|---|---|
| spec | 2.28e-4 / 2.47e-5 / 2.00e-6 / 1.41e-7 | 7.33e-4 / 1.67e-4 / 3.76e-5 / 8.25e-6 | 632 / 297 / 151 / 139 (heater) |
| nohess | same to 2–3 digits | same | 603 / 234 / 171 / 152: cheaper at the coarse steps, dearer at the fine ones (2 corrections instead of 1 from N = 32 on). This is the OPPOSITE of spec §8's pattern ("20 % cheaper at one correction per step, 8 % dearer at the coarsest"); flagged. |
| nopred (L at u_n) | 2.12e-4 / 2.27e-5 / 1.90e-6 / 1.36e-7 | 3.81e-4 / 1.12e-4 / 2.99e-5 / 7.27e-6 | **2.4–3.3× the spec's** (spec §8: 1.5–2×) |
| embnd (bound estimate in the stop) | 2.92e-4 / 2.10e-5 / 2.00e-6 / 1.41e-7 | 1.01–1.06× spec | 0.7–0.9× |
| gstop (X4N stop) | = spec from N = 16 | 1.01–1.06× spec | 0.8–1.1× |

Notes: nopred moves L, so it is a different scheme (its error differs, slightly lower here), not only a cost change. The
spec's "bound form: 5× worse on the hot spot" is **not reproduced** in this 1-D mirror (≤ 1.06×); flagged.

## 4. Multigrid solve counts (3-D twin) — `code/x4_rmg_counts.py` → `checks/x4r/mg_counts_{32,64}.json`

Operator: the T-form energy row with κ = T³, hot spot κ ratio 64, the exact κ′ term, 4th-order production stencils.
Solver: GMRES + one X3 V-cycle (S2 levels, production constants) to true relative residual ≤ 1e-10. Shifts γ₁ (real) and γ₂ (complex128).

| \|x\|max | 10 | 1e2 | 1e3 | 2.6e3 | 1e4 |
|---|---|---|---|---|---|
| V-cycles, 32³ (real / complex) | 8 / 8 | 12 / 12 | 16 / 17 | 18 / 18 | 20 / 20 |
| V-cycles, 64³ (real / complex) | 7 / 8 | 11 / 11 | 15 / 15 | 16 / 17 | 19 / 19 |
| stationary V-cycles on the frozen S4 operator, 64³ | 7 / 8 | 14 / 14 | 16 / 16 | 17 / 18 | 18 / 18 |

- The counts are grid-independent: 32³ and 64³ agree.
- The complex shift costs the same number of cycles as the real one.
- Above |x| ≈ 10² the count exceeds the spec's ~8, so the queue carries the `+tcyc4` fallback arm next to the converged default.
- One V-cycle = 4.6 fine-operator equivalents at 64³.

## 5. 3-D toy on the full E31 stack (8³ E8b context, versioned runner, x4_re31.run) — `code/x4_rtoy.py`

Results: `checks/x4r/toy_rhem.json`. 13 runs, κ = 0.05 T³ and 5 T³. All ran in WSL CPU, RAM-gated, peak 0.53 GB.

| check | result |
|---|---|
| T1: status, solve residuals | every arm `ok`; max true relative residual of the converged solves 4.9e-11 (≤ 1e-10) |
| T2 (L008): 3-D shifted solve vs a dense direct solve assembled column by column from ops._jG | γ₁ 4.0e-11 / 5.9e-11, γ₂ 2.5e-11 / 4.2e-12; rows ρ, m exactly identity. V-cycles 4 (κ 0.05) and 8–9 (κ 5) on the 8³ one-level hierarchy. |
| T3 (L008): W-form tangent vs central difference of the W-form residual | 2.3e-7 → 2.3e-9 (κ 0.05) and 2.1e-5 → 2.1e-7 (κ 5) for ε = 1e-3 → 1e-4: O(ε²), i.e. the tangent (Hessian included) is the exact derivative |
| T4: self-convergence, M = 40/20/10/5/2.5 | successive-difference orders 3.16, 3.37, 3.55, rising toward 4 (pre-asymptotic on the stiff toy) |
| T5: Hessian | nested jvp traces on the toy (the fallback was not needed) |
| per regular step (κ 5, M 20) | 1 correction, 4 Krylov vectors, 21 solve-equivalents, 14 tangent products, C = 137. nohess 133; nopred 2 corrections, C = 286; embnd 122 (no estimate action); gstop = spec; polewise 130 |

Not verified on the laptop:
- the production f's nested jvp through its custom tangent rules (recorded per entry as hess_mode, with the FD fallback);
- 128³ walls.

## 6. Queue (READY, not launched) — `queues/queue_R_x4r_rhem.txt`

26 ids:
- identity n47;
- 2 SMOKEs (HOT_64 x200, H1_128 x2600);
- hot bump HOT_64 x500/1000/2000/3000, plus +oracle and +tcyc4;
- strong heater H1_128 x450 base, x1000/1500/2600/3000 ext, plus +tcyc4 and +nohess at 2600;
- weak heater Q1a_128 x300/900;
- X4N ablations (+nohess, +nopred, +embnd, +gstop) at HOT_64 x1000 and H1_128 x1000 ext.

Budget: ~85 min nominal, capped at 3.0 GPU-h. Parse check `code/x4_rcheck_parse.py` PASS (no jax at import).

Deploy (LF-only files, sha256):
- `E31/code/e31_run_x4r.py` 21f0cf68…, `e31_job_x4r.slurm` 28b88fab…, `queue_R_x4r_rhem.txt` 47ea84fd…;
- `X4_hem_novelty/scheme/code/x4_re31.py` 16eb352b…, `x4_rhem2.py` d1ee3112…;
- `x3_heatpc.py` 3151edd6… (already deployed for X3).

Launch (READY note in the E31 LOG):

    sbatch -J e31_X4r -p mit_normal_gpu --nice=200 --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_x4r_rhem.txt,E31_NICE=200 e31_job_x4r.slurm

## 7. Open items / flags for Sanaa

1. §2 W_d large-|x| limit: −1/x² (typo in the spec).
2. §0/§11 "exactly": not supported. Use "stable on the closed half-plane (proved, D‴)".
3. §9(b) table: inconsistent with §1–§2 in 8/9 cells. Please re-derive or send bench1d/stability.py (I may be missing a convention, but the L = 0 rows cannot be Enright-2).
4. §7 one-step start on violent initial data (hot spot): 5–6× error.
5. §5 bound-form penalty (5×) not reproduced in 1-D.
6. Multigrid counts > 8 above |x| ~ 10²: the spec 3(1) fallback is built (`tcyc4`, validated in 1-D).
