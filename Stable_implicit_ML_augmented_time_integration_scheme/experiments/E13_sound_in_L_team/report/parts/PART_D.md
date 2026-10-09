# PART D — the at-rest blocker in 3D: the frozen-at-u_n residual in the GPU pilot code

Status: as complete as the evidence allows on 2026-10-08. Remaining JAX runs (true-G distance on real JAX-Fluids, Taylor–Green-like vortex at 5 h_RK3, remaining 16³ cells) are blocked: since the laptop restart, Windows application control blocks the jaxlib DLL. Stop rule: user ruling for every march in D2/D3; D4 uses the old rule on purpose; D5 is a pre-E13 GPU job under the old rule.

Code: `code/D/` (copies of base3d files are marked "E13-D" where changed). Results: `results/D/`.

---

## D5. The GPU diagnostic H2, reduced (Taylor–Green 128³ at 20×, blast 64³ at 5×; scheme WITHOUT sound in L)

**Run record.**
- Case: Taylor–Green vortex 128³ (Mach 0.35, κ = 0.05 T³), from the deciding run's stored state; shocked blast 64³. Δx = domain/128 and domain/64 (lane cases).
- Scheme and solver steps: the plain new scheme (production Step8): L = exact heat Jacobian only, option-B weights, exact-L predictor, heat-only preconditioner, FGMRES(10) τ_in 1e-3, caps 10/100, OLD stop rule (pre-ruling: 1e-6 or 10·floor with the floor allowed to be ‖G0‖), production norm, FD slope c = 1e-7. Arm (b) changes only the residual's flux (WENO5-Z weights frozen at u_n).
- Δt: Taylor–Green M = 20 (Δt = 20 h_RK3 = 2.04e-3; h_RK3 heat-limited; largest sound y ≈ 0.8, acoustic CFL ≈ 0.36 per direction (computed here from the 128³ h_RK3 acoustic CFL 0.018 × 20)); blast M = 5 (Δt = 2.167e-2).
- t₀ → T, steps: t₀ = the stored state's time (not in the fetched entry); 10 steps (Taylor–Green), 5 steps (blast), lockstep (both arms start every step from the production history).
- Why: decide whether the plain scheme's Taylor–Green stall is in G (WENO weight switching) rather than in A.
- What it does: one-change comparison, production G vs frozen-weight G, per-step stops, cost and one-step errors vs RK3.
- Criterion (fixed in advance by E9): frozen arm meets the 1e-6 clause on ≥ 8 of 10 Taylor–Green steps while production keeps falling to the floor clause ⇒ the stall is in G.
- Result: criterion met (10/10 vs 1/10); but the frozen answer sits ≈ 1 frozen-error (8 converged true-G errors at the one clean step) from the true root.
- Job: ORCD 25166741 (ran before E13; E13 only reduced the fetched files).


1. **Task name.** Production residual against the residual with WENO5-Z weights frozen at u_n, on two real GPU cases.
2. **Plain-English explanation.** The scheme without sound in L stalls on Taylor–Green: its Newton-like solve stops shrinking the residual, and the stop rule's "10 × floor" clause then accepts an unconverged answer. This job froze the WENO5-Z nonlinear weights at u_n inside the residual (one change) and asked whether the stall goes away. It ran on ORCD (job 25166741) before E13; here it is reduced from the fetched files, recomputed step by step (not copied from any report).
3. **Goal.** Is the stall in the residual G (WENO weight switching), not in the chord matrix A? And what does freezing cost in accuracy?
4. **Scheme.** The new scheme, production `Step8`: L = exact heat Jacobian only (no sound in L), option-B weights, exact-L predictor, heat-only preconditioner, FGMRES(10), τ_in 1e-3, caps 10 passes / 100 inner iterations, stop ‖G‖ ≤ max(1e-6‖G0‖, 10·floor), production norm, FD slope c = 1e-7. Arm (a): production G with FD chord. Arm (b) "frozen at u_n": f inside G = WENO5-Z with weights captured at u_n (portable v2 wrapper), chord product = exact JVP of that flux at u_n, full f(u_{n+1}) returned for the history. Lockstep: both arms start every step from the production arm's history.
5. **Test problem.** Taylor–Green vortex 128³ (Mach 0.35, κ = 0.05T³) from the deciding run's stored state; shocked blast 64³.
6. **Δt.** Taylor–Green: Δt = 20 h_RK3 = 2.04e-3, 10 steps (h_RK3 is heat-limited; largest sound y ≈ 20 × 0.040 = 0.8). Blast: Δt = 5 h_RK3 = 2.167e-2, 5 steps.
7. **Comparison methods.** RK3 at Δt/⌈M⌉ from the same u_n (one-step error, production norm).
8. **Measurement.** Per step and arm: stop clause, passes, inner iterations, inner caps, final ‖G‖/‖G0‖, cost in t_f, one-step error e; d = ‖u_frozen − u_prod‖. Population: all 10 (Taylor–Green) / all 5 (blast) steps. Coherence checks (all passed): the per-step numbers reproduce the job's own summary exactly; the triangle inequality |e_frozen − e_prod| ≤ d ≤ e_frozen + e_prod holds on every step (0 violations); the numbers agree with E11 FULL_REPORT §12.4.
9. **Tables.** (`code/D/d5_reduce.py` → `results/D/d5_h2_reduced.json`, `.txt`)

   Summary (all steps):

   | cell | arm | stops 1e-6 / 10·floor / cap | passes (mean) | inner its (mean) | inner caps | median ‖G‖/‖G0‖ | cost t_f/step | median one-step error |
   |---|---|---|---|---|---|---|---|---|
   | Taylor–Green 20× | production G | 1 / 9 / 0 | 5.1 | 76.8 | 30 | 4.2e-5 | 1495 | 8.3e-7 |
   | Taylor–Green 20× | frozen at u_n | **10 / 0 / 0** | 3.0 | 19.2 | 0 | 2.6e-8 | 388 (−74.0%) | 2.4e-7 |
   | blast 5× | production G | 0 / 2 / 3 | 8.8 | 7.3 | 0 | 3.8e-2 | 319 | 4.8e-4 |
   | blast 5× | frozen at u_n | **5 / 0 / 0** | 7.0 | 7.9 | 0 | 3.0e-7 | 327 (+2.3%) | 1.6e-3 |

   Per step, Taylor–Green 20× (e = one-step error; d in units of each arm's error):

   | step | production stop, ‖G‖/‖G0‖ | frozen stop, ‖G‖/‖G0‖ | e production | e frozen | d / e_frozen | d / e_production |
   |---|---|---|---|---|---|---|
   | 1 | 10·floor, 1.4e-5 | 1e-6, 3.3e-8 | 2.25e-7 | 2.40e-7 | 1.39 | 1.48 |
   | **2** | **1e-6, 5.2e-7** | 1e-6, 3.1e-8 | **2.43e-8** | 1.99e-7 | 0.99 | **8.14** |
   | 3 | 10·floor, 1.6e-5 | 1e-6, 2.1e-8 | 5.92e-7 | 2.35e-7 | 2.49 | 0.99 |
   | 4 | 10·floor, 2.7e-5 | 1e-6, 2.1e-8 | 7.77e-7 | 2.08e-7 | 3.54 | 0.95 |
   | 5 | 10·floor, 2.1e-5 | 1e-6, 3.7e-8 | 5.79e-7 | 2.85e-7 | 2.16 | 1.06 |
   | 6 | 10·floor, 2.7e-4 | 1e-6, 3.3e-8 | 1.98e-6 | 2.82e-7 | 7.11 | 1.01 |
   | 7 | 10·floor, 5.7e-5 | 1e-6, 1.8e-8 | 8.85e-7 | 2.77e-7 | 3.42 | 1.07 |
   | 8 | 10·floor, 2.3e-4 | 1e-6, 4.3e-8 | 2.85e-6 | 1.99e-7 | 14.3 | 1.00 |
   | 9 | 10·floor, 3.1e-4 | 1e-6, 2.1e-8 | 4.19e-6 | 2.30e-7 | 18.3 | 1.00 |
   | 10 | 10·floor, 2.1e-4 | 1e-6, 9.7e-9 | 1.88e-6 | 3.18e-7 | 6.02 | 1.02 |

   Per step, blast 5×:

   | step | production stop, ‖G‖/‖G0‖ | frozen stop, ‖G‖/‖G0‖ | e production | e frozen | d / e_frozen | e_frozen / e_production |
   |---|---|---|---|---|---|---|
   | 1 | cap, 3.0e-2 | 1e-6, 3.5e-7 | 4.82e-4 | 1.59e-3 | 1.04 | 3.30 |
   | 2 | 10·floor, 1.0e-1 | 1e-6, 2.0e-7 | 6.80e-4 | 1.62e-3 | 1.12 | 2.39 |
   | 3 | 10·floor, 1.2e-1 | 1e-6, 3.0e-7 | 7.05e-4 | 1.55e-3 | 1.17 | 2.20 |
   | 4 | cap, 3.8e-2 | 1e-6, 7.9e-7 | 3.56e-4 | 1.44e-3 | 0.99 | 4.05 |
   | 5 | cap, 2.2e-2 | 1e-6, 2.2e-7 | 3.73e-4 | 1.61e-3 | 1.01 | 4.32 |

   The step-1 tight production solve (stop only at 1e-8, 20 passes) did not converge on either case (stalled at 1.35e-5 Taylor–Green, 6.85e-3 blast), so the "weight lag" against a converged true-G root could not be measured directly. Frozen-primal self-check: captured f = production f exactly (0.0), fwn at the capture point 1.5e-13 (Taylor–Green) / 3e-16 (blast); JIT cache stable. Timings (Taylor–Green): frozen f 0.90 t_f, frozen JVP 2.22 t_f, capture 1.19 t_f, production stable JVP 2.90 t_f.
10. **Verdict.**
    - **The stall is in G.** Freezing the weights inside G alone turns 9 of 10 floor-accepted Taylor–Green steps (30 inner caps) into 10 of 10 clean 1e-6 stops (3 passes, 0 caps) at 26% of the cost; on the blast it turns 0/5 converged into 5/5.
    - **But the frozen root is not the true root.** The frozen arm's one-step error is flat at 2.0–3.2e-7 on Taylor–Green. On the only step where the production solve itself converged (step 2), the true-G answer's error is 2.4e-8 and the frozen answer sits **8.1 true one-step errors** away from it. On every other step the production answer is under-solved, so d ≈ e_production (ratio 0.95–1.07): there the frozen answer is closer to RK3 than the under-solved production answer. On the blast the production arm never converged; the frozen error is 2.2–4.3× the (under-solved) production error. So the frozen-at-u_n answer differs from the true-G answer by about its own error, not by a small fraction of it. E11 §12.4's phrase "about one one-step error" is correct in units of the frozen arm's error; in units of the converged true-G error (the one clean step) it is 8×.
    - Consequence for the pilot: the frozen-at-u_n residual is a convergence fix, not an accuracy-neutral substitution at these Δt on these cases; it needs a correction (PART_A remedies: recapture + one pass, true-G correction) or the weight lag must be shown small in the target regime.
    - Caveat: this job had no sound in L; on Taylor–Green 128³ the sound sits at y ≈ 0.8, so this is the WENO-weight blocker of the plain scheme, not the at-rest sound blocker.

---

## D1. The frozen-at-u_n residual as a first-class pilot arm

1. **Task name.** Make resid = 'Gwn' (frozen at u_n) a first-class arm of the GPU pilot step.
2. **Plain-English explanation.** The pilot step already had the arm, but it relied on the first wrapper, which failed on the lane's JAX-Fluids version. It is now built from the portable v2 wrapper, which only uses the stencil attributes s_, _dr, eps and _cr. The step builds it on its own when the context does not supply it, and checks it before use.
3. **Goal.** One code path for laptop toys and GPU, faithful to production f, with honest cost counters.
4. **Scheme.** `code/D/d_step.py` (copy of base3d/e9_step.py; changes marked "E13-D"):
   - Gwn builds `e9_frozen_primal_v2.make_frozen_primal(cx)` if the context has no frozen primal. It is fail-loud: capture and fwn must reproduce production f to ≤ 1e-10, as in e9_h.
   - Separate counters for frozen-flux and frozen-JVP calls.
   - `floor_norm()` (floored momentum norm) usable by any arm, including the production step.
   - Optional `pred_scaled` (predictor FGMRES in norm-scaled variables, as the 1D step). Default off; U10 diagnostic only.
   - **The user-ruling stop rule**: `PilotRulingRule` = the shared `code/tools/stop_rule.RulingRule` logic, adapted to the e8_step interface ((stop, kind, thr), stall_pass). It is installed in memory by `install_ruling(S8)`; no E8 file is edited. A unit test against `RulingRule` on 2000 random residual histories (including NaN and stalls) passes. The drivers end a march on a step the rule fails.
   - `code/D/d_pilot.py` = copy of the GPU driver. It was not run, and it must not be submitted on real cases without the user's go-ahead.
5. **Test problem.** Self-checks on the three contexts (16³ toy, 64×2×2 toy, real JAX-Fluids 16³).
6. **Δt.** Not applicable.
7. **Comparison methods.** Production f; an independent stop-gradient frozen JVP.
8. **Measurement / 9. Table.**

   | context | capture vs production f | fwn at the capture point | frozen-primal JVP vs stop-gradient frozen JVP | weight arrays |
   |---|---|---|---|---|
   | 16³ toy (LF-split componentwise WENO5-Z), rest y = 2 / counter-flow y = 2 | 2.7e-12 / 9.9e-12 | 4.0e-12 / 1.1e-11 | 8.9e-13 / 3.0e-13 | 6 |
   | 64×2×2 toy (1D characteristic WENO5-Z + HLLC) | 5.8e-12 | 3.5e-12 | 4.1e-16 | 2 |
   | real JAX-Fluids 16³ (laptop upstream clone) | 0.0 | 1.3e-12 | not independent (the Glin JVP is built from the same wrapper) | 6 |

   On the toys capture is not bit-identical (≤ 1e-11) because the capture instance is a separate jitted function whose XLA fusion differs. On real JAX-Fluids it is bit-identical, as on the GPU (H2: 0.0).
10. **Verdict.** Done. The arm, the floored norm and the ruling stop rule are available to every context through one step class.

## D2. The 16³ CPU-JAX toy through the pilot code

**Run record.**
- Case: periodic unit cube, 16³ cells, Δx = 1/16, γ = 1.4, ρ = 1, p = 1/1.4 (c = 1), heat κ = 1e-6 T³ (negligible). A plane sound wave along x, one wavelength on the box (16 cells per wavelength), relative amplitude 1e-4. Variants: at rest; against a Mach-0.3 flow; "driver" (at rest, RK3-started history).
- Scheme and solver steps: as digest "Solver steps" with these settings: relaxed weights (Step9 arms) or option B (production arm); elimination preconditioner (Step9) or heat-only (production); predictor FGMRES(10) to τ_P = 1e-3; chord FGMRES(10) to τ_in = 1e-3; caps 10 passes / 100 inner iterations; FD slope c = 1e-7; user-ruling stop rule.
- Δt (each cell header): y = 1, 2, 3.5; acoustic CFL = 2.55·y; Δt = M·h_RK3 with h_RK3 = 0.3Δx/(c+|u|), so M = 8.5 / 17 / 29.7 at rest and 22.1 against the flow at y = 2. Driver: M = 20 (y = 2.36, acoustic CFL 6).
- t₀ → T, steps: t₀ = 0 (exact linear wave history at −Δt; driver: u_{n−1} = u0, u_n = RK3(u0, Δt)); 10 steps, T = 10Δt (1.59 to 5.57).
- Why: E9 ran this toy only with the linearised residual. The question is whether the frozen-at-u_n residual removes the at-rest WENO5-Z blocker in a genuinely 3D code path (componentwise WENO5-Z on a Lax–Friedrichs split flux, ε = 1e-30).
- What it does: marches every arm from the same start. A tight full-G solve at step 1 gives the true-G answer.
- Criterion: pass = 10 finite steps, no step failed by the ruling, ratio within 2% of the linear prediction. Key number: the step-1 distance from the true-G answer, in units of the one-step error.
- Result: see the verdict.

1. **Task name.** Pilot marches on the 16³ toy. Core grid: 5 cells × 5 arms. The remaining cells (counter-flow y = 1 and 3.5, rest y = 7, acoustic CFL 18) and the no-floor Step9 arms were queued but are blocked by the JAX import failure.
2. **Plain-English explanation.** As D3(a), but with a genuinely 3D flux: componentwise WENO5-Z on a global Lax–Friedrichs split. This is the toy E9 used for the GPU pilot.
3. **Goal.** As D3(a).
4. **Scheme.** See the run record. Arms: production (± floor), Step9 full residual + floor, linearised about u^P + floor, frozen at u_n + floor.
5–8. See the run record and the D3(a) measurement definitions (same code, `code/D/d_toy.py`; output `results/D/d_toy.json`; tables `results/D/d_toy_tables.md`).
9. **Tables.**

**rest_y2**: y = 2, acoustic CFL 5.09, Δt/h_RK3 = 17, |R(iy)| = 0.98916; tight full-G step-1 solve: reached 1e-6 after 15 passes (‖G‖/‖G0‖ 2.3e-08)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 2, 2 steps | 61.6556 [61.656, 61.656] | 0.981733 | 5.5 | 92.9 | 2 | 0/0/1/1 | 1.16e+03; 583 | - | 0.0382 | 1.14e+03 |
| production (no sound in L) + floor | ok, 10 steps | 0.978588 [0.97858, 0.9786] | 0.978589 | 9.9 | 92.6 | 10 | 7/0/0/3 | 0.0584; 0.0591 | - | 2.7e-08 | 2.04e+03 |
| Step9 full residual + floor | ok, 10 steps | 0.988783 [0.98877, 0.98879] | 0.988788 | 4.5 | 18 | 0 | 10/0/0/0 | 0.0108; 0.0108 | 1.5e-06 | 4.8e-08 | 197 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.988793 [0.98877, 0.98882] | 0.988788 | 2 | 15.6 | 0 | 10/0/0/0 | 0.0108; 0.0108 | 0.0286 | 7.2e-07 | 152 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.988801 [0.98879, 0.98881] | 0.988788 | 3 | 12.9 | 0 | 10/0/0/0 | 0.0108; 0.0108 | 6.3e-03 | 5.7e-08 | 184 |

**rest_y3.5**: y = 3.5, acoustic CFL 8.91, Δt/h_RK3 = 29.7, |R(iy)| = 0.92987; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 6.6e+04)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 2, 2 steps | 0.863413 [0.86341, 0.86341] | 0.843228 | 2.5 | 86 | 2 | 0/1/1/0 | 0.352; 20.9 | - | 0.333 | 480 |
| production (no sound in L) + floor | failed_stop_rule at step 3, 3 steps | 0.836423 [0.83063, 0.84221] | 0.838877 | 4.3 | 97.7 | 3 | 0/2/1/0 | 0.331; 0.327 | - | 7.7e-06 | 942 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 38 | 0 | 0/0/1/0 | 1.54; 1.54 | n/a (true-G ref not converged) | 8.5e-05 | 88 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.328; 0.328 | n/a (true-G ref not converged) | 4.2e-03 | 892 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.92958 [0.92958, 0.92958] | 0.929574 | 3 | 30.1 | 0 | 10/0/0/0 | 0.107; 0.107 | n/a (true-G ref not converged) | 9.3e-08 | 410 |

**cf_y2**: y = 2, acoustic CFL 5.09, Δt/h_RK3 = 22.1, |R(iy)| = 0.98916; tight full-G step-1 solve: reached 1e-6 after 8 passes (‖G‖/‖G0‖ 5.5e-09)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.0161; 0.0161 | - | 3.5e-05 | 446 |
| production (no sound in L) + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.0162; 0.0162 | - | 2.9e-05 | 446 |
| Step9 full residual + floor | failed_stop_rule at step 3, 3 steps | 0.955375 [0.94249, 0.96827] | 0.949638 | 5.3 | 98.9 | 3 | 2/0/1/0 | 0.0443; 0.0443 | 7.9e-08 | 3.2e-06 | 1.17e+03 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.965178 [0.93266, 0.99299] | 0.958895 | 3.6 | 99.4 | 10 | 9/1/0/0 | 0.0444; 0.0428 | 0.0132 | 1.1e-03 | 1.59e+03 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.964413 [0.93457, 0.99298] | 0.958895 | 3 | 98.9 | 10 | 10/0/0/0 | 0.0443; 0.0428 | 2.7e-03 | 1.5e-07 | 1.31e+03 |

**drv_M20**: y = 2.36, acoustic CFL 6, Δt/h_RK3 = 20, |R(iy)| = 0.97955; tight full-G step-1 solve: reached 1e-6 after 15 passes (‖G‖/‖G0‖ 2.3e-08)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 2, 2 steps | 2.9293 [2.9293, 2.9293] | 0.962371 | 6 | 95.2 | 2 | 0/0/1/1 | 15.5; 9.15 | - | 0.0365 | 1.27e+03 |
| production (no sound in L) + floor | ok, 10 steps | 0.955852 [0.95576, 0.95602] | 0.955917 | 7.1 | 96.6 | 10 | 0/8/0/2 | 0.101; 0.101 | - | 1.3e-07 | 1.53e+03 |
| Step9 full residual + floor | ok, 10 steps | 0.979161 [0.97914, 0.97917] | 0.979162 | 5 | 24.5 | 0 | 10/0/0/0 | 0.0216; 0.0216 | 1.8e-07 | 4.5e-08 | 288 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.979166 [0.97915, 0.97918] | 0.979162 | 2 | 21.1 | 0 | 10/0/0/0 | 0.0216; 0.0216 | 0.029 | 5.5e-06 | 201 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.979176 [0.97917, 0.97918] | 0.979162 | 3 | 16.8 | 0 | 10/0/0/0 | 0.0216; 0.0216 | 3.5e-03 | 4.3e-08 | 236 |

**rest_y1**: y = 1, acoustic CFL 2.55, Δt/h_RK3 = 8.49, |R(iy)| = 0.99962; tight full-G step-1 solve: reached 1e-6 after 5 passes (‖G‖/‖G0‖ 9.5e-09)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | ok, 10 steps | 0.999332 [0.99933, 0.99933] | 0.999331 | 3.4 | 44.3 | 0 | 10/0/0/0 | 4.5e-03; 4.6e-03 | - | 3.7e-08 | 344 |
| production (no sound in L) + floor | ok, 10 steps | 0.999332 [0.99933, 0.99933] | 0.999331 | 3 | 42.3 | 0 | 10/0/0/0 | 4.5e-03; 4.6e-03 | - | 3.7e-08 | 290 |
| Step9 full residual + floor | ok, 10 steps | 0.999399 [0.99939, 0.9994] | 0.999398 | 3.9 | 10.1 | 0 | 10/0/0/0 | 4.2e-04; 4.2e-04 | 5.0e-06 | 1.1e-07 | 104 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.999398 [0.9994, 0.9994] | 0.999398 | 2 | 6.9 | 0 | 10/0/0/0 | 4.3e-04; 4.2e-04 | 0.0724 | 6.2e-08 | 75.2 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.999402 [0.9994, 0.9994] | 0.999398 | 2 | 6.35 | 0 | 10/0/0/0 | 4.3e-04; 4.3e-04 | 0.202 | 9.8e-08 | 65.8 |


10. **Verdict.**
    - With the floored norm, the frozen-at-u_n residual passes every core cell: rest y = 1, 2, 3.5, counter-flow y = 2 and the M = 20 driver. Every step stops on the 1e-6 clause in 2–3 passes. Ratios are within 2e-5 of the linear prediction at rest and on the driver. At counter-flow y = 2 every inner solve hits the 100-iteration cap (all 10 steps are counted as capped), but each step still meets 1e-6 in 3 passes.
    - The linearised form fails at rest y = 3.5 (step 1). The production scheme fails on every cell from y = 2. With the floor it survives y = 2 and the driver, but only on capped steps, and its error is 5× Step9's.
    - On this toy the full residual with the floor also converges at rest y = 2 and on the driver (4.5–5 passes). E9 did not see this because it ran the full residual without the floor and under the old rule. It fails at y = 3.5 and at counter-flow y = 2.
    - **Distance from the true-G answer.** The tight full-G solve converged at rest y = 1 and 2, at counter-flow y = 2 and on the driver. Distances, in units of the arm's own one-step error:

      | cell | frozen at u_n + floor | linearised about u^P + floor | full residual + floor |
      |---|---|---|---|
      | rest y = 1 | 0.20 | 0.072 | 5e-6 |
      | rest y = 2 | 0.0063 | 0.029 | 1.5e-6 |
      | counter-flow y = 2 | 0.0027 | 0.013 | 8e-8 |
      | driver (y = 2.36) | 0.0035 | 0.029 | 2e-7 |

      The full-residual arm lands on the same root, which confirms the reference. The absolute distance (relative to the step change) is nearly the same at y = 1 and y = 2: 8.6e-5 vs 6.8e-5. Over the same range the one-step error grows 25× (4.3e-4 → 1.08e-2). So the weight lag matters only where the scheme's own error is small: 20% of it at y = 1, under 1% from y = 2 on. This is the same mechanism as Taylor–Green at 20× in D5, where the scheme error is 2.4e-8 and the lag is 8× that.
    - The lag is roughly constant in y rather than growing like Δt, as a naive O(Δt·∂ω/∂t) estimate would suggest. A plausible reason: once the wave moves a large fraction of a cell per step, the weight change per step saturates. This is an observation, not checked theory.
## D3(a). The JAX-Fluids-faithful 1D-equivalent toy (64×2×2) through the pilot code

**Run record.**
- Case: 64×2×2 periodic box of x-only states (the 1D problem embedded in 3D), Δx = 1/64, γ = 5/3, ρ = 1, p = 0.6 (c = 1), κ = 0. Sound wave, 16 cells per wavelength (4 wavelengths), amplitude 1e-4: at rest, against a Mach-0.3 flow, and "driver" cells (at rest, RK3-started history).
- Scheme and solver steps: as D2 (relaxed weights / option B; elimination / heat-only preconditioner; τ_P = τ_in = τ_cg = 1e-3; caps 10/100; FD slope c = 1e-7; user-ruling stop rule).
- Δt: y = 1, 2, 3.5, 7 (acoustic CFL 2.55, 5.09, 8.91, 17.8; M·h_RK3 with h_RK3 = 0.1Δx/c: M = 25.5, 50.9, 89.1, 178); drivers acoustic CFL 6 and 18 (y = 2.36, 7.07; M = 60, 180).
- t₀ → T, steps: t₀ = 0; 10 steps; T = 10Δt (0.40 to 2.81).
- Why: the toy evaluates the 1D scheme's flux (which the 1D studies used) through the GPU pilot code; it checks that the pilot reproduces the 1D conclusions and gives the frozen answer's distance from the true-G answer.
- What it does / criterion: as D2 (pass = 10 finite steps, no ruling failure, ratio within 2% of prediction; distance to the true-G root in units of the one-step error).
- Result: see the verdict.


1. **Task name.** Pilot marches on the 1D-equivalent toy: every cell, every arm, user-ruling stop rule.
2. **Plain-English explanation.** The 64×2×2 toy holds x-only states and evaluates the 1D scheme's flux (WENO5-Z on characteristic primitive variables, HLLC with Einfeldt speeds) in JAX, so the GPU pilot code runs on exactly the problem the 1D studies used. It checks whether the pilot reproduces the 1D conclusions, and it gives the frozen answer's distance from the true-residual answer.
3. **Goal.** Does the frozen-at-u_n residual remove the at-rest blocker through the pilot code? Where does it fail? How far is its answer from the true-G answer, in units of the one-step error?
4. **Scheme.** As digest "Solver steps" with: relaxed weights for every Step9 arm (option B for the production arm); preconditioner = five elimination factor solves (Step9) or the heat-only factor (production); production tolerances τ_P = τ_in = τ_cg = 1e-3, caps 10 passes / 100 inner iterations; **stop rule = the user ruling** (‖G‖ ≤ 1e-6‖G0‖, or ‖G‖ ≤ 10·floor with the floor taken over passes only and accepted only if floor ≤ 1e-3‖G0‖; a stall with a higher floor fails the step and ends the march); FD slope c = 1e-7. Arms: production `Step8`; `Step9` full residual; linearised about u^P; frozen at u_n (v2 wrapper); each ± floored momentum norm (one comparison per norm setting; nothing else changes between arms).
5. **Test problem.** γ = 5/3, ρ = 1, p = 0.6 (c = 1); 64 cells, 16 cells per wavelength, amplitude 1e-4. Wave at rest; wave against a Mach-0.3 flow; "driver" cells = wave at rest started from an RK3 history (u_{n−1} = u0, u_n = RK3(u0, Δt)) at acoustic CFL 6 and 18 (the 16³ toy's M = 20 and 60).
6. **Δt.** y = 1, 2, 3.5, 7 (acoustic CFL 2.55·y); drivers y = 2.36, 7.07. Δt/h_RK3 is in each table header (h_RK3 = 0.1 Δx/c here).
7. **Comparison methods.** Linear prediction = the same scheme on the toy's 3×3 Fourier symbols (FD of the toy f at amplitude 1e-4 around the background; L symbol of L_ac), same Δt; |R(iy)|; RK3 from the same u_n with h ≤ h_RK3 (one-step error, ‖u − u_RK3‖/‖u_RK3 − u_n‖); a tight full-G solve at step 1 (stop only at 1e-8·G0, τ_in 1e-9, caps 15/200) = the true-G answer when it reaches ≤ 1e-6.
8. **Measurement.** Population: 10 steps per march (fewer if the march failed); amplitude ratio = x-mode amplitude ratio per step, mean over steps 3–10; stops counted per clause (1e-6 / ruling floor / ruling fail / pass cap); "capped" = any inner cap or the pass cap; checkerboard = rms of the 2-cell mode of p over the rms of p's perturbation (max over steps); f-evaluations per step counting a frozen JVP as 2 f; step-1 distance to the true-G answer in units of the arm's own one-step error (only where the true-G solve converged). Self-checks: toy flux = the 1D numpy flux to 5.0e-12; v2 capture vs production f 5.8e-12; fwn at the capture point 3.5e-12; frozen-primal JVP vs a stop-gradient frozen JVP 4.1e-16. Script `code/D/d_toy_g.py`, output `results/D/d_toy_g.json`, tables `results/D/d_toy_g_tables.md` (`code/D/d_tables.py`).
9. **Tables.**

**rest_y1**: y = 1, acoustic CFL 2.55, Δt/h_RK3 = 25.5, |R(iy)| = 0.99962; tight full-G step-1 solve: reached 1e-6 after 15 passes (‖G‖/‖G0‖ 1.3e-08)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | ok, 10 steps | 0.999382 [0.99938, 0.99938] | 0.999381 | 8.4 | 89.2 | 10 | 9/1/0/0 | 4.5e-03; 4.6e-03 | - | 2.6e-07 | 1.67e+03 |
| production (no sound in L) + floor | ok, 10 steps | 0.999382 [0.99938, 0.99938] | 0.999381 | 7.5 | 87.2 | 10 | 7/2/0/1 | 4.5e-03; 4.6e-03 | - | 2.7e-07 | 1.46e+03 |
| Step9 full residual | ok, 10 steps | 0.999449 [0.99945, 0.99945] | 0.999449 | 9.1 | 89.7 | 10 | 2/3/0/5 | 4.6e-04; 4.6e-04 | 6.5e-05 | 2.5e-07 | 1.83e+03 |
| Step9 full residual + floor | ok, 10 steps | 0.999449 [0.99945, 0.99945] | 0.999449 | 9.4 | 90.9 | 10 | 0/3/0/7 | 4.6e-04; 4.6e-04 | 1.5e-04 | 2.3e-07 | 1.91e+03 |
| Step9 linearised about u^P | ok, 10 steps | 0.99945 [0.99945, 0.99945] | 0.999449 | 2 | 4.8 | 0 | 10/0/0/0 | 4.7e-04; 4.7e-04 | 0.0434 | 6.5e-08 | 58.4 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.99945 [0.99945, 0.99945] | 0.999449 | 2 | 5.1 | 0 | 10/0/0/0 | 4.7e-04; 4.7e-04 | 0.0433 | 6.5e-08 | 60.8 |
| Step9 frozen at u_n | ok, 10 steps | 0.999451 [0.99945, 0.99945] | 0.999449 | 2 | 6.2 | 0 | 10/0/0/0 | 4.7e-04; 4.7e-04 | 0.171 | 1.8e-07 | 64.6 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.999451 [0.99945, 0.99945] | 0.999449 | 2 | 6.4 | 0 | 10/0/0/0 | 4.7e-04; 4.7e-04 | 0.171 | 1.9e-07 | 66.2 |

**rest_y2**: y = 2, acoustic CFL 5.09, Δt/h_RK3 = 50.9, |R(iy)| = 0.98916; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 0.0651)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.0584; 0.0584 | - | 1.0e-04 | 448 |
| production (no sound in L) + floor | ok, 10 steps | 0.978672 [0.97866, 0.97869] | 0.97867 | 10 | 99.6 | 10 | 0/0/0/10 | 0.0584; 0.0591 | - | 1.2e-06 | 2.21e+03 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 0.163; 0.163 | n/a (true-G ref not converged) | 0.0124 | 224 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 0.0115; 0.0115 | n/a (true-G ref not converged) | 1.6e-03 | 668 |
| Step9 linearised about u^P | ok, 10 steps | 0.988877 [0.98887, 0.98889] | 0.988875 | 2 | 12.4 | 0 | 10/0/0/0 | 0.0109; 0.0109 | n/a (true-G ref not converged) | 2.9e-06 | 124 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.988878 [0.98888, 0.98888] | 0.988875 | 2 | 11.3 | 0 | 10/0/0/0 | 0.0109; 0.0109 | n/a (true-G ref not converged) | 2.8e-06 | 114 |
| Step9 frozen at u_n | ok, 10 steps | 0.988885 [0.98888, 0.98889] | 0.988875 | 3 | 15.8 | 0 | 10/0/0/0 | 0.0108; 0.0108 | n/a (true-G ref not converged) | 3.6e-07 | 221 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.988885 [0.98888, 0.98889] | 0.988875 | 3 | 14.7 | 0 | 10/0/0/0 | 0.0108; 0.0108 | n/a (true-G ref not converged) | 3.6e-07 | 207 |

**rest_y3.5**: y = 3.5, acoustic CFL 8.91, Δt/h_RK3 = 89.1, |R(iy)| = 0.92987; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 854)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 0.332; 0.332 | - | 6.2e-04 | 668 |
| production (no sound in L) + floor | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 0.331; 0.331 | - | 3.1e-04 | 668 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 4.68; 4.68 | n/a (true-G ref not converged) | 0.518 | 446 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 6.61; 6.61 | n/a (true-G ref not converged) | 0.0806 | 224 |
| Step9 linearised about u^P | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.48; 0.48 | n/a (true-G ref not converged) | 1.7e-03 | 892 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.354; 0.354 | n/a (true-G ref not converged) | 2.3e-04 | 892 |
| Step9 frozen at u_n | failed_stop_rule at step 2, 2 steps | 0.886175 [0.88617, 0.88617] | 0.929643 | 2.5 | 82 | 2 | 0/1/1/0 | 0.208; 0.278 | n/a (true-G ref not converged) | 0.015 | 910 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.929646 [0.92964, 0.92965] | 0.929642 | 3 | 50.7 | 0 | 10/0/0/0 | 0.107; 0.107 | n/a (true-G ref not converged) | 3.2e-07 | 683 |

**rest_y7**: y = 7, acoustic CFL 17.8, Δt/h_RK3 = 178, |R(iy)| = 0.72867; tight full-G step-1 solve: NOT reached after 5 passes (‖G‖/‖G0‖ nan)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.15; 2.15 | - | 0.146 | 446 |
| production (no sound in L) + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.05; 2.05 | - | 1.1e-04 | 446 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 7.29; 7.29 | n/a (true-G ref not converged) | 5.2e-03 | 224 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 4.4; 4.4 | n/a (true-G ref not converged) | 1.3e-03 | 224 |
| Step9 linearised about u^P | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.18; 2.18 | n/a (true-G ref not converged) | 3.0e-04 | 892 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.07; 2.07 | n/a (true-G ref not converged) | 5.8e-04 | 892 |
| Step9 frozen at u_n | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 1.79; 1.79 | n/a (true-G ref not converged) | 8.6e-05 | 887 |
| Step9 frozen at u_n + floor | failed_stop_rule at step 8, 8 steps | 0.728632 [0.72863, 0.72864] | 0.728633 | 6.8 | 100 | 8 | 5/0/1/2 | 2; 2 | n/a (true-G ref not converged) | 1.6e-03 | 2.99e+03 |

**cf_y1**: y = 1, acoustic CFL 2.55, Δt/h_RK3 = 25.5, |R(iy)| = 0.99962; tight full-G step-1 solve: reached 1e-6 after 15 passes (‖G‖/‖G0‖ 2.3e-08)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | ok, 10 steps | 0.999829 [0.99983, 0.99983] | 0.999829 | 7.8 | 94.1 | 10 | 1/6/0/3 | 1.1e-03; 1.1e-03 | - | 3.2e-07 | 1.65e+03 |
| production (no sound in L) + floor | ok, 10 steps | 0.999829 [0.99983, 0.99983] | 0.999829 | 7.6 | 92.9 | 10 | 1/7/0/2 | 1.1e-03; 1.1e-03 | - | 3.0e-07 | 1.58e+03 |
| Step9 full residual | failed_stop_rule at step 2, 2 steps | 0.997964 [0.99796, 0.99796] | 0.997936 | 6 | 90.2 | 2 | 0/0/1/1 | 4.0e-03; 4.0e-03 | 2.1e-05 | 4.2e-07 | 1.21e+03 |
| Step9 full residual + floor | failed_stop_rule at step 3, 3 steps | 0.998841 [0.99796, 0.99972] | 0.998512 | 7.3 | 92.2 | 3 | 0/0/1/2 | 4.0e-03; 4.0e-03 | 8.9e-06 | 2.4e-07 | 1.51e+03 |
| Step9 linearised about u^P | ok, 10 steps | 0.999109 [0.99802, 1] | 0.998828 | 2 | 14 | 0 | 10/0/0/0 | 4.0e-03; 4.0e-03 | 4.5e-03 | 1.0e-07 | 136 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.999109 [0.99802, 1] | 0.998828 | 2 | 13.9 | 0 | 10/0/0/0 | 4.0e-03; 4.0e-03 | 4.5e-03 | 1.0e-07 | 135 |
| Step9 frozen at u_n | ok, 10 steps | 0.999108 [0.99802, 1] | 0.998828 | 2 | 14.6 | 0 | 10/0/0/0 | 4.0e-03; 4.0e-03 | 0.0212 | 1.4e-07 | 138 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.999108 [0.99802, 1] | 0.998828 | 2 | 14.3 | 0 | 10/0/0/0 | 4.0e-03; 4.0e-03 | 0.0212 | 1.4e-07 | 134 |

**cf_y2**: y = 2, acoustic CFL 5.09, Δt/h_RK3 = 50.9, |R(iy)| = 0.98916; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 509)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 5, 5 steps | 0.996553 [0.99655, 0.99656] | 0.99655 | 8.4 | 100 | 5 | 0/1/1/3 | 0.0163; 0.0167 | - | 1.1e-04 | 1.87e+03 |
| production (no sound in L) + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.0162; 0.0162 | - | 4.7e-05 | 446 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 0.529; 0.529 | n/a (true-G ref not converged) | 0.0288 | 224 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 0.493; 0.493 | n/a (true-G ref not converged) | 0.0493 | 224 |
| Step9 linearised about u^P | ok, 10 steps | 0.971889 [0.95291, 0.9895] | 0.96183 | 2 | 79 | 0 | 10/0/0/0 | 0.0331; 0.0322 | n/a (true-G ref not converged) | 7.1e-06 | 711 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.971889 [0.95291, 0.9895] | 0.96183 | 2 | 82 | 0 | 10/0/0/0 | 0.0331; 0.0322 | n/a (true-G ref not converged) | 7.1e-06 | 738 |
| Step9 frozen at u_n | ok, 10 steps | 0.971889 [0.9529, 0.9895] | 0.96183 | 3 | 85.1 | 0 | 10/0/0/0 | 0.0331; 0.0322 | n/a (true-G ref not converged) | 1.8e-07 | 1.14e+03 |
| Step9 frozen at u_n + floor | ok, 10 steps | 0.971889 [0.9529, 0.9895] | 0.96183 | 3 | 84.3 | 0 | 10/0/0/0 | 0.0331; 0.0322 | n/a (true-G ref not converged) | 1.8e-07 | 1.13e+03 |

**cf_y3.5**: y = 3.5, acoustic CFL 8.91, Δt/h_RK3 = 89.1, |R(iy)| = 0.92987; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 1.04e+03)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 5 | 100 | 1 | 0/0/1/0 | 0.116; 0.116 | - | 1.3e-03 | 1.11e+03 |
| production (no sound in L) + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.118; 0.118 | - | 9.4e-04 | 446 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 11.8; 11.8 | n/a (true-G ref not converged) | 0.564 | 224 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 1.98; 1.98 | n/a (true-G ref not converged) | 0.525 | 446 |
| Step9 linearised about u^P | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.854; 0.854 | n/a (true-G ref not converged) | 0.056 | 892 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.888; 0.888 | n/a (true-G ref not converged) | 0.0604 | 892 |
| Step9 frozen at u_n | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.743; 0.743 | n/a (true-G ref not converged) | 0.362 | 887 |
| Step9 frozen at u_n + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.754; 0.754 | n/a (true-G ref not converged) | 0.0344 | 887 |

**drv_M20**: y = 2.36, acoustic CFL 6, Δt/h_RK3 = 60, |R(iy)| = 0.97955; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 485)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 0.101; 0.101 | - | 6.2e-04 | 668 |
| production (no sound in L) + floor | failed_stop_rule at step 2, 2 steps | 0.96248 [0.96248, 0.96248] | 0.962451 | 7 | 100 | 2 | 0/1/1/0 | 0.101; 0.0983 | - | 4.9e-04 | 1.56e+03 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 0.309; 0.309 | n/a (true-G ref not converged) | 0.273 | 224 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 0.157; 0.157 | n/a (true-G ref not converged) | 0.0296 | 224 |
| Step9 linearised about u^P | ok, 10 steps | 0.979259 [0.97925, 0.97926] | 0.979253 | 2 | 17.8 | 0 | 10/0/0/0 | 0.0217; 0.0217 | n/a (true-G ref not converged) | 4.3e-06 | 170 |
| Step9 linearised about u^P + floor | ok, 10 steps | 0.979259 [0.97925, 0.97926] | 0.979253 | 2 | 14.1 | 0 | 10/0/0/0 | 0.0217; 0.0217 | n/a (true-G ref not converged) | 4.3e-06 | 137 |
| Step9 frozen at u_n | failed_stop_rule at step 9, 9 steps | 0.979262 [0.97926, 0.97927] | 0.979253 | 2.9 | 35.6 | 1 | 8/0/1/0 | 0.0216; 0.0216 | n/a (true-G ref not converged) | 1.9e-04 | 465 |
| Step9 frozen at u_n + floor | failed_stop_rule at step 9, 9 steps | 0.979262 [0.97926, 0.97927] | 0.979253 | 2.9 | 31.3 | 1 | 8/0/1/0 | 0.0216; 0.0216 | n/a (true-G ref not converged) | 9.0e-04 | 412 |

**drv_M60**: y = 7.07, acoustic CFL 18, Δt/h_RK3 = 180, |R(iy)| = 0.72490; tight full-G step-1 solve: NOT reached after 12 passes (‖G‖/‖G0‖ nan)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.28; 2.28 | - | 0.54 | 446 |
| production (no sound in L) + floor | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 1.85; 1.85 | - | 1.5e-03 | 668 |
| Step9 full residual | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 20.9; 20.9 | n/a (true-G ref not converged) | 0.0198 | 224 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 29.5; 29.5 | n/a (true-G ref not converged) | 0.567 | 224 |
| Step9 linearised about u^P | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 3.06; 3.06 | n/a (true-G ref not converged) | 0.0145 | 892 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.25; 2.25 | n/a (true-G ref not converged) | 3.7e-04 | 892 |
| Step9 frozen at u_n | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 2.02; 2.02 | n/a (true-G ref not converged) | 0.019 | 887 |
| Step9 frozen at u_n + floor | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 1.83; 1.83 | n/a (true-G ref not converged) | 3.6e-05 | 1.33e+03 |


10. **Verdict.**
    - The pilot reproduces the 1D conclusions. Under the ruling rule, the frozen-at-u_n residual with the floored norm completes the wave at rest at y = 1, 2 and 3.5 (10/10 steps by the 1e-6 clause, 2–3 passes, 0 capped steps), with ratios equal to the linear prediction to 1e-5 or better (0.929646 vs 0.929642 at y = 3.5). The full residual fails at step 1 from y = 2 (and at steps 2–3 already at counter-flow y = 1). The linearised form fails at rest y = 3.5. Without the floor, the frozen form fails at y = 3.5 (step 2).
    - At rest y = 7 (acoustic CFL 17.8) the frozen+floor arm runs 7 steps with ratios on the prediction (0.72863) but needs 100 inner iterations per pass, and fails by the ruling at step 8. This is past the inner operator's indefiniteness limit (acoustic CFL 15.6 for the relaxed weights).
    - Against a Mach-0.3 flow: y = 1 and 2 complete (frozen and linearised alike); y = 3.5 fails with every residual (as in 1D Part F). At y = 2 the measured mean ratio is 0.97189 against the prediction 0.96183, the same 1.0% gap as 1D Part F (U5, still unreconciled; the per-step ratios swing 0.953–0.990).
    - New failure: on the driver cell at acoustic CFL 6 (RK3-started history) the frozen arm converges cleanly for 8 steps. Then at step 9 its inner iterations jump to the cap, it stalls at ‖G‖/‖G0‖ = 2.2e-2 and the ruling fails the step. The linearised form completes all 10 steps. The old rule would have accepted that step on the 10·floor clause. Cause not isolated (candidate: the weights captured at u_n jump between steps on a nearly flat state; checkerboard share rose to 9e-4 at that step).
    - **Distance from the true-G answer** (only where the tight full-G solve converged, all at y = 1): frozen at u_n 0.17 (rest) and 0.021 (counter-flow) of the one-step error; linearised 0.043 and 0.0045. Consistency check at rest y = 1: true-G error 4.636e-4, frozen error 4.699e-4, distance 8.0e-5; the triangle inequality holds (6.3e-6 ≤ 8.0e-5 ≤ 9.3e-4). The distance is 8e-5 of the step change, which matches Part F's "frozen vs full 4.8e-5 – 2.2e-4". At y ≥ 2 the tight full-G solve from the predictor does not converge (0.065 to 1e3·G0), so no true-G answer exists there from this route. Second route (`code/D/d_truth.py`, results/D/d_truth_g.json): a tight full-G solve started from the frozen answer and, separately, from the linearised answer. At y = 1 (rest, counter-flow) both starts reach the same root, agreeing to ≤ 1e-3 of the error, and reproduce the distances above (0.174 and 0.0212 in true-error units). At y ≥ 2 it stalls at 8e-4 – 5e-3 of G0 even from the frozen answer: the true-G root is not reachable with the production chord. The stalled iterates keep one-step errors within 0.1–0.4% of the frozen arm's (rest y = 2: 0.010858 vs 0.010847).
## D3(b). The real JAX-Fluids residual on the laptop CPU (16³)

**Run record.**
- Case: periodic unit cube, 16³, Δx = 1/16, γ = 5/3, R = 0.6, ρ = 1, p = 0.6 (c = 1), μ = 1e-6, κ = 1e-6 T³. A plane sound wave along x (one wavelength = 16 cells, amplitude 1e-4), at rest and against a Mach-0.3 flow. A Taylor–Green-like vortex (U0 = 0.1, Mach 0.1; u = U0 sin x cos y cos z, v = −U0 cos x sin y cos z on [0, 2π)³ mapped to the unit box).
- Numerics: the lane's numerical setup (`E3_step_size_resolution/setup/K0/numerical_setup.json`): Godunov, HLLC with Einfeldt speeds, WENO5-Z on characteristic-primitive variables, CENTRAL4 dissipative fluxes, NASA positivity flux limiter + interpolation limiter on, double precision. The residual is built through the lane's own wrappers (E2 `build_residual` → E1 `Residual`). JAX-Fluids = the laptop's U1 upstream clone (0.2.1), not the ORCD lane version, so this is faithful to JAX-Fluids, not bit-identical to the lane.
- Scheme and solver steps: as D2 (Step9 arms with the floored norm; production arm; ruling stop rule).
- Δt: rest y = 1, 2, 3.5 (h_RK3 = 0.9Δx/(c+|u|), so M = 2.83 / 5.66 / 9.9); counter-flow y = 2 (M = 7.36); Taylor–Green-like at M = 20 (acoustic CFL 16.4) and M = 5 (acoustic CFL 4.1, queued).
- t₀ → T, steps: t₀ = 0; 8 steps (T = 8Δt = 1.27 to 4.46). Per-march wall limit 420 s; a march that hits it is marked "wall limit", which is not a failure.
- Why: the toys only mimic JAX-Fluids. This tests the actual JAX-Fluids residual, limiters included, as far as the laptop allows.
- What it does / criterion / result: as D2.

Feasibility (smoke test): build 32 s; RSS 410–700 MB; t_f = 21 ms at 16³. v2 capture vs f = 0.0; fwn at the capture point 1.3e-12. f of the uniform background = 0 exactly. The positivity setup reads back as configured (NASA flux limiter, interpolation limiter on). 24³ and larger were not attempted because of memory.

9. **Tables** (`code/D/d3b_jxf.py`, `results/D/d3b_jxf.json`, `results/D/d3b_jxf_tables.md`):

**rest_y1**: y = 1, acoustic CFL 2.55, Δt/h_RK3 = 2.83, |R(iy)| = 0.99962; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 1.7e-06)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | wall limit after 4 steps, 4 steps | 0.999377 [0.99938, 0.99938] | 0.999376 | 8 | 88.4 | 4 | 4/0/0/0 | 5.1e-03; 5.1e-03 | - | 2.6e-07 | 1.57e+03 |
| Step9 full residual + floor | wall limit after 5 steps, 5 steps | 0.999445 [0.99944, 0.99944] | 0.999443 | 8.8 | 84.3 | 5 | 0/2/0/3 | 1.3e-03; 1.3e-03 | n/a (true-G ref not converged) | 1.8e-07 | 1.69e+03 |
| Step9 linearised about u^P + floor | ok, 8 steps | 0.999445 [0.99944, 0.99945] | 0.999444 | 2 | 5.12 | 0 | 8/0/0/0 | 1.3e-03; 1.3e-03 | n/a (true-G ref not converged) | 6.1e-08 | 61 |
| Step9 frozen at u_n + floor | ok, 8 steps | 0.999446 [0.99944, 0.99945] | 0.999444 | 2 | 6.25 | 0 | 8/0/0/0 | 1.3e-03; 1.3e-03 | n/a (true-G ref not converged) | 1.7e-07 | 65 |

**rest_y2**: y = 2, acoustic CFL 5.09, Δt/h_RK3 = 5.66, |R(iy)| = 0.98916; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 0.0122)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.458; 0.458 | - | 5.8e-03 | 446 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.0108; 0.0108 | n/a (true-G ref not converged) | 6.6e-05 | 446 |
| Step9 linearised about u^P + floor | ok, 8 steps | 0.988868 [0.98887, 0.98887] | 0.988865 | 2 | 9.38 | 0 | 8/0/0/0 | 0.0103; 0.0103 | n/a (true-G ref not converged) | 1.4e-06 | 97.5 |
| Step9 frozen at u_n + floor | ok, 8 steps | 0.988878 [0.98887, 0.98888] | 0.988865 | 3 | 11.8 | 0 | 8/0/0/0 | 0.0103; 0.0103 | n/a (true-G ref not converged) | 9.8e-08 | 170 |

**rest_y3.5**: y = 3.5, acoustic CFL 8.91, Δt/h_RK3 = 9.9, |R(iy)| = 0.92987; tight full-G step-1 solve: NOT reached after 1 passes (‖G‖/‖G0‖ nan)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.4; 0.4 | - | 1.8e-03 | 446 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 208; 208 | n/a (true-G ref not converged) | 0.322 | 224 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 5, 5 steps | 0.904767 [0.88786, 0.92167] | 0.929633 | 3 | 88.5 | 3 | 3/1/1/0 | 0.106; 0.113 | n/a (true-G ref not converged) | 0.0317 | 1.18e+03 |
| Step9 frozen at u_n + floor | ok, 8 steps | 0.929637 [0.92963, 0.92964] | 0.929632 | 3 | 26.3 | 0 | 8/0/0/0 | 0.107; 0.107 | n/a (true-G ref not converged) | 2.5e-07 | 359 |

**cf_y2**: y = 2, acoustic CFL 5.09, Δt/h_RK3 = 7.36, |R(iy)| = 0.98916; tight full-G step-1 solve: NOT reached after 11 passes (‖G‖/‖G0‖ nan)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 0.0163; 0.0163 | - | 3.5e-05 | 668 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 1 | 100 | 1 | 0/0/1/0 | 0.858; 0.858 | n/a (true-G ref not converged) | 0.0794 | 224 |
| Step9 linearised about u^P + floor | ok, 8 steps | 0.973632 [0.9529, 0.98949] | 0.963121 | 2 | 64.6 | 0 | 8/0/0/0 | 0.033; 0.0322 | n/a (true-G ref not converged) | 7.3e-06 | 583 |
| Step9 frozen at u_n + floor | wall limit after 7 steps, 7 steps | 0.971792 [0.95289, 0.98949] | 0.961486 | 3 | 64.1 | 0 | 7/0/0/0 | 0.033; 0.0317 | n/a (true-G ref not converged) | 1.8e-07 | 858 |

**tgv_M20**: y = 6.46, acoustic CFL 16.4, Δt/h_RK3 = 20, |R(iy)| = 0.75903; tight full-G step-1 solve: NOT reached after 15 passes (‖G‖/‖G0‖ 0.478)

| arm | outcome | ratio, steps 3+ [min, max] | linear prediction | passes | inner its | capped | stops 1e-6/floor/fail/cap | one-step err (step 1; median) | step-1 dist to true-G / err | max checkerboard p | f-evals per step |
|---|---|---|---|---|---|---|---|---|---|---|---|
| production (no sound in L) | failed_stop_rule at step 1, 1 steps | -  | - | 3 | 100 | 1 | 0/0/1/0 | 0.207; 0.207 | - | 3.1e-05 | 668 |
| Step9 full residual + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.423; 0.423 | n/a (true-G ref not converged) | 2.8e-07 | 446 |
| Step9 linearised about u^P + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.41; 0.41 | n/a (true-G ref not converged) | 3.0e-06 | 892 |
| Step9 frozen at u_n + floor | failed_stop_rule at step 1, 1 steps | -  | - | 2 | 100 | 1 | 0/0/1/0 | 0.347; 0.347 | n/a (true-G ref not converged) | 2.1e-06 | 887 |


10. **Verdict.** No true-G distance: the tight full-G solve from the predictor does not converge on real JAX-Fluids at any cell. The second route (start from the frozen answer) was blocked by the JAX import failure after the restart.
    - **The frozen-at-u_n residual with the floored norm removes the at-rest blocker on the real JAX-Fluids residual.** At rest y = 1, 2 and 3.5 it takes 8 of 8 steps by the 1e-6 clause, with 2–3 passes, 6–26 inner iterations and 0 capped steps. Ratios match the linear prediction: 0.999446 vs 0.999444, 0.988878 vs 0.988865, 0.929637 vs 0.929632.
    - The production scheme and the full residual fail at step 1 from y = 2. At y = 1 they survive only on capped steps (4–5 steps inside the wall limit). The linearised form passes y = 1 and 2 but fails at y = 3.5 (step 5).
    - Counter-flow Mach 0.3, y = 2: frozen and linearised both complete (7 of 7 within the wall limit, and 8 of 8). The ratio again sits about 1% off the prediction (0.9718 vs 0.9615; U5).
    - Taylor–Green-like vortex at M = 20 (acoustic CFL 16.4, beyond the relaxed weights' inner limit of 15.6): every arm fails at step 1. M = 5 is queued.
## D4. U10: why the pilot's frozen-at-u_n residual "needed 10 passes" where the 1D step needed 3

**Run record.**
- Case: the D3(a) box, rest wave y = 2 (Δx = 1/64; Δt = 0.0796; acoustic CFL 5.09; M = 50.9 h_RK3).
- Scheme: frozen-at-u_n residual + floored norm, relaxed weights, production tolerances; OLD stop rule on purpose (U10 is a statement about the pre-ruling rule).
- t₀ → T, steps: t₀ = 0; step 1 instrumented in detail, then 5-step marches (T = 0.40).
- Why: U10. What it does: identical states into both codes, ingredient by ingredient, then pass-by-pass. Criterion: the first ingredient that differs beyond round-off explains the pass counts. Result: none differs; the pass counts are equal (3 = 3); the E9 "10 passes" came from the E9 harness running the tight test rule.


1. **Task name.** Stage-by-stage comparison of the pilot step and the 1D step on identical states.
2. **Plain-English explanation.** E9 reported that, through the GPU pilot code, the frozen-at-u_n residual took 10 passes (the outer cap) on a sound wave at rest, while the 1D numpy step took 3 passes, although the two answers agreed to 1e-9. We put both codes on the same state and compared every ingredient, then the pass-by-pass residuals.
3. **Goal.** Find the first difference (stop rule, norm, FD step in the chord, predictor).
4. **Scheme.** As digest "Solver steps" with: relaxed weights, sound in L at rest, frozen-at-u_n residual, floored momentum norm, production tolerances (τ_P, τ_in, τ_cg 1e-3; caps 10 / 100), production stop rule (this test is about the pre-ruling rule by construction). Pilot = `d_step.Step9` resid 'Gwn' (v2 frozen primal, exact frozen JVP in the chord); 1D = `stepF.make_step_g('un')` (FD chord, ε_A = 1e-7).
5. **Test problem.** Sound wave at rest, 16 cells per wavelength, 64 cells (pilot: the 64×2×2 x-only toy, a JAX port of the same 1D flux: WENO5-Z on characteristic primitive variables + HLLC/Einfeldt, ε = 1e-40), amplitude 1e-4, γ = 5/3, exact linear history.
6. **Δt.** y = 2 (Δt = 0.0796, acoustic CFL 5.1).
7. **Comparison methods.** The 1D step (same Δt); a tight pilot solve (stop at 1e-8·G0) as the converged root u*.
8. **Measurement.** Step 1: relative differences of each ingredient; passes, ‖G‖/‖G0‖ per pass, inner iterations, distance of every iterate from u*. Then 5-step marches (steps 1–5) per arm. Script `code/D/d_u10.py`, output `results/D/d_u10_y2.json`.
9. **Tables.**

   Ingredients on the same state (relative difference, pilot vs 1D):

   | ingredient | difference | comment |
   |---|---|---|
   | f(u_n), f(u_{n−1}) | 5.0e-12, 4.9e-12 | JAX vs numpy round-off |
   | F (right-hand side) | 1.5e-14 | |
   | L_tot v | 7.1e-17 | |
   | chord product A v | 2.8e-7 | exact frozen JVP vs FD (ε_A = 1e-7): the FD truncation |
   | M⁻¹ v at τ_cg 1e-3 / 1e-10 | 1.9e-7 / 1.3e-14 | CG tolerance only |
   | predictor u^P | 5.4e-6 | 1D runs the predictor FGMRES in norm-scaled variables, the pilot unscaled; both at τ_P 1e-3 |
   | norm weights (ρ, m, E) | constant ratio 0.3873 = √(3·64/(5·256)) | same norm up to a constant (5 fields × 256 cells vs 3 × 64) |

   Step 1, production stop rule:

   | arm | stop | passes | ‖G‖/‖G0‖ per pass | inner its | ‖u^P − u*‖ | ‖u^k − u*‖ after passes 1/2/3 |
   |---|---|---|---|---|---|---|
   | 1D step | 1e-6 | 3 | 2.3e-3, 3.9e-6, 3.1e-8 | 9, 15, 18 | 1.31e-4 | 5.1e-8, 3.5e-11, 1.5e-13 |
   | pilot | 1e-6 | 3 | 2.3e-3, 3.5e-6, 2.3e-8 | 9, 17, 18 | 1.30e-4 | 5.0e-8, 3.3e-11, 1.4e-13 |
   | pilot, predictor scaled as 1D | 1e-6 | 3 | 2.3e-3, 3.6e-6, 3.0e-8 | 9, 17, 17 | 1.30e-4 | 5.0e-8, 3.3e-11, 1.2e-13 |
   | pilot, FD chord as 1D | 1e-6 | 3 | 2.3e-3, 3.6e-6, 3.0e-8 | 9, 17, 18 | 1.30e-4 | 5.0e-8, 3.3e-11, 1.2e-13 |
   | pilot from the 1D u^P | 1e-6 | 3 | 2.3e-3, 3.9e-6, 2.9e-8 | 9, 16, 19 | 1.31e-4 | 5.1e-8, 3.5e-11, 1.4e-13 |
   | 1D from the pilot u^P | 1e-6 | 3 | 2.3e-3, 3.7e-6, 3.3e-8 | 9, 17, 18 | 1.30e-4 | 5.0e-8, 3.3e-11, 1.4e-13 |

   Answers: pilot vs 1D 1.2–1.3e-9 of the step change in every arm (E9: 1.2e-9).

   5-step marches (production stop rule): pilot, pilot predictor-scaled, pilot FD chord and 1D: **3 passes, 1e-6 clause, on all 5 steps each**.

   Tight solve (test-only rule: stop only at 1e-8·G0, floor clause off, cap 15): stalls at ‖G‖/‖G0‖ ≈ 2–3e-8 from pass 3 on and runs to the 15-pass cap (the FD-slope round-off floor of Part G).
10. **Verdict.** **U10 is resolved: it was a harness bug in E9's toy script, not a property of the pilot.** The two codes agree on every ingredient and take the same 3 passes. E9's `e9_toy_g.marches()` tried to put the production stop rule back after the tight equivalence test with `S8.S0Rule = ... else __import__("e8_step").S0Rule`. But `__import__("e8_step")` is the module that had already been patched, so the "restore" put the test-only tight rule back again. E9's stored stop fields prove it: every frozen-at-u_n march step there is "cap_hit" or "tight_rel1e-8", never a production clause. Under the tight rule a converged step cannot stop until 1e-8·G0, which sits at the FD-slope floor, so it runs to the cap. This is exactly the "10 passes, ~18 its per pass" pattern. Consequence: the E9 frozen-primal march table (digest C5: "stable, 10 passes", "Glin capped at 100 every pass", "up to 10 passes") was produced under the tight test rule and must not be read as production pass counts. Incident logged; E13 code saves the original class and asserts the restore.

## D6. Toy-scale GPU (ORCD)

- One probe on 2026-10-07 (`wsl ssh orcdw`, BatchMode) returned "Permission denied (keyboard-interactive)". As the spec requires, all ORCD work stopped and there was no retry. No E13 job was submitted, so none is queued or running.
- The planned GPU question stays open: Step9 with the frozen-at-u_n residual on E9's 64³ seeded waves, run with the lane's own JAX-Fluids (synthetic states only). The laptop cannot run that JAX-Fluids version or that grid.

## Summary: does the frozen-at-u_n residual remove the at-rest blocker in 3D?

**Yes, on every laptop 3D code path tested, inside the limits the scalar model sets.** With the floored momentum norm and the user-ruling stop rule:
- On the real JAX-Fluids residual (16³, lane numerics, limiters on), the 16³ toy and the 64×2×2 toy, the sound wave at rest passes at y = 1, 2 and 3.5 (acoustic CFL up to 8.9). Every step stops on the 1e-6 clause in 2–3 passes, with 0 capped steps (except the 16³ counter-flow cell, where the inner solves hit the cap but each step still meets 1e-6). Amplitude ratios equal the linear prediction to ≤ 1.3e-5.
- On the same cells the full residual fails at step 1 from y = 2 (real JAX-Fluids, 64×2×2) and the production scheme fails everywhere from y = 2. The linearised residual fails at y = 3.5 on all three toys.

**What remains:**
1. **Accuracy (the weight lag).** The frozen answer is not the true-G answer. In units of the one-step error the distance is: 0.17–0.20 at rest y = 1; 0.003–0.006 at y ≥ 2 (16³ toy); 0.021 at counter-flow y = 1 (64×2×2 toy). On the GPU's Taylor–Green 128³ at 20× (no sound in L) it is 8× the true one-step error, because the scheme's own error there is tiny (2.4e-8). The absolute lag barely depends on y, so it dominates exactly where the scheme is accurate (small y, smooth flow). It needs a correction pass (PART_A) or an explicit ruling. On real JAX-Fluids the distance could not be measured: the true-G solve does not converge from the predictor, and the second route was blocked by the JAX import failure.
2. **Limits.** At rest y = 7 (acoustic CFL 17.8, past the relaxed weights' inner limit 15.6) the march fails by the ruling at step 8. Counter-flow y = 3.5 fails with every residual. On a driver cell (acoustic CFL 6, RK3-started history) the frozen arm failed at step 9 on the 64×2×2 toy: a sudden inner-cap stall, cause not isolated. The same cell passed 10/10 on the 16³ toy.
3. **Counter-flow ratio gap (U5)**, reproduced in every 3D path: 0.6–1.0% above the linear prediction at y = 2.

**What the pilot (step 4) should use:** resid = frozen at u_n (portable v2 wrapper) + floored momentum norm + the user-ruling stop rule. That is `code/D/d_step.py`, the `Step9` arm `resid='Gwn', mfloor=True` with `install_ruling`. Add one accuracy safeguard chosen by PART_A (recapture at the converged iterate + one pass, or true-G correction passes), because the weight lag can exceed the scheme error on smooth flow at moderate Δt. The GPU pilot on real cases still waits for the user.

## What works
- Gwn is a first-class pilot arm: the v2 wrapper is built inside the step with a fail-loud self-check, bit-identical on real JAX-Fluids (capture vs f = 0.0).
- The user-ruling stop rule is mirrored in the pilot step and unit-tested against the shared implementation (2000 histories).
- Frozen at u_n + floored norm passes every in-limit at-rest cell on three 3D paths, including the real JAX-Fluids residual with positivity limiters on (8/8 steps at y = 1, 2, 3.5).
- Ratios match the companion-matrix prediction on the toys' own Fourier symbols to 1e-5 (rest) on every path.
- U10 resolved: a stop-rule restore bug in E9's harness. The pilot and the 1D step agree stage by stage and take 3 passes each.
- D5 reduced and cross-checked (summary reproduced exactly, triangle inequality on every step, agreement with E11 §12.4): the frozen residual removes the GPU Taylor–Green stall (10/10 by 1e-6, −74% cost).

## What did not
- The full residual (any norm) at y ≥ 2 on real JAX-Fluids and on the 64×2×2 toy; the production scheme at y ≥ 2 everywhere.
- The linearised residual at y = 3.5 on all three paths.
- Any residual at counter-flow y = 3.5, at rest y = 7 (fails at step 8) and at acoustic CFL 18.
- The Taylor–Green-like vortex on real JAX-Fluids at M = 20 (acoustic CFL 16.4): every arm fails at step 1. M = 5 was queued but blocked by the JAX import failure.
- A true-G reference on real JAX-Fluids: the full-G Newton does not converge from the predictor, even at y = 1 (1.7e-6 after 15 passes). On the 64×2×2 toy at y ≥ 2 it does not converge even when started from the frozen answer: it stalls at 8e-4 – 5e-3 of G0. Its wandering iterates keep one-step errors within 0.1–0.4% of the frozen arm's.

## Rulings needed
1. **Pilot residual:** adopt frozen at u_n + floored norm (recommended), with or without PART_A's accuracy safeguard. The lag is 0.2 of the scheme error at y = 1 on the toys and 8× on Taylor–Green at 20×.
2. **E9's frozen-primal march table (digest C5)** was produced under the tight test rule, not production. Relabel or withdraw it.
3. **Laptop JAX is blocked** since the restart: "An Application Control policy has blocked this file" (jaxlib `_lapack` DLL). Every remaining PART_D item needs JAX. The user must allow jaxlib or provide another environment. I did not try to get around the policy.
4. **ORCD:** the socket refused login at my only probe. GPU confirmation on 64³ seeded waves with the lane's JAX-Fluids waits for the coordinator and user.

## Unreconciled
- **U5 (counter-flow y = 2):** measured ratio 0.6–1.0% above the linear prediction on all three 3D paths (64×2×2: 0.97189 vs 0.96183; real JAX-Fluids: 0.9718 vs 0.9615; 16³: 0.9644 vs 0.9589). The per-step ratios swing ±2% (0.93–0.99), so a mode-mixing transient is plausible but unproven. The prediction uses the toy's own symbol at amplitude 1e-4.
- **Driver cell, 64×2×2 toy:** frozen arm clean for 8 steps, then a sudden stall at step 9 (inner iterations 28 → 60 → 100, ‖G‖/‖G0‖ stuck at 2.2e-2, checkerboard share 9e-4). The same cell on the 16³ toy passed 10/10. Not explained.
- **Lag scaling:** the absolute frozen-vs-true distance is nearly y-independent (16³: 8.6e-5 at y = 1, 6.8e-5 at y = 2, relative to the step change). A naive O(Δt·∂ω/∂t) estimate predicts linear growth. A saturation explanation is offered but not checked.
- **True-G distance on real JAX-Fluids:** not measured (true-G solve did not converge; second route blocked by the JAX import failure).
