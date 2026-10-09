# Overnight log (autonomy grant, 2026-10-06 night → 2026-10-07)

Each entry gives: the time, what reported, what I decided, and what I launched, with the reason for each.

## 2026-10-06, user steps away

**Running or queued on ORCD:**
- **Stability tests (plain new scheme, earlier scheme as comparison):**
  - the five deciding runs, both schemes, 200/50 steps, with the grid-scale energy log;
  - the strong heater at 90×;
  - the seeded plane waves: the earlier scheme, plus the floored-momentum norm arm for both schemes;
  - the sound-cap measurement (Part A).
- **Cheap variant:**
  - preconditioner arms and the blast double-start check;
  - lever 1 (τ_in), lever 3 (frozen-weight and single-precision products);
  - then the rerun of all tests with the winning combination (prepared, waits for the levers).
- **On the laptop:** the sound-in-L fix study, Part E (option a: linearise about the local velocity; option b: re-derive the weights).

**Launched now (E11):**
- **Track S:** order on a smooth real problem.
  - Taylor–Green 128³ with κ₀/100: RK3, the new scheme with the FD slope, and with the exact slope.
  - The weak heater with linear-weight reconstruction, if it can be registered in memory.
  - Reason: RK3 itself is order ≈ 2 on the weak heater, so a real-code 4th-order demonstration is still missing.
- **Track D:** the largest Δt on heat-dominated cases.
  - Weak heater 128³ at M = 60–400, strong heater 128³ at M = 200–2000, hot conduction bump at M = 200–3000.
  - Reason: the heat axis is stable to z_L = −227, and the solver cap is far away on these cases.

## Sound-in-L fix study (Part E, laptop) reported

**Option (a), linearise about the local velocity.**
- Removes the opposite-sign instability at any |z_N|.
- But the factor solve is no longer a closed scalar elimination for variable coefficients: block FGMRES is needed, costing 2.5–60× today's factor, and it fails at Mach 0.9 for θ·CFL ≥ 20.
- The dissipation limit worsens with Mach: 8.3/(1 + Ma).

**Option (b), re-derive the weights.**
- The full target (whole Doppler line): no admissible set found. The obstruction is a pole on the Doppler line; option B has one at y = 5.37, Ma = 0.656.
- The relaxed target (|z_N| ≤ 2, the convective cap): met by a degree-4 set with the same γ, E, P, R.
  - max ρ = 1 − 1e-14 in the box; min Re μ = 0.29 (option B: 0.105);
  - dissipation limit at acoustic CFL 15.6 (option B: 8.3);
  - residual orders [4,3,2,1], i.e. 4th order with no spare; local error 1–2× option B.
- 1D check: the Mach-0.3 counter-propagating wave decays at 0.9991 (y = 1) and 0.971 (y = 2), against option B's growth of 1.0011 and 1.035.

**Remaining blocker (both options).** At rest, the FD product through WENO5-Z and the momentum-norm scaling make the WENO5-Z marches fail beyond y ≈ 1.

**Decision.** The relaxed option-2 weights are the sound-in-L candidate. The GPU pilot is NOT launched: the user's sequence puts sound in L last.

**Launched, laptop only (Part F):** attack the at-rest blocker in 1D with four variants:
- the floored norm;
- a frozen-WENO-weight product in A;
- a larger FD step;
- A from the linear upwind5 Jacobian.

Also prepare the GPU pilot code, without submitting it. Reason: this is the only remaining obstacle once the user reaches the sound-in-L step.

## Track S submitted (chain 25097017)

JAX-Fluids' upwind5.py is an empty file. For S2 the agent instead registers, in memory only, WENO5Base with the weights fixed at the optimal values (1/10, 6/10, 3/10). That is the classical 5th-order upwind scheme, and the job checks that the parsed setup and the live solver both report it.

**Decision:** accepted. It is exactly the linear-weight reconstruction the test needs, and no solver file is edited.

Track D was also submitted, and is waiting on the quota.

## Strong heater 128³ at 90× reported (plain new scheme)

**Settings at 90×:** max|z_N| ≈ 0.084, max|z_L| ≈ 99.

**Tight stop (S0):** 50/50 steps converged, 3 passes each, late error ratio 1.010, error at step 50 = 7.3e-8.
- Cost 252 t_f per step against RK3's 270 (0.94×).
- Breakdown: chord products 204, preconditioner CG 68, residuals 11.
- Inner iterations: mean 22.7, max 97.

**Loose stop (2e-2):** 28 t_f per step (0.10× RK3), but 87× the error (6.3e-6).

**Error-estimate stop (S2):** every step capped at 10 passes. Its threshold max(0.1·e_est, floor) sits below the residual floor (≈ 2e-8 relative), so it can never stop.
- This is a stop-rule DEFECT.
- **Fix proposed for the user:** the floor term should be 10 × floor, as in S0.
- Not changed overnight, because it would change a rule.

**Decision.** The inner iterations are high although the wave part is tiny. The suspected cause is that the preconditioner misses the κ′ part of the heat Jacobian at z_L ≈ 99. I launched **lever 6** in the reuse study: preconditioner factors with the exact heat L, solved approximately (three arms), on the strong heater at 90× and the weak heater at 20× and 40×.

## At-rest blocker study (Part F, laptop) reported

**None of the four chord or norm variants fixes the WENO5-Z marches.** They pass 0–3 of 12 cells. The blocker sits in the residual G: WENO5-Z with ε = 1e-30 is not smooth around flat states, so the chord stalls at 3–4% of G0.

**What works:** freezing the WENO weights INSIDE G.
- Frozen at u_n, with the floored norm: 8 of the 9 cells inside the scalar limits pass.
- The GPU form, linearised about u^P with the lever-3a frozen-weight JVP: 6 of 9 pass.
- But this changes the converged answer by 2–15% of the scheme's own error.

**Moving-gas limit:** in a Mach-0.3 flow, the preconditioned chord operator becomes indefinite from acoustic CFL ≈ 5. The at-rest acoustic operator does not commute with the moving-gas Jacobian. At rest the limit is at least 8.9. Going further needs the velocity in L.

**Pilot code:** written and toy-tested, NOT submitted (sequence).

**Production defect found again:** the "10 × floor" clause accepted iterates with |G|/|G0| up to 7.4. Proposed for the user's ruling; not changed.

**Rule slip by the agent:** it deleted its own smoke output, results/partF/run_frozen.json, which a later run regenerated. It is declared in its report and in the INCIDENT_LOG. The agent has been told: no deletions.

**My concerns, sent back as Part G (laptop):**
- (1) The linearised-about-u^P residual makes the answer depend on the predictor again. That is the defect the new scheme removed. Measure the spread across three predictors, divided by the one-step error.
- (2) Both frozen forms may lower the order (J_fz omits the dω terms; the frozen spatial operator drifts by O(Δt·∂ω/∂t)). Run a 1D order test on smooth finite-amplitude problems.
- (3) Prototype the frozen-at-u_n primal flux as a wrapper for the GPU, unsubmitted.

## Sound-cap measurement and seeded waves (Part A, O arm, floored arm) reported

**Solver cap.** The new scheme's solver caps near M ≈ 0.85–1.4 on every sound wave, whatever the wavelength.
- At h_RK3 the fastest mode in the operator is the background's diagonal 2-cell sound mode, at |Im| ≈ 1.82–1.90 per h_RK3.
- Consistency: 2√2 / 1.9 ≈ 1.5, which matches the cap. The seeded wavelength does not set the cap; the grid's fastest sound mode does.

**Taylor–Green 64³:** fine to M = 6 (10 steps, no caps; error 6.1e-8 at M = 6).

**Earlier scheme vs new scheme, 16-cell wave.**
- The earlier scheme grows as its scalar model predicts (1.0005 per step at y = 0.5, against ρ = 1.0006) and goes non-finite.
- The new scheme tracks its scalar ρ to 3–4 digits up to y = 1.5 (y = 2 with the floored norm), BUT most of those steps hit the cap. So those ratios belong to unconverged iterates.

**4-cell wave.** The two schemes agree within 1% up to y = 1. At y = 2 BOTH grow by about 1.4 per step, against the new scheme's prediction of 0.847. This is a CONTRADICTION; no verdict until it is reconciled.

**Floored norm:** caps essentially unchanged. It is not the driver.

**Launched (Part A2, diagnostic only, production unchanged):**
- the new-scheme wave cells with a 50 pass / 300 inner cap, FGMRES(30), reporting converged-step ratios;
- the 4-cell prediction recomputed from the actual complex eigenvalue of the seeded mode;
- the growth projected onto the seeded mode vs the rest;
- a check that the cap sits at M ≈ 1.5.

Reason: this decides whether the new scheme's wave room is real, which is step 1 of the user's sequence.

**Housekeeping.** Four agents (deciding runs, reuse study, Track S, Track D) had stopped because their waiters ended. All were resumed to check ORCD directly.

## 23:24 EDT — queue status
- **The GPU quota is the bottleneck** (per-user GPU limit). Running: the deciding runs and the preconditioner/double-start arms of the reuse study.
- **Queued:** levers 1, 3 and 6, Track D, Track S, and soon Part A2.
- **No failures.** The old waiters had stopped while their jobs were still queued.
- **Decision:** no reprioritisation. Order of importance follows the user's sequence: deciding runs and A2 (stability), then the levers and rerun (cheap variant), then Tracks S and D (extras).

## 23:30 EDT — deciding runs, interim (Taylor–Green 128³, M = 20, new scheme, 171 of 200 steps)

**Accuracy and stability, so far.**
- Error 1.8e-4 at step 171, growing about linearly. Late error ratios 0.99–1.02.
- E₄ (grid-scale energy) tracks RK3's own E₄, which rises 40×, within 5–25%. There is no runaway; min ρ stays within 0.993–1.006.

**Cost.** Every step has at least one pass whose inner solve hits the 100-iteration cap. Each step costs 750–1000 t_f, against RK3's 60: 12–17× more expensive.

**Open question: why is the inner solve so hard?** Here M·max|z_N| ≈ 1.0, and the measured max|Im| would give y ≈ 0.8, below the 2√2 limit. That measured max|Im| came from an Arnoldi started along f, and that start vector may miss the grid's 2-cell sound modes.

**Asked.**
- The deciding-runs agent: per step, the final ‖G‖/‖G0‖, which stop clause fired, and how many passes hit the cap. This separates steps that truly converged from steps accepted only through the 10·floor clause.
- The sound-cap agent (A2.5): an Arnoldi from random and checkerboard start vectors, plus a directly computed acoustic CFL, on Taylor–Green 128³ and both blasts. Purpose: find out whether the deciding runs sit beyond the solver cap.

**Expected finish.** All deciding-run entries should be done around 10:00–14:00 EDT on 2026-10-07.

**Reuse study.** The preconditioner arms and the blast double-start check started at 23:17. The levers are waiting for the GPU quota.

## 23:45 EDT — deciding runs: Taylor–Green 128³ at M = 20, new scheme, is UNDER-SOLVED

**What the step files show** (steps 1–173):
- The 1e-6 clause stopped 1 step. The 10·floor clause stopped 172, at ‖G‖/‖G0‖ ≈ 5e-3 (up to 2.5e-2).
- 415 of the 584 passes hit 100 inner iterations.
- So its 1.8e-4 error belongs to an under-solved march, not to the scheme. The cell is excluded from the stability verdict.

**Hypothesis.** The FD Jacobian product through WENO5-Z is not linear in the direction v. In nearly flat regions, the WENO-Z weights switch with the perturbation. FGMRES then sees a nonlinear "operator" and stalls.

This is consistent with:
- Part F (the at-rest stall at 3–4% of G0);
- the failed FD gate on Taylor–Green (1.8e-5);
- the 0.50 FD-vs-AD mismatch.

It is NOT explained by sound: the measured max|z_N| is 1.03, and A2.5 will check that independently.

**Launched: lever 3T** in the reuse study.
- A linearity test of the FD product against the frozen-weight JVP.
- 10 steps at M = 20 with the production chord vs the frozen-weight chord. That changes A only, not G, so the converged answer is unchanged.
- Blast 64³ at M = 5 if it works.

**Decision.** The deciding-run job continues unchanged. Its earlier-scheme entries are valid, and stopping it would lose partial data.

**Plan.** If 3T fixes convergence, the new-scheme deciding cells are rerun with the frozen-weight chord. If not, the new scheme's step-1 claim (wave room) is limited by the solver on Taylor–Green at M ≥ 20.

**Note for the user.** This is the third occurrence of the "10·floor accepts unconverged steps" defect (strong heater S2 aside). Under the second-occurrence rule, this needs a machine check: a hard flag in the report tables whenever the final ‖G‖/‖G0‖ > 1e-4. The deciding-runs agent has added the clause columns. The user rules on the stop-rule fix itself.

## Lever 3T submitted (job 25106436, waiting for the GPU quota)

**Linearity test.** Additivity is the informative check. Homogeneity is trivially exact for the FD product, because ε scales as 1/‖v‖. Four operators are tested: the FD J, the frozen-weight J, and the chord A built from each.

**Lockstep march.** Taylor–Green 128³ at M = 20, 10 steps. The production arm marches, and both chord types start each step from its history.

**Blast 64³ at M = 5** runs only if the frozen-weight chord converges through the 1e-6 clause on at least 8 of the 10 steps.

Also recorded: t_jvp/t_f.

## Part G (laptop) reported

**Predictor dependence.** The spread across three predictors, divided by the one-step error:
- frozen at u_n: 2e-8 to 1e-6, i.e. predictor-free;
- linearised about u^P: 0.4–17%, so it leaks.

**Order.** From M = 2 up, both frozen forms are 4th order and match the full residual to within 3%.
- Caveat: on the entropy spot at M = 1, frozen at u_n has 3× the full residual's error, a weight-lag term O(Δt·∂ω/∂t). The M = 1→2 slope drops to 2.4, against 4.0 for the full residual.
- So it is an asymptotic order loss that dominates at small Δt. This is FOR THE USER'S RULING.

**Tight stop.** 1e-11 was unreachable: every form stalls at 1e-8 to 2e-7, the FD-slope round-off floor. The rerun used 1e-8.

**Prototype.** The frozen-at-u_n primal flux wrapper (resid='Gwn') is built, laptop-checked and unsubmitted.

**Stop-rule defect, located with a proposed fix:**
- Location: e8_step.py:43–45 (the floor includes |G0|), 51–52 (accepts 10·floor) and 66–67 (only labels the step).
- Proposed fix: take the floor over the passes only; accept on the floor only if floor ≤ 1e-3|G0|; otherwise fail the step.
- For the user's ruling.

**Launched: Part H (GPU, diagnostic only).**
- A self-check of the frozen primal on the Taylor–Green 128³ state.
- Taylor–Green 128³ at M = 20, 10 steps: production G vs frozen-at-u_n G, with the production norm (one change at a time). Blast 64³ at M = 5 if it converges.
- Reason: the deciding-run under-solve looks like the Part F blocker in G; lever 3T fixes A only. Together, 3T and H separate "A is the problem" from "G is the problem".

## Part H submitted (job 25112506)

**Laptop toy.** It reproduces the Taylor–Green symptom.
- Production G: the 10·floor clause fires, and a tight solve is unreachable (stalls at 2.6e-4).
- Frozen-at-u_n G: meets the 1e-6 clause in 3 passes.

**Order consequence (agent's derivation).** The weight lag is O(Δt·∂ω/∂t), which gives a GLOBAL O(Δt) term. As Δt → 0 on a fixed grid, frozen-at-u_n degrades to first order. It is 4th order only while the truncation error dominates.

Remedies, for the user's ruling:
- freeze at u^P (lag O(Δt³), weak predictor dependence);
- re-capture the weights at the converged iterate plus one extra chord pass (lag O(Δt × tolerance)).

**Deploy incident (logged).** e9_h.py had CRLF line endings; the deploy guard caught it, and it was converted. Other laptop-edited E9 files also carry CRLF and need converting before any deploy.

**Queue: 7 jobs pending.**
- Decision: raise the nice value of the extras so the diagnostics run first. Order:
  1. deciding runs, A2, 3T and H;
  2. levers 1, 3 and 6 (nice 100);
  3. Tracks S and D (nice 500).
- Reason: 3T, H and A2 are short, and they decide both the stability verdict and which chord or residual the cheap-variant rerun should use.

## Queue reorder
- **Nice had no effect.** Priorities stay tied, and Slurm then runs jobs in submit order, which would put the diagnostics last. `scontrol top` is denied.
- **Done instead:** a user hold on levers 3 and 6 and on the Track S and Track D chains. It is reversible: nothing is cancelled or edited.
- **Release:** automatic once lever 3T, Part H (and A2, if 25106388 is A2) are running, or after 4 hours at the latest.
- **Status:** the A+B job is complete (its tables are pending from the reuse agent). Lever 1 is running.
- **Hold/release blocked.** The permission system denied scontrol hold, and even scontrol show job. Not attempted another way; surfaced to the user.
- **Queue runs in submit order:** lev3 → Track D → Track S → lev6 → e9aD (identity unconfirmed; possibly A2) → 3T → H. So the diagnostics will run later than planned.
- **Nice values** (100 on lev3 and lev6, 500 on Track S and Track D) stay set; they are harmless.

## Reuse study A+B reported (job 25095054)

**A. Preconditioner tolerance: keep τ_CG = 1e-3.**
- Only 1e-3, 1e-2 and "3 CG iterations" pass the answer check on all three cells. 1e-3 is the cheapest on the heaters by 1.5–4.6×.
- Reason: a cheaper factor solve saves 0.3–0.5 t_f per vector, but it multiplies the vector count by 1.6–54×.
- The 1- and 2-iteration arms hit the cap and give wrong answers.

Consistency checks:
- The weak heater at 20× costs 62.9 t_f, against the earlier reuse matrix's 61.0. Strong heater: 30.2.
- CG iterations: 8.3 per factor × 5 factors × 18.6 vectors ≈ 772, against the 775 reported.

**B. Blast double-start: answer PINNED.**
- With three predictors, the S0 answers agree to 2.2e-4 of the one-step error, and to 2.5e-7 at the 1e-9 stop.
- The earlier 1.30 mismatch was specific to the warm start. The blast goes into the rerun at S0.

**Next.** The rerun (step C) waits for levers 1, 3 (and 6, as a candidate) and 3T.

## Lever 1 (τ_in) reported (job 25095343)

**Weak heater at 20× (items 1+2+3+5):**

| τ_in | t_f per step | answer ratio | check |
|---|---|---|---|
| 1e-3 | 60.5 | reference | – |
| 3e-3 | 59.3 | – | pass |
| 1e-2 | 57.5 | – | pass |
| 3e-2 | 52.1 | 1.3e-4 | pass |

At 3e-2 the cost falls 14%: fewer vectors per pass, but more passes (4.6 → 6.8).

**Taylor–Green 64³ at M = 2 (item 1):**

| τ_in | t_f per step | answer ratio | check |
|---|---|---|---|
| 1e-3 | 73.9 | reference | – |
| 3e-3 | 63.8 | 0.006 | pass (−14%) |
| 1e-2 | 49.3 | 0.103 | FAIL |
| 3e-2 | 58.9 | 0.082 | pass |

Near the edge the check is noisy, because the one-step error is only 2.3e-10.

**Consistency check.** The heater's 1e-3 arm costs 60.5 t_f, against Block A's 62.9 for the same configuration: 4% run-to-run noise.

**Provisional choices:** τ_in = 3e-2 on the heaters, 3e-3 on Taylor–Green and the blast (the safe pass, not the marginal 3e-2). To be confirmed in combination in the rerun.

## Part G addendum: entropy spot at M = 8 (convective CFL 1), laptop
- **Full WENO5-Z residual:** stalls at |G|/|G0| = 4.8e-3, then goes non-finite at step 2, even with tight solves.
- **Both frozen forms:** finish, with error 1.54e-3, against 1.05e-4 at M = 4.
  - Consistency: the ratio is 14.7, so the slope is 3.9, still 4th order.
- **Full residual, M = 1→4:** slopes 3.98 and 3.97; one-step slopes 5.1–5.2.
- **Reading:** a further case of the non-smooth-residual blocker, now on a smooth problem with tight solves. It supports the hypothesis Part H tests on Taylor–Green.

## Lever 3 failed, fixed, resubmitted (job 25113617)
- **Cause.** The float32 product traced, under x64-off, a JAX-Fluids residual that had been built with x64. Its int64 index tables broke the gather. The crash happened during setup, so the frozen-weight arm never ran either.
- **Fix.** The float32 arm is optional and is skipped with its reason recorded. The frozen-weight arm runs independently.
- **Effect on other jobs.** 3T and lever 6 had not started, so they pick up the fix.
- **Decision.** Accepted. A genuine float32 product (its own single-precision process) is deferred. Asked for an INCIDENT_LOG entry, plus a standing rule to isolate the arms.

## Deciding runs reported (job 25091778, all 10 entries): NO clean stability verdict

Each cell compares the new scheme (N) with the earlier scheme (O). Almost no step met the 1e-6 clause.

| cell | N, finite steps | O, finite steps | what limits the solve |
|---|---|---|---|
| Taylor–Green 128³, M = 20 | 200/200 | 2 | inner FGMRES at its cap |
| Taylor–Green 128³, M = 30 | 42 | 45 | inner FGMRES at its cap |
| Taylor–Green 64³, M = 10 | 112 | 30 | inner FGMRES at its cap |
| blast 64³, M = 5 | 29 | 28 | outer chord stalls |
| blast 128³, M = 10 | 50/50 | 20 | outer chord stalls |

**Taylor–Green 128³, M = 20.**
- N: E₄ growth 1.0172 vs RK3's 1.0168. Late error ratio 1.007, error at step 200 = 2.2e-4.
- O: blew up at step 3, with E₄(p) growing ×118 per step. Its step 1 met the 1e-6 clause.
  - Consistent with O's advection window: M·max|Im z| ≈ 20 × 0.04 = 0.8 ≫ 0.17. This is the cleanest piece of evidence for O's instability. It comes with a caveat: only 2 steps, one of them capped.

**Taylor–Green 128³, M = 30.** Both blow up, with every step under-solved. The 10·floor clause accepted ‖G‖/‖G0‖ up to 3.0 (N) and 9.5 (O).

**Taylor–Green 64³, M = 10.** N converges early and tracks RK3's E₄. Growth starts once the solve stops converging, so the failure follows the solver.

**Blast 64³, M = 5.** The inner solve converges in 5–9 iterations, but the outer chord stalls: at step 1, N reached 3e-2 vs O's 8e-6. Both end through negative ρ and T (the positivity limit), with no grid-scale growth.

**Blast 128³, M = 10.** N stays finite with a flat error (late ratio 0.993), but 39 of its 50 steps end at the pass cap. O blows up at step 21.

**Cost.** N costs 209–889 t_f per step against RK3's 15–90. Neither scheme is cheaper than RK3 on any cell.

**Consistency checks.**
- M·max|z_N| by the gate extremes is 1.03 (Taylor–Green 128³, M = 20), 1.55 (M = 30) and 1.07–1.78 (Taylor–Green 64³, M = 10), as reported.
- The interim N numbers match the final ones.
- The RK3 E₄ is identical across the N and O entries of each cell.

**Reading.** Step 1 of the user's sequence cannot be closed with the current solver on convective/acoustic cases. There are TWO separate solver blockers:
1. Taylor–Green: non-smooth WENO-Z in the FD products / G. The pending tests 3T (A only) and H (frozen-at-u_n G) address it.
2. Blast: the chord frozen at u_n is too far from the iterate's Jacobian; the implicit slope makes A more nonlinear.

**Launched: D2 (diagnostic)**, blast 64³ at M = 5, 10 steps, comparing:
- the production chord frozen at u_n;
- A refreshed at every pass (inexact Newton);
- A refreshed once, after pass 2.

Blast 128³ at M = 10 follows if a refresh arm converges.

## D2 submitted (job 25118675)

**Step-1 contraction on blast 64³ at M = 5** (from the existing data):
- new scheme: degrades from 0.39 to 0.85 per pass;
- earlier scheme: levels off at 0.36.

**Consistency check.** The products of the per-pass ratios reproduce the final residuals: 3.0e-2 (new) and 8e-6 (earlier).

**Reading.**
- The new scheme's frozen A drifts away from the Jacobian at the iterate.
- Even the earlier scheme's constant rate of 0.36 needs about 13 passes to reach 1e-6, so a 10-pass cap is too low for the blast at M = 5 for either scheme.

**The refresh** reuses f(u^k), so it costs no extra f.

## Lever 6 reported (job 25098241): one exact-L Richardson correction per factor (6c)

Cost in t_f per step, against the production preconditioner:

| case | base | 6c | change | answer check | RK3 |
|---|---|---|---|---|---|
| strong heater, 90× | 342 | 52.7 | −85% | 0.041, pass | 270 |
| weak heater, 20× | 71.9 | 47.8 | −33% | pass | 60 |
| weak heater, 40× | 107.6 | 56.2 | −48% | pass | 120 |

- Inner iterations drop from 26 to about 2 per pass. This confirms that the missing κ′ part of the heat Jacobian was the cause.
- 6a and 6b are worse or mixed.

**Consistency checks requested.**
- Base on the strong heater at 90× is 342 here, against E8 strong90's 252 for the same configuration. Possible early-step cost; the agent checks strong90's steps 1–10.
- An identical answer ratio of 3e-5 appears in three arms; possibly a print floor.

**Added.** Taylor–Green 128³ at M = 20, base vs 6c, 5 steps, to see whether part of that cell's inner-cap problem is κ′.

**If the checks hold:** the new scheme with 6c costs 0.19× RK3 on the strong heater at 90×, and 0.47× on the weak heater at 40×. These are the first clear cost wins over RK3 at the same Δt. (The fair comparison against RK3 with split implicit heat is still step 3.)

## Lever 6 checks resolved

**Two cost measures exist, and I had been mixing them.**
- "Counted" = n_f + 0.055 n_L + 0.012 n_Lk.
- "Wall" = measured time divided by t_f.
- The E8 figures I quoted earlier (64.7 and 252) were counted means over 50 steps. Lever 6 reports wall cost.

**Weak heater at 20×.** E8's steps 1–10 cost 71.9 (wall), identical to the base here.

**Strong heater at 90×.** Same trajectory: errors agree to 4 digits. The production preconditioner's inner-iteration count scatters ±20–40% between runs (step-1 last pass: 47 vs 69). The cause is likely round-off in the FD products and GPU summation order, acting on a poorly preconditioned FGMRES.

**Saving to quote for 6c:** −81% against E8's own steps 1–10 (wall 275 → 52.7), not −85%.

**Repeated ratio.** The three 3.2e-5 values are a rounding coincidence (3.2375e-5, 3.2401e-5, 3.2291e-5).

**Taylor–Green 128³ at M = 20, base vs 6c:** submitted as job 25119647. 6c is wired into the step-C code as the "l6c" preconditioner.

**RULE FOR THE MORNING SUMMARY.** State wall vs counted for every cost, and compare against RK3 on the same measure.

## Laptop memory pressure
- **What happened.** Claude Code stopped the D2 waiter because the laptop was critically low on memory. The ORCD job 25118675 (detached) keeps running.
- **Decision.** Do NOT restart that waiter; keep the number of local waiters low. At the next event from another agent, ask the E8 agent for a single probe of D2.
- **All agent waiters were killed by memory pressure:** the Track S, Part A2, D2 and reuse-study agents. Their ORCD jobs are detached and keep running.
- **Replaced by ONE coordinator watcher:** one ssh call every 30 min. It exits when any job leaves the queue, on the first ssh failure (no retry), or after 12 h. On each exit, the agent that owns the job is resumed to fetch it.

## Part A2 notes (from existing Part A data)
- **4-cell wave, y = 2, production caps:** 0 of 20 steps converged; 15 had final |G|/|G0| = 0.07–1.6. So the "1.44 growth" is the ratio of unconverged iterates. Contradiction RESOLVED: it is not the scheme's map.
- **Seeded-mode eigenvalue:** z₁ = −0.156 + 1.265i per h_RK3, i.e. a large real part. At M = 1.581, z ≈ −0.25 + 2.00i.
- **Cap check:**
  - The cap tracks Δt, not the wavelength.
  - Onset (> 50 inner iterations on at least half the steps) at M ≈ 1.42 / 1.42 / 2.77 for the 16 / 8 / 4-cell waves.
  - The inner operator's real part crosses zero at M ≈ 1.5 if the mode is taken as purely imaginary, and at M ≈ 2.1–2.3 with its real part included.
  - So GMRES slows before indefiniteness. Read the onset to ±20% (Ritz residuals 24–28%).
- **Track S:** the linear-weight reconstruction is supplied as a subclass of WENO5Base with fixed weights, registered in memory; upwind5.py is empty. Accepted earlier.
- The Track D agent stalled (stream watchdog) after its waiters were killed. Its ORCD chain 25096776 is detached and unaffected. It will be resumed when the watcher reports.

## ORCD access halted
- **What happened.** The coordinator watcher's first ssh probe failed with empty output, exit 1. The cause is unknown: a stale socket, a timeout, or WSL under memory pressure.
- **Decision.** Per the binding rule (probe once, never retry logins), I made NO further ORCD access. All jobs are detached and keep running; nothing on ORCD is affected.
- **On the user's return:**
  - if the socket is stale, run `ssh -O exit orcdw; ssh orcdw`;
  - then resume each owner agent to fetch: D2 (E8 agent), A2 (Part A agent), 3T / lev3r / l6tg plus step C (reuse agent), H (E9 agent), Track S, and Track D.

## 2026-10-07 — ORCD back (user). D2 reported (job 25118675): blast 64³, M = 5, 10 steps

| arm | steps stopped by 1e-6 / 10·floor / cap | counted t_f per step (RK3 = 15) |
|---|---|---|
| (a) A frozen at u_n | 0 / 2 / 8 | 205 |
| (b) A refreshed every pass | 3 / 6 / 1 | 174 |
| (c) A refreshed once | 1 / 5 / 4 | 202 |

**Consistency check.** Arm (a)'s step-1 contraction reproduces the deciding run to 3 digits.

**Reading.**
- Refreshing gives contraction of about 0.1 on early passes, which confirms that the frozen-A drift causes the slow rate.
- But once |G|/|G0| is about 1e-4 to 2e-3, the residual jumps or stalls. This is a non-smooth-f floor (WENO/limiter switching).
- So BOTH blockers (Taylor–Green and blast) now point at the same root: f is non-smooth. That raises the importance of Part H (the frozen-weight G).

**Under-solving** adds about 40–70% to the one-step error, which is 2.5e-4 to 7e-4 against RK3 at h_RK3 from the same u_n.

**The 128³ follow-on was not triggered.** Report: E8/report/E8_D2.md.

## Track S reported (job 25097017, all 20 entries)

**Taylor–Green 128³, κ₀/100** (h_RK3 = 1.02e-4; max|ΔtL| = 0.093 at M = 8, so non-stiff).
- RK3 global slopes 1.2 / 1.6 / 2.3, and the fine reference marches converge at about order 1.5.
- New scheme, global slopes 2.1 / 1.4 / 1.4. At M = 1 its error (1.9e-10) is about 2× RK3's (9.8e-11).
- The FD and exact slopes agree to 3 digits.
- So f is not smooth in time even on smooth Taylor–Green. Suspect: WENO-Z weight switching (ε ≈ 1e-30).

**Weak heater, linear weights.** Errors are about 500× larger than with WENO-Z, order about 1. The reference is inadequate (its error is only 3–5× below RK3's). The test is confounded: the positivity limiters were possibly active at fronts.

**Consistency flag.** The reference errors were estimated assuming p = 3, while the observed p is about 1.5. Asked for a re-estimate with 2^p − 1.

**Launched: Track S2b.** Taylor–Green κ₀/100 with
- (i) linear weights;
- (ii) WENO-Z with ε = 1e-6 (in memory),

each with its own reference, plus limiter counts. Second priority: the weak heater with linear weights and limiters off.

Prediction to test: RK3 goes to about 3 and the new scheme to about 4, beating RK3 at equal Δt.

## Morning results (2026-10-07)

**Part A2 (job 25106388): the new scheme's wave room is REAL on converged steps.**
- Converged-only ratios match the scalar ρ at the seeded mode's complex z to 0.1–0.5%.
- 16-cell wave at y = 2 (M = 5.66, acoustic CFL 5.1): 0.9787 vs ρ = 0.9787, all 20 steps finite with the diagnostic caps. The earlier scheme is non-finite there.
- The 4-cell "1.44" was solver pollution: stalled steps inject non-seeded x-modes. Converged steps decay at 0.806 vs ρ = 0.805.
- A2.5:
  - no Taylor–Green or blast deciding cell is beyond 2√2;
  - Taylor–Green h_RK3 has acoustic CFL 0.017, so its stall is not acoustic;
  - blast 64³ at M = 10 is at 87% of 2√2.
- Caveat: only 1–17 converged steps per cell. Most failures are stalls (10·floor), not pass exhaustion.

**Track D (job 25096776).**
- Weak heater: the largest M converged by the 1e-6 clause is 60, at 1.51× RK3 wall.
- 100–400×: unconverged, inner cap.
- Strong heater 200–2000×: all unconverged, inner cap.
- Bump at 500×+: the first chord pass sends p and T negative, then non-finite.
- **Launched: D-6c.** The heaters at large M with the 6c preconditioner, plus a weak heater 60× control.

**Part H failed** (wrapper used a laptop-only JAX-Fluids method). v2 is fixed; told to redeploy and resubmit. Incident logged by the agent.

**D2:** logged above.

**Track S:** logged above. S2b requested; confirming it was submitted.
- **Part H resubmitted** as job 25166741 (v2 wrapper, fail-fast self-check, new entry IDs H2). Pending.

## Reuse study, 11:30 EDT

**Taylor–Green 128³ at M = 20: base vs 6c** (job 25119647), 5 steps.

| | steps meeting the 1e-6 clause | inner-cap hits | passes per step | t_f per step |
|---|---|---|---|---|
| base | 1 of 5 | 9 | 4.8 | 1190 |
| 6c | 4 of 5 | 0 | 7.4 | 438 (−63%) |

- Consistency check: the base step-1 inner iterations [16, 55, 63, 100, 100] are identical to the deciding run.
- Reading: a large part of the Taylor–Green stall is the missing κ′ term. Still 7× RK3's cost (60).

**Lever 3 and 3T failed again.** The failed float32 trace had poisoned the production residual object.
- Second-occurrence fix, with a machine check: the float32 product is not built; any future one must use its own instance (asserted).
- Resubmitted: 3a as 25166674, 3T as 25166676.

**Step C confirmation (job 25166673).** Configuration: per-case reuse + 6c + lever 1's τ_in, against production on the weak heater at 20× and Taylor–Green 64³ at M = 2. The full rerun is held for review.

**Launched: deciding runs v2** (E8 agent), both schemes.
- Taylor–Green cells with 6c.
- Blast cells with chord refresh at every pass.
- Verdict rule: a cell counts only if at least 90% of its steps meet the 1e-6 clause.
- **Track D-6c submitted** (job 25166991). Weak heater: M = 60 (control), 100, 200, 400. Strong heater: M = 200, 500, 1000. A 2-step smoke run comes first.
- **Wiring check at fetch.** E10's install sets e10_reuse.MHeat; the agent also assigned e8_step.MHeat. At fetch, confirm 6c was really used: the recording subclass logs the instances, and the inner iterations per pass should be about 2–3 (as in lever 6). If the inner iterations look like production, the wiring failed.
- **Deciding runs v2 submitted** (job 25167230, e8_dv2), both schemes. Taylor–Green with 6c; blast with chord refresh (the earlier scheme from pass 2). 90% rule applied. Expected to take 10+ h.
- 2026-10-07 13:10 EDT: fetched pending ORCD results. 3a/3T/confirm/Part H/S2b are complete (the S2b weak-heater group failed: f non-finite with limiters off); D-6c and deciding runs v2 are still running. Facts in report/PENDING_RESULTS.md.

- 2026-10-07 — USER RULING: the heat preconditioner must include kappa-prime (one exact-L correction per factor, "6c") for the new scheme. Based on lever 6 (heaters), Taylor-Green 128^3 20x, Track D-6c.

- 2026-10-07 ~16:15 EDT — USER RULING (stop rule, relayed to the E12 coordinator): the S0 floor is taken over the
  passes only (never ‖G0‖); a step is accepted on the floor only if floor ≤ 1e-3‖G0‖; otherwise the step FAILS and the
  march ends there (failed step number and reason recorded). The 1e-6 clause and the caps (10 passes, 100 inner
  iterations) are unchanged. Applied to every E12 march of the new scheme.
[2026-10-07T18:11:50] [PART_A] spot02 R1 order: M=0.25/0.5/1/2 global 1.66e-4/3.32e-4/6.60e-4/1.32e-3 (slopes 1.00/0.99/1.00: FIRST ORDER), one-step 1.24e-6/6.20e-6/3.96e-5/1.57e-4. Stopped M=4,8 (TIGHT tau_in 1e-9 unreachable -> 300-it cap every pass, ~25 min per M); later order runs limited to M<=2; pred uses declared tau_in 1e-7.
