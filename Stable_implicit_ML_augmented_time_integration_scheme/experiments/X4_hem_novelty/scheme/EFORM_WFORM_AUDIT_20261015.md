# E-form vs W-form audit of the production 3-D step (2026-10-15)

Trigger: Sanaa's finding, about 18:30. Her claim: the E-form residual E(x)u − ΔtEW₁N − … preconditioned by E⁻¹ has a condition number of about |x|^d. At |x| ≈ 2400 with the degree-5 E: cond 4·10¹³, GMRES reports a preconditioned residual of 10⁻²¹ while the true residual is 150, and the partial fractions of 1/E lose 11 digits. In W-form (every W = EW/E applied by partial fractions) the condition number is about 30 and the solve converges in 58 iterations.
Question: is the production step E-form, and is the true W-form residual after a "converged" strong-heater solve at 2600× far above what the stop rule believes?

## 1. What the production code does (file:line)

Weights: locked set pe_pfloor, swapped into `e8_weights` by `o1_gpu.install_set` (E27 `code/o1_gpu.py:285-313`). It is applied "in the production E-multiplied form (Horner polynomials in X)" (`o1_gpu.py:8-10`).

**Residual: E-form.** The residual is Gc = F − Lhs:
- F = P(X)uₙ + Δt EWₙ(X)Nₙ + Δt EWₙ₋₁(X)Nₙ₋₁
- Lhs = E(X)u − Δt EW₁(X)N(u) − Δt² EW_d(X)Ṅ(u)

Both are evaluated by Horner and "never divided by E" (E8 `code/e8_formulas.py:1-3, 16-35`). Where it is evaluated:
- `e8_step.py:218-226` (`Step8.Geval`).
- With +e36, `e31_run_x3.py:1385-1391` (`E36Step.Geval`, slope by the exact tangent).
- Routed through `StepR.geval_cat` (E10 `code/e10_reuse.py:334-340`).

Item 2 is off in E31, so the TRUE E-form G is recomputed after every pass (`e10_reuse.py:479-482`). The norm is the production `Norm`: per-field max scaling, sqrt(5·N_cell) (`e8_scheme.py:77-90`).

**Stop rule.** It is `E1GuardRule` (`e15_gpu.py:269-344` and `e25_guard.py:188-260`), which `StepR` calls at every true residual (`e10_reuse.py:503/511`). It has three parts:
- **E1 test, in solution space.** ŝ = ρ/(1−ρ)·|d_k| ≤ 0.1·e_est (`e15_gpu.py:290-296, 325`). Here d_k is the norm of the GCRO correction (`e15_gpu.py:504-509`), and ρ = |d_k|/|d_{k−1}|.
- **Guard, in E-form.** |G_E| ≤ c·|G_E,0|, with c = 1e-3 on the heaters (`e25_guard.py:188-200`).
- **Fail-safe, in E-form.** |G_E| ≤ 1e-6·|G_E,0| or 10× floor; FAIL if the floor is above 1e-3·G0.

**Chord: E-form.** A v = E v − Δt EW₁(J − L)v − Δt² EW_d(J − L)Jv, by Horner (`e8_formulas.py:43-48`, `e10_reuse.py:318-332`).

**Krylov: right-preconditioned.** GCRO(10) computes z = M V_j, then w = A z (`e10_reuse.py:136-138`). The inner stop is on the UNPRECONDITIONED E-form residual: |r| ≤ τ_in|b|, with τ_in = 3e-2 on H (`e10_reuse.py:118, 168`). Consequence: Sanaa's specific artifact (a left-preconditioned residual of 10⁻²¹ while the true one is 150) cannot occur here. Neither the Krylov stop nor the outer stop ever reads an E⁻¹-preconditioned residual.

**Preconditioner: approximate E(X)⁻¹ applied to the E-form system.** Built by `o1_gpu.make_mheat_r2` (`o1_gpu.py:199-282`) as a PRODUCT over the factors of E = ∏(1 − x/p_j):
- **Real pole r = 4.157:** one CG solve of (I − X/r).
- **Each complex pair:** ONE complex COCG solve, using [(I − X/p)(I − X/p*)]⁻¹v = 2 Re[A (I − X/p)⁻¹ v], with A = 1/(1 − p/p*) (`o1_gpu.py:271-274`).
- Each factor solve is the frozen-kappa CG at τ_CG 1e-3 plus one exact-L Richardson correction ("6c", `_fac`, `o1_gpu.py:259-264`), in temperature form (`o1_gate.py:519-541`).
- The full partial fractions of 1/E, or of any W = EW/E, are NEVER formed in production.
- Pair residues: |A| = 0.511 for p = 1.113 ± 5.139i and 0.851 for p = 3.450 ± 2.505i. Per-pair cancellation: 2.7 / 3.0 digits at |x| = 2400 and 3.3 / 3.6 at 10⁴ (table 2a). This is harmless: it is a preconditioner, applied at τ_CG 1e-3.

Full-PF residues of the locked E (Sanaa's W-form route), max |c_j|: 1/E 2.08, P/E 6.02, W₁ 0.43, W₀ 1.05, W₋₁ 0.034, W_d 0.11.

## 2(a). Scalar cancellation (`code/x4_eform_scalar.py` → `eform/scalar_cancellation.json`, mpmath 50-digit reference)

Digits lost = log₁₀(max_j |c_j/(1 − x/p_j)| / |F(x)|), on the negative real axis:

| F | E | x=−10 | −100 | −1000 | −2400 | −10⁴ |
|---|---|---|---|---|---|---|
| 1/E | locked (deg 5) | 2.06 | 5.66 | 9.62 | **11.14** | 13.62 |
| P/E | locked | 4.00 | 3.28 | 2.88 | 2.85 | 2.84 |
| W₁ | locked | 0.11 | 0.23 | 0.25 | 0.25 | 0.25 |
| W₀ | locked | 1.96 | 4.20 | 5.18 | 5.50 | 6.09 |
| W₋₁ | locked | 1.45 | 3.44 | 5.44 | 6.20 | 7.44 |
| W_d | locked | 0.66 | 1.67 | 2.67 | 3.05 | 3.67 |
| 1/E | E_deg3 | 1.24 | 3.09 | 5.07 | 5.83 | 7.07 |
| P/E | E_deg3 | 2.94 | 1.15 | 1.08 | 1.07 | 1.07 |
| W₁ | E_deg3 | −0.10 | −0.02 | −0.01 | 0.00 | 0.00 |
| W₀ | E_deg3 | 1.60 | 2.54 | 3.44 | 3.81 | 4.43 |
| W₋₁ | E_deg3 | 1.24 | 3.09 | 5.07 | 5.83 | 7.07 |
| W_d | E_deg3 | 0.39 | 1.34 | 2.34 | 2.72 | 3.34 |

|E(x)| (= cond E(X) on x ≤ 0, since |E| ≥ 1 there):

| x | locked E | E_deg3 |
|---|---|---|
| −1000 | 4.85e11 | 3.15e7 |
| −2400 | 3.83e13 | 4.33e8 |
| −10⁴ | 4.79e16 | 3.13e10 |

What the table shows:
- Sanaa's 11-digit loss is reproduced exactly: 11.14 digits for 1/E at 2400.
- The losses are relative to tiny |F|. The absolute float64 PF error stays below about 1e-19 (W₋₁ at 2400: relative 2e-10 of 3.7e-11). The W-form route is therefore numerically sound.
- The production per-mode Horner of E has no cancellation on x < 0: all terms have the same sign, spread 0.99.

## 2(b). Laptop, real strong-heater state (`code/x4_eform_state.py`)

**Model (declared, one restriction): the heat block alone, N = 0.** The pieces are:
- Energy row, X = Δt·L_EE with L_EE w = K4(w/D). K4 is the production frozen-kappa operator, through the X3 numpy twin.
- The state is H1_128 at the E31 t0.
- Weights: pe_pfloor.
- Here the W-form residual is exactly G_W = u − u*. u* comes from the W-form partial fractions and was checked against the production product form E⁻¹(P(X)uₙ): agreement 3.0e-13 (128³), 2–9e-13 (64³). This is two independent paths (L008).
- 128³ was run in WSL with long double, so the Horner rounding is measured directly.
- The ladder (guard-stop) results below come from the 64³ block-mean restriction with Δt × 4. That keeps the 128³ x-range: |x|max 2670 vs 2734.

| M | \|x\|max | \|E(x_max)\| | \|G_E\| at the exact u* (floor) | guard 1e-3 stops at pass | \|G_E\| there | true \|G_W\|/\|u*\| there | G_E / G_W |
|---|---|---|---|---|---|---|---|
| 2600 (128³) | 2734 | 7.35e13 | 4.65e-5 | — | — | — | — |
| 2600 (64³) | 2670 | 6.53e13 | 2.47e-5 | 2 | 3.37 | **1.19e-5** | 1.7e6 |
| 1000 (64³) | 1027 | 5.54e11 | 4.41e-7 | 2 | 1.05e-1 | 1.10e-6 | 5.8e5 |
| 450 (64³) | 462 | 1.04e10 | 1.06e-8 | 2 | 1.96e-4 | 8.8e-8 | 1.4e4 |

Findings:
- **Horner rounding of the E-form does NOT reach the solution.** At 128³, M = 2600, the rounding of G_E is |δ| = 2.7e-6, while |E⁻¹δ| = 1.1e-17. So the cross-mode leakage concern is refuted on the real state.
- **The E-form norm is not a solution-accuracy measure at large M.**
  - A heat-only step solved to 3e-13 already shows |G_E| = 4.6e-5 at 2600×. Tiny high-mode errors are weighted by up to 7e13.
  - At the pass where the 1e-3 guard is satisfied, |G_E| / |G_W| = 1.7e6 at 2600×, against 1.4e4 at 450×.
  - The W-form error that the guard tolerates grows like x^2.5 with M: 8.8e-8 → 1.1e-6 → 1.2e-5 relative.
  - At 2600× it is 1.2e-5: comparable to the per-step time error estimate e_est ≈ 3e-5 of the production records.
- With accurate factor solves (MG-GMRES to 1e-3), the E-form solve itself converges cleanly to 4e-14 in W, at every M. In exact arithmetic the right-preconditioned E-form is fine; the issue is only what |G_E| certifies.
- **Not usable (flagged, not reported as a finding):** the numpy twin of the production Jacobi-COCG factor solve at τ 1e-3 did not converge inside this emulation.
  - At 32³ / Δt × 16, GMRES hit its cap on every pass with |u − u*| stagnant at 8e-2; the run was stopped.
  - The partial 128³ Jacobi run (stopped after pass 2 to free WSL RAM for the E35 replay) showed |u − u*| unchanged, 5.606e-4 → 5.598e-4, while |G_E| fell 38× to 1.3e-4·G0.
  - Because the twin is suspect, this is not evidence about production. The production GPU factor solves do converge (heat_cg counts are recorded).

**Production records, strong heater, OURS|H1_128|x2600|ext+e36, steps 2-5** (L003 consistency):
- **|G_E| plateaus at 1–8** (G0 about 1e3) for passes 4-9, while |d| stays around 2.6e-6 to 3e-5. ρ jumps around: 0.15, 0.38, 0.89, 0.37, 1.03, 0.21, 1.93, 0.21.
- **E1 accepts on one favourable ρ**: ŝ = 7e-7 to 1.8e-6, against e_est = 3e-5. Guard passed at G/G0 = 6–9e-4.
- **The FD-slope arm x2600|ext ends FAIL_floor_gt_1e-3**: the floor clause is judged on the E-form G. In E-form, FD-slope noise is amplified by EW_d(X) ~ x³; in W-form it is damped by W_d ~ 1/x².
- **Order of magnitude matches the heat-block model**: the production |G_E| at acceptance (1.1–1.7) is the same order as the model's 3.4 at the guard stop. There, the true W error was 1.2e-5 relative.

Real-state 128³ production step on the laptop: not possible. The nonlinear 128³ step does not fit in RAM, and the E35 replay (8 GB) has priority. The production measurement is therefore the +wform queue (section 4).

## 3. Verdict (with consistency check)

- **Form: production is E-form.** The residual (Horner Lhs8 / F8), the chord (A8) and the Krylov system are all E-form.
- **Preconditioner:** E⁻¹, approximate. It is applied as a right preconditioner in product form, with each complex pair handled by a 2-term partial fraction.
- **Sanaa's failure mode does NOT apply as stated.**
  - GCRO reports the unpreconditioned residual.
  - The stop rule recomputes the true E-form G every pass.
  - Horner rounding does not leak into the solution (1e-17).
- **A related weakness is real.** At 2600× the E-form G overweights high modes by up to 7e13, so:
  - the guard and floor clauses certify nothing about the W residual;
  - the only solution-space test is E1's ŝ, formed from inexact solves with erratic ρ.
- **What the model says about the guard's tolerance.** In the real-state heat block, the 1e-3 guard tolerates a W error of 1.2e-5 relative at 2600× (vs 9e-8 at 450×), comparable to the per-step time error. A stop that tolerated that error at every step would be a plausible contributor to order loss at 10³–10⁴×.
- **Candidate status of "E-form stop → first order": OPEN, plausible, not yet shown.**
  - The laptop heat-block model shows the mechanism exists and has the right size.
  - Production stops on E1, not on the guard alone, and E1's own estimate (ŝ ~ 1e-6) says the solve is converged.
  - That estimate comes from the same code path, so it is not independent.
  - The +wform cells decide it: if G_W/|u| at acceptance is ≳ 1e-5 (≫ ŝ), the candidate is confirmed.
- **Consistency check (L003).** Independent diagnostics agree: the production accept |G_E| (1.1–1.7) vs the model's guard-stop |G_E| (3.4); |x|max 2734 measured vs Sanaa's ≈ 2400; the two u* paths agree to 3e-13. No contradiction among my own numbers.

## 4. Prepared, NOT launched

**Versioned runner `E31/code/e31_run_x4e.py`** (sha256 c1885da9…) with chain script `e31_job_x4e.slurm` (be3a89ff…):
- Built by `code/build_runner_x4e.py` from e31_run_x3.py@0ba042d5 (151f52a4…).
- 16 changed lines: the header, 2 tokens, an early refusal, one install block after install_set, one row key.
- With no token, the statements are identical to e31_run_x3.py.

**Switches in `code/x4s_eform.py`** (3de260d5…), OFF by default:
- **+wform (RECORD ONLY).** At every true residual the step also computes the TRUE W-form residual by partial fractions of every W, as an independent path:
  - G_W = u − Σ_j (I − X/p_j)⁻¹ [c^P_j uₙ + Δt c⁰_j Nₙ + Δt c⁻¹_j Nₙ₋₁ + Δt c¹_j N(u) + Δt² c^d_j Ṅ(u)].
  - Tight shifted solves: energy-row GMRES on the exact heat JVP, preconditioned by the step's own frozen-kappa factor at τ 1e-8, with the true residual ≤ 1e-11 reported per solve.
  - Also recorded: the cross-path identity |G_E + E(X)G_W| / |G_E|, and both residuals by row group.
  - The borrowed preconditioner instance's counters and τ are restored after every use. +pslog per-solve buffers are paused during the measurement. The time is charged to t_diag.
- **+lpred (ONE scheme change, needs +hpred).** L is evaluated at the Hermite predictor u^P instead of uₙ. This covers the splitting in every weight, N = f − Lu, the history Nₙ and Nₙ₋₁, the chord's L term, and the heat preconditioner. The chord tangent stays at uₙ, so the chord remains the exact derivative of G for the constant L_P.

**Checks done:**
- Runner `--selftest` PASS (laptop).
- Parse check `code/x4e_check_parse.py` PASS, 18 ids:
  - every launch id reaches the setup stub;
  - no jax import, no object replaced, x4s_eform not imported before the GPU setup;
  - the OFF control is clean;
  - +lpred without +hpred is refused at parse time.
- Residue check: PF vs the rational function agree to ≤ 2e-10 on both sets.

**Pending:**
- **Toy JAX check of the +wform algebra** (`code/x4e_toy_wform.py`): a dense independent reference on a 5-field toy at |x| 2600. It is held by the coordinator's E35 RAM rule (no WSL job while the E35 replay runs).
- **GPU-side checks**, built into the queues:
  - an identity cell;
  - a SMOKE with solve_rel_max ≤ 1e-10;
  - +wform cells equal to the recorded cells to all digits.

**Queues:**
- `E31/code/queue_R_x4e_wform.txt` (5bbab8af…):
  - identity n41, then the SMOKE;
  - then OURS|H1_128 x2600 / x1000 ext and x450 base, with +e36+pslog+wform;
  - then x2600|ext+pslog+wform (the FD arm that fails at the floor);
  - about 0.75 GPU-h.
- `E31/code/queue_R_x4e_lpred.txt` (eaad876c…):
  - identity n42, 2 SMOKEs;
  - control +e36+pslog+hpred vs arm +hpred+lpred on x2600 / x1000 / x450;
  - about 0.45 GPU-h.
- +pslog gives the X3 per-step CG / Krylov counts (rec["x3_perstep"]).
