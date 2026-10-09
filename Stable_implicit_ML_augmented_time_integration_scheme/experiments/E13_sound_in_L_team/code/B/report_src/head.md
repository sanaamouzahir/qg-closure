# PART_B: the stop rule (1D prototype), U7 and U8

Laptop CPU, numpy, float64. Code in `code/B/`; results in `results/B/`. Nothing in `code/base` was edited.

**Change of task mid-way.** The spec asked for an evaluation of the production stop rule against alternatives, with no
rule imposed. During the work the user ruled on the rule (relayed by the coordinator, 2026-10-07):
- the floor is taken over the passes only, never including ‖G0‖;
- a step is accepted on the floor only if floor ≤ 1e-3‖G0‖; otherwise the step fails and the march ends;
- the 1e-6 clause and the caps are unchanged.

That is the "S0-fix" of the spec, with "fail" meaning the march ends. Rule comparisons were stopped at that point.
This part therefore reports:
1. B1: the alternatives that were built but **not measured** (labelled as such).
2. B2: the **baseline** of the ruled rule on the 12 at-rest-blocker cells, for three residual forms and two norms,
   next to the old production rule run in the same code on the same histories.
3. B3: the baseline on the smooth order problems.
4. B-U7 (resolved) and the U8 cross-check.

---

## B1. Stop-rule alternatives: built, not measured

1. **Task name.** Side-by-side evaluation of seven stop rules on shared histories.
2. **Plain English.** All rules see the same chord iterates, because a step's iterate sequence does not depend on the
   rule. One loop runs until every rule has decided. Rules that accept the same iterate keep sharing one history.
   Each rule's march is then exactly the march it would have alone, at a fraction of the cost.
3. **Goal.** Compare accuracy, cost and failures of the rules.
4. **Scheme.** As digest "Solver steps", relaxed weights, with the stop rule replaced. Rules (code `code/B/stepB.py`):
   - S0: production, verbatim `c4_step.S0Rule`.
   - S0-fix: the ruled rule, with capped steps accepted as in production. S0-fix-c: the same, but hitting the pass cap
     also fails.
   - S-tight: ‖G‖ ≤ 1e-6‖G0‖ only; the pass cap fails.
   - S-est: production arm S2, verbatim: ‖G‖ ≤ max(0.1‖e_est2‖, floor_S2), with e_est2 = (7/1440)Δt⁵N⁽⁴⁾ from
     `e8_formulas.eest2_vec` (step 1 uses the step-1 formula, with Ṅ_n from the start history), and
     floor_S2 = 10 eps(‖F‖ + ‖Lhs‖) + (Δt²/8)·2 eps‖f‖/e.
     Units caveat: ‖G‖ is in E-multiplied units and e_est2 is in u units. They differ by up to |E(iy)|
     (≈ 2 at y = 2, ≈ 50 at y = 7). The rule is kept verbatim from production.
   - S-HW: Hairer & Wanner, *Solving ODEs II*, §IV.8 (prior art). θ_k = ‖δ_k‖/‖δ_{k−1}‖ and η_k = θ_k/(1 − θ_k).
     Pass 1 uses η = max(η_old, uround)^0.8.
     - Stop when η_k‖δ_k‖ ≤ κ‖e_est2‖, with κ = 0.1.
     - Fail when θ_k ≥ 1, or when θ_k^(cap−k)/(1 − θ_k)·‖δ_k‖ > κ‖e_est2‖.
   - S-comb (new combination; PART_L not consulted, since it was never run): S-HW, plus acceptance at 1e-6.
     At a stall (θ ≥ 0.9) it accepts only if ‖δ_k‖ ≤ κ‖e_est2‖, i.e. only if the stall noise is below κ times the
     scheme's own error estimate. Otherwise it fails. This replaces the fixed 1e-3 of the ruling with an error-scaled
     threshold.
5–9. **Not measured.** A 3-step smoke run (wave at rest, y = 2, frozen at u_n, floored norm, all seven rules, with a
   tight solve per step for the solver error) had not finished step 1 after 25 min. It was killed: the per-step tight
   solve (τ_in 1e-9, CG 1e-10, 15 × 300 iterations) is too expensive on the shared laptop. Then the ruling arrived,
   and the comparison was not relaunched. **No numbers exist for S-tight, S-est, S-HW or S-comb.**
10. **Verdict.** None. The code is ready (`stepB.py`, `march_rules.py` with `RULESET=...`). A comparison without the
    tight solve (solver error replaced by the difference to the deepest iterate) would cost about as much as the
    baseline below.

---

## B2. Baseline of the ruled rule on the 12 at-rest-blocker cells

1. **Task name.** Ruled stop rule on the 12 at-rest-blocker cells: three residual forms × two norms.
2. **Plain English.** The same 20-step marches as E9 Part F, with the user's ruled stop rule. The old production rule
   runs in the same code, on the same histories, for as long as both rules accept the same iterate. After that it
   continues alone. This shows which verdicts change and which do not.
3. **Goal.** For each cell, record:
   - steps done, and steps failed by the rule (at which step);
   - acceptances by the 1e-6 clause, by the floor and by the pass cap;
   - the largest accepted ‖G‖/‖G0‖;
   - the decay ratio against the linear prediction;
   - the cost (f evaluations and inner iterations per step).
4. **Scheme.** As digest "Solver steps", relaxed weights, sound in L at rest (κ = 0), FD slope c = 1e-7.
   Production settings: τ_P 1e-3, τ_in 1e-3, τ_cg 1e-3, caps 10 passes / 100 inner, FGMRES(10). Stop rule: the
   ruling, through the shared implementation `code/tools/stop_rule.RulingRule`, wrapped as rule "R" in
   `code/B/stepB.py`. A floor failure ends the march. The pass cap is unchanged from production: the step is
   accepted and counted as capped.
   Residual forms (`gcommon.RESIDUALS`): full WENO5-Z residual; weights frozen at u_n; linearised about u^P.
   Norms, as two separate comparisons: production per-field norm; floored momentum norm (scale max(max|m|, ρ̄c̄)).
5. **Test problem.** The 12 cells of `partF_run.py`, set up verbatim:
   - sound wave at rest, 16 cells per wavelength, N = 64, amplitude 1e-4, y = 0.35, 1, 2, 3.5, 7, 18;
   - the same wave against a Mach-0.3 flow, y = 1, 2, 3.5;
   - entropy spot (amplitude 0.2, width 0.05) at Mach 0.3, N = 128, convective CFL 0.5, 1, 2.
6. **Δt and run record.** Every cell runs 20 steps from t₀ = 0 to T = 20Δt, with the start history from the
   exact solution at t = −Δt. Acoustic CFL = cΔt/Δx with c = 1. In 1D, h_RK3 is defined here as for the 3D waves,
   0.9Δx/max(|u| + c) (computed here), so M = max(|u| + c)Δt/(0.9Δx).

   | cell | Δx | y | acoustic CFL | M = Δt/h_RK3 | T |
   |---|---|---|---|---|---|
   | wave at rest, y = 0.35 | 1/64 | 0.35 | 0.89 | 0.99 | 0.279 |
   | wave at rest, y = 1 | 1/64 | 1 | 2.55 | 2.83 | 0.796 |
   | wave at rest, y = 2 | 1/64 | 2 | 5.09 | 5.66 | 1.59 |
   | wave at rest, y = 3.5 | 1/64 | 3.5 | 8.91 | 9.90 | 2.79 |
   | wave at rest, y = 7 | 1/64 | 7 | 17.8 | 19.8 | 5.57 |
   | wave at rest, y = 18 | 1/64 | 18 | 45.8 | 50.9 | 14.3 |
   | against Mach 0.3, y = 1 / 2 / 3.5 | 1/64 | 1 / 2 / 3.5 (Doppler ‖z_N‖ = 0.3y) | 2.55 / 5.09 / 8.91 | 3.68 / 7.36 / 12.9 | 0.796 / 1.59 / 2.79 |
   | entropy spot, convective CFL 0.5 / 1 / 2 | 1/128 | – | 1.67 / 3.33 / 6.67 | 2.41 / 4.81 / 9.63 | 0.260 / 0.521 / 1.04 |

7. **Comparison methods.** The old production rule S0 in the same code and on the same histories (same Δt). E9 Part F
   S0 results (`E9_sound_in_L/results/partF/run_*.json`, read-only), whose wall limit was 240 s per cell against
   1200 s here. The linear prediction of the same scheme on the 3×3 Fourier symbols (`partC4.companion`). RK3 at
   CFL 0.1, accumulated, for the scheme error (in the JSON).
8. **Measurement.** Population: the 20 steps of each march, or fewer where it ended.
   - "Accepted by 1e-6 / floor / pass cap": counts of accepted steps per clause. "(capped)": accepted steps in which any
     pass hit the inner cap.
   - Max ‖G‖/‖G0‖: over accepted steps.
   - Ratio: mean seeded-mode amplitude ratio, steps 6 to the last completed step, against the prediction over the
     same steps.
   - f-equivalents per step: full f plus frozen-weight flux evaluations, including the predictor, the residuals, the
     chord products and the history f.
   - PASS (E9 criterion): 20 finite steps, no capped step, and wave ratio within 2% of the prediction.
   - For a rule failure: the pass and ‖G‖/‖G0‖ at the failing pass.
   Independent check: S0 in this code reproduces E9 Part F's S0, with the same pass counts, the same non-finite steps
   (for example full residual at rest y = 2: non-finite at step 9 in both) and the same ratios to 5–6 digits.
   Non-finite steps run later here only where E9 stopped at its wall limit.

<!-- TABLES -->
