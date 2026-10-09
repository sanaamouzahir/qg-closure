# PART_B: the stop rule (1D prototype), U7 and U8

Laptop CPU, numpy, float64. Code in `code/B/`; results in `results/B/`. Nothing in `code/base`, `code/tools` or another
part's code was edited. This file is assembled by `code/B/report_src/assemble.py` from `PART_B_template.md` and the
generated tables `results/B/tables_base.md` (`code/B/make_tables_B.py`).

**Change of task mid-way.** The spec asked for an evaluation of the production stop rule against alternatives, with no
rule imposed. During the work the user ruled on the rule (relayed by the coordinator, 2026-10-07):
- the floor is taken over the passes only, never including ‖G0‖;
- a step is accepted on the floor only if floor ≤ 1e-3‖G0‖; otherwise the step fails and the march ends;
- the 1e-6 clause and the caps (10 passes, 100 inner iterations) are unchanged.

In formulas, with G_k the residual after pass k (k ≥ 1) and G0 the residual of the predictor:
- stop and accept if ‖G_k‖ ≤ 1e-6‖G0‖;
- a stall is the first k with ‖G_k‖ ≥ 0.9‖G_{k−1}‖; then floor = min_{1≤j≤k} ‖G_j‖;
- if floor > 1e-3‖G0‖ the step fails; otherwise stop and accept as soon as ‖G_k‖ ≤ 10·floor;
- after 10 passes without a stop the last iterate is accepted ("pass-cap acceptance"), as in production.

The old production rule ("old S0", pre-ruling) differs in one point: its floor includes ‖G0‖ and it never fails, so
any ‖G_k‖ ≤ 10·floor is accepted, up to 10‖G0‖.

Rule comparisons were stopped at the ruling. This part reports:
1. B1: the alternatives that were built but **not measured** (labelled as such).
2. B2: the **baseline** of the ruled rule on the 12 at-rest-blocker cells, three residual forms × two norms, next to
   old S0 on the same histories; and what old S0 did after each step the ruled rule fails.
3. B3: the baseline on the smooth order problems (M = 1, 2, 4, 8).
4. B4: the gap the ruling leaves open: silent pass-cap acceptance.
5. B5: the ruled rule in other parts' marches (read from their files) and a threshold-sensitivity probe on the
   stiff-heat marches.
6. B-U7 (resolved) and the U8 cross-check.

**Run records.** Every run of this part, with the user's record fields:

| run (code) | case | scheme and solver steps | Δt: y; acoustic CFL; Δt/h_RK3 | Δx | t₀ → T, steps | why | what it does | criterion | result |
|---|---|---|---|---|---|---|---|---|---|
| B2 floored-norm baseline, 3 runs (`march_rules.py cells <form> floor`, 2026-10-07 16:0x–17:41) | the 12 at-rest-blocker cells (table in B2 item 6) | digest "Solver steps", relaxed weights, L = L_ac at rest, κ = 0, FD slope c = 1e-7, production tolerances (τ_P 1e-3, τ_in 1e-3, τ_cg 1e-3, caps 10/100), FGMRES(10); residual frozen at u_n / linearised about u^P / full; floored norm; ruled rule and old S0 on shared histories | per cell, B2 item 6 | 1/64 (waves), 1/128 (spot) | 0 → 20Δt, 20 steps | baseline of the ruled rule | marches both rules on one history until they first differ | E9 Part F PASS (20 finite steps, no capped step, wave ratio within 2% of the linear prediction); per-clause counts | B2: PASS 8 / 6 / 0, equal to old S0 and to E9 |
| B2 production-norm baseline, 3 runs (`march_rules.py cells <form> prod`, 2026-10-08 14:54–15:52) | same | same, production norm | same | same | same | same | same | same | B2: PASS 7 / 6 / 0, equal to old S0 and E9 |
| B2 failure classification (`classify_fail.py`, analysis only) | the 72 marches above | – | – | – | – | what did old S0 do after each step the ruled rule fails? | reads both records | identical histories asserted until the first difference | 40 failures: 33 non-finite, 1 grew 1e3×, 3 wrong decay, 3 false alarms |
| B3 order problems, 12 runs (`order_batch_inner.sh` → `march_rules.py order`, 2026-10-08 16:04–16:49) | smooth sound wave (amplitude 1e-2, two wavelengths on 64 cells) and entropy spot (amplitude 0.2, width 0.05, Mach 0.3, 128 cells) | as B2, both norms, three forms | wave: y = 0.098M, acoustic CFL 0.5M, Δt/h_RK3 = 0.567M; spot: convective CFL 0.125M, acoustic CFL 0.417M, Δt/h_RK3 = 0.602M; M = 1, 2, 4, 8 | 1/64, 1/128 | wave 0 → 0.5, spot 0 → 0.2083; T/Δt − 1 = 63, 31, 15, 7 steps after one RK3 start step | does the ruled rule cost accuracy or order on smooth problems? | march to T, global error vs RK3 at CFL 0.1 | global error equal to old S0's; no failure on a smooth problem | B3: 42 of 48 identical; 6 failures, 1 false alarm (wave, full residual, M = 4) |
| B4 cap evidence (`cap_evidence.py`, analysis + rule self-test) | every pass-cap acceptance above | – | – | – | – | user's known gap | lists cap acceptances; compares capped marches with uncapped ones; feeds synthetic sequences to `stop_rule.RulingRule` | effect on decay ratio, amplitude, scheme error | B4 |
| B5a cross-check with PART_A (`xcheck_other_parts.py`, analysis) | PART_A's frozen-at-u_n floored-norm production marches | PART_A's own driver | same cells as B2 | same | same | independent code path for the same scheme and rule | compares cell by cell | same status, steps, PASS; ratios equal | B5: all 12 agree |
| B5b PART_E stop events (`xcheck_other_parts.py`, analysis) | PART_E's stiff-heat marches (snapshot 2026-10-08 ~16:50) | PART_E's steps (see PART_E) | PART_E's M sweep | 1/128 | PART_E's T_end | how often and how marginally does the ruled rule fail with stiff heat? | lists every failure and the floor that failed it | margin floor/1e-3 | B5 |
| B5c order detail, 3 marches (`order_detail.py`, in slot B_probe) | wave, full residual, floored norm, M = 4; spot, full residual, floored norm, M = 4 and 8 | as B3 | as B3 | as B3 | as B3 | per-step view of the B3 failures | records every step and the error vs RK3 per step | where the stall is, and what old S0's acceptances did | B3 / B5 |
| B5d threshold probe, 6 marches (`threshold_probe_E.py`, in slot B_probe) | PART_E marches that failed with floor within 2.1× of 1e-3 | PART_E's driver imported read-only; only the threshold constant changed in memory (1e-3 control, 1e-2 probe) | PART_E's M (B5) | 1/128 | PART_E's T_end | is 1e-3 too tight for stiff heat? | reruns the march with the threshold 1e-2 | PART_E's "stable": T_end reached, no rule failure, no capped step, error ≤ 0.1 | B5 |
| U7 recount (`u7_recount.py`, analysis) | E9 Part A2 GPU waves | – | see B-U7 | – | – | U7 | recount | equal to E9's tables | resolved |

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
   - S-comb (a combination, never run, so no literature check was made): S-HW, plus acceptance at 1e-6.
     At a stall (θ ≥ 0.9) it accepts only if ‖δ_k‖ ≤ κ‖e_est2‖, i.e. only if the stall noise is below κ times the
     scheme's own error estimate. Otherwise it fails. This replaces the fixed 1e-3 of the ruling with an error-scaled
     threshold.
5–9. **Not measured.** A 3-step smoke run (wave at rest, y = 2, frozen at u_n, floored norm, all seven rules, with a
   tight solve per step for the solver error) had not finished step 1 after 25 min. It was killed: the per-step tight
   solve (τ_in 1e-9, CG 1e-10, 15 × 300 iterations) is too expensive on the shared laptop. Then the ruling arrived,
   and the comparison was not relaunched. **No numbers exist for S-tight, S-est, S-HW or S-comb.**
10. **Verdict.** None. The code is ready (`stepB.py`, `march_rules.py` with `RULESET=...`).

---

## B2. Baseline of the ruled rule on the 12 at-rest-blocker cells

1. **Task name.** Ruled stop rule on the 12 at-rest-blocker cells: three residual forms × two norms.
2. **Plain English.** The same 20-step marches as E9 Part F, with the user's ruled stop rule. The old production rule
   runs in the same code, on the same history, for as long as both rules accept the same iterate. After that it
   continues alone. This shows which verdicts change and which do not.
3. **Goal.** For each cell: steps done, and the step failed by the rule; acceptances by the 1e-6 clause, by the floor
   and at the pass cap; steps with any capped pass; the largest accepted ‖G‖/‖G0‖; the decay ratio against the linear
   prediction; the cost.
4. **Scheme.** As digest "Solver steps", relaxed weights, sound in L at rest (κ = 0), FD slope c = 1e-7.
   Production settings: τ_P 1e-3, τ_in 1e-3, τ_cg 1e-3, caps 10 passes / 100 inner, FGMRES(10). Stop rule: the
   ruling, through the shared implementation `code/tools/stop_rule.RulingRule`, wrapped as rule "R" in
   `code/B/stepB.py`. A floor failure ends the march. The pass cap is unchanged from production: the last iterate is
   accepted and the step is counted as capped.
   Residual forms (`gcommon.RESIDUALS`): full WENO5-Z residual; weights frozen at u_n; linearised about u^P.
   Norms, as two separate comparisons: production per-field norm; floored momentum norm (scale max(max|m|, ρ̄c̄)).
5. **Test problem.** The 12 cells of `partF_run.py`, set up verbatim. Unit periodic domain, γ = 5/3, ρ₀ = 1,
   p₀ = 0.6, c₀ = 1:
   - sound wave at rest, 16 cells per wavelength, N = 64, amplitude 1e-4, y = 0.35, 1, 2, 3.5, 7, 18;
   - the same wave against a Mach-0.3 flow, y = 1, 2, 3.5;
   - entropy spot (amplitude 0.2, width 0.05) at Mach 0.3, N = 128, convective CFL 0.5, 1, 2.
6. **Δt and run record.** Every cell runs 20 steps from t₀ = 0 to T = 20Δt, with the start history from the exact
   solution at t = −Δt. Acoustic CFL = cΔt/Δx with c = 1. In 1D, h_RK3 is taken as for the 3D waves,
   0.9Δx/max(|u| + c), so Δt/h_RK3 = max(|u| + c)Δt/(0.9Δx).

   | cell | Δx | y | acoustic CFL | Δt/h_RK3 | T |
   |---|---|---|---|---|---|
   | wave at rest, y = 0.35 | 1/64 | 0.35 | 0.89 | 0.99 | 0.279 |
   | wave at rest, y = 1 | 1/64 | 1 | 2.55 | 2.83 | 0.796 |
   | wave at rest, y = 2 | 1/64 | 2 | 5.09 | 5.66 | 1.59 |
   | wave at rest, y = 3.5 | 1/64 | 3.5 | 8.91 | 9.90 | 2.79 |
   | wave at rest, y = 7 | 1/64 | 7 | 17.8 | 19.8 | 5.57 |
   | wave at rest, y = 18 | 1/64 | 18 | 45.8 | 50.9 | 14.3 |
   | against Mach 0.3, y = 1 / 2 / 3.5 | 1/64 | 1 / 2 / 3.5 (Doppler ‖z_N‖ = 0.3y) | 2.55 / 5.09 / 8.91 | 3.68 / 7.36 / 12.9 | 0.796 / 1.59 / 2.79 |
   | entropy spot, convective CFL 0.5 / 1 / 2 | 1/128 | – | 1.67 / 3.33 / 6.67 | 2.41 / 4.81 / 9.63 | 0.260 / 0.521 / 1.04 |

   Why: baseline of the ruled rule (user ruling 2026-10-07). What it does: marches both rules on one history.
   Criterion: E9 Part F PASS, plus the per-clause counts. Result: below.
7. **Comparison methods.** Old S0 in the same code and on the same histories (same Δt). E9 Part F's S0 results
   (`E9_sound_in_L/results/partF/run_*.json`, read-only), whose wall limit was 240 s per cell against 1200 s here.
   The linear prediction of the same scheme on the 3×3 Fourier symbols (`partC4.companion`). RK3 at CFL 0.1,
   accumulated from the initial state, for the scheme error.
8. **Measurement.** Population: the 20 steps of each march, or the steps up to the one that ended it.
   - "by 1e-6 / by floor / at pass cap": counts of accepted steps per clause.
   - "accepted with a capped pass": accepted steps in which the pass cap was reached or any pass hit the 100-iteration
     inner cap.
   - "failed by rule": the step at which the ruled rule failed the march.
   - Max ‖G‖/‖G0‖: over accepted steps. For a failure, the outcome column gives the pass and the floor ‖G‖/‖G0‖.
   - Ratio: mean seeded-mode amplitude ratio, steps 6 to the last completed step, against the prediction over the
     same steps.
   - Scheme error: ‖u − u_RK3(t)‖/‖u_RK3(t) − u_bg‖ at the last accepted step. At large y it is dominated by the
     scheme's own damping of the wave (for example 0.33 at rest y = 2, where the decay ratio is 0.989 per step, as
     predicted), not by the solver.
   - f-equivalents per step: full f plus frozen-weight flux evaluations, including the predictor, the residuals, the
     chord products and the history f. Inner iterations: FGMRES iterations per step, all passes.
   - PASS (E9 criterion): 20 finite steps, no capped step, and wave ratio within 2% of the prediction.
9. **Full tables** (`results/B/tables_base.md`):

#### Cells, floored norm


##### frozen at u_n, floored norm

Ruled rule:

| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 0.89 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 5.1e-07 | 0.99994 (0.99994) | 6.3e-05 | 23 | 6 | pass |
| wave at rest, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 8.6e-07 | 0.99945 (0.99945) | 8.8e-03 | 36 | 13 | pass |
| wave at rest, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 3.6e-08 | 0.98889 (0.98887) | 3.3e-01 | 106 | 44 | pass |
| wave at rest, y = 3.5 | 8.91 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 1.8e-07 | 0.92965 (0.92964) | 1.1e+00 | 355 | 156 | pass |
| wave at rest, y = 7 | 17.83 | **rule FAIL at step 8** (pass 3, floor ‖G‖/‖G0‖ 3.1e-01) | 7 | 5 | 0 | 2 | 7 | 1 (step 8) | 1.3e-05 | 0.72863 (0.72863) | 9.1e-01 | 1652 | 743 | fail |
| wave at rest, y = 18 | 45.84 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 7.6e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 9.5e-07 | 0.99911 (0.99883) | 2.0e-02 | 70 | 28 | pass |
| against Mach 0.3, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 2.2e-08 | 0.97131 (0.96079) | 4.8e-01 | 448 | 199 | pass |
| against Mach 0.3, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 3.0e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 0.5 | 1.67 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 4.0e-08 | ρ err 2.7e-04 | 1.2e-04 | 98 | 40 | pass |
| entropy spot, conv. CFL 1 | 3.33 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 4.6e-07 | ρ err 3.3e-03 | 3.2e-03 | 337 | 146 | pass |
| entropy spot, conv. CFL 2 | 6.67 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 4.6e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |

Old production rule S0 on the same code and histories, and E9 Part F (old rule):

| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |
|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 20 steps | 20 | 0 | 0 | 0 | 5.1e-07 | 0.99994 (0.99994) | pass | pass, ok |
| wave at rest, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 8.6e-07 | 0.99945 (0.99945) | pass | pass, ok |
| wave at rest, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 3.6e-08 | 0.98889 (0.98887) | pass | pass, ok |
| wave at rest, y = 3.5 | 20 steps | 20 | 0 | 0 | 0 | 1.8e-07 | 0.92965 (0.92964) | pass | pass, ok |
| wave at rest, y = 7 | non-finite at step 14 | 5 | 6 | 2 | 13 | 3.5e+00 | 3.57747 (0.72863) | fail | fail, wall limit after 4 steps |
| wave at rest, y = 18 | non-finite at step 3 | 0 | 2 | 0 | 2 | 2.0e-01 | – | fail | fail, nonfinite at step 3 |
| against Mach 0.3, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 9.5e-07 | 0.99911 (0.99883) | pass | pass, ok |
| against Mach 0.3, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 2.2e-08 | 0.97131 (0.96079) | pass | pass, ok |
| against Mach 0.3, y = 3.5 | non-finite at step 7 | 0 | 6 | 0 | 6 | 4.2e-01 | 5.32980 (0.60644) | fail | fail, nonfinite at step 7 |
| entropy spot, conv. CFL 0.5 | 20 steps | 20 | 0 | 0 | 0 | 4.0e-08 | ρ err 2.7e-04 | pass | pass, ok |
| entropy spot, conv. CFL 1 | 20 steps | 20 | 0 | 0 | 0 | 4.6e-07 | ρ err 3.3e-03 | pass | pass, ok |
| entropy spot, conv. CFL 2 | non-finite at step 10 | 0 | 9 | 0 | 9 | 1.7e+00 | – | fail | fail, nonfinite at step 10 |

PASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2% of the prediction): ruled rule 8, old S0 here 8, E9 Part F 8.


##### linearised about u^P, floored norm

Ruled rule:

| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 0.89 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 1.1e-07 | 0.99994 (0.99994) | 1.9e-05 | 23 | 6 | pass |
| wave at rest, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 6.6e-07 | 0.99945 (0.99945) | 8.9e-03 | 32 | 10 | pass |
| wave at rest, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 1.0e-06 | 0.98888 (0.98887) | 3.3e-01 | 57 | 22 | pass |
| wave at rest, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 1.4e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 7 | 17.83 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 5.3e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 18 | 45.84 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 5.6e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 8.9e-07 | 0.99911 (0.99883) | 2.0e-02 | 66 | 27 | pass |
| against Mach 0.3, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 9.7e-07 | 0.97131 (0.96079) | 4.8e-01 | 299 | 132 | pass |
| against Mach 0.3, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 3, floor ‖G‖/‖G0‖ 5.6e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 0.5 | 1.67 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 7.8e-07 | ρ err 2.7e-04 | 1.3e-04 | 68 | 27 | pass |
| entropy spot, conv. CFL 1 | 3.33 | **rule FAIL at step 15** (pass 3, floor ‖G‖/‖G0‖ 1.1e-03) | 14 | 14 | 0 | 0 | 1 | 1 (step 15) | 9.3e-07 | – | 2.4e-03 | 262 | 115 | fail |
| entropy spot, conv. CFL 2 | 6.67 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 3.3e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |

Old production rule S0 on the same code and histories, and E9 Part F (old rule):

| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |
|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 20 steps | 20 | 0 | 0 | 0 | 1.1e-07 | 0.99994 (0.99994) | pass | pass, ok |
| wave at rest, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 6.6e-07 | 0.99945 (0.99945) | pass | pass, ok |
| wave at rest, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 1.0e-06 | 0.98888 (0.98887) | pass | pass, ok |
| wave at rest, y = 3.5 | 20 steps | 1 | 17 | 2 | 19 | 4.3e-01 | 1.33852 (0.92964) | fail | fail, wall limit after 11 steps |
| wave at rest, y = 7 | non-finite at step 8 | 0 | 7 | 0 | 7 | 5.3e-01 | 33.09895 (0.72863) | fail | fail, nonfinite at step 8 |
| wave at rest, y = 18 | non-finite at step 6 | 0 | 5 | 0 | 5 | 5.6e-01 | – | fail | fail, nonfinite at step 6 |
| against Mach 0.3, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 8.9e-07 | 0.99911 (0.99883) | pass | pass, ok |
| against Mach 0.3, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 9.7e-07 | 0.97131 (0.96079) | pass | pass, ok |
| against Mach 0.3, y = 3.5 | non-finite at step 15 | 3 | 10 | 1 | 14 | 3.4e-01 | 2.60154 (0.89111) | fail | fail, nonfinite at step 15 |
| entropy spot, conv. CFL 0.5 | 20 steps | 20 | 0 | 0 | 0 | 7.8e-07 | ρ err 2.7e-04 | pass | pass, ok |
| entropy spot, conv. CFL 1 | 20 steps | 19 | 1 | 0 | 2 | 1.1e-03 | ρ err 3.2e-03 | fail | fail, ok |
| entropy spot, conv. CFL 2 | non-finite at step 10 | 0 | 9 | 0 | 9 | 8.3e-01 | – | fail | fail, nonfinite at step 10 |

PASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2% of the prediction): ruled rule 6, old S0 here 6, E9 Part F 6.


##### full residual, floored norm

Ruled rule:

| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 0.89 | 20 steps | 20 | 19 | 1 | 0 | 18 | 0 | 4.7e-06 | 0.99994 (0.99994) | 6.7e-06 | 640 | 213 | fail |
| wave at rest, y = 1 | 2.55 | 20 steps | 20 | 0 | 12 | 8 | 20 | 0 | 8.5e-05 | 0.99945 (0.99945) | 8.8e-03 | 1771 | 793 | fail |
| wave at rest, y = 2 | 5.09 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 1.4e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 2.3e+00) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 7 | 17.83 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 3.3e+00) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 18 | 45.84 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 1.8e+01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 1 | 2.55 | **rule FAIL at step 6** (pass 4, floor ‖G‖/‖G0‖ 3.6e-03) | 5 | 3 | 0 | 2 | 5 | 1 (step 6) | 2.1e-06 | – | 6.5e-03 | 2052 | 908 | fail |
| against Mach 0.3, y = 2 | 5.09 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 1.3e+01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 9.4e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 0.5 | 1.67 | **rule FAIL at step 19** (pass 5, floor ‖G‖/‖G0‖ 1.2e-02) | 18 | 0 | 3 | 15 | 18 | 1 (step 19) | 5.3e-04 | – | 1.2e-04 | 2116 | 912 | fail |
| entropy spot, conv. CFL 1 | 3.33 | **rule FAIL at step 1** (pass 4, floor ‖G‖/‖G0‖ 1.5e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 2 | 6.67 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 9.3e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |

Old production rule S0 on the same code and histories, and E9 Part F (old rule):

| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |
|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 20 steps | 19 | 1 | 0 | 18 | 4.7e-06 | 0.99994 (0.99994) | fail | fail, ok |
| wave at rest, y = 1 | 20 steps | 0 | 12 | 8 | 20 | 8.5e-05 | 0.99945 (0.99945) | fail | fail, wall limit after 7 steps |
| wave at rest, y = 2 | non-finite at step 9 | 0 | 8 | 0 | 8 | 1.6e+00 | 2.50884 (0.98887) | fail | fail, nonfinite at step 9 |
| wave at rest, y = 3.5 | non-finite at step 5 | 0 | 4 | 0 | 4 | 6.1e+00 | – | fail | fail, nonfinite at step 5 |
| wave at rest, y = 7 | non-finite at step 4 | 0 | 3 | 0 | 3 | 3.3e+00 | – | fail | fail, nonfinite at step 4 |
| wave at rest, y = 18 | non-finite at step 1 | 0 | 0 | 0 | 0 | – | – | fail | fail, nonfinite at step 1 |
| against Mach 0.3, y = 1 | 20 steps | 6 | 1 | 13 | 20 | 3.6e-03 | 0.99911 (0.99883) | fail | fail, wall limit after 7 steps |
| against Mach 0.3, y = 2 | non-finite at step 5 | 0 | 3 | 1 | 4 | 1.4e+03 | – | fail | fail, nonfinite at step 5 |
| against Mach 0.3, y = 3.5 | non-finite at step 5 | 0 | 4 | 0 | 4 | 1.2e+00 | – | fail | fail, nonfinite at step 5 |
| entropy spot, conv. CFL 0.5 | 20 steps | 0 | 4 | 16 | 20 | 1.2e-02 | ρ err 2.7e-04 | fail | fail, wall limit after 7 steps |
| entropy spot, conv. CFL 1 | non-finite at step 11 | 0 | 10 | 0 | 10 | 1.9e+00 | – | fail | fail, nonfinite at step 11 |
| entropy spot, conv. CFL 2 | non-finite at step 4 | 0 | 3 | 0 | 3 | 9.3e-01 | – | fail | fail, nonfinite at step 4 |

PASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2% of the prediction): ruled rule 0, old S0 here 0, E9 Part F 0.


#### Cells, production norm


##### frozen at u_n, production norm

Ruled rule:

| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 0.89 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 4.8e-07 | 0.99994 (0.99994) | 6.3e-05 | 25 | 7 | pass |
| wave at rest, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 6.6e-07 | 0.99945 (0.99945) | 8.8e-03 | 36 | 12 | pass |
| wave at rest, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 8.8e-07 | 0.98889 (0.98887) | 3.3e-01 | 111 | 46 | pass |
| wave at rest, y = 3.5 | 8.91 | **rule FAIL at step 2** (pass 2, floor ‖G‖/‖G0‖ 5.1e-02) | 1 | 0 | 1 | 0 | 1 | 1 (step 2) | 7.8e-05 | – | 3.2e-01 | 693 | 310 | fail |
| wave at rest, y = 7 | 17.83 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 4.0e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 18 | 45.84 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 9.6e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 9.5e-07 | 0.99911 (0.99883) | 2.0e-02 | 70 | 28 | pass |
| against Mach 0.3, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 9.8e-07 | 0.97131 (0.96079) | 4.8e-01 | 410 | 181 | pass |
| against Mach 0.3, y = 3.5 | 8.91 | **rule FAIL at step 4** (pass 3, floor ‖G‖/‖G0‖ 3.1e-02) | 3 | 3 | 0 | 0 | 3 | 1 (step 4) | 9.0e-07 | – | 5.8e-01 | 1705 | 767 | fail |
| entropy spot, conv. CFL 0.5 | 1.67 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 4.5e-08 | ρ err 2.7e-04 | 1.2e-04 | 98 | 39 | pass |
| entropy spot, conv. CFL 1 | 3.33 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 4.2e-07 | ρ err 3.3e-03 | 3.2e-03 | 354 | 154 | pass |
| entropy spot, conv. CFL 2 | 6.67 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 5.6e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |

Old production rule S0 on the same code and histories, and E9 Part F (old rule):

| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |
|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 20 steps | 20 | 0 | 0 | 0 | 4.8e-07 | 0.99994 (0.99994) | pass | pass, ok |
| wave at rest, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 6.6e-07 | 0.99945 (0.99945) | pass | pass, ok |
| wave at rest, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 8.8e-07 | 0.98889 (0.98887) | pass | pass, ok |
| wave at rest, y = 3.5 | 20 steps | 0 | 20 | 0 | 20 | 1.2e-01 | 1.25564 (0.92964) | fail | fail, wall limit after 14 steps |
| wave at rest, y = 7 | non-finite at step 6 | 0 | 5 | 0 | 5 | 5.7e-01 | – | fail | fail, nonfinite at step 6 |
| wave at rest, y = 18 | non-finite at step 4 | 0 | 3 | 0 | 3 | 7.2e+00 | – | fail | fail, nonfinite at step 4 |
| against Mach 0.3, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 9.5e-07 | 0.99911 (0.99883) | pass | pass, ok |
| against Mach 0.3, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 9.8e-07 | 0.97131 (0.96079) | pass | pass, ok |
| against Mach 0.3, y = 3.5 | non-finite at step 14 | 3 | 10 | 0 | 13 | 7.3e-02 | 1.87148 (0.85488) | fail | fail, wall limit after 13 steps |
| entropy spot, conv. CFL 0.5 | 20 steps | 20 | 0 | 0 | 0 | 4.5e-08 | ρ err 2.7e-04 | pass | pass, ok |
| entropy spot, conv. CFL 1 | 20 steps | 20 | 0 | 0 | 0 | 4.2e-07 | ρ err 3.3e-03 | pass | pass, ok |
| entropy spot, conv. CFL 2 | non-finite at step 9 | 0 | 8 | 0 | 8 | 5.6e-01 | – | fail | fail, nonfinite at step 9 |

PASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2% of the prediction): ruled rule 7, old S0 here 7, E9 Part F 7.


##### linearised about u^P, production norm

Ruled rule:

| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 0.89 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 2.5e-07 | 0.99994 (0.99994) | 1.9e-05 | 24 | 6 | pass |
| wave at rest, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 7.2e-07 | 0.99945 (0.99945) | 8.9e-03 | 30 | 10 | pass |
| wave at rest, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 9.2e-07 | 0.98888 (0.98887) | 3.3e-01 | 63 | 25 | pass |
| wave at rest, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 7.8e-03) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 7 | 17.83 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 2.4e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 18 | 45.84 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 1.0e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 1 | 2.55 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 8.9e-07 | 0.99911 (0.99883) | 2.0e-02 | 66 | 27 | pass |
| against Mach 0.3, y = 2 | 5.09 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 9.7e-07 | 0.97131 (0.96079) | 4.8e-01 | 301 | 133 | pass |
| against Mach 0.3, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 6.9e-02) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 0.5 | 1.67 | 20 steps | 20 | 20 | 0 | 0 | 0 | 0 | 8.5e-07 | ρ err 2.7e-04 | 1.3e-04 | 70 | 28 | pass |
| entropy spot, conv. CFL 1 | 3.33 | 20 steps | 20 | 20 | 0 | 0 | 1 | 0 | 9.7e-07 | ρ err 3.2e-03 | 3.2e-03 | 256 | 112 | fail |
| entropy spot, conv. CFL 2 | 6.67 | **rule FAIL at step 1** (pass 2, floor ‖G‖/‖G0‖ 4.5e-01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |

Old production rule S0 on the same code and histories, and E9 Part F (old rule):

| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |
|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 20 steps | 20 | 0 | 0 | 0 | 2.5e-07 | 0.99994 (0.99994) | pass | pass, ok |
| wave at rest, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 7.2e-07 | 0.99945 (0.99945) | pass | pass, ok |
| wave at rest, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 9.2e-07 | 0.98888 (0.98887) | pass | pass, ok |
| wave at rest, y = 3.5 | 20 steps | 3 | 17 | 0 | 18 | 4.1e-01 | 1.61750 (0.92964) | fail | fail, wall limit after 13 steps |
| wave at rest, y = 7 | non-finite at step 8 | 0 | 7 | 0 | 7 | 4.6e-01 | 2.16429 (0.72863) | fail | fail, nonfinite at step 8 |
| wave at rest, y = 18 | non-finite at step 5 | 0 | 4 | 0 | 4 | 2.8e-01 | – | fail | fail, nonfinite at step 5 |
| against Mach 0.3, y = 1 | 20 steps | 20 | 0 | 0 | 0 | 8.9e-07 | 0.99911 (0.99883) | pass | pass, ok |
| against Mach 0.3, y = 2 | 20 steps | 20 | 0 | 0 | 0 | 9.7e-07 | 0.97131 (0.96079) | pass | pass, ok |
| against Mach 0.3, y = 3.5 | grew > 1e3x at step 13 | 2 | 10 | 1 | 13 | 2.7e-01 | 12.87253 (0.85488) | fail | fail, grew > 1e3x at step 13 |
| entropy spot, conv. CFL 0.5 | 20 steps | 20 | 0 | 0 | 0 | 8.5e-07 | ρ err 2.7e-04 | pass | pass, ok |
| entropy spot, conv. CFL 1 | 20 steps | 20 | 0 | 0 | 1 | 9.7e-07 | ρ err 3.2e-03 | fail | fail, ok |
| entropy spot, conv. CFL 2 | non-finite at step 9 | 0 | 8 | 0 | 8 | 7.6e-01 | – | fail | fail, nonfinite at step 9 |

PASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2% of the prediction): ruled rule 6, old S0 here 6, E9 Part F 6.


##### full residual, production norm

Ruled rule:

| cell | acoustic CFL | outcome | steps accepted | by 1e-6 | by floor | at pass cap | accepted with a capped pass | failed by rule | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | scheme err, last accepted step | f-equiv. per step | inner its per step | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 0.89 | 20 steps | 20 | 16 | 4 | 0 | 16 | 0 | 1.2e-04 | 0.99994 (0.99994) | 6.7e-06 | 796 | 272 | fail |
| wave at rest, y = 1 | 2.55 | 20 steps | 20 | 3 | 8 | 9 | 20 | 0 | 4.8e-05 | 0.99945 (0.99945) | 8.8e-03 | 1801 | 806 | fail |
| wave at rest, y = 2 | 5.09 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 3.1e+00) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 5.8e+00) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 7 | 17.83 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 5.7e+01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| wave at rest, y = 18 | 45.84 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 3.5e+04) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 1 | 2.55 | **rule FAIL at step 6** (pass 2, floor ‖G‖/‖G0‖ 5.7e-03) | 5 | 1 | 2 | 2 | 5 | 1 (step 6) | 2.3e-04 | – | 6.5e-03 | 1778 | 785 | fail |
| against Mach 0.3, y = 2 | 5.09 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 9.6e+00) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| against Mach 0.3, y = 3.5 | 8.91 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 8.4e+01) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 0.5 | 1.67 | **rule FAIL at step 3** (pass 2, floor ‖G‖/‖G0‖ 2.1e-02) | 2 | 0 | 2 | 0 | 2 | 1 (step 3) | 4.4e-05 | – | 6.0e-05 | 2225 | 951 | fail |
| entropy spot, conv. CFL 1 | 3.33 | **rule FAIL at step 1** (pass 8, floor ‖G‖/‖G0‖ 8.4e-03) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |
| entropy spot, conv. CFL 2 | 6.67 | **rule FAIL at step 1** (pass 1, floor ‖G‖/‖G0‖ 1.1e+00) | 0 | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | – | – | fail |

Old production rule S0 on the same code and histories, and E9 Part F (old rule):

| cell | S0 outcome | by 1e-6 | by floor | at pass cap | capped | max accepted ‖G‖/‖G0‖ | ratio (prediction) or ρ error | S0 PASS | E9 Part F: PASS, status |
|---|---|---|---|---|---|---|---|---|---|
| wave at rest, y = 0.35 | 20 steps | 16 | 4 | 0 | 16 | 1.2e-04 | 0.99994 (0.99994) | fail | fail, ok |
| wave at rest, y = 1 | 20 steps | 3 | 8 | 9 | 20 | 4.8e-05 | 0.99945 (0.99945) | fail | fail, wall limit after 7 steps |
| wave at rest, y = 2 | non-finite at step 7 | 0 | 6 | 0 | 6 | 3.1e+00 | 2.48775 (0.98887) | fail | fail, nonfinite at step 7 |
| wave at rest, y = 3.5 | non-finite at step 4 | 0 | 3 | 0 | 3 | 5.8e+00 | – | fail | fail, nonfinite at step 4 |
| wave at rest, y = 7 | non-finite at step 1 | 0 | 0 | 0 | 0 | – | – | fail | fail, nonfinite at step 1 |
| wave at rest, y = 18 | non-finite at step 1 | 0 | 0 | 0 | 0 | – | – | fail | fail, nonfinite at step 1 |
| against Mach 0.3, y = 1 | non-finite at step 16 | 1 | 12 | 2 | 9 | 7.2e+00 | 1.99937 (0.99888) | fail | fail, nonfinite at step 16 |
| against Mach 0.3, y = 2 | non-finite at step 8 | 0 | 7 | 0 | 7 | 9.6e+00 | 1.90773 (0.95948) | fail | fail, nonfinite at step 8 |
| against Mach 0.3, y = 3.5 | non-finite at step 1 | 0 | 0 | 0 | 0 | – | – | fail | fail, nonfinite at step 1 |
| entropy spot, conv. CFL 0.5 | non-finite at step 18 | 0 | 17 | 0 | 8 | 5.0e+00 | – | fail | fail, nonfinite at step 18 |
| entropy spot, conv. CFL 1 | non-finite at step 2 | 0 | 1 | 0 | 1 | 8.4e-03 | – | fail | fail, nonfinite at step 2 |
| entropy spot, conv. CFL 2 | non-finite at step 5 | 0 | 4 | 0 | 4 | 1.4e+00 | – | fail | fail, nonfinite at step 5 |

PASS counts (of 12; criterion of E9 Part F: 20 finite steps, no capped step, wave ratio within 2% of the prediction): ruled rule 0, old S0 here 0, E9 Part F 0.

**PASS counts (E9 criterion), all six comparisons:**

| residual form | floored norm: ruled / old S0 here / E9 Part F | production norm: ruled / old S0 here / E9 Part F |
|---|---|---|
| frozen at u_n | 8 / 8 / 8 | 7 / 7 / 7 |
| linearised about u^P | 6 / 6 / 6 | 6 / 6 / 6 |
| full residual | 0 / 0 / 0 | 0 / 0 / 0 |

**Clause totals of the ruled rule** (sums over the 12 cells of each comparison; population: every step each march
took, including the failing one):

| residual form, norm | accepted by 1e-6 | by floor | at pass cap | accepted with a capped pass | marches failed by the rule |
|---|---|---|---|---|---|
| frozen at u_n, floored | 165 | 0 | 2 | 7 | 4 |
| linearised about u^P, floored | 134 | 0 | 0 | 1 | 6 |
| full residual, floored | 22 | 16 | 25 | 61 | 10 |
| frozen at u_n, production | 143 | 1 | 0 | 4 | 5 |
| linearised about u^P, production | 140 | 0 | 0 | 1 | 5 |
| full residual, production | 20 | 16 | 11 | 43 | 10 |

Every PASS cell has all 20 steps accepted by the 1e-6 clause, with no capped pass. Floor acceptances under the ruled
rule occur with the full residual (32) and once with the frozen residual (production norm, rest y = 3.5, step 1,
before the failure at step 2). Pass-cap acceptances: 38 steps in 6 marches (B4).

#### Every ruled-rule failure and what old S0 did on the same history

Population: the 40 marches (of 72) in which the ruled rule failed a step; the other 32 are step-for-step identical to old S0 (asserted in classify_fail.py).

| residual form | norm | cell | ruled rule fails at step | at pass | stall floor ‖G‖/‖G0‖ | old S0 at that step | old S0 afterwards | old S0 max accepted ‖G‖/‖G0‖ |
|---|---|---|---|---|---|---|---|---|
| frozen at u_n | floored norm | wave at rest, y = 7 | 8 | 3 | 3.1e-01 | floor accept, 3.1e-01 | non-finite at 14 | 3.5e+00 |
| frozen at u_n | floored norm | wave at rest, y = 18 | 1 | 2 | 7.6e-02 | floor accept, 7.6e-02 | non-finite at 3 | 2.0e-01 |
| frozen at u_n | floored norm | against Mach 0.3, y = 3.5 | 1 | 2 | 3.0e-02 | floor accept, 3.0e-02 | non-finite at 7 | 4.2e-01 |
| frozen at u_n | floored norm | entropy spot, conv. CFL 2 | 1 | 2 | 4.6e-01 | floor accept, 4.6e-01 | non-finite at 10 | 1.7e+00 |
| linearised about u^P | floored norm | wave at rest, y = 3.5 | 1 | 2 | 1.4e-01 | floor accept, 1.4e-01 | completed, ratio off 44% | 4.3e-01 |
| linearised about u^P | floored norm | wave at rest, y = 7 | 1 | 2 | 5.3e-02 | floor accept, 5.3e-02 | non-finite at 8 | 5.3e-01 |
| linearised about u^P | floored norm | wave at rest, y = 18 | 1 | 2 | 5.6e-02 | floor accept, 5.6e-02 | non-finite at 6 | 5.6e-01 |
| linearised about u^P | floored norm | against Mach 0.3, y = 3.5 | 1 | 3 | 5.6e-02 | floor accept, 5.6e-02 | non-finite at 15 | 3.4e-01 |
| linearised about u^P | floored norm | entropy spot, conv. CFL 1 | 15 | 3 | 1.1e-03 | floor accept, 1.1e-03 | completed, rho err 3.2e-03 (frozen-floor reference 3.3e-03) | 1.1e-03 |
| linearised about u^P | floored norm | entropy spot, conv. CFL 2 | 1 | 2 | 3.3e-01 | floor accept, 3.3e-01 | non-finite at 10 | 8.3e-01 |
| full residual | floored norm | wave at rest, y = 2 | 1 | 2 | 1.4e-01 | floor accept, 1.4e-01 | non-finite at 9 | 1.6e+00 |
| full residual | floored norm | wave at rest, y = 3.5 | 1 | 1 | 2.3e+00 | floor accept, 2.3e+00 | non-finite at 5 | 6.1e+00 |
| full residual | floored norm | wave at rest, y = 7 | 1 | 2 | 3.3e+00 | floor accept, 3.3e+00 | non-finite at 4 | 3.3e+00 |
| full residual | floored norm | wave at rest, y = 18 | 1 | 1 | 1.8e+01 | nonfinite, nan | non-finite at 1 | – |
| full residual | floored norm | against Mach 0.3, y = 1 | 6 | 4 | 3.6e-03 | floor accept, 3.6e-03 | completed, ratio within 0.03% of prediction | 3.6e-03 |
| full residual | floored norm | against Mach 0.3, y = 2 | 1 | 1 | 1.3e+01 | pass-cap accept, 1.4e+03 | non-finite at 5 | 1.4e+03 |
| full residual | floored norm | against Mach 0.3, y = 3.5 | 1 | 1 | 9.4e-01 | floor accept, 9.4e-01 | non-finite at 5 | 1.2e+00 |
| full residual | floored norm | entropy spot, conv. CFL 0.5 | 19 | 5 | 1.2e-02 | floor accept, 1.2e-02 | completed, rho err 2.7e-04 (frozen-floor reference 2.7e-04) | 1.2e-02 |
| full residual | floored norm | entropy spot, conv. CFL 1 | 1 | 4 | 1.5e-01 | floor accept, 1.5e-01 | non-finite at 11 | 1.9e+00 |
| full residual | floored norm | entropy spot, conv. CFL 2 | 1 | 1 | 9.3e-01 | floor accept, 9.3e-01 | non-finite at 4 | 9.3e-01 |
| frozen at u_n | production norm | wave at rest, y = 3.5 | 2 | 2 | 5.1e-02 | floor accept, 5.1e-02 | completed, ratio off 35% | 1.2e-01 |
| frozen at u_n | production norm | wave at rest, y = 7 | 1 | 2 | 4.0e-02 | floor accept, 4.0e-02 | non-finite at 6 | 5.7e-01 |
| frozen at u_n | production norm | wave at rest, y = 18 | 1 | 2 | 9.6e-02 | floor accept, 9.6e-02 | non-finite at 4 | 7.2e+00 |
| frozen at u_n | production norm | against Mach 0.3, y = 3.5 | 4 | 3 | 3.1e-02 | floor accept, 3.1e-02 | non-finite at 14 | 7.3e-02 |
| frozen at u_n | production norm | entropy spot, conv. CFL 2 | 1 | 2 | 5.6e-01 | floor accept, 5.6e-01 | non-finite at 9 | 5.6e-01 |
| linearised about u^P | production norm | wave at rest, y = 3.5 | 1 | 2 | 7.8e-03 | floor accept, 7.8e-03 | completed, ratio off 74% | 4.1e-01 |
| linearised about u^P | production norm | wave at rest, y = 7 | 1 | 2 | 2.4e-02 | floor accept, 2.4e-02 | non-finite at 8 | 4.6e-01 |
| linearised about u^P | production norm | wave at rest, y = 18 | 1 | 2 | 1.0e-01 | floor accept, 1.0e-01 | non-finite at 5 | 2.8e-01 |
| linearised about u^P | production norm | against Mach 0.3, y = 3.5 | 1 | 2 | 6.9e-02 | floor accept, 6.9e-02 | stopped by the driver: seeded amplitude grew > 1e3x at step 13 | 2.7e-01 |
| linearised about u^P | production norm | entropy spot, conv. CFL 2 | 1 | 2 | 4.5e-01 | floor accept, 4.5e-01 | non-finite at 9 | 7.6e-01 |
| full residual | production norm | wave at rest, y = 2 | 1 | 1 | 3.1e+00 | floor accept, 3.1e+00 | non-finite at 7 | 3.1e+00 |
| full residual | production norm | wave at rest, y = 3.5 | 1 | 1 | 5.8e+00 | floor accept, 5.8e+00 | non-finite at 4 | 5.8e+00 |
| full residual | production norm | wave at rest, y = 7 | 1 | 1 | 5.7e+01 | nonfinite, nan | non-finite at 1 | – |
| full residual | production norm | wave at rest, y = 18 | 1 | 1 | 3.5e+04 | nonfinite, nan | non-finite at 1 | – |
| full residual | production norm | against Mach 0.3, y = 1 | 6 | 2 | 5.7e-03 | floor accept, 5.7e-03 | non-finite at 16 | 7.2e+00 |
| full residual | production norm | against Mach 0.3, y = 2 | 1 | 1 | 9.6e+00 | floor accept, 9.6e+00 | non-finite at 8 | 9.6e+00 |
| full residual | production norm | against Mach 0.3, y = 3.5 | 1 | 1 | 8.4e+01 | nonfinite, nan | non-finite at 1 | – |
| full residual | production norm | entropy spot, conv. CFL 0.5 | 3 | 2 | 2.1e-02 | floor accept, 2.1e-02 | non-finite at 18 | 5.0e+00 |
| full residual | production norm | entropy spot, conv. CFL 1 | 1 | 8 | 8.4e-03 | floor accept, 8.4e-03 | non-finite at 2 | 8.4e-03 |
| full residual | production norm | entropy spot, conv. CFL 2 | 1 | 1 | 1.1e+00 | floor accept, 1.1e+00 | non-finite at 5 | 1.4e+00 |

Summary of the failure table (`code/B/classify_fail.py`, `results/B/classify_fail.json`):
- In 32 of 72 marches the ruled rule never failed. They are step-for-step identical to old S0: the same accepted
  ‖G‖/‖G0‖ and the same pass counts at every step (asserted).
- In the other 40 the ruled rule failed at some step. At that step old S0 accepted through its floor clause (35),
  accepted at the pass cap (1, at ‖G‖/‖G0‖ = 1.4e3) or went non-finite in the same step (4). Then:

  | what old S0 did next | marches | floor ‖G‖/‖G0‖ at the stall the ruled rule rejected |
  |---|---|---|
  | went non-finite | 33 | 5.7e-3 – 3.5e4 |
  | grew more than 1e3× and was stopped by the driver (step 13; per-step ratio 12.9 against a predicted 0.855) | 1 | 6.9e-2 |
  | finished 20 steps with the wrong decay (ratio 35%, 44%, 74% off the prediction) | 3 | 7.8e-3 – 1.4e-1 |
  | finished 20 steps with an accurate answer (false alarm) | 3 | 1.1e-3, 3.6e-3, 1.2e-2 |

  The three false alarms:
  - linearised about u^P, floored norm, spot at convective CFL 1: fails at step 15. Old S0's end ρ error is 3.2e-3,
    against 3.3e-3 for the frozen-at-u_n march.
  - full residual, floored norm, counter-flow y = 1: fails at step 6. Old S0's ratio is within 0.03% of the prediction.
  - full residual, floored norm, spot at convective CFL 0.5: fails at step 19. Old S0's ρ error is 2.7e-4, equal to the
    frozen-at-u_n march.

  All three cells already fail the E9 criterion because of capped steps, so no PASS is lost.
  The harmful and the harmless stalls overlap in size (harmful from 5.7e-3, harmless up to 1.2e-2): no threshold
  separates them on this sample. The ruled 1e-3 lies below every harmful stall, at the price of these three false
  alarms.
- Old S0's silent bad acceptances that the ruled rule now exposes:
  - frozen at u_n, production norm, rest y = 3.5: old S0 accepted floor steps up to 0.12 and grew 1.256 per step,
    against a predicted 0.930. E9 recorded this cell as "wall limit after 14 steps". The ruled rule fails at step 2.
  - linearised about u^P, rest y = 3.5: 1.339 per step (floored norm) and 1.62 (production norm), against 0.930.
  - linearised about u^P, production norm, counter-flow y = 3.5: old S0 accepted floor steps up to 0.27 and the
    seeded amplitude grew 12.9 per step (predicted 0.855) until the driver stopped it at 1e3× growth, step 13. E9
    recorded the same. The ruled rule fails at step 1.
  - frozen at u_n, floored norm, rest y = 7: the first 7 steps decay at the prediction (0.72863 over steps 6–7), all
    accepted by 1e-6 or at the pass cap. The ruled rule fails at step 8. Old S0 accepted floor stops from step 8 up
    to ‖G‖/‖G0‖ = 3.5 and went non-finite at step 14. E9 had stopped this cell at its wall limit after 4 steps.

**Consistency checks.**
- Old S0 in this code reproduces E9 Part F: identical PASS counts in all six comparisons, the same non-finite steps
  where E9 was not wall-limited (for example frozen at u_n, floored norm, rest y = 18 at step 3; full residual,
  floored norm, spot at CFL 1 at step 11), and ratios equal to 5–6 digits (rest y = 2: 0.98889 against E9's 0.988885).
- Passing cells under the ruled rule are step-for-step identical to old S0 (asserted in `classify_fail.py`, above).
- Ratio against the linear prediction, on every wave march that completed 20 steps (both norms, all forms): at rest
  2.6e-7 – 1.1e-5 relative; counter-flow y = 1: 2.8e-4; counter-flow y = 2: 1.1% (0.97131 against 0.96079). The
  counter-flow gap is U5, owned by PART_C; it is identical under both rules and in all forms.
- Independent code path: PART_A's frozen-at-u_n floored-norm production marches give the same status, steps and PASS
  on all 12 cells (B5).

**Cost.** On passing cells the ruled rule costs exactly what old S0 costs (same steps). f-equivalents per step, over
the marches that complete 20 steps: frozen at u_n 23–448 (floored norm) and 25–410 (production norm); linearised about
u^P 23–299 and 24–301; full residual 640–1771 and 796–1801. Wall time of the whole baseline: 1.5 h (floored norm,
three forms) and 0.4 h (production norm). On failing cells the ruled rule stops at the failure instead of running up
to 20 more capped steps.

10. **Verdict.**
   - The ruled rule changes **no PASS count** of E9 Part F: 8 / 6 / 0 (floored norm) and 7 / 6 / 0 (production norm).
     Every verdict built on the passing cells stands, number for number.
   - It turns every silent floor acceptance into a visible failure, at a definite step. Of 40 failures, 37 were
     followed under the old rule by a non-finite march (33), a 1e3× growth (1) or a wrong decay rate (3). 3 were false alarms, in cells that fail
     the criterion anyway.
   - E9 statuses of the failing cells change wording only. "Non-finite at step k", "wall limit" or a silently wrong
     "ok" becomes "stop-rule failure at step j", with j ≤ k, mostly j = 1.
   - The ruled rule still accepts pass-cap steps silently (B4).

---

## B3. Baseline on the smooth order problems

1. **Task name.** Ruled stop rule on the order problems of E9 Part G, production tolerances.
2. **Plain English.** Smooth problems where the scheme's convergence order is known (E9 Part G, with tight solves).
   We march them at Δt = M·h, M = 1, 2, 4, 8, with production tolerances and both rules, and compare the global error.
3. **Goal.** Does the ruled rule fail steps on smooth problems, and does it change the error or the order?
4. **Scheme.** As B2 (relaxed weights, sound in L, production tolerances, three residual forms, two norms).
5. **Test problems** (`partG_order.py` set-up, copied in `march_rules.main_order`):
   - smooth sound wave: ρ, u and p each perturbed by a·cos(4πx), a = 1e-2 (a right-going sound wave, two
     wavelengths on N = 64, Δx = 1/64), background at rest;
   - entropy spot: amplitude 0.2, width 0.05, Mach 0.3, N = 128 (Δx = 1/128).
6. **Δt and run record.**
   - Wave: h = 0.5Δx/c; Δt = M·h; acoustic CFL 0.5M; y = 0.098M (32 cells per wavelength); Δt/h_RK3 = 0.567M with
     h_RK3 = 0.9Δx/1.02. T = 64h = 0.5.
   - Spot: h = 0.125Δx/0.3; convective CFL 0.125M; acoustic CFL 0.417M; Δt/h_RK3 = 0.602M (max |u| + c = 1.3). T = 64h = 0.2083.
   - The march starts at t₀ = 0 with u₁ from RK3 (CFL 0.1) at Δt and runs T/Δt − 1 = 63, 31, 15, 7 steps to T.
   - Why: check that the ruled rule does not damage smooth, well-resolved marches. What it does: both rules on shared
     histories, global error at T. Criterion: same global error as old S0, no failure. Result: below.
7. **Comparison methods.** Old S0 on the same histories. E9 Part G (tight solves, same problems) for the error values.
   Reference: RK3 at CFL 0.1 with full WENO5-Z, global error ‖u − u_ref‖/‖u_ref − u_bg‖ at T.
8. **Measurement.** Population: all steps of each march. Clause counts, failures, max accepted ‖G‖/‖G0‖, global
   error, f-equivalents per step.
9. **Full tables** (`results/B/order_<problem>_<form>_<norm>_base.json`):

#### Smooth order problems (production tolerances; global error at T = 64h vs RK3 CFL 0.1)


##### sound wave (2 wavelengths, amplitude 1e-2, N = 64), floored norm

| form | M | Δt | steps | ruled: outcome | accepted | by 1e-6 | by floor | at pass cap | failed by rule | max accepted ‖G‖/‖G0‖ | global err | f-equiv/step | old S0: outcome | S0 global err | S0 1e-6/floor/cap | S0 max ‖G‖/‖G0‖ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen at u_n | 1 | 7.812e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 9.3e-07 | 2.493e-06 | 18 | ok | 2.493e-06 | 63/0/0 | 9.3e-07 |
| frozen at u_n | 2 | 1.562e-02 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 8.5e-07 | 9.042e-06 | 23 | ok | 9.042e-06 | 31/0/0 | 8.5e-07 |
| frozen at u_n | 4 | 3.125e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 5.8e-08 | 1.594e-04 | 48 | ok | 1.594e-04 | 15/0/0 | 5.8e-08 |
| frozen at u_n | 8 | 6.250e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 3.4e-07 | 2.827e-03 | 105 | ok | 2.827e-03 | 7/0/0 | 3.4e-07 |
| linearised about u^P | 1 | 7.812e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 3.6e-07 | 2.264e-05 | 19 | ok | 2.264e-05 | 63/0/0 | 3.6e-07 |
| linearised about u^P | 2 | 1.562e-02 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 5.3e-07 | 1.252e-05 | 23 | ok | 1.252e-05 | 31/0/0 | 5.3e-07 |
| linearised about u^P | 4 | 3.125e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 7.2e-07 | 2.087e-04 | 32 | ok | 2.087e-04 | 15/0/0 | 7.2e-07 |
| linearised about u^P | 8 | 6.250e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 9.4e-07 | 3.184e-03 | 80 | ok | 3.184e-03 | 7/0/0 | 9.4e-07 |
| full residual | 1 | 7.812e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 9.7e-07 | 2.717e-06 | 44 | ok | 2.717e-06 | 63/0/0 | 9.7e-07 |
| full residual | 2 | 1.562e-02 | 31 | ok | 31 | 30 | 1 | 0 | 0 | 1.4e-04 | 8.579e-06 | 124 | ok | 8.579e-06 | 30/1/0 | 1.4e-04 |
| full residual | 4 | 3.125e-02 | 15 | **rule FAIL at step 3** | 2 | 1 | 0 | 1 | 1 (step 3) | 1.1e-06 | – | 214 | ok | 1.708e-04 | 6/5/4 | 2.8e-02 |
| full residual | 8 | 6.250e-02 | 7 | ok | 7 | 6 | 1 | 0 | 0 | 1.8e-03 | 2.827e-03 | 471 | ok | 2.827e-03 | 6/1/0 | 1.8e-03 |

##### entropy spot (amplitude 0.2, width 0.05, Mach 0.3, N = 128), floored norm

| form | M | Δt | steps | ruled: outcome | accepted | by 1e-6 | by floor | at pass cap | failed by rule | max accepted ‖G‖/‖G0‖ | global err | f-equiv/step | old S0: outcome | S0 global err | S0 1e-6/floor/cap | S0 max ‖G‖/‖G0‖ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen at u_n | 1 | 3.255e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 3.3e-07 | 1.275e-06 | 25 | ok | 1.275e-06 | 63/0/0 | 3.3e-07 |
| frozen at u_n | 2 | 6.510e-03 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 9.8e-07 | 6.762e-06 | 31 | ok | 6.762e-06 | 31/0/0 | 9.8e-07 |
| frozen at u_n | 4 | 1.302e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 5.2e-08 | 1.045e-04 | 99 | ok | 1.045e-04 | 15/0/0 | 5.2e-08 |
| frozen at u_n | 8 | 2.604e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 7.8e-07 | 1.542e-03 | 462 | ok | 1.542e-03 | 7/0/0 | 7.8e-07 |
| linearised about u^P | 1 | 3.255e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 6.4e-08 | 6.104e-07 | 25 | ok | 6.104e-07 | 63/0/0 | 6.4e-08 |
| linearised about u^P | 2 | 6.510e-03 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 5.3e-07 | 8.125e-06 | 29 | ok | 8.125e-06 | 31/0/0 | 5.3e-07 |
| linearised about u^P | 4 | 1.302e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 9.2e-07 | 1.114e-04 | 68 | ok | 1.114e-04 | 15/0/0 | 9.2e-07 |
| linearised about u^P | 8 | 2.604e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 9.8e-07 | 1.543e-03 | 263 | ok | 1.543e-03 | 7/0/0 | 9.8e-07 |
| full residual | 1 | 3.255e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 8.4e-07 | 4.256e-07 | 158 | ok | 4.256e-07 | 63/0/0 | 8.4e-07 |
| full residual | 2 | 6.510e-03 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 1.0e-06 | 6.718e-06 | 1228 | ok | 6.718e-06 | 31/0/0 | 1.0e-06 |
| full residual | 4 | 1.302e-02 | 15 | **rule FAIL at step 3** | 2 | 0 | 1 | 1 | 1 (step 3) | 8.3e-06 | – | 2340 | non-finite at step 11 | – | 0/9/1 | 1.9e+00 |
| full residual | 8 | 2.604e-02 | 7 | **rule FAIL at step 1** | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | ok | 3.745e-01 | 0/7/0 | 2.8e+00 |

##### sound wave (2 wavelengths, amplitude 1e-2, N = 64), production norm

| form | M | Δt | steps | ruled: outcome | accepted | by 1e-6 | by floor | at pass cap | failed by rule | max accepted ‖G‖/‖G0‖ | global err | f-equiv/step | old S0: outcome | S0 global err | S0 1e-6/floor/cap | S0 max ‖G‖/‖G0‖ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen at u_n | 1 | 7.812e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 2.0e-07 | 2.427e-06 | 21 | ok | 2.427e-06 | 63/0/0 | 2.0e-07 |
| frozen at u_n | 2 | 1.562e-02 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 9.5e-07 | 9.042e-06 | 24 | ok | 9.042e-06 | 31/0/0 | 9.5e-07 |
| frozen at u_n | 4 | 3.125e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 8.0e-08 | 1.594e-04 | 46 | ok | 1.594e-04 | 15/0/0 | 8.0e-08 |
| frozen at u_n | 8 | 6.250e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 2.4e-07 | 2.827e-03 | 108 | ok | 2.827e-03 | 7/0/0 | 2.4e-07 |
| linearised about u^P | 1 | 7.812e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 2.5e-08 | 2.264e-05 | 21 | ok | 2.264e-05 | 63/0/0 | 2.5e-08 |
| linearised about u^P | 2 | 1.562e-02 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 7.4e-07 | 1.252e-05 | 23 | ok | 1.252e-05 | 31/0/0 | 7.4e-07 |
| linearised about u^P | 4 | 3.125e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 7.1e-07 | 2.087e-04 | 32 | ok | 2.087e-04 | 15/0/0 | 7.1e-07 |
| linearised about u^P | 8 | 6.250e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 8.9e-07 | 3.185e-03 | 71 | ok | 3.185e-03 | 7/0/0 | 8.9e-07 |
| full residual | 1 | 7.812e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 9.9e-07 | 2.717e-06 | 67 | ok | 2.717e-06 | 63/0/0 | 9.9e-07 |
| full residual | 2 | 1.562e-02 | 31 | ok | 31 | 30 | 1 | 0 | 0 | 1.4e-04 | 8.580e-06 | 145 | ok | 8.580e-06 | 30/1/0 | 1.4e-04 |
| full residual | 4 | 3.125e-02 | 15 | **rule FAIL at step 3** | 2 | 1 | 0 | 1 | 1 (step 3) | 1.4e-06 | – | 338 | ok | 1.718e-04 | 6/5/4 | 3.1e-02 |
| full residual | 8 | 6.250e-02 | 7 | ok | 7 | 6 | 1 | 0 | 0 | 7.9e-04 | 2.827e-03 | 447 | ok | 2.827e-03 | 6/1/0 | 7.9e-04 |

##### entropy spot (amplitude 0.2, width 0.05, Mach 0.3, N = 128), production norm

| form | M | Δt | steps | ruled: outcome | accepted | by 1e-6 | by floor | at pass cap | failed by rule | max accepted ‖G‖/‖G0‖ | global err | f-equiv/step | old S0: outcome | S0 global err | S0 1e-6/floor/cap | S0 max ‖G‖/‖G0‖ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| frozen at u_n | 1 | 3.255e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 4.9e-07 | 1.275e-06 | 25 | ok | 1.275e-06 | 63/0/0 | 4.9e-07 |
| frozen at u_n | 2 | 6.510e-03 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 8.1e-07 | 6.762e-06 | 31 | ok | 6.762e-06 | 31/0/0 | 8.1e-07 |
| frozen at u_n | 4 | 1.302e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 6.6e-08 | 1.045e-04 | 99 | ok | 1.045e-04 | 15/0/0 | 6.6e-08 |
| frozen at u_n | 8 | 2.604e-02 | 7 | ok | 7 | 6 | 1 | 0 | 0 | 1.5e-06 | 1.542e-03 | 470 | ok | 1.542e-03 | 6/1/0 | 1.5e-06 |
| linearised about u^P | 1 | 3.255e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 3.8e-08 | 6.104e-07 | 25 | ok | 6.104e-07 | 63/0/0 | 3.8e-08 |
| linearised about u^P | 2 | 6.510e-03 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 6.0e-07 | 8.123e-06 | 29 | ok | 8.123e-06 | 31/0/0 | 6.0e-07 |
| linearised about u^P | 4 | 1.302e-02 | 15 | ok | 15 | 15 | 0 | 0 | 0 | 8.3e-07 | 1.114e-04 | 70 | ok | 1.114e-04 | 15/0/0 | 8.3e-07 |
| linearised about u^P | 8 | 2.604e-02 | 7 | ok | 7 | 7 | 0 | 0 | 0 | 9.6e-07 | 1.548e-03 | 266 | ok | 1.548e-03 | 7/0/0 | 9.6e-07 |
| full residual | 1 | 3.255e-03 | 63 | ok | 63 | 63 | 0 | 0 | 0 | 9.8e-07 | 4.256e-07 | 157 | ok | 4.256e-07 | 63/0/0 | 9.8e-07 |
| full residual | 2 | 6.510e-03 | 31 | ok | 31 | 31 | 0 | 0 | 0 | 9.2e-07 | 6.718e-06 | 1259 | ok | 6.718e-06 | 31/0/0 | 9.2e-07 |
| full residual | 4 | 1.302e-02 | 15 | **rule FAIL at step 3** | 2 | 0 | 0 | 2 | 1 (step 3) | 3.1e-06 | – | 2226 | non-finite at step 11 | – | 0/8/2 | 4.1e+00 |
| full residual | 8 | 2.604e-02 | 7 | **rule FAIL at step 1** | 0 | 0 | 0 | 0 | 1 (step 1) | – | – | – | non-finite at step 2 | – | 0/1/0 | 1.0e-02 |

   Per-step detail of the failures (`code/B/order_detail.py`, `results/B/order_detail.json`): (population: every step of the three marches; error = ‖u − u_RK3(t)‖/‖u_RK3(t) − u_bg‖ at that step)
   - Wave, full residual, floored norm, M = 4: steps 1–2 are shared (1e-6 stop at 4.9e-7; pass-cap acceptance at
     1.1e-6). At step 3, pass 2 stalls with floor ‖G‖/‖G0‖ = 9.0e-3 and the ruled rule fails. Old S0 accepts it and
     goes on: 6 more floor acceptances (up to 2.8e-2) and 4 pass-cap acceptances (up to 3.0e-5) in 15 steps. Its
     error grows smoothly, from 4.5e-5 at step 3 to 1.7e-4 at step 15, with no jump at any accepted stall. The stall
     is the full residual's FD round-off floor, not a bad iterate: a false alarm.
   - Spot, full residual, floored norm, M = 4: steps 1–2 shared (floor acceptance at 8.3e-6, pass-cap acceptance at
     3.6e-6). Step 3 stalls at 2.1e-2: the ruled rule fails. Old S0 accepts it (error 8.5e-5, still fine), then at
     step 4 accepts a "floor" of 1.9‖G0‖ (its first pass is worse than G0): the error jumps to 1.4e-3, then 1.3e-2 …
     8.5e-2, and step 11 is non-finite. The harm came one step after the step the ruled rule rejected, through old
     S0's G0-in-the-floor defect.
   - Spot, full residual, floored norm, M = 8: step 1 stalls at pass 5 with floor 5.0e-2: the ruled rule fails. Old S0
     accepts it (error 9.6e-4 after one step, against 1.5e-3 at T for the frozen form), then accepts 1.9, 1.1, 2.8,
     1.5, 1.9, 2.1‖G0‖ at pass 1–2 of every step: the error doubles every step, to 0.37 at T. A silent wrong answer.

   Consistency with E9 Part G (tight solves): frozen at u_n, wave, 2.49e-6 / 9.04e-6 / 1.59e-4 / 2.83e-3 here against
   2.42e-6 / 9.04e-6 / 1.59e-4 / 2.83e-3; spot 1.27e-6 / 6.76e-6 / 1.05e-4 / 1.54e-3, equal to E9's to 3 digits.
   Global slopes (frozen at u_n, floored norm): wave 1.9 / 4.1 / 4.2, spot 2.4 / 3.9 / 3.9 (M = 1→2, 2→4, 4→8), as
   in E9 (the M = 1 wave error sits at the reference's own error, 1.75e-6).
   Full residual: wave 2.72e-6 / 8.58e-6 / (old S0 1.71e-4) / 2.83e-3 here against E9's tight 2.72e-6 / 8.79e-6 /
   1.60e-4 / 2.83e-3. So old S0's completed M = 4 wave march, which the ruled rule fails, has a global error 7% above
   the tightly solved one. Spot, full residual: E9's tight solves complete M = 4 (1.05e-4) and go non-finite at M = 8
   step 2; here, with production tolerances, the ruled rule fails M = 4 at step 3 (old S0: non-finite at step 11) and
   M = 8 at step 1 (old S0: non-finite at step 2 with the production norm, as E9; with the floored norm old S0 finished
   with a global error of 0.374, against 1.54e-3 for the frozen form — a silent wrong answer).
10. **Verdict.**
   - Frozen at u_n and linearised about u^P, both norms, both problems, every M (32 marches): the ruled rule is
     identical to old S0. Every step met 1e-6, except one floor acceptance at ‖G‖/‖G0‖ = 1.5e-6 (spot, frozen at u_n,
     production norm, M = 8). The rule costs nothing in accuracy, order or cost.
   - Full residual (16 marches): identical in 10. It fails 6: spot M = 4 (both norms) and M = 8 (both norms), where
     old S0 went non-finite or (once) silently produced an error 240× too large; and the wave at M = 4 (both norms),
     where old S0 finished with an error 7% above the tight value: a false alarm on a smooth problem, or at best a
     strict call. The full residual's stall floor is the FD-slope round-off of E9 Part G; the ruled rule makes it
     visible.

---

## B4. The gap the ruling leaves open: silent pass-cap acceptance

1. **Task name.** What pass-cap acceptances did under the ruled rule, and what they could do.
2. **Plain English.** The ruling bounds the floor clause. It does not touch the pass cap: after 10 passes without a
   stop, the last iterate is accepted, whatever its ‖G‖. We list every such acceptance, compare the capped marches
   with uncapped marches of the same cell, and show with the shared rule code the two ways a pass-cap acceptance can
   carry a large residual.
3. **Goal.** Evidence for a ruling on the pass cap (the rule itself is not changed here).
4. **Scheme.** As B2/B3 (read from their records). Rule code `code/tools/stop_rule.RulingRule`, unchanged, and the
   base step `c4_step.Step1D.run`, which returns the last pass's iterate with status "not_converged" at the cap.
5–7. **Cases, Δt, comparison.** All 72 cell marches and 48 order marches of B2/B3. For each cell march with
   pass-cap acceptances (all are full-residual marches, plus one frozen-at-u_n march): the frozen-at-u_n and the
   linearised marches of the same cell, whose steps met 1e-6 and had no capped pass; the linear prediction.
8. **Measurement.** ‖G‖/‖G0‖ at each pass-cap acceptance; per step, the scheme error of the capped march against the
   uncapped ones; seeded-mode amplitude and decay ratio against the prediction; cost per capped step.
9. **Results** (`code/B/cap_evidence.py`, `results/B/cap_evidence.json`).
   - Pass-cap acceptances under the ruled rule: 38 steps in 6 cell marches, ‖G‖/‖G0‖ = 1.0e-6 – 3.8e-4; 5 steps in
     4 order marches (full residual, M = 4, all before that march's failure), each ≤ 8.3e-6 (the largest accepted
     ‖G‖/‖G0‖ of those marches). None above 1e-3.

     | march | pass-cap acceptances (‖G‖/‖G0‖) | effect on the answer | cost of a capped step |
     |---|---|---|---|
     | full residual, floored norm, wave at rest, y = 1 (20 steps, all capped) | 8 (1.1e-6 – 1.0e-5) | decay ratio within 6.4e-7 of the prediction; amplitude within 1.2e-5 (relative) of the linearised march at every step; scheme error within 1.3% of the frozen-at-u_n march, a difference already present at step 1, where both start from the same history (scheme difference, not solver error) | 2046 f-equiv. against 32 for the linearised march |
     | full residual, production norm, wave at rest, y = 1 | 9 (1.0e-6 – 1.1e-5) | ratio within 6.3e-7; amplitude within 1.1e-5 | 2034 against 30 |
     | full residual, floored norm, counter-flow y = 1 (fails at step 6) | 2 (1.2e-6, 2.1e-6) | scheme error within 0.14% of the frozen march | 2072 against 66 |
     | full residual, production norm, counter-flow y = 1 (fails at step 6) | 2 (1.1e-5, 1.1e-6) | within 0.15% | 2132 against 66 |
     | full residual, floored norm, spot at convective CFL 0.5 (fails at step 19) | 15 (2.1e-6 – 3.8e-4) | scheme error within 0.7% of the frozen-at-u_n march over all 18 steps (the linearised march itself differs from the frozen one by up to 7%) | 2227 against 68 |
     | frozen at u_n, floored norm, wave at rest, y = 7 (fails at step 8) | 2 (3.2e-6, 1.3e-5) | decay ratio over steps 6–7 equals the prediction (0.72863) | 1652 per step (all steps capped) |

   - Synthetic sequences of ‖G_k‖/‖G0‖ fed to `RulingRule` (the shared code, unchanged):

     | sequence | outcome |
     |---|---|
     | 0.89^k, k = 1..10 (each pass reduces G by 11%, so never a stall) | no stop; the driver accepts pass 10 at ‖G‖/‖G0‖ = 0.31 |
     | 1e-2, 1e-4, 1.14e-4 (normal stall) | floor 1e-4, accepted at pass 3 by the floor clause |
     | 1e-2, 1e-4, 2e-3, 5e-3, 2e-2, 8e-2, 0.3, 1, 3, 10 (stall at pass 3 with floor 1e-4 ≤ 1e-3, then divergence) | no stop (every later pass is above 10·floor); the driver accepts pass 10 at ‖G‖/‖G0‖ = 10 |

     So under the ruling a pass-cap acceptance is bounded by nothing: up to 0.9¹⁰ = 0.35‖G0‖ on a slow monotone
     sequence, and without bound after a stall followed by divergence. Old S0 had a real example of the second
     kind: full residual, floored norm, counter-flow y = 2, step 1, accepted at the pass cap with ‖G‖/‖G0‖ = 1.4e3
     (non-finite at step 5). The ruled rule failed that step at pass 1 (first pass 12.6‖G0‖), so the example does
     not occur under the ruling.
10. **Verdict.** In every measured case the pass-cap acceptances under the ruled rule were harmless to the answer
    (‖G‖/‖G0‖ ≤ 3.8e-4; decay, amplitude and scheme error unchanged to the stated precision). They are expensive
    (30–60× the f-evaluations of an uncapped step of another form). The danger is structural, not observed: the rule
    puts no bound on ‖G‖ at the pass cap, and the driver keeps the last iterate, not the best one. See "Rulings needed".

---

## B5. The ruled rule in other parts' marches

### B5a. Cross-check with PART_A (independent code path)

PART_A's production marches of the frozen-at-u_n residual with the floored norm and the ruled rule
(`results/A/prod/R1.json`, PART_A's own driver) against B2's frozen-at-u_n floored-norm baseline, cell by cell
(`code/B/xcheck_other_parts.py`, `results/B/xcheck_other_parts.json`):
- all 12 cells: the same status, the same number of steps, the same failing step (rest y = 7 at step 8; rest y = 18,
  counter-flow y = 3.5, spot CFL 2 at step 1) and the same PASS;
- decay ratios equal to 1e-13 – 1.4e-8 relative on the passing waves, 5.7e-6 on rest y = 7;
- f-equivalents per step equal within 1–2 (PART_A also counts the weight capture).
One difference in the clause counts, at rest y = 7 (steps 1–7): here 5 by 1e-6 + 2 at the pass cap; PART_A 6 by
1e-6 + 1 by the floor. Both end at step 8 with a floor failure (see "Unreconciled").

Across PART_A's ten remedies (16 cells each, ruled rule): 4–16 cells per remedy end in a rule failure; floor
acceptances are 0–9 per remedy, pass-cap acceptances 0–4. PART_A's pass/fail table counts a rule failure as a fail.

### B5b. The ruled rule on the stiff-heat marches of PART_E

PART_E's marches (`results/E/march_<problem>_<arm>.json`, snapshot 2026-10-08 ~16:50: 74 marches, 7865 steps; the
sound-wave, entropy-spot and pulse problems with heat conduction, N = 128, M = Δt/h_RK3 from 4 to 256):
- 47 marches reach T_end; 27 end in a rule failure; none goes non-finite (the rule always fails first).
- 168 floor acceptances, all at ‖G‖/‖G0‖ ≤ 8.2e-4; 4 pass-cap acceptances, all at ≤ 4.5e-6.
- The floor ‖G‖/‖G0‖ that failed each march, as a multiple of the 1e-3 threshold: 1.40, 1.71, 1.85, 1.95, 2.06, 4.8,
  4.8, 5.8, 6.1, 7.4, 7.7, 8.6, 8.6, 14.5, 16.2, 18.3, 18.5, 22.7, 25.1, 32.3, 32.3, 64.8, 165, 203, 303, 394, 1803.
  Five failures are within 2.1× of the threshold:
  - sound wave with heat, sound in L as specified (relaxed weights, frozen at u_n, floored norm, elimination heat
    factor), M = 8: step 36, floor 1.95e-3;
  - the same with the exact sound-in-L factor, M = 8: step 35, 1.85e-3;
  - sound wave with heat, heat-only production step, M = 32: step 1, 2.06e-3;
  - sound in L with the exact factor and option-B weights, M = 64: step 1, 1.40e-3;
  - sound in L with the exact factor and PART_C's steady-state-preserving (q ≡ 0) weights, M = 64: step 1, 1.71e-3.
  PART_E's own diagnosis of the two M = 8 failures: a real growth of the march (‖G0‖ ×1.7 per step from step 30,
  grid-scale energy share 0.35 → 0.98), not a solver artefact.

### B5c. Threshold-sensitivity probe on the marginal stiff-heat failures

1. **Task name.** Threshold-sensitivity probe of the ruled rule on PART_E's five marginal failures.
2. **Plain English.** Five PART_E marches failed with a stall floor only 1.4–2.1× above the 1e-3 threshold. We rerun
   them with the threshold at 1e-2, everything else identical, to see whether the march would then have been fine
   (the failure was a false alarm) or failed or blown up anyway (a true alarm). This is a diagnostic, not a change of
   the rule: the ruled rule stays 1e-3.
3. **Goal.** Is 1e-3 too tight on stiff-heat marches?
4. **Scheme.** PART_E's steps, imported read-only from `code/E/` (`e4_march.run_arm`, `stepE`, `problems`; sha256
   prefixes at run time: e4_march a61c0144, stepE aa7f4004, problems fe9c2c25). Only the module constant
   `stop_rule.FLOOR_ACCEPT_MAX` is changed, in memory (code `code/B/threshold_probe_E.py`, output
   `results/B/threshold_probe_E.json`). Arms, in words: heat-only production step (full residual, production norm,
   heat preconditioner); sound in L as specified (relaxed weights, frozen at u_n, floored norm, elimination factor
   with the symmetrised heat term); sound in L with the exact factor; the same with option-B weights; the same with
   PART_C's steady-state-preserving (q ≡ 0) weights.
5. **Test problem.** PART_E's sound wave at rest with uniform heat conduction (heat binds h_RK3 by a factor 30),
   N = 128, Δx = 1/128, T_end = 0.25; reference RK3 at h_RK3/2 (self-error 2.8e-7).
6. **Δt and run record.** h_RK3 = 2.343e-4. M = Δt/h_RK3 = 8 (Δt = 1.880e-3, acoustic CFL 0.24, 132 steps),
   32 (Δt = 7.58e-3, CFL 0.97, 32 steps), 64 (Δt = 1.47e-2, CFL 1.88, 16 steps); t₀ = Δt after one RK3 start step,
   to T_end. Why: five failures within 2.1× of the threshold. What it does: reruns each march with threshold 1e-2,
   plus one control at 1e-3. Criterion: PART_E's "stable" (T_end reached, no rule failure, no capped step, error
   ≤ 0.1). Run 2026-10-08 17:16–17:20, slot B_probe.
7. **Comparison.** PART_E's own marches at the same M (threshold 1e-3) and at M/2.
8. **Measurement.** Status, steps, stop clauses and the ‖G‖/‖G0‖ of every stop other than 1e-6, end error.
9. **Results.**

   | march | M (acoustic CFL) | threshold 1e-3 (PART_E; control rerun) | threshold 1e-2 (probe) | end error: probe; PART_E at M/2 | reading |
   |---|---|---|---|---|---|
   | sound in L, exact factor, option-B weights | 64 (1.88) | fails at step 1, floor 1.40e-3 (control rerun identical) | 16/16 steps, 1 floor acceptance (step 1, ‖G‖/‖G0‖ 2.0e-3), no capped step: **stable** | 3.17e-4; 6.0e-5 at M = 32 | false alarm |
   | sound in L, exact factor, q ≡ 0 weights | 64 (1.88) | fails at step 1, floor 1.71e-3 | 16/16, 3 floor acceptances (2.0e-3, 1.0e-3, 9.9e-4), no capped step: **stable** | 3.20e-4; 6.1e-5 at M = 32 | false alarm |
   | heat-only production step | 32 (0.97) | fails at step 1, floor 2.06e-3 | floor acceptances at steps 1–2 (2.1e-3, 7.5e-3), then fails at step 3 with floor 0.104; 3 capped steps | – | true alarm |
   | sound in L as specified | 8 (0.24) | fails at step 36, floor 1.95e-3 | accepts step 36, fails at step 38, floor 1.46e-2 | – | true alarm (PART_E: real growth ×1.7 per step) |
   | sound in L, exact factor | 8 (0.24) | fails at step 35, floor 1.85e-3 | accepts steps 35, 36, 38, 39 (up to 8.2e-3), fails at step 40, floor 2.15e-2 | – | true alarm |

   Consistency: the 1e-3 control reproduces PART_E's march exactly (failure at step 1, same floor). The two recovered
   marches end with errors 3.2e-4, 5× those at M = 32 (PART_E's errors double per doubling of M from 4 to 32:
   7.7e-6 → 6.0e-5), far below the 0.1 bound.
10. **Verdict.** Of the five marginal failures, two are false alarms. With a 10× looser threshold, sound in L with
    the exact factor (option-B weights, and q ≡ 0 weights) completes M = 64 (acoustic CFL 1.88) with error 3.2e-4 and
    no capped step. Under the ruled 1e-3 their largest stable Δt is M = 32: the threshold, not the scheme, sets it.
    The other three are true alarms; the looser threshold only delays the failure by 2–5 steps. So the 1e-3
    threshold bites at the margin of stiff-heat marches, exactly where PART_E measures the largest stable Δt.

---

## B-U7. What the two "converged step" counts of E9 Part A2 count

1. **Task name.** Recount of the strict and the "met the 1e-6 stop" step counts in E9 Part A2, from the raw entries.
2. **Plain English.** E9 Part A2 gives two counts of good steps per GPU wave cell. The "strict" count (table 1a) was
   described as the tighter one. On some cells it is larger than the looser count (table 1b). We read the code that sets
   each flag and recounted both from the entry JSON files.
3. **Goal.** Say exactly what each count counts, and resolve the contradiction.
4. **Scheme.** Not run. Read-only recount of `E9_sound_in_L/results/partA/entries/A1__n*__y*.json` (production caps)
   and `results/partA_diag/entries/D__diag__n*__y*.json` (diagnostic caps). Code: `code/B/u7_recount.py`.
5. **Test problem.** The GPU seeded sound waves (4, 8, 16 cells per wavelength), as in E9 Part A2.
6. **Δt and run record.** No new march: a recount of E9's GPU marches. Their record, from E9 Part A / A2:
   - case: uniform gas at rest (means of the Taylor–Green 64³ state, κ₀ = 0) on a 64³ grid, one seeded sound wave at
     4, 8 or 16 cells per wavelength; scheme: the GPU sound-in-L step (option-B weights, full residual, production
     norm), solver steps as digest "Solver steps", old stop rule (pre-ruling);
   - Δt = M·h_RK3 with h_RK3 = 1.4316e-2 = 0.9Δx/c_max; acoustic CFL = 0.8999·M; y = M·y₁ with y₁ = 1.26540 (4 cells),
     0.70541 (8 cells), 0.35337 (16 cells). Cells: 4 cells y = 0.5, 1, 1.5, 2 (M = 0.395, 0.790, 1.185, 1.581);
     8 cells y = 1, 2, 3 (M = 1.418, 2.835, 4.253); 16 cells y = 0.5, 1, 1.5, 2 (M = 1.415, 2.830, 4.245, 5.660);
   - t₀ = 0 → T = 20Δt, 20 steps, production caps (10 passes / 100 inner) and diagnostic caps, as two runs;
   - why (here): the strict count exceeded the looser count (U7); what the recount does: re-derives both flags per
     step from the entry JSON; criterion: the recomputed counts and ratios must equal E9's tables exactly, and each
     flag must equal its definition at every step (asserted); result: below.
7. **Comparison.** The tables 1a and 1b printed in `E9_partA2.md`.
8. **Measurement.** Counts and mean amplitude ratios (rule of `e9aD_tables.conv_stats`: ratio of step k = a_k / a_{k−1},
   averaged over the steps in the set).

   Definitions found in the code:
   - Strict (1a) = the `converged` flag of `e8_worker.py:296`: status ok **and** not capped **and** not stalled.
     "Stalled" (`e8_step.py:91`) = the step stopped on the 10·floor clause **with floor > 1e-4‖G0‖**.
     So the strict set **includes** every 10·floor acceptance with floor ≤ 1e-4‖G0‖ (‖G‖/‖G0‖ up to 1e-4 × 10),
     and it **excludes** any step with a capped pass, even if it then met 1e-6.
   - 1b = `stop_fired == "S0_rel1e-6"`, whether or not a pass hit the cap.
   - Neither set contains the other. The report's sentence "converged means status ok and no cap hit on any pass"
     leaves out the "not stalled" clause, and with it the floor acceptances.

9. **Full table** (recomputed; every count and ratio equals the E9 tables):

   | cells/λ | y | caps | strict: n (ratio) | 1b: n (ratio) | strict split: 1e-6 stops / floor stops | largest ‖G‖/‖G0‖ of a strict floor stop | 1b steps that had a capped pass |
   |---|---|---|---|---|---|---|---|
   | 4 | 0.5 | production | 16 (0.9327) | 15 (0.9323) | 15 / 1 | 3.2e-5 | 0 |
   | 4 | 0.5 | diagnostic | 18 (0.9332) | 17 (0.9329) | 17 / 1 | 3.2e-5 | 0 |
   | 4 | 1 | production | 4 (0.8484) | 4 (0.8484) | 4 / 0 | – | 0 |
   | 4 | 1 | diagnostic | 12 (0.8554) | 12 (0.8554) | 12 / 0 | – | 0 |
   | 4 | 1.5 | production | 8 (0.8460) | 2 (0.8575) | 1 / 7 | 1.1e-5 | 1 |
   | 4 | 1.5 | diagnostic | 7 (0.8336) | 5 (0.8425) | 4 / 3 | 1.9e-5 | 1 |
   | 4 | 2 | production | 0 | 0 | 0 / 0 | – | 0 |
   | 4 | 2 | diagnostic | 0 | 2 (0.8059) | 0 / 0 | – | 2 |
   | 16 | 0.5 | production | 8 (0.9999) | 16 (0.9999) | 8 / 0 | – | 8 |
   | 16 | 0.5 | diagnostic | 8 (0.9999) | 16 (0.9999) | 7 / 1 | 7.0e-6 | 9 |
   | 16 | 1 | production | 0 | 11 (0.9994) | 0 / 0 | – | 11 |
   | 16 | 1 | diagnostic | 0 | 11 (0.9994) | 0 / 0 | – | 11 |
   | 16 | 1.5 | production | 0 | 6 (0.9950) | 0 / 0 | – | 6 |
   | 16 | 1.5 | diagnostic | 0 | 5 (0.9950) | 0 / 0 | – | 5 |
   | 16 | 2 | production | 0 | 0 | 0 / 0 | – | 0 |
   | 16 | 2 | diagnostic | 0 | 6 (0.9787) | 0 / 0 | – | 6 |
   | 8 | 1 | production | 7 (0.9942) | 9 (0.9943) | 5 / 2 | 3.8e-5 | 4 |
   | 8 | 1 | diagnostic | 11 (0.9943) | 11 (0.9943) | 9 / 2 | 3.8e-5 | 2 |
   | 8 | 2 | production | 0 | 2 (0.9712) | 0 / 0 | – | 2 |
   | 8 | 2 | diagnostic | 1 (0.9707) | 5 (0.9707) | 1 / 0 | – | 4 |
   | 8 | 3 | production | 0 | 0 | 0 / 0 | – | 0 |
   | 8 | 3 | diagnostic | 0 | 1 (0.8847) | 0 / 0 | – | 1 |

   Population: all 20 steps of each march (fewer where the march went non-finite).
   Consistency check inside the script: for every step, `converged == (ok and not capped and not stalled)` and every
   stalled step is a 10·floor stop with floor > 1e-4‖G0‖ (asserted, all pass).

10. **Verdict.** Resolved. The strict count is larger on 4 cells/λ y = 0.5 (16 vs 15) and y = 1.5 (8 vs 2) because it
    counts 10·floor acceptances (1 and 7 steps, ‖G‖/‖G0‖ 3.2e-5 and up to 1.1e-5) that never met 1e-6. It is smaller on
    the 16-cell cells because it drops steps that met 1e-6 after a capped pass. The strict set is not the tighter set.
    The physics verdicts of E9 A2 that use table 1b (decay matches ρ at M·z₁) are unaffected: 1b is the clean set.

    **Related (U8, at the coordinator's request).** The 4-cell y = 1.5 production-caps cell was run twice with identical
    configuration: `partA/A1__n4__y1p5` and the re-march `partA_diag/D__prod__n4__y1p5`. Strict counts are 8 vs 2;
    1b counts 2 vs 4. Steps 1–2 agree (‖G‖/‖G0‖ 1.13e-5 vs 1.14e-5, same inner counts, amplitude equal to 5 digits).
    Step 3 diverges (cap hit at 3.5e-5 vs a 10·floor stop at pass 7, 1.5e-3), and the marches separate
    (seeded amplitude at step 20: 2.45e-6 vs 4.72e-7). So U8's "8 then 2" is a genuine run-to-run difference between the
    two jobs, not the U7 definition issue.

---

## What works

- The ruled rule changes no PASS count anywhere: 8 / 6 / 0 (floored norm) and 7 / 6 / 0 (production norm) on the 12
  at-rest-blocker cells, equal to E9 Part F and to old S0 in the same code. Every passing march is step-for-step
  identical to old S0 (asserted).
- It turns old S0's silent floor acceptances into visible failures at a definite step. Of 40 cell-march failures, 33
  were followed under old S0 by a non-finite march, 1 by a 1e3× growth, and 3 by a completed march with the wrong
  decay (35–74% off the prediction). On the order problems it catches a silent wrong answer (spot, full residual, floored norm, M = 8:
  old S0 error 0.374 against 1.5e-3).
- On smooth problems with the frozen or linearised residual (32 marches) it is identical to old S0: same error, same
  order, same cost.
- On the stiff-heat marches of PART_E no march went non-finite: the rule always ended it first. 3 of its 5
  marginal failures are true alarms (a 10× looser threshold only delays them by 2–5 steps).
- Two independent code paths (PART_B's driver, PART_A's driver) give the same ruled-rule outcome on all 12 cells.
- U7 resolved; U8 shown to be a genuine run-to-run difference.

## What did not

- False alarms. 3 of 40 cell-march failures (stalls 1.1e-3, 3.6e-3, 1.2e-2; old S0's answer was accurate) and one
  order march (full residual, wave, M = 4, both norms; old S0's error 7% above the tight value). All on cells that
  fail the E9 criterion anyway, or with the full residual, whose FD-slope round-off floors G.
- On stiff heat (PART_E), 2 of the 5 failures that sit within 2.1× of the threshold are false alarms: with a
  threshold of 1e-2, sound in L with the exact factor (option-B weights, and q ≡ 0 weights) completes M = 64 with
  error 3.2e-4 and no capped step. Under 1e-3 their largest stable Δt is M = 32, set by the threshold (B5c).
- The harmful and harmless stall sizes overlap (5.7e-3 – 1.2e-2 contains both), so no fixed threshold separates them
  on this sample.
- Pass-cap acceptance stays silent and unbounded (B4). Observed values are small (≤ 3.8e-4) but nothing in the rule
  bounds them.
- The alternatives of B1 (S-tight, S-est, S-HW, S-comb) were never measured.

## Rulings needed

1. **Pass-cap acceptance.** Under the ruling, a step that reaches 10 passes without a stop is accepted with the last
   iterate, whatever its ‖G‖. Evidence (B4): 38 such steps in the cell marches and 5 in the order marches, all at
   ‖G‖/‖G0‖ ≤ 3.8e-4, all harmless to the answer, each costing 30–60× an uncapped step. But the rule code accepts
   0.31‖G0‖ on a slowly converging sequence and 10‖G0‖ after a stall followed by divergence (synthetic sequences
   through the shared code), and old S0 once accepted 1.4e3‖G0‖ at the cap. Options for the user (not imposed):
   (a) keep as is; (b) at the cap, apply the same test as the floor clause: accept only if ‖G_cap‖ ≤ 1e-3‖G0‖
   (or ≤ 10·floor with floor ≤ 1e-3‖G0‖), else fail; (c) at the cap, accept the best iterate (smallest ‖G‖), not the
   last, under the same test. On the measured marches (b) and (c) change nothing (every cap acceptance was ≤ 3.8e-4).
2. **Inner-cap hits.** A step whose passes hit the 100-iteration inner cap but still met 1e-6 is accepted and counted
   as "capped" (E9's PASS criterion excludes it). Whether such a step counts against a march is a reporting
   convention, not part of the rule. It should be stated once for all parts (U7 shows how two conventions diverged).
3. **Threshold for stiff heat.** B5c shows two false alarms among the five marginal stiff-heat failures. Sound in L with the exact factor
   (option-B and q ≡ 0 weights) at M = 64 completes with error 3.2e-4 when the threshold is 1e-2, but fails at step 1
   under 1e-3 (floors 1.40e-3 and 1.71e-3). PART_E's "largest stable Δt" for these two arms is therefore set by the
   threshold (M = 32 instead of ≥ 64). The other three marginal failures are true alarms at either threshold. On the
   cell marches (B2), a 1e-2 threshold would have let through stalls that later went non-finite (5.7e-3, 7.8e-3,
   8.4e-3). Options for the user: keep 1e-3 everywhere (safe; costs the M = 64 point on two arms), or keep it and
   report PART_E's largest stable Δt with the floor margin of the failing step as a footnote. A threshold scaled by
   the scheme's own error estimate (S-comb in B1, never measured) could in principle separate these cases.

## Unreconciled

1. **Clause counts differ between PART_A's and PART_B's drivers at rest y = 7** (frozen at u_n, floored norm), steps
   1–7: PART_B 5 by 1e-6 + 2 at the pass cap; PART_A 6 by 1e-6 + 1 by the floor. Same failing step (8), same decay
   ratio to 5.7e-6. Likely cause (not verified): these steps end within a factor of ~10 of the 1e-6 threshold, where
   round-off in the FD chord products (c = 1e-7) decides the stop clause, and the two drivers differ in history
   (PART_A uses exact states at −2Δt, −Δt, 0; PART_B at −Δt, 0) and in counting order. A single-step comparison of the
   two drivers on step 1 would settle it.
2. **Linearised about u^P, wave order problem, M = 1:** global error 2.26e-5 here (both norms) against 2.86e-6 in E9
   Part G (tight solves); M = 2, 4, 8 agree with E9. The same under both rules, so not a stop-rule effect. Likely
   cause (not verified): the linearised form's answer moves with the predictor u^P (E9 Part G: leakage 0.4–17% of the
   one-step error, largest where the step error is smallest); the predictor tolerance here is production
   (τ_P = 1e-3), not tight. A run with τ_P = 1e-8 at M = 1 would settle it.
3. Nothing else is open. Note: PART_E's march files are still being written, so B5b is a snapshot taken at ~16:50.
