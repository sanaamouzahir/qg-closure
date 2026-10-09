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
