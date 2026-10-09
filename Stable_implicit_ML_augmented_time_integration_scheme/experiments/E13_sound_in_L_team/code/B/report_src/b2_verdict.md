
**PASS counts (E9 criterion), all six comparisons:**

| residual form | floored norm: ruled / old S0 here / E9 Part F | production norm: ruled / old S0 here / E9 Part F |
|---|---|---|
| frozen at u_n | 8 / 8 / 8 | 7 / 7 / 7 |
| linearised about u^P | 6 / 6 / 6 | 6 / 6 / 6 |
| full residual | 0 / 0 / 0 | 0 / 0 / 0 |

**What the ruled rule did after each failure** (`code/B/classify_fail.py`, `results/B/classify_fail.json`).
Population: all 72 marches (12 cells × 3 forms × 2 norms).
- In 32 marches the ruled rule never failed. They are step-for-step identical to old S0: the same accepted
  ‖G‖/‖G0‖ and the same pass counts at every step (asserted).
- In the other 40 marches the ruled rule failed at some step. At that same step, old S0 accepted the iterate through
  its floor clause, or (2 cells) accepted after the pass cap or went non-finite. Then:

  | what old S0 did next | marches | ‖G‖/‖G0‖ at the stall that the ruled rule rejected |
  |---|---|---|
  | went non-finite | 33 | 5.7e-3 – 3.5e4 |
  | finished 20 steps with the wrong decay (ratio 35%, 44%, 74%, 1406% off the prediction) | 4 | 7.8e-3 – 1.4e-1 |
  | finished 20 steps with an accurate answer (false alarm) | 3 | 1.1e-3, 3.6e-3, 1.2e-2 |

  The three false alarms:
  - linearised about u^P, floored norm, spot at convective CFL 1: fails at step 15. Old S0's end ρ error is 3.2e-3,
    against 3.3e-3 for the frozen-at-u_n reference.
  - full residual, floored norm, counter-flow y = 1: fails at step 6. Old S0's ratio is within 0.03% of the prediction.
  - full residual, floored norm, spot at convective CFL 0.5: fails at step 19. Old S0's ρ error is 2.7e-4, equal to the
    reference.

  All three cells already fail the E9 criterion because of capped steps, so no PASS is lost.
- Old S0's silent bad acceptances that the ruled rule now exposes:
  - frozen at u_n, production norm, rest y = 3.5: old S0 accepted 20 floor steps (up to 0.12) and grew 1.256 per step,
    against a predicted 0.930. E9 recorded this cell as "wall limit after 14 steps".
  - linearised about u^P, rest y = 3.5: 1.339 per step (floored norm) and 1.62 (production norm), against 0.930.
  - linearised about u^P, production norm, counter-flow y = 3.5: finished 20 steps with a per-step ratio 15× the predicted one.
  - frozen at u_n, floored norm, rest y = 7: the first 7 steps decay at the prediction (0.72863 over steps 6–7), all
    accepted by 1e-6 or the pass cap. The ruled rule fails at step 8. Old S0 accepted floor stops from step 8 up to
    ‖G‖/‖G0‖ = 3.5 and went non-finite at step 14. E9 had stopped this cell at its wall limit after 4 steps.

**Consistency checks.**
- Old S0 in this code reproduces E9 Part F: identical PASS counts in all six comparisons, the same non-finite steps
  where E9 was not wall-limited (for example frozen at u_n, floored norm, rest y = 18 at step 3; full residual,
  floored norm, spot at CFL 1 at step 11), and ratios equal to 5–6 digits (rest y = 2: 0.98889 against E9's 0.988885).
- On every passing wave cell the measured ratio matches the linear prediction to ≤ 3e-5 relative, except counter-flow
  y = 2: 0.97131 against 0.96079, 1.1%. That is U5, owned by PART_C, and it is identical under both rules.

**Cost.** On passing cells the ruled rule costs exactly what old S0 costs (same steps). f-equivalents per step:
- frozen at u_n: 23–448 (floored norm) and 25–410 (production norm);
- linearised about u^P: 23–299 (floored) and 24–301 (production);
- full residual, over the marches that complete 20 steps: 640–1801.

On failing cells the ruled rule stops at the failure instead of running up to 20 more capped steps.

10. **Verdict.**
   - The ruled rule changes **no PASS count** of E9 Part F: 8 / 6 / 0 (floored norm) and 7 / 6 / 0 (production norm).
     Every verdict built on the passing cells stands, number for number.
   - It turns every silent floor acceptance into a visible failure, at a definite step. Of 40 failures, 37 were
     followed under the old rule by a non-finite march or a wrong decay rate. 3 were false alarms, in cells that fail
     the criterion anyway.
   - The E9 statuses of the failing cells change wording only. "Non-finite at step k", "wall limit" or a silently
     wrong "ok" becomes "stop-rule failure at step j", with j ≤ k, mostly j = 1.
   - The ruled rule still accepts pass-cap steps silently. Example: full residual, floored norm, rest y = 1: 8 steps
     accepted at the pass cap and all 20 steps capped. They are counted as capped, not failed. See "Rulings needed".
