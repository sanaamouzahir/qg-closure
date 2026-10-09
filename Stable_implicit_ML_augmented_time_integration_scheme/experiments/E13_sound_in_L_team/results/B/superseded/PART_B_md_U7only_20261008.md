# PART_B: the stop rule (1D prototype), and U7

Status: in progress. Sections are filled in as results arrive.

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
6. **Δt.** As in E9 Part A2 (y = 0.5–3).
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
