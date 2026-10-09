# E25 band replay (Ruling A, 2026-10-09)

**OFFLINE REPLAY OF LOGGED NUMBERS — NOT A RUN.** Source: E25 per-pass step records (`results/steps/`), recorded with the band OFF (as run). The band's *decision* on each recorded floor is exact; the *outcome* of a rescue pass is unknown (that inner solve at τ_in/10 was never run) and needs the GPU validation (`spec/BAND_VALIDATION_TODO.md`).

Rule: floor ≤ 1e-3‖G0‖ unchanged (accept at ≤ 10·floor); 1e-3 < floor ≤ 2e-3‖G0‖ one rescue pass at τ_in/10, accept if ‖G‖ ≤ 1e-3‖G0‖ or E1 + guard; floor > 2e-3‖G0‖ fail.

## The five cells asked for

| cell | step | clause as run | ‖G_k‖/‖G0‖ per pass (as run) | floor/‖G0‖ | band decision | rescue must reduce ‖G‖ by | last logged pass ratio |
|---|---|---|---|---|---|---|---|
| strong heater 128^3, 1000 h_RK3, ladder cell | 2 | FAIL_floor_gt_1e-3 | 0.02059, 0.01304, 0.001058, 0.001029 | 0.001029 | band → rescue (outcome unknown) | ×0.9715 | 0.973 |
| strong heater 128^3, 1000 h_RK3, replica 2 | all 8 steps | no floor registered, none failed | | — | band never consulted | | |
| strong heater 128^3, 1000 h_RK3, replica 3 | 2 | FAIL_floor_gt_1e-3 | 0.02059, 0.01304, 0.001058, 0.001029 | 0.001029 | band → rescue (outcome unknown) | ×0.9718 | 0.973 |
| strong heater 128^3, 1000 h_RK3, replica 4 | 2 | FAIL_floor_gt_1e-3 | 0.02059, 0.01304, 0.001058, 0.001029 | 0.001029 | band → rescue (outcome unknown) | ×0.9715 | 0.973 |
| blast 64^3, 2 h_RK3 | 50 | FAIL_floor_gt_1e-3 | 0.01688, 0.0106, 0.009589 | 0.009589 | fail | — | — |

## Every E25 cell (count of recorded floors and band fires)

| cell | steps logged | floors registered | band would fire | decisions on the recorded floors |
|---|---|---|---|---|
| LOCK__B2_128__x2__gb | 10 | 0 | 0 | — |
| LOCK__H1_128__x450__g | 10 | 0 | 0 | — |
| LOCK__Q1a_128__x20__g | 10 | 0 | 0 | — |
| LOCK__Q1a_128__x90__g | 10 | 0 | 0 | — |
| NEW__B2_128__x1__gb | 199 | 0 | 0 | — |
| NEW__B2_128__x2__gb | 99 | 0 | 0 | — |
| NEW__B2_64__x1__gb | 119 | 0 | 0 | — |
| NEW__B2_64__x2__gb | 49 | 1 | 0 | fail |
| NEW__H1_128__x1000__g | 1 | 1 | 1 | band |
| NEW__H1_128__x10__g | 899 | 0 | 0 | — |
| NEW__H1_128__x20__g | 449 | 0 | 0 | — |
| NEW__H1_128__x450__g | 19 | 0 | 0 | — |
| NEW__H1_128__x50__g | 179 | 0 | 0 | — |
| NEW__H1_128__x90__g | 99 | 0 | 0 | — |
| NEW__HOT_64__x1000__i5g | 1 | 0 | 0 | — |
| NEW__HOT_64__x1000__ii5g | 30 | 0 | 0 | — |
| NEW__HOT_64__x100__i5g | 30 | 0 | 0 | — |
| NEW__HOT_64__x100__ii5g | 30 | 0 | 0 | — |
| NEW__HOT_64__x200__i5g | 1 | 1 | 0 | fail |
| NEW__HOT_64__x200__ii5g | 30 | 0 | 0 | — |
| NEW__HOT_64__x3000__i5g | 1 | 0 | 0 | — |
| NEW__HOT_64__x3000__ii5g | 1 | 1 | 0 | fail |
| NEW__HOT_64__x500__i5g | 1 | 0 | 0 | — |
| NEW__HOT_64__x500__ii5g | 30 | 0 | 0 | — |
| NEW__HOT_64__x50__i5g | 30 | 0 | 0 | — |
| NEW__HOT_64__x50__ii5g | 30 | 0 | 0 | — |
| NEW__Q1a_128__x100__g | 26 | 0 | 0 | — |
| NEW__Q1a_128__x10__g | 269 | 0 | 0 | — |
| NEW__Q1a_128__x20__g | 134 | 0 | 0 | — |
| NEW__Q1a_128__x300__g | 8 | 0 | 0 | — |
| NEW__Q1a_128__x50__g | 53 | 0 | 0 | — |
| NEW__Q1a_128__x90__g | 29 | 0 | 0 | — |
| REP__H1_128__x1000__g__r2 | 8 | 0 | 0 | — |
| REP__H1_128__x1000__g__r3 | 1 | 1 | 1 | band |
| REP__H1_128__x1000__g__r4 | 1 | 1 | 1 | band |
| SMOKE__HOT_64__x200__i5g | 1 | 1 | 0 | fail |
