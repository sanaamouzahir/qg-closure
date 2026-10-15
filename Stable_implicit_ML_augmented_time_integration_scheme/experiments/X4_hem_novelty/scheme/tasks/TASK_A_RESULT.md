# Task A result (Sonnet helper, mechanical; 2026-10-15)

Source of all numbers: local JSON entries in experiments/E31_lock_scheme/results/R/entries/. Walls are entry_wall_s (s) unless stated.

## A1. Recorded walls

All entries are in lane R. wall_start / wall_steps come from row["totals"] and row["start"]. f/tang = e36 accounting true_f / true_tangents.
Mean passes = mean of "passes" over step records (ramp steps excluded). E1 frac = fraction of step records with stop_fired == "E1".

### Hot bump, HOT_64 (30 intervals, starter ramp unless noted)
| M | arm | status | entry_wall | wall_start | wall_steps | err_end | f / tang | note |
|---|---|---|---|---|---|---|---|---|
| 100 | base+e36 | ok | 41.8 | 2.34 | 11.29 | 8.09e-6 | 128/390 | |
| 100 | +hermite | ok | 45.8 | 4.07 | 11.27 | 8.04e-6 | 139/395 | hermite -> ramp fallback |
| 100 | +ts1 | failed_step (1 step) | 22.1 | 0.25 | 2.29 | none | 9/57 | FAIL_floor_gt_1e-3 |
| 100 | +ts2 | failed_start | 22.1 | 2.27 | 0 | none | 9/1 | |
| 100 | +oracle | ok | 36.2 | 0 | 11.33 | 7.46e-6 | 110/326 | |
| 200 | base+e36 | ok | 45.4 | 3.25 | 12.44 | 1.64e-5 | 134/440 | |
| 200 | +hermite | ok | 51.7 | 5.98 | 12.42 | 1.65e-5 | 145/446 | |
| 200 | +ts1 | failed_step | 30.4 | 0.27 | 6.26 | none | 12/134 | FAIL_floor_gt_1e-3 |
| 200 | +ts2 | failed_start | 30.1 | 6.19 | 0 | none | 12/1 | |
| 200 | +oracle | ok | 39.0 | 0 | 12.78 | 1.43e-5 | 113/359 | |
| 1000 | base+e36 | ok | 64.8 | 7.66 | 18.74 | 5.73e-5 | 153/659 | |
| 1000 | +hermite | ok | 123.5 | 37.2 | 18.60 | 5.73e-5 | 158/658 | |
| 1000 | +ts1 | failed_step | 50.2 | 0.28 | 16.35 | none | 5/255 | nonfinite |
| 1000 | +ts2 | failed_start | 49.5 | 16.18 | 0 | none | 5/1 | |
| 1000 | +oracle | ok | 45.9 | 0 | 17.41 | 4.45e-5 | 121/441 | |
| 2000 | base+e36 | ok | 85.3 | 12.49 | 26.33 | 8.58e-5 | 163/897 | |
| 2000 | +hermite | ok | 145.4 | 45.06 | 23.52 | 8.59e-5 | 170/829 | |
| 2000 | +ts1 | failed_step | 67.7 | 0.26 | 24.85 | none | 11/341 | nonfinite |
| 2000 | +ts2 | failed_start | 66.7 | 24.60 | 0 | none | 11/1 | |
| 2000 | +oracle | ok | 51.8 | 0 | 22.21 | 6.26e-5 | 124/528 | |
| 2450 | base+e36 | ok | 87.9 | 14.81 | 26.54 | None in entry | 167/937 | see flags |
| 2450 | +hermite | failed_step (2 steps) | 133.5 | 45.61 | 13.76 | none | 75/586 | cap_hit |
| 2450 | +ts1 | failed_step | 118.0 | 0.27 | 49.87 | none | 12/652 | nonfinite |
| 2450 | +ts2 | failed_start | 122.4 | 51.70 | 0 | none | 12/1 | |
| 2450 | +oracle | not_run:oracle_states_missing | 0.2 | 0 | 0 | none | 0/0 | |

Mean passes / E1 frac, base+e36 hot bump: x100 2.67 / 1.00; x200 2.73 / 1.00; x1000 2.97 / 1.00; x2000 3.10 / 1.00; x2450 3.10 / 1.00.
Hot-bump base+e36 entries have no fail clause.

### Hot bump, pe_run ("perun") entries
Only one entry name contains HOT and perun: results/R/entries/SMOKE__HOT_64__x200__n3+perun.json (copies in results/R/rescore/ and results/R/steps/).
Status ok, completed, fail_clause None, failed_at_step None, ramp_K 5, starter "ramp (spec 4.2)", err_end 2.214e-4. It did NOT fail.
Ramp records: 6, all labelled j=1 in the entry (labelling quirk); stop_fired E1 on all 6; passes 4,4,4,3,4,4. Regular steps j=2,3: E1, passes 5 and 4.
This is a 3-interval smoke on legacy refs.

pe_run failing on the hot bump (E27 records, file:line):
- E27_order4_recovery/report/C1_cost_decomposition.md:33: "hot bump 1000 (pe_run) | 1 (fails, pass cap) | 3051 | 3003 (98 %) | 48 ..."
- E27_order4_recovery/report/O2_cost_split.md:7: "HOT_64 x1000 ii5g | gate (pe_run, production 6c) | failed_step | 1/30 | 3003 | 51 | 3054 ... 8.338e-04"
- E27_order4_recovery/report/O2_cost_split.md:8: x200, same gate: ok, 30/30, 927 f. So pe_run fails at 1000, not 200.
- E27_order4_recovery/LOG.md:341: "Hot bump 1000 dt_cond: pe_run fails (pass cap), running weights complete (E1 30) -> second ceiling loss of pe_run".
- E27_order4_recovery/LOG.md:398: pe_pfloor + T form holds every ceiling of pe_run + T form plus hot bump 1000 (E1 30, 4.53e-5, 3368 f, 31 s).
- E27_order4_recovery/LOG.md:464-466: RAMP start (tsr) on hot bump 200/500/1000 dt_cond completes (403/455/519 f), no failure, ADOPTED for the hot-bump family.
No line found that records pe_run failing WITH the ramp on the hot bump. The recorded failures are the gate (full-dt start, no ramp) runs. Grep covered E27 report/*.md and LOG.md only.

### Strong heater H1_128 (all ok, completed, starter ramp, fail_clause None)
| M | arm | steps | entry_wall | wall_start | wall_steps | err_end | f / tang | mean passes | E1 frac |
|---|---|---|---|---|---|---|---|---|---|
| 10 | base+e36 | 899 | 1766.8 | 3.49 | 1394.9 | 1.576e-6 | 2704/6308 | 2.00 | 0.99 |
| 20 | base+e36 | 449 | 926.8 | 5.04 | 729.1 | 3.107e-6 | 1357/3165 | 2.00 | 1.00 |
| 50 | base+e36 | 179 | 410.0 | 6.70 | 304.8 | 7.788e-6 | 551/1285 | 2.01 | 1.00 |
| 90 | base+e36 | 99 | 254.3 | 8.37 | 175.2 | 1.418e-5 | 316/738 | 2.03 | 1.00 |
| 450 | base+e36 | 19 | 141.0 | 12.92 | 76.05 | 7.070e-5 | 99/303 | 3.00 | 1.00 |
| 1000 | ext+e36 | 12 | 186.5 | 17.37 | 110.5 | 1.820e-4 | 96/394 | 4.75 | 0.83 |
| 1500 | ext+e36 | 8 | 198.9 | 21.42 | 113.3 | 2.798e-4 | 66/388 | 3.50 | 0.88 |
| 2250 | ext+e36 | 5 | 260.9 | 28.31 | 146.9 | 4.076e-4 | 67/459 | 5.20 | 1.00 |
| 2600 | ext+e36 | 4 | 317.3 | 29.19 | 189.6 | 4.491e-4 | 68/542 | 7.00 | 1.00 |

### Identity cells SMOKE|TGVm_64|x10|n* (errs at units 10 / 20 / 30; all status ok)
- n21 (38.1 s), n3 (22.1), n4+allst (22.7), n4 (22.7), n7 (25.5), n8 (26.4), n9 (26.7): all exactly 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09. Mean wall of these 7 = 26.3 s.
- n3+jvp (7.4 s): 5.2186468704e-09 / 5.3447227109e-09 / 5.4845080468e-09 (agrees to ~8 digits, not bit-identical).
- n3+perun (20.7): 5.2201e-09 / 5.3358e-09 / 5.4669e-09 (switch on, differs as expected).
- n3+hermite (20.9): 1.18e-9 / 1.44e-9 / 1.28e-9. n3+hermite+perun (19.8): 1.03e-9 / 1.10e-9 / 1.04e-9. n3+ts2 (21.0): 3.06e-9 / 2.75e-9 / 2.72e-9 (switches on).
- SMOKE__TGVm_64__x10__tight3 exists; not matched by the n* pattern, not tabulated.

## A2. HOT_64 reference coverage
results/DH/entries/REF__HOT_64.json: 134 saved points (units 0, 50, ..., 93000), spacings {50,100,200,300,500,1000,2000,3000}; 133 unit rows. Window = 31 intervals of M units. Coverage taken from the "points" list.
- M = 200: all 31 multiples covered.
- M = 500: all covered.
- M = 1000: all covered.
- M = 300: 13 uncovered: 3300, 3900, 5100, 5700, 6300, 6600, 6900, 7200, 7800, 8100, 8400, 8700, 9300.
- M = 750: 18 uncovered: 2250, 3750, 5250, 6750, 8250, 9750, 11250, 12750, 14250, 15750, 16500, 17250, 18750, 19500, 20250, 21750, 22500, 23250.

## Queues
- experiments/X4_hem_novelty/scheme/queues/queue_R_x4_hem1.txt: 23 ids (3 SMOKE + 20 OURS), no duplicates.
- experiments/X4_hem_novelty/scheme/queues/queue_R_x4_embest.txt: 43 ids (2 SMOKE + 32 X3 ids + 9 embest), no duplicates; X3 identity n32 dropped.

## GPU-h (L40S)
| Queue | part | amount | basis |
|---|---|---|---|
| 1 | 20 OURS cells | 1391 s gross (1224 s net of 3 recorded) | w200 45.4 s, w1000 64.8 s recorded; log-M interpolation 300/500/750 = 50.3/56.4/61.3 s; hem1start = same wall; perun arms 1.5x |
| 1 | identity | 26 s | mean of 7 recorded identity walls |
| 1 | 2 SMOKE self-checks | 9 s | 2 x 3/31 x 45.4 s |
| 1 | start-up | 360 s | 0.1 GPU-h |
| 1 | TOTAL | 0.50 gross / 0.45 net GPU-h | |
| 2 | X3 cells | 5.3 GPU-h | X3 header ~3.0 + ~2.3; none of its 32 ids recorded yet |
| 2 | 9 embest cells | 7363 s = 2.05 GPU-h | recorded base/ext+e36 wall x 1.65 (x10 1767, x20 927, x50 410, x90 254, x450 141, x1000 187, x1500 199, x2250 261, x2600 317 s) |
| 2 | identity + self-check + start-up | 393 s = 0.11 GPU-h | 26 s + 3/179 x 410 s = 7 s + 360 s |
| 2 | TOTAL | 7.45 GPU-h | |

## Mismatches / flags
1. The perun HOT smoke did not fail (status ok); the task expected a failure to inspect. E27 records pe_run failure only for the non-ramp gate at x1000.
2. OURS|HOT_64|x2450|base+e36 is status ok but err_end is None (errs not scored there).
3. The HOT_64 reference misses multiples for M = 300 and 750; those queue-1 cells cannot be scored at every unit. They are in queue 1 as specified.
4. No recorded wall at 300 / 750 (interpolated as instructed). Recorded OURS|HOT_64|x500|base+e36 = 53.7 s (interpolation gave 56.4 s).
5. Ramp-step records in SMOKE...+perun all carry j = 1 (labelling quirk).
6. At x2450: +hermite, +ts1, +ts2 fail (cap_hit / nonfinite / failed_start); +oracle not run (states missing).
7. Queue 1 includes 3 already-recorded ids (x200, x500, x1000 base+e36); skip-if-done handles them.
