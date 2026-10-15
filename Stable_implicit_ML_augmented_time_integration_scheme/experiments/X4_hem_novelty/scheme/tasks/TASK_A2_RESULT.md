# Task A2 result (queues v2; 2026-10-15)

## Paths (all under experiments/X4_hem_novelty/scheme/queues/)
- queue_R_x4_hot.txt (tag X4hot): 44 ids (4 SMOKE + 40 OURS). 3 marked recorded (x200, x500, x1000 base+e36).
- queue_R_x4_embest.txt (tag X4eb, v2 overwrite): 53 ids (3 SMOKE + 32 X3 + 9 embnd + 9 embest). 0 recorded.
- queue_R_x4_tgv.txt (tag X4tg): 19 ids (3 SMOKE + 16 OURS). 1 marked recorded: OURS|TGVL_64|x120|ext+e36 (status failed_step, so skip-if-done may skip a failed control; flag).
- queue_R_x4_hem1.txt: overwritten with the single line "# superseded by queue_R_x4_hot.txt (v2)". Nothing deleted.

Duplicates: none inside any queue, none across the three queues (checked mechanically).

## GPU-h (L40S)
| Queue | GPU-h | basis |
|---|---|---|
| hot | 0.81 gross / 0.76 net of recorded | w200 45.4 s, w1000 64.8 s recorded, log-M interpolation for 300/500/750; per M: edeg3+hems 1.0, edeg3 1.0, hems 1.0, base 1.0, perun+hems 1.5, perun 1.5, hpred 1.0, psbdf2 1.0 (= 8.0 walls per M); identity 26.3 s; 3 hot SMOKE = 3 x 3/31 x 45.4 s; 360 s start-up |
| embest | 9.94 | X3 header 5.3 (none recorded) + embnd 1.65x and embest 2.0x of the 9 recorded base/ext+e36 walls (sum 4463 s: 2.05 + 2.48) + identity 26 s + 2 self-checks 2 x 3/179 x 410 s + 360 s |
| tgv | 3.50 | controls not recorded as ok: nearest rung OURS\|TGVL_64\|x98\|ext+e36 = 394 s / 6 intervals = 65.7 s per interval, times intervals 6/5/4/3 = 394/328/263/197 s for x100/x120/x150/x200; arms = control x (1 + 3 + 5 + 1) (p9pc 3x, p9pc20 5x for inner tangents, hpred 1x); identity 26 s; 2 SMOKE = 2 x 3/6 x x100 control; 360 s |
| TOTAL | 14.24 gross / 14.20 net | |

## Recorded TGVL_64 ext+e36 / base+e36 walls found (lane R)
x10 ext 90.9 s (60 int, ok); x20 ext 64.3 (30, ok); x40 ext 73.8 (15, ok); x80 ext 270.6 (7, ok, window 560); x98 ext 394.1 (6, ok, window 588); x120 ext 281.4 (failed_step); x2 base 95.9 (100, ok); x5 base 57.8 (40, ok). Missing: x100, x150, x200 ext+e36.

## Mismatches / flags
1. x120 control is recorded as failed_step; it will be skipped by skip-if-done. The x120 control may fail again (or the recorded failure is the finding).
2. x100/x150/x200 control walls missing; scaled from x98 by interval count (wall per interval grows with M, so x150/x200 estimates may be low).
3. TGVL_64 x120 ext+perun and ext (no e36) entries also exist (not used).
4. Hot GPU-h uses the Task A interpolated walls; edeg3 factor-solve saving not credited (upper bound).
5. M = 300 and 750 reference gaps noted in the hot header.
