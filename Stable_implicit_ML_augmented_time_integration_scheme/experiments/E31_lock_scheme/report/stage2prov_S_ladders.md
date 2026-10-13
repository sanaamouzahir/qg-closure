# PROVISIONAL (Stage 0 not yet signed off) — stage2prov: weight set pe_run, start ramp, S family

**provisional - Stage 0 not yet signed off; nothing adopted.** One change against Stage 0.

Lane S, E31. Built by `code/S/s_report.py` from `results/S/entries/*.json` (+ `results/S/rescore/`). Runner `code/e31_run.py` (lane R). Units: M × Δt_RK3. Steps = scheme steps at Δt (ramp counted apart). f = raw f calls from t0 to the window end, start included; wall device-synced, compile excluded. Error = scheme norm at the window end vs the case's RK3 Δt_RK3/4 reference of the SAME reconstruction. Steps column = ACCEPTED scheme steps / planned (the runner's `steps_done` also counts the failed attempt). TIGHT rows: ‖G‖ ≤ 1e-9‖G0‖, cap 50, at every step incl. the ramp; steps column = steps that reached 1e-9; n_p = sum of best passes; f = ts1 history + Σ step f.

## Ceilings — ours, Table A input (spec §1 admissible Δt; ≥ 5 accepted Δt steps, no failed step)

| case | recon | largest admissible M (Δt, window, steps, CFL_ac) | smallest failed M (window, step, clause) | completed with < 5 steps (not counted) |
|---|---|---|---|---|
| Taylor–Green 64³ | UPWIND5 | 98× (Δt 0.03999, ext 588 h, 5 steps, 3.46) | 120× (ext 600 h, step j=2, cap_hit; CFL 4.24) | 40× (base, 4 steps), 80× (base, 1 steps) |
| Taylor–Green P3 64³ | UPWIND5 | 122× (Δt 0.03331, ext 1098 h, 8 steps, 3.03) | 150× (ext 1200 h, step j=8, FAIL_floor_gt_1e-3; CFL 3.73) | 100× (base, 3 steps), 150× (base, 1 steps) |
| Kelvin–Helmholtz 64³, lowest stiffness | UPWIND5 | 61× (Δt 0.02339, base 366 h, 5 steps, 3.03) | 100× (base 400 h, step j=2, cap_hit; CFL 4.9) | 75× (base, 4 steps) |

## pe_run (Stage 2 pre-run) vs Stage 0 (same case, rung, window, reconstruction; one change)

| cell (Stage-0 id) | status 0 → this | accepted steps 0 → this | error 0 | error this | ratio | f 0 | f this | wall 0 s | wall this s | passes 0 → this | deferred 0 → this |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OURS/KHr_64/x100/base | failed_step → failed_step | 0 → 0 | 2.88e-05 | — | — | 2576 | 2556 | 114 | 106 | 10 → 10 | 3 → 3 |
| OURS/KHr_64/x10/base | ok → ok | 39 → 39 | 1.66e-07 | 1.66e-07 | 1 | 1122 | 1076 | 24.7 | 23.7 | 78 → 78 | 0 → 0 |
| OURS/KHr_64/x1/base | ok → ok | 399 → 399 | 1.54e-09 | 1.54e-09 | 1 | 5616 | 5616 | 98.3 | 105 | 798 → 798 | 0 → 0 |
| OURS/KHr_64/x20/base | ok → ok | 19 → 19 | 1.21e-06 | 1.22e-06 | 1 | 974 | 978 | 24.4 | 24.3 | 38 → 40 | 0 → 0 |
| OURS/KHr_64/x2/base | ok → ok | 199 → 199 | 6.92e-09 | 6.96e-09 | 1.01 | 2936 | 2938 | 52.8 | 55.6 | 402 → 402 | 0 → 0 |
| OURS/KHr_64/x50/base | ok → ok | 7 → 7 | 2.58e-05 | 2.58e-05 | 1 | 3132 | 3116 | 144 | 138 | 21 → 21 | 0 → 0 |
| OURS/KHr_64/x5/base | ok → ok | 79 → 79 | 3.57e-08 | 3.57e-08 | 1 | 1848 | 1810 | 36.6 | 37.7 | 182 → 182 | 0 → 0 |
| OURS/KHr_64/x61/base | ok → ok | 5 → 5 | 4.70e-05 | 4.70e-05 | 1 | 3210 | 3206 | 145 | 141 | 15 → 15 | 0 → 0 |
| OURS/KHr_64/x75/base | ok → ok | 4 → 4 | 9.07e-05 | 9.15e-05 | 1.01 | 5764 | 5762 | 259 | 244 | 27 → 27 | 0 → 0 |
| OURS/TGVL_64/x10/base | ok → ok | 19 → 19 | 9.18e-09 | 9.31e-09 | 1.01 | 660 | 646 | 14.3 | 14.3 | 57 → 57 | 0 → 0 |
| OURS/TGVL_64/x10/ext | ok → ok | 59 → 59 | 5.74e-09 | 5.73e-09 | 0.999 | 1950 | 1926 | 42.4 | 42.2 | 177 → 177 | 0 → 0 |
| OURS/TGVL_64/x120/ext | failed_step → failed_step | 0 → 0 | 3.77e-06 | — | — | 2444 | 2452 | 107 | 102 | 10 → 10 | 0 → 0 |
| OURS/TGVL_64/x20/base | ok → ok | 9 → 9 | 1.11e-07 | 1.11e-07 | 1 | 410 | 406 | 9.72 | 9.72 | 20 → 20 | 0 → 0 |
| OURS/TGVL_64/x20/ext | ok → ok | 29 → 29 | 4.78e-08 | 4.76e-08 | 0.996 | 1210 | 1256 | 29 | 30.3 | 70 → 74 | 0 → 0 |
| OURS/TGVL_64/x2/base | ok → ok | 99 → 99 | 1.29e-10 | 1.29e-10 | 0.999 | 2010 | 2010 | 36.7 | 38.8 | 297 → 297 | 0 → 0 |
| OURS/TGVL_64/x40/base | ok → ok | 4 → 4 | 1.36e-06 | 1.36e-06 | 1 | 416 | 414 | 11.4 | 10.9 | 8 → 8 | 0 → 0 |
| OURS/TGVL_64/x40/ext | ok → ok | 14 → 14 | 6.22e-07 | 6.24e-07 | 1 | 1282 | 1280 | 37 | 36.1 | 30 → 30 | 0 → 0 |
| OURS/TGVL_64/x5/base | ok → ok | 39 → 39 | 1.32e-09 | 2.02e-09 | 1.54 | 1044 | 908 | 20.8 | 18.9 | 116 → 99 | 0 → 0 |
| OURS/TGVL_64/x80/base | ok → ok | 1 → 1 | 7.71e-06 | 7.72e-06 | 1 | 792 | 790 | 33 | 31.7 | 3 → 3 | 0 → 0 |
| OURS/TGVL_64/x80/ext | ok → ok | 6 → 6 | 5.38e-06 | 5.40e-06 | 1 | 3832 | 3830 | 178 | 169 | 18 → 18 | 0 → 0 |
| OURS/TGVL_64/x98/ext | ok → ok | 5 → 5 | 9.90e-06 | 9.89e-06 | 0.999 | 5698 | 5692 | 258 | 250 | 27 → 27 | 0 → 0 |
| OURS/TGVm_64/x100/base | ok → ok | 3 → 3 | 2.35e-05 | 2.34e-05 | 1 | 1486 | 1438 | 71 | 64.1 | 9 → 9 | 0 → 0 |
| OURS/TGVm_64/x100/ext | ok → ok | 11 → 11 | 2.07e-05 | 2.09e-05 | 1.01 | 5360 | 5448 | 258 | 247 | 41 → 43 | 5 → 5 |
| OURS/TGVm_64/x10/base | ok → ok | 39 → 39 | 6.91e-09 | 6.89e-09 | 0.996 | 1122 | 1076 | 23.5 | 22.9 | 115 → 116 | 0 → 0 |
| OURS/TGVm_64/x122/ext | ok → ok | 8 → 8 | 4.52e-05 | 4.54e-05 | 1.01 | 6262 | 6440 | 297 | 288 | 31 → 32 | 2 → 2 |
| OURS/TGVm_64/x150/base | ok → ok | 1 → 1 | 5.71e-05 | 5.91e-05 | 1.04 | 2100 | 1920 | 97.9 | 80.5 | 9 → 8 | 0 → 0 |
| OURS/TGVm_64/x150/ext | failed_step → failed_step | 6 → 6 | 1.02e-04 | — | — | 10798 | 10618 | 515 | 460 | 52 → 51 | 1 → 1 |
| OURS/TGVm_64/x1/base | ok → ok | 399 → 399 | 2.10e-11 | 2.11e-11 | 1 | 5612 | 5612 | 98 | 105 | 798 → 798 | 0 → 0 |
| OURS/TGVm_64/x200/base | failed_step → failed_step | 0 → 0 | 1.12e-05 | — | — | 1628 | 1826 | 78.3 | 79.1 | 5 → 6 | 1 → 1 |
| OURS/TGVm_64/x200/ext | failed_step → failed_step | 0 → 0 | 1.12e-05 | — | — | 1628 | 1826 | 78.5 | 79.4 | 5 → 6 | 1 → 1 |
| OURS/TGVm_64/x20/base | ok → ok | 19 → 19 | 5.60e-08 | 5.59e-08 | 0.999 | 730 | 702 | 17.3 | 15.8 | 56 → 57 | 0 → 0 |
| OURS/TGVm_64/x2/base | ok → ok | 199 → 199 | 1.99e-10 | 1.99e-10 | 1 | 2816 | 2816 | 50 | 53.5 | 398 → 398 | 0 → 0 |
| OURS/TGVm_64/x50/base | ok → ok | 7 → 7 | 1.92e-06 | 1.81e-06 | 0.944 | 590 | 586 | 16.5 | 15.3 | 21 → 21 | 0 → 0 |
| OURS/TGVm_64/x50/ext | ok → ok | 23 → 23 | 1.45e-06 | 1.36e-06 | 0.938 | 1738 | 1736 | 48.6 | 46.6 | 69 → 71 | 0 → 0 |
| OURS/TGVm_64/x5/base | ok → ok | 79 → 79 | 6.82e-10 | 6.84e-10 | 1 | 1670 | 1820 | 32.2 | 37 | 207 → 226 | 0 → 0 |

## Taylor–Green 64³ — linear upwind-5 (TGVL_64)

Δt_RK3 = 4.080e-04. e_ref: see the reference line under the table.

| kind | window | M | Δt | status | steps | error (end) | clauses (steps; ramp) | n_p | n_K | cap hits | deferred (steps+ramp) | heat-CG / M⁻¹ | start f | f | wall s | f-law | CFL_ac max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OURS | base (200 h) | 2 | 8.160e-04 | ok | 99/99 (+2 ramp) | 1.29e-10 | E1 49, S0_rel1e-6 50; E1 2 | 297 | 594 | 0 | 0+0 | 36.2 | 30 | 2010 | 38.8 | 101/101 | 0.0706 |
| OURS | base (200 h) | 5 | 2.040e-03 | ok | 39/39 (+2 ramp) | 2.02e-09 | E1 22, S0_rel1e-6 17; E1 2 | 99 | 297 | 0 | 0+0 | 50.9 | 38 | 908 | 18.9 | 41/41 | 0.176 |
| OURS | base (200 h) | 10 | 4.080e-03 | ok | 19/19 (+2 ramp) | 9.31e-09 | E1 19; E1 2 | 57 | 228 | 0 | 0+0 | 68.2 | 38 | 646 | 14.3 | 21/21 | 0.353 |
| OURS | base (200 h) | 20 | 8.160e-03 | ok | 9/9 (+3 ramp) | 1.11e-07 | E1 9; E1 3 | 20 | 139 | 0 | 0+0 | 91 | 70 | 406 | 9.72 | 12/12 | 0.706 |
| OURS | base (200 h) | 40 | 0.01632 | ok | 4/4 (+4 ramp) | 1.36e-06 | E1 4; E1 4 | 8 | 139 | 0 | 0+0 | 117 | 112 | 414 | 10.9 | 8/8 | 1.41 |
| OURS | base (160 h) | 80 | 0.03264 | ok | 1/1 (+5 ramp) | 7.72e-06 | E1 1; E1 5 | 3 | 300 | 2 | 0+0 | 153 | 182 | 790 | 31.7 | 6/6 | 2.82 |
| OURS | ext (600 h) | 10 | 4.080e-03 | ok | 59/59 (+2 ramp) | 5.73e-09 | E1 59; E1 2 | 177 | 708 | 0 | 0+0 | 68.5 | 38 | 1926 | 42.2 | 61/61 | 0.353 |
| OURS | ext (600 h) | 20 | 8.160e-03 | ok | 29/29 (+3 ramp) | 4.76e-08 | E1 29; E1 3 | 74 | 490 | 0 | 0+0 | 92.5 | 70 | 1256 | 30.3 | 32/32 | 0.706 |
| OURS | ext (600 h) | 40 | 0.01632 | ok | 14/14 (+4 ramp) | 6.24e-07 | E1 14; E1 4 | 30 | 540 | 0 | 0+0 | 120 | 112 | 1280 | 36.1 | 18/18 | 1.41 |
| OURS | ext (560 h) | 80 | 0.03264 | ok | 6/6 (+5 ramp) | 5.40e-06 | E1 6; E1 5 | 18 | 1800 | 17 | 0+0 | 156 | 182 | 3830 | 169 | 11/11 | 2.82 |
| OURS | ext (588 h) | 98 | 0.03999 | ok | 5/5 (+5 ramp) | 9.89e-06 | E1 5; E1 5 | 27 | 2700 | 27 | 0+0 | 166 | 228 | 5692 | 250 | 10/10 | 3.46 |
| OURS | ext (600 h) | 120 | 0.04896 | failed_step (step 2, cap_hit) | 0/4 (+5 ramp) | last valid c=120: — | cap_hit 1; E1 5 | 10 | 1000 | 10 | 0+0 | 173 | 430 | 2452 | 102 | 6/6 | 4.24 |
Reference (lane DS, RK3 Δt_RK3/4; spec §3): T = 160 h: e(h) 1.90e-10, e(h/2) 2.12e-11, R 8.960, p 2.99, e_ref 3.05e-12 | T = 200 h: e(h) 1.75e-10, e(h/2) 1.95e-11, R 8.975, p 3.00, e_ref 2.80e-12 | T = 560 h: e(h) 1.69e-10, e(h/2) 1.91e-11, R 8.844, p 2.97, e_ref 2.80e-12 | T = 588 h: reference check not available yet (lane DS RK3 h, h/2) | T = 600 h: e(h) 1.69e-10, e(h/2) 1.92e-11, R 8.827, p 2.97, e_ref 2.81e-12
Pair orders ours (production), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 2→5: 3.01; 5→10: 2.20; 10→20: 3.58; 20→40: 3.61
Pair orders ours (production), ext window (p = ln(e2/e1)/ln(M2/M1), same end time only): 10→20: 3.05; 20→40: 3.71


## Taylor–Green P3 64³ — linear upwind-5 (TGVm_64)

Δt_RK3 = 2.731e-04. e_ref: see the reference line under the table.

| kind | window | M | Δt | status | steps | error (end) | clauses (steps; ramp) | n_p | n_K | cap hits | deferred (steps+ramp) | heat-CG / M⁻¹ | start f | f | wall s | f-law | CFL_ac max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OURS | base (400 h) | 1 | 2.731e-04 | ok | 399/399 (+2 ramp) | 2.11e-11 | S0_rel1e-6 399; E1 2 | 798 | 1596 | 0 | 0+0 | 23.8 | 26 | 5612 | 105 | 401/401 | 0.0249 |
| OURS | base (400 h) | 2 | 5.461e-04 | ok | 199/199 (+2 ramp) | 1.99e-10 | S0_rel1e-6 199; E1 1, S0_rel1e-6 1 | 398 | 796 | 0 | 0+0 | 30.2 | 30 | 2816 | 53.5 | 201/201 | 0.0497 |
| OURS | base (400 h) | 5 | 1.365e-03 | ok | 79/79 (+2 ramp) | 6.84e-10 | E1 68, S0_rel1e-6 11; E1 1, S0_rel1e-6 1 | 226 | 590 | 0 | 0+0 | 49 | 30 | 1820 | 37 | 81/81 | 0.124 |
| OURS | base (400 h) | 10 | 2.731e-03 | ok | 39/39 (+2 ramp) | 6.89e-09 | E1 39; E1 2 | 116 | 362 | 0 | 0+0 | 61.9 | 42 | 1076 | 22.9 | 41/41 | 0.249 |
| OURS | base (400 h) | 20 | 5.461e-03 | ok | 19/19 (+3 ramp) | 5.59e-08 | E1 19; E1 3 | 57 | 245 | 0 | 0+0 | 84.3 | 60 | 702 | 15.8 | 22/22 | 0.497 |
| OURS | base (400 h) | 50 | 0.01365 | ok | 7/7 (+4 ramp) | 1.81e-06 | E1 7; E1 4 | 21 | 214 | 0 | 0+0 | 124 | 102 | 586 | 15.3 | 11/11 | 1.24 |
| OURS | base (400 h) | 100 | 0.02731 | ok | 3/3 (+5 ramp) | 2.34e-05 | E1 3; E1 5 | 9 | 620 | 0 | 0+0 | 159 | 174 | 1438 | 64.1 | 8/8 | 2.49 |
| OURS | base (300 h) | 150 | 0.04096 | ok | 1/1 (+6 ramp) | 5.91e-05 | E1 1; E1 6 | 8 | 800 | 8 | 0+0 | 181 | 302 | 1920 | 80.5 | 7/7 | 3.73 |
| OURS | base (400 h) | 200 | 0.05461 | failed_step (step 2, FAIL_floor_gt_1e-3) | 0/1 (+6 ramp) | last valid c=200: — | FAIL_floor_gt_1e-3 1; E1 6 | 6 | 600 | 6 | 1+0 | 201 | 612 | 1826 | 79.1 | 7/7 | 4.97 |
| OURS | ext (1200 h) | 50 | 0.01365 | ok | 23/23 (+4 ramp) | 1.36e-06 | E1 23; E1 4 | 71 | 723 | 0 | 0+0 | 118 | 102 | 1736 | 46.6 | 27/27 | 1.24 |
| OURS | ext (1200 h) | 100 | 0.02731 | ok | 11/11 (+5 ramp) | 2.09e-05 | E1 11; E1 5 | 43 | 2583 | 0 | 5+0 | 156 | 174 | 5448 | 247 | 16/16 | 2.49 |
| OURS | ext (1098 h) | 122 | 0.03331 | ok | 8/8 (+5 ramp) | 4.54e-05 | E1 8; E1 5 | 32 | 3073 | 28 | 2+0 | 170 | 214 | 6440 | 288 | 13/13 | 3.03 |
| OURS | ext (1200 h) | 150 | 0.04096 | failed_step (step 8, FAIL_floor_gt_1e-3) | 6/7 (+6 ramp) | last valid c=1050: — | E1 6, FAIL_floor_gt_1e-3 1; E1 6 | 51 | 5100 | 51 | 1+0 | 187 | 302 | 10618 | 460 | 13/13 | 3.73 |
| OURS | ext (1200 h) | 200 | 0.05461 | failed_step (step 2, FAIL_floor_gt_1e-3) | 0/5 (+6 ramp) | last valid c=200: — | FAIL_floor_gt_1e-3 1; E1 6 | 6 | 600 | 6 | 1+0 | 201 | 612 | 1826 | 79.4 | 7/7 | 4.97 |
Reference (lane DS, RK3 Δt_RK3/4; spec §3): T = 300 h: e(h) 2.26e-10, e(h/2) 2.51e-11, R 9.003, p 3.00, e_ref 3.59e-12 | T = 400 h: e(h) 2.79e-10, e(h/2) 3.10e-11, R 9.003, p 3.00, e_ref 4.42e-12 | T = 1098 h: reference check not available yet (lane DS RK3 h, h/2) | T = 1200 h: e(h) 2.96e-10, e(h/2) 3.29e-11, R 9.003, p 3.00, e_ref 4.70e-12
Reference-limited (error < 10 e_ref): OURS base 1×
Pair orders ours (production), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 1→2: 3.24; 2→5: 1.34; 5→10: 3.33; 10→20: 3.02; 20→50: 3.79; 50→100: 3.70
Pair orders ours (production), ext window (p = ln(e2/e1)/ln(M2/M1), same end time only): 50→100: 3.95


Identity check (§4.3) vs the weekend cells (RK3 start there, ramp here):
- 100×: 0/3 common steps identical (ours 3, weekend 3 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x100__gt.json`; first difference step 2: ours (n_p, inner, clause) (3, [77, 71, 67], 'E1'), weekend (3, [76, 67, 66], 'E1')
- 10×: 1/39 common steps identical (ours 39, weekend 39 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x10__gt.json`; first difference step 3: ours (n_p, inner, clause) (3, [3, 3, 3], 'E1'), weekend (2, [3, 4], 'E1')
- 1×: 399/399 common steps identical (ours 399, weekend 399 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x1__gt.json`
- 20×: 2/19 common steps identical (ours 19, weekend 19 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x20__gt.json`; first difference step 2: ours (n_p, inner, clause) (3, [4, 5, 4], 'E1'), weekend (2, [4, 5], 'E1')
- 2×: 199/199 common steps identical (ours 199, weekend 199 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x2__gt.json`
- 50×: 0/7 common steps identical (ours 7, weekend 7 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x50__gt.json`; first difference step 2: ours (n_p, inner, clause) (3, [8, 13, 11], 'E1'), weekend (3, [9, 13, 12], 'E1')
- 5×: 46/79 common steps identical (ours 79, weekend 79 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x5__gt.json`; first difference step 16: ours (n_p, inner, clause) (3, [2, 3, 3], 'E1'), weekend (2, [3, 3], 'E1')

## Kelvin–Helmholtz 64³, lowest stiffness — linear upwind-5 (KHr_64)

Δt_RK3 = 3.835e-04. e_ref: see the reference line under the table.

| kind | window | M | Δt | status | steps | error (end) | clauses (steps; ramp) | n_p | n_K | cap hits | deferred (steps+ramp) | heat-CG / M⁻¹ | start f | f | wall s | f-law | CFL_ac max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OURS | base (400 h) | 1 | 3.835e-04 | ok | 399/399 (+2 ramp) | 1.54e-09 | E1 373, S0_rel1e-6 26; E1 2 | 798 | 1596 | 0 | 0+0 | 27.1 | 30 | 5616 | 105 | 401/401 | 0.0497 |
| OURS | base (400 h) | 2 | 7.669e-04 | ok | 199/199 (+2 ramp) | 6.96e-09 | E1 46, S0_rel1e-6 153; E1 2 | 402 | 853 | 0 | 0+0 | 31.3 | 30 | 2938 | 55.6 | 201/201 | 0.0995 |
| OURS | base (400 h) | 5 | 1.917e-03 | ok | 79/79 (+2 ramp) | 3.57e-08 | E1 79; E1 2 | 182 | 627 | 0 | 0+0 | 49.3 | 34 | 1810 | 37.7 | 81/81 | 0.249 |
| OURS | base (400 h) | 10 | 3.835e-03 | ok | 39/39 (+2 ramp) | 1.66e-07 | E1 39; E1 2 | 78 | 399 | 0 | 0+0 | 65 | 44 | 1076 | 23.7 | 41/41 | 0.497 |
| OURS | base (400 h) | 20 | 7.669e-03 | ok | 19/19 (+3 ramp) | 1.22e-06 | E1 19; E1 3 | 40 | 395 | 0 | 0+0 | 87.2 | 70 | 978 | 24.3 | 22/22 | 0.995 |
| OURS | base (400 h) | 50 | 0.01917 | ok | 7/7 (+4 ramp) | 2.58e-05 | E1 7; E1 4 | 21 | 1463 | 0 | 0+0 | 127 | 134 | 3116 | 138 | 11/11 | 2.49 |
| OURS | base (366 h) | 61 | 0.02339 | ok | 5/5 (+4 ramp) | 4.70e-05 | E1 5; E1 4 | 15 | 1500 | 15 | 0+0 | 135 | 166 | 3206 | 141 | 9/9 | 3.03 |
| OURS | base (375 h) | 75 | 0.02876 | ok | 4/4 (+5 ramp) | 9.15e-05 | E1 4; E1 5 | 27 | 2700 | 27 | 0+0 | 146 | 300 | 5762 | 244 | 9/9 | 3.72 |
| OURS | base (400 h) | 100 | 0.03835 | failed_step (step 2, cap_hit) | 0/3 (+5 ramp) | last valid c=100: — | cap_hit 1; E1 5 | 10 | 1000 | 10 | 3+0 | 150 | 534 | 2556 | 106 | 6/6 | 4.9 |
Reference (lane DS, RK3 Δt_RK3/4; spec §3): T = 366 h: reference check not available yet (lane DS RK3 h, h/2) | T = 375 h: e(h) 2.19e-09, e(h/2) 2.60e-10, R 8.433, p 2.89, e_ref 4.04e-11 | T = 400 h: e(h) 2.15e-09, e(h/2) 2.54e-10, R 8.459, p 2.90, e_ref 3.93e-11
Pair orders ours (production), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 1→2: 2.18; 2→5: 1.78; 5→10: 2.21; 10→20: 2.88; 20→50: 3.33


Identity check (§4.3) vs the weekend cells (RK3 start there, ramp here):
- 100×: 0/1 common steps identical (ours 1, weekend 1 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x100__gt.json`; first difference step 2: ours (n_p, inner, clause) (10, [100, 100, 100, 100, 100, 100, 100, 100, 100, 100], 'cap_hit'), weekend (6, [100, 100, 100, 100, 100, 100], 'FAIL_floor_gt_1e-3')
- 10×: 15/39 common steps identical (ours 39, weekend 39 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x10__gt.json`; first difference step 2: ours (n_p, inner, clause) (2, [5, 5], 'E1'), weekend (2, [5, 6], 'E1')
- 1×: 399/399 common steps identical (ours 399, weekend 399 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x1__gt.json`
- 20×: 0/19 common steps identical (ours 19, weekend 19 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x20__gt.json`; first difference step 2: ours (n_p, inner, clause) (2, [10, 9], 'E1'), weekend (2, [11, 9], 'E1')
- 2×: 197/199 common steps identical (ours 199, weekend 199 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x2__gt.json`; first difference step 46: ours (n_p, inner, clause) (2, [2, 3], 'S0_rel1e-6'), weekend (3, [2, 2, 3], 'E1')
- 50×: 0/7 common steps identical (ours 7, weekend 7 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x50__gt.json`; first difference step 2: ours (n_p, inner, clause) (3, [71, 61, 64], 'E1'), weekend (3, [72, 70, 62], 'E1')
- 5×: 60/79 common steps identical (ours 79, weekend 79 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x5__gt.json`; first difference step 18: ours (n_p, inner, clause) (2, [3, 4], 'E1'), weekend (2, [4, 4], 'E1')

## Ramp-cell re-check (spec 2.2 §4.3(b), from the logs)

Flags: e_est jump > 10× between consecutive steps among the first eight Δt steps; first Δt step vs the second: inner per pass > 2× or ‖G₁‖/‖G⁰‖ > 10× worse. Per-step records: `report/stage0_S_steps.md`.

- OURS|TGVL_64|x5|base+perun: e_est jump 2.43e-09→2.16e-10 (steps j=3→4)

## Consistency summary

- no findings

