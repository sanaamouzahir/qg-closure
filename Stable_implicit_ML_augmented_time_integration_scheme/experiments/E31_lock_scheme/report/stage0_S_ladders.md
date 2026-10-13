# Stage 0 — ours (Table 1, interim ramp start, pe_pfloor) on the S family: ladders

Lane S, E31 Stage 0, spec v2.2. Runner `code/e31_run.py` (lane R; sha 5c4b9a41 -> b278ba30 during the chain, options added only: oracle/ts1/conv). Jobs 25667783, 25667888 (mit_normal_gpu L40S, deterministic flag, float64, no clipping). 176 entries in `results/S/entries/`. Errors vs lane DS references (RK3 Δt_RK3/4, same reconstruction); cells run before their reference were scored afterwards by `code/e31_rescore.py` (equal to the in-run error to 1e-16 relative where both exist).

**Summary**
- f-count law: held on every step and ramp step of every cell; the only exceptions are 2 failed slab steps that stopped early (non-finite). Totals = start + steps on every entry.
- Ceilings, ours (≥ 5 accepted Δt steps, next rung failing; table below): TGV128 200×, TGV64 98×, P3 122×, KHr 61× (75× completes only 4 steps on 400 h, not counted), KHm 173×, slab 20×; WENO5-Z arm: KHr 1×, KHm 2×.
- Identity (§4.3): TGV128 120× (1200 h) vs weekend E29 base: passes and clauses equal on all 9 steps, inner within 0–5, ‖G⁰‖ within 5 % (equivalent up to the start: ramp here, RK3 then). KHr 10× linear j=2 equals the weekend E30 cell to 3 digits. TGV64: no pe_pfloor weekend cell exists.
- Table B scheme order (converged solve, ruling 8), 2→5 / 5→10: TGV128 2.37 / 2.96 — dominated by an A·M² term (A = 4.6e-13 at 400 h); not reference-limited, not solve-limited (every step stopped at ‖δ‖ ≤ 1e-12); NOT the scheme order. TGV64 2.49 / 2.88; P3 3.17 / 3.33; KHr 2.12 / 2.21; KHm 1.62 / 1.65 (weak reference check, p 1.97). Production TGV128 2→5 = −1.75 is the S0_rel1e-6 / E1 acceptance floor (production 2× error = 80× converged).
- §4.3(b) re-check: flags only TGV64 5× (e_est 11× jump j=3→4, inside the non-uniform post-ramp window) and five slab cells (plane-scale limiter flips); lane R's audit found the resets present, so no reruns.
- Findings for Sanaa: (i) KH WENO5-Z with the S settings (frozen chord) stalls at the floor from 1.4× (KHr) and 3.2× (KHm) — frozen chord vs WENO's solution-dependent weights; DS also finds RK3 near first order on WENO5-Z KH. (ii) An O(Δt²) term limits the small-M order on TGV128 / TGV64 / KH; the Stage-1 oracle cells will separate the start from a per-step source.

**Deviations from Table 1 / spec:** none in the runs. Non-divisor rungs end at floor(window/M)·M (TGV64 80× 560 h, KHr 75× 375 h, slab 3× 399 h; bisection rungs likewise). Bisection rungs: TGV64 98×, P3 122×, KHr 61×, KHm 173×, slab 32× (bracket 1.6 after the one allowed bisection), TGV128 245× (3 steps on 1200 h: informative only), KHr-WENO 1.4×, KHm-WENO 3.2×. Old TIGHT cells quarantined by lane R and not used. Variant ledger: none tried — Table 1 only, plus the spec's `+conv` scheme-order arm.

**§4.3(b) flag, Taylor–Green 64³ at 5× (owed addendum).** The cell is `OURS|TGVL_64|x5|base`: Δt = 5 × 4.080e-4 = 2.040e-3, Δx 1/64, 200 h window, ramp K = 1 (two ramp steps of 2.5 Δt_RK3).
- **Which criterion fired:** the e_est jump of more than 10× between consecutive steps. The kept-space criterion (inner/pass more than 2×, or ‖G₁‖/‖G⁰‖ more than 10× worse at the first Δt step) did not fire.
- **e_est per step** (E1's raw e of the accepted iterate):

| step | ramp 1 | ramp 2 | j=2 | j=3 | j=4 | j=5 | j=6 | j=7 | j=8 | j=9 | j=10 | j=11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e_est | 8.77e-9 | 1.01e-9 | 7.28e-9 | 2.427e-9 | **2.186e-10** | 8.25e-11 | 8.40e-11 | 7.78e-11 | 7.21e-11 | 8.74e-11 | 7.94e-11 | 6.40e-11 |

  - The flag is j=3 → j=4: 2.427e-9 / 2.186e-10 = 11.1×.
  - The steady level from j=5 on is about 8e-11. j=2 is 90× above it and j=3 is 30× above. These are the steps whose five-node window still holds the ramp's half-size nodes, where the step-1 fallback estimator is used (the §4.2a non-uniform window).
  - The guarded e_g (the maximum of the last three accepted e) therefore stays at 7.28e-9 through j=5 and at 2.43e-9 at j=6. It reaches the steady level only at j=7–8. E1's tolerance was 30–90× looser on j=2–6.
- **Inner iterations and contraction ‖G_{k+1}‖/‖G_k‖ per pass:**

| step | passes | inner per pass | contraction per pass |
|---|---|---|---|
| ramp 1 | 2 | 2, 2 | 2.30e-3, 2.19e-3 |
| ramp 2 | 3 | 2, 2, 3 | 2.31e-3, 2.20e-3, 2.89e-4 |
| j=2 (first Δt step) | 2 | 3, 3 | 1.27e-3, 1.77e-3 |
| j=3 | 3 | 3, 3, 3 | 1.28e-3, 1.74e-3, 2.94e-3 |
| j=4 to j=11 | 3 | 3, 3, 3 | ≈1.1–1.3e-3, 1.6–1.7e-3, ≈2.9e-3 |

  - First versus second Δt step: 3.0 versus 3.0 inner iterations per pass, and ‖G₁‖/‖G⁰‖ of 1.27e-3 versus 1.28e-3. The kept space is clean.
  - The only visible effect of the loose e_g is that j=2 was accepted after 2 passes, where later steps take 3.
- **Reading:** this is an estimator transient after the ramp, not a reset defect. Lane R's audit found the resets present, so there is no rerun. The end error is unaffected: production 1.32e-9 against converged-solve 1.25e-9 at 200 h.

Lane S, E31. Built by `code/S/s_report.py` from `results/S/entries/*.json` (+ `results/S/rescore/`). Runner `code/e31_run.py` (lane R). Units: M × Δt_RK3. Steps = scheme steps at Δt (ramp counted apart). f = raw f calls from t0 to the window end, start included; wall device-synced, compile excluded. Error = scheme norm at the window end vs the case's RK3 Δt_RK3/4 reference of the SAME reconstruction. Steps column = ACCEPTED scheme steps / planned (the runner's `steps_done` also counts the failed attempt). TIGHT rows: ‖G‖ ≤ 1e-9‖G0‖, cap 50, at every step incl. the ramp; steps column = steps that reached 1e-9; n_p = sum of best passes; f = ts1 history + Σ step f.

## Ceilings — ours, Table A input (spec §1 admissible Δt; ≥ 5 accepted Δt steps, no failed step)

| case | recon | largest admissible M (Δt, window, steps, CFL_ac) | smallest failed M (window, step, clause) | completed with < 5 steps (not counted) |
|---|---|---|---|---|
| Taylor–Green 128³ | UPWIND5 | 200× (Δt 0.0204, ext 1200 h, 5 steps, 3.56) | 245× (ext 980 h, step j=2, cap_hit; CFL 4.36) | 120× (base, 2 steps), 150× (base, 1 steps), 200× (base, 1 steps), 80× (base, 4 steps) |
| Taylor–Green 64³ | UPWIND5 | 98× (Δt 0.03999, ext 588 h, 5 steps, 3.46) | 120× (ext 600 h, step j=2, cap_hit; CFL 4.24) | 40× (base, 4 steps), 80× (base, 1 steps) |
| Taylor–Green P3 64³ | UPWIND5 | 122× (Δt 0.03331, ext 1098 h, 8 steps, 3.03) | 150× (ext 1200 h, step j=8, FAIL_floor_gt_1e-3; CFL 3.73) | 100× (base, 3 steps), 150× (base, 1 steps) |
| Kelvin–Helmholtz 64³, lowest stiffness | UPWIND5 | 61× (Δt 0.02339, base 366 h, 5 steps, 3.03) | 100× (base 400 h, step j=2, cap_hit; CFL 4.9) | 75× (base, 4 steps) |
| Kelvin–Helmholtz 64³, lowest stiffness | WENO5Z | 1× (Δt 3.835e-04, base 400 h, 399 steps, 0.0497) | 1.4× (base 399.0 h, step j=76, cap_hit; CFL 0.0686) | — |
| Kelvin–Helmholtz 64³, largest Mach | UPWIND5 | 173× (Δt 0.01949, ext 1038 h, 5 steps, 2.7) | 200× (base 400 h, step j=2, FAIL_floor_gt_1e-3; CFL 3.12) | 100× (base, 3 steps), 150× (base, 1 steps) |
| Kelvin–Helmholtz 64³, largest Mach | WENO5Z | 2× (Δt 2.253e-04, base 400 h, 199 steps, 0.0312) | 3.2× (base 400.0 h, step j=16, FAIL_floor_gt_1e-3; CFL 0.0499) | — |
| slab with pressure 64³ | UPWIND5 | 20× (Δt 0.02459, base 400 h, 19 steps, 0.844) | 32× (base 384 h, step j=4, nonfinite; CFL 1.35) | — |

## Taylor–Green 128³ — linear upwind-5 (TGVL_128)

Δt_RK3 = 1.020e-04. e_ref: see the reference line under the table.

| kind | window | M | Δt | status | steps | error (end) | clauses (steps; ramp) | n_p | n_K | cap hits | deferred (steps+ramp) | heat-CG / M⁻¹ | start f | f | wall s | f-law | CFL_ac max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OURS | base (400 h) | 2 | 2.040e-04 | ok | 199/199 (+2 ramp) | 1.53e-10 | S0_rel1e-6 199; E1 2 | 398 | 796 | 0 | 0+0 | 20.3 | 30 | 2816 | 294 | 201/201 | 0.0356 |
| OURS | base (400 h) | 5 | 5.100e-04 | ok | 79/79 (+2 ramp) | 3.08e-11 | E1 2, S0_rel1e-6 77; E1 1, S0_rel1e-6 1 | 237 | 502 | 0 | 0+0 | 28.4 | 30 | 1666 | 182 | 81/81 | 0.089 |
| OURS | base (400 h) | 10 | 1.020e-03 | ok | 39/39 (+2 ramp) | 1.33e-10 | E1 23, S0_rel1e-6 16; E1 2 | 117 | 346 | 0 | 0+0 | 40.5 | 46 | 1050 | 125 | 41/41 | 0.178 |
| OURS | base (400 h) | 20 | 2.040e-03 | ok | 19/19 (+3 ramp) | 1.61e-09 | E1 9, S0_rel1e-6 10; E1 3 | 57 | 225 | 0 | 0+0 | 52.9 | 70 | 672 | 86.8 | 22/22 | 0.356 |
| OURS | base (400 h) | 40 | 4.080e-03 | ok | 9/9 (+4 ramp) | 4.27e-08 | E1 2, S0_rel1e-6 7; E1 4 | 33 | 202 | 0 | 0+0 | 67.3 | 102 | 590 | 85.8 | 13/13 | 0.712 |
| OURS | base (400 h) | 80 | 8.160e-03 | ok | 4/4 (+5 ramp) | 2.58e-07 | E1 4; E1 5 | 8 | 154 | 0 | 0+0 | 82.2 | 144 | 476 | 77.5 | 9/9 | 1.42 |
| OURS | base (360 h) | 120 | 0.01224 | ok | 2/2 (+5 ramp) | 7.14e-07 | E1 2; E1 4, S0_rel1e-6 1 | 4 | 214 | 0 | 0+0 | 94.6 | 174 | 614 | 111 | 7/7 | 2.14 |
| OURS | base (300 h) | 150 | 0.0153 | ok | 1/1 (+6 ramp) | 9.43e-07 | E1 1; E1 4, S0_rel1e-6 2 | 3 | 296 | 2 | 0+0 | 94.2 | 228 | 828 | 150 | 7/7 | 2.67 |
| OURS | base (400 h) | 200 | 0.0204 | ok | 1/1 (+6 ramp) | 1.62e-06 | E1 1; E1 4, S0_rel1e-6 2 | 7 | 700 | 7 | 0+0 | 98.6 | 260 | 1676 | 320 | 7/7 | 3.56 |
| OURS | ext (1200 h) | 10 | 1.020e-03 | ok | 119/119 (+2 ramp) | 1.08e-09 | E1 24, S0_rel1e-6 95; E1 2 | 340 | 953 | 0 | 0+0 | 39.9 | 46 | 2870 | 339 | 121/121 | 0.178 |
| OURS | ext (1200 h) | 20 | 2.040e-03 | ok | 59/59 (+3 ramp) | 1.14e-09 | E1 9, S0_rel1e-6 50; E1 3 | 177 | 705 | 0 | 0+0 | 54.1 | 70 | 1952 | 256 | 62/62 | 0.356 |
| OURS | ext (1200 h) | 40 | 4.080e-03 | ok | 29/29 (+4 ramp) | 2.70e-08 | E1 7, S0_rel1e-6 22; E1 4 | 110 | 652 | 0 | 0+0 | 67.6 | 102 | 1684 | 250 | 33/33 | 0.712 |
| OURS | ext (1200 h) | 80 | 8.160e-03 | ok | 14/14 (+5 ramp) | 2.04e-07 | E1 14; E1 5 | 35 | 651 | 0 | 0+0 | 87.3 | 144 | 1544 | 280 | 19/19 | 1.42 |
| OURS | ext (1200 h) | 120 | 0.01224 | ok | 9/9 (+5 ramp) | 6.02e-07 | E1 9; E1 4, S0_rel1e-6 1 | 20 | 1047 | 0 | 0+0 | 101 | 174 | 2326 | 458 | 14/14 | 2.14 |
| OURS | ext (1200 h) | 150 | 0.0153 | ok | 7/7 (+6 ramp) | 9.03e-07 | E1 7; E1 4, S0_rel1e-6 2 | 16 | 1557 | 9 | 0+0 | 103 | 228 | 3388 | 670 | 13/13 | 2.67 |
| OURS | ext (1200 h) | 200 | 0.0204 | ok | 5/5 (+6 ramp) | 1.29e-06 | E1 5; E1 4, S0_rel1e-6 2 | 40 | 4000 | 40 | 0+0 | 112 | 260 | 8350 | 1.72e+03 | 11/11 | 3.56 |
| OURS | ext (980 h) | 245 | 0.02499 | failed_step (step 2, cap_hit) | 0/3 (+6 ramp) | last valid c=245: — | cap_hit 1; E1 5, S0_rel1e-6 1 | 10 | 1000 | 10 | 0+0 | 107 | 448 | 2470 | 490 | 7/7 | 4.36 |
| OURS | ext (1200 h) | 300 | 0.0306 | failed_step (step 2, FAIL_floor_gt_1e-3) | 0/3 (+7 ramp) | last valid c=300: 9.43e-07 | FAIL_floor_gt_1e-3 1; E1 5, S0_rel1e-6 2 | 5 | 500 | 5 | 1+0 | 118 | 828 | 1840 | 367 | 8/8 | 5.34 |
| CONV | base (400 h) | 2 | 2.040e-04 | ok | 199/199 (+2 ramp) | 1.92e-12 | S0_dconv_diag 199; S0_dconv_diag 2 | 796 | 1592 | 0 | 199+0 | 20.7 | 42 | 5216 | 555 | 201/201 | 0.0356 |
| CONV | base (400 h) | 5 | 5.100e-04 | ok | 79/79 (+2 ramp) | 1.68e-11 | S0_dconv_diag 79; S0_dconv_diag 2 | 367 | 841 | 0 | 51+0 | 28.9 | 54 | 2628 | 295 | 81/81 | 0.089 |
| CONV | base (400 h) | 10 | 1.020e-03 | ok | 39/39 (+2 ramp) | 1.31e-10 | S0_dconv_diag 39; S0_dconv_diag 2 | 166 | 493 | 0 | 10+0 | 40.6 | 62 | 1458 | 177 | 41/41 | 0.178 |
| ONE | ts100 (100 h) | 2 | 2.040e-04 | ok | 1 step from t_s = 100 h | 2.21e-12 | S0_rel1e-6; — | 2 | 4 | 0 | 0+0 | 20.5 | 0 | 14 | 1.47 | True | — |
| ONE | ts100 (100 h) | 5 | 5.100e-04 | ok | 1 step from t_s = 100 h | 3.61e-13 | S0_rel1e-6; — | 3 | 7 | 0 | 0+0 | 29 | 0 | 22 | 2.45 | True | — |
| ONE | ts100 (100 h) | 10 | 1.020e-03 | ok | 1 step from t_s = 100 h | 1.88e-11 | E1; — | 3 | 9 | 0 | 0+0 | 40.9 | 0 | 26 | 3.12 | True | — |
| ONE | ts100 (100 h) | 20 | 2.040e-03 | ok | 1 step from t_s = 100 h | 2.84e-10 | E1; — | 3 | 11 | 0 | 0+0 | 52.5 | 0 | 30 | 3.9 | True | — |
| ONE | ts100 (100 h) | 40 | 4.080e-03 | ok | 1 step from t_s = 100 h | 6.84e-09 | S0_rel1e-6; — | 4 | 24 | 0 | 0+0 | 69 | 0 | 58 | 8.84 | True | — |
| ONE | ts100 (100 h) | 80 | 8.160e-03 | ok | 1 step from t_s = 100 h | 1.33e-07 | E1; — | 2 | 39 | 0 | 0+0 | 79.7 | 0 | 84 | 14.8 | True | — |
Reference (lane DS, RK3 Δt_RK3/4; spec §3): T = 300 h: e(h) 4.01e-12, e(h/2) 4.48e-13, R 8.955, p 2.99, e_ref 6.43e-14 | T = 360 h: e(h) 4.05e-12, e(h/2) 4.52e-13, R 8.957, p 2.99, e_ref 6.50e-14 | T = 400 h: e(h) 4.06e-12, e(h/2) 4.54e-13, R 8.958, p 2.99, e_ref 6.52e-14 | T = 980 h: e(h) 3.53e-12, e(h/2) 4.04e-13, R 8.743, p 2.95, e_ref 5.99e-14 | T = 1200 h: e(h) 3.34e-12, e(h/2) 3.85e-13, R 8.669, p 2.94, e_ref 5.78e-14
Pair orders ours (production), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 2→5: -1.75; 5→10: 2.11; 10→20: 3.60; 20→40: 4.73; 40→80: 2.59
Pair orders ours (production), ext window (p = ln(e2/e1)/ln(M2/M1), same end time only): 10→20: 0.08; 20→40: 4.57; 40→80: 2.92; 80→120: 2.66; 120→150: 1.82; 150→200: 1.25
Pair orders ours (converged solve, Table B scheme order), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 2→5: 2.37; 5→10: 2.96


Consistency findings:
- errors non-monotone in M (base window): 2→5 (1.53e-10 → 3.08e-11)

Identity check (§4.3) vs the weekend cells (RK3 start there, ramp here):
- 10×: 39/39 common steps identical (ours 39, weekend 39 steps) vs `E27_order4_recovery/results/GATE_TP/entries/NEW__TGVL_128__x10__gt.json`
- 120×: 1/2 common steps identical (ours 2, weekend 2 steps) vs `E27_order4_recovery/results/GATE_TP/entries/NEW__TGVL_128__x120__gt.json`; first difference step 3: ours (n_p, inner, clause) (2, [50, 67], 'E1'), weekend (2, [50, 62], 'E1')
- 150×: 1/1 common steps identical (ours 1, weekend 1 steps) vs `E27_order4_recovery/results/GATE_TP/entries/NEW__TGVL_128__x150__gt.json`
- 200×: 1/1 common steps identical (ours 1, weekend 1 steps) vs `E27_order4_recovery/results/GATE_TP/entries/NEW__TGVL_128__x200__gt.json`
- 20×: 19/19 common steps identical (ours 19, weekend 19 steps) vs `E27_order4_recovery/results/GATE_TP/entries/NEW__TGVL_128__x20__gt.json`
- 40×: 9/9 common steps identical (ours 9, weekend 9 steps) vs `E27_order4_recovery/results/GATE_TP/entries/NEW__TGVL_128__x40__gt.json`
- 80×: 1/4 common steps identical (ours 4, weekend 4 steps) vs `E27_order4_recovery/results/GATE_TP/entries/NEW__TGVL_128__x80__gt.json`; first difference step 3: ours (n_p, inner, clause) (2, [19, 19], 'E1'), weekend (2, [20, 19], 'E1')

## Taylor–Green 64³ — linear upwind-5 (TGVL_64)

Δt_RK3 = 4.080e-04. e_ref: see the reference line under the table.

| kind | window | M | Δt | status | steps | error (end) | clauses (steps; ramp) | n_p | n_K | cap hits | deferred (steps+ramp) | heat-CG / M⁻¹ | start f | f | wall s | f-law | CFL_ac max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OURS | base (200 h) | 2 | 8.160e-04 | ok | 99/99 (+2 ramp) | 1.29e-10 | E1 49, S0_rel1e-6 50; E1 2 | 297 | 594 | 0 | 0+0 | 21 | 30 | 2010 | 36.7 | 101/101 | 0.0706 |
| OURS | base (200 h) | 5 | 2.040e-03 | ok | 39/39 (+2 ramp) | 1.32e-09 | E1 39; E1 2 | 116 | 348 | 0 | 0+0 | 29.9 | 38 | 1044 | 20.8 | 41/41 | 0.176 |
| OURS | base (200 h) | 10 | 4.080e-03 | ok | 19/19 (+2 ramp) | 9.18e-09 | E1 19; E1 2 | 57 | 235 | 0 | 0+0 | 40.8 | 38 | 660 | 14.3 | 21/21 | 0.353 |
| OURS | base (200 h) | 20 | 8.160e-03 | ok | 9/9 (+3 ramp) | 1.11e-07 | E1 9; E1 3 | 20 | 141 | 0 | 0+0 | 53.4 | 70 | 410 | 9.72 | 12/12 | 0.706 |
| OURS | base (200 h) | 40 | 0.01632 | ok | 4/4 (+4 ramp) | 1.36e-06 | E1 4; E1 4 | 8 | 139 | 0 | 0+0 | 68 | 114 | 416 | 11.4 | 8/8 | 1.41 |
| OURS | base (160 h) | 80 | 0.03264 | ok | 1/1 (+5 ramp) | 7.71e-06 | E1 1; E1 5 | 3 | 300 | 2 | 0+0 | 88.5 | 184 | 792 | 33 | 6/6 | 2.82 |
| OURS | ext (600 h) | 10 | 4.080e-03 | ok | 59/59 (+2 ramp) | 5.74e-09 | E1 59; E1 2 | 177 | 720 | 0 | 0+0 | 41.3 | 38 | 1950 | 42.4 | 61/61 | 0.353 |
| OURS | ext (600 h) | 20 | 8.160e-03 | ok | 29/29 (+3 ramp) | 4.78e-08 | E1 29; E1 3 | 70 | 471 | 0 | 0+0 | 54.3 | 70 | 1210 | 29 | 32/32 | 0.706 |
| OURS | ext (600 h) | 40 | 0.01632 | ok | 14/14 (+4 ramp) | 6.22e-07 | E1 14; E1 4 | 30 | 540 | 0 | 0+0 | 71.1 | 114 | 1282 | 37 | 18/18 | 1.41 |
| OURS | ext (560 h) | 80 | 0.03264 | ok | 6/6 (+5 ramp) | 5.38e-06 | E1 6; E1 5 | 18 | 1800 | 17 | 0+0 | 91 | 184 | 3832 | 178 | 11/11 | 2.82 |
| OURS | ext (588 h) | 98 | 0.03999 | ok | 5/5 (+5 ramp) | 9.90e-06 | E1 5; E1 5 | 27 | 2700 | 27 | 0+0 | 97.2 | 234 | 5698 | 258 | 10/10 | 3.46 |
| OURS | ext (600 h) | 120 | 0.04896 | failed_step (step 2, cap_hit) | 0/4 (+5 ramp) | last valid c=120: 3.77e-06 | cap_hit 1; E1 5 | 10 | 1000 | 10 | 0+0 | 98.9 | 422 | 2444 | 107 | 6/6 | 4.24 |
| CONV | base (200 h) | 2 | 8.160e-04 | ok | 99/99 (+2 ramp) | 1.28e-10 | S0_dconv_diag 99; S0_dconv_diag 2 | 396 | 807 | 0 | 0+2 | 21.5 | 54 | 2658 | 49.1 | 101/101 | 0.0706 |
| CONV | base (200 h) | 5 | 2.040e-03 | ok | 39/39 (+2 ramp) | 1.25e-09 | S0_dconv_diag 39; S0_dconv_diag 2 | 159 | 477 | 0 | 3+0 | 29.9 | 62 | 1412 | 28.4 | 41/41 | 0.176 |
| CONV | base (200 h) | 10 | 4.080e-03 | ok | 19/19 (+2 ramp) | 9.21e-09 | S0_dconv_diag 19; S0_dconv_diag 2 | 95 | 400 | 0 | 19+2 | 40.2 | 86 | 1114 | 25.1 | 21/21 | 0.353 |
| ONE | ts100 (100 h) | 2 | 8.160e-04 | ok | 1 step from t_s = 100 h | 1.73e-11 | E1; — | 3 | 6 | 0 | 0+0 | 21 | 0 | 20 | 0.364 | True | — |
| ONE | ts100 (100 h) | 5 | 2.040e-03 | ok | 1 step from t_s = 100 h | 5.73e-10 | E1; — | 3 | 9 | 0 | 0+0 | 30.3 | 0 | 26 | 0.517 | True | — |
| ONE | ts100 (100 h) | 10 | 4.080e-03 | ok | 1 step from t_s = 100 h | 4.21e-09 | E1; — | 3 | 12 | 0 | 0+0 | 40.6 | 0 | 32 | 0.694 | True | — |
| ONE | ts100 (100 h) | 20 | 8.160e-03 | ok | 1 step from t_s = 100 h | 2.74e-08 | E1; — | 2 | 15 | 0 | 0+0 | 53 | 0 | 36 | 0.871 | True | — |
| ONE | ts100 (100 h) | 40 | 0.01632 | ok | 1 step from t_s = 100 h | 5.43e-07 | E1; — | 2 | 35 | 0 | 0+0 | 68.4 | 0 | 76 | 2.19 | True | — |
| ONE | ts100 (100 h) | 80 | 0.03264 | ok | 1 step from t_s = 100 h | 5.60e-06 | E1; — | 3 | 297 | 2 | 0+0 | 88.7 | 0 | 602 | 28.2 | True | — |
Reference (lane DS, RK3 Δt_RK3/4; spec §3): T = 160 h: e(h) 1.90e-10, e(h/2) 2.12e-11, R 8.960, p 2.99, e_ref 3.05e-12 | T = 200 h: e(h) 1.75e-10, e(h/2) 1.95e-11, R 8.975, p 3.00, e_ref 2.80e-12 | T = 560 h: e(h) 1.69e-10, e(h/2) 1.91e-11, R 8.844, p 2.97, e_ref 2.80e-12 | T = 588 h: reference check not available yet (lane DS RK3 h, h/2) | T = 600 h: e(h) 1.69e-10, e(h/2) 1.92e-11, R 8.827, p 2.97, e_ref 2.81e-12
Pair orders ours (production), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 2→5: 2.54; 5→10: 2.80; 10→20: 3.60; 20→40: 3.61
Pair orders ours (production), ext window (p = ln(e2/e1)/ln(M2/M1), same end time only): 10→20: 3.06; 20→40: 3.70
Pair orders ours (converged solve, Table B scheme order), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 2→5: 2.49; 5→10: 2.88


## Taylor–Green P3 64³ — linear upwind-5 (TGVm_64)

Δt_RK3 = 2.731e-04. e_ref: see the reference line under the table.

| kind | window | M | Δt | status | steps | error (end) | clauses (steps; ramp) | n_p | n_K | cap hits | deferred (steps+ramp) | heat-CG / M⁻¹ | start f | f | wall s | f-law | CFL_ac max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OURS | base (400 h) | 1 | 2.731e-04 | ok | 399/399 (+2 ramp) | 2.10e-11 | S0_rel1e-6 399; E1 2 | 798 | 1596 | 0 | 0+0 | 12.5 | 26 | 5612 | 98 | 401/401 | 0.0249 |
| OURS | base (400 h) | 2 | 5.461e-04 | ok | 199/199 (+2 ramp) | 1.99e-10 | S0_rel1e-6 199; E1 1, S0_rel1e-6 1 | 398 | 796 | 0 | 0+0 | 18 | 30 | 2816 | 50 | 201/201 | 0.0497 |
| OURS | base (400 h) | 5 | 1.365e-03 | ok | 79/79 (+2 ramp) | 6.82e-10 | E1 57, S0_rel1e-6 22; E1 1, S0_rel1e-6 1 | 207 | 534 | 0 | 0+0 | 28.7 | 30 | 1670 | 32.2 | 81/81 | 0.124 |
| OURS | base (400 h) | 10 | 2.731e-03 | ok | 39/39 (+2 ramp) | 6.91e-09 | E1 39; E1 2 | 115 | 386 | 0 | 0+0 | 37.8 | 42 | 1122 | 23.5 | 41/41 | 0.249 |
| OURS | base (400 h) | 20 | 5.461e-03 | ok | 19/19 (+3 ramp) | 5.60e-08 | E1 19; E1 3 | 56 | 260 | 0 | 0+0 | 51.5 | 60 | 730 | 17.3 | 22/22 | 0.497 |
| OURS | base (400 h) | 50 | 0.01365 | ok | 7/7 (+4 ramp) | 1.92e-06 | E1 7; E1 4 | 21 | 217 | 0 | 0+0 | 79.2 | 100 | 590 | 16.5 | 11/11 | 1.24 |
| OURS | base (400 h) | 100 | 0.02731 | ok | 3/3 (+5 ramp) | 2.35e-05 | E1 3; E1 5 | 9 | 642 | 0 | 0+0 | 108 | 178 | 1486 | 71 | 8/8 | 2.49 |
| OURS | base (300 h) | 150 | 0.04096 | ok | 1/1 (+6 ramp) | 5.71e-05 | E1 1; E1 6 | 9 | 900 | 9 | 0+0 | 125 | 280 | 2100 | 97.9 | 7/7 | 3.73 |
| OURS | base (400 h) | 200 | 0.05461 | failed_step (step 2, FAIL_floor_gt_1e-3) | 0/1 (+6 ramp) | last valid c=200: 1.12e-05 | FAIL_floor_gt_1e-3 1; E1 6 | 5 | 500 | 5 | 1+0 | 132 | 616 | 1628 | 78.3 | 7/7 | 4.97 |
| OURS | ext (1200 h) | 50 | 0.01365 | ok | 23/23 (+4 ramp) | 1.45e-06 | E1 23; E1 4 | 69 | 727 | 0 | 0+0 | 74.2 | 100 | 1738 | 48.6 | 27/27 | 1.24 |
| OURS | ext (1200 h) | 100 | 0.02731 | ok | 11/11 (+5 ramp) | 2.07e-05 | E1 11; E1 5 | 41 | 2539 | 0 | 5+0 | 101 | 178 | 5360 | 258 | 16/16 | 2.49 |
| OURS | ext (1098 h) | 122 | 0.03331 | ok | 8/8 (+5 ramp) | 4.52e-05 | E1 8; E1 5 | 31 | 2985 | 29 | 2+0 | 111 | 214 | 6262 | 297 | 13/13 | 3.03 |
| OURS | ext (1200 h) | 150 | 0.04096 | failed_step (step 8, FAIL_floor_gt_1e-3) | 6/7 (+6 ramp) | last valid c=1050: 1.02e-04 | E1 6, FAIL_floor_gt_1e-3 1; E1 6 | 52 | 5200 | 52 | 1+0 | 121 | 280 | 10798 | 515 | 13/13 | 3.73 |
| OURS | ext (1200 h) | 200 | 0.05461 | failed_step (step 2, FAIL_floor_gt_1e-3) | 0/5 (+6 ramp) | last valid c=200: 1.12e-05 | FAIL_floor_gt_1e-3 1; E1 6 | 5 | 500 | 5 | 1+0 | 132 | 616 | 1628 | 78.5 | 7/7 | 4.97 |
| CONV | base (400 h) | 2 | 5.461e-04 | ok | 199/199 (+2 ramp) | 3.74e-11 | S0_dconv_diag 199; S0_dconv_diag 2 | 757 | 1514 | 0 | 160+0 | 18.4 | 42 | 4982 | 90.6 | 201/201 | 0.0497 |
| CONV | base (400 h) | 5 | 1.365e-03 | ok | 79/79 (+2 ramp) | 6.86e-10 | S0_dconv_diag 79; S0_dconv_diag 2 | 294 | 795 | 0 | 57+2 | 28.4 | 54 | 2390 | 47.1 | 81/81 | 0.124 |
| CONV | base (400 h) | 10 | 2.731e-03 | ok | 39/39 (+2 ramp) | 6.90e-09 | S0_dconv_diag 39; S0_dconv_diag 2 | 156 | 509 | 0 | 35+2 | 37.2 | 66 | 1474 | 30.7 | 41/41 | 0.249 |
| ONE | ts100 (100 h) | 1 | 2.731e-04 | ok | 1 step from t_s = 100 h | 9.64e-14 | S0_rel1e-6; — | 2 | 4 | 0 | 0+0 | 12.8 | 0 | 14 | 0.244 | True | — |
| ONE | ts100 (100 h) | 2 | 5.461e-04 | ok | 1 step from t_s = 100 h | 1.75e-12 | S0_rel1e-6; — | 2 | 4 | 0 | 0+0 | 18 | 0 | 14 | 0.251 | True | — |
| ONE | ts100 (100 h) | 5 | 1.365e-03 | ok | 1 step from t_s = 100 h | 5.02e-12 | E1; — | 2 | 6 | 0 | 0+0 | 29.5 | 0 | 18 | 0.358 | True | — |
| ONE | ts100 (100 h) | 10 | 2.731e-03 | ok | 1 step from t_s = 100 h | 1.60e-10 | E1; — | 3 | 10 | 0 | 0+0 | 38.2 | 0 | 28 | 0.581 | True | — |
| ONE | ts100 (100 h) | 20 | 5.461e-03 | ok | 1 step from t_s = 100 h | 5.00e-09 | E1; — | 3 | 14 | 0 | 0+0 | 52.1 | 0 | 36 | 0.834 | True | — |
| ONE | ts100 (100 h) | 50 | 0.01365 | ok | 1 step from t_s = 100 h | 4.44e-07 | E1; — | 3 | 33 | 0 | 0+0 | 80 | 0 | 74 | 2.17 | True | — |
| ONE | ts100 (100 h) | 100 | 0.02731 | ok | 1 step from t_s = 100 h | 1.07e-05 | E1; — | 3 | 206 | 0 | 0+0 | 111 | 0 | 420 | 21.2 | True | — |
Reference (lane DS, RK3 Δt_RK3/4; spec §3): T = 300 h: e(h) 2.26e-10, e(h/2) 2.51e-11, R 9.003, p 3.00, e_ref 3.59e-12 | T = 400 h: e(h) 2.79e-10, e(h/2) 3.10e-11, R 9.003, p 3.00, e_ref 4.42e-12 | T = 1098 h: reference check not available yet (lane DS RK3 h, h/2) | T = 1200 h: e(h) 2.96e-10, e(h/2) 3.29e-11, R 9.003, p 3.00, e_ref 4.70e-12
Reference-limited (error < 10 e_ref): OURS base 1×, CONV base 2×
Pair orders ours (production), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 1→2: 3.24; 2→5: 1.35; 5→10: 3.34; 10→20: 3.02; 20→50: 3.86; 50→100: 3.61
Pair orders ours (production), ext window (p = ln(e2/e1)/ln(M2/M1), same end time only): 50→100: 3.84
Pair orders ours (converged solve, Table B scheme order), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 2→5: 3.17; 5→10: 3.33


Identity check (§4.3) vs the weekend cells (RK3 start there, ramp here):
- 100×: 0/3 common steps identical (ours 3, weekend 3 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x100__gt.json`; first difference step 2: ours (n_p, inner, clause) (3, [77, 70, 68], 'E1'), weekend (3, [76, 67, 66], 'E1')
- 10×: 39/39 common steps identical (ours 39, weekend 39 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x10__gt.json`
- 1×: 399/399 common steps identical (ours 399, weekend 399 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x1__gt.json`
- 20×: 19/19 common steps identical (ours 19, weekend 19 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x20__gt.json`
- 2×: 199/199 common steps identical (ours 199, weekend 199 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x2__gt.json`
- 50×: 0/7 common steps identical (ours 7, weekend 7 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x50__gt.json`; first difference step 2: ours (n_p, inner, clause) (3, [9, 13, 13], 'E1'), weekend (3, [9, 13, 12], 'E1')
- 5×: 79/79 common steps identical (ours 79, weekend 79 steps) vs `E30_case_breadth/results/OURS/entries/NEW__TGVm_64__x5__gt.json`

## Kelvin–Helmholtz 64³, lowest stiffness — linear upwind-5 (KHr_64)

Δt_RK3 = 3.835e-04. e_ref: see the reference line under the table.

| kind | window | M | Δt | status | steps | error (end) | clauses (steps; ramp) | n_p | n_K | cap hits | deferred (steps+ramp) | heat-CG / M⁻¹ | start f | f | wall s | f-law | CFL_ac max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OURS | base (400 h) | 1 | 3.835e-04 | ok | 399/399 (+2 ramp) | 1.54e-09 | E1 373, S0_rel1e-6 26; E1 2 | 798 | 1596 | 0 | 0+0 | 14.4 | 30 | 5616 | 98.3 | 401/401 | 0.0497 |
| OURS | base (400 h) | 2 | 7.669e-04 | ok | 199/199 (+2 ramp) | 6.92e-09 | E1 46, S0_rel1e-6 153; E1 2 | 402 | 852 | 0 | 0+0 | 18.4 | 30 | 2936 | 52.8 | 201/201 | 0.0995 |
| OURS | base (400 h) | 5 | 1.917e-03 | ok | 79/79 (+2 ramp) | 3.57e-08 | E1 79; E1 2 | 182 | 646 | 0 | 0+0 | 29.3 | 34 | 1848 | 36.6 | 81/81 | 0.249 |
| OURS | base (400 h) | 10 | 3.835e-03 | ok | 39/39 (+2 ramp) | 1.66e-07 | E1 39; E1 2 | 78 | 422 | 0 | 0+0 | 39.1 | 44 | 1122 | 24.7 | 41/41 | 0.497 |
| OURS | base (400 h) | 20 | 7.669e-03 | ok | 19/19 (+3 ramp) | 1.21e-06 | E1 19; E1 3 | 38 | 394 | 0 | 0+0 | 54.5 | 72 | 974 | 24.4 | 22/22 | 0.995 |
| OURS | base (400 h) | 50 | 0.01917 | ok | 7/7 (+4 ramp) | 2.58e-05 | E1 7; E1 4 | 21 | 1468 | 0 | 0+0 | 81.4 | 140 | 3132 | 144 | 11/11 | 2.49 |
| OURS | base (366 h) | 61 | 0.02339 | ok | 5/5 (+4 ramp) | 4.70e-05 | E1 5; E1 4 | 15 | 1500 | 15 | 0+0 | 86.7 | 170 | 3210 | 145 | 9/9 | 3.03 |
| OURS | base (375 h) | 75 | 0.02876 | ok | 4/4 (+5 ramp) | 9.07e-05 | E1 4; E1 5 | 27 | 2700 | 27 | 0+0 | 94.1 | 302 | 5764 | 259 | 9/9 | 3.72 |
| OURS | base (400 h) | 100 | 0.03835 | failed_step (step 2, cap_hit) | 0/3 (+5 ramp) | last valid c=100: 2.88e-05 | cap_hit 1; E1 5 | 10 | 1000 | 10 | 3+0 | 95.9 | 554 | 2576 | 114 | 6/6 | 4.9 |
| CONV | base (400 h) | 2 | 7.669e-04 | ok | 199/199 (+2 ramp) | 5.13e-09 | S0_dconv_diag 199; S0_dconv_diag 2 | 796 | 2034 | 0 | 171+0 | 19.6 | 58 | 6116 | 114 | 201/201 | 0.0995 |
| CONV | base (400 h) | 5 | 1.917e-03 | ok | 79/79 (+2 ramp) | 3.57e-08 | S0_dconv_diag 79; S0_dconv_diag 2 | 340 | 1278 | 0 | 79+1 | 29.4 | 66 | 3460 | 72.1 | 81/81 | 0.249 |
| CONV | base (400 h) | 10 | 3.835e-03 | ok | 39/39 (+2 ramp) | 1.66e-07 | S0_dconv_diag 39; S0_dconv_diag 2 | 195 | 1044 | 0 | 39+2 | 37.8 | 84 | 2640 | 61.7 | 41/41 | 0.497 |
| ONE | ts100 (100 h) | 1 | 3.835e-04 | ok | 1 step from t_s = 100 h | 3.21e-11 | E1; — | 2 | 4 | 0 | 0+0 | 14.8 | 0 | 14 | 0.251 | True | — |
| ONE | ts100 (100 h) | 2 | 7.669e-04 | ok | 1 step from t_s = 100 h | 6.54e-10 | E1; — | 2 | 4 | 0 | 0+0 | 18.5 | 0 | 14 | 0.252 | True | — |
| ONE | ts100 (100 h) | 5 | 1.917e-03 | ok | 1 step from t_s = 100 h | 4.60e-09 | E1; — | 2 | 8 | 0 | 0+0 | 29.6 | 0 | 22 | 0.459 | True | — |
| ONE | ts100 (100 h) | 10 | 3.835e-03 | ok | 1 step from t_s = 100 h | 3.75e-08 | E1; — | 2 | 11 | 0 | 0+0 | 38.5 | 0 | 28 | 0.613 | True | — |
| ONE | ts100 (100 h) | 20 | 7.669e-03 | ok | 1 step from t_s = 100 h | 4.21e-07 | E1; — | 2 | 22 | 0 | 0+0 | 53.9 | 0 | 50 | 1.27 | True | — |
| ONE | ts100 (100 h) | 50 | 0.01917 | ok | 1 step from t_s = 100 h | 1.75e-05 | E1; — | 3 | 204 | 0 | 0+0 | 80.2 | 0 | 416 | 19.7 | True | — |
| ONE | ts100 (100 h) | 75 | 0.02876 | ok | 1 step from t_s = 100 h | 6.40e-05 | E1; — | 7 | 700 | 7 | 0+0 | 95.2 | 0 | 1416 | 63.5 | True | — |
| ONE | ts100 (100 h) | 100 | 0.03835 | failed_step | 1 step from t_s = 100 h | — | FAIL_floor_gt_1e-3; — | 9 | 900 | 9 | 2+0 | 96.9 | 0 | 1820 | 83.1 | True | — |
Reference (lane DS, RK3 Δt_RK3/4; spec §3): T = 366 h: reference check not available yet (lane DS RK3 h, h/2) | T = 375 h: e(h) 2.19e-09, e(h/2) 2.60e-10, R 8.433, p 2.89, e_ref 4.04e-11 | T = 400 h: e(h) 2.15e-09, e(h/2) 2.54e-10, R 8.459, p 2.90, e_ref 3.93e-11
Pair orders ours (production), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 1→2: 2.17; 2→5: 1.79; 5→10: 2.21; 10→20: 2.87; 20→50: 3.34
Pair orders ours (converged solve, Table B scheme order), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 2→5: 2.12; 5→10: 2.21


Identity check (§4.3) vs the weekend cells (RK3 start there, ramp here):
- 100×: 0/1 common steps identical (ours 1, weekend 1 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x100__gt.json`; first difference step 2: ours (n_p, inner, clause) (10, [100, 100, 100, 100, 100, 100, 100, 100, 100, 100], 'cap_hit'), weekend (6, [100, 100, 100, 100, 100, 100], 'FAIL_floor_gt_1e-3')
- 10×: 39/39 common steps identical (ours 39, weekend 39 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x10__gt.json`
- 1×: 399/399 common steps identical (ours 399, weekend 399 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x1__gt.json`
- 20×: 19/19 common steps identical (ours 19, weekend 19 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x20__gt.json`
- 2×: 199/199 common steps identical (ours 199, weekend 199 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x2__gt.json`
- 50×: 0/7 common steps identical (ours 7, weekend 7 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x50__gt.json`; first difference step 2: ours (n_p, inner, clause) (3, [72, 70, 61], 'E1'), weekend (3, [72, 70, 62], 'E1')
- 5×: 79/79 common steps identical (ours 79, weekend 79 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHr_64__x5__gt.json`

## Kelvin–Helmholtz 64³, lowest stiffness — WENO5-Z (KHr_64)

Δt_RK3 = 3.835e-04. e_ref: see the reference line under the table.

| kind | window | M | Δt | status | steps | error (end) | clauses (steps; ramp) | n_p | n_K | cap hits | deferred (steps+ramp) | heat-CG / M⁻¹ | start f | f | wall s | f-law | CFL_ac max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OURS | base (400 h) | 1 | 3.835e-04 | ok | 399/399 (+2 ramp) | 8.40e-08 | E1 392, S0_floor_passes 2, S0_rel1e-6 5; E1 2 | 865 | 1994 | 0 | 3+0 | 16.9 | 30 | 6546 | 131 | 401/401 | 0.0497 |
| OURS | base (399.0 h) | 1.4 | 5.368e-04 | failed_step (step 76, cap_hit) | 74/284 (+2 ramp) | last valid c=105.0: 3.41e-07 | E1 72, S0_rel1e-6 2, cap_hit 1; E1 2 | 179 | 441 | 0 | 1+0 | 17.8 | 30 | 1420 | 28.5 | 77/77 | 0.0686 |
| OURS | base (400 h) | 2 | 7.669e-04 | failed_step (step 30, cap_hit) | 28/199 (+2 ramp) | last valid c=58: 3.64e-07 | E1 27, S0_floor_passes 1, cap_hit 1; E1 2 | 72 | 189 | 0 | 7+0 | 21 | 30 | 610 | 12.5 | 31/31 | 0.0979 |
| OURS | base (400 h) | 5 | 1.917e-03 | failed_step (step 2, FAIL_floor_gt_1e-3) | 0/79 (+2 ramp) | last valid c=5: 2.47e-08 | FAIL_floor_gt_1e-3 1; E1 2 | 8 | 34 | 0 | 2+0 | 28.8 | 34 | 120 | 2.93 | 3/3 | 0.245 |
| OURS | base (400 h) | 10 | 3.835e-03 | failed_start (step None, ramp step 1: FAIL_floor_gt_1e-3) | 0/39 (+1 ramp) | last valid c=0: — | —; FAIL_floor_gt_1e-3 1 | 0 | 0 | 0 | 0+1 | — | 34 | 34 | 0.847 | 1/1 | 0.489 |
| OURS | base (400 h) | 20 | 7.669e-03 | failed_start (step None, ramp step 1: FAIL_floor_gt_1e-3) | 0/19 (+1 ramp) | last valid c=0: — | —; FAIL_floor_gt_1e-3 1 | 0 | 0 | 0 | 0+1 | — | 34 | 34 | 0.852 | 1/1 | 0.978 |
| OURS | base (400 h) | 50 | 0.01917 | failed_start (step None, ramp step 1: FAIL_floor_gt_1e-3) | 0/7 (+1 ramp) | last valid c=0: — | —; FAIL_floor_gt_1e-3 1 | 0 | 0 | 0 | 0+1 | — | 38 | 38 | 0.966 | 1/1 | 2.45 |
| OURS | base (375 h) | 75 | 0.02876 | failed_start (step None, ramp step 3: FAIL_floor_gt_1e-3) | 0/4 (+3 ramp) | last valid c=None: — | —; FAIL_floor_gt_1e-3 1, S0_floor_passes 2 | 0 | 0 | 0 | 0+3 | — | 214 | 214 | 5.39 | 3/3 | 3.67 |
| OURS | base (400 h) | 100 | 0.03835 | failed_start (step None, ramp step 1: FAIL_floor_gt_1e-3) | 0/3 (+1 ramp) | last valid c=0: — | —; FAIL_floor_gt_1e-3 1 | 0 | 0 | 0 | 0+1 | — | 38 | 38 | 0.965 | 1/1 | 4.89 |
| CONV | base (400 h) | 2 | 7.669e-04 | failed_step (step 3, cap_hit) | 1/199 (+2 ramp) | last valid c=4: 9.63e-09 | S0_dconv_diag 1, cap_hit 1; S0_dconv_diag 2 | 57 | 38 | 0 | 2+0 | 21.2 | 76 | 270 | 5.2 | 4/4 | 0.0978 |
| CONV | base (400 h) | 5 | 1.917e-03 | failed_step (step 2, cap_hit) | 0/79 (+2 ramp) | last valid c=5: 2.26e-08 | cap_hit 1; S0_dconv_diag 2 | 50 | 47 | 0 | 2+0 | 28.6 | 134 | 330 | 7.51 | 3/3 | 0.245 |
| CONV | base (400 h) | 10 | 3.835e-03 | failed_start (step None, ramp step 1: cap_hit) | 0/39 (+1 ramp) | last valid c=0: — | —; cap_hit 1 | 0 | 0 | 0 | 0+1 | — | 142 | 142 | 2.6 | 1/1 | 0.489 |
| ONE | ts100 (100 h) | 1 | 3.835e-04 | ok | 1 step from t_s = 100 h | 2.78e-09 | E1; — | 2 | 4 | 0 | 0+0 | 16.5 | 0 | 14 | 0.27 | True | — |
| ONE | ts100 (100 h) | 2 | 7.669e-04 | ok | 1 step from t_s = 100 h | 1.17e-08 | E1; — | 2 | 5 | 0 | 0+0 | 20.6 | 0 | 16 | 0.322 | True | — |
| ONE | ts100 (100 h) | 5 | 1.917e-03 | failed_step | 1 step from t_s = 100 h | — | FAIL_floor_gt_1e-3; — | 4 | 16 | 0 | 1+0 | 29.4 | 0 | 42 | 0.943 | True | — |
| ONE | ts100 (100 h) | 10 | 3.835e-03 | failed_step | 1 step from t_s = 100 h | — | FAIL_floor_gt_1e-3; — | 4 | 26 | 0 | 1+0 | 38.3 | 0 | 62 | 1.58 | True | — |
| ONE | ts100 (100 h) | 20 | 7.669e-03 | failed_step | 1 step from t_s = 100 h | — | FAIL_floor_gt_1e-3; — | 7 | 75 | 0 | 2+0 | 50.7 | 0 | 166 | 5.31 | True | — |
| ONE | ts100 (100 h) | 50 | 0.01917 | failed_step | 1 step from t_s = 100 h | — | FAIL_floor_gt_1e-3; — | 2 | 200 | 2 | 1+0 | 70.6 | 0 | 406 | 19.4 | True | — |
| ONE | ts100 (100 h) | 75 | 0.02876 | failed_step | 1 step from t_s = 100 h | — | FAIL_floor_gt_1e-3; — | 2 | 200 | 2 | 1+0 | 76.9 | 0 | 406 | 20.5 | True | — |
| ONE | ts100 (100 h) | 100 | 0.03835 | failed_step | 1 step from t_s = 100 h | — | FAIL_floor_gt_1e-3; — | 2 | 200 | 2 | 1+0 | 83.2 | 0 | 406 | 20.1 | True | — |
Reference (lane DS, RK3 Δt_RK3/4; spec §3): T = 375 h: e(h) 2.60e-08, e(h/2) 1.10e-08, R 2.359, p 0.44, e_ref 3.07e-08 | T = 399 h: reference check not available yet (lane DS RK3 h, h/2) | T = 400 h: e(h) 2.67e-08, e(h/2) 1.13e-08, R 2.368, p 0.45, e_ref 3.06e-08
Reference-limited (error < 10 e_ref): OURS base 1×


## Kelvin–Helmholtz 64³, largest Mach — linear upwind-5 (KHm_64)

Δt_RK3 = 1.127e-04. e_ref: see the reference line under the table.

| kind | window | M | Δt | status | steps | error (end) | clauses (steps; ramp) | n_p | n_K | cap hits | deferred (steps+ramp) | heat-CG / M⁻¹ | start f | f | wall s | f-law | CFL_ac max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OURS | base (400 h) | 1 | 1.127e-04 | ok | 399/399 (+2 ramp) | 1.08e-08 | E1 110, S0_rel1e-6 289; E1 2 | 798 | 1596 | 0 | 0+0 | 14.6 | 30 | 5616 | 98.7 | 401/401 | 0.0156 |
| OURS | base (400 h) | 2 | 2.253e-04 | ok | 199/199 (+2 ramp) | 4.45e-08 | S0_rel1e-6 199; E1 2 | 398 | 796 | 0 | 0+0 | 17 | 30 | 2816 | 50.5 | 201/201 | 0.0312 |
| OURS | base (400 h) | 5 | 5.633e-04 | ok | 79/79 (+2 ramp) | 1.96e-07 | E1 79; E1 2 | 190 | 416 | 0 | 1+0 | 23.6 | 30 | 1400 | 25.9 | 81/81 | 0.0779 |
| OURS | base (400 h) | 10 | 1.127e-03 | ok | 39/39 (+2 ramp) | 6.15e-07 | E1 39; E1 2 | 84 | 252 | 0 | 0+0 | 34.6 | 30 | 780 | 15.6 | 41/41 | 0.156 |
| OURS | base (400 h) | 20 | 2.253e-03 | ok | 19/19 (+3 ramp) | 1.55e-06 | E1 19; E1 3 | 38 | 152 | 0 | 0+0 | 49 | 48 | 466 | 10.1 | 22/22 | 0.312 |
| OURS | base (400 h) | 50 | 5.633e-03 | ok | 7/7 (+4 ramp) | 2.94e-05 | E1 7; E1 4 | 21 | 133 | 0 | 0+0 | 69.8 | 78 | 400 | 10 | 11/11 | 0.779 |
| OURS | base (400 h) | 100 | 0.01127 | ok | 3/3 (+5 ramp) | 3.54e-04 | E1 3; E1 5 | 12 | 191 | 0 | 0+0 | 99 | 124 | 536 | 17.5 | 8/8 | 1.56 |
| OURS | base (300 h) | 150 | 0.0169 | ok | 1/1 (+6 ramp) | 7.83e-04 | E1 1; E1 6 | 6 | 340 | 0 | 0+0 | 125 | 176 | 870 | 40 | 7/7 | 2.34 |
| OURS | base (400 h) | 200 | 0.02253 | failed_step (step 2, FAIL_floor_gt_1e-3) | 0/1 (+6 ramp) | last valid c=200: 1.36e-04 | FAIL_floor_gt_1e-3 1; E1 6 | 6 | 600 | 6 | 2+0 | 134 | 252 | 1466 | 69.3 | 7/7 | 3.12 |
| OURS | ext (1200 h) | 50 | 5.633e-03 | ok | 23/23 (+4 ramp) | 7.27e-05 | E1 23; E1 4 | 57 | 379 | 0 | 0+0 | 68 | 78 | 996 | 25.2 | 27/27 | 0.779 |
| OURS | ext (1200 h) | 100 | 0.01127 | ok | 11/11 (+5 ramp) | 1.04e-03 | E1 11; E1 5 | 43 | 746 | 0 | 0+0 | 96.6 | 124 | 1724 | 60.4 | 16/16 | 1.56 |
| OURS | ext (1200 h) | 150 | 0.0169 | ok | 7/7 (+6 ramp) | 4.32e-03 | E1 7; E1 6 | 32 | 1837 | 0 | 0+0 | 119 | 176 | 3928 | 195 | 13/13 | 2.34 |
| OURS | ext (1038 h) | 173 | 0.01949 | ok | 5/5 (+6 ramp) | 4.86e-03 | E1 5; E1 6 | 25 | 2291 | 15 | 2+0 | 122 | 214 | 4856 | 236 | 11/11 | 2.7 |
| OURS | ext (1200 h) | 200 | 0.02253 | failed_step (step 2, FAIL_floor_gt_1e-3) | 0/5 (+6 ramp) | last valid c=200: 1.36e-04 | FAIL_floor_gt_1e-3 1; E1 6 | 6 | 600 | 6 | 2+0 | 134 | 252 | 1466 | 69.5 | 7/7 | 3.12 |
| CONV | base (400 h) | 2 | 2.253e-04 | ok | 199/199 (+2 ramp) | 4.45e-08 | S0_dconv_diag 199; S0_dconv_diag 2 | 995 | 1997 | 0 | 199+2 | 18.3 | 54 | 6436 | 117 | 201/201 | 0.0312 |
| CONV | base (400 h) | 5 | 5.633e-04 | ok | 79/79 (+2 ramp) | 1.96e-07 | S0_dconv_diag 79; S0_dconv_diag 2 | 323 | 815 | 0 | 79+2 | 24.5 | 62 | 2496 | 47.2 | 81/81 | 0.0779 |
| CONV | base (400 h) | 10 | 1.127e-03 | ok | 39/39 (+2 ramp) | 6.15e-07 | S0_dconv_diag 39; S0_dconv_diag 2 | 192 | 615 | 0 | 39+2 | 35.9 | 78 | 1770 | 36.9 | 41/41 | 0.156 |
| ONE | ts100 (100 h) | 1 | 1.127e-04 | ok | 1 step from t_s = 100 h | 9.11e-13 | S0_rel1e-6; — | 2 | 4 | 0 | 0+0 | 14.8 | 0 | 14 | 0.249 | True | — |
| ONE | ts100 (100 h) | 2 | 2.253e-04 | ok | 1 step from t_s = 100 h | 2.00e-11 | S0_rel1e-6; — | 2 | 4 | 0 | 0+0 | 17.2 | 0 | 14 | 0.251 | True | — |
| ONE | ts100 (100 h) | 5 | 5.633e-04 | ok | 1 step from t_s = 100 h | 5.73e-11 | E1; — | 3 | 7 | 0 | 0+0 | 24.4 | 0 | 22 | 0.418 | True | — |
| ONE | ts100 (100 h) | 10 | 1.127e-03 | ok | 1 step from t_s = 100 h | 1.77e-09 | E1; — | 2 | 6 | 0 | 0+0 | 35 | 0 | 18 | 0.365 | True | — |
| ONE | ts100 (100 h) | 20 | 2.253e-03 | ok | 1 step from t_s = 100 h | 5.51e-08 | E1; — | 2 | 8 | 0 | 0+0 | 50 | 0 | 22 | 0.495 | True | — |
| ONE | ts100 (100 h) | 50 | 5.633e-03 | ok | 1 step from t_s = 100 h | 5.18e-06 | E1; — | 3 | 19 | 0 | 0+0 | 71.9 | 0 | 46 | 1.2 | True | — |
| ONE | ts100 (100 h) | 100 | 0.01127 | ok | 1 step from t_s = 100 h | 1.31e-04 | E1; — | 4 | 60 | 0 | 0+0 | 101 | 0 | 130 | 4.52 | True | — |
Reference (lane DS, RK3 Δt_RK3/4; spec §3): T = 300 h: e(h) 4.05e-09, e(h/2) 9.59e-10, R 4.223, p 1.69, e_ref 4.31e-10 | T = 400 h: e(h) 4.32e-09, e(h/2) 8.76e-10, R 4.928, p 1.97, e_ref 2.99e-10 | T = 1038 h: reference check not available yet (lane DS RK3 h, h/2) | T = 1200 h: e(h) 8.11e-09, e(h/2) 9.99e-10, R 8.123, p 2.83, e_ref 1.63e-10
Pair orders ours (production), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 1→2: 2.04; 2→5: 1.62; 5→10: 1.65; 10→20: 1.34; 20→50: 3.21; 50→100: 3.59
Pair orders ours (production), ext window (p = ln(e2/e1)/ln(M2/M1), same end time only): 50→100: 3.84; 100→150: 3.51
Pair orders ours (converged solve, Table B scheme order), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 2→5: 1.62; 5→10: 1.65


Identity check (§4.3) vs the weekend cells (RK3 start there, ramp here):
- 100×: 0/3 common steps identical (ours 3, weekend 3 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHm_64__x100__gt.json`; first difference step 2: ours (n_p, inner, clause) (4, [13, 14, 13, 19], 'E1'), weekend (4, [13, 14, 14, 19], 'E1')
- 10×: 39/39 common steps identical (ours 39, weekend 39 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHm_64__x10__gt.json`
- 1×: 399/399 common steps identical (ours 399, weekend 399 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHm_64__x1__gt.json`
- 20×: 19/19 common steps identical (ours 19, weekend 19 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHm_64__x20__gt.json`
- 2×: 198/199 common steps identical (ours 199, weekend 199 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHm_64__x2__gt.json`; first difference step 2: ours (n_p, inner, clause) (2, [2, 2], 'S0_rel1e-6'), weekend (2, [2, 2], 'E1')
- 50×: 7/7 common steps identical (ours 7, weekend 7 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHm_64__x50__gt.json`
- 5×: 79/79 common steps identical (ours 79, weekend 79 steps) vs `E30_case_breadth/results/OURS/entries/NEW__KHm_64__x5__gt.json`

## Kelvin–Helmholtz 64³, largest Mach — WENO5-Z (KHm_64)

Δt_RK3 = 1.127e-04. e_ref: see the reference line under the table.

| kind | window | M | Δt | status | steps | error (end) | clauses (steps; ramp) | n_p | n_K | cap hits | deferred (steps+ramp) | heat-CG / M⁻¹ | start f | f | wall s | f-law | CFL_ac max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OURS | base (400 h) | 1 | 1.127e-04 | ok | 399/399 (+2 ramp) | 1.23e-06 | E1 387, S0_rel1e-6 12; E1 2 | 798 | 1859 | 0 | 0+0 | 15.2 | 34 | 6146 | 120 | 401/401 | 0.0156 |
| OURS | base (400 h) | 2 | 2.253e-04 | ok | 199/199 (+2 ramp) | 3.52e-06 | E1 159, S0_floor_passes 2, S0_rel1e-6 38; E1 2 | 503 | 1320 | 0 | 5+0 | 18.6 | 34 | 4078 | 82.9 | 201/201 | 0.0312 |
| OURS | base (400.0 h) | 3.2 | 3.605e-04 | failed_step (step 16, FAIL_floor_gt_1e-3) | 14/124 (+2 ramp) | last valid c=48.0: 2.72e-07 | E1 14, FAIL_floor_gt_1e-3 1; E1 2 | 31 | 84 | 0 | 1+0 | 22.6 | 34 | 294 | 6.12 | 17/17 | 0.0499 |
| OURS | base (400 h) | 5 | 5.633e-04 | failed_step (step 7, FAIL_floor_gt_1e-3) | 5/79 (+2 ramp) | last valid c=30: 2.80e-07 | E1 5, FAIL_floor_gt_1e-3 1; E1 2 | 19 | 54 | 0 | 1+0 | 27.9 | 34 | 192 | 4.17 | 8/8 | 0.0779 |
| OURS | base (400 h) | 10 | 1.127e-03 | failed_step (step 6, FAIL_floor_gt_1e-3) | 4/39 (+2 ramp) | last valid c=50: 1.24e-06 | E1 4, FAIL_floor_gt_1e-3 1; E1 2 | 20 | 80 | 0 | 1+0 | 38.1 | 58 | 268 | 6.34 | 7/7 | 0.156 |
| OURS | base (400 h) | 20 | 2.253e-03 | failed_step (step 3, FAIL_floor_gt_1e-3) | 1/19 (+3 ramp) | last valid c=40: 1.36e-06 | FAIL_floor_gt_1e-3 1, S0_floor_passes 1; E1 3 | 11 | 55 | 0 | 2+0 | 50.5 | 88 | 224 | 5.58 | 5/5 | 0.312 |
| OURS | base (400 h) | 50 | 5.633e-03 | failed_start (step None, ramp step 4: cap_hit) | 0/7 (+4 ramp) | last valid c=None: — | —; E1 3, cap_hit 1 | 0 | 0 | 0 | 0+0 | — | 204 | 204 | 5.32 | 4/4 | 0.779 |
| OURS | base (400 h) | 100 | 0.01127 | failed_start (step None, ramp step 4: cap_hit) | 0/3 (+4 ramp) | last valid c=None: — | —; E1 3, cap_hit 1 | 0 | 0 | 0 | 0+0 | — | 204 | 204 | 5.39 | 4/4 | 1.56 |
| OURS | ext (1200 h) | 50 | 5.633e-03 | failed_start (step None, ramp step 4: cap_hit) | 0/23 (+4 ramp) | last valid c=None: — | —; E1 3, cap_hit 1 | 0 | 0 | 0 | 0+0 | — | 204 | 204 | 5.37 | 4/4 | 0.779 |
| OURS | ext (1200 h) | 100 | 0.01127 | failed_start (step None, ramp step 4: cap_hit) | 0/11 (+4 ramp) | last valid c=None: — | —; E1 3, cap_hit 1 | 0 | 0 | 0 | 0+0 | — | 204 | 204 | 5.34 | 4/4 | 1.56 |
| OURS | ext (1200 h) | 150 | 0.0169 | failed_start (step None, ramp step 4: FAIL_floor_gt_1e-3) | 0/7 (+4 ramp) | last valid c=None: — | —; E1 3, FAIL_floor_gt_1e-3 1 | 0 | 0 | 0 | 0+1 | — | 154 | 154 | 3.75 | 4/4 | 2.34 |
| OURS | ext (1200 h) | 200 | 0.02253 | failed_start (step None, ramp step 4: cap_hit) | 0/5 (+4 ramp) | last valid c=None: — | —; E1 3, cap_hit 1 | 0 | 0 | 0 | 0+0 | — | 204 | 204 | 5.38 | 4/4 | 3.12 |
| CONV | base (400 h) | 2 | 2.253e-04 | failed_step (step 18, cap_hit) | 16/199 (+2 ramp) | last valid c=34: 9.41e-08 | S0_dconv_diag 16, cap_hit 1; S0_dconv_diag 2 | 156 | 292 | 0 | 17+2 | 20 | 84 | 1014 | 20.8 | 19/19 | 0.0312 |
| CONV | base (400 h) | 5 | 5.633e-04 | failed_step (step 4, cap_hit) | 2/79 (+2 ramp) | last valid c=15: 1.01e-07 | S0_dconv_diag 2, cap_hit 1; S0_dconv_diag 2 | 64 | 101 | 0 | 3+2 | 28.2 | 98 | 434 | 10.1 | 5/5 | 0.0779 |
| CONV | base (400 h) | 10 | 1.127e-03 | failed_step (step 2, cap_hit) | 0/39 (+2 ramp) | last valid c=10: 9.50e-08 | cap_hit 1; S0_dconv_diag 2 | 50 | 41 | 0 | 1+2 | 37.3 | 130 | 314 | 7.03 | 3/3 | 0.156 |
| ONE | ts100 (100 h) | 1 | 1.127e-04 | ok | 1 step from t_s = 100 h | 1.49e-09 | E1; — | 2 | 5 | 0 | 0+0 | 16.4 | 0 | 16 | 0.32 | True | — |
| ONE | ts100 (100 h) | 2 | 2.253e-04 | ok | 1 step from t_s = 100 h | 2.42e-08 | E1; — | 2 | 5 | 0 | 0+0 | 18.8 | 0 | 16 | 0.325 | True | — |
| ONE | ts100 (100 h) | 5 | 5.633e-04 | failed_step | 1 step from t_s = 100 h | — | FAIL_floor_gt_1e-3; — | 5 | 14 | 0 | 1+0 | 28 | 0 | 40 | 0.873 | True | — |
| ONE | ts100 (100 h) | 10 | 1.127e-03 | ok | 1 step from t_s = 100 h | 2.88e-07 | E1; — | 8 | 32 | 0 | 0+0 | 38.1 | 0 | 82 | 2.04 | True | — |
| ONE | ts100 (100 h) | 20 | 2.253e-03 | failed_step | 1 step from t_s = 100 h | — | FAIL_floor_gt_1e-3; — | 4 | 23 | 0 | 1+0 | 49.3 | 0 | 56 | 1.46 | True | — |
| ONE | ts100 (100 h) | 50 | 5.633e-03 | failed_step | 1 step from t_s = 100 h | — | FAIL_floor_gt_1e-3; — | 3 | 41 | 0 | 1+0 | 68.2 | 0 | 90 | 2.77 | True | — |
| ONE | ts100 (100 h) | 100 | 0.01127 | failed_step | 1 step from t_s = 100 h | — | FAIL_floor_gt_1e-3; — | 2 | 68 | 0 | 1+0 | 90.9 | 0 | 142 | 5.25 | True | — |
Reference (lane DS, RK3 Δt_RK3/4; spec §3): T = 400 h: e(h) 3.85e-07, e(h/2) 1.39e-07, R 2.773, p 0.83, e_ref 1.80e-07 | T = 1200 h: e(h) 8.06e-07, e(h/2) 2.21e-07, R 3.656, p 1.41, e_ref 1.33e-07
Reference-limited (error < 10 e_ref): OURS base 1×
Pair orders ours (production), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 1→2: 1.52


## slab with pressure 64³ — linear upwind-5 (SLABprm_64)

Δt_RK3 = 1.230e-03. e_ref: see the reference line under the table.

| kind | window | M | Δt | status | steps | error (end) | clauses (steps; ramp) | n_p | n_K | cap hits | deferred (steps+ramp) | heat-CG / M⁻¹ | start f | f | wall s | f-law | CFL_ac max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OURS | base (400 h) | 1 | 1.230e-03 | ok | 399/399 (+2 ramp) | 4.35e-05 | E1 348, S0_rel1e-6 51; E1 2 | 801 | 1602 | 0 | 0+0 | 14.3 | 30 | 5634 | 98.1 | 401/401 | 0.0422 |
| OURS | base (400 h) | 2 | 2.459e-03 | ok | 199/199 (+2 ramp) | 1.20e-04 | E1 199; E1 2 | 437 | 883 | 0 | 0+0 | 16.8 | 30 | 3068 | 54.5 | 201/201 | 0.0844 |
| OURS | base (399 h) | 3 | 3.689e-03 | ok | 132/132 (+2 ramp) | 8.36e-05 | E1 132; E1 2 | 271 | 668 | 0 | 0+0 | 18 | 36 | 2178 | 42 | 134/134 | 0.127 |
| OURS | base (400 h) | 5 | 6.148e-03 | ok | 79/79 (+2 ramp) | 5.28e-04 | E1 79; E1 2 | 161 | 405 | 0 | 1+0 | 17.9 | 34 | 1324 | 24.9 | 81/81 | 0.211 |
| OURS | base (400 h) | 10 | 0.0123 | ok | 39/39 (+2 ramp) | 8.66e-04 | E1 39; E1 2 | 111 | 306 | 0 | 0+1 | 19.3 | 46 | 958 | 18.4 | 41/41 | 0.422 |
| OURS | base (400 h) | 20 | 0.02459 | ok | 19/19 (+3 ramp) | 3.89e-04 | E1 19; E1 3 | 77 | 244 | 0 | 0+1 | 24.1 | 72 | 752 | 14.9 | 22/22 | 0.844 |
| OURS | base (384 h) | 32 | 0.03935 | failed_step (step 4, nonfinite) | 2/11 (+3 ramp) | last valid c=96: 5.56e-03 | E1 2, nonfinite 1; E1 3 | 16 | 74 | 0 | 0+0 | 35.7 | 80 | 265 | 5.87 | 5/6 | 1.35 |
| OURS | base (400 h) | 50 | 0.06148 | failed_step (step 2, nonfinite_before_solve) | 0/7 (+4 ramp) | last valid c=50: 3.96e-03 | nonfinite_before_solve 1; E1 4 | 0 | 0 | 0 | 0+0 | — | 124 | 125 | 2.79 | 4/5 | 2.11 |
| CONV | base (400 h) | 2 | 2.459e-03 | ok | 199/199 (+2 ramp) | 1.20e-04 | S0_dconv_diag 199; S0_dconv_diag 2 | 814 | 1636 | 0 | 28+2 | 17.1 | 54 | 5352 | 97.5 | 201/201 | 0.0844 |
| CONV | base (400 h) | 5 | 6.148e-03 | ok | 79/79 (+2 ramp) | 5.29e-04 | S0_dconv_diag 79; S0_dconv_diag 2 | 483 | 1203 | 0 | 64+0 | 19.4 | 64 | 3594 | 69.3 | 81/81 | 0.211 |
| CONV | base (400 h) | 10 | 0.0123 | ok | 39/39 (+2 ramp) | 8.65e-04 | S0_dconv_diag 39; S0_dconv_diag 2 | 323 | 903 | 0 | 32+3 | 22.9 | 114 | 2644 | 54.3 | 41/41 | 0.422 |
| ONE | ts100 (100 h) | 1 | 1.230e-03 | ok | 1 step from t_s = 100 h | 3.42e-10 | E1; — | 2 | 4 | 0 | 0+0 | 15.2 | 0 | 14 | 0.25 | True | — |
| ONE | ts100 (100 h) | 2 | 2.459e-03 | ok | 1 step from t_s = 100 h | 3.84e-09 | E1; — | 2 | 4 | 0 | 0+0 | 17 | 0 | 14 | 0.252 | True | — |
| ONE | ts100 (100 h) | 3 | 3.689e-03 | ok | 1 step from t_s = 100 h | 2.73e-08 | E1; — | 2 | 5 | 0 | 0+0 | 18.2 | 0 | 16 | 0.303 | True | — |
| ONE | ts100 (100 h) | 5 | 6.148e-03 | ok | 1 step from t_s = 100 h | 3.66e-07 | E1; — | 2 | 5 | 0 | 0+0 | 16.2 | 0 | 16 | 0.296 | True | — |
| ONE | ts100 (100 h) | 10 | 0.0123 | ok | 1 step from t_s = 100 h | 3.49e-05 | E1; — | 2 | 7 | 0 | 0+0 | 19.1 | 0 | 20 | 0.391 | True | — |
| ONE | ts100 (100 h) | 20 | 0.02459 | ok | 1 step from t_s = 100 h | 4.43e-04 | E1; — | 4 | 14 | 0 | 0+0 | 25.9 | 0 | 38 | 0.794 | True | — |
| ONE | ts100 (100 h) | 50 | 0.06148 | failed_step | 1 step from t_s = 100 h | — | nonfinite_before_solve; — | 0 | 0 | 0 | 0+0 | — | 0 | 1 | 0.0299 | False | — |
Reference (lane DS, RK3 Δt_RK3/4; spec §3): T = 384 h: reference check not available yet (lane DS RK3 h, h/2) | T = 399 h: e(h) 1.46e-05, e(h/2) 7.84e-06, R 1.862, p -0.21, e_ref nan | T = 400 h: e(h) 1.47e-05, e(h/2) 7.85e-06, R 1.870, p -0.20, e_ref nan
Pair orders ours (production), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 1→2: 1.47; 5→10: 0.71; 10→20: -1.16
Pair orders ours (converged solve, Table B scheme order), base window (p = ln(e2/e1)/ln(M2/M1), same end time only): 2→5: 1.62; 5→10: 0.71


Consistency findings:
- OURS|SLABprm_64|x32|base: f-law held 5 of 6; exceptions [{'where': 'step', 'j': 4, 'n_p': 2, 'n_K': 12, 'delta': 0, 'c_v': 2, 'pred': 30, 'n_f': 29, 'f_by_purpose_sum': 29, 'ok': False, 'exception': 'failed step (stops early: nonfinite)'}]
- OURS|SLABprm_64|x50|base: f-law held 4 of 5; exceptions [{'where': 'step', 'j': 2, 'n_p': 0, 'n_K': 0, 'delta': 0, 'c_v': 2, 'pred': 2, 'n_f': 1, 'f_by_purpose_sum': 1, 'ok': False, 'exception': 'failed step (stops early: nonfinite_before_solve)'}]
- errors non-monotone in M (base window): 2→3 (1.20e-04 → 8.36e-05); 10→20 (8.66e-04 → 3.89e-04)

Identity check (§4.3) vs the weekend cells (RK3 start there, ramp here):
- 10×: 37/39 common steps identical (ours 39, weekend 39 steps) vs `E30_case_breadth/results/OURS/entries/NEW__SLABprm_64__x10__gt.json`; first difference step 2: ours (n_p, inner, clause) (3, [4, 3, 2], 'E1'), weekend (3, [4, 2, 3], 'E1')
- 1×: 399/399 common steps identical (ours 399, weekend 399 steps) vs `E30_case_breadth/results/OURS/entries/NEW__SLABprm_64__x1__gt.json`
- 20×: 17/19 common steps identical (ours 19, weekend 19 steps) vs `E30_case_breadth/results/OURS/entries/NEW__SLABprm_64__x20__gt.json`; first difference step 3: ours (n_p, inner, clause) (4, [5, 3, 2, 3], 'E1'), weekend (4, [5, 3, 3, 2], 'E1')
- 2×: 199/199 common steps identical (ours 199, weekend 199 steps) vs `E30_case_breadth/results/OURS/entries/NEW__SLABprm_64__x2__gt.json`
- 50×: 1/1 common steps identical (ours 1, weekend 1 steps) vs `E30_case_breadth/results/OURS/entries/NEW__SLABprm_64__x50__gt.json`
- 5×: 0/1 common steps identical (ours 79, weekend 1 steps) vs `E30_case_breadth/results/OURS/entries/NEW__SLABprm_64__x5__gt.json`; first difference step 2: ours (n_p, inner, clause) (4, [3, 2, 2, 2], 'E1'), weekend (1, [3], 'FAIL_floor_gt_1e-3')

## Ramp-cell re-check (spec 2.2 §4.3(b), from the logs)

Flags: e_est jump > 10× between consecutive steps among the first eight Δt steps; first Δt step vs the second: inner per pass > 2× or ‖G₁‖/‖G⁰‖ > 10× worse. Per-step records: `report/stage0_S_steps.md`.

- OURS|SLABprm_64|x10|base: e_est jump 8.58e-06→9.3e-05 (steps j=4→5)
- OURS|SLABprm_64|x1|base: e_est jump 6.03e-10→9.11e-07 (steps j=8→9)
- OURS|SLABprm_64|x2|base: e_est jump 9.71e-09→1.95e-05 (steps j=4→5); e_est jump 3.57e-06→4.21e-08 (steps j=7→8)
- OURS|SLABprm_64|x3|base: e_est jump 4.11e-08→2.7e-06 (steps j=2→3); e_est jump 2.7e-06→3.15e-05 (steps j=3→4); e_est jump 5.23e-06→4.53e-08 (steps j=6→7)
- OURS|SLABprm_64|x5|base: e_est jump 8.71e-06→4.37e-07 (steps j=4→5); first-step G1/G0 2.29 vs second 0.0156
- OURS|TGVL_64|x5|base: e_est jump 2.43e-09→2.19e-10 (steps j=3→4)

## Consistency summary

- TGVL_128 UPWIND5: errors non-monotone in M (base window): 2→5 (1.53e-10 → 3.08e-11)
- SLABprm_64 UPWIND5: OURS|SLABprm_64|x32|base: f-law held 5 of 6; exceptions [{'where': 'step', 'j': 4, 'n_p': 2, 'n_K': 12, 'delta': 0, 'c_v': 2, 'pred': 30, 'n_f': 29, 'f_by_purpose_sum': 29, 'ok': False, 'exception': 'failed step (stops early: nonfinite)'}]
- SLABprm_64 UPWIND5: OURS|SLABprm_64|x50|base: f-law held 4 of 5; exceptions [{'where': 'step', 'j': 2, 'n_p': 0, 'n_K': 0, 'delta': 0, 'c_v': 2, 'pred': 2, 'n_f': 1, 'f_by_purpose_sum': 1, 'ok': False, 'exception': 'failed step (stops early: nonfinite_before_solve)'}]
- SLABprm_64 UPWIND5: errors non-monotone in M (base window): 2→3 (1.20e-04 → 8.36e-05); 10→20 (8.66e-04 → 3.89e-04)

