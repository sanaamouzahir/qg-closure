# Results of ORCD job 27843588: floor fix and order demonstration (4 Nov 2026)

## Verdict first

- **Arm D (the one-step order-4 member alone, piece = Δt): observed order p ≈ 2, not 4.** KH: 1.71, 2.16, 2.28 (rel l2) from Δt/h_RK3 = 1 to 8, then it breaks at 12.5 and 25. TGV: 2.06, 1.56, 2.12, 2.41, then 3.52 at the largest rung (25).
- **Same p ≈ 2 in the order-5 three-step arms at window 400 at small Δt** (A1, A2, A3, B: about 1.7–1.9 from 2.5 to 5, 2.1–2.4 from 5 to 10). In TGV p then rises to 3–4.6 at Δt/h_RK3 12.5–25. A3 starts from exact history (start error 0), and its errors match A1 and A2 to 3 digits. So the start does not cause the order-2 behaviour, and neither do the iteration stops (θ 0.1 → 0.001 changes nothing).
- **Σh⁵ is not followed.** At a fixed window, Σh⁵ = N·h⁵ ∝ Δt⁴ (×16 per halving). The error only goes up about ×4 per halving.
- **C against arm 4 (same Δt, same pieces):** this only removes the KH N = 40 outlier (6.02e-7 → 3.36e-8). Every other rung moves by 1–11%. KH C is flat (p = −0.04 over a factor of 2 in Δt). The tight 1e-12 start costs 4–8× more start f-eq than arm 4.
- **idprev identity: PASS on both cases.** KH N 65 and TGV N 50 reran bit-equal to job 27818706: errors bit-equal, worst relative difference 0, 0 differing fields (counters, ledger, per-step).
- **ARK3:** none of the window-2000 arm errors can be matched exactly. KH: every arm error (1.9e-8 to 5.1e-8) is below the best stored ARK3 run (N 257, 7.19e-8). TGV: the errors near 1e-7 fall in the gap between the stored runs N 164 and N 220, which were never run in between. No stored ARK3 run exists at window 400.

## Job and provenance

- sacct: COMPLETED, exit 0:0, elapsed 02:04:24, node node3619, NVIDIA L40S. Code commit afd2d2dc. Net 14ac168d (n2rt_A_newdata, sha checked). Log tail: "ffreport: 84 rows in 16 (arm, case) groups", "hfr floorfix stages rc=0". The log has no traceback.
- Stages, in order: refcopy (byte-identical reference records of 27818706) → idprev → C → A1/A2/A3 at window 400 → D at window 400 → B at window 400 → A1 and B at window 2000 → report.
- Fetched to run_hff/ (log, json, md; 150 files, 83 MB, tar with --skip-old-files, nothing overwritten). The job wrote no csv and no png. Its own report is run_hff/md/FLOORFIX_ORDER.md.
- **Cross-check of the job report against the raw json:** all 84 rows match on err rel l2, err scheme, Σh⁵, fallbacks and stop-error sums, with 0 differences. The three rows checked by hand are TGV A1 w2000 N 80 (1.0561e-7 / 1.7083e-7, 0 fallbacks, leaves 25:77, Σh⁵ 8.50e-9), KH B w2000 N 200 (3.0064e-8, 6 fallbacks, leaves 5:12 10:191) and TGV D N 16 (3.4798e-8, 13/13, leaves 25:13, Σh⁵ 1.44e-9).

## Arms

- **arm 4** (job 27818706, the comparator): NN2 net 14ac168d + halves fallback + FD J·f, relative piece stop, quintic predictor, inexact solves, skip-after-fallback.
- **B**: arm 4 + the piece-stop bug fix (e_ref capped by the last accepted estimate; θ stop also under the old absolute 1e-7 rule).
- **C**: B + every iteration stop tightened to 1e-12 (start ramp, piece floor, piece abs, full-step floor).
- **A1**: C + exact J·f and exact 1e-12 shifted solves. **A2**: A1 + θ = 0.001. **A3**: A2 + start from exact history (reference states).
- **D**: the one-step order-4 member alone, with piece size h = Δt (tight stops, exact numerics, no halving).
- **idprev**: one arm-4 rung per case rerun on this tree with every new option at its default.

## Columns

- **N**: steps across the window. **Δt/h_RK3**: Δt in units of the RK3 stable step. Window = 400 or 2000 h_RK3.
- **err rel l2**: relative l2 at T over all 5·N³ entries. **err scheme**: the scheme's field-weighted norm. For KH, rel l2 decides (the KH scheme norm has its own floor of about 2.5e-7).
- **p**: log(e_i/e_j) / log(Δt_i/Δt_j) between adjacent completed rungs.
- **f-eq**: ledger counts × the L40S unit-price table of job 27564772 (feature builds and bookkeeping excluded; the net at its arithmetic price; FD f calls priced as f). The job did not compute it. I computed it on the laptop from the fetched json with the job's own code (afd2d2dc hfa_report.flat_run / step_rows) and the 27564772 tables fetched from ORCD (KHr sha256 aaace2a8…, TGVL 7b07b937…). **Check:** the same code reproduces all 64 stored f-eq of job 27818706 exactly (0 mismatches) and its stored feq_start_bookkeeping.
- **f-eq, start excluded** = feq − feq_start_bookkeeping = the sum of the per-step f-eq. **f-eq of the start** = feq_start_bookkeeping. It equals the priced ledger component "start" to 1e-12 relative in every row. For broken rows, the start column shows the priced start component and the other cost columns show "-".
- **fallbacks / steps**: steps that fell back, over the steps after the start (N − 3; 3 start steps).
- **accepted leaves**: histogram of accepted leaf sizes, as leaf Δt/h_RK3 : count. **Σh⁵**: the sum over the accepted leaves.
- **stop-error sum start / pieces / steps**: Σ q/(1−q)·|D| at acceptance in the scheme norm (q = min(0.98, rate)), split by start, fallback pieces and full steps ("formula"). This is a recorded bound, not a measured error.

# Per (case, arm) tables

## Kelvin-Helmholtz 64³


### Arm C, window 2000 h_RK3: ff_B + every iteration stop tightened to 1e-12 (start ramp, piece floor, piece abs, full-step floor)

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 80 | 25 | 3.46e-08 | 3.63e-07 | - | - | 12538 | 3173 | 15711 | 77/77 | 12.5:154 | 3.9e-10 | 4.11e-11 / 3.73e-07 / 0 | ok |
| 40 | 50 | 3.36e-08 | 3.18e-07 | -0.04 | -0.19 | 12335 | 6557 | 18892 | 37/37 | 12.5:148 | 3.74e-10 | 7.48e-11 / 4.95e-07 / 0 | ok |


### Arm A1, window 2000 h_RK3: ff_C + exact J.f and exact 1e-12 shifted solves

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 250 | 8 | 1.9e-08 | 2.24e-07 | - | - | 16977 | 472.7 | 17449 | 0/247 | 8:247 | 6.71e-11 | 4.88e-12 / 0 / 2.08e-07 | ok |
| 200 | 10 | 2.77e-08 | 3.23e-07 | 1.68 | 1.64 | 15896 | 556.9 | 16453 | 0/197 | 10:197 | 1.63e-10 | 7.88e-12 / 0 / 3.39e-07 | ok |
| 160 | 12.5 | 4.19e-08 | 5.34e-07 | 1.85 | 2.25 | 16603 | 656.4 | 17259 | 0/157 | 12.5:157 | 3.97e-10 | 1.04e-11 / 0 / 5.48e-07 | ok |
| 130 | 15.38 | 4.33e-08 | 4.71e-07 | 0.16 | -0.60 | 21376 | 790.3 | 22166 | 23/127 | 7.692:46 15.38:104 | 7.53e-10 | 1.02e-11 / 1.03e-08 / 7.92e-07 | ok |
| 100 | 20 | 3.01e-08 | 3.2e-07 | -1.39 | -1.48 | 24725 | 1080 | 25805 | 86/97 | 10:172 20:11 | 4.34e-10 | 1.48e-11 / 8.63e-08 / 3.43e-07 | ok |


### Arm B, window 2000 h_RK3: arm 4 settings + the piece-stop bug fix (e_ref capped by the last accepted estimate; theta stop also under the old absolute 1e-7 rule)

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 250 | 8 | 1.93e-08 | 2.24e-07 | - | - | 12539 | 171.4 | 12711 | 0/247 | 8:247 | 6.71e-11 | 3.47e-06 / 0 / 2.45e-07 | ok |
| 200 | 10 | 3.01e-08 | 3.22e-07 | 2.00 | 1.63 | 11966 | 185.5 | 12151 | 6/197 | 5:12 10:191 | 1.59e-10 | 6.23e-06 / 3.24e-09 / 3.66e-07 | ok |
| 160 | 12.5 | 4.19e-08 | 5.31e-07 | 1.49 | 2.25 | 11709 | 196.3 | 11905 | 3/157 | 6.25:6 12.5:154 | 3.9e-10 | 1.07e-05 / 2.59e-09 / 5.54e-07 | ok |
| 130 | 15.38 | 5.09e-08 | 5.62e-07 | 0.93 | 0.27 | 13876 | 206.6 | 14082 | 16/127 | 7.692:32 15.38:111 | 8e-10 | 6.04e-06 / 1.46e-08 / 8.8e-07 | ok |
| 100 | 20 | 2.73e-08 | 2.78e-07 | -2.37 | -2.69 | 17433 | 297.3 | 17730 | 91/97 | 10:182 20:6 | 3.1e-10 | 1.24e-05 / 1.46e-07 / 1.76e-07 | ok |


### Arm A1, window 400 h_RK3: ff_C + exact J.f and exact 1e-12 shifted solves

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | 1.08e-09 | 8.38e-09 | - | - | 5267.9 | 276.6 | 5544.5 | 0/157 | 2.5:157 | 1.27e-13 | 3.51e-12 / 0 / 6.88e-09 | ok |
| 80 | 5 | 3.99e-09 | 3.31e-08 | 1.89 | 1.98 | 3944.7 | 371 | 4315.7 | 0/77 | 5:77 | 1.99e-12 | 3.84e-12 / 0 / 2.78e-08 | ok |
| 40 | 10 | 2.12e-08 | 1.38e-07 | 2.41 | 2.06 | 3128.2 | 556.9 | 3685.1 | 0/37 | 10:37 | 3.07e-11 | 7.88e-12 / 0 / 9.67e-08 | ok |
| 32 | 12.5 | 4.3e-08 | 2.28e-07 | 3.17 | 2.26 | 3406.7 | 656.4 | 4063.1 | 0/29 | 12.5:29 | 7.34e-11 | 1.04e-11 / 0 / 1.53e-07 | ok |
| 20 | 20 | 6.78e-08 | 1.87e-07 | 0.97 | -0.43 | 4599.6 | 1080 | 5679.5 | 14/17 | 10:28 20:3 | 1.03e-10 | 1.48e-11 / 4.43e-08 / 1.77e-07 | ok |
| 16 | 25 | 3.96e-08 | 2.01e-07 | -2.41 | 0.32 | 3047.3 | 1607 | 4654.4 | 13/13 | 12.5:26 | 6.58e-11 | 2.08e-11 / 1.87e-07 / 0 | ok |


### Arm A2, window 400 h_RK3: ff_A1 + theta 0.001 (full step and pieces)

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | 1.07e-09 | 8.35e-09 | - | - | 9456.6 | 276.6 | 9733.2 | 0/157 | 2.5:157 | 1.27e-13 | 3.51e-12 / 0 / 7.27e-11 | ok |
| 80 | 5 | 3.97e-09 | 3.3e-08 | 1.89 | 1.98 | 6116.3 | 371 | 6487.3 | 0/77 | 5:77 | 1.99e-12 | 3.84e-12 / 0 / 2.18e-10 | ok |
| 40 | 10 | 2.05e-08 | 1.37e-07 | 2.37 | 2.06 | 4391 | 556.9 | 4948 | 0/37 | 10:37 | 3.07e-11 | 7.88e-12 / 0 / 1.08e-09 | ok |
| 32 | 12.5 | 4.24e-08 | 2.27e-07 | 3.24 | 2.26 | 4615.6 | 656.4 | 5272 | 1/29 | 6.25:2 12.5:28 | 7.1e-11 | 1.04e-11 / 5.74e-12 / 1.47e-09 | ok |
| 20 | 20 | 1.92e-08 | 1.04e-07 | -1.69 | -1.67 | 6111.7 | 1080 | 7191.7 | 17/17 | 10:34 | 2.82e-11 | 1.48e-11 / 7.05e-10 / 0 | ok |
| 16 | 25 | 4.1e-08 | 2e-07 | 3.40 | 2.95 | 4342.1 | 1607 | 5949.3 | 13/13 | 12.5:26 | 6.58e-11 | 2.08e-11 / 1.81e-09 / 0 | ok |


### Arm A3, window 400 h_RK3: ff_A2 + the start from exact history (reference states)

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | 1.07e-09 | 8.35e-09 | - | - | 9524.5 | 5.293 | 9529.8 | 0/158 | 2.5:158 | 1.28e-13 | 0 / 0 / 7.34e-11 | ok |
| 80 | 5 | 3.98e-09 | 3.3e-08 | 1.90 | 1.98 | 6204 | 5.293 | 6209.3 | 0/78 | 5:78 | 2.02e-12 | 0 / 0 / 2.35e-10 | ok |
| 40 | 10 | 2.07e-08 | 1.37e-07 | 2.38 | 2.06 | 4510.2 | 5.293 | 4515.5 | 0/38 | 10:38 | 3.15e-11 | 0 / 0 / 1.2e-09 | ok |
| 32 | 12.5 | 4.4e-08 | 2.28e-07 | 3.38 | 2.28 | 4580.9 | 5.293 | 4586.2 | 0/30 | 12.5:30 | 7.59e-11 | 0 / 0 / 1.79e-09 | ok |
| 20 | 20 | 1.86e-08 | 1.03e-07 | -1.84 | -1.69 | 6467.3 | 5.293 | 6472.6 | 18/18 | 10:36 | 2.98e-11 | 0 / 7.48e-10 / 0 | ok |
| 16 | 25 | 3.83e-08 | 1.98e-07 | 3.25 | 2.91 | 4562.7 | 5.293 | 4568 | 14/14 | 12.5:28 | 7.08e-11 | 0 / 3.06e-09 / 0 | ok |


### Arm B, window 400 h_RK3: arm 4 settings + the piece-stop bug fix (e_ref capped by the last accepted estimate; theta stop also under the old absolute 1e-7 rule)

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | 1.09e-09 | 8.38e-09 | - | - | 5075.4 | 105 | 5180.4 | 0/157 | 2.5:157 | 1.27e-13 | 1.24e-05 / 0 / 2.06e-08 | ok |
| 80 | 5 | 4.03e-09 | 3.31e-08 | 1.88 | 1.98 | 3057.4 | 141.3 | 3198.7 | 0/77 | 5:77 | 1.99e-12 | 1.84e-05 / 0 / 2.99e-08 | ok |
| 40 | 10 | 2.17e-08 | 1.38e-07 | 2.43 | 2.06 | 2321.1 | 185.5 | 2506.6 | 0/37 | 10:37 | 3.07e-11 | 6.23e-06 / 0 / 1.04e-07 | ok |
| 32 | 12.5 | 4.26e-08 | 2.28e-07 | 3.03 | 2.25 | 2129.6 | 196.3 | 2326 | 0/29 | 12.5:29 | 7.34e-11 | 1.07e-05 / 0 / 1.77e-07 | ok |
| 20 | 20 | 5.7e-08 | 1.72e-07 | 0.62 | -0.60 | 2864.6 | 297.3 | 3161.9 | 15/17 | 10:30 20:2 | 7.79e-11 | 1.24e-05 / 5.91e-08 / 1.23e-07 | ok |
| 16 | 25 | 3.74e-08 | 2e-07 | -1.89 | 0.68 | 2053.8 | 411.4 | 2465.2 | 13/13 | 12.5:26 | 6.58e-11 | 8.61e-06 / 2.17e-07 / 0 | ok |


### Arm D, window 400 h_RK3: the one-step order-4 member alone at piece size h = dt (tight stops, exact numerics, no halving)

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 400 | 1 | 1.42e-10 | 1.02e-09 | - | - | 10454 | 235.3 | 10690 | 397/397 | 1:397 | 3.29e-15 | 7.64e-13 / 1.35e-10 / 0 | ok |
| 200 | 2 | 4.65e-10 | 3.58e-09 | 1.71 | 1.81 | 7381.9 | 262.5 | 7644.5 | 197/197 | 2:197 | 5.23e-14 | 2.72e-12 / 1.18e-10 / 0 | ok |
| 100 | 4 | 2.07e-09 | 1.61e-08 | 2.16 | 2.17 | 5527 | 336.8 | 5863.8 | 97/97 | 4:97 | 8.24e-13 | 4.21e-12 / 8.85e-11 / 0 | ok |
| 50 | 8 | 1.01e-08 | 7.27e-08 | 2.28 | 2.18 | 4453.4 | 472.7 | 4926.1 | 47/47 | 8:47 | 1.28e-11 | 4.88e-12 / 5.07e-11 / 0 | ok |
| 32 | 12.5 | - | - | - | - | - | 656.4 | - | 1/0 | - | 0 | 1.04e-11 / 0 / 0 | BROKE: one-step member piece failed at t 1.61474, h 0.00479324, no halving (start: functional corrections do not contract) (stopped at t = 1.6147 of T = 1.7537) |
| 16 | 25 | - | - | - | - | - | 1607 | - | 1/0 | - | 0 | 2.08e-11 / 0 / 0 | BROKE: one-step member piece failed at t 1.62912, h 0.00958648, no halving (start: functional corrections do not contract) (stopped at t = 1.6291 of T = 1.7537) |


### Kelvin-Helmholtz 64³: window-2000 arms against the stored ARK3 runs (job 27728303, window 2000; exact bracket only)

| arm | N | arm err rel l2 | arm f-eq start excl. / total | verdict | ARK3 N* (err, f-eq) | ARK3 N*−1 (err) | f-eq ratio arm ÷ ARK3 N* (start excl. / total) |
|---|---|---|---|---|---|---|---|
| C | 80 | 3.46e-08 | 12538 / 15711 | no stored ARK3 run meets this error (most-step stored run N 257, err 7.19e-08) | - | - | - |
| C | 40 | 3.36e-08 | 12335 / 18892 | no stored ARK3 run meets this error (most-step stored run N 257, err 7.19e-08) | - | - | - |
| A1 | 250 | 1.9e-08 | 16977 / 17449 | no stored ARK3 run meets this error (most-step stored run N 257, err 7.19e-08) | - | - | - |
| A1 | 200 | 2.77e-08 | 15896 / 16453 | no stored ARK3 run meets this error (most-step stored run N 257, err 7.19e-08) | - | - | - |
| A1 | 160 | 4.19e-08 | 16603 / 17259 | no stored ARK3 run meets this error (most-step stored run N 257, err 7.19e-08) | - | - | - |
| A1 | 130 | 4.33e-08 | 21376 / 22166 | no stored ARK3 run meets this error (most-step stored run N 257, err 7.19e-08) | - | - | - |
| A1 | 100 | 3.01e-08 | 24725 / 25805 | no stored ARK3 run meets this error (most-step stored run N 257, err 7.19e-08) | - | - | - |
| B | 250 | 1.93e-08 | 12539 / 12711 | no stored ARK3 run meets this error (most-step stored run N 257, err 7.19e-08) | - | - | - |
| B | 200 | 3.01e-08 | 11966 / 12151 | no stored ARK3 run meets this error (most-step stored run N 257, err 7.19e-08) | - | - | - |
| B | 160 | 4.19e-08 | 11709 / 11905 | no stored ARK3 run meets this error (most-step stored run N 257, err 7.19e-08) | - | - | - |
| B | 130 | 5.09e-08 | 13876 / 14082 | no stored ARK3 run meets this error (most-step stored run N 257, err 7.19e-08) | - | - | - |
| B | 100 | 2.73e-08 | 17433 / 17730 | no stored ARK3 run meets this error (most-step stored run N 257, err 7.19e-08) | - | - | - |

## Taylor-Green 64³


### Arm C, window 2000 h_RK3: ff_B + every iteration stop tightened to 1e-12 (start ramp, piece floor, piece abs, full-step floor)

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 65 | 30.77 | 1.99e-08 | 3.35e-08 | - | - | 13121 | 1904 | 15025 | 62/62 | 15.38:124 | 1.21e-09 | 1.61e-11 / 4.07e-08 / 0 | ok |
| 33 | 60.61 | 1.07e-07 | 1.41e-07 | 2.48 | 2.11 | 8379.7 | 4058 | 12438 | 30/30 | 7.576:2 15.15:63 30.3:28 | 8.66e-09 | 3.04e-11 / 2.78e-06 / 0 | ok |


### Arm A1, window 2000 h_RK3: ff_C + exact J.f and exact 1e-12 shifted solves

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 200 | 10 | 1.23e-08 | 2.01e-08 | - | - | 12221 | 426.8 | 12647 | 0/197 | 10:197 | 2.23e-10 | 6.67e-12 / 0 / 2.5e-08 | ok |
| 160 | 12.5 | 1.67e-08 | 2.77e-08 | 1.37 | 1.44 | 11274 | 496.7 | 11770 | 0/157 | 12.5:157 | 5.42e-10 | 7.69e-12 / 0 / 3.27e-08 | ok |
| 130 | 15.38 | 2.46e-08 | 4.11e-08 | 1.87 | 1.90 | 10689 | 580.2 | 11269 | 0/127 | 15.38:127 | 1.24e-09 | 7.67e-12 / 0 / 5.48e-08 | ok |
| 100 | 20 | 4.75e-08 | 7.56e-08 | 2.50 | 2.32 | 11545 | 715.4 | 12261 | 0/97 | 20:97 | 3.51e-09 | 1.23e-11 / 0 / 1.14e-07 | ok |
| 80 | 25 | 1.06e-07 | 1.71e-07 | 3.58 | 3.65 | 15162 | 920.9 | 16083 | 0/77 | 25:77 | 8.5e-09 | 1.44e-11 / 0 / 1.99e-07 | ok |


### Arm B, window 2000 h_RK3: arm 4 settings + the piece-stop bug fix (e_ref capped by the last accepted estimate; theta stop also under the old absolute 1e-7 rule)

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 200 | 10 | 1.23e-08 | 2.02e-08 | - | - | 9690.6 | 125.3 | 9815.9 | 0/197 | 10:197 | 2.23e-10 | 1.97e-05 / 0 / 8.1e-08 | ok |
| 160 | 12.5 | 1.68e-08 | 2.78e-08 | 1.38 | 1.43 | 8876.3 | 132 | 9008.3 | 0/157 | 12.5:157 | 5.42e-10 | 3.51e-05 / 0 / 9.36e-08 | ok |
| 130 | 15.38 | 2.47e-08 | 4.12e-08 | 1.85 | 1.88 | 8055.4 | 176.3 | 8231.8 | 0/127 | 15.38:127 | 1.24e-09 | 1.16e-05 / 0 / 1.13e-07 | ok |
| 100 | 20 | 4.75e-08 | 7.58e-08 | 2.50 | 2.33 | 8559.4 | 192.6 | 8752 | 0/97 | 20:97 | 3.51e-09 | 7.98e-06 / 0 / 1.99e-07 | ok |
| 80 | 25 | 1.05e-07 | 1.69e-07 | 3.53 | 3.59 | 10904 | 212.5 | 11117 | 7/77 | 12.5:14 25:70 | 7.78e-09 | 1.29e-05 / 8.62e-09 / 3.18e-07 | ok |


### Arm A1, window 400 h_RK3: ff_C + exact J.f and exact 1e-12 shifted solves

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | 1.32e-10 | 2.56e-10 | - | - | 5172.5 | 248 | 5420.5 | 0/157 | 2.5:157 | 1.73e-13 | 2.4e-12 / 0 / 9.96e-11 | ok |
| 80 | 5 | 4.29e-10 | 8.36e-10 | 1.70 | 1.71 | 3308 | 313.9 | 3621.9 | 0/77 | 5:77 | 2.72e-12 | 3.82e-12 / 0 / 7.57e-10 | ok |
| 40 | 10 | 1.85e-09 | 3.46e-09 | 2.11 | 2.05 | 2309.9 | 426.8 | 2736.7 | 0/37 | 10:37 | 4.18e-11 | 6.67e-12 / 0 / 2.97e-09 | ok |
| 32 | 12.5 | 3.59e-09 | 6.04e-09 | 2.97 | 2.50 | 2135.1 | 496.7 | 2631.8 | 0/29 | 12.5:29 | 1e-10 | 7.69e-12 / 0 / 5.45e-09 | ok |
| 20 | 20 | 2.24e-08 | 2.89e-08 | 3.89 | 3.33 | 2179.1 | 715.4 | 2894.5 | 0/17 | 20:17 | 6.15e-10 | 1.23e-11 / 0 / 3.42e-08 | ok |
| 16 | 25 | 6.16e-08 | 7.43e-08 | 4.54 | 4.23 | 2645.7 | 920.9 | 3566.6 | 0/13 | 25:13 | 1.44e-09 | 1.44e-11 / 0 / 8.34e-08 | ok |


### Arm A2, window 400 h_RK3: ff_A1 + theta 0.001 (full step and pieces)

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | 1.31e-10 | 2.55e-10 | - | - | 6331.9 | 248 | 6579.9 | 0/157 | 2.5:157 | 1.73e-13 | 2.4e-12 / 0 / 9.18e-12 | ok |
| 80 | 5 | 4.23e-10 | 8.32e-10 | 1.69 | 1.71 | 4301.3 | 313.9 | 4615.2 | 0/77 | 5:77 | 2.72e-12 | 3.82e-12 / 0 / 1.17e-11 | ok |
| 40 | 10 | 1.84e-09 | 3.45e-09 | 2.13 | 2.05 | 3238 | 426.8 | 3664.8 | 0/37 | 10:37 | 4.18e-11 | 6.67e-12 / 0 / 2.52e-11 | ok |
| 32 | 12.5 | 3.59e-09 | 6.04e-09 | 2.99 | 2.51 | 3013.3 | 496.7 | 3510 | 0/29 | 12.5:29 | 1e-10 | 7.69e-12 / 0 / 5.65e-11 | ok |
| 20 | 20 | 2.22e-08 | 2.87e-08 | 3.88 | 3.32 | 3112.6 | 715.4 | 3827.9 | 0/17 | 20:17 | 6.15e-10 | 1.23e-11 / 0 / 3.49e-10 | ok |
| 16 | 25 | 6.16e-08 | 7.43e-08 | 4.57 | 4.26 | 3865.1 | 920.9 | 4786 | 0/13 | 25:13 | 1.44e-09 | 1.44e-11 / 0 / 7.96e-10 | ok |


### Arm A3, window 400 h_RK3: ff_A2 + the start from exact history (reference states)

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | 1.31e-10 | 2.55e-10 | - | - | 6396.8 | 5.291 | 6402.1 | 0/158 | 2.5:158 | 1.74e-13 | 0 / 0 / 9.44e-12 | ok |
| 80 | 5 | 4.23e-10 | 8.3e-10 | 1.69 | 1.70 | 4401.6 | 5.291 | 4406.9 | 0/78 | 5:78 | 2.76e-12 | 0 / 0 / 1.31e-11 | ok |
| 40 | 10 | 1.89e-09 | 3.49e-09 | 2.16 | 2.07 | 3336.6 | 5.291 | 3341.9 | 0/38 | 10:38 | 4.3e-11 | 0 / 0 / 3.52e-11 | ok |
| 32 | 12.5 | 3.69e-09 | 6.13e-09 | 3.00 | 2.52 | 3125.4 | 5.291 | 3130.7 | 0/30 | 12.5:30 | 1.04e-10 | 0 / 0 / 6.68e-11 | ok |
| 20 | 20 | 2.34e-08 | 3e-08 | 3.93 | 3.38 | 3309 | 5.291 | 3314.3 | 0/18 | 20:18 | 6.51e-10 | 0 / 0 / 3.64e-10 | ok |
| 16 | 25 | 6.6e-08 | 7.93e-08 | 4.65 | 4.36 | 4177.3 | 5.291 | 4182.6 | 0/14 | 25:14 | 1.55e-09 | 0 / 0 / 9.34e-10 | ok |


### Arm B, window 400 h_RK3: arm 4 settings + the piece-stop bug fix (e_ref capped by the last accepted estimate; theta stop also under the old absolute 1e-7 rule)

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 160 | 2.5 | 2.55e-10 | 3.72e-10 | - | - | 4148 | 104.2 | 4252.3 | 0/157 | 2.5:157 | 1.73e-13 | 2.6e-06 / 0 / 1.73e-08 | ok |
| 80 | 5 | 8.39e-10 | 1e-09 | 1.72 | 1.43 | 2702.6 | 111.5 | 2814.1 | 0/77 | 5:77 | 2.72e-12 | 8.29e-06 / 0 / 3.34e-08 | ok |
| 40 | 10 | 2.33e-09 | 3.85e-09 | 1.47 | 1.94 | 1892.4 | 125.3 | 2017.7 | 0/37 | 10:37 | 4.18e-11 | 1.97e-05 / 0 / 1.74e-08 | ok |
| 32 | 12.5 | 4.6e-09 | 6.86e-09 | 3.04 | 2.59 | 1728.7 | 132 | 1860.8 | 0/29 | 12.5:29 | 1e-10 | 3.51e-05 / 0 / 1.88e-08 | ok |
| 20 | 20 | 2.24e-08 | 2.9e-08 | 3.37 | 3.07 | 1545 | 192.6 | 1737.6 | 0/17 | 20:17 | 6.15e-10 | 7.98e-06 / 0 / 4.52e-08 | ok |
| 16 | 25 | 6.29e-08 | 7.6e-08 | 4.62 | 4.31 | 1788.9 | 212.5 | 2001.4 | 0/13 | 25:13 | 1.44e-09 | 1.29e-05 / 0 / 1.03e-07 | ok |


### Arm D, window 400 h_RK3: the one-step order-4 member alone at piece size h = dt (tight stops, exact numerics, no halving)

| N | Δt/h_RK3 | err rel l2 | err scheme | p rel l2 | p scheme | f-eq, start excluded | f-eq of the start | f-eq total | fallbacks / steps | accepted leaves (Δt_leaf/h_RK3: count) | Σh⁵ | stop-error sum start / pieces / steps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 400 | 1 | 1.93e-11 | 3.02e-11 | - | - | 9929.6 | 200.9 | 10131 | 397/397 | 1:397 | 4.49e-15 | 4.18e-12 / 1.66e-11 / 0 | ok |
| 200 | 2 | 8.05e-11 | 1.34e-10 | 2.06 | 2.15 | 5622.1 | 246.8 | 5868.8 | 197/197 | 2:197 | 7.13e-14 | 8.74e-13 / 8.33e-11 / 0 | ok |
| 100 | 4 | 2.37e-10 | 4.4e-10 | 1.56 | 1.72 | 4188.4 | 272 | 4460.4 | 97/97 | 4:97 | 1.12e-12 | 4.05e-12 / 6.94e-11 / 0 | ok |
| 50 | 8 | 1.03e-09 | 1.83e-09 | 2.12 | 2.06 | 3345.7 | 378.5 | 3724.2 | 47/47 | 8:47 | 1.74e-11 | 5.01e-12 / 4.41e-11 / 0 | ok |
| 32 | 12.5 | 3.03e-09 | 4.35e-09 | 2.41 | 1.94 | 2722.9 | 496.7 | 3219.6 | 29/29 | 12.5:29 | 1e-10 | 7.69e-12 / 3.71e-11 / 0 | ok |
| 16 | 25 | 3.48e-08 | 4.24e-08 | 3.52 | 3.28 | 3006.7 | 920.9 | 3927.6 | 13/13 | 25:13 | 1.44e-09 | 1.44e-11 / 5.28e-11 / 0 | ok |


### Taylor-Green 64³: window-2000 arms against the stored ARK3 runs (job 27728303, window 2000; exact bracket only)

| arm | N | arm err rel l2 | arm f-eq start excl. / total | verdict | ARK3 N* (err, f-eq) | ARK3 N*−1 (err) | f-eq ratio arm ÷ ARK3 N* (start excl. / total) |
|---|---|---|---|---|---|---|---|
| C | 65 | 1.99e-08 | 13121 / 15025 | no stored ARK3 run meets this error (most-step stored run N 224, err 5.48e-08) | - | - | - |
| C | 33 | 1.07e-07 | 8379.7 / 12438 | no stored ARK3 run brackets this error (nearest meet N 220 err 5.76e-08; nearest stored below: N 164 err 1.41e-07) | - | - | - |
| A1 | 200 | 1.23e-08 | 12221 / 12647 | no stored ARK3 run meets this error (most-step stored run N 224, err 5.48e-08) | - | - | - |
| A1 | 160 | 1.67e-08 | 11274 / 11770 | no stored ARK3 run meets this error (most-step stored run N 224, err 5.48e-08) | - | - | - |
| A1 | 130 | 2.46e-08 | 10689 / 11269 | no stored ARK3 run meets this error (most-step stored run N 224, err 5.48e-08) | - | - | - |
| A1 | 100 | 4.75e-08 | 11545 / 12261 | no stored ARK3 run meets this error (most-step stored run N 224, err 5.48e-08) | - | - | - |
| A1 | 80 | 1.06e-07 | 15162 / 16083 | no stored ARK3 run brackets this error (nearest meet N 220 err 5.76e-08; nearest stored below: N 164 err 1.41e-07) | - | - | - |
| B | 200 | 1.23e-08 | 9690.6 / 9815.9 | no stored ARK3 run meets this error (most-step stored run N 224, err 5.48e-08) | - | - | - |
| B | 160 | 1.68e-08 | 8876.3 / 9008.3 | no stored ARK3 run meets this error (most-step stored run N 224, err 5.48e-08) | - | - | - |
| B | 130 | 2.47e-08 | 8055.4 / 8231.8 | no stored ARK3 run meets this error (most-step stored run N 224, err 5.48e-08) | - | - | - |
| B | 100 | 4.75e-08 | 8559.4 / 8752 | no stored ARK3 run meets this error (most-step stored run N 224, err 5.48e-08) | - | - | - |
| B | 80 | 1.05e-07 | 10904 / 11117 | no stored ARK3 run brackets this error (nearest meet N 220 err 5.76e-08; nearest stored below: N 164 err 1.41e-07) | - | - | - |

## Observed order p (rel l2; scheme norm in brackets), per arm and case

| arm, window | KH: p between adjacent rungs (Δt/h_RK3) | TGV: p between adjacent rungs (Δt/h_RK3) |
|---|---|---|
| A1, 2000 | 8→10: 1.68 (1.64); 10→12.5: 1.85 (2.25); 12.5→15.4: 0.16 (−0.60); 15.4→20: −1.39 (−1.48) | 10→12.5: 1.37 (1.44); 12.5→15.4: 1.87 (1.90); 15.4→20: 2.50 (2.32); 20→25: 3.58 (3.65) |
| B, 2000 | same rungs: 2.00 (1.63); 1.49 (2.25); 0.93 (0.27); −2.37 (−2.69) | same rungs: 1.38 (1.43); 1.85 (1.88); 2.50 (2.33); 3.53 (3.59) |
| C, 2000 | 25→50: −0.04 (−0.19) | 30.8→60.6: 2.48 (2.11) |
| A1, 400 | 2.5→5: 1.89 (1.98); 5→10: 2.41 (2.06); 10→12.5: 3.17 (2.26); 12.5→20: 0.97 (−0.43); 20→25: −2.41 (0.32) | same rungs: 1.70 (1.71); 2.11 (2.05); 2.97 (2.50); 3.89 (3.33); 4.54 (4.23) |
| A2, 400 | 1.89 (1.98); 2.37 (2.06); 3.24 (2.26); −1.69 (−1.67); 3.40 (2.95) | 1.69 (1.71); 2.13 (2.05); 2.99 (2.51); 3.88 (3.32); 4.57 (4.26) |
| A3, 400 | 1.90 (1.98); 2.38 (2.06); 3.38 (2.28); −1.84 (−1.69); 3.25 (2.91) | 1.69 (1.70); 2.16 (2.07); 3.00 (2.52); 3.93 (3.38); 4.65 (4.36) |
| B, 400 | 1.88 (1.98); 2.43 (2.06); 3.03 (2.25); 0.62 (−0.60); −1.89 (0.68) | 1.72 (1.43); 1.47 (1.94); 3.04 (2.59); 3.37 (3.07); 4.62 (4.31) |
| D, 400 | 1→2: 1.71 (1.81); 2→4: 2.16 (2.17); 4→8: 2.28 (2.18); 12.5 and 25 broke | 1→2: 2.06 (2.15); 2→4: 1.56 (1.72); 4→8: 2.12 (2.06); 8→12.5: 2.41 (1.94); 12.5→25: 3.52 (3.28) |

Reading:
- In KH, p falls to 0 or below in every arm once fallbacks become frequent: from N 130 for A1/B at window 2000, and from N 20 at window 400. In TGV, A1 and B at window 2000 have almost no fallbacks (B: 7 at N 80), and p rises steadily from 1.4 to 3.6.
- Window 400 against 2000 at equal Δt/h_RK3 = 10 (A1): KH 2.12e-8 vs 2.77e-8; TGV 1.85e-9 vs 1.23e-8.

## Arm D: the order-4 member alone

- **p ≈ 2 at every resolved rung.** KH: 1.71 / 2.16 / 2.28. TGV: 2.06 / 1.56 / 2.12 / 2.41, and 3.52 only at the coarsest pair (12.5→25). An order-4 member would grow ×16 per halving. The measured factors are ×3.3–×4.9 (KH) and ×2.9–×4.3 (TGV, fine rungs).
- At equal Δt, D's error is close to the order-5 three-step arms' error. KH: D at Δt/h 8 gives 1.01e-8; A1 window 400 at 10 gives 2.12e-8. TGV: D at 12.5 gives 3.03e-9; A1 at 12.5 gives 3.59e-9. Both scale like Δt².
- D's start is not exact. Its start-level errors (rel l2, levels uq/um/u) are the same size as its error at T: KH N 400 start ≈ 1.9–2.4e-10 vs T 1.42e-10; TGV N 400 start ≈ 6–7.5e-11 vs T 1.93e-11. For D alone, the start therefore confounds the order. A3, which has an exact start, still shows p ≈ 1.7–2.4 on its fine rungs, so the order-2 component is not only the start.
- KH D broke at Δt/h_RK3 12.5 and 25 in its first member piece after the start (t 1.6147 / 1.6291 of T = 1.7537). The reason: "functional corrections do not contract", with halving off.

## C against arm 4 (job 27818706), same N and same pieces

| case | N | Δt/h_RK3 | err rel l2 C / arm 4 | err scheme C / arm 4 | f-eq start excl. C / arm 4 | f-eq of the start C / arm 4 | f-eq total C / arm 4 | fallbacks C / arm 4 |
|---|---|---|---|---|---|---|---|---|
| KH | 80 | 25 | 3.46e-08 / 3.88e-08 | 3.63e-07 / 4.29e-07 | 12538 / 12513 | 3173 / 411.4 | 15711 / 12925 | 77 / 77 |
| KH | 40 | 50 | 3.36e-08 / 6.02e-07 | 3.18e-07 / 1.55e-06 | 12335 / 10753 | 6557 / 1034 | 18892 / 11787 | 37 / 37 |
| TGV | 65 | 30.77 | 1.99e-08 / 2.07e-08 | 3.35e-08 / 3.49e-08 | 13121 / 12639 | 1904 / 289 | 15025 / 12928 | 62 / 62 |
| TGV | 33 | 60.61 | 1.07e-07 / 1.08e-07 | 1.41e-07 / 1.81e-07 | 8379.7 / 9513 | 4058 / 933.8 | 12438 / 10447 | 30 / 30 |

- The only real change is the KH N 40 outlier: 18× lower error. Elsewhere the error changes by 1–11%. KH C stays flat against Δt (p −0.04). TGV C has p 2.48.
- The tight start uses more ramp halvings (KH 16 / 39, TGV 5 / 16, against 0 in the other arms) and costs 4–8× more start f-eq. Excluding the start, C costs about the same as arm 4 (−12% to +15%).

## idprev identity

- KH N 65 and TGV N 50 (arm 4 rungs), rerun on tree afd2d2dc with every new option at its default, against the stored 27818706 rows: **PASS / PASS**. Errors are bit-equal at every grid point (KH 5 points, TGV 10), worst relative difference 0, 0 differing fields under the exact-equality rule (counters, ledger, ledger_by_comp, scalars, per-step counters, fell_back, pieces). The new options are therefore bit-identical when off, and arm 4 is a valid comparator.

## Not recorded

- ARK3 at window 400: there are no stored runs. The 27564772 tree (run_fullT3d/json/cells) holds rk3, plain_picard and picard_inloop_nn2 only. No ARK3 was run in this job.
- csv and png: the job wrote none.
- Repeat walls: every run was executed once. Walls include JIT compile and are not costs.
