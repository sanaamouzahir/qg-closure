# E31 grid check: verdict per case (2026-10-16, Opus judge)

Status: **FINAL for criterion 1a** (overnight orders 2026-10-14, item a). Every case has its dx difference, both reference bars it needs, and its ceiling on both grids.
One optional strengthening job is READY and not launched: the paired-cell rescore (section 4). It does not block any verdict.

## 1. What the verdict needs, and where each piece comes from

Criterion 1a. PASS means three things:
- the dx difference is documented;
- the coarse grid resolves the window's physics;
- if the dx error dominates and changes the scheme's ceiling or failure, the verdict says so.

Three ratios per cell. They are computed by `code/DXA/dxa_gridcheck_verdict.py`: read-only, float64, local files only. Output: `results/R/dxa/gridcheck_verdict_20261016.json`.

- d = |R(u_fine(t)) − u_coarse(t)| in the scheme norm. R is the conservative 2×2×2 average. Source: `results/R/dxa/dx_diff_<case>.json` (ORCD job 25946272, script sha b5ee164e).
- R_ref = d / (largest reference temporal bar involved). R_ref ≫ 1 means d is a real grid difference, not reference time error.
- R_t = e_time / (bar of the reference that e_time is scored against). R_t ≥ 10 means the time-error verdict is not reference-limited.
- R_dt = d / e_time. R_dt > 1 means the grid difference exceeds the time error. That number is then time-integration error against the same-grid reference, not PDE error.

Grid error cannot enter the time-error verdicts directly. Each time error is scored against a reference on the same grid with the same f (ruling J2). The only contamination route is the reference's own temporal error, and R_t measures it.

**Where the hot-bump fine-grid error bar comes from.** It comes straight from `REFCHK8__HOT_128.json`: e(h/4 vs h/8) is the 128³ h/4 reference compared with the new h/8 reference (job 25953686).
- No rerun of `dxa_dx_diff.py` is needed. Its hot-bump rows are complete with exact times. The fine bar is simply not a column of that script.
- Successor 26012990 produces nothing: the DH chain reports 0 entries remaining. It may be cancelled.

## 2. Checks that the numbers agree with each other (L003): no contradiction, no STOP

- **Hot bump, 128³ reference.** Expected e(h/4 vs h/8) = (1 − 2^−p)·e_ref(h/4) = 0.875·e_ref at p = 3.
  - Measured ratio: 0.883 (fine unit 200) and 0.899 (fine unit 400), with p = 3.01.
  - The coarse/fine bar ratio at matched times is 62 to 64. This equals 4³, since h_128 = h_64/4 and RK3 error scales as h³.
- **Hot bump, late times.** From fine unit 2000 on, the bar is at the roundoff floor.
  - It grows linearly at about 6.5e-16 per fine unit: 1.3e-12, then 2.5e-12, then 4.3e-12, then 8.7e-12 at units 2000, 4000, 6200 and 12400.
  - The growth is smooth across the resume at fine unit 2600, so the resume left no artifact.
  - The smallest hot-bump time error being judged is 3.4e-6, which is 4e5 times this floor.
- **Restriction identity** (mass and total energy preserved by R): at most 3.0e-16 in every case.
- **REFCHK and REFCHK8, hot bump 128³:** they give bit-identical e(h) and e(h/2). Both use the same h/4 states, as they should.
- **Strong and weak heater bars:** these are not asymptotic (p = −0.44 and −0.13), so the true h/4 error may be up to about 2× the bar. Even with that factor, R_t stays ≥ 34.

## 3. Verdict per case (per cell; never pooled)

### 3.1 Kelvin-Helmholtz, lowest stiffness: E31 grid 64³, pair 128³ → 64³. **RESOLUTION-LIMITED (documented)**
- d = 4.86e-2 to 5.72e-2 over the window. Transverse momenta differ by 22–42 %.
- Coarse bar 3.93e-11, so R_ref ≥ 1.2e9. The 128³ bar is not fetched locally. It would have to be at least 1e-3 to matter.

| rung | e_time (unit) | R_t | R_dt |
|---|---|---|---|
| 1× | 1.54e-9 (400) | 39 | 3.2e7 |
| 2× | 6.93e-9 (400) | 176 | 7.0e6 |
| 5× | 3.57e-8 (400) | 909 | 1.4e6 |
| 10× | 1.66e-7 (400) | 4.2e3 | 2.9e5 |
| 20× | 1.21e-6 (400) | 3.1e4 | 4.0e4 |
| 50× | 2.58e-5 (400) | 6.6e5 | 1.9e3 |
| 61× (ceiling) | 4.70e-5 (366) | 1.2e6 | 1.0e3 |
| 75× (4 regular steps) | 9.14e-5 (375) | 2.3e6 | 534 |

- **Ceiling.** Both grids hit the ceiling at the same acoustic CFL, about 3.7:
  - 64³: 75× completes (CFL 3.72); 100× fails with cap_hit (CFL 4.90).
  - 128³: 150× completes (CFL 3.69); 200× fails with cap_hit (CFL 4.85).
  - The physical-dt ceiling halves when dx halves. The acoustic CFL sets the ceiling, not resolution.
- **Meaning.** KH 64³ errors are time-integration error against the 64³ reference. The time verdicts are clean (R_t ≥ 39).
  - The KH largest-Mach accuracy columns (Stage 1) take the same label by extension: same 64³ grid, no dx pair of its own. This is an inference, not a measurement.

### 3.2 Blast: E31 grid 64³. **FAILS ON BOTH GRIDS: not resolution**
- d = 1.19e-2 at t0, rising to 5.31e-2. Coarse bar 2.21e-5, so R_ref ≥ 540.
- **Every linear rung fails on both grids, always on the floor clause or earlier:**
  - 64³: 1× at step 12 (t = 0.554).
  - 128³: 1× at step 422 (t = 0.928), 2× at step 154, 4× at step 21, 10× in the ramp start.
  - The finer grid delays the failure but does not cure it.
- **Last-good errors on 64³:**

| rung | last-good error (unit) | R_t | R_dt |
|---|---|---|---|
| 1× | 1.02e-4 (11) | 4.6 | 117 |
| 2× | 1.81e-4 (10) | 8.2 | 66 |
| 5× | 8.95e-4 (150) | 40 | 40 |
| 10× | 4.59e-4 (10) | 21 | 26 |

- R_t is below 10 at 1× and 2×. But the bar is the window-end value, not the bar at unit 10. No blast cell is admissible, so nothing locks on these numbers.

### 3.3 Taylor-Green, late window: E31 grid 64³. **PASS (provisional), unchanged**
- d = 9.6e-4 to 1.44e-3. Bars: 2.8e-12 (64³) and 6.52e-14 (128³), so R_ref ≥ 3.4e8.
- Time errors run from 1.29e-10 (2×, R_t 46) to 1.02e-5 (98× ceiling, R_dt 123).
- The state re-check now passes (gate line "DXA GATE TGVL PASS ... E5 VSTEP pass").
- **Still provisional on coverage.** The dx difference covers coarse units 0–300 of 600. The ceiling's window-end error at unit 588 is outside it. The extrapolated R_dt there is 145.

### 3.4 Strong heater: E31 grid 128³, coarse twin 64³. **PASS (documented), small ceiling shift**
- d = 1.71e-2 to 1.90e-2. This is mostly the 64³ grid's own error. The 128³ grid error is unmeasured: there is no 256³ run.
- Bars: 128³ 2.29e-8 (h/8); 64³ 1.1e-8 to 6.5e-8. R_ref ≥ 2.7e5.

| rung | e_time (unit) | R_t | R_dt |
|---|---|---|---|
| 10× | 1.58e-6 (9000) | 69 | 1.1e4 |
| 20× | 3.11e-6 (9000) | 136 | 5.5e3 |
| 50× | 7.79e-6 (9000) | 340 | 2.2e3 |
| 90× | 1.42e-5 (9000) | 619 | 1.2e3 |
| 450× | 7.07e-5 (9000) | 3.1e3 | 241 |
| 1000× | 1.82e-4 (13000) | 8.0e3 | 95 |
| 1500× | 2.80e-4 (13500) | 1.2e4 | 62 |
| 2250× | 4.08e-4 (13500) | 1.8e4 | 43 |
| 2600× | 4.49e-4 (13000) | 2.0e4 | 39 |

- **Ceiling.** At dt = 8.41e-3, the 128³ run (3000×) fails at step 2 (cap_hit). The 64³ run at the same dt (754×) completes, though with only 3 steps, below the 5-step admission.
  - The finer grid fails first at equal dt. The ceiling bracket moves down by at most 1.15× in dt.

### 3.5 Weak heater, linear upwind-5: E31 grid 128³, coarse twin 64³. **PASS (documented), grid-dependent failures**
- d = 1.07e-2 to 1.87e-2. Bars: 128³ 1.62e-7 (h/8); 64³ 1.25e-7 to 5.3e-7. R_ref ≥ 3.5e4.

| rung | e_time (unit) | R_t | R_dt |
|---|---|---|---|
| 50× | 5.75e-5 (2700) | 355 | 279 |
| 90× | 1.00e-4 (2700) | 620 | 160 |
| 300× | 3.34e-4 (2700) | 2.1e3 | 48 |
| 400× | 4.90e-4 (4000) | 3.0e3 | 38 |
| 540×, last good | 4.14e-4 (1620) | 2.6e3 | 35 |

- **Ceiling.** At dt = 1.25e-2, the 128³ run (540×) fails at step 4 (cap_hit). The 64³ run (135×) completes in 6 steps.
- **Low-rung failures.** On 128³, 10× and 20× fail mid-window on the floor clause (t = 0.646 and 0.656). On 64³, 1×, 5× and 12× complete, and 5× uses the same dt as 128³ at 20×.
  - So the low-rung failures appear only on the finer grid. The 64³ twin cannot be used to call them physical.

### 3.6 Hot conduction bump: E31 grid 64³, exact times. **Error columns PASS; CEILING GRID-DEPENDENT**
- d = 4.59e-5 at t = 0. This is the restriction of the separately built 128³ initial state. It rises to a plateau of 3.3e-4 to 3.5e-4 by coarse unit 500.
  - Per variable: density 1.05e-4, energy up to 1.4e-4, momenta 0.5–0.7 % of a small field.
- Bars: 64³ 6.0e-10 down to 4.2e-12; 128³ 1.3e-12 to 8.7e-12 (section 2). R_ref ≥ 7.7e4 at t = 0 and ≥ 3.3e5 afterwards.
- R_t ≥ 1.9e5 on every recorded error.
- **R_dt inside the dx window (coarse units 0–3100):**

| rung | R_dt range | error and d at a matched unit |
|---|---|---|
| 50× | 2.0 to 103 | — |
| 100× | 1.5 to 41 | 8.09e-6 vs d 3.32e-4 at unit 3100 |
| 200× | 1.1 to 9.5 | — |
| 500× | 0.72 to 1.8 | 2.65e-4 vs d 3.47e-4 at unit 2000 |
| 1000× | 0.50 to 0.62 | 6.98e-4 at unit 2000 |
| 2000× | no error inside the window | first error 1.01e-3 at unit 4000, about 3× the plateau d |
| 2450× | no error inside the window | — |

- **What R_dt means here.** From 500× upward, the time error is at or above the 64→128 grid difference, so those errors are physically meaningful. At 200× and below, the error sits below the grid error.
- **Ceiling.** 64³ completes at 2450× (dt 7.9e-5, 30 steps) and fails at 3000× (step 3).
  - On 128³, 200 h_128 (dt 1.6e-6) completes. Every larger cell (2450, 9800 and 12000 h_128; dt 2.0e-5 to 9.7e-5) fails in the ramp start, at ramp step 9 (step 1225 h_128 = dt 9.9e-6), on clause FAIL_floor_gt_1e-3. The last accepted ramp step is 612.5 h_128 (dt 4.9e-6).
  - So the 128³ start fails at a dt at least 8× below the 64³ ceiling. Even in its own heat-step units it is lower: below 1225 h_128, against at least 2450 h_64.
  - The 64³ ceiling is a 64³-only number. The failing clause is the solve floor (accuracy of the solve). Whether the multigrid heat preconditioner removes it is open.
- **Coverage.** The dx window covers coarse units 0–3100. That is 4 % of the window of the 2450× cell.
- **Stage 1.** Criterion 1a is met: the dx difference is documented, the 64³ grid resolves the bump to 3.5e-4, and the references have converged. The hot bump is cleared for Stage 1 at 64³, labelled "ceiling grid-dependent; the 128³ start fails at dt ≥ 9.9e-6".

## 4. Open, non-blocking items

- **Paired-cell rescore (READY, not launched).** It scores the 22 cells on the other grid of each pair against their same-grid references. Their entries carry no errors, because the references did not exist when the cells ran. It is the "paired cells" gap that also keeps Taylor-Green provisional.
  - Payload: `code/DXA/dxa_rescore_paired_v1.py` (new versioned file, sha256 fa58b56e2ae1a9ec2cf6d57af1c3fe7b76499b60680a5426e0aee5caebc180c4).
  - It refuses to run unless the deployed `e31_rescore.py` is 0fd74018, `e31_run.py` is dfcedb81 and `DXA/dxa_state.py` is 831f41d8 (full shas in the file).
  - It writes only new rescore files plus `results/R/dxa/rescore_paired_v1.json` (provenance).
  - Cost: CPU only, about 0.5 CPU-h on 2 cores, 16 GB, 1 h limit. Launch command: E31 LOG, READY line of 2026-10-16.
- **Not fetched.** The 128³ reference-check entries of the DS lane for KH and blast (job 25946268). This is a lane-R fetch, and it cannot change these verdicts.
- **Stale rows.** `report/stage0_summary_tables.md` still says "none ≥ 5 steps" for KH 128³ and hot bump 128³. Those rows predate the grid-check cells and are not a data contradiction.
- **Script version.** `dxa_dx_diff.py` ran on ORCD as b5ee164e. The local HEAD (43ced454) adds only the L016 NaN-safe reducer. No rerun is needed.

## 5. Addendum 2026-10-16: paired-cell rescore landed (job 26040187); Opus judge

**What landed.**
- Script `code/DXA/dxa_rescore_paired_v1.py` (sha fa58b56e) ran with rc 0 in 36 s. It reports "written 18/22".
- Only **16 cells are actually scored**:
  - **2 files are EMPTY.** B2_128 1× and 2× (both failed_step) saved their last-good states at units 421 and 306. The B2_128 reference has no state at those units, so their `errs` are `{}`.
  - **4 ids have no file.** B2_128 10× and HOT_128 2450× / 9800× / 12000× are failed_start cells, which save no state.
- **Why the 4 have no file.** `e31_rescore.py` skips a cell with no states folder and prints nothing (`continue`). v1 asserted that these were failed_start cells but never checked it. The entries confirm it, so the skips are legitimate.
- **The defect is in the reporting.** A silent skip, plus empty files counted as written. Fixed in `code/DXA/dxa_rescore_paired_v2.py`:
  - every id gets one printed line, classed SCORED / EMPTY / SKIP-EXPECTED / SKIP-UNEXPECTED;
  - any SKIP-UNEXPECTED exits 5;
  - a `--audit-local` mode classifies fetched output without pool access.
- On the 26040187 output, v2 `--audit-local` gives SCORED 16, EMPTY 2, SKIP-EXPECTED 4, rc 0. Its negative checks pass 5 of 5.
- No rerun is needed: v2 would score the same states identically.

**Paired errors.** Same physical dt on both grids, each grid scored against its own reference. The ratio is fine-grid error / coarse-grid error at the same time. A pair is "matched" when dt and time agree within 1 %; otherwise the comparison method is named.

| case | pair (fine ↔ coarse rung) | ratio fine/coarse | how matched |
|---|---|---|---|
| KH lowest stiffness | 128³ 308× ↔ 64³ 75× | 0.92 (1.13e-5 vs 1.23e-5) | matched, end of the start interval |
| KH lowest stiffness | 128³ 75× / 100× / 150× | 1.12 / 1.02 / 0.86 | 64³ error log-log interpolated in dt between rungs 10–20 / 20–50 / 20–50, time within 6 % |
| KH lowest stiffness | 128³ 200× at unit 200 | 2.0 | early time; bracket 10–50× too wide; interpolation-limited, not used |
| strong heater | 128³ 2600× ↔ 64³ 653× | 1.91 (64³/128³ = 0.524) | matched |
| weak heater | 128³ 400× ↔ 64³ 100× | 1.82 / 1.50 (at 64³ units 600 / 1000) | matched |
| weak heater | 128³ 50× ↔ 64³ 12× | 1.60 | dt 3.8 % apart, same time |
| hot bump | 128³ 200× ↔ 64³ 50× | 0.98 / 1.15 / 1.13 / 1.14 / 1.16 (64³ units 100 / 250 / 500 / 1000 / 1550) | matched |
| blast | 128³ 4× (last good at unit 80) | — | no common time with any 64³ cell; 1× / 2× empty |

**L003 consistency checks (no contradiction, no STOP).**
- Independent check on the strong heater: 64³ 1× against 128³ 10× gives 0.57 after an order-1.0 dt scaling (the ruling-17 order at factor 0.1). This agrees with the matched 0.524.
- Each case's ratios cohere across rungs: KH 0.86–1.12, heaters 1.5–1.9, hot bump 0.98–1.16.
- Direction: the fine grid's time error is never smaller than about 0.86 of the coarse grid's. On the heat-stiff cases it is 1.5–1.9× larger, the direction expected from the stiffer fine-grid heat operator.

**Verdict changes.**

None. All six verdicts of section 3 stand:
- **KH: RESOLUTION-LIMITED, now with paired evidence.** The time error is grid-independent within about 15 % at equal dt.
- **Blast: FAILS ON BOTH GRIDS.** There is no new pair.
- **Strong and weak heater: PASS.** The verdicts use E31-grid (128³) errors against the 128³ reference. New fact: the 64³ twin's time errors are 0.52–0.67× the 128³ ones at equal dt, so a 64³ error must never be quoted as a 128³ one.
- **Hot bump: error columns PASS, confirmed by pairing.** The 128³ / 64³ ratio is 0.98–1.16 at 200 h_128 = 50 h_64. The ceiling stays grid-dependent.

**Does Taylor–Green late move to PASS? No. It stays PASS (provisional).**
- The 22 rescore ids contain **no Taylor–Green cell**, so this rescore cannot move it. Section 4's sentence linking the rescore to the Taylor–Green provisional status was imprecise.
- Paired cells for Taylor–Green late already exist in the record: the Stage-0 / Stage-1 TGVL_128 `ext+e36` cells (h_128 = h_64/4). Matched at 64³ unit 300 = 128³ unit 1200:
  - 128³ 40× ↔ 64³ 10×: 2.70e-8 vs 7.60e-9, ratio 3.55;
  - 128³ 80× ↔ 64³ 20×: 2.04e-7 vs 8.61e-8, ratio 2.37.
- So the fine-grid time error is 2.4–3.6× larger at equal dt.
- Even with that factor, R_dt at the 98× ceiling stays at least about 27 (≥ 97 / 3.6). The PASS reading (grid difference ≫ time error, so the time verdicts are same-grid integration error) holds.
- This closes the "no paired cells" sub-item. The provisional label stays because the dx difference still covers only coarse units 0–300 of the 600-unit window (the ceiling's error is at unit 588), and the 128³ grid has no finer twin.
- Ceiling note: 128³ completes 200× and fails at 245× / 300×. That is the same acoustic CFL as the 64³ 98× ceiling (CFL ∝ M h / dx, so 98 × 4 / 2 = 196). As on KH, the acoustic CFL sets the ceiling, not resolution.
