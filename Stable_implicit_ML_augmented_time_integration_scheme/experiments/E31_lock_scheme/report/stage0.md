# E31 Stage 0 — the locked scheme on every case (report for Sanaa)

Spec: `spec/E31_spec.md` v2.2 with rulings 1–11 (`spec/E31_rulings.md`). Status 2026-10-13: Stage 0 ≈ 99 % recorded. Pending, marked pending in every table: lane K's shocked-cloud linear bisection rung 62×, and lane DH's hot-bump split bisection cells at 7500/8500/9600/10800 Δt_cond (they refine the split's own ceiling only). Tables regenerate from the entries with `python code/e31_tables.py`.

**Files.** Summary of Tables A, B, C, one row per (case, reconstruction): `report/stage0_summary_tables.md`, reproduced below. Full tables per (case, reconstruction): `report/stage0_tables.md`. Those hold the ladder tables, Table A per scheme, Table B pairs with e_ref beside every error, Table C1/C2/C3 in both directions, the hot bump's equal-time table, and the §4.3(b) re-check. Per-step columns of every cell (§4.4): `report/stage0_steps.md`. Normalized cells: `report/stage0_cells.json`.

**What was run.** Ours = Table 1 exactly: pe_pfloor, 6c in T form, stall2g, no band, the deterministic flag, float64, no clipping. The start is the interim ramp of §4.2. The runner is `code/e31_run.py`.
- **Ours:** 221 production / converged-solve cells. Lanes: R for H, S for S, K for K.
- **Comparators:** 409 cells. RK3 ladder {1, 1.25, 1.5, 2, 3}, the corrected split's ladder plus its own largest step, and the one-step comparators (lanes DH, DS, K). References are RK3 at Δt_RK3/4, with the Δt_RK3/2 check and the h/8 runs where ordered.
- **Arms:** linear upwind-5 on every case, plus WENO5-Z on the cloud, the blast and both Kelvin–Helmholtz states (Amendment 1). No comparison crosses arms; the tables refuse to mix them, and no cell was refused.

---

## Summary tables

### Table A — largest admissible Δt (≥ 5 steps at Δt, ramp steps not counted, next rung failing)

| case | arm | ours: ceiling M (Δt, steps) | ours: next rung failing (clause) | acoustic CFL at ceiling | ours: lower rungs failing | RK3 ceiling | split ceiling (own max) |
|---|---|---|---|---|---|---|---|
| strong heater | linear | 2250× (6.3e-3, 5) | 2600× (step 3, floor) | 0.70 | — | 1× recorded only (rest pending) | 1800× (own max 6750×) |
| weak heater | linear | 540× (1.25e-2, 6) | 675× (step 2, pass cap) | 1.03 | 10×, 20× (known limiter cycle) | 3× (lower bound) | 400× (own max 450×) |
| hot bump | linear | 2000× (6.5e-5, 30) | 2450× (step 3, pass cap) | 0.005 | — | 1.5× (lower bound) | 6000× (own max: bisection pending) |
| Taylor–Green 128³ | linear | 200× (2.04e-2, 5 on 1200 h) | 245× (step 2, pass cap) | 3.56 | — | 2× (2.5× fails) | 40× (own max 50×) |
| Taylor–Green 64³ | linear | 98× (4.0e-2, 5 on 600 h) | 120× (step 2, pass cap) | 3.46 | — | 2× (2.5× fails) | 20× (own max 25×) |
| Taylor–Green P3 | linear | 122× (3.3e-2, 8 on 1200 h) | 150× (step 8, floor) | 3.03 | — | 2.5× (3× fails) | 20× (own max 36×) |
| KH lowest stiffness | linear | 61× (2.3e-2, 5) | 100× (step 2, pass cap); 75× completes only 4 steps | 3.03 | — | 2× (2.5× fails) | 10× (own max 18×) |
| KH lowest stiffness | WENO5-Z | 1× (3.8e-4, 399) | 1.4× (step 76, pass cap) | 0.05 | — | 2× (2.5× fails) | 10× (own max 18×) |
| KH largest Mach | linear | 173× (1.95e-2, 5 on 1200 h) | 200× (step 2, floor) | 2.70 | — | 2× (2.5× fails) | 50× (own max 57×) |
| KH largest Mach | WENO5-Z | 2× (2.3e-4, 199) | 3.2× (step 16, floor) | 0.03 | — | 2× (2.5× fails) | 50× (own max 57×) |
| slab | linear | 20× (2.5e-2, 19) | 32× (step 4, non-finite) | 0.84 | 5× under v2 audit: see known failures | 3× (lower bound) | 20× (own max 22×) |
| shocked cloud | linear | 50× (7.4e-3, 7); 62× pending | 75× (step 2, non-finite before the solve) | 1.18 | — | 2.5× (3× fails) | 20× (own max 36×) |
| shocked cloud | WENO5-Z | **none**: 1× fails at step 32 (floor) | — | — | — | 2.5× (3× fails) | 20× (own max 36×) |
| blast | linear | **none**: 1× fails at step 12 (floor) | — | — | — | 3× (lower bound) | 5× (own max 10.5×) |
| blast | WENO5-Z | **none**: 1× fails at step 201 (floor) | — | — | — | 3× (lower bound) | 5× (own max 10.5×) |

Notes:
- The strong-heater ceiling is set by the window: any M above 2250 gives fewer than 5 steps on 13500 h. Rungs above 2250 fail anyway (2600×, 3000×).
- The Taylor–Green 128³ bisection 245× runs, but gives only 3 steps on 1200 h, so it cannot count.
- RK3 rows marked "lower bound" did not reach a failure on the {1, …, 3} ladder.
- The acoustic CFL of every rung is in the ladder tables. On the 64³ and 128³ Taylor–Green cases the ceilings sit at acoustic CFL ≈ 3.5, so the two grids agree at equal acoustic CFL.

### Table B — order

| case | arm | e_ref at T | ours, production | ours, converged solve (ruling 8) | split | RK3 h/2→h, h→2h |
|---|---|---|---|---|---|---|
| strong heater | linear | **not defined** (p = −0.44); h/8 bar 2.29e-8 | 10→20 0.98; 20→50 1.00; 50→90 1.02 | — | 0.99; 1.10; 1.31 | 0.79 |
| weak heater | linear | **not defined** (p = −0.13); h/8 bar 1.62e-7 | 50→90 0.95 (10×, 20× fail) | — | 1.03; 0.95; 1.09 | 0.93; 0.93 |
| Taylor–Green 128³ | linear | 6.52e-14 (p 2.99) | 2→5 −1.75; 5→10 2.11; 10→20 3.60 | 2→5 **2.37**; 5→10 **2.96** | 1.83; 1.96; 1.94 | 3.16; 3.02 |
| Taylor–Green 64³ | linear | 2.80e-12 (p 3.00) | 2→5 2.54; 5→10 2.80; 10→20 3.60 | 2.49; 2.88 | 2.00; 1.97; 1.93 | 3.17; 3.03 |
| Taylor–Green P3 | linear | 4.42e-12 (p 3.00) | 1→2 3.24; 2→5 1.35; 5→10 3.34 | 2→5 3.17; 5→10 3.33 | 2.16; 2.01; 2.02 | 3.17; 3.02 |
| KH lowest stiffness | linear | 3.93e-11 (p 2.90) | 2.17; 1.79; 2.21 | 2.12; 2.21 | 2.18; 2.04; 2.08 | 3.08; 3.00 |
| KH lowest stiffness | WENO5-Z | not converged (p 0.45); h/8 bar 4.49e-9 | — (only 1× admissible) | — (conv cells fail) | 2.06; 1.99; 1.96 | 1.24; 1.62 |
| KH largest Mach | linear | 2.99e-10 (p 1.97) | 2.04; 1.62; 1.65 | 1.62; 1.65 | 2.00; 2.01; 2.00 | 2.30; 2.71 |
| KH largest Mach | WENO5-Z | 1.8e-7 (p 0.83) | 1→2 1.52 | — (conv cells fail) | 1.84; 1.93; 2.00 | 1.47; 1.42 |
| slab | linear | not defined (p −0.20); h/8 bar 3.24e-6 | 1.47; 1.62; 0.71 | 1.62; 0.71 | 1.78; 0.73; 2.51 | 0.90; 1.79 |
| shocked cloud | linear | 2.91e-10 (p 3.00) | 1→2 1.92; 2→5 2.64; 5→10 3.81 | 2.64; 3.81 | 2.05; 2.11; 2.20 | 3.17; 3.02 |
| shocked cloud | WENO5-Z | 9.84e-9 (p 0.91) | — (no completed cell) | — | 2.02; 2.04; 2.12 | 1.52; 2.20 |
| blast | linear | not defined (p 0.17); h/8 bar 2.21e-5 | — | — | 1.11; 2.97 | 1.09; 1.12 |
| blast | WENO5-Z | 1.21e-7 (p 2.47) | — | — | 3.04; 2.29 | 2.71; 3.04 |

Pairs follow J1, p = ln(e2/e1)/ln(M2/M1), at the common end time. For the heaters (no M = 1) the lowest available pairs are reported, labelled. The hot bump's pairs are at the largest common time; see the full tables. The heaters are first order for every method (front band), as the spec says, and the order verdict comes from S and K.

### Table C — cost and error (headline per case; both directions and C2 in `stage0_tables.md`)

| case | arm | ours error at T: best (M) / at the ceiling | RK3 at h: error, f | split at its lowest rung: error, f | ours f at that split error (ratio) | C3 one-step, lowest common M: ours / split / RK3 |
|---|---|---|---|---|---|---|
| strong heater | linear | 1.58e-6 (10×) / 3.10e-4 (2250×) | 8.42e-8, 27000 | 10×: 8.24e-7, 2700 | outside the curve | 10×: 1.36e-8 / pending / pending |
| weak heater | linear | 5.75e-5 (50×) / 5.72e-4 (540×) | 6.36e-7, 8100 | 10×: 6.02e-6, 810 | outside the curve | 10×: 3.35e-7 / 4.22e-7 / 4.45e-8 |
| Taylor–Green 128³ | linear | 3.08e-11 (5×) / 1.62e-6 (200×) | 4.06e-12, 1200 | 2×: 1.48e-8, 600 | 615 (1.03) | 2×: 2.21e-12 / 8.44e-10 / 1.20e-13 |
| Taylor–Green 64³ | linear | 1.29e-10 (2×) | 1.75e-10, 600 | 2×: 1.78e-7, 300 | 411 (1.37) | 2×: 1.73e-11 / 1.82e-8 / 6.51e-12 |
| Taylor–Green P3 | linear | 2.10e-11 (1×) | 2.79e-10, 1200 | 1×: 8.25e-8, 1200 | 713 (0.59) | 1×: 9.6e-14 / 5.24e-10 / 9.25e-13 |
| KH lowest stiffness | linear | 1.54e-9 (1×) | 2.15e-9, 1200 | 1×: 1.26e-7, 1200 | 1227 (1.02) | 1×: 3.21e-11 / 7.85e-9 / 3.11e-11 |
| KH lowest stiffness | WENO5-Z | 8.40e-8 (1×) | 2.67e-8, 1200 | 1×: 2.16e-7, 1200 | outside the curve | 1×: 2.78e-9 / 1.15e-8 / 2.55e-10 |
| KH largest Mach | linear | 1.08e-8 (1×) | 4.32e-9, 1200 | 1×: 8.94e-7, 1200 | 633 (0.53) | 1×: 9.1e-13 / 2.36e-8 / 5.36e-11 |
| KH largest Mach | WENO5-Z | 1.23e-6 (1×) / 3.52e-6 (2×) | 3.85e-7, 1200 | 1×: 7.40e-7, 1200 | outside the curve | 1×: 1.49e-9 / 3.32e-8 / 8.62e-10 |
| slab | linear | 4.35e-5 (1×) / 3.89e-4 (20×) | 1.47e-5, 1200 | 1×: 1.47e-5, 1200 | outside the curve | 1×: 3.4e-10 / 1.56e-8 / 1.58e-8 |
| shocked cloud | linear | 1.25e-9 (1×) / 3.67e-4 (50×) | 1.83e-8, 1200 | 1×: 6.67e-7, 1200 | 761 (0.63) | 1×: 1.87e-10 / 3.29e-8 / 8.07e-10 |
| shocked cloud | WENO5-Z | — (no completed cell) | 2.47e-8, 1200 | 1×: 4.75e-7, 1200 | — | 1×: 1.95e-8 / 6.0e-8 / 1.89e-8 |
| blast | linear | — | 1.08e-4, 1200 | 1×: 1.08e-4, 1200 | — | 1×: 2.06e-5 / 5.2e-6 / 5.2e-6 |
| blast | WENO5-Z | — | 3.61e-6, 1200 | 1×: 3.59e-6, 1200 | — | 1×: 9.8e-7 / 4.05e-7 / 4.05e-7 |

**Hot bump** (each cell ends at its own 31 M Δt_cond; equal-time comparison per cell; e_ref from DH's check at that time, p = 3.05 at early times):

| M | ours: error, f | split same M: error, f | RK3 at h: error, f | ours ÷ split f / wall |
|---|---|---|---|---|
| 50 | 3.74e-6, 358 | 6.39e-5, 93 | 6.06e-10, 4650 | 3.85 / 5.40 |
| 100 | 8.36e-6, 377 | 1.05e-4, 93 | 2.81e-10, 9300 | 4.05 / 5.28 |
| 200 | 1.69e-5, 403 | 1.70e-4, 93 | 1.36e-10, 18600 | 4.33 / 5.61 |
| 500 | 3.59e-5, 455 | 2.94e-4, 93 | 5.25e-11, 46500 | 4.89 / 6.92 |
| 1000 | 5.78e-5, 519 | 4.24e-4, 93 | 2.66e-11, 93000 | 5.58 / 8.91 |
| 2000 | 8.65e-5, 585 | 5.79e-4, 93 | 1.53e-11, 186000 | 6.29 / 10.89 |

The split at the same Δt is 7–17× less accurate than ours and costs 4–6× less f. RK3 at h is 4–6 orders more accurate, at 13–318× our f.

---

## Reading (numbers only; verdicts are Sanaa's)

1. **Ceilings.**
   - Ours reaches 61–200× on the smooth linear cases, at acoustic CFL 2.7–3.6. That is 30–100× RK3's ceiling, 3.5–6× the split's ladder ceiling and 3.0–4.0× its own largest step.
   - Heaters: strong heater 2250× (window-limited), weak heater 540×, hot bump 2000×. These are 1.25×, 1.35× and 0.33× the split's ceiling.
   - The shock family is the exception. Ours holds 50× on the linear cloud but has **no admissible rung** on the WENO5-Z cloud or on the blast in either arm: each 1× cell fails late in its window on the floor clause.
2. **WENO5-Z is a reconstruction finding, not a runner fault.** It lowers our ceiling sharply against the linear twin on the same settings:
   - KHr 61× → 1×, KHm 173× → 2×, cloud 50× → none;
   - KHr 10× fails at its first ramp step (floor clause, 0.047·‖G0‖), reproduced bitwise in a fresh process.

   RK3 and the split are not affected the same way (their ceilings are unchanged between arms).
3. **Order.**
   - The converged-solve orders on the S/K linear cases are 2.4–3.8, not 4.
   - Lane S fitted Taylor–Green 128³: an O(Δt²) term (A·M², A = 4.6e-13 at 400 h) dominates up to ≈ 7×. It is neither reference-limited (errors ≥ 29·e_ref) nor solve-limited (every step accepted at ‖δ‖ ≤ 1e-12).
   - Production orders at small M are solve-floored (Taylor–Green 128³ 2→5 = −1.75).
   - Kelvin–Helmholtz largest Mach sits at 1.6 in both solves; its RK3 reference has p = 1.97.
   - Whether the O(Δt²) term is a one-time start defect is a Stage-1 question (oracle-start cells).
4. **Cost at equal error.**
   - Against the split's most accurate cell, ours costs 0.53–1.37× its f on the smooth and cloud linear cases. The split is 1–2 orders less accurate at equal Δt.
   - RK3 at h, at its own error, has an equal-error point on our curve on four cases: Taylor–Green 64³, P3, KHr linear and the linear cloud. There ours costs 3.07 / 2.03 / 4.05 / 1.61× its f and 8.95 / 5.83 / 11.29 / 4.67× its wall.
   - On every other case RK3 at h lies outside our curve, i.e. it is more accurate than every cell of ours.
   - On the heaters, the split's errors lie outside our curve as well, so no equal-error number exists.

---

## Checks

- **f-count law (spec §2):** held on 13 338 of 13 350 recorded steps and ramp steps (221 cells). The 12 exceptions are all failed steps that stopped early.
- **Totals:** f and wall = start + steps in every cell (asserted).
- **Identity (§4.3):** hot bump 200/500/1000× are bitwise identical to the weekend `C1_pf_tsr` cells on every ramp step and step (36/37/38 compared). Taylor–Green 128³ 120× matches its weekend cell on passes over all nine steps (lane S).
- **Reset audit (ruling 7, §4.3(a)):** code reading, quantity by quantity, plus fresh-process bitwise replay of 27 steps in 5 cells: no Δt-dependent state survives a change of step size. The reset routine writes one log line at every change of size.
- **§4.3(b) re-check (from the logs, no reruns):** 15 of 186 Stage-0 cells are flagged, with reasons:
  - hot bump 500/1000/2000/2450×: the t0 = 0 start layer; e_est decays monotonically by 5–17× per step;
  - slab (6 cells): known plane-scale limiter flips;
  - Taylor–Green 64³ 5× (2 cells): e_est drops 11× from step 3 to 4;
  - KHr WENO5-Z 2× under the converged solve: pass cap.

  No reset is missing, so nothing was rerun. Per-step numbers are in `stage0_steps.md`.
- **Deferred passes (Amendment 2):** 1708 in the steps and 71 in the ramp steps, over all cells. Per cell and per step in the ladder and step tables.
- **Reference checks:** p = log2(R − 1) is printed with every table. Where p ≤ 0.5 (strong and weak heater, slab, blast linear, KHr WENO5-Z) no formal e_ref is printed: the h/8 bar (|u(h/4) − u(h/8)| at T) stands beside the errors instead.

## Deviations from Table 1 and declared interpretations

- **J1** pair orders for non-doubling rungs, and the lowest available pairs where there is no M = 1.
- **J2** references rerun when not qualifying.
- **J3** one-step history from the reference states.
- **Ruling 8:** Table B's scheme orders use the converged solve; the former tight-target cells are quarantined in `results/<lane>/quarantine/tight_superseded_20261012/` (kept, not used).
- **Rulings 9–11:** SBDF2 stays inside the ramp; e_est stays as coded, including the Taylor node on the first ramp step.
- **Windows:** floor(window/M) intervals; for non-divisor rungs the error is at floor(window/M)·M (stated in the ladder tables).
- **Extended-window cells** also save the base-window end state, which is scored as the base-window error.
- **Scored afterwards:** heater and hot-bump errors from saved end states (`e31_rescore.py`, the same scheme norm, checked bitwise against in-run errors).
- **None.** No element of Table 1 was changed in any Stage-0 cell.

## Known failures (spec §4.4)

- **Weak heater:** 10× fails at step 198 (floor 0.53·‖G0‖) and 20× at step 19 (divergence guard, ‖G1‖ = 453·‖G0‖), the limiter cycle.
- **Blast:** no admissible rung in either arm.
- **Shocked cloud WENO5-Z:** no admissible rung.
- **Slab:** robustness only, reference not converged; plane-scale limiter flips.
- **Taylor–Green sustained ceiling:** 200× on 1200 h.

## Questions for Sanaa (also in LOG.md)

1. The O(Δt²) term in the converged-solve orders on the smooth cases (Taylor–Green 128³ A·M² up to ≈ 7×): to be separated into start defect and per-step source by Stage 1's oracle cells.
2. WENO5-Z collapses our ceiling on the KH and cloud states while RK3 and the split keep theirs: a reconstruction finding for the scheme's Newton solve (floor/pass-cap clauses).
3. The Hermite-start e_est. The Stage-1 candidate uses the first-step fallback with the Taylor node (spec text). That may accept step 1 early. A declared `+hermconv` arm is queued (provisional) to measure it.
4. The strong-heater one-step errors 1.36e-8 / 2.05e-7 / 3.55e-7 / 1.62e-6 at 10/20/50/90× do not follow a power law. Converged-solve twins are queued first in lane R's job to separate a solve floor from a reference floor; the strong heater's e_ref is undefined (p = −0.44, h/8 bar 2.29e-8).

**Stop.** Tables A, B, C to Sanaa. Provisional Stage-1/2 pre-runs, labelled "provisional - Stage 0 not yet signed off", are not part of this report.
