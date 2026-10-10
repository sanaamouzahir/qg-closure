# GATE STATUS — order-4 gate (weekend orders 2026-10-09, E29 §0)

**Status: FAIL-BEST (provisional), IN PROGRESS** — see "Gate items" below.  Production-6c gate cells complete (results/GATE); the provisional gate candidate
(pe_run + 6c in temperature form) is being rerun on every gate cell (results/GATE_T, chains T1–T3). Last update: see the
git log of this file.

## Final data (synced 2026-10-10 13:14 EDT; all GATE / GATE_T / GATE_TP chains complete)
Set comparison on the same cells (raw f / wall s on ORCD L40S; error at the cell end):
| cell | pe_run + production 6c | pe_run + T form | pe_pfloor + T form |
|---|---|---|---|
| TGV 128³ 10× | 1.42e-10, 987 / 103 | 1.43e-10, 989 / 105 | 1.30e-10, 1037 / 123 |
| TGV 128³ 20× | 1.78e-9, 665 / 71 | 1.64e-9, 663 / 73 | 1.60e-9, 665 / 83 |
| TGV 128³ 40× | 4.84e-8, 533 / 56 | 4.10e-8, 611 / 70 | 4.26e-8, 611 / 80 |
| TGV 128³ 150× | FAIL | 8.78e-7, 1053 / 121 | 8.77e-7, 1053 / 143 |
| TGV 128³ 200× | — | 1.48e-6, 2019 / 260 | 1.48e-6, 2019 / 314 |
| strong heater 450 h | 7.052e-5, 1580 / 112 | 7.052e-5, 1566 / 108 | 7.052e-5, 1562 / 122 |
| strong heater 1000 h | FAIL step 1 | FAIL step 1 | FAIL step 1 |
| weak heater 90× | 1.005e-4, 547 / 53 | 1.005e-4, 528 / 51 | 1.005e-4, 524 / 57 |
| weak heater 300× | 3.361e-4, 1149 / 95 | 3.369e-4, 1067 / 77 | 3.369e-4, 1049 / 82 |
| weak heater 400× | FAIL step 1 (running weights too) | FAIL | FAIL |
| hot bump 500 | 3.79e-5, 1855 / 19 | 3.79e-5, 1849 / 18 | 2.98e-5, 1833 / 19 |
| hot bump 1000 | FAIL (pass cap) | FAIL | **E1 30, 4.53e-5, 3368 / 31** |
| hot bump 3000 | FAIL | FAIL | FAIL (step 2) |
Ceilings: Taylor–Green ≥ 200× (window limit) with the T form, both sets; strong heater 450 h; weak heater 300×; hot bump
500 (pe_run) vs **1000 (pe_pfloor)**. pe_pfloor + T form holds every ceiling of pe_run + T form plus the hot bump at 1000
(2× the step), at the same raw f and the same or smaller errors; its wall is 10–20 % higher (complex factor solves).
By the agreed rule (cost at equal error at each set's largest passing step) pe_pfloor + T form is the gate candidate on
the hot bump (twice the step for 1.8× the f over twice the time) and costs ~15 % more wall elsewhere.
**Recommended adopted set: pe_pfloor (E = Route-2 P-floor poles, polynomial-exact numerators) + 6c in temperature form**;
pe_run + T form is the cheaper-per-step alternative if the hot-bump ceiling is not needed. Decision for Sanaa.
Answer checks (T form): TGV 10× 5/10, 40× 9/10; strong heater 90× 10/10, 450× 9/10; weak heater 20× 10/10, 90× 10/10.
Per-cell cost decomposition (steps, passes, inner its, f by purpose, L / frozen-L, heat CG, wall by phase):
report/GATE_cost_decomposition.md. Taylor–Green cost is dominated by inner iterations (acoustic stiffness: 2–4 its/pass
at 10–20×, 52–100 at 120–200×); the heaters spend 7–20 raw f per scheme step (start interval excluded; split: 3 f per substep) and ~0.9–3.6 s per step.
Taylor–Green inner-iteration baseline for the acoustic factor: report/O1_tgv_inner_profile.md.
DEFERRED for Sanaa (coordinator 2026-10-10): E25 BAND_VALIDATION_TODO remaining items (E25 WENO-Z cells, blasts,
strong heater 1000 h replicas — 1000 h fails for every set in this config) and the E26 unpause (the gate cells already are
E26's cell code with the new weights, band on, hot bump ii5g); driver ready: code/o1_band.py (pe_run only; needs the
Route-2 / T-form preconditioner port for pe_pfloor).
Per-step cost vs cell totals: the cell totals include the RK3 start interval (3 f per h_RK3 substep), which dominates at
large M (strong heater 450 h: 1353 of 1566 f; weak heater 300×: 903 of 1067; hot bump 1000: 3003 of 3368); per scheme
step the heaters cost 7–20 raw f (report/GATE_cost_decomposition.md, column check sums verified).
Coordinator decision (recorded): E29 (acoustic factor) proceeds to the cluster on the best base (pe_run + T form, swap to
pe_pfloor if GATE_TP favours it — it does on the hot bump); the failing gate item is cost, which on Taylor–Green is the
acoustic inner-iteration count the acoustic factor removes; heater cost goes to a separate cost lane.

## Cost at equal error — three accountings (revised 2026-10-10 13:25 EDT after the start-interval reconciliation)
Full tables: report/GATE_cost_equal_error.md (code/o1_cost_equal.py). Ours = pe_pfloor + T-form 6c (GATE_TP; pe_run + T
form in the same file, within ~15 %). (a) as run, start included; (b) scheme steps only, start excluded, error still at
the window end (caveat: it still carries the RK3 start's accuracy benefit); (c) start amortised over a production run of
10 gate windows. Comparators at their own complete cost; split cost interpolated log-log at OUR error (no extrapolation).
| case, our cell (error) | split cost at that error, f / wall | ours ÷ split, f / wall: (a) | (b) | (c) |
|---|---|---|---|---|
| TGV 128³ 40× (4.3e-8) | 336 / 15.9 | 1.82 / 5.05 | 1.45 / 4.63 | 1.49 / 4.68 |
| TGV 128³ 80× (2.5e-7) | 132 / 6.8 | 4.36 / 10.7 | 2.52 / 8.83 | 2.71 / 9.02 |
| strong heater 90× (1.4e-5) | 239 / 21.7 | 4.08 / 5.75 | 2.94 / 5.08 | 3.06 / 5.15 |
| strong heater 450× (7.05e-5) | 93 / 11.8 | 16.7 / 10.4 | 2.24 / 4.24 | 3.69 / 4.85 |
| weak heater 50× (5.75e-5) | 87 / 8.3 | 6.63 / 8.94 | 4.87 / 7.94 | 5.04 / 8.04 |
| weak heater 300× (3.4e-4) | 24 / 3.5 | 44.4 / 23.1 | 6.18 / 9.53 | 10.0 / 10.9 |
| hot bump (equal TIME per cell, 50–500): ours 9–17× more accurate | — | 4.9–20 / 5.5–12 | 3.3–3.7 / 5.0–5.7 | 3.4–5.3 / — |
RK3 at h_RK3: its error lies below our whole curve on every case (TGV 4.1e-12 for 1200 f / 34 s; strong heater 8.4e-8 for
27 000 f; weak heater 6.4e-7 for 8100 f), so no equal-error ratio exists without extrapolation; on the heaters RK3 costs
far more f than any of our cells (27 000 vs ≤ 6328).
Reconciliation of the coordinator's estimate for the strong heater (split "≈ 225 f at 7e-5, roughly equal"): the split's
error is not linear in Δt there — slope 1.70 between 90× and 450× and 1.68 between 450× and 1000× — so the split reaches
7.05e-5 at ≈ 93 f (between its 90× and 450× cells); our 450× scheme steps cost 209 f → (b) 2.2× f, 4.2× wall.
**Revised cost verdict per case:** FAIL in every accounting, but by much less than the as-run numbers suggested once the
start is excluded or amortised: TGV 1.5–2.5× f (5–9× wall; acoustic inner iterations — the acoustic factor's target),
strong heater 2.2–3× f (4–5× wall), weak heater 5–6× f (8–10× wall), hot bump 3.3–3.7× f at 9–17× better accuracy. A cheap
starter (C1) removes the start term; the remaining gap is per-step cost (f and wall per scheme step).

## Gate items (weekend orders; production-6c numbers unless marked T; T-form costs are within ±10 % f)
| item | Taylor–Green 128³ | strong heater 128³ | weak heater 128³ | hot bump 64³ |
|---|---|---|---|---|
| order ≥ 3.5 | PASS in the non-stiff range: scheme (floor-free) 3.86 (20→40×), 3.46 (40→80×); production 3.64 (10→20×, 10× at the solver floor); stiff range ≈ 2.2–2.4 (structural, every set incl. exact φ) | not judgeable: every method ≈ first order on this case (RK3 0.56–0.88 in the front band, split ≈ 1, ours 0.98–1.0, weights irrelevant) | not judgeable: ≈ first order (0.95), as the split | (not a ladder at common time) |
| no failed guarded step to the ceiling | PASS with T form (150× and 200× pass; 200× = window limit); production 6c: ceiling [135, 150) | PASS to 450 h (1000 h fails for every set: ruled ceiling 450 h) | FAIL at 10× and 20× — config finding, same cells fail with the running weights (decision for Sanaa); 400× fails at step 1 | 500 passes; 1000 FAILS with pe_run (running weights and pe_pfloor pass) |
| answer checks, 2 cells, deterministic | 10×: 4/10 (T: 5/10), 40×: 3/10 (T: 9/10) — not all steps pass | 90×: 10/10; 450×: 9/10 | 20×: 10/10; 90×: in GATE_T | 50/200: pending |
| cost at target error vs RK3 and the corrected split | FAIL (revised with start excluded / amortised: see the cost section above): RK3 at h reaches 4.1e-12 for 1200 f / 34 s, below the scheme's whole curve (best 3.1e-11 at 1684 f / 171 s); vs split at 1.48e-8: 0.96× f, 2.24× wall | FAIL vs split at equal error: 4.3–4.5× f, 6–9× wall (20×–90× targets); RK3's 8.4e-8 is below the scheme curve | FAIL vs split: 7.4× f / 8.4× wall at 6.1e-5, 38× f / 22× wall at 2.8e-4 | equal time: scheme 18× more accurate than the split at 5–20× its f cost; RK3 far more accurate at 10–30× the f |
Tables: report/GATE_tables.md (production 6c), report/GATE_T_tables.md (T form, partial). Determinism: verified (below).
Verdict logic: the order item passes where it can be judged; the cost item fails on every case with this solver
configuration; the weak heater's failures are a config property. Final status after GATE_T and GATE_TP complete and
Sanaa's rulings on the interpretation (order judged on Taylor–Green), the base-preconditioner change (T form) and the
weak-heater config finding.

## Provisional gate candidate (coordinator decision 2026-10-10 ~02:00 under the weekend autonomy — DECISION FOR SANAA)
**pe_run weights + the 6c heat preconditioner applied in temperature form** (dE = M⁻¹(r_E − e_T) + e_T, ρ and m kept,
e_T = u·δm − ½|u|²δρ + c_v T δρ at u_n; A1's finding, E29 LOG 2026-10-10 00:59). It changes the solve path only, not
the discrete scheme: converged answers must agree with production 6c within solver tolerance (strong heater 450 h:
7.052e-5 both). Production-path check of the defect (‖E(X)Hv − v‖/‖v‖, production E(X) and 6c, every step):
| state | ρ-noise prod / T | m-noise prod / T | E-noise (both) |
|---|---|---|---|
| weak heater 20× | 3.8–4.3 / 2–3e-3 | 3.5e-2 / 8e-5 | 3–5e-4 |
| Taylor–Green 128³ 20× | 3.2 / 4e-5 | 0.12 / 1.5e-6 | 4e-5 |
| Taylor–Green 128³ 135× | 3.4e4 / 2.7e-2 | 1.2e3 / 7e-4 | 2.7e-2 |
Ceiling cells, one change each (same config):
| cell | pe_run + production 6c | pe_run + T-form 6c | running weights | pe_pfloor |
|---|---|---|---|---|
| Taylor–Green 150× (1 step, error at 300 h) | FAIL (floor 7.7e-3) | E1, 8.78e-7, 1053 f, 124 s | E1, 1.03e-6, 1263 f, 142 s | E1, 8.77e-7, 1263 f, 164 s |
| strong heater 450 h (error at 9000 h) | 7.052e-5, 1580 f, 112 s | 7.052e-5, 1566 f, 109 s | — | — |
| hot bump 1000 Δt_cond (30 steps) | FAIL step 1 (pass cap) | in GATE_T | E1 30 | E1 30, 4.52e-5, 3369 f, 30 s |
| hot bump 3000 Δt_cond | FAIL step 1 | in GATE_T | — | FAIL step 1 (floor) |

Temperature-form gate rerun vs production 6c (same cells, pe_run): Taylor–Green 128³ within 0.13 % (2×), 0.94 % (5×),
0.32 % (10×), 0.76 % (80×), 0.41 % (120×); 20× and 40× differ by 7.8 % and 15 % because the T form reduces production's
solve error (20×: 1.638e-9 vs 1.777e-9, tight-solve trajectory 1.593e-9; 40×: 4.10e-8 vs 4.84e-8, tight 2.318e-8). The
T-form PRODUCTION order 20→40 is 4.65 (above 4 from the same solve error; not a scheme order). Answer checks 10×: 5/10
(max 0.17); 40×: 9/10 (one 8.6). 150× and 200× pass (200×: 1.48e-6 at 400 h, 2019 f, 260 s; the window allows no larger
M). Strong heater 10–90× identical to 4–5 digits; hot bump 50–500 within 0.4 %; hot bump 1000 still fails (pass cap).

## Adopted weight set (candidate): pe_run — "polynomial-exact" numerators, running denominator
The step E u_{n+1} − Δt (EW_{n+1}) N_{n+1} − Δt² (EW_d) Ṅ_{n+1} = P u_n + Δt (EW_n) N_n + Δt (EW_{n−1}) N_{n−1} is made
exact on every cubic-in-time solution for every x = Δtλ (E·D_J ≡ 0 as polynomials, J = 0..3) with the x → 0 values
29/48, 5/12, −1/48, −1/8. For a degree-5 E this is a square 24×24 linear system (o1_design.poly_exact_set).
E = (1 − γx)^5 and P = T4(E e^x) are the running ones (γ unchanged), so the preconditioner (5 real 6c factors) is
unchanged; only the four numerators change. Coefficients (constant first; full precision in results/O1/sets/pe_run.json):
- E, P: as production (e8_weights ECO, PCO)
- EW_{n+1}, EW_n, EW_{n−1}, EW_d: results/O1/sets/pe_run.json keys Wnp1, Wn, Wnm1, Wd
Checks: joint order conditions and x → 0 values hold to 1e-16; ρ ≤ 1 on the option-B map to z_L = −2000 and on the
imaginary z_N axis to 1000 (max over z_L < 0: 0.9901 at z_L = −0.01, z_N = 0.5i, the physical root); scalar PR model
within 2.7× of the exact φ-weights (4–8 decades below running). Hermite interpolant untouched ⇒ 7/1440 unchanged.

### Defect measures of the weight sets (sup over x in [-2000, 0]; definitions in code/o1_design.py)
- D_J (J = 0..3): local defect of the step on u = s^J (polynomial-in-time solutions, N = u' - Lu); zero for the exact
  phi-weights. "Polynomial-exact" sets have D_0..D_3 == 0 by construction.
- R_m (m = 0..3): the joint step-defect moments of E27 (combinations of the weights minus psi_m, divided by E); zero
  for the exact phi-weights; NOT zero for polynomial-exact sets (there every R_m = beta_m(x) (P/E - e^x)).
- |W_k - W_k^exact|: per-weight deviation from the exact phi-weights; P/E - e^x: the homogeneous-mode defect.
| set | sup D_0..D_3 | sup R_0 / R_1 / R_2 / R_3 | sup P/E - e^x | sup W_{n+1} / W_n / W_{n-1} / W_d deviation |
|---|---|---|---|---|
| pe_run | 9e-16 | 1.0e-2 / 1.1e-2 / 6.5e-3 / 2.5e-3 | 0.13 | 1.4e-3 / 1.1e-2 / 8.5e-4 / 6.2e-4 |
| pe_pfloor | 7e-16 | 3.0e-5 / 3.7e-5 / 2.3e-5 / 1.7e-5 | 1.5e-4 | 3.6e-5 / 5.2e-5 / 1.8e-5 / 2.2e-5 |
| r2_4443 | 1.7e-3 | 1.2e-4 / 4.0e-5 / 4.2e-5 / 9.4e-6 | 8.7e-4 | 1.1e-4 / 1.1e-4 / 7.0e-6 / 5.8e-5 |
| running | 0.20 (D_0 == 0) | 1.0e-2 / 1.1e-2 / 4.3e-3 / 1.2e-3 | 0.13 | — |

## Evidence so far
### Taylor–Green 128³ (Δx = 1/128, h_RK3 = 1.0200e-4, window 400 h_RK3, E17 RK3 h/4 reference; flag on, band on)
| M (Δt) | steps | error at 400 h | raw f | wall s | clauses |
|---|---|---|---|---|---|
| 2 (2.04e-4) | 199 | 1.572e-10 (solver floor; = running 1.58e-10) | 2795 | 275 | S0 199 |
| 5 | 79 | 3.135e-11 | 1684 | 171 | S0 77, E1 2 |
| 10 (1.020e-3) | 39 | 1.422e-10 | 987 | 103 | S0 33, E1 6 |
| 20 (2.040e-3) | 19 | 1.777e-9 | 665 | 71 | S0 14, E1 5 |
| 40 | 9 | 4.839e-8 | 533 | 56 | E1 9 |
| 80 | 4 | 2.558e-7 | 597 | 63 | E1 4 |
| 120 | 2 | 6.91e-7 (at 360 h) | 851 | 93 | E1 2 |
| 135 | 1 | 6.85e-7 (at 270 h) | — | — | E1 1 |
| 150 | 1 | FAILED (floor 7.7e-3‖G0‖) | 1061 | 112 | — |
Floor-free scheme order (whole window with the answer check's tight solve at every step): 20× 1.593e-9, 40× 2.318e-8,
80× 2.545e-7 ⇒ **3.86 (20→40), 3.46 (40→80)**; the same with the running weights: 1.482e-8, 4.861e-8,
2.345e-7 ⇒ 1.71, 2.27. Production order: 3.64 (10→20, 10× at the solver floor ~1.5e-10),
4.77 (20→40 at t = 400 h; 40× inflated by solve error), 2.40 (40→80 at t = 400 h), 2.16 (80→120 at t = 240 h,
the common checkpoint: 2.12e-7 → 5.09e-7; the 120× cell ends at 360 h, so end-of-window values are not paired).
Answer checks: 10× 4/10 pass (ratios 0.005–0.65), 40× 3/10 (0.002–7.2); running weights at 40× 4/10 (0–1.8).
Ceiling: pe_run [135×, 150×); running and pe_pfloor pass 150× (same config, one change each).

### Strong heater 128³ (Δx = 1/128, h_RK3 = 2.8021e-6, window 9000 h_RK3; gate ceiling 450 h)
| M | error at 9000 h | raw f | wall s | clauses |
|---|---|---|---|---|
| 10 | 1.576e-6 | 6328 | 757 | E1 886, S0 13 |
| 20 | 3.107e-6 | 3241 | 398 | E1 449 |
| 50 | 7.79e-6 | 1477 | 181 | E1 179 |
| 90 | 1.418e-5 | 980 | 108 | E1 99 |
| 450 | 7.052e-5 | 1580 | 112 | E1 18, S0 1 |
| 1000 | FAILED step 1 (floor 0.020‖G0‖); running weights fail identically | 3016 | 163 | — |
No failed step up to 450 h. Order ≈ 1.0 on every pair, identical for the running weights (10×, 20× equal to 5
digits): the case limits every method — ~40 000 interpolation-limited faces (0.6 %) active along the reference, and
RK3 itself is order 0.56–0.88 in the front band (pre-registered regions; error 6.6e-8 front vs 3e-14 hot, 4e-11 cold).
Answer checks 90×: 10/10 (ratios ≤ 3.5e-3); 450×: 9/10 (one 0.19).

### Determinism
`--xla_gpu_deterministic_ops=true` works: flag-on pair bitwise identical (G0 404.6852414600889, G/G0
0.02025451079335811); flag-off pair differs (0.020223496736 vs 0.020223421739).

## Interpretation (DECISION FOR SANAA — provisional, coordinator)
(a) Order is judged on Taylor–Green (non-stiff range, solve-clean pairs) and on any heater variant shown smooth; the
heaters give ceiling, stability and cost at equal error. The stiff-range slope ≈ 2 is structural for every weight set
of this step (exact φ-weights included: PR model and 3D) and is recorded, not gated.

### Weak heater 128³ (Δx = 1/128, h_RK3 = 2.3097e-5, window 2700 h_RK3; production 6c)
| M | outcome | error | raw f | wall s |
|---|---|---|---|---|
| 10 | FAILED step 198 (floor 0.43‖G0‖) | 1.05e-5 at 1980 h | 1413 | 166 |
| 20 | FAILED step 19 (pass 1 ‖G‖ = 138‖G0‖) | 7.91e-6 at 360 h | 204 | 21 |
| 50 | ok (E1 53) | 5.75e-5 at 2700 h | 602 | 68 |
| 90 | ok (E1 28, floor 1) | 1.005e-4 | 547 | 53 |
| 100 | ok (E1 25, floor 1) | 1.073e-4 | 563 | 53 |
| 300 | ok (E1 7, floor 1) | 3.361e-4 | 1149 | 95 |
| 400 | FAILED step 1 | — | 1222 | 68 |
Answer check 20×: 10/10 (ratios ≤ 7e-5); 90×: pending. Order 50→90 = 0.95 (about first order, like the strong heater
and the corrected split: 6.0e-6, 1.23e-5, 2.93e-5, 5.57e-5 at 10/20/50/90×).
**CONFIG FINDING (DECISION FOR SANAA), independent of the weights:** the running weights fail the same small-step cells
(10× step 198, 20× step 121). Diagnosis (one change per arm, full marches): item 3 off / item 5 off / u_n start move the
20× failure to step 122; recycled-space reset, band off, deterministic flag off, T-form 6c, and the stop-rule
candidates floor2 / gabs do not rescue (floor2 and gabs go non-finite at the next step). Step 19 is a positivity-
limiter flip (48 faces un-limited during the Newton pass; normal steps keep a constant limited-face count) and is
rescued by the frozen-limiter diagnostic (code/o1_frozen.py v3, flag off by default, bitwise-identical self-checks).
The floors at steps 122 (20×, ‖G‖ 1.106e-6) and 198 (10×, 8.69e-7) are identical to 3–4 digits across ALL arms
(running weights, items, start, T form, stop-rule candidates, frozen limiter): another non-smooth source of this case
(handed to lane O2).

### Hot bump 64³ (production 6c, arm ii5g = u0 = u_n, items 1+3+5, guard 1e-3; 30 steps)
50: 3.52e-6 (458 f, 8 s); 100: 8.17e-6; 200: 1.70e-5; 500: 3.79e-5 (1855 f, 19 s); 1000: FAIL step 1 (pass cap; the
running weights complete); 3000: FAIL step 1 (also pe_pfloor; E25 expected 3000 to fail).

### Taylor–Green 64³ (Δx = 1/64), 20×: 1.111e-7 at 200 h, E1 9, 405 f, 8 s.

## Pending
temperature-form gate rerun (results/GATE_T: every NEW and LOCK cell, chains T1–T3); weak heater answer check 90× and running weights at 400×; cost-at-target-error tables (report/GATE_tables.md); set choice
pe_run vs pe_pfloor by cost at target error using the largest passing Δt.
