# E15 — validation of the adopted final scheme configuration (FINAL (2026-10-09))

Written 2026-10-09 from the LOCAL copy fetched 2026-10-09: `results/entries` (94), `results/steps` (38 cells),
`results/plan_*.json`, `report/E15_tables.md` (final tables built on ORCD by the final CPU job), `report/E15_curves.json`,
`report/plots/`. Comparison data: E12 `results_orcd_20261008/`, E19 `report/E19_tables.md`, E21 `report/E21_tables.md`.
Evidence files: `E15_analysis_findings_20261008.md` (§2–§3, §6–§8), and the new laptop scripts in `analysis_code/`
(`e15local.py`, `f1_fairsplit.py`, `f2_strong_cells.py`, `f2_armc_small.py`, `f5_guard.py`, `f6_u21.py`; each writes a
`.out` next to it). Every table is per cell. Medians appear only as footnote scatter. Consistency checks are stated
where a number is used.

**Standing caveat on every heater readout against the split method (E19, 2026-10-09).** The split competitor freezes the
conductivity κ at the start of each SDIRK2 half step. E19 proved this is what makes it first order on the heaters:
re-evaluating κ at every stage gives order 2.00 and errors about 10× smaller at nearly equal cost (weak heater 128³,
200 h_RK3 window, 10 h_RK3: 7.5e-8 at 82.5 f vs 9.1e-7 at 73.8 f). The heater source is not the cause (order 1.00 with it
off). E19's control reproduces E15's split to 1.2e-10. So every heater equal-error or equal-cost readout below compares
against a handicapped competitor. A fair split curve on E15's ladders is queued as E23 (pending; nothing run here).

## 0. Status

| case | done | still to come |
|---|---|---|
| weak heater 128³ | everything: probe, REFCHK, Run A arms a and c at 10/20/50/90/100/300 h_RK3, Run C both tolerances + own max, Run D arms a and c at 20 and 90 h | – |
| strong heater 128³ | everything: probe (M_obs = 1000, the top of the probe grid), REFCHK, Run A arms a and c at 10/20/50/90/450/1000 h_RK3, Run B (RK3 at h_RK3; split τ_CG 1e-6 at 1–450 h + own max), Run C (split τ_CG 1e-10 at 1–450 h + own max), Run D arms a and c at 450 h | – |
| shocked blast 128³ | Run A 1 and 2 h, Run C 1/2/5/10 h + own max, Run D 2 h | – |
| shocked blast 64³ | Run A 1 and 2 h, Run C 1/2/3/5 h + own max | – (no Run D cell in the plan) |
| Taylor–Green 128³ | probe (M_obs = 6, M_run = 5), REFCHK, Run A 2/5/10 h, split τ_CG 1e-10 at 1/2/5/10/20 h + own max, split τ_CG 1e-6 at 1 h | – |

All five chains ended (ALL_DONE markers); the final CPU job built the tables and plots (FINAL_DONE). External items that
bear on the verdict but are not E15: E23 (fair split curve, pending), E21 strong-heater cells (rerun after a driver bug).

## 1. Definitions (copied from SPEC Parts A–B and E12 Part 3; numbers not paraphrased)

**Scheme (adopted "final config", SPEC A).**
1. New scheme (implicit slope), option-B weights, no top rung, FD slope with ε = 1e-7(1 + ‖u‖)/‖f‖.
2. Exact-L SBDF2 predictor, τ_P = 1e-3.
3. True G with full WENO5-Z (no frozen weights).
4. Chord matrix frozen at u_n on the heaters; rebuilt every pass on the blast (E12 arm b, clearing the kept Krylov space).
5. κ′ preconditioner (6c): five factors, each a frozen-κ Jacobi-CG to τ_CG = 1e-3 plus one exact-L correction.
6. GCRO(10). Heaters: reuse items 1+2+3+5, τ_in = 3e-2. Blast: item 1, τ_in = 3e-3.
7. E1 stop inside the loop, the ruled floor rule as fail-safe. Caps: 10 passes and 100 inner iterations; the pass cap fails the step.
- Taylor–Green (SPEC D): 6c, GCRO(10) item 1, τ_in 3e-3, chord frozen at u_n (E12 arm a), E1 stop with the ruled floor fail-safe, caps 10/100.
- Diagnostic arm c (SPEC E, heaters only): the final config with reuse item 2 OFF (items 1+3+5, τ_in 3e-2, 6c, chord at u_n, E1 + ruled fail-safe). One change vs arm a.
- Reuse items (ALL_RUNS_TABLE 1.1): 1. keep the Krylov space across chord passes (GCRO(10)); 2. linear residual between true residuals; 3. one FD product per Krylov vector (lagged slope Jacobian); 5. pass-0 slope extrapolated from stored FD quotients.

**Exact solver steps and tolerances (E12 Part 3).** Predictor exact-L SBDF2, FGMRES(10) on the energy row to τ_P = 1e-3, right-preconditioned by Jacobi-CG at τ_CG,pred = 1e-3. Inner solver GCRO(10), restart 10, inner cap 100 new vectors per pass. τ_in 3e-3 (flow cases), 3e-2 (heaters). Heat preconditioner 5 factors (I − γΔt L), γ = 0.2780538411364523; each factor frozen-κ energy-row Jacobi-CG at τ_CG = 1e-3 plus ONE exact-L Richardson correction (6c). FD chord products J v = [f(u_A + εv) − f(u_A)]/ε, ε = 1e-7 (1 + ‖u_A‖₂)/‖v‖₂. Split method: Strang, conduction Δt/2, RK3 flow Δt, conduction Δt/2; conduction = SDIRK2 L-stable (γ = 1 − 1/√2), energy row, κ frozen at the substep start, each stage one Jacobi-CG at τ_CG (1e-6 in E12; 1e-6 and 1e-10 in E15); max step 0.9·min Δx / max(|u_i| + c), recomputed every substep. Precision float64 throughout.

**E1 rule (SPEC B1, verbatim definitions).** d_k = ‖u_k − u_{k−1}‖ (scheme norm of u_n), the update of pass k; u_0 = u^P. ρ_k = d_k / d_{k−1} (k ≥ 2). ŝ_k = ρ_k/(1 − ρ_k) · d_k if ρ_k < 0.9, else ŝ_k = ∞. e_est,k = ‖(7/1440) Δt⁵ N⁽⁴⁾‖ at u_k (RAW estimate, no guard). Accept with clause "E1" at the first true-residual evaluation where ŝ_k ≤ 0.1 · e_est,k. Otherwise the ruled rule: accept at ‖G‖ ≤ 1e-6‖G0‖ (S0_rel1e-6); floor = min ‖G_k‖ over the passes only, registered at the first stall (‖G_k‖ ≥ 0.9‖G_{k−1}‖); accept at ‖G‖ ≤ 10·floor only if floor ≤ 1e-3‖G0‖ (S0_floor_passes); a floor > 1e-3‖G0‖ FAILS the step; the pass cap without acceptance FAILS the step; a failed step ends the march. Heaters with item 2: the true G is evaluated when the linear residual meets the ruled threshold OR when the E1 test on the update norms passes with the latest available estimate; E1 is then confirmed with the fresh e_est at u_k.

**Cost columns (SPEC B7).** f-count: RK3 = counted f calls; split = counted f calls + f_heat calls × (t_fheat/t_f measured in the job) + 0.012 n_Lκ; new scheme = n_f (counted) + 0.055 (n_L + the predictor's exact energy-row applications) + 0.012 n_Lκ. Wall: plain seconds, L40S, after an untimed warm-up, device sync before every timer stop; StepR's diagnostic true-G evaluations excluded for E15 (E12's heater walls include them). Every new-scheme march total includes its RK3 start interval (3M + 3 f).

**Error norm (SPEC B3).** Per field RMS over every cell of x / max|u_ref,field|, then RMS over the 5 fields; no mask; against the stored E12 RK3 h_RK3/4 reference (re-used: REFCHK bitwise equal on all five cases, sha256 manifest).

**Reference certificate (SPEC B3).** d₁ = ‖u_{h/2} − u_{h/4}‖, d₂ = ‖u_h − u_{h/2}‖, observed p = log₂(d₂/d₁), e_ref = d₁/(2^p − 1) if p > 0.3 else d₁; a cell is reference-limited (RL) when e_ref > 0.1 × the error. No new-scheme or split cell in this report is RL (all errors ≥ 1e-9, e_ref ≤ 3e-11). RK3 at h_RK3 is RL at many checkpoints (weak heater, Taylor–Green).

**Answer check (SPEC B6).** Lockstep, 10 steps from the tight answer's history. Tight = E14 code (true G, FD chord at u_n, target 1e-9‖G0‖, 50-pass cap, ends after 8 passes without a 10 % gain; answer = iterate of smallest true ‖G‖). One-step error = ‖u_tight − u_RK3(h/2)‖. Criterion ‖u − u_tight‖ ≤ 0.1 × one-step error.

## 2. Weak heater 128³

Case: weak heater 128³, Δx = 1/128 = 0.0078125; blast with a Gaussian heater of power 1.646e-3, γ = 1.667, μ = 1e-6,
T₀ = 1e-3, κ = 0.216T³. h_RK3 = 2.30968e-5, bound by heat conduction. t₀ = 0.6000003902 → T_end = t₀ + 2700 h_RK3 =
0.6623616236. Probe: M_obs = 400 (E12: 90); M_run = 300 (largest grid value ≤ 400 dividing 2700).

### 2.1 Run A — final config (arm a) and item 2 off (arm c) vs E12 arm a
Why: does the E1 stop keep E12's answer at lower cost? What: march from t₀ to T_end, errors at E12's checkpoints.
Criterion: no failed step; error ≈ E12's; cost below E12's.

| Δt | steps (1 RK3 interval +) | arm | clauses | error at last common checkpoint | E12 error | ratio | f-count to there (E15 / E12) | wall s to there (E15 / E12) | f, wall ratio |
|---|---|---|---|---|---|---|---|---|---|
| 10 × h = 2.30968e-4 | 269 | a | E1 269 | 2.75e-8 (j = 18; E12 failed at 23) | 2.33e-8 | 1.18 | 192.3 / 456.8 | 11.23 / 33.97 | 0.421, 0.331 |
| 10 × h | 269 | c | E1 269 | 2.33e-8 (j = 18) | 2.33e-8 | 1.00 | 308.7 / 456.8 | 17.56 / 33.97 | 0.676, 0.517 |
| 20 × h = 4.61935e-4 | 134 | a | E1 134 | 2.33e-7 (T_end) | 2.13e-7 | 1.09 | 1742.6 / 3813.3 | 102.42 / 281.01 | 0.457, 0.364 |
| 20 × h | 134 | c | E1 134 | 2.13e-7 | 2.13e-7 | 1.00 | 2757.1 / 3813.3 | 157.91 / 281.01 | 0.723, 0.562 |
| 50 × h = 1.15484e-3 | 53 | a | E1 53 | 1.81e-6 | 1.35e-6 | 1.34 | 939.5 / 2275.7 | 51.35 / 149.64 | 0.413, 0.343 |
| 50 × h | 53 | c | E1 53 | 1.35e-6 | 1.35e-6 | 1.00 | 1446.6 / 2275.7 | 79.56 / 149.64 | 0.636, 0.532 |
| 90 × h = 2.07871e-3 | 29 | a | E1 29 | 8.12e-6 | 4.23e-6 | 1.92 | 998.0 / 2102.6 | 51.63 / 130.54 | 0.475, 0.396 |
| 90 × h | 29 | c | E1 29 | 4.24e-6 | 4.23e-6 | 1.00 | 1059.1 / 2102.6 | 55.10 / 130.54 | 0.504, 0.422 |
| 100 × h = 2.30968e-3 | 26 | a | E1 26 | 1.07e-5 | 5.21e-6 | 2.05 | 967.7 / 2146.0 | 49.61 / 131.95 | 0.451, 0.376 |
| 100 × h | 26 | c | E1 26 | 5.13e-6 | 5.21e-6 | 0.985 | 1066.5 / 2146.0 | 54.76 / 131.95 | 0.497, 0.415 |
| 300 × h = 6.92903e-3 (M_run) | 8 | a | E1 8 | 3.50e-4 (T_end) | no E12 cell | – | 1273.1 (903 of it the RK3 start) | 58.13 | – |
| 300 × h | 8 | c | E1 8 | 3.83e-5 (T_end) | no E12 cell | – | 1813.4 | 92.26 | – |

Result: no failed step in any cell. Arm a errors 1.09–2.05 × E12's at 0.41–0.48 × the f-count; arm c errors 0.985–1.00 ×
E12's at 0.50–0.72 × the f-count and 0.42–0.56 × the wall. At 300 h arm a's error is 9.1 × arm c's.
Consistency check: arm c / E12 = 0.9855–1.001 at every common checkpoint (differences ≤ 1e-8, except −6e-8 to −7.6e-8 on
the last three 100 h checkpoints); arm a's excess over E12 ≈ one step's Run D solve error (§2.4).

### 2.2 Run C — split curves (RK3 + split heat, Strang), error at T_end
Why: the fair equal-error comparator (τ_CG 1e-10 removes the conduction-solve floor of τ_CG 1e-6). What: one Strang
substep per interval of M h_RK3 (subdivided if above its own max step), measured costs. Criterion: local slope ≈ 2.

| M | Δt | τ 1e-6: error | slope | f-count | wall s | τ 1e-10: error | slope | f-count | wall s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.310e-5 | 9.47e-5 | – | 8924.4 | 397.55 | 1.71e-7 | – | 9184.2 | 404.82 |
| 2 | 4.619e-5 | 2.35e-5 | −2.01 | 4526.8 | 199.81 | 3.26e-7 | 0.94 | 4674.1 | 205.90 |
| 5 | 1.155e-4 | 4.19e-5 | 0.63 | 1836.8 | 81.28 | 8.27e-7 | 1.02 | 1932.5 | 84.99 |
| 10 | 2.310e-4 | 1.81e-5 (E12) | −1.21 | 938.8 | 42.12 | 1.69e-6 | 1.03 | 996.0 | 43.82 |
| 20 | 4.619e-4 | 9.08e-6 (E12) | −1.00 | 485.2 | 21.80 | 3.57e-6 | 1.08 | 525.2 | 23.23 |
| 50 | 1.155e-3 | 1.10e-5 (E12) | 0.21 | 208.4 | 9.43 | 1.08e-5 | 1.21 | 235.7 | 10.49 |
| 90 | 2.079e-3 | 2.53e-5 (E12) | 1.42 | 122.6 | 5.69 | 2.52e-5 | 1.45 | 143.1 | 6.41 |
| 100 | 2.310e-3 | 2.98e-5 (E12) | 1.56 | 111.5 | 5.18 | 2.98e-5 | 1.59 | 131.0 | 5.89 |
| own max (6 steps, mean 450 h) | – | 4.36e-4 | | 31.2 | 1.42 | 4.36e-4 | | 39.5 | 1.71 |

Result: the τ 1e-6 curve is non-monotone (tolerance-limited below 50 h). The τ 1e-10 curve is monotone but has local
slope ≈ 1 at 1–20 h, not Strang's 2. Explained by E19 (2026-10-09): κ frozen at the start of each SDIRK2 half step;
re-evaluated per stage the order is 2.00 (see the caveat at the top and §2.3).

### 2.3 Cost at equal error and error at equal cost (log–log interpolation on the τ 1e-10 curve; ratio = split / new)

| new-scheme point | error | f-count | wall s | split f at equal error (ratio) | split wall at equal error (ratio) | split error at equal f | at equal wall |
|---|---|---|---|---|---|---|---|
| arm a, 10 h | 9.72e-8 | 3387.0 | 202.05 | below the curve | below | 4.58e-7 | 3.33e-7 |
| arm a, 20 h | 2.33e-7 | 1764.8 | 102.42 | 6638.6 (3.76) | 292.53 (2.86) | 9.13e-7 | 6.8e-7 |
| arm a, 50 h | 1.81e-6 | 948.2 | 51.35 | 940.0 (0.991) | 41.37 (0.806) | 1.79e-6 | 1.43e-6 |
| arm a, 90 h | 8.12e-6 | 1002.8 | 51.63 | 289.4 (0.289) | 12.86 (0.249) | 1.68e-6 | 1.42e-6 |
| arm a, 100 h | 1.07e-5 | 972.0 | 49.61 | 237.6 (0.244) | 10.58 (0.213) | 1.74e-6 | 1.48e-6 |
| arm a, 300 h | 3.50e-4 | 1273.1 | 58.13 | 43.6 (0.0343) | 1.89 (0.0325) | 1.3e-6 | 1.25e-6 |
| arm c, 10 h | 6.17e-8 | 4293.6 | 248.48 | below the curve | below | 3.57e-7 | 2.72e-7 |
| arm c, 20 h | 2.13e-7 | 2779.2 | 157.91 | 7296.8 (2.63) | 321.56 (2.04) | 5.64e-7 | 4.31e-7 |
| arm c, 50 h | 1.35e-6 | 1455.3 | 79.56 | 1229.7 (0.845) | 54.09 (0.68) | 1.12e-6 | 8.89e-7 |
| arm c, 90 h | 4.24e-6 | 1063.8 | 55.10 | 464.1 (0.436) | 20.55 (0.373) | 1.58e-6 | 1.32e-6 |
| arm c, 100 h | 5.13e-6 | 1070.8 | 54.76 | 403.7 (0.377) | 17.89 (0.327) | 1.57e-6 | 1.33e-6 |
| arm c, 300 h | 3.83e-5 | 1813.4 | 92.26 | 117.1 (0.0646) | 5.25 (0.0569) | 8.86e-7 | 7.59e-7 |

- Recomputed independently (along the Δt ordering); identical to E15_tables.md for τ 1e-10.
- τ 1e-6 curve: equal-error readouts are multi-valued (non-monotone curve) and are not reported as single numbers
  (E15_tables.md prints one value from an error-sorted interpolation; see Unreconciled 8).
- New-scheme costs include the RK3 start interval (903 f of 1273 at 300 h; 303 of 972 at 100 h).
- RK3 at h_RK3 (equal-time point): 1.67e-10, 8100 f, 335.17 s. New-scheme cells: 1.9–8.5 × cheaper in f, 1.4–6.8 × in
  wall, errors 370–2.1e6 × RK3's.
- **κ-frozen handicap (E19) and the estimated fair split.** The τ 1e-10 curve above is the handicapped split (local
  slope ≈ 1). E19's window is 200 h_RK3, E15's is 2700 h_RK3, so no direct fair curve exists here (E23 pending). Estimate
  (`analysis_code/f1_fairsplit.py`, declared method): per Δt, fair error = E15 τ 1e-10 error × (E19 κ-per-stage error /
  E19 production error at c = 200 h_RK3) and fair cost = E15 cost × (E19 cost ratio). Error ratios 0.018 (1 h), 0.017 (2 h),
  0.043 (5 h), 0.083 (10 h), 0.155 (20 h), 0.32 (50 h), 0.48 (100 h); cost ratios 1.05–1.43 (f), 1.08–1.45 (wall).
  Estimated fair split at equal error (split cost / new-scheme cost):

  | new-scheme point | error | f-count | est. fair split f at equal error (ratio) | wall (ratio) | handicapped τ 1e-10 readout (f ratio) |
  |---|---|---|---|---|---|
  | arm a, 10 h | 9.72e-8 | 3387.0 | 1313.9 (0.388) | 59.5 (0.294) | below the curve |
  | arm a, 20 h | 2.33e-7 | 1764.8 | 893.9 (0.507) | 40.6 (0.397) | 3.76 |
  | arm a, 50 h | 1.81e-6 | 948.2 | 390.6 (0.412) | 17.9 (0.348) | 0.991 |
  | arm a, 90 h | 8.12e-6 | 1002.8 | 226.8 (0.226) | 10.4 (0.201) | 0.289 |
  | arm a, 100 h | 1.07e-5 | 972.0 | 206.4 (0.212) | 9.4 (0.190) | 0.244 |
  | arm c, 10 h | 6.17e-8 | 4293.6 | 1614.8 (0.376) | 73.1 (0.294) | below the curve |
  | arm c, 20 h | 2.13e-7 | 2779.2 | 929.6 (0.334) | 42.2 (0.267) | 2.63 |
  | arm c, 50 h | 1.35e-6 | 1455.3 | 437.4 (0.301) | 20.0 (0.252) | 0.845 |
  | arm c, 90 h | 4.24e-6 | 1063.8 | 284.2 (0.267) | 13.0 (0.236) | 0.436 |
  | arm c, 100 h | 5.13e-6 | 1070.8 | 265.9 (0.248) | 12.2 (0.222) | 0.377 |

  The 300 h points lie above the estimated curve's error range (no readout). Sensitivity: with E19's c = 100 ratios the
  f ratios move by ≤ 0.04 (`f1_fairsplit.out`). Direction of the bias: E19's error ratio falls from c = 100 to c = 200
  (10 h: 0.096 → 0.083), so over 2700 h the fair split is probably even more accurate than estimated; the estimate favours
  the new scheme. Reading: against the estimated fair split, the split is cheaper than every weak-heater new-scheme point
  (2.7–4.0× in f against arm c, 2.0–4.7× against arm a). The handicapped readout "arm c 2.6× cheaper at 20 h" does not
  survive the estimate. E23 decides.


### 2.4 Run D — answer check (10-step lockstep), 20 and 90 h_RK3
Why: is the accepted iterate the answer? What: production step vs the tight E14 solve from the same history.
Criterion: ‖u − u_tight‖ ≤ 0.1 × one-step error.

| cell | arm | steps passing | ratio per step (1…10) | accepted ‖G‖/‖G0‖ | f-count per step | wall s per step |
|---|---|---|---|---|---|---|
| 20 × h = 4.61935e-4 | a | 0 of 10 | 0.171, 2.6, 3.92, 2.83, 7.15, 3.99, 3.32, 3.39, 4.64, 4.36 | 2.2e-3–4.6e-3 | 12.5–13.5 | 0.74–0.78 |
| 20 × h | c | 10 of 10 | 2.1e-3, 1.6e-4, 1.4e-4, 1.5e-4, 8.9e-5, 2.4e-4, 1.2e-4, 3.9e-4, 9.6e-5, 1.5e-4 | 7.8e-8–4.6e-7 (step 1: 2.1e-5) | 15.8–22.3 | 0.89–1.30 |
| 90 × h = 2.07871e-3 | a | 0 of 10 | 0.426, 3.13, 3.81, 3.09, 3.23, 3.42, 3.21, 3.69, 3.92, 3.12 | 2.2e-3–6.9e-3 | 15.6–25.4 | 0.86–1.44 |
| 90 × h | c | 9 of 10 | 0.0226, 2.8e-3, 3.1e-3, 1.3e-3, 2.6e-3, 1.1e-3, 0.016, 3.3e-3, 2.3e-3, 0.259 | 1.6e-6–4.5e-6 (step 1: 5.4e-4) | 20.7–29.6 | 1.15–1.67 |

Caveat: every tight solve ended "unreachable_stall" (‖G‖/‖G0‖ 1.9e-8–1.4e-7; one at 1.0e-6). The repeat spread is 0
because the code is deterministic; it does not certify the tight answer.

## 3. Shocked blast 128³ and 64³
Case: point blast, γ = 1.667, μ = 1e-6, T₀ = 1e-3, κ = 0.216T³, no heater. Blast 128³: Δx = 1/128, h_RK3 =
1.01145e-3, t₀ = 0.5007575822 → 0.7030482663 (200 h_RK3). Blast 64³: Δx = 1/64, h_RK3 = 4.33369e-3, t₀ = 0.5020680671 →
1.022110596 (120 h_RK3). Which limit binds h_RK3 is not recorded; the acoustic CFL of h_RK3 is 0.054 (128³) / 0.111
(64³), so it is not the acoustic limit (split own max at CFL 0.9 = 16.7 / 8.57 h_RK3). (SPEC Part C's T values
0.7030576 and 1.0221121 use the rounded h_RK3; the exact ends are as above.)
Scheme: new scheme, chord rebuilt at the iterate every pass (kept space cleared), 6c, GCRO(10) item 1, τ_in 3e-3, E1
with the ruled fail-safe, caps 10/100. Why: final config vs E12 arm b (same chord treatment) and arm a. Criterion as §2.1.

| cell | Δt | steps | clauses | error at T_end | last common checkpoint: E15 / E12 b error | f, wall vs E12 b | f, wall vs E12 a | E12 status | f-count / wall s to T_end |
|---|---|---|---|---|---|---|---|---|---|
| blast 128³ | 1 × h = 1.01145e-3 | 199 | E1 199 | 1.10e-6 | 1.10e-6 / 1.10e-6 (T_end) | 0.79, 0.81 | 0.69, 0.70 | both ok | 3959.8 / 219.52 |
| blast 128³ | 2 × h = 2.02291e-3 | 99 | E1 99 | 4.62e-6 | 4.48e-6 / 4.48e-6 (j = 88) | 0.65, 0.66 | 0.55, 0.54 | both FAILED at 91 (floor 1.19e-3 ‖G0‖) | 2090.0 / 114.13 |
| blast 64³ | 1 × h = 4.33369e-3 | 119 | E1 119 | 6.21e-6 | 8.48e-6 / 8.47e-6 (j = 36) | 0.65, 0.66 | 0.56, 0.56 | both FAILED at 44 (floor 4.85e-3) | 2651.4 / 31.61 |
| blast 64³ | 2 × h = 8.66738e-3 | 59 | E1 59 | 2.75e-5 | 1.80e-5 / 1.81e-5 (j = 2) | 0.48, 0.46 | 0.42, 0.39 | both FAILED at 3 (floor 1.14e-3) | 1546.9 / 18.66 |

- Mechanism: E12 fails when the true residual stalls just above 1e-3 ‖G0‖ (U-23). E15's E1 accepts at the same
  residual (1.19e-3, 4.85e-3, 1.83e-3 ‖G0‖) at pass 2. Accepted ‖G‖/‖G0‖ over all blast steps 5.7e-7–1.1e-2.
  Positivity: min ρ 0.080 / 0.122; min p = 6.0e-4 and min T = 1.0e-3 (ambient) on every step. No positivity event.
- Run D, blast 128³ at 2 h_RK3: 10 of 10 pass (ratios 5.8e-5–7.6e-3). Steps 2 and 7: tight solve unconverged
  (6.9e-4, 1.2e-4 ‖G0‖), not informative.
- Split curves and readouts: see `E15_analysis_findings_20261008.md` T3 (tables per M, both tolerances). Equal error vs τ 1e-10:
  split cheaper by 6.6× f / 8.2× wall (128³, 1 h), 5.7× / 6.9× (128³, 2 h), 6.1× / 7.9× (64³, 2 h); 64³ 1 h is more
  accurate than every split point (no readout). Equal cost: none (every new-scheme point costs more than the most
  expensive split point). RK3 at h_RK3 (equal time): 7.50e-7, 600 f, 25.24 s (128³); 6.39e-6, 360 f, 2.12 s (64³).
- κ-frozen handicap: the blast τ 1e-10 split curves have local slopes 2.2–2.9 (128³) and 2.3–3.0 (64³); no first-order
  signature is visible, so the E19 handicap is not expected to change these readouts much (no heater; κ = 0.216T³ still
  frozen per half step). E23 does not cover the blasts.


## 4. Taylor–Green 128³
Case: Taylor–Green vortex, Mach 0.35, γ = 1.667, μ = 1e-6, κ = 0.05T³; Δx = 1/128; h_RK3 = 1.01999e-4, bound by heat
(λ_diff/λ_ac = 18.7); t₀ = 1.200025024 → T_end = 1.24082473 (400 h_RK3). Probe: M_obs = 6 (E12: 5), M_run = 5 (largest
grid value ≤ 6 dividing 400). REFCHK: bitwise equal (h/4 and h/2 to 2 h_RK3), 164 E12 reference files, sha manifest.

### 4.1 Run A — adopted configuration (flow settings) vs E12 arm a
Scheme: new scheme, exact-L SBDF2 predictor τ_P 1e-3, true G, 6c, GCRO(10) item 1, τ_in 3e-3, chord frozen at u_n, E1
stop with the ruled floor fail-safe, caps 10/100. Why: the full adopted configuration on a flow case (user order, SPEC D).
What: march t₀ → T_end, 1 RK3 start interval (M RK3 steps) + 400/M − 1 new-scheme steps; errors at E12's checkpoints.
Criterion: no failed step; error ≈ E12's; cost below E12's.

| Δt | steps | clauses | error at T_end (E15 / E12 arm a) | ratio | f-count (E15 / E12) | wall s (E15 / E12) |
|---|---|---|---|---|---|---|
| 2 × h = 2.03999e-4 | 199 | 1e-6 141, E1 56, floor 2 | 1.31e-9 / 1.14e-9 | 1.15 | 5554.2 / 5565.6 (0.998) | 304.60 / 302.97 (1.01) |
| 5 × h = 5.09996e-4 (M_run) | 79 | 1e-6 59, E1 16, floor 4 | 7.36e-9 / 4.21e-9 | 1.75 | 3721.5 / 3746.6 (0.993) | 206.65 / 207.18 (0.997) |
| 10 × h = 1.01999e-3 | 39 | 1e-6 27, E1 7, floor 5 | 2.06e-8 / 2.06e-8 | 1.00 | 2652.5 / 2650.4 (1.00) | 148.91 / 148.10 (1.01) |

Result: no failed step. E1 saved nothing (it stopped at the same pass as E12's 1e-6 on 55/56, 15/16, 7/7 E1 steps). The
one earlier stop per march (2 h step 116 at 3.0e-5 ‖G0‖; 5 h step 50 at 2.3e-5 ‖G0‖) sets the whole error gap (§7).
Consistency: errors identical to E12 to 4 digits through j = 112 (2 h) and j = 48 (5 h), then the gap appears at the
early-accepted step. RK3 at h_RK3 (equal time): 1.76e-10, 1200 f, 47.18 s: 2.2–4.6× cheaper in f and 7–117× more
accurate than the new-scheme cells. No Run D cell for Taylor–Green.

### 4.2 Run C — split curves (RK3 + split heat, Strang), error at T_end
Case as above. Scheme: Strang, conduction Δt/2 (SDIRK2, κ frozen at the half-step start, Jacobi-CG to τ_CG), RK3 flow Δt,
conduction Δt/2. Δt = M × h_RK3 = 1.02e-4 (1 h), 2.04e-4, 5.10e-4, 1.02e-3, 2.04e-3 (20 h); own max = acoustic CFL 0.9
recomputed every step (8 steps, mean 50 h_RK3). Steps to T_end = 400/M. Why: the fair equal-error comparator. What: one
Strang substep per interval. Criterion: local slope ≈ 2 once τ_CG no longer limits.

| M | Δt | τ 1e-6: error | slope | f-count | wall s | src | τ 1e-10: error | slope | f-count | wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1.020e-4 | 5.27e-6 | – | 1304.3 | 56.17 | E15 | 5.18e-9 | – | 1342.5 | 57.80 |
| 2 | 2.040e-4 | 1.72e-5 | 1.70 | 652.2 | 28.47 | E12 | 1.51e-8 | 1.55 | 680.9 | 29.37 |
| 5 | 5.100e-4 | 6.27e-5 | 1.41 | 260.9 | 11.59 | E12 | 8.40e-8 | 1.87 | 280.1 | 12.17 |
| 10 | 1.020e-3 | 1.25e-5 | −2.32 | 134.2 | 6.11 | E12 | 3.17e-7 | 1.92 | 145.8 | 6.43 |
| 20 | 2.040e-3 | 4.61e-6 | −1.44 | 69.1 | 3.21 | E12 | 1.19e-6 | 1.90 | 76.7 | 3.46 |
| own max (8 steps, mean 50 h) | – | 7.69e-6 | | 29.2 | 1.29 | E12 | 6.81e-6 | | 34.5 | 1.51 |

Result: τ 1e-6 is tolerance-limited and non-monotone at every Δt (errors 4.6e-6–6.3e-5). τ 1e-10 is monotone with local
slope 1.87–1.92 at 2–20 h and 1.55 at 1–2 h. κ-frozen handicap (E19): on Taylor–Green it is small at 5–20 h (slopes near
2, κ = 0.05T³ varies little over a step); the 1.55 at 1–2 h may be its first-order residue. E19 has no Taylor–Green data,
so no fair-curve estimate is made; E23 covers it.

### 4.3 Equal-error and equal-cost readouts (log–log interpolation along Δt on the τ 1e-10 curve; ratio = split / new)
Population: error at T_end, scheme norm, every cell, no mask. New-scheme costs include the RK3 start interval (3M + 3 f).

| new-scheme point | its error | its f-count | its wall s | split f at equal error (ratio) | split wall at equal error (ratio) | split error at equal f / equal wall |
|---|---|---|---|---|---|---|
| E15 adopted, 2 h | 1.31e-9 | 5576.1 | 304.60 | below the curve (more accurate than every split point) | below | outside (costs more than every split point) |
| E15 adopted, 5 h | 7.36e-9 | 3730.2 | 206.65 | 1074.3 (0.288) | 46.29 (0.224) | outside |
| E15 adopted, 10 h | 2.06e-8 | 2656.8 | 148.91 | 580.9 (0.219) | 25.09 (0.169) | outside |
| E12 arm a (ruled stop), 2 h | 1.14e-9 | 5565.6 | 302.97 | below the curve | below | outside |
| E12 arm a (ruled stop), 5 h | 4.21e-9 | 3746.6 | 207.18 | below the curve | below | outside |
| E12 arm a (ruled stop), 10 h | 2.06e-8 | 2650.4 | 148.10 | 580.9 (0.219) | 25.09 (0.169) | outside |

- Against τ 1e-6: every new-scheme point is 200–5e4× more accurate than every split point; no readout exists.
- Checked by hand (5 h): t = ln(7.36/5.18)/ln(15.1/5.18) = 0.328; f = 1342.5 × (680.9/1342.5)^0.328 = 1074 (agrees).
- Reading: where a readout exists, the handicapped split is 3.5× (5 h) and 4.6× (10 h) cheaper in f, 4.5× and 5.9× in
  wall. The E15 and E12 10 h points coincide. The 2 h points (both) and E12's 5 h point are more accurate than the
  finest split point (1 h, 5.18e-9) and cost 4.1× its f-count; no comparison without extrapolation.
- Handicap note: these readouts are against the κ-frozen split; on this case the handicap is probably small (slopes
  1.87–1.92), so the readouts are not expected to move much. E23 decides.

## 5. Strong heater 128³
Case: strong heater 128³ (blast with a Gaussian heater of power 1.646e-2, γ = 1.667, μ = 1e-6, T₀ = 1e-3, κ = 0.216T³),
Δx = 1/128 = 0.0078125; h_RK3 = 2.80206e-6, bound by heat conduction; t₀ = 1.100002012 → T_end = t₀ + 9000 h_RK3 =
1.125220536. REFCHK: bitwise equal (h/4 and h/2 to 10 h_RK3; 208 E12 reference files, sha manifest, none missing).
Probe (20 steps, E12 grid): M = 450 pass (E1 20), 900 pass (E1 19, floor 1), 1000 pass (E1 20). M_obs = 1000 is the TOP
of the probe grid (grid-capped), not a measured limit (E12: 450). M_run = 1000. (E16, same adopted configuration: ok at
1250, failed at 1500 and 2000 h_RK3.)

### 5.1 Run A — adopted configuration (arm a) and item 2 off (arm c) vs E12 arm a
Scheme arm a: new scheme (implicit slope, option-B weights, no top rung, FD slope), exact-L SBDF2 predictor τ_P 1e-3, true
G (full WENO5-Z), chord frozen at u_n, 6c, GCRO(10) reuse items 1+2+3+5, τ_in 3e-2, E1 stop with the ruled fail-safe,
caps 10/100. Arm c: the same with item 2 off (items 1+3+5). Δt = M × h_RK3 (heat-limited h_RK3). Steps: 1 RK3 start
interval (M RK3 steps) + 9000/M − 1 new-scheme steps. Why: does E1 keep E12's answer at lower cost? What: march to
T_end, errors at E12's checkpoints. Criterion: no failed step; error ≈ E12's; cost below E12's.
Errors and costs at the last common checkpoint = T_end in every cell (all E12 cells completed); f-count in E12's measure.

| Δt | new-scheme steps | arm | clauses | passes min/med/max | accepted ‖G‖/‖G0‖ min/med/max | error at T_end | E12 error | ratio | f-count (E15 / E12) | wall s (E15 / E12) | f, wall ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 × h = 2.80206e-5 | 899 | a | 1e-6 894, E1 5 | 2/3/3 | 2.6e-7 / 3.6e-7 / 8.4e-4 | 4.63e-8 | 4.52e-8 | 1.02 | 12528.2 / 12497.1 | 747.55 / 916.80 | 1.00, 0.815 |
| 10 × h | 899 | c | 1e-6 899 | 2/2/2 | 3.7e-7 / 5.1e-7 / 6.0e-7 | 5.03e-8 | 4.52e-8 | 1.11 | 10338.5 / 12497.1 | 614.90 / 916.80 | 0.827, 0.671 |
| 20 × h = 5.60412e-5 | 449 | a | E1 449 | 2/2/2 | 4.5e-4 / 5.2e-4 / 6.0e-4 | 4.77e-9 | 4.77e-9 | 1.00 | 5599.1 / 8032.1 | 331.46 / 583.99 | 0.697, 0.568 |
| 20 × h | 449 | c | E1 449 | 2/2/2 | 2.4e-6 / 3.5e-6 / 1.2e-5 | 5.67e-9 | 4.77e-9 | 1.19 | 5490.9 / 8032.1 | 321.20 / 583.99 | 0.684, 0.550 |
| 50 × h = 1.40103e-4 | 179 | a | E1 88, 1e-6 91 | 2/4/6 | 7.7e-9 / 6.5e-7 / 3.2e-3 | 4.54e-8 | 3.03e-8 | 1.50 | 3951.6 / 4526.5 | 222.37 / 308.95 | 0.873, 0.720 |
| 50 × h | 179 | c | E1 179 | 2/2/3 | 1.1e-8 / 1.9e-5 / 7.2e-5 | 3.05e-8 | 3.03e-8 | 1.01 | 2694.1 / 4526.5 | 151.45 / 308.95 | 0.595, 0.490 |
| 90 × h = 2.52185e-4 | 99 | a | E1 94, 1e-6 5 | 3/5/5 | 2.3e-8 / 9.9e-8 / 7.3e-3 | 1.43e-7 | 1.02e-7 | 1.40 | 3491.7 / 3730.9 | 190.87 / 237.67 | 0.936, 0.803 |
| 90 × h | 99 | c | E1 99 | 3/3/3 | 2.0e-8 / 5.6e-8 / 2.4e-6 | 9.95e-8 | 1.02e-7 | 0.976 | 2495.9 / 3730.9 | 134.48 / 237.67 | 0.669, 0.566 |
| 450 × h = 1.26093e-3 | 19 | a | E1 19 | 3/3/3 | 3.8e-4 / 1.1e-3 / 1.3e-3 | 3.59e-6 | 2.20e-6 | 1.63 | 1923.8 / 3065.1 | 84.74 / 156.78 | 0.628, 0.540 |
| 450 × h | 19 | c | E1 16, 1e-6 3 | 3/3/4 | 1.5e-7 / 1.1e-6 / 4.1e-5 | 2.21e-6 | 2.20e-6 | 1.00 | 2196.4 / 3065.1 | 99.15 / 156.78 | 0.717, 0.632 |
| 1000 × h = 2.80206e-3 (M_run) | 8 | a | E1 8 | 2/3/3 | 1.4e-3 / 2.9e-3 / 3.8e-3 | 2.63e-5 | no E12 cell | – | 3383.6 to T_end (3003 of it the RK3 start) | 140.67 | – |
| 1000 × h | 8 | c | E1 5, 1e-6 3 | 3/4.5/5 | 3.0e-7 / 8.4e-6 / 1.0e-4 | 9.84e-6 | no E12 cell | – | 3945.0 to T_end (3003 RK3 start) | 171.00 | – |

(passes and residuals: min/med/max over every step of the march = footnote scatter of each cell;
`analysis_code/f2_strong_cells.out`.)

Result: no failed step in any cell. Arm a errors 1.00–1.63 × E12 (1.40–1.63 at 50–450 h) at 0.63–1.00 × the f-count. Arm
c errors 0.976–1.19 × E12 at 0.60–0.83 × the f-count and 0.49–0.67 × the wall. At 1000 h arm a's error is 2.67 × arm c's.
Arm a accepts at ‖G‖/‖G0‖ up to 7.3e-3 (E1 on item-2 linear passes, §6); arm c never above 1.0e-4.
Consistency check: arm c's per-checkpoint errors equal E12's to 2–3 digits at 450 h (j = 2–5: 6.06e-7, 8.42e-7, 9.98e-7,
1.14e-6 vs E12 6.06e-7, 8.42e-7, 9.96e-7, 1.14e-6) and at 90 h (6.23e-9 at j = 2 and 3.31e-8 at j = 8, both arms).

**The arm-c 1.11× (10 h) and 1.19× (20 h): a mild degradation, explained from the step records**
(`analysis_code/f2_armc_small.out`, `f6_u21.out`).
- 10 h: E1 never fires in arm c (need = ŝ/(0.1 e_raw) = 6.4–273 at the stop pass). Every step stops by the 1e-6 clause at
  pass 2, at ‖G‖/‖G0‖ = 3.7e-7–6.0e-7 (median 5.1e-7). E12 stops at pass 3 (its pass 2 is an item-2 linear pass) at
  2.1e-7–4.7e-7 (median 3.6e-7). Both obey the same clause; arm c lands 1.41× higher (median). At 10 h the global error
  is solve-dominated (§8 item 11, T6): the summed solve-error proxy is 6.05e-8 (arm c) vs 4.01e-8 (E12), and the errors
  are 5.03e-8 vs 4.52e-8. So the 1.11× is the 1e-6 clause accepting with less margin when every pass uses the true G.
- 20 h: every arm-c step is accepted by E1 at pass 2, at ‖G‖/‖G0‖ = 2.4e-6–1.2e-5 (median 3.5e-6), vs E12's 1e-6 clause at
  3.3e-8–9.8e-7 (median 2.6e-7): 13× looser. The solve-error proxy sums to 2.48e-9 (arm c) vs 2.0e-10 (E12); the error
  excess is 0.90e-9, i.e. about 36 % of the proxy reaches T_end. E1 behaves as designed per step (ŝ ≤ 0.1 e_raw, ρ at
  stop 7e-4), but 449 per-step solve errors with ŝ ≈ 1 % of e_raw (median need 0.12) add up to 19 % of the global
  error. Stated plainly: arm c is 19 % less accurate than E12 at 20 h, for 32 % fewer f.

### 5.2 Run B — RK3 at h_RK3 and the split at τ_CG 1e-6 (the comparisons E12 never ran)
- RK3 at h_RK3 (entry RK3c, instrumented): 9000 steps of 2.80206e-6 (heat limit), t₀ → T_end. Why: equal-time comparator.
  Criterion: f calls per step = 3 (run-time check 3.0). Result: error at T_end 5.22e-12 (observed order 1.8–4.0 along
  the checkpoints; reference-limited at 15 checkpoints between 7920 and 8800 h_RK3), 27000 f, 1090.96 s (0.1212 s per
  step; t_f 43.21 ms). Every new-scheme cell is 2.1–14× cheaper in f and 1.5–13× in wall, with errors 9e2–5e6 × RK3's.
- Split τ_CG 1e-6 (one Strang substep per interval of M h_RK3; no subdivision needed, own max ≈ 3000 h_RK3): table 5.3.
  Result: tolerance-limited and non-monotone at every Δt below 50 h (errors 1.8e-4–1.8e-3 at 1–20 h).

### 5.3 Run C — split curves at both tolerances, error at T_end
Case as above; Δt = M × 2.80206e-6, M = 1, 2, 5, 10, 20, 50, 90, 450; own max = acoustic CFL 0.9 recomputed every step
(3 steps, mean ≈ 3000 h_RK3). Steps = 9000/M. Why: the equal-error comparator. Criterion: local slope ≈ 2 once τ_CG no
longer limits.

| M | Δt | τ 1e-6: error | slope | f-count | wall s | τ 1e-10: error | slope | f-count | wall s |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2.802e-6 | 4.15e-4 | – | 29757.9 | 1305.33 | 2.02e-7 | – | 30622.9 | 1341.11 |
| 2 | 5.604e-6 | 1.83e-3 | 2.14 | 14949.0 | 656.07 | 2.64e-7 | 0.39 | 15527.4 | 678.91 |
| 5 | 1.401e-5 | 2.01e-4 | −2.41 | 6124.2 | 267.85 | 6.19e-7 | 0.93 | 6384.2 | 279.02 |
| 10 | 2.802e-5 | 3.77e-4 | 0.91 | 3105.5 | 136.11 | 1.28e-6 | 1.04 | 3321.5 | 144.81 |
| 20 | 5.604e-5 | 1.80e-4 | −1.07 | 1606.1 | 70.39 | 2.67e-6 | 1.07 | 1738.6 | 75.64 |
| 50 | 1.401e-4 | 1.32e-5 | −2.85 | 690.3 | 30.19 | 7.74e-6 | 1.16 | 761.4 | 33.37 |
| 90 | 2.522e-4 | 1.79e-5 | 0.52 | 406.4 | 18.02 | 1.68e-5 | 1.32 | 467.3 | 20.47 |
| 450 | 1.261e-3 | 2.16e-4 | 1.55 | 100.2 | 4.52 | 2.16e-4 | 1.59 | 127.6 | 5.62 |
| own max (3 steps) | – | 2.26e-3 | | 24.3 | 1.06 | 2.26e-3 | | 32.9 | 1.38 |

Result: τ 1e-10 is monotone with local slope 0.93–1.16 at 2–50 h (the κ-frozen first-order signature E19 identified on
the weak heater) and 0.39 at 1–2 h (flattening, unexplained, §8). Not Strang's 2.

### 5.4 Readouts (τ 1e-10 curve, log–log along Δt; ratio = split / new; new-scheme costs include the RK3 start)
| new-scheme point | error | f-count | wall s | split f at equal error (ratio) | split wall at equal error (ratio) | split error at equal f | at equal wall |
|---|---|---|---|---|---|---|---|
| arm a, 10 h | 4.63e-8 | 12627.0 | 747.55 | below the curve | below | 3.22e-7 | 2.54e-7 |
| arm a, 20 h | 4.77e-9 | 5673.2 | 331.46 | below | below | 7.06e-7 | 5.25e-7 |
| arm a, 50 h | 4.54e-8 | 3981.1 | 222.37 | below | below | 1.04e-6 | 7.95e-7 |
| arm a, 90 h | 1.43e-7 | 3508.1 | 190.87 | below | below | 1.20e-6 | 9.41e-7 |
| arm a, 450 h | 3.59e-6 | 1928.0 | 84.74 | 1383.2 (0.717) | 60.30 (0.712) | 2.38e-6 | 2.35e-6 |
| arm a, 1000 h | 2.63e-5 | 3383.6 | 140.67 | 372.3 (0.110) | 16.33 (0.116) | 1.25e-6 | 1.32e-6 |
| arm c, 10 h | 5.03e-8 | 10437.4 | 614.90 | below | below | 3.87e-7 | 2.90e-7 |
| arm c, 20 h | 5.67e-9 | 5565.0 | 321.20 | below | below | 7.21e-7 | 5.41e-7 |
| arm c, 50 h | 3.05e-8 | 2723.6 | 151.45 | below | below | 1.60e-6 | 1.21e-6 |
| arm c, 90 h | 9.95e-8 | 2512.3 | 134.48 | below | below | 1.75e-6 | 1.39e-6 |
| arm c, 450 h | 2.21e-6 | 2200.5 | 99.15 | 2055.4 (0.934) | 89.47 (0.902) | 2.04e-6 | 1.96e-6 |
| arm c, 1000 h | 9.84e-6 | 3945.0 | 171.00 | 654.2 (0.166) | 28.67 (0.168) | 1.05e-6 | 1.06e-6 |

- Against τ 1e-6 (non-monotone, §8 item 8): only error-at-equal-cost is reported: split 2.2e-4–1.6e-3 at the new-scheme
  costs, i.e. 13× (arm a, 1000 h) to 5e4× (20 h) less accurate. E15_tables.md prints equal-error values against it at 1000 h (arm a 510.7 f); not
  used (multi-valued curve).
- Reading, handicapped competitor: at 10–90 h the new scheme (both arms) is more accurate than the finest split point;
  at equal f the split is 7–150× less accurate (arm c: 7.7× at 10 h, 127× at 20 h, 52× at 50 h, 18× at 90 h). At 450 h
  the split is 1.07–1.4× cheaper at equal error; at 1000 h 6–9× cheaper.
- **κ-frozen handicap**: E19 has no strong-heater data, so no fair-curve estimate is made here. On the weak heater the
  fair split is 6–57× more accurate than the handicapped one at 1–20 h (E19, 200 h window). If a similar factor holds
  here, the 7–150× equal-cost advantage at 10–90 h shrinks to roughly 0.1–25×, and the 450/1000 h readouts move further
  in the split's favour. Indicative only; E23 decides.

### 5.5 Run D — answer check, 10-step lockstep at 450 h_RK3 = 1.26093e-3
Case as above; scheme arm a or arm c from the tight answer's history; tight = E14 code (true G, FD chord at u_n, items
{1, 3}, target 1e-9‖G0‖, 50-pass cap, 8-pass stall end). Why: is the accepted iterate the answer? What: 10 steps, each
from the same history. Criterion: ‖u − u_tight‖ ≤ 0.1 × one-step error (one-step error 4.95e-7–6.51e-7; RK3's own
1.0e-12–1.4e-12).

| arm | steps passing | ratio per step (1…10) | clauses | accepted ‖G‖/‖G0‖ | f-count per step | wall s per step |
|---|---|---|---|---|---|---|
| a | 0 of 10 | 0.223, 3.55, 3.31, 3.51, 2.92, 3.40, 3.71, 3.86, 3.49, 3.15 | E1 10 (3 passes, item-2 pattern 1,2,2 inner its) | 4.4e-4–1.24e-3 | 28.8–29.2 | 1.51–1.56 |
| c | 8 of 10 | 5.1e-3, 4.2e-3, 0.381, 0.085, 0.034, 0.129, 2.5e-3, 6.1e-3, 4.9e-3, 2.3e-3 | E1 9, 1e-6 1 | 1.4e-6–4.1e-5 (step 5: 1.7e-7) | 37.8–61.8 | 1.97–3.25 |

Caveat: every tight solve ended "unreachable_stall" at ‖G‖/‖G0‖ = 1.4e-7–2.3e-7. That is only about 10× below arm c's
typical accepted residual and above arm c's step 5 (1.68e-7); the check is weak for arm c here (§8 item 3). Arm c's two
failing steps (3: 0.381; 6: 0.129) were accepted at normal residuals (1.5e-6, 1.7e-6), the same pattern as the weak
heater 90 h step 10 (§8 item 2).
Consistency with Run A: arm a fails the answer check by 2.9–3.9 one-step errors (steps 2–10) and is 1.63 × E12 at 450 h;
arm c passes 8 of 10 and equals E12 (1.00). Same sign on both routes, as on the weak heater.

### 5.6 Reference certificate
E15 RK3 entry (h, h/2, h/4): observed order 1.8–4.0 along the checkpoints (2.21 at T_end); e_ref ≤ 5.2e-13. RK3 at
h_RK3 is reference-limited at 15 checkpoints (7920–8800 h_RK3), not at T_end. No new-scheme or split cell is
reference-limited (errors ≥ 4.77e-9).

## 6. Proposed configuration change for ruling: reuse item 2 off when E1 is the stop
PROPOSAL; the adopted configuration is not replaced in any table. Evidence: `E15_analysis_findings_20261008.md` T1
(weak heater) and §5 here (strong heater).
- Mechanism: with item 2 on, the pass that triggers E1 solves the chord system with the previous pass's linear
  residual. Its update shrinks by the inner-solve factor (ρ ≈ 5e-3) while the true residual falls by 0–38 %. Weak heater:
  every step at 20–300 h (250 of 269 at 10 h). Strong heater: the E1 stop pass had a linear-residual right side on
  5/5 (10 h), 449/449 (20 h), 67/88 (50 h), 20/94 (90 h), 19/19 (450 h), 8/8 (1000 h) E1 steps (`f2_linear_rhs.out`).
- ŝ vs the real solve error ‖u − u_tight‖ (weak heater Run D, steps 2–10): 3e3–3e6× too small with item 2 on; within
  0.25–4.7× with item 2 off (18 of 20 steps).
- Answer check: item 2 on 0 of 30 steps (weak heater 20 and 90 h, strong heater 450 h; ratios 0.17–7.15); item 2 off 27
  of 30 (ratios 8.9e-5–0.381).
- Error vs E12 at T_end: item 2 on 1.09–2.05× (weak heater), 1.00–1.63× (strong heater); item 2 off 0.985–1.00× (weak) and
  0.976–1.19× (strong; the 1.11× and 1.19× at 10 and 20 h are explained in §5.1).
- Largest step: item 2 on is 9.1 × item 2 off at 300 h (weak heater) and 2.67× at 1000 h (strong heater).
- Cost: item 2 off is 1.06–1.61 × item 2 on in f on the weak heater; on the strong heater 0.68–1.17 × (cheaper at 10, 20,
  50, 90 h; dearer at 450 and 1000 h). Versus E12: 0.50–0.72× f and 0.42–0.56× wall (weak), 0.60–0.83× f and 0.49–0.67×
  wall (strong).
- Further evidence from E21 (E16's hot conduction bump 64³ cells, item 2 off, 2026-10-09): with item 2 off the 200 Δt_cond
  cells FAIL at the first step: the chord contraction is 0.51 and then 1.05, the residual floors at 0.535‖G0‖, and the
  ruled floor rule fails the step (floor > 1e-3‖G0‖). E16's item-2-on cells at the same Δt were "ok" with every step by E1,
  accepted at ‖G‖/‖G0‖ median 0.029 and up to 3.38. That is the same artefact as T1: E1 fired on linear-residual passes and
  accepted steps whose true residual had not fallen (up to 3.4× the starting residual). The larger hot-bump steps failed in
  both arms (non-finite). E21's strong-heater cells are invalid (one process ran all entries; the strong-heater steps did
  not start from the same state) and are being rerun; they are not used here.
- Open: the three failing item-2-off steps (weak heater 90 h step 10; strong heater 450 h steps 3 and 6) are unexplained
  (§8 item 2); an alternative that keeps item 2 but forms ρ only between true-residual iterates was not tested.

## 7. E1 vs the 1e-6 clause
- Strong heater 10 h, arm a: with item 2 on, E1 can never fire at pass 3 (ρ_3 = 3.1–3.3 by construction) and fires at pass
  2 only on the item-2 artefact (5 steps, at 8.2e-4 ‖G0‖). If it had fired at pass 2 on every step: 9.40 instead of 14.03 f
  per step, at 8e-4 ‖G0‖ instead of 4e-7. The pass-2 true-G evaluation is forced on every step by the pass-0 estimate, which
  is 98–2680× the estimate at the iterate.
- Strong heater 10 h, arm c: E1 never fires (need 6.4–273); the 1e-6 clause stops every step at pass 2. At 20–90 h arm c
  stops by E1 on every step (on 16 of 19 at 450 h, 5 of 8 at 1000 h). So on the strong heater E1 is a real saving only
  with item 2 off and only from 20 h up (0.60–0.68× E12's f at 20–90 h).
- Taylor–Green: on the 1e-6 steps ŝ would have needed to be 18× (2 h), 31× (5 h), 75× (10 h) smaller (medians). E1 stops
  never came earlier than 1e-6 except once per march, on a stalled chord iteration: ρ from update norms (0.009) hid a true
  contraction of 0.26, and e_raw at the unconverged iterate was 14–16× the converged value. Those single steps give the
  1.15× and 1.75× error ratios.

## 8. Unreconciled
Full list with evidence: `E15_analysis_findings_20261008.md`, "Unreconciled". Status on 2026-10-09:
1. Damping of accepted solve errors (partially reconciled). Weak heater arm a: per-step solve error 3–7 one-step errors vs a
   global excess of about one step's solve error. Same class on the strong heater: arm a at 20 h accepts every step at
   4.5e-4–6.0e-4 ‖G0‖ yet ends with E12's error (4.77e-9); the summed solve-error proxy is 72× the error (`f6_u21.out`).
   Needed: spectrum or field map of u − u_tight.
2. Item-2-off steps that fail the answer check at normal residuals: weak heater 90 h step 10 (ratio 0.26 at 3.2e-6‖G0‖);
   strong heater 450 h steps 3 (0.381 at 1.5e-6) and 6 (0.129 at 1.7e-6).
3. The tight answer is never certified. Every tight solve stalls ("unreachable_stall"); the repeat spread is 0 because the
   code is deterministic. Strong heater 450 h: the tight residual (1.4e-7–2.3e-7 ‖G0‖) is only ~10× below arm c's
   accepted residual and above arm c's step 5 (1.68e-7).
4. Split slope ≈ 1 on the weak heater: RESOLVED by E19 (κ frozen per SDIRK2 half step; per-stage κ gives 2.00). Strong
   heater τ 1e-10: slope 0.93–1.16 at 2–50 h (same signature; E23 pending) and 0.39 at 1–2 h (flattening, unexplained).
5. e_raw scales as Δt^1.9–3.1, not Δt⁵ (weak heater); e_raw depends strongly on the iterate (Taylor–Green; strong heater
   pass 0), contrary to SPEC B1's declared approximation.
6. SPEC B1's "e_est changes < 1 % between passes" fails (strong heater pass 0 → first true-G pass ×98–2680; Taylor–Green
   median 46–48 % between true-G passes).
7. Blast h_RK3: which limit binds is not recorded (not acoustic by the data).
8. Equal-error interpolation is multi-valued on the non-monotone τ 1e-6 curves (weak and strong heater); tables print one
   value. Only τ 1e-10 readouts are used here.
9. Table caption defect: every arm-c Run D block (weak heater 20 and 90 h, strong heater 450 h) prints the arm-a reuse
   items 1+2+3+5; arm c is 1+3+5.
10. The RK3 start interval is inside every new-scheme cost: 71 % at 300 h (weak heater), 89 % (arm a) and 76 % (arm c) at
    1000 h (strong heater). The split curves have no such start; large-M readouts are biased against the new scheme.
11. U-21, strong heater 10 h error 9.7× the 20 h error (4.63e-8 vs 4.77e-9; also E12 4.52e-8 vs 4.77e-9 and arm c 5.03e-8
    vs 5.67e-9). PARTIALLY RECONCILED by T6 below: the records support "the 10 h error is accumulated solve error"; the
    root cause of the large 10 h predictor distance is not determined.
12. Strong heater M_obs = 1000 is the top of the probe grid, not a measured limit (E16, same configuration: ok at 1250,
    failed at 1500 and 2000 h_RK3).
13. Every heater equal-error readout against the split is against the κ-frozen competitor (E19); the fair curve on E15's
    windows exists only as an estimate (weak heater, §2.3). E23 pending.
14. Taylor–Green τ 1e-10 split points: RESOLVED (fetched; §4.2).

### T6. U-21 investigation (strong heater 128³, per-step records; `analysis_code/f6_u21.py` → `f6_u21.out`)
Hypothesis H: at 10 h the global error is the coherent sum of the per-step solve errors left by the acceptance rule; at
20 h it is the scheme's truncation error. Per-step solve-error proxy s_j = (accepted ‖G‖/‖G0‖) × dist_uP, where dist_uP =
‖u_accepted − u^P‖ (scheme norm, the same norm as the error); this assumes the remaining error is the accepted residual
fraction of the predictor's error (linear response). S(T) = Σ s_j over every new-scheme step (plain sum = coherent bound).

| cell | steps | dist_uP (median) | accepted ‖G‖/‖G0‖ (median) | s_j (median) | S(T_end) | error at T_end | S / error |
|---|---|---|---|---|---|---|---|
| 10 h, E12 arm a (1e-6 every step) | 899 | 1.32e-4 | 3.6e-7 | 4.8e-11 | 4.01e-8 | 4.52e-8 | 0.89 |
| 10 h, arm c (1e-6 every step) | 899 | 1.32e-4 | 5.1e-7 | 6.8e-11 | 6.05e-8 | 5.03e-8 | 1.20 |
| 10 h, arm a (5 E1 steps at j = 2, 816, 853, 854, 882) | 899 | 1.32e-4 | 3.6e-7 | 4.8e-11 | 5.92e-7 | 4.63e-8 | 12.8 |
| 20 h, E12 arm a | 449 | 1.48e-6 | 2.6e-7 | 3.8e-13 | 2.01e-10 | 4.77e-9 | 0.04 |
| 20 h, arm c (E1 every step) | 449 | 1.48e-6 | 3.5e-6 | 5.2e-12 | 2.48e-9 | 5.67e-9 | 0.44 |
| 20 h, arm a (E1 every step) | 449 | 1.48e-6 | 5.2e-4 | 7.7e-10 | 3.44e-7 | 4.77e-9 | 72 |

- The key record: the predictor's distance to the answer is 89× LARGER at 10 h than at 20 h (1.32e-4 vs 1.48e-6), while
  it grows normally with Δt from 20 h up (5.4e-6 at 50 h, 1.35e-5 at 90 h, 1.6e-5 at 450 h). It is constant over the march
  (1.30e-4 at step 2, 1.35e-4 at the last step). At 10 h the predictor solve uses 2 B applications and 6 CG iterations per
  step; at 20–90 h 3 B applications and 20–39 CG iterations. G0/dist_uP ≈ 1.0 at 10 h vs 31 at 20 h. The weak heater 10 h
  predictor is normal (dist_uP 5.9e-7).
- Because the 1e-6 clause is RELATIVE to ‖G0‖, a predictor 89× further away leaves an absolute solve error about 89× larger
  at the same relative residual. With 899 steps that is ≈ 4.8e-11 per step, summing to 4.0e-8 (E12) and 6.0e-8 (arm c):
  0.89× and 1.20× the observed errors. S(j) tracks the error at every checkpoint (E12: 2.82e-10 vs 5.7e-10 at j = 18,
  1.58e-8 vs 1.77e-8 at j = 468, 2.97e-8 vs 2.85e-8 at j = 684). At 20 h the same proxy is 4 % (E12) of the error: the 20 h
  error is truncation.
- The plain sum matching the error means the per-step solve errors add with the same sign (coherent), which fits a
  predictor error that is the same every step.
- Arm a: the E1 step at j = 2 (accepted at 8e-4‖G0‖) jumps the error to 2.93e-8 at j = 5; it then decays to 2.95e-9 by
  j = 72 and the march continues on E12's slope. The proxy over-reads (12.8×; 72× at 20 h): artefact acceptances are
  damped, as in §8 item 1.
- Consistency: the expected 10 h truncation error, from the 20 h error at the observed local slope between 20 and 50 h
  (1.84 for arm c, 5.67e-9 → 3.05e-8; 2.02 for E12, 4.77e-9 → 3.03e-8), is about 1.2e-9–1.4e-9; the 10 h cells sit 32–42× above it,
  and S explains 0.89–1.20 of their error. Coheres.
- Verdict on H: SUPPORTED by the records (S/error = 0.89 and 1.20 in the two 1e-6-only cells, 0.04 at 20 h). NOT decided:
  why the predictor is poor at 10 h (2 B applications: plausibly the predictor's FGMRES reaching τ_P = 1e-3 after one
  iteration on a tiny initial energy-row residual, which this record does not show).
- Run that decides: strong heater 128³ at 10 h_RK3 (E12 arm a configuration), two arms, ONE change each: (i) the 1e-6
  clause tightened to 1e-8; (ii) τ_P tightened to 1e-6 (forcing a converged predictor). H predicts the error at T_end falls
  from 4.5e-8 to ≈ 1.2e-9–1.4e-9 in both, and dist_uP falls to ≈ 5e-7 in (ii). Laptop note only; nothing submitted.

## 9. Rulings needed
1. Reuse item 2 off when E1 is the stop (heaters) — §6. Now supported on both heaters (answer check 27 of 30 vs 0 of 30;
   errors 0.976–1.19× E12 vs 1.00–2.05×) and by E21 (hot bump).
2. E1 on Taylor–Green: keep, drop, or guard — a second change; would need its own run.
3. The answer-check reference: accept "unreachable_stall" tight answers, or require a certificate (e.g. two different tight
   solvers agree)? On the strong heater the tight answer is only ~10× tighter than arm c.
4. Equal-error readout convention on non-monotone curves (report all crossings, or only the τ 1e-10 curve).
5. Cost convention: include or exclude the RK3 start interval in the new-scheme totals for the equal-error readouts.
6. Split comparisons: treat every heater readout against the κ-frozen split as provisional until E23 delivers the fair
   curve (the §2.3 estimate already reverses the weak heater 20 h readout).
7. E1 acceptance bound (T5 proposal below).
8. Blast acceptance of residuals 1e-3–1e-2 ‖G0‖ (where E12's ruled rule failed): tied to item 7.

### T5. RULING PROPOSAL: E1 may accept only if ‖G_k‖ ≤ c‖G0‖ (no rule changed here; `analysis_code/f5_guard.py` → `f5_guard.out`)
Why: E1 accepted E16's hot-bump steps (item 2 on, arms i and iii) at true ‖G‖/‖G0‖ up to 3.38, with errors 1e-4 to 6e-3.
A residual guard would refuse such steps whatever ŝ says. Data: per cell, the maximum accepted ‖G‖/‖G0‖ and, for c = 1e-3
(the ruled floor bound), 1e-2 and 1, how many E1-accepted steps would have been refused. A refused step goes on iterating;
if it then stalls, the ruled floor rule decides it (accept only if floor ≤ 1e-3‖G0‖, else the step fails). Extra-pass
estimate: n = ⌈log(c/g)/log q⌉ with q = the step's own last true contraction, clipped to [1e-3, 0.9]; q ≥ 0.9 counted as
1 pass and flagged "stall". f per extra pass = the cell's median f per pass (an over-estimate). For item-2-on cells the
last contraction belongs to a linear-residual pass (0.8–1.0), so most refused steps there register as "stall"; read those
as "at least one more true-G pass", not as a prediction.

| case | Δt (h_RK3) | arm | run | steps | E1 steps | max ‖G‖/‖G0‖ (all / E1 steps) | c = 1e-3: refused, extra passes, extra f (% of march) | c = 1e-2 | c = 1 |
|---|---|---|---|---|---|---|---|---|---|
| weak heater 128³ | 10 | item 2 on (adopted) | A | 269 | 269 | 0.0226 / 0.0226 | 225, +235 (218 stall), +1410 f (42 %) | 63, +63 (stall), +378 f (11 %) | 0 |
| weak heater 128³ | 20 | item 2 on | A | 134 | 134 | 4.6e-3 | 119, +307 (57 stall), +1949 f (115 %) | 0 | 0 |
| weak heater 128³ | 50 | item 2 on | A | 53 | 53 | 8.5e-3 | 53, +112 (38 stall), +790 f (99 %) | 0 | 0 |
| weak heater 128³ | 90 | item 2 on | A | 29 | 29 | 7.9e-3 | 29, +33 (28 stall), +279 f (38 %) | 0 | 0 |
| weak heater 128³ | 100 | item 2 on | A | 26 | 26 | 9.3e-3 | 26, +26 (stall), +224 f (34 %) | 0 | 0 |
| weak heater 128³ | 300 | item 2 on | A | 8 | 8 | 0.0457 | 8, +54 (4 stall), +1043 f (282 %) | 7, +20 (4 stall), +386 f (104 %) | 0 |
| weak heater 128³ | 10/20/50/90/100/300 | item 2 off (arm c) | A | 269/134/53/29/26/8 | all | 7.7e-5 / 5.5e-5 / 2.0e-4 / 5.4e-4 / 1.3e-5 / 8.5e-5 | 0 | 0 | 0 |
| weak heater 128³ | 20 / 90 | item 2 on | D | 10 / 10 | 10 / 10 | 4.6e-3 / 6.9e-3 | 10, +23; 10, +14 (mostly stall) | 0 | 0 |
| weak heater 128³ | 20 / 90 | item 2 off | D | 10 / 10 | 10 / 10 | 2.1e-5 / 5.4e-4 | 0 | 0 | 0 |
| strong heater 128³ | 10 | item 2 on | A | 899 | 5 | 8.4e-4 | 0 | 0 | 0 |
| strong heater 128³ | 20 | item 2 on | A | 449 | 449 | 6.0e-4 | 0 | 0 | 0 |
| strong heater 128³ | 50 | item 2 on | A | 179 | 88 | 3.2e-3 | 30, +38 (29 stall), +228 f (6 %) | 0 | 0 |
| strong heater 128³ | 90 | item 2 on | A | 99 | 94 | 7.3e-3 | 12, +12 (stall), +81 f (2.5 %) | 0 | 0 |
| strong heater 128³ | 450 | item 2 on | A | 19 | 19 | 1.3e-3 | 16, +16 (stall), +155 f (27 %) | 0 | 0 |
| strong heater 128³ | 1000 | item 2 on | A | 8 | 8 | 3.8e-3 | 8, +8 (7 stall), +120 f (31 %) | 0 | 0 |
| strong heater 128³ | 10/20/50/90/450/1000 | item 2 off | A | 899/449/179/99/19/8 | 0/449/179/99/16/5 | 6.0e-7 / 1.2e-5 / 7.2e-5 / 2.4e-6 / 4.1e-5 / 1.0e-4 | 0 | 0 | 0 |
| strong heater 128³ | 450 | item 2 on / off | D | 10 / 10 | 10 / 9 | 1.24e-3 / 4.1e-5 | 3, +3 (stall) / 0 | 0 | 0 |
| shocked blast 128³ | 1 | chord every pass (adopted) | A | 199 | 199 | 1.05e-4 | 0 | 0 | 0 |
| shocked blast 128³ | 2 | adopted | A | 99 | 99 | 2.55e-3 | 2 (j = 91 at 1.19e-3, 98 at 2.55e-3), +3, +30 f (1.5 %) | 0 | 0 |
| shocked blast 128³ | 2 | adopted | D | 10 | 10 | 6.9e-4 | 0 | 0 | 0 |
| shocked blast 64³ | 1 | adopted | A | 119 | 119 | 5.67e-3 | 3 (j = 22, 44, 114), +20, +228 f (8.6 %) | 0 | 0 |
| shocked blast 64³ | 2 | adopted | A | 59 | 59 | 0.0106 | 14 (j = 2–6, 8, 9, 11, 12, 14, 19, 20, 23, 50), +20, +261 f (17 %) | 1 (j = 50 at 1.06e-2), +1, +13 f (0.8 %) | 0 |
| Taylor–Green 128³ | 2 / 5 / 10 | item 1, chord at u_n (adopted) | A | 199 / 79 / 39 | 56 / 16 / 7 | 3.0e-5 / 4.9e-5 (E1 2.3e-5) / 1.0e-5 (E1 4.3e-7) | 0 | 0 | 0 |
| hot conduction bump 64³ (E16 via E21) | 200 Δt_cond | item 2 on (arms i, iii) | E16 | 30 | 30 | 3.38 | refused (count per step not in E15's records) | refused | refused (steps at 3.38) |

Proposal (for ruling):
- **c = 1e-3 on the heaters and on Taylor–Green.** Item 2 off (the §6 proposal): it refuses nothing on either heater (max
  accepted 5.4e-4 weak, 1.0e-4 strong; every Run D item-2-off step at ≤ 5.4e-4), so its cost there is zero. It refuses
  every artefact class seen so far: the item-2-on acceptances (weak heater 225–269 steps per march; strong heater 8–30) and
  E16's hot-bump acceptances up to 3.38. It equals the ruled floor bound, so E1 and the fail-safe use one residual limit.
  Taylor–Green: max E1 acceptance 2.3e-5, nothing refused.
- **Blasts: c = 1e-2 provisionally, flagged.** c = 1e-3 would refuse 2 / 3 / 14 steps (128³ 2 h; 64³ 1 h; 64³ 2 h), the
  same steps where E12's ruled rule failed (U-23: the true residual stalls just above 1e-3‖G0‖). Refused, they fall to
  the floor rule, which fails them, so those three marches would fail again as in E12. c = 1e-2 refuses one step (64³ 2 h,
  j = 50, 1.06e-2; it would then fail by the floor rule, ending that march at j = 50 unless the floor bound is revisited).
  No blast step above 6.9e-4‖G0‖ has been answer-checked (Run D 128³ 2 h max 6.9e-4), so the blast acceptances between
  1e-3 and 1e-2 are unverified. A Run D cell on blast 64³ 2 h (steps 2–14) would decide between 1e-3 and 1e-2.
- c = 1 is too loose: it refuses nothing in E15 and only E16's steps at exactly the 3.38 level.

## 10. Verdict (FINAL, 2026-10-09; per case, from §2–§5; independent diagnostic named on every line)

| case | configuration | answer check (Run D) | error vs E12 (T_end or last common checkpoint) | cost vs E12 | vs split (κ-frozen; fair estimate where available) | verdict | independent diagnostic |
|---|---|---|---|---|---|---|---|
| weak heater 128³ | adopted: E1 + items 1+2+3+5 | 0 of 20 (0.17–7.15) | 1.09–2.05×; 9.1× arm c at 300 h | 0.41–0.48× f | handicapped: cheaper at 20 h only; est. fair: split 2.0–4.7× cheaper at every point | **do not adopt** | Run D (lockstep vs tight) and Run A (march vs h/4 reference) agree in sign; E21 (hot bump) shows the same artefact |
| weak heater 128³ | arm c: E1 + items 1+3+5 | 19 of 20 (8.9e-5–0.26) | 0.985–1.00× | 0.50–0.72× f, 0.42–0.56× wall | handicapped: 2.6× cheaper at 20 h; est. fair: split 2.7–4.0× cheaper at every point | **adopt vs E12** (pending ruling 1); **not shown better than the split** (estimate; E23) | Run D 19/20 and Run A = E12 at every checkpoint (0.9855–1.001) |
| strong heater 128³ | adopted | 0 of 10 (0.22; 2.9–3.9 at steps 2–10) | 1.00–1.02× at 10–20 h; 1.40–1.63× at 50–450 h; 2.67× arm c at 1000 h | 0.63–1.00× f, 0.54–0.82× wall | handicapped: more accurate than every split point at 10–90 h; split 1.4× / 9× cheaper at 450 / 1000 h | **do not adopt** | Run D 0/10 and Run A 1.4–1.6× agree in sign; E21 strong-heater cells (item-2-off counterpart of E16) pending rerun |
| strong heater 128³ | arm c | 8 of 10 (2.3e-3–0.381) | 0.976–1.19× (1.11× at 10 h, 1.19× at 20 h, explained §5.1) | 0.60–0.83× f, 0.49–0.67× wall | handicapped: 7.7–127× more accurate at equal f at 10–90 h; split 1.07× / 6× cheaper at 450 / 1000 h; no fair estimate (E23) | **adopt vs E12** (pending ruling 1), with the mild 10–20 h degradation recorded; split comparison open | Run D 8/10 and Run A ≈ E12 (checkpoint errors equal to 2–3 digits at 90 and 450 h) |
| shocked blast 128³ and 64³ | adopted: E1 + chord rebuilt every pass (item 1) | 10 of 10 at 2 h (128³; 2 steps not informative; no checked step above 6.9e-4‖G0‖) | 1.00× at every common checkpoint; completes the 3 marches E12 failed | 0.48–0.79× f (vs E12 arm b) | split τ 1e-10 5.7–6.6× cheaper in f (6.9–8.2× wall) at equal error; no first-order signature, handicap not expected to matter | **adopt vs E12**, conditional on ruling 7/8: completion rests on E1 accepting 1.2e-3–1.1e-2‖G0‖ residuals the ruled rule refuses; the split is cheaper | Run D 10/10 and Run A = E12 at every common checkpoint |
| Taylor–Green 128³ | adopted: E1 + item 1, chord at u_n | – (no cell) | 1.15× (2 h), 1.75× (5 h), 1.00× (10 h) | 0.993–1.00× f | split τ 1e-10 3.5× (5 h) and 4.6× (10 h) cheaper in f; 2 h below the curve | **do not adopt** — no saving, mild harm; keep the ruled 1e-6 stop on flow cases | per-checkpoint errors identical to E12 until the single early-accepted step (j = 112 at 2 h, j = 48 at 5 h) |

Consequences recorded:
1. No new study uses E1 with reuse item 2 on a heater (both heaters now fail the answer check with it).
2. The E1 stop on Taylor–Green is not used in new flow-case studies (the ruled 1e-6 stop is).
3. E16 runs as specified with the adopted configuration; its item-2-off counterpart is E21. E21 shows E16's item-2-on
   "ok" hot-bump cells were accepted at ‖G‖/‖G0‖ up to 3.38 (the T1 artefact); with item 2 off they fail at the first step.
   E16's hot-bump cells must not be cited as stability evidence. E21's strong-heater cells are being rerun (driver bug).
4. The strong heater decided the candidate: arm c (item 2 off) holds E12's answer on both heaters at 0.50–0.83× its f.
5. Fair-split handicap (E19): every heater equal-error / equal-cost readout against the split compares against a κ-frozen,
   first-order competitor. The E19-based estimate (weak heater) makes the split cheaper than every new-scheme point
   (2.0–4.7× in f). No claim that the new scheme beats the split on a heater stands until E23.
6. On every case where a fair-ish comparison exists (blasts, Taylor–Green, weak heater estimate), the split method at
   τ_CG 1e-10 is cheaper than the new scheme at equal error. The new scheme's case rests on its improvement over E12 and on
   the strong heater at small Δt, both pending E23 for the split side.

## Plots (T4: which figure supports which verdict line; checked against the text 2026-10-09)
Made by `code/e15_plots.py` on ORCD (final CPU job), in `report/plots/`. The canvases carry no legend or axis labels (lab
rule: explanations in captions). Key, from `<case>_curves.txt`: x = Δt/h_RK3 (`err_vs_dt`), f-count (`err_vs_fcount`) or
wall s (`err_vs_wall`); y = error at T_end (scheme norm); blue circles = split τ_CG 1e-6, orange squares = split τ_CG 1e-10,
red triangles = E15 adopted configuration, purple diamonds = arm c (item 2 off), green = E12 points (Taylor–Green only),
black star = RK3 at h_RK3. Field rows: `<case>_rows.txt`.

| figure | supports | checked against the text |
|---|---|---|
| `Q1a_128_err_vs_fcount.png`, `_err_vs_wall.png` | §10 weak heater "vs split" (handicapped readouts §2.3) | agrees: arm a and arm c cross the orange curve near 20–50 h; RK3 alone at 8100 f, 1.7e-10 |
| `Q1a_128_diff.png`, `_fields.png` | §2.1 (arm a vs E12 field error) | rows: reference, RK3, E15 adopted and E12 per M (no E12 10 h: E12 failed), 300 h, split own max |
| `H1_128_err_vs_dt.png` | §5.3 slope ≈ 1 of the orange curve; τ 1e-6 non-monotone; T6 (10 h above 20 h for both arms) | agrees with every tabulated point |
| `H1_128_err_vs_fcount.png`, `_err_vs_wall.png` | §5.4 (new scheme below the split curve at 10–90 h; split cheaper at 450/1000 h) | agrees |
| `H1_128_diff.png`, `_fields.png` | §5.1 field error | only the split own-max row (2.3e-3) is visible at the shared colour limit |
| `B2_128_*`, `B2_64_*` (`err_vs_fcount`, `err_vs_wall`, `fields`) | §3 / §10 blast line "split 5.7–6.6× cheaper" | agrees (128³ checked: red points 2090–3960 f, right of the orange curve at equal error; RK3 star at 600 f, 7.5e-7) |
| `TGVr_128_err_vs_dt.png` | §4.2 slopes 1.55–1.92; §4.1 E15 vs E12 (red vs green); RK3 1.8e-10 | agrees |
| `TGVr_128_err_vs_fcount.png`, `_err_vs_wall.png` | §4.3 readouts (split 3.5–4.6× cheaper at 5 and 10 h) | consistent with the table (not re-read point by point) |

Gaps (would need a plotting change; not done here):
1. Arm c is not in any `fields`/`diff` figure (rows use the adopted arm only); §6 and §10 need arm a vs arm c vs E12 maps.
2. `diff` uses one symmetric limit per column across all rows; the split own-max and RK3 rows set it, so E15-vs-E12
   differences (1e-9–1e-6) are invisible. Needs a per-row limit or a separate E15 − E12 panel.
3. The `err_vs_fcount`/`err_vs_wall` new-scheme lines join points in M order; f is not monotone in M (RK3 start interval),
   so the lines zig-zag. Markers only would read correctly.
4. No E12 heater points on the heater cost figures (E12 points appear only on Taylor–Green).
5. No estimated fair split curve (§2.3) and no E19 points; the figures show only the κ-frozen competitor. E23 will add the
   measured curve.
6. No map of u − u_tight from Run D (§8 items 1–2), no per-step plot of accepted ‖G‖/‖G0‖ (arm a vs c), no error-vs-time
   plot per march (T6's S(j) vs error would be the natural figure for U-21).

## Lessons check (~/.claude/lessons.yaml), additions of 2026-10-09
- L003 consistency before verdict: every §10 line names an independent diagnostic; T6's hypothesis is checked against
  the checkpoint errors (S(j) vs error) and against the 20 h control cell before it is called supported.
- L016 reporting integrity: the κ-frozen handicap is stated next to every heater readout; the E19-based fair curve is
  labelled an estimate with its method and bias direction.
- L014 comments are claims: the arm-c Run D caption defect recurs in the strong-heater block (§8 item 9). SPEC B1's
  "< 1 % between passes" remains false on the strong heater (§8 item 6).
- L010 neutral keys: "judgeable: yes" with tight spread 0 is still a determinism check, not a certificate (§8 item 3).
- L001 population: complied (every step of every named cell; no filtering; scheme norm over every cell, no mask).
