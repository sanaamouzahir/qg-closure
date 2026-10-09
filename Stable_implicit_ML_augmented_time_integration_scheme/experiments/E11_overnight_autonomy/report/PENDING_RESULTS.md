# Pending ORCD results — fetched 2026-10-07 13:03 EDT

Fetched by a background agent: one status call, one tar copy, sacct/squeue only, nothing submitted, cancelled, held or deleted.
The held full rerun (`e10r2_chain`) was **not** submitted.

Local copies of the files:
- E10: `experiments/E10_step_reuse/results/orcd/levers/` (new L3s and L3T2 files, steps/, markers/), `results/orcd/rerun_best2/`, `results/orcd/logs/`
- E9: `experiments/E9_sound_in_L/results/partH_fetched/` (H2 files, steps/, logs/, DONE)
- E11 S2b: `experiments/E11_overnight_autonomy/results/trackS2b/` (entries/, logs/, ALL_DONE)
- E11 D-6c: `experiments/E11_overnight_autonomy/results/trackD/d6c_25166991_partial/` (job still running)
- E8: `experiments/E8_implicit_slope_first_march/results_local/decide2_25167230_partial/` (job still running)

No file name collided. Nothing was overwritten.

**Conventions.**
- "Wall t_f" means measured wall time per step ÷ the measured f-evaluation time t_f.
- "Counted t_f" means n_f + 0.055 n_L + 0.012 n_Lk. In the Track D and E8 records, n_L also includes the exact-L applications inside the 6c preconditioner. I checked this against the stored `cost_tf_counted` on every step.
- RK3 cost is 3M t_f per step.
- Stop clauses: "1e-6" means ‖G‖ ≤ 1e-6 ‖G0‖; "10·floor" means the floor clause; "pass cap" means the outer cap. Track S2b used the 1e-9 clause instead.
- The answer check is ‖u_variant − u_baseline‖ ≤ 0.1 × the baseline one-step error, reported as the "answer ratio".

## Job states (sacct at 13:03 EDT)

| job | what | state | elapsed |
|---|---|---|---|
| 25166674 | E10 lever 3a (frozen WENO weights in the chord products) | COMPLETED | 10 min 08 s |
| 25166676 | E10 lever 3T (product linearity, Taylor–Green stall) | COMPLETED | 30 min 13 s |
| 25166673 | E10 step-C confirmation | COMPLETED, verdict **pass** (CONFIRM_PASSED written) | 5 min 04 s |
| 25166741 | E9 Part H rerun (frozen-weight G, v2 wrapper) | COMPLETED | 26 min 01 s |
| 25167225 | E11 Track S2b | COMPLETED (job exit 0). The Taylor–Green groups are OK. **The weak-heater group failed** (see below). | 25 min 19 s |
| 25166991 | E11 Track D-6c | **RUNNING** (4 of 8 cells started). Successor 25170785 is pending. | 54 min 32 s at fetch |
| 25167230 | E8 deciding runs v2 | **RUNNING** (cell 1 of 10, step 50 of 200). Successor 25173319 is pending. | 27 min 13 s at fetch |

---

## 1. E10 lever 3a: frozen WENO weights inside the chord-matrix products (job 25166674)

**What ran.** Three cells, 10 lockstep steps each. Production (finite-difference products) marches. The frozen-weight arm starts every step from the same history. Production per-case reuse, CG to 1e-3, τ_in 1e-3.
- Weak heater 128³ at 20× h_RK3 (h_RK3 = 2.31e-5, Δt = 4.62e-4), reuse items 1+2+3+5.
- Taylor–Green 64³ at 2× h_RK3 (h_RK3 = 4.08e-4, Δt = 8.16e-4), reuse item 1.
- Blast 64³ at 1× h_RK3 (Δt = h_RK3 = 4.33e-3), reuse item 1.

The float32 product was not built: it is disabled with a guard. The frozen product ran in a separate residual object, and the job wrote no pollution symptoms.

| cell | arm | passes / step | n_f / step | wall t_f / step | capped | max answer ratio | answer check |
|---|---|---|---|---|---|---|---|
| weak heater 128³, 20× | production | 4.6 | 25.1 | 60.6 | 0 | reference | – |
| weak heater 128³, 20× | frozen weights | 4.7 | 7.1 | 86.8 (+43%) | 0 | 5.7e-4 | pass |
| Taylor–Green 64³, 2× | production | 3.0 | 34.0 | 75.2 | 0 | reference | – |
| Taylor–Green 64³, 2× | frozen weights | 4.2 | 10.4 | 150.0 (+99%) | 0 | **0.29** | **FAIL** (9 of 10 steps above 0.1; only step 2 passes at 0.058) |
| blast 64³, 1× | production | 4.6 | 38.0 | 78.1 | 0 | reference | – |
| blast 64³, 1× | frozen weights | 6.1 | 14.2 | 120.0 (+54%) | 0 | 2.7e-5 | pass |

**Cost.** WALL only. The counted model has no term for the frozen JVP. A frozen JVP costs 2.0–2.3 t_f, against 2.4–2.8 t_f for the stable JVP.

**Convergence.** No capped or stalled steps in any arm. The final ‖G‖/‖G0‖ values are in Appendix A1.

**Product check at step 1.**
- The frozen product is exactly linear: 3e-16.
- It differs from the FD64 product by up to 0.36 on the heater, 0.06 on Taylor–Green and 0.47 on the blast. This is the same order as FD64 against the stable JVP (0.51 / 1e-4 / 0.56).

**Reading.**
- The frozen weights cut f evaluations by about 3×, but the frozen JVP is dearer than the two f evaluations it replaces. More passes are also needed, so every cell is 43–99% slower on wall time.
- The Taylor–Green fail is small in absolute terms: 0.29 × 2.3e-10 ≈ 7e-11. That is at solver-tolerance level against a very small one-step error.
- **Lever 3a gives no cost gain.**

## 2. E10 lever 3T: FD-product linearity and the Taylor–Green 128³ stall at 20× h_RK3 (job 25166676)

**What ran.** Taylor–Green 128³ (κ₀) at 20× h_RK3 (h_RK3 = 1.02e-4, Δt = 2.04e-3), 10 lockstep steps from the deciding-run start. Production arm (FD products) against the frozen-weight-product arm. This is the plain production preconditioner, **not** 6c.

The blast 64³ at 5× cell recorded "not_run: condition": its pre-registered trigger did not fire.

**Linearity of the products** (5 random pairs):
- FD Jacobian product, additivity error up to 9.5e-4 (chord matrix 1.2e-4);
- frozen-weight product, 1.7e-15.

| arm | stop clauses (1e-6 / 10·floor / cap) | passes mean | inner its mean | inner-cap hits (all steps) | median final ‖G‖/‖G0‖ | wall t_f / step | n_f / step | n_jvp / step |
|---|---|---|---|---|---|---|---|---|
| production | 1 / 9 / 0 | 5.1 | 68.6 | 23 | 1.7e-5 | 1338 | 784 | 0 |
| frozen weights | 7 / 3 / 0 | 6.1 | 50.9 | 9 | 8.5e-7 | 2125 (+59%) | 14 | 686 |

**Answer check.**
- No step had both arms meet the 1e-6 clause. Answer ratios are 0.92–182, inflated wherever production stopped unconverged at the floor.
- Frozen-arm one-step errors are 1.6e-8 to 4.7e-8 at every step. Production errors are 2.5e-8 to 5.4e-6.
- Same-start check: production step 1 is identical to Part H and lever 6 (inner its [16, 55, 63, 100, 100], ‖G‖/‖G0‖ 1.41e-5, error 2.2534e-7).

**Reading.**
- Making the products exactly linear moves Taylor–Green from 1 of 10 to 7 of 10 steps converged by the 1e-6 clause, and cuts inner-cap hits 23 → 9.
- So FD-product non-linearity (WENO switching) is a real part of the stall, but not all of it: 3 floor stops and 9 cap hits remain.
- It costs 59% more wall time per step in this form.
- The 6c lever (κ′ term) reached 4 of 5 steps on the same start (earlier job 25119647).
- **The two levers have not been combined.**

## 3. E10 step-C confirmation (job 25166673)

**What ran.** The chosen combination against the production baseline, 10 lockstep steps per cell:
- per-case reuse;
- 6c preconditioner;
- τ_in 3e-2 on the heater, 3e-3 on Taylor–Green;
- no product change.

| cell | production: passes / n_f / wall t_f | combination: passes / n_f / wall t_f | wall change | stops (both arms) | capped | max answer ratio | verdict |
|---|---|---|---|---|---|---|---|
| weak heater 128³ at 20× h_RK3 | 3.0 / 43.8 / 72.9 | 6.1 / 14.3 / 36.7 | **−50%** | all 1e-6 | 0 | 5.2e-4 | pass |
| Taylor–Green 64³ at 2× h_RK3 | 3.0 / 40.0 / 85.7 | 3.0 / 23.4 / 74.7 | **−13%** | all 1e-6 | 0 | 2.0e-2 | pass |

**Cost.** WALL; the counted cost is not recorded for this job.

**Overall.** Confirmation verdict: **pass**. The full rerun (`e10r2_chain`) is still held for review, as ordered.

On Taylor–Green, the answer ratio rises from 0.001–0.003 (steps 1–7) to 0.019–0.020 (steps 8–10). This is still 5× under the limit.

## 4. E9 Part H rerun: frozen-weight residual G (job 25166741)

**What ran.** Lockstep, 6c not used (production preconditioner):
- Taylor–Green 128³ at 20× h_RK3, 10 steps;
- blast 64³ at 5× h_RK3, 5 steps.

The production G marches. The frozen-weight G (WENO weights frozen at u_n) starts every step from the same history.

**Self-check passed.**
- The captured f equals production f exactly (0).
- The frozen-weight f at the capture point matches to 1.5e-13 (Taylor–Green) and 3e-16 (blast).
- 6 weight arrays.
- The JIT cache is stable.

Frozen-weight f is linear to 2.8e-6 on Taylor–Green; the stock JVP is linear to 2.6e-16.

| cell | arm | stops (1e-6 / 10·floor / cap) | passes mean | inner its mean | inner caps | median ‖G‖/‖G0‖ | wall t_f / step | median one-step error |
|---|---|---|---|---|---|---|---|---|
| Taylor–Green 128³, 20× | production G | 1 / 9 / 0 | 5.1 | 76.8 | 30 | 4.2e-5 | 1495 | 8.3e-7 |
| Taylor–Green 128³, 20× | frozen-weight G | **10 / 0 / 0** | 3.0 | 19.2 | 0 | 2.6e-8 | 388 (−74%) | 2.4e-7 |
| blast 64³, 5× | production G | 0 / 2 / 3 | 8.8 | 7.3 | 0 | 3.8e-2 | 319 | 4.8e-4 |
| blast 64³, 5× | frozen-weight G | **5 / 0 / 0** | 7.0 | 7.9 | 0 | 3.0e-7 | 327 | 1.6e-3 |

**Answer check: FAIL in both cells.**
- On Taylor–Green, the ratio ‖u_Gwn − u_prod‖ / error is 0.99–18.3. At step 2, where production met 1e-6, the ratio is 0.99.
- On the blast, it is 0.99–1.17.
- The frozen-weight G is a different equation, so its root differs from the true root by about one one-step error.
- On the blast, the frozen-weight answer is 3× worse than production (1.6e-3 against 4.8e-4), even though production is unconverged.
- At step 2 on Taylor–Green, production met 1e-6 with error 2.4e-8. The frozen-weight error is 2.0e-7 (8× worse).

**Weight-lag estimate** (step 1, against a tight production solve). The tight production solve hit the 20-pass cap at 1.35e-5 on Taylor–Green and 6.9e-3 on the blast, so the estimate is flagged invalid. The ratios were 1.37 and 1.06.

**Reading.**
- Freezing the weights removes the Newton stall entirely: Taylor–Green converges in 3 passes with 0 caps at −74% wall.
- This confirms that WENO weight switching is what blocks Newton convergence.
- But the frozen-weight root is O(one-step error) away from the true answer, so it **cannot replace G as-is**.
- At most it could serve as a predictor or inner solve, followed by true-G correction.

## 5. E11 Track S2b: is WENO weight switching what makes f non-smooth in time? (job 25167225)

**What ran.** Taylor–Green 128³, κ₀/100 (h_RK3 = 1.02e-4; max|ΔtL| = 0.093 at M = 8, so non-stiff). Two one-change arms, each with its own fresh compensated RK3 reference (h/16, h/8, h/4, h/2):
- **L:** linear weights (d = 1/10, 6/10, 3/10), limiters on, stock JVP.
- **Z6:** WENO-Z with ε = 1e-6 instead of JAX-Fluids' 1e-30. The value was read back live; stable tangent installed.

Each arm ran the following, with the new scheme solved to 1e-9·G0 with a 50-pass cap:
- RK3;
- the new scheme with exact slope, as global marches to t0 + 64 h_RK3 at M = 1, 2, 4, 8 (64 / 32 / 16 / 8 steps);
- one-step errors from t0 + 8 h.

**Limiters.** The positivity limiters were inactive everywhere: 0 limited faces and flux-limiter sum 0, in every reference sub-step (1024 + 512 + 256 + 128 per arm), every scheme f call and every RK3 stage. The baseline WENO-Z f also showed 0 along the Track S reference states. **So the limiters are excluded as a cause on Taylor–Green.**

**Reference quality.**
- Linear weights: the observed reference order is 2.92–3.00 at every kept time. Richardson's own error is 3e-15 to 7e-15 assuming p = 3, and 2e-17 to 7e-17 with the observed p.
- ε = 1e-6: the observed order is noisier, 2.16–3.54. Richardson's error is 2e-14 to 4e-14 (p = 3), or 1e-15 to 3e-15 (observed p).
- Both are at least 100× below every scheme error except the linear-weight one-step error at M = 1 (5.2e-15). That one is within about 1.5× of the p = 3 reference estimate, so **the M = 1 linear-weight one-step point and its slope (2.57) are unreliable.**

**Linear weights:**

| | M = 1 | M = 2 | M = 4 | M = 8 | slopes |
|---|---|---|---|---|---|
| RK3 global error at t0+64h | 4.84e-12 | 3.89e-11 | 3.14e-10 | 2.56e-9 | **3.01 / 3.01 / 3.03** |
| new scheme global error | 3.75e-13 | 1.11e-12 | 5.05e-12 | 6.12e-11 | 1.57 / 2.18 / 3.60 |
| new ÷ RK3 (global) | 0.08 | 0.03 | 0.02 | 0.02 | |
| RK3 one-step error | 1.19e-13 | 1.90e-12 | 3.03e-11 | 4.80e-10 | 4.00 / 3.99 / 3.99 |
| new scheme one-step error | 5.2e-15 (unreliable) | 3.08e-14 | 4.59e-13 | 1.40e-11 | (2.57) / 3.90 / 4.94 |

**WENO-Z with ε = 1e-6:**

| | M = 1 | M = 2 | M = 4 | M = 8 | slopes |
|---|---|---|---|---|---|
| RK3 global error at t0+64h | 4.39e-12 | 3.53e-11 | 2.85e-10 | 2.33e-9 | **3.01 / 3.01 / 3.03** |
| new scheme global error | 1.25e-12 | 4.58e-12 | 1.90e-11 | 9.10e-11 | 1.87 / 2.06 / 2.26 |
| new ÷ RK3 (global) | 0.29 | 0.13 | 0.07 | 0.04 | |
| RK3 one-step error | 1.43e-13 | 2.57e-12 | 2.77e-11 | 4.37e-10 | 4.17 / 3.43 / 3.98 |
| new scheme one-step error | 9.28e-13 | 2.92e-12 | 1.10e-11 | 7.67e-11 | 1.65 / 1.91 / 2.81 |

For comparison, the Track S baseline (JAX-Fluids ε = 1e-30) had:
- RK3 global slopes 1.16 / 1.59 / 2.28;
- new-scheme global slopes 2.06 / 1.36 / 1.40;
- RK3 M = 1 global error 9.8e-11.

**Solver.** Every global step of both arms stopped on the 1e-9 clause. Nothing was capped, stalled or non-finite.

| march | passes / step | n_f / step | n_jvp / step | FGMRES its / step | wall t_f / step (new scheme) | RK3 t_f / step (3M) |
|---|---|---|---|---|---|---|
| M = 1 | 2.0 | 15 | 3 | 4 | 35–36 | 3 |
| M = 2 | 3.0 | 22 | 4 | 6 | 50–51 | 6 |
| M = 4 | 3.0 | 24–25 | 4 | 7 | 55–56 | 12 |
| M = 8 | 3.0 | 28 | 4 | 9 | 62–63 | 24 |

- Max final ‖G‖/‖G0‖ is 1.7e-10 (linear) and 2.4e-10 (ε = 1e-6).
- Cost is WALL only: n_L and n_Lk were not recorded, so no counted cost is given.
- The one-step solve at M = 1 includes JIT compile time (1130 and 1012 t_f) and must not be read as a cost.

**Reading.**
- **Prediction "RK3 goes to about 3": confirmed in both arms** (3.01–3.03; one-step 4.0).
- WENO weight switching at ε = 1e-30 is what degraded RK3's order on smooth Taylor–Green.
- **Prediction "new scheme about 4": partly.**
  - Linear weights: one-step slopes 3.90 then 4.94, global slopes rising 1.57 → 2.18 → 3.60, and the new scheme beats RK3 at equal Δt by 12–50× on global error.
  - ε = 1e-6: the new scheme is still only about order 2 (1.9–2.3 global), although it beats RK3 by 3–25× globally. The ε = 1e-6 fix restores RK3 but not the new scheme. Residual weight switching at ε = 1e-6 is therefore still felt by the stiffer-coupled new-scheme slope.
- Per step, the new scheme costs 2.6–12× more WALL than RK3 at these small M. No cost-per-accuracy crossover was evaluated.

**Weak-heater group (linear weights, limiters off): FAILED, all 8 entries `error:context:AssertionError`.** Log tail:
```
== E8 Q1a_128 kappa/100 on NVIDIA L40S (job 25167225)
  File ".../e11s2b_gpu.py", line 162, in ctx_arm
    cx = WK.Ctx("TGVr" if arm in ("L", "Z6") else "Q1a", 128, "kappa/100")
  File ".../E8_implicit_slope_first_march/code/e8_worker.py", line 175, in __init__
    assert r_tf["status"] == "ok", r_tf
AssertionError: {'status': 'nonfinite', ... 'mean_ms': 20.01, ... 'finite': False}
```

Diagnosis:
- The context's t_f timing evaluates f once at the stored weak-heater 128³ state, and that f is **non-finite**. It is not a crash or a code-path error: f timed normally at 20 ms per call.
- Track S evaluated the same state with linear weights and limiters **on** without problems. The only change in this group is limiters **off**, so the most likely cause is the following. Unlimited linear-weight reconstruction at the heater's sharp front produces a negative face density or pressure, and the Riemann solver's sound speed becomes NaN.
- This is a physics/numerics outcome of the requested configuration, not a wiring bug. It was not confirmed cell by cell: no field dump exists.
- The group is lower priority. **Not fixed, not resubmitted.**

## 6. E11 Track D-6c: heaters at large M with the 6c preconditioner (job 25166991, RUNNING)

**Wiring check: 6c was used.**
- Every step records `prec = l6c` and non-zero exact-L applications inside the preconditioner (40–45 per step at 60×).
- Inner iterations per pass on the weak heater at 60× are 2–4, median 3. The production preconditioner in the earlier Track D run needed up to 42 on the same cell.
- On the same start state, the 6c answers match the earlier production run: step errors agree to 2e-6 to 2e-5 relative at all 10 steps (4.76017e-7 against 4.76018e-7 at step 1). This is consistent with a pass but is not a direct ‖Δu‖ check.
- The smoke run (weak heater 60×, 2 steps) passed.

Weak heater 128³ (h_RK3 = 2.31e-5):

| M (× h_RK3) | Δt | steps done / planned | steps meeting 1e-6 | 10·floor | pass cap | capped (any) | final ‖G‖/‖G0‖ range | inner its per pass, median / max | step-1 error | last error | counted t_f / step | wall t_f / step | RK3 3M | counted ÷ RK3 | wall ÷ RK3 | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 60 (control) | 1.39e-3 | 10 / 10 | **10 (100%)** | 0 | 0 | 0 | 2.6e-7 to 4.0e-7 | 3 / 4 | 4.76e-7 | 1.33e-6 | 53.4 | 59.2 | 180 | **0.30** | 0.33 | ok |
| 100 | 2.31e-3 | 30 / 30 | **29 (97%)** | 1 | 0 | 0 | 3.0e-8 to 2.3e-6 | 4 / 8 | 1.92e-6 | 5.45e-6 | 87.3 | 96.4 | 300 | **0.29** | 0.32 | ok |
| 200 | 4.62e-3 | 30 / 30 | 19 (63%) | 10 | 1 | 3 | 3.7e-7 to 2.4e-5 | 7 / 100 | 6.94e-6 | 1.90e-5 | 259.2 | 287.4 | 600 | 0.43 | 0.48 | not converged |
| 400 | 9.24e-3 | 3 / 15 (running) | 0 (0%) | 2 | 1 | 3 | 2.2e-6 to 6.6e-5 | 100 / 100 | 4.28e-5 | 6.02e-5 | 2457 | 2744 | 1200 | 2.05 | 2.29 | running |

- The RK3 reference's own error at step 1 is 4e-11 to 1e-10: at least 10⁴ below every step error.
- Minimum density stays at 0.049–0.064. Minimum p and T sit at their floors (6e-4 and 1e-3), as in Track D.

**Against the earlier Track D, production preconditioner, same cells:**
- **60×:** cost 53 counted (59 wall) per step, against 192–292 counted over steps 1–10 and 272 wall (30-step mean) before. That is about −78%. Every step meets the 1e-6 clause in both runs.
- **100×:** was 30 of 30 capped, with error 8.5e-5 at step 1 and wall cost 3.84× RK3. Now 29 of 30 meet the 1e-6 clause at 0.29 RK3 counted.
- **200×:** was 30 of 30 capped with error 2.2e-4. Now 63% meet the 1e-6 clause, error 6.9e-6, cost 0.43 RK3 counted. It fails a 90% rule.
- **400×:** the inner solve is back at the 100 cap on every late pass, and the cost is 2× RK3.

**Largest M with every step converged, so far: 100.** At 100× the new scheme is 3.4× cheaper than RK3 per unit simulated time (counted).

Not yet run: strong heater 128³ at 200×, 500× and 1000× h_RK3 (h_RK3 = 2.80e-6). The chain runs the weak heater first, then the strong heater. This set has no hot-bump cells. Successor 25170785 is queued (afterany).

## 7. E8 deciding runs v2 (job 25167230, RUNNING)

**Progress.** Cell 1 of 10: the new scheme on Taylor–Green 128³ at 20× h_RK3 with 6c, 200 steps planned. Step 50 was done at the 13:03 fetch, at about 30 s per step, so this cell needs about 1.3 h more. No entries are recorded yet, so `e8_compare.py decide2` cannot run. Successor 25173319 is queued.

**First 50 steps (partial, not a verdict):**
- Stops: 37 of 50 steps (74%) met the 1e-6 clause, 13 stopped on 10·floor (steps 1, 3, 6, 15, 19, 25, 28, 33, 40, 45, 47, 49, 50), and 0 hit the pass cap.
- Inner solves: 6 steps had an inner-cap hit (7 hits in total). Inner iterations per pass have median 10 and max 100. This matches the lever-6 6c figure (about 10), so **6c is active**.
- Final ‖G‖/‖G0‖ is 7.9e-8 to 3.4e-5. Passes average 7.5.
- One-step error is 3.3e-8 to 1.55e-7. The RK3 reference's own error is 2.8e-10.
- Cost: 436 counted (537 wall) per step against RK3 at 60. That is **7.3× RK3 counted** (8.9× wall).
- Same start: step-1 ‖G0‖ is 0.18776, identical to Part H and lever 3T. Step-1 cost is 472 t_f wall over 7 passes, consistent with lever 6's 6c figures (7.4 passes, 438 t_f).

**Reading so far.** At 74%, the 90% rule would currently **fail** for this cell, and its 10·floor stops are spread through the march. The rule is evaluated only on the complete 200 steps.

---

## Unreconciled numbers

1. **The production arm is not reproducible between jobs after step 1.** Lever 3T and Part H both march the same production scheme from the same start. Step 1 is identical in both. From step 2 they differ:
   - inner iterations [16, 48, 69, 83, 100] against [16, 48, 69, 89, 100];
   - error 2.55e-8 against 2.43e-8;
   - at step 3, 4 passes against 8, and the trajectories separate after that.

   E10 has already noted run-to-run scatter in the production FGMRES counts, so the GPU solve appears non-deterministic. This scatter is the same size as several of the reported differences between arms. Not resolved here.
2. **Lever 3T step 2: answers differ though both arms are near-converged.** Production stopped by the 1e-6 clause (5.5e-7) and the frozen-product arm by the floor (2.0e-6), yet the answers differ by 1.21× the one-step error. The frozen products change only the Jacobian, not G, so converged answers should agree to well under 0.1×. A frozen-arm residual of 2e-6·‖G0‖ may account for it, but this has not been shown.
3. **Lever 3a, Taylor–Green 64³ at 2×: answer check fails although production converged.** The products change only the Jacobian, yet the answer ratio is 0.17–0.29. The absolute gap is 7e-11 against a one-step error of 2.3e-10, which points to solver tolerance rather than a different root. Not verified.
4. **Track S2b, linear weights: new-scheme global and one-step slopes disagree at small M.** The global slope M = 1→2 is 1.57, against one-step 3.90 for M = 2→4. Part of this is the unreliable M = 1 one-step point (near the reference error). The global M = 1 error (3.7e-13, 63 steps) has not been decomposed into start-up error and per-step error.

No other contradictions were found:
- lever 3T step 1 = Part H step 1 = lever 6 step 1;
- the D-6c 60× control matches earlier Track D to 2e-5;
- counted cost recomputes exactly from n_f, n_L, n_Lk and the preconditioner exact-L count on every Track D and E8 step;
- the S2b RK3 global and one-step slopes are 3 and 4, as theory requires.

## Not done (by rule)
- No JAX reductions on the login node.
- The E8 decide2 comparison was not run: there are no finished entries yet.
- E10 `levers_md.py` / `E10_report.md` were not regenerated: that is the E10 owner's step.
- Track S2b's weak-heater group was not fixed or resubmitted.
- The held E10 full rerun was not submitted.

---

# Appendix: full per-step tables
### A1. Lever 3a per-step tables (job 25166674)

**weak heater 128³ at 20× h_RK3** (dt = 0.0004619, h_RK3 = 2.31e-05; reuse items 1+2+3+5; reference one-step error 2.15e-08; t_f = 44.3 ms)

| step | arm | passes | new vectors | n_f | frozen products | n_L | CG its | wall t_f/step | ‖G‖/‖G0‖ final | capped | stalled | one-step err | answer ratio | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | production | 4 | 17 | 25 | 0 | 136 | 717 | 58.3 | 5.41e-07 | False | False | 2.155e-08 | – | ref |
| 1 | frozen WENO weights | 5 | 21 | 8 | 21 | 160 | 881 | 100.6 | 4.99e-07 | False | False | 2.155e-08 | 5.98e-05 | True |
| 2 | production | 5 | 18 | 25 | 0 | 142 | 754 | 60.5 | 1.32e-07 | False | False | 4.836e-08 | – | ref |
| 2 | frozen WENO weights | 5 | 19 | 7 | 19 | 148 | 790 | 88.1 | 1.89e-07 | False | False | 4.836e-08 | 0.00029 | True |
| 3 | production | 4 | 16 | 23 | 0 | 130 | 662 | 54.3 | 9.31e-08 | False | False | 6.055e-08 | – | ref |
| 3 | frozen WENO weights | 4 | 16 | 7 | 16 | 130 | 657 | 75.3 | 1.37e-07 | False | False | 6.055e-08 | 0.000196 | True |
| 4 | production | 5 | 20 | 27 | 0 | 154 | 841 | 67.1 | 1.68e-07 | False | False | 7.675e-08 | – | ref |
| 4 | frozen WENO weights | 4 | 16 | 7 | 16 | 130 | 666 | 75.6 | 2.03e-07 | False | False | 7.675e-08 | 0.000274 | True |
| 5 | production | 4 | 16 | 23 | 0 | 130 | 651 | 54.1 | 8.31e-08 | False | False | 7.77e-08 | – | ref |
| 5 | frozen WENO weights | 4 | 16 | 7 | 16 | 130 | 642 | 74.3 | 1.29e-07 | False | False | 7.77e-08 | 0.000204 | True |
| 6 | production | 4 | 16 | 23 | 0 | 130 | 657 | 53.8 | 1.89e-07 | False | False | 8.178e-08 | – | ref |
| 6 | frozen WENO weights | 5 | 19 | 7 | 19 | 148 | 802 | 89.2 | 1.59e-07 | False | False | 8.178e-08 | 0.000314 | True |
| 7 | production | 5 | 19 | 26 | 0 | 148 | 790 | 63.7 | 1.05e-07 | False | False | 8.597e-08 | – | ref |
| 7 | frozen WENO weights | 5 | 19 | 7 | 19 | 148 | 792 | 89.1 | 1.72e-07 | False | False | 8.597e-08 | 0.000204 | True |
| 8 | production | 5 | 19 | 26 | 0 | 148 | 798 | 63.6 | 3.49e-07 | False | False | 9.111e-08 | – | ref |
| 8 | frozen WENO weights | 5 | 20 | 7 | 20 | 154 | 826 | 93.8 | 1.88e-07 | False | False | 9.111e-08 | 0.000574 | True |
| 9 | production | 5 | 20 | 27 | 0 | 154 | 828 | 66.8 | 1.79e-07 | False | False | 9.428e-08 | – | ref |
| 9 | frozen WENO weights | 5 | 19 | 7 | 19 | 148 | 793 | 89.4 | 3.21e-07 | False | False | 9.428e-08 | 0.000369 | True |
| 10 | production | 5 | 19 | 26 | 0 | 148 | 795 | 63.8 | 2.56e-07 | False | False | 9.87e-08 | – | ref |
| 10 | frozen WENO weights | 5 | 20 | 7 | 20 | 154 | 829 | 92.6 | 2.47e-07 | False | False | 9.87e-08 | 0.000378 | True |
- summary base: passes 4.6, wall 60.6 t_f/step, n_f 25.1, capped 0, answer max –, all pass True
- summary frozen_weno: passes 4.7, wall 86.8 t_f/step, n_f 7.1, capped 0, answer max 0.000574, all pass True
- step-1 probe: frozen linearity 3.30e-16; frozen vs FD64 product (max over vectors) 0.355; FD64 vs stable JVP 0.506
- timings: frozen JVP 2.32 t_f, stable JVP 2.84 t_f

**Taylor–Green 64³ at 2× h_RK3** (dt = 0.000816, h_RK3 = 0.000408; reuse item 1; reference one-step error 2.33e-10; t_f = 6.0 ms)

| step | arm | passes | new vectors | n_f | frozen products | n_L | CG its | wall t_f/step | ‖G‖/‖G0‖ final | capped | stalled | one-step err | answer ratio | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | production | 3 | 13 | 34 | 0 | 125 | 237 | 75.9 | 2.28e-07 | False | False | 2.331e-10 | – | ref |
| 1 | frozen WENO weights | 5 | 23 | 12 | 46 | 209 | 432 | 191.9 | 1.84e-07 | False | False | 2.265e-10 | 0.114 | False |
| 2 | production | 3 | 13 | 34 | 0 | 125 | 238 | 75.1 | 7.64e-08 | False | False | 2.522e-10 | – | ref |
| 2 | frozen WENO weights | 5 | 23 | 12 | 46 | 209 | 433 | 192.4 | 1.12e-07 | False | False | 2.508e-10 | 0.0585 | True |
| 3 | production | 3 | 13 | 34 | 0 | 125 | 238 | 75.4 | 8.98e-08 | False | False | 4.12e-10 | – | ref |
| 3 | frozen WENO weights | 4 | 17 | 10 | 34 | 160 | 323 | 139.1 | 7.69e-07 | False | False | 4.11e-10 | 0.288 | False |
| 4 | production | 3 | 13 | 34 | 0 | 125 | 242 | 74.6 | 6.16e-08 | False | False | 3.782e-10 | – | ref |
| 4 | frozen WENO weights | 4 | 17 | 10 | 34 | 160 | 323 | 139.3 | 6.27e-07 | False | False | 3.798e-10 | 0.224 | False |
| 5 | production | 3 | 13 | 34 | 0 | 125 | 249 | 74.9 | 8.94e-08 | False | False | 7.885e-10 | – | ref |
| 5 | frozen WENO weights | 4 | 17 | 10 | 34 | 160 | 321 | 140.1 | 5.72e-07 | False | False | 7.88e-10 | 0.2 | False |
| 6 | production | 3 | 13 | 34 | 0 | 125 | 255 | 75.5 | 1.17e-07 | False | False | 1.136e-09 | – | ref |
| 6 | frozen WENO weights | 4 | 17 | 10 | 34 | 160 | 319 | 140.7 | 5.50e-07 | False | False | 1.138e-09 | 0.193 | False |
| 7 | production | 3 | 13 | 34 | 0 | 125 | 256 | 75.1 | 1.40e-07 | False | False | 1.138e-09 | – | ref |
| 7 | frozen WENO weights | 4 | 17 | 10 | 34 | 160 | 315 | 138.6 | 5.34e-07 | False | False | 1.14e-09 | 0.19 | False |
| 8 | production | 3 | 13 | 34 | 0 | 125 | 256 | 75.6 | 1.60e-07 | False | False | 1.054e-09 | – | ref |
| 8 | frozen WENO weights | 4 | 17 | 10 | 34 | 160 | 315 | 139.2 | 5.20e-07 | False | False | 1.055e-09 | 0.187 | False |
| 9 | production | 3 | 13 | 34 | 0 | 125 | 255 | 75.1 | 1.64e-07 | False | False | 1.014e-09 | – | ref |
| 9 | frozen WENO weights | 4 | 17 | 10 | 34 | 160 | 313 | 139.0 | 4.96e-07 | False | False | 1.015e-09 | 0.179 | False |
| 10 | production | 3 | 13 | 34 | 0 | 125 | 254 | 74.6 | 1.63e-07 | False | False | 1.101e-09 | – | ref |
| 10 | frozen WENO weights | 4 | 17 | 10 | 34 | 160 | 319 | 139.3 | 4.81e-07 | False | False | 1.104e-09 | 0.172 | False |
- summary base: passes 3.0, wall 75.2 t_f/step, n_f 34.0, capped 0, answer max –, all pass True
- summary frozen_weno: passes 4.2, wall 150.0 t_f/step, n_f 10.4, capped 0, answer max 0.288, all pass False
- step-1 probe: frozen linearity 2.63e-16; frozen vs FD64 product (max over vectors) 0.0558; FD64 vs stable JVP 9.5e-05
- timings: frozen JVP 2.10 t_f, stable JVP 2.44 t_f

**blast 64³ at 1× h_RK3** (dt = 0.004334, h_RK3 = 0.004334; reuse item 1; reference one-step error 2.27e-06; t_f = 6.3 ms)

| step | arm | passes | new vectors | n_f | frozen products | n_L | CG its | wall t_f/step | ‖G‖/‖G0‖ final | capped | stalled | one-step err | answer ratio | pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | production | 4 | 12 | 34 | 0 | 125 | 125 | 70.1 | 6.49e-07 | False | False | 2.273e-06 | – | ref |
| 1 | frozen WENO weights | 6 | 14 | 14 | 28 | 153 | 155 | 117.5 | 2.27e-07 | False | False | 2.273e-06 | 2.44e-05 | True |
| 2 | production | 4 | 12 | 34 | 0 | 125 | 125 | 68.5 | 8.72e-07 | False | False | 4.796e-06 | – | ref |
| 2 | frozen WENO weights | 6 | 17 | 14 | 34 | 174 | 196 | 137.9 | 9.61e-07 | False | False | 4.796e-06 | 2.71e-05 | True |
| 3 | production | 5 | 13 | 38 | 0 | 139 | 144 | 76.9 | 4.62e-08 | False | False | 5.414e-06 | – | ref |
| 3 | frozen WENO weights | 6 | 13 | 14 | 26 | 146 | 130 | 110.3 | 4.59e-07 | False | False | 5.414e-06 | 1.53e-05 | True |
| 4 | production | 5 | 15 | 42 | 0 | 153 | 157 | 87.4 | 4.45e-08 | False | False | 6.038e-06 | – | ref |
| 4 | frozen WENO weights | 7 | 14 | 16 | 28 | 160 | 144 | 120.2 | 1.58e-07 | False | False | 6.038e-06 | 3.94e-06 | True |
| 5 | production | 5 | 13 | 38 | 0 | 139 | 130 | 77.9 | 5.14e-08 | False | False | 6.911e-06 | – | ref |
| 5 | frozen WENO weights | 6 | 14 | 14 | 28 | 153 | 145 | 117.3 | 5.00e-07 | False | False | 6.911e-06 | 1.56e-05 | True |
| 6 | production | 5 | 15 | 42 | 0 | 153 | 177 | 86.4 | 7.89e-08 | False | False | 7.322e-06 | – | ref |
| 6 | frozen WENO weights | 6 | 13 | 14 | 26 | 146 | 141 | 108.9 | 7.10e-07 | False | False | 7.322e-06 | 2.46e-05 | True |
| 7 | production | 4 | 13 | 36 | 0 | 132 | 130 | 74.0 | 8.22e-07 | False | False | 7.636e-06 | – | ref |
| 7 | frozen WENO weights | 6 | 15 | 14 | 30 | 160 | 170 | 124.0 | 2.29e-07 | False | False | 7.636e-06 | 2.74e-05 | True |
| 8 | production | 5 | 15 | 42 | 0 | 153 | 168 | 88.2 | 3.88e-07 | False | False | 8.422e-06 | – | ref |
| 8 | frozen WENO weights | 6 | 15 | 14 | 30 | 160 | 164 | 123.9 | 2.37e-07 | False | False | 8.422e-06 | 1.41e-05 | True |
| 9 | production | 4 | 12 | 34 | 0 | 125 | 134 | 69.9 | 4.85e-07 | False | False | 8.859e-06 | – | ref |
| 9 | frozen WENO weights | 6 | 15 | 14 | 30 | 160 | 180 | 124.2 | 1.04e-07 | False | False | 8.859e-06 | 1.38e-05 | True |
| 10 | production | 5 | 14 | 40 | 0 | 146 | 144 | 81.3 | 7.12e-07 | False | False | 9.585e-06 | – | ref |
| 10 | frozen WENO weights | 6 | 14 | 14 | 28 | 153 | 148 | 115.5 | 4.02e-07 | False | False | 9.585e-06 | 2.7e-05 | True |
- summary base: passes 4.6, wall 78.1 t_f/step, n_f 38.0, capped 0, answer max –, all pass True
- summary frozen_weno: passes 6.1, wall 120.0 t_f/step, n_f 14.2, capped 0, answer max 2.74e-05, all pass True
- step-1 probe: frozen linearity 3.34e-16; frozen vs FD64 product (max over vectors) 0.467; FD64 vs stable JVP 0.562
- timings: frozen JVP 2.03 t_f, stable JVP 2.48 t_f

### A2. Lever 3T per-step table, Taylor–Green 128³ at 20× h_RK3 (job 25166676)
linearity max: {"J_prod_additivity": 0.0009541820773628029, "J_prod_homogeneity": 0.0, "J_frozen_additivity": 1.7101441070833628e-15, "J_frozen_homogeneity": 0.0, "A_prod_additivity": 0.00012176095754816648, "A_prod_homogeneity": 0.0, "A_frozen_additivity": 1.4951916346948716e-15, "A_frozen_homogeneity": 0.0}

| step | arm | stop | passes | inner its per pass | inner-cap hits | ‖G‖/‖G0‖ | n_f | n_jvp | wall t_f/step | counted-free n_A | one-step err | diff ÷ err (prod) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | production (FD products) | 10·floor | 5 | [16, 55, 63, 100, 100] | 2 | 1.41e-05 | 750 | 0 | 1305 | 369 | 2.25e-07 |  |
| 1 | frozen WENO weights | 1e-6 | 6 | [15, 48, 46, 58, 100, 58] | 1 | 5.45e-07 | 14 | 718 | 2242 | 359 | 1.6e-08 | 14.2 |
| 2 | production (FD products) | 1e-6 | 5 | [16, 48, 69, 83, 100] | 1 | 5.51e-07 | 710 | 0 | 1238 | 349 | 2.55e-08 |  |
| 2 | frozen WENO weights | 10·floor | 6 | [15, 48, 50, 50, 100, 29] | 1 | 2.02e-06 | 14 | 644 | 2014 | 322 | 1.73e-08 | 1.21 |
| 3 | production (FD products) | 10·floor | 4 | [18, 48, 100, 100] | 2 | 2.75e-04 | 596 | 0 | 1040 | 293 | 8.05e-07 |  |
| 3 | frozen WENO weights | 1e-6 | 6 | [15, 48, 49, 46, 100, 100] | 2 | 5.91e-07 | 14 | 790 | 2456 | 395 | 4.13e-08 | 19.5 |
| 4 | production (FD products) | 10·floor | 7 | [16, 48, 53, 100, 100, 100, 100] | 4 | 1.85e-05 | 1156 | 0 | 1955 | 570 | 1.74e-07 |  |
| 4 | frozen WENO weights | 1e-6 | 6 | [15, 38, 48, 56, 77, 48] | 0 | 8.01e-07 | 14 | 624 | 1929 | 312 | 3.31e-08 | 5.2 |
| 5 | production (FD products) | 10·floor | 5 | [16, 40, 56, 100, 100] | 2 | 1.60e-05 | 700 | 0 | 1191 | 344 | 3.01e-07 |  |
| 5 | frozen WENO weights | 1e-6 | 6 | [15, 38, 50, 36, 100, 88] | 1 | 9.89e-07 | 14 | 722 | 2236 | 361 | 2.62e-08 | 11.6 |
| 6 | production (FD products) | 10·floor | 6 | [16, 38, 58, 100, 100, 100] | 3 | 9.09e-06 | 922 | 0 | 1566 | 454 | 8.41e-08 |  |
| 6 | frozen WENO weights | 10·floor | 6 | [15, 36, 33, 58, 100, 48] | 1 | 4.14e-06 | 14 | 642 | 1985 | 321 | 2.87e-08 | 2.84 |
| 7 | production (FD products) | 10·floor | 4 | [17, 82, 100, 100] | 2 | 2.75e-04 | 670 | 0 | 1133 | 330 | 3.72e-06 |  |
| 7 | frozen WENO weights | 1e-6 | 6 | [15, 48, 58, 68, 36, 100] | 1 | 3.22e-07 | 14 | 718 | 2216 | 359 | 2.79e-08 | 134 |
| 8 | production (FD products) | 10·floor | 6 | [19, 49, 100, 49, 100, 100] | 3 | 1.46e-06 | 932 | 0 | 1578 | 459 | 6.07e-08 |  |
| 8 | frozen WENO weights | 1e-6 | 5 | [16, 48, 48, 50, 69] | 0 | 7.93e-07 | 12 | 510 | 1578 | 255 | 4.67e-08 | 0.919 |
| 9 | production (FD products) | 10·floor | 5 | [18, 49, 79, 100, 100] | 2 | 2.11e-05 | 774 | 0 | 1313 | 381 | 3.9e-07 |  |
| 9 | frozen WENO weights | 1e-6 | 7 | [16, 46, 39, 48, 46, 49, 26] | 0 | 9.01e-07 | 16 | 598 | 1851 | 299 | 1.55e-08 | 25.1 |
| 10 | production (FD products) | 10·floor | 4 | [18, 61, 100, 100] | 2 | 2.43e-04 | 626 | 0 | 1060 | 308 | 5.36e-06 |  |
| 10 | frozen WENO weights | 10·floor | 7 | [16, 43, 49, 50, 45, 100, 100] | 2 | 2.22e-06 | 16 | 890 | 2742 | 445 | 2.95e-08 | 182 |
- summary prod: {"n_steps": 10, "stops": {"S0_10x_floor": 9, "S0_rel1e-6": 1}, "passes_mean": 5.1, "inner_its_mean": 68.58823529411765, "inner_cap_hits": 23, "passes_total": 51, "G_final_over_G0_median": 1.726196365368303e-05, "t_step_tf_mean": 1337.8761611250384, "n_f_mean": 783.6, "n_jvp_mean": 0.0}
- summary frozen: {"n_steps": 10, "stops": {"S0_10x_floor": 3, "S0_rel1e-6": 7}, "passes_mean": 6.1, "inner_its_mean": 50.868852459016395, "inner_cap_hits": 9, "passes_total": 61, "G_final_over_G0_median": 8.509355563841277e-07, "t_step_tf_mean": 2124.9291426252867, "n_f_mean": 14.2, "n_jvp_mean": 685.6}
- blast 64³ at 5×: not_run:condition

### A3. Step-C confirmation per-step tables (job 25166673)

**weak heater 128³ at 20× h_RK3** (reuse items 1+2+3+5, τ_in 0.03, reference one-step error 2.15e-08)

| step | production: stop / passes / n_f / wall t_f | combination: stop / passes / n_f / wall t_f | prod err | combo err | answer ratio | pass |
|---|---|---|---|---|---|---|
| 1 | 1e-6 / 3 / 44 / 73.3 | 1e-6 / 7 / 17 / 44.8 | 2.155e-08 | 2.155e-08 | 7.9e-05 | True |
| 2 | 1e-6 / 3 / 44 / 73.2 | 1e-6 / 6 / 14 / 35.6 | 4.836e-08 | 4.836e-08 | 0.000254 | True |
| 3 | 1e-6 / 3 / 44 / 73.7 | 1e-6 / 6 / 14 / 35.9 | 6.055e-08 | 6.055e-08 | 0.000175 | True |
| 4 | 1e-6 / 3 / 48 / 79.8 | 1e-6 / 6 / 14 / 35.9 | 7.675e-08 | 7.675e-08 | 0.000284 | True |
| 5 | 1e-6 / 3 / 42 / 69.7 | 1e-6 / 6 / 14 / 35.7 | 7.77e-08 | 7.77e-08 | 0.000105 | True |
| 6 | 1e-6 / 3 / 42 / 70.5 | 1e-6 / 6 / 14 / 35.8 | 8.178e-08 | 8.178e-08 | 0.000258 | True |
| 7 | 1e-6 / 3 / 44 / 73.0 | 1e-6 / 6 / 14 / 36.0 | 8.597e-08 | 8.597e-08 | 0.000107 | True |
| 8 | 1e-6 / 3 / 42 / 69.7 | 1e-6 / 6 / 14 / 35.8 | 9.111e-08 | 9.111e-08 | 0.000517 | True |
| 9 | 1e-6 / 3 / 44 / 73.9 | 1e-6 / 6 / 14 / 35.6 | 9.428e-08 | 9.428e-08 | 0.000266 | True |
| 10 | 1e-6 / 3 / 44 / 72.7 | 1e-6 / 6 / 14 / 35.6 | 9.87e-08 | 9.87e-08 | 0.000244 | True |
- summary: {"B_t_step_tf": 72.94837504547239, "combo_t_step_tf": 36.66675402473567, "B_passes": 3.0, "combo_passes": 6.1, "B_n_f": 43.8, "combo_n_f": 14.3, "answer_max": 0.0005171473756092873, "answer_all_pass": true, "status_all_ok": true, "n_capped": 0, "t_step_change": -0.4973602358945016}

**Taylor–Green 64³ at 2× h_RK3** (reuse item 1, τ_in 0.003, reference one-step error 2.33e-10)

| step | production: stop / passes / n_f / wall t_f | combination: stop / passes / n_f / wall t_f | prod err | combo err | answer ratio | pass |
|---|---|---|---|---|---|---|
| 1 | 1e-6 / 3 / 40 / 82.6 | 1e-6 / 3 / 24 / 74.9 | 2.331e-10 | 2.33e-10 | 0.00324 | True |
| 2 | 1e-6 / 3 / 40 / 83.5 | 1e-6 / 3 / 24 / 76.0 | 2.523e-10 | 2.523e-10 | 0.00256 | True |
| 3 | 1e-6 / 3 / 40 / 86.1 | 1e-6 / 3 / 24 / 78.0 | 4.12e-10 | 4.119e-10 | 0.00211 | True |
| 4 | 1e-6 / 3 / 40 / 88.2 | 1e-6 / 3 / 24 / 79.6 | 3.782e-10 | 3.782e-10 | 0.00137 | True |
| 5 | 1e-6 / 3 / 40 / 89.0 | 1e-6 / 3 / 24 / 75.6 | 7.884e-10 | 7.884e-10 | 0.00208 | True |
| 6 | 1e-6 / 3 / 40 / 84.1 | 1e-6 / 3 / 24 / 76.8 | 1.136e-09 | 1.136e-09 | 0.00273 | True |
| 7 | 1e-6 / 3 / 40 / 86.0 | 1e-6 / 3 / 24 / 77.7 | 1.138e-09 | 1.138e-09 | 0.00183 | True |
| 8 | 1e-6 / 3 / 40 / 87.0 | 1e-6 / 3 / 22 / 70.8 | 1.054e-09 | 1.053e-09 | 0.0204 | True |
| 9 | 1e-6 / 3 / 40 / 88.8 | 1e-6 / 3 / 22 / 70.8 | 1.014e-09 | 1.013e-09 | 0.0195 | True |
| 10 | 1e-6 / 3 / 40 / 82.2 | 1e-6 / 3 / 22 / 66.6 | 1.101e-09 | 1.1e-09 | 0.0187 | True |
- summary: {"B_t_step_tf": 85.74523843094443, "combo_t_step_tf": 74.68740644969108, "B_passes": 3.0, "combo_passes": 3.0, "B_n_f": 40.0, "combo_n_f": 23.4, "answer_max": 0.02036250115700423, "answer_all_pass": true, "status_all_ok": true, "n_capped": 0, "t_step_change": -0.12896146985653145}

### A4. Part H per-step tables (job 25166741)

**Taylor–Green 128³ at 20× h_RK3** (status ok)

- self-check: {"capture_equals_production_f_rel": 0.0, "fwn_at_capture_point_rel": 1.454860225322815e-13, "n_weight_arrays": 6}; linearity max {"fwn_additivity": 2.7938061153527224e-06, "fwn_homogeneity": 2.792898585479605e-06, "jvp_additivity": 2.6026639164406225e-16, "fwn_increment_vs_jvp": 2.7928981025556922e-06}
- timings: {"t_fwn_over_tf": 0.9034015429479355, "t_jvp_frozen_over_tf": 2.2220488462189683, "t_capture_over_tf": 1.1887103134991666, "t_f_production_over_tf": 1.0080894332374828, "t_jvp_production_stable_over_tf": 2.8984102255059963, "t_f_ms": 41.804599948227406}

| step | arm | stop | passes | inner its per pass | inner caps | ‖G‖/‖G0‖ | n_f | n_jvp | wall t_f/step | one-step err | answer diff ÷ err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | production G | 10·floor | 5 | [16, 55, 63, 100, 100] | 2 | 1.41e-05 | 750 | 0 | 1279 | 2.25e-07 |  |
| 1 | frozen-weight G | 1e-6 | 3 | [10, 30, 15] | 0 | 3.31e-08 | 9 | 122 | 370 | 2.4e-07 | 1.39 |
| 1 | production, tight (to 1e-6 or 20-pass cap) | pass cap | 20 | – | – | 1.35e-05 | – | – | 6935 | – | weight lag ÷ err 1.37 (valid False) |
| 2 | production G | 1e-6 | 5 | [16, 48, 69, 89, 100] | 1 | 5.16e-07 | 722 | 0 | 1236 | 2.43e-08 |  |
| 2 | frozen-weight G | 1e-6 | 3 | [10, 30, 15] | 0 | 3.15e-08 | 9 | 122 | 370 | 1.99e-07 | 0.994 |
| 3 | production G | 10·floor | 8 | [18, 48, 100, 100, 100, 100, 100, 100] | 6 | 1.55e-05 | 1484 | 0 | 2526 | 5.92e-07 |  |
| 3 | frozen-weight G | 1e-6 | 3 | [16, 30, 16] | 0 | 2.12e-08 | 9 | 138 | 417 | 2.35e-07 | 2.49 |
| 4 | production G | 10·floor | 5 | [16, 53, 68, 100, 100] | 2 | 2.68e-05 | 756 | 0 | 1290 | 7.77e-07 |  |
| 4 | frozen-weight G | 1e-6 | 3 | [16, 29, 16] | 0 | 2.13e-08 | 9 | 136 | 410 | 2.08e-07 | 3.54 |
| 5 | production G | 10·floor | 6 | [20, 100, 100, 100, 100, 100] | 5 | 2.14e-05 | 1160 | 0 | 1974 | 5.79e-07 |  |
| 5 | frozen-weight G | 1e-6 | 3 | [10, 30, 15] | 0 | 3.75e-08 | 9 | 122 | 371 | 2.85e-07 | 2.16 |
| 6 | production G | 10·floor | 4 | [19, 100, 100, 100] | 3 | 2.71e-04 | 712 | 0 | 1218 | 1.98e-06 |  |
| 6 | frozen-weight G | 1e-6 | 3 | [15, 30, 15] | 0 | 3.34e-08 | 9 | 134 | 405 | 2.82e-07 | 7.11 |
| 7 | production G | 10·floor | 6 | [29, 100, 100, 98, 100, 100] | 4 | 5.70e-05 | 1176 | 0 | 2006 | 8.85e-07 |  |
| 7 | frozen-weight G | 1e-6 | 3 | [18, 23, 16] | 0 | 1.82e-08 | 9 | 128 | 387 | 2.77e-07 | 3.42 |
| 8 | production G | 10·floor | 4 | [19, 66, 100, 100] | 2 | 2.31e-04 | 638 | 0 | 1092 | 2.85e-06 |  |
| 8 | frozen-weight G | 1e-6 | 3 | [17, 28, 15] | 0 | 4.26e-08 | 9 | 134 | 404 | 1.99e-07 | 14.3 |
| 9 | production G | 10·floor | 4 | [21, 69, 100, 100] | 2 | 3.14e-04 | 650 | 0 | 1110 | 4.19e-06 |  |
| 9 | frozen-weight G | 1e-6 | 3 | [18, 23, 16] | 0 | 2.13e-08 | 9 | 128 | 387 | 2.3e-07 | 18.3 |
| 10 | production G | 10·floor | 4 | [19, 100, 100, 100] | 3 | 2.13e-04 | 712 | 0 | 1215 | 1.88e-06 |  |
| 10 | frozen-weight G | 1e-6 | 3 | [18, 17, 18] | 0 | 9.68e-09 | 9 | 118 | 360 | 3.18e-07 | 6.02 |
- summary prod: {"n_steps": 10, "stops": {"S0_10x_floor": 9, "S0_rel1e-6": 1}, "passes_mean": 5.1, "inner_its_mean": 76.84313725490196, "inner_cap_hits": 30, "passes_total": 51, "G_final_over_G0_median": 4.189948905283558e-05, "t_step_tf_mean": 1494.710017988276, "one_step_err_median": 8.30807541247117e-07}
- summary Gwn: {"n_steps": 10, "stops": {"S0_rel1e-6": 10}, "passes_mean": 3.0, "inner_its_mean": 19.166666666666668, "inner_cap_hits": 0, "passes_total": 30, "G_final_over_G0_median": 2.641980611555953e-08, "t_step_tf_mean": 388.0198102260772, "one_step_err_median": 2.373027780828078e-07}

**blast 64³ at 5× h_RK3** (status ok)

- timings: {"t_fwn_over_tf": 0.723547048145477, "t_jvp_frozen_over_tf": 1.5156053805038554, "t_capture_over_tf": 1.1542153166203424, "t_f_production_over_tf": 0.9998337429908392, "t_jvp_production_stable_over_tf": 2.4816870095484402, "t_f_ms": 6.333286687731743}

| step | arm | stop | passes | inner its per pass | inner caps | ‖G‖/‖G0‖ | n_f | n_jvp | wall t_f/step | one-step err | answer diff ÷ err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | production G | pass cap | 10 | [7, 7, 7, 7, 7, 8, 7, 8, 8, 9] | 0 | 2.97e-02 | 192 | 0 | 373 | 0.000482 |  |
| 1 | frozen-weight G | 1e-6 | 8 | [6, 7, 7, 7, 6, 9, 8, 9] | 0 | 3.51e-07 | 19 | 134 | 351 | 0.00159 | 1.04 |
| 1 | production, tight (to 1e-6 or 20-pass cap) | pass cap | 20 | – | – | 6.85e-03 | – | – | 767 | – | weight lag ÷ err 1.06 (valid False) |
| 2 | production G | 10·floor | 7 | [7, 8, 8, 7, 8, 7, 8] | 0 | 1.03e-01 | 136 | 0 | 264 | 0.00068 |  |
| 2 | frozen-weight G | 1e-6 | 7 | [5, 9, 8, 10, 9, 9, 9] | 0 | 2.03e-07 | 17 | 132 | 348 | 0.00162 | 1.12 |
| 3 | production G | 10·floor | 7 | [7, 8, 8, 8, 8, 8, 8] | 0 | 1.17e-01 | 140 | 0 | 272 | 0.000705 |  |
| 3 | frozen-weight G | 1e-6 | 7 | [6, 8, 9, 8, 9, 9, 8] | 0 | 3.00e-07 | 17 | 128 | 338 | 0.00155 | 1.17 |
| 4 | production G | pass cap | 10 | [7, 8, 7, 8, 7, 6, 7, 6, 7, 6] | 0 | 3.76e-02 | 180 | 0 | 343 | 0.000356 |  |
| 4 | frozen-weight G | 1e-6 | 6 | [6, 9, 7, 8, 9, 8] | 0 | 7.88e-07 | 15 | 106 | 280 | 0.00144 | 0.99 |
| 5 | production G | pass cap | 10 | [7, 8, 6, 7, 8, 6, 7, 7, 7, 7] | 0 | 2.16e-02 | 182 | 0 | 347 | 0.000373 |  |
| 5 | frozen-weight G | 1e-6 | 7 | [6, 9, 6, 8, 9, 7, 8] | 0 | 2.19e-07 | 17 | 120 | 316 | 0.00161 | 1.01 |
- summary prod: {"n_steps": 5, "stops": {"S0_10x_floor": 2, "cap_hit": 3}, "passes_mean": 8.8, "inner_its_mean": 7.318181818181818, "inner_cap_hits": 0, "passes_total": 44, "G_final_over_G0_median": 0.03761129347026906, "t_step_tf_mean": 319.47943745192504, "one_step_err_median": 0.00048236310203338454}
- summary Gwn: {"n_steps": 5, "stops": {"S0_rel1e-6": 5}, "passes_mean": 7.0, "inner_its_mean": 7.857142857142857, "inner_cap_hits": 0, "passes_total": 35, "G_final_over_G0_median": 3.003382427956694e-07, "t_step_tf_mean": 326.6962959420643, "one_step_err_median": 0.0015912427026269558}

### A5. Track S2b tables (job 25167225)

**Taylor–Green 128³, κ₀/100, linear weights** (h_RK3 = 0.000102; max|ΔtL| at M=8 = 0.0927; live class UPWIND5, eps 1e-30, JVP stock_jvp, limiters on)

Reference own error | t | h/8 err (p=3) | Richardson err (p=3) | Kahan h/16 err (p=3) | observed p (h/4,h/8,h/16) | observed p (h/2,h/4,h/8) | Kahan h/16 err (obs p) | Richardson err (obs p) |
|---|---|---|---|---|---|---|---|---|
| t0+8h | | 1.89e-15 | 3.39e-15 | 2.4e-16 | 2.9791 | 2.9920 | 2.44e-16 | 3.16e-17 |
| t0+9h | | 2.1e-15 | 3.37e-15 | 2.65e-16 | 2.9836 | 2.9942 | 2.69e-16 | 2.74e-17 |
| t0+10h | | 2.3e-15 | 3.35e-15 | 2.9e-16 | 2.9868 | 2.9957 | 2.94e-16 | 2.43e-17 |
| t0+12h | | 2.7e-15 | 3.32e-15 | 3.39e-16 | 2.9911 | 2.9978 | 3.41e-16 | 1.9e-17 |
| t0+16h | | 3.43e-15 | 3.37e-15 | 4.31e-16 | 2.9942 | 3.0000 | 4.33e-16 | 1.58e-17 |
| t0+64h | | 9.43e-15 | 7.06e-15 | 1.19e-15 | 2.9909 | 3.0011 | 1.19e-15 | 6.81e-17 |
- limiter counts in the reference marches: {"h/16": {"interp_faces": 0.0, "flux_sum": 0.0, "substeps_with_activation": 0.0, "substeps": 1024}, "h/8": {"interp_faces": 0.0, "flux_sum": 0.0, "substeps_with_activation": 0.0, "substeps": 512}, "h/4": {"interp_faces": 0.0, "flux_sum": 0.0, "substeps_with_activation": 0.0, "substeps": 256}, "h/2": {"interp_faces": 0.0, "flux_sum": 0.0, "substeps_with_activation": 0.0, "substeps": 128}}

| quantity | M=1 | M=2 | M=4 | M=8 | slopes |
|---|---|---|---|---|---|
| RK3 global err at t0+64h (vs Richardson) | 4.838e-12 | 3.889e-11 | 3.142e-10 | 2.563e-09 | 3.01 / 3.01 / 3.03 |
| new scheme (exact slope) global err at t0+64h | 3.746e-13 | 1.112e-12 | 5.053e-12 | 6.122e-11 | 1.57 / 2.18 / 3.60 |
| RK3 one-step err from t0+8h | 1.192e-13 | 1.902e-12 | 3.029e-11 | 4.800e-10 | 4.00 / 3.99 / 3.99 |
| new scheme one-step err from t0+8h | 5.184e-15 | 3.081e-14 | 4.587e-13 | 1.404e-11 | 2.57 / 3.90 / 4.94 |
| ratio new/RK3 global | 0.08 | 0.03 | 0.02 | 0.02 | |
| ratio new/RK3 one-step | 0.04 | 0.02 | 0.02 | 0.03 | |

| global march M | steps after start | stop clause | passes mean | capped | stalled | non-finite | max ‖G‖/‖G0‖ | n_f per step (mean) | n_jvp per step | FGMRES its per step | wall t_f/step (mean) | RK3 3M t_f | limiter faces (sum) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 63 | {"1e-9 (T9)": 63} | 2.00 | 0 | 0 | 0 | 1.66e-10 | 15.0 | 3.0 | 4.0 | 36 | 3 | 0 |
| 2 | 31 | {"1e-9 (T9)": 31} | 3.00 | 0 | 0 | 0 | 1.68e-12 | 22.0 | 4.0 | 6.0 | 51 | 6 | 0 |
| 4 | 15 | {"1e-9 (T9)": 15} | 3.00 | 0 | 0 | 0 | 5.88e-12 | 24.7 | 4.0 | 7.3 | 56 | 12 | 0 |
| 8 | 7 | {"1e-9 (T9)": 7} | 3.00 | 0 | 0 | 0 | 9.68e-12 | 28.0 | 4.0 | 9.0 | 63 | 24 | 0 |
- one-step solves: M=1: 1e-9 (T9), 2 passes, ‖G‖/‖G0‖ 1.6e-10, n_f 15, wall 1130 t_f; M=2: 1e-9 (T9), 3 passes, ‖G‖/‖G0‖ 1.4e-12, n_f 22, wall 51 t_f; M=4: 1e-9 (T9), 3 passes, ‖G‖/‖G0‖ 4.2e-12, n_f 24, wall 55 t_f; M=8: 1e-9 (T9), 3 passes, ‖G‖/‖G0‖ 8.0e-12, n_f 28, wall 62 t_f

**Taylor–Green 128³, κ₀/100, WENO-Z with ε = 1e-6** (h_RK3 = 0.000102; max|ΔtL| at M=8 = 0.0927; live class WENO5Z_eps1e-6, eps 1e-06, JVP stable_tangent, limiters on)

Reference own error | t | h/8 err (p=3) | Richardson err (p=3) | Kahan h/16 err (p=3) | observed p (h/4,h/8,h/16) | observed p (h/2,h/4,h/8) | Kahan h/16 err (obs p) | Richardson err (obs p) |
|---|---|---|---|---|---|---|---|---|
| t0+8h | | 1.96e-15 | 2.21e-14 | 3.23e-16 | 2.6026 | 3.5402 | 4.46e-16 | 7.45e-16 |
| t0+9h | | 2.58e-15 | 2.36e-14 | 4.72e-16 | 2.4512 | 3.2093 | 7.4e-16 | 1.46e-15 |
| t0+10h | | 2.84e-15 | 2.39e-14 | 6.33e-16 | 2.1632 | 3.1301 | 1.27e-15 | 2.87e-15 |
| t0+12h | | 4.53e-15 | 4.06e-14 | 6.47e-16 | 2.8074 | 2.6023 | 7.55e-16 | 7.54e-16 |
| t0+16h | | 5.06e-15 | 4.32e-14 | 9.84e-16 | 2.3640 | 2.6536 | 1.66e-15 | 3.48e-15 |
| t0+64h | | 9.15e-15 | 3.78e-14 | 1.31e-15 | 2.8032 | 2.9500 | 1.53e-15 | 1.56e-15 |
- limiter counts in the reference marches: {"h/16": {"interp_faces": 0.0, "flux_sum": 0.0, "substeps_with_activation": 0.0, "substeps": 1024}, "h/8": {"interp_faces": 0.0, "flux_sum": 0.0, "substeps_with_activation": 0.0, "substeps": 512}, "h/4": {"interp_faces": 0.0, "flux_sum": 0.0, "substeps_with_activation": 0.0, "substeps": 256}, "h/2": {"interp_faces": 0.0, "flux_sum": 0.0, "substeps_with_activation": 0.0, "substeps": 128}}

| quantity | M=1 | M=2 | M=4 | M=8 | slopes |
|---|---|---|---|---|---|
| RK3 global err at t0+64h (vs Richardson) | 4.389e-12 | 3.529e-11 | 2.850e-10 | 2.325e-09 | 3.01 / 3.01 / 3.03 |
| new scheme (exact slope) global err at t0+64h | 1.253e-12 | 4.582e-12 | 1.904e-11 | 9.100e-11 | 1.87 / 2.06 / 2.26 |
| RK3 one-step err from t0+8h | 1.432e-13 | 2.568e-12 | 2.773e-11 | 4.374e-10 | 4.17 / 3.43 / 3.98 |
| new scheme one-step err from t0+8h | 9.275e-13 | 2.920e-12 | 1.097e-11 | 7.673e-11 | 1.65 / 1.91 / 2.81 |
| ratio new/RK3 global | 0.29 | 0.13 | 0.07 | 0.04 | |
| ratio new/RK3 one-step | 6.48 | 1.14 | 0.40 | 0.18 | |

| global march M | steps after start | stop clause | passes mean | capped | stalled | non-finite | max ‖G‖/‖G0‖ | n_f per step (mean) | n_jvp per step | FGMRES its per step | wall t_f/step (mean) | RK3 3M t_f | limiter faces (sum) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 63 | {"1e-9 (T9)": 63} | 2.00 | 0 | 0 | 0 | 2.39e-10 | 15.0 | 3.0 | 4.0 | 35 | 3 | 0 |
| 2 | 31 | {"1e-9 (T9)": 31} | 3.00 | 0 | 0 | 0 | 3.38e-12 | 22.0 | 4.0 | 6.0 | 50 | 6 | 0 |
| 4 | 15 | {"1e-9 (T9)": 15} | 3.00 | 0 | 0 | 0 | 2.22e-11 | 24.0 | 4.0 | 7.0 | 55 | 12 | 0 |
| 8 | 7 | {"1e-9 (T9)": 7} | 3.00 | 0 | 0 | 0 | 1.86e-10 | 28.0 | 4.0 | 9.0 | 62 | 24 | 0 |
- one-step solves: M=1: 1e-9 (T9), 2 passes, ‖G‖/‖G0‖ 1.8e-10, n_f 15, wall 1012 t_f; M=2: 1e-9 (T9), 3 passes, ‖G‖/‖G0‖ 3.2e-12, n_f 22, wall 50 t_f; M=4: 1e-9 (T9), 3 passes, ‖G‖/‖G0‖ 2.2e-11, n_f 24, wall 54 t_f; M=8: 1e-9 (T9), 3 passes, ‖G‖/‖G0‖ 1.9e-10, n_f 28, wall 61 t_f
- weak heater group: error:context:AssertionError

### A6. Track D-6c per-step tables (job 25166991, partial)

**Weak heater 128³ at 100× h_RK3, 6c preconditioner, 30 steps planned** — entry status: ok

| step | stop | passes | inner its per pass | exact-L apps in preconditioner | ‖G‖/‖G0‖ | capped | stalled | step err | RK3 ref own err | n_f | n_L | n_Lk | counted t_f | wall t_f | RK3 3M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1e-6 | 4 | [2, 5, 3, 4] | 70 | 6.68e-08 | False | False | 1.92e-06 | 6e-11 | 46 | 239 | 1665 | 83.0 | 91.7 | 300 |
| 2 | 1e-6 | 4 | [2, 5, 4, 4] | 75 | 6.27e-08 | False | False | 2.6e-06 | – | 48 | 251 | 1780 | 87.3 | 95.8 | 300 |
| 3 | 1e-6 | 4 | [3, 4, 3, 4] | 70 | 4.92e-08 | False | False | 2.97e-06 | – | 46 | 239 | 1720 | 83.6 | 91.7 | 300 |
| 4 | 1e-6 | 4 | [3, 4, 4, 4] | 75 | 8.41e-08 | False | False | 3.46e-06 | – | 48 | 251 | 1810 | 87.7 | 97.4 | 300 |
| 5 | 1e-6 | 4 | [2, 5, 3, 3] | 65 | 5.11e-08 | False | False | 3.76e-06 | – | 44 | 227 | 1619 | 79.5 | 87.8 | 300 |
| 6 | 1e-6 | 4 | [2, 5, 4, 4] | 75 | 6.32e-08 | False | False | 4.06e-06 | – | 48 | 251 | 1796 | 87.5 | 97.0 | 300 |
| 7 | 1e-6 | 4 | [3, 4, 4, 4] | 75 | 4.51e-07 | False | False | 4.38e-06 | – | 48 | 251 | 1789 | 87.4 | 96.8 | 300 |
| 8 | 10·floor | 5 | [4, 4, 4, 6, 5] | 115 | 2.29e-06 | False | False | 4.47e-06 | – | 70 | 368 | 2456 | 126.0 | 140.2 | 300 |
| 9 | 1e-6 | 4 | [2, 5, 3, 4] | 70 | 6.47e-08 | False | False | 4.49e-06 | – | 46 | 239 | 1676 | 83.1 | 91.9 | 300 |
| 10 | 1e-6 | 4 | [2, 5, 4, 3] | 70 | 6.83e-08 | False | False | 4.65e-06 | – | 46 | 239 | 1708 | 83.5 | 92.7 | 300 |
| 11 | 1e-6 | 4 | [2, 5, 4, 3] | 70 | 7.05e-08 | False | False | 4.73e-06 | – | 46 | 239 | 1701 | 83.4 | 92.7 | 300 |
| 12 | 1e-6 | 4 | [2, 5, 4, 3] | 70 | 5.70e-08 | False | False | 4.77e-06 | – | 46 | 239 | 1731 | 83.8 | 92.9 | 300 |
| 13 | 1e-6 | 4 | [3, 5, 4, 4] | 80 | 5.79e-08 | False | False | 4.91e-06 | – | 50 | 263 | 1912 | 91.8 | 101.9 | 300 |
| 14 | 1e-6 | 4 | [2, 5, 3, 4] | 70 | 3.86e-08 | False | False | 4.9e-06 | – | 46 | 239 | 1710 | 83.5 | 92.8 | 300 |
| 15 | 1e-6 | 4 | [2, 5, 4, 4] | 75 | 7.33e-08 | False | False | 4.91e-06 | – | 48 | 251 | 1726 | 86.6 | 96.6 | 300 |
| 16 | 1e-6 | 4 | [2, 5, 3, 4] | 70 | 5.61e-08 | False | False | 4.95e-06 | – | 46 | 239 | 1679 | 83.1 | 92.1 | 300 |
| 17 | 1e-6 | 4 | [3, 4, 4, 4] | 75 | 7.04e-08 | False | False | 4.96e-06 | – | 48 | 251 | 1783 | 87.3 | 96.7 | 300 |
| 18 | 1e-6 | 4 | [2, 5, 4, 3] | 70 | 8.39e-08 | False | False | 4.98e-06 | – | 46 | 239 | 1684 | 83.2 | 91.8 | 300 |
| 19 | 1e-6 | 4 | [2, 5, 4, 3] | 70 | 9.98e-08 | False | False | 4.96e-06 | – | 46 | 239 | 1686 | 83.2 | 92.2 | 300 |
| 20 | 1e-6 | 4 | [2, 5, 4, 8] | 95 | 8.16e-07 | False | False | 4.97e-06 | – | 58 | 306 | 2059 | 104.8 | 118.9 | 300 |
| 21 | 1e-6 | 4 | [4, 4, 4, 7] | 95 | 6.95e-08 | False | False | 4.91e-06 | – | 58 | 306 | 2202 | 106.5 | 117.2 | 300 |
| 22 | 1e-6 | 4 | [3, 4, 4, 4] | 75 | 3.04e-08 | False | False | 5.11e-06 | – | 48 | 251 | 1820 | 87.8 | 96.5 | 300 |
| 23 | 1e-6 | 4 | [2, 5, 3, 3] | 65 | 3.59e-08 | False | False | 5.26e-06 | – | 44 | 227 | 1568 | 78.9 | 86.9 | 300 |
| 24 | 1e-6 | 4 | [3, 4, 4, 4] | 75 | 3.87e-08 | False | False | 5.35e-06 | – | 48 | 251 | 1815 | 87.7 | 96.5 | 300 |
| 25 | 1e-6 | 4 | [3, 4, 4, 4] | 75 | 3.44e-08 | False | False | 5.35e-06 | – | 48 | 251 | 1872 | 88.4 | 97.1 | 300 |
| 26 | 1e-6 | 3 | [4, 3, 4] | 55 | 9.51e-07 | False | False | 5.34e-06 | – | 36 | 189 | 1419 | 66.4 | 72.8 | 300 |
| 27 | 1e-6 | 4 | [3, 4, 4, 4] | 75 | 4.74e-08 | False | False | 5.45e-06 | – | 48 | 251 | 1842 | 88.0 | 95.8 | 300 |
| 28 | 1e-6 | 4 | [3, 4, 4, 4] | 75 | 4.13e-08 | False | False | 5.46e-06 | – | 48 | 251 | 1883 | 88.5 | 95.9 | 300 |
| 29 | 1e-6 | 3 | [4, 4, 4] | 60 | 9.46e-07 | False | False | 5.35e-06 | – | 38 | 201 | 1569 | 71.2 | 77.2 | 300 |
| 30 | 1e-6 | 4 | [4, 4, 4, 5] | 85 | 8.23e-08 | False | False | 5.45e-06 | – | 52 | 275 | 2073 | 96.7 | 104.8 | 300 |

**Weak heater 128³ at 200× h_RK3, 6c preconditioner, 30 steps planned** — entry status: not_converged

| step | stop | passes | inner its per pass | exact-L apps in preconditioner | ‖G‖/‖G0‖ | capped | stalled | step err | RK3 ref own err | n_f | n_L | n_Lk | counted t_f | wall t_f | RK3 3M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10·floor | 5 | [6, 7, 12, 9, 23] | 285 | 1.96e-05 | False | False | 6.94e-06 | 7.8e-11 | 146 | 804 | 5822 | 275.8 | 306.5 | 600 |
| 2 | 1e-6 | 5 | [6, 6, 6, 7, 8] | 165 | 6.58e-07 | False | False | 1.04e-05 | – | 88 | 481 | 3821 | 169.4 | 187.6 | 600 |
| 3 | 10·floor | 5 | [6, 7, 9, 7, 100] | 645 | 1.68e-06 | True | False | 1.28e-05 | – | 466 | 2284 | 11861 | 769.4 | 861.7 | 600 |
| 4 | 10·floor | 5 | [8, 7, 7, 10, 14] | 230 | 2.43e-05 | False | False | 1.42e-05 | – | 116 | 644 | 5213 | 226.6 | 250.6 | 600 |
| 5 | 10·floor | 6 | [7, 6, 7, 10, 13, 14] | 285 | 1.13e-06 | False | False | 1.52e-05 | – | 144 | 797 | 5776 | 272.8 | 303.2 | 600 |
| 6 | 1e-6 | 4 | [7, 8, 7, 6] | 140 | 8.50e-07 | False | False | 1.61e-05 | – | 74 | 407 | 3620 | 147.5 | 162.1 | 600 |
| 7 | pass cap | 10 | [6, 7, 7, 13, 11, 8, 8, 9, 15, 9] | 465 | 1.03e-06 | True | False | 1.69e-05 | – | 234 | 1292 | 8682 | 434.8 | 485.0 | 600 |
| 8 | 1e-6 | 6 | [5, 7, 6, 14, 12, 9] | 265 | 9.12e-07 | False | False | 1.7e-05 | – | 138 | 756 | 5666 | 262.1 | 290.4 | 600 |
| 9 | 1e-6 | 5 | [6, 8, 9, 10, 9] | 210 | 8.64e-07 | False | False | 1.74e-05 | – | 106 | 589 | 4915 | 208.9 | 231.2 | 600 |
| 10 | 1e-6 | 5 | [5, 7, 6, 13, 10] | 205 | 6.21e-07 | False | False | 1.78e-05 | – | 106 | 584 | 4676 | 205.5 | 227.2 | 600 |
| 11 | 1e-6 | 4 | [6, 5, 6, 14] | 155 | 9.25e-07 | False | False | 1.89e-05 | – | 86 | 464 | 3914 | 167.0 | 184.6 | 600 |
| 12 | 1e-6 | 4 | [6, 6, 7, 14] | 165 | 9.13e-07 | False | False | 1.94e-05 | – | 86 | 474 | 4138 | 170.8 | 188.4 | 600 |
| 13 | 1e-6 | 5 | [6, 6, 9, 9, 10] | 200 | 7.80e-07 | False | False | 2e-05 | – | 104 | 572 | 4610 | 201.8 | 222.8 | 600 |
| 14 | 1e-6 | 4 | [5, 5, 12, 8] | 150 | 9.61e-07 | False | False | 2e-05 | – | 80 | 438 | 3650 | 156.1 | 172.4 | 600 |
| 15 | 10·floor | 5 | [6, 6, 8, 9, 20] | 245 | 1.92e-06 | False | False | 1.96e-05 | – | 122 | 680 | 5600 | 240.1 | 265.9 | 600 |
| 16 | 1e-6 | 4 | [6, 5, 9, 17] | 185 | 8.15e-07 | False | False | 1.94e-05 | – | 94 | 522 | 4317 | 184.7 | 204.1 | 600 |
| 17 | 10·floor | 5 | [6, 6, 10, 11, 21] | 270 | 9.69e-06 | False | False | 1.95e-05 | – | 138 | 761 | 5916 | 265.7 | 294.2 | 600 |
| 18 | 1e-6 | 4 | [6, 6, 6, 9] | 135 | 8.06e-07 | False | False | 1.97e-05 | – | 72 | 395 | 3514 | 143.3 | 158.2 | 600 |
| 19 | 10·floor | 8 | [6, 6, 6, 12, 18, 21, 30, 21] | 600 | 1.58e-06 | False | False | 1.98e-05 | – | 298 | 1651 | 11277 | 557.1 | 619.5 | 600 |
| 20 | 1e-6 | 4 | [5, 6, 7, 17] | 175 | 4.13e-07 | False | False | 1.98e-05 | – | 90 | 498 | 4408 | 179.9 | 198.0 | 600 |
| 21 | 1e-6 | 5 | [6, 6, 5, 8, 9] | 170 | 3.74e-07 | False | False | 2e-05 | – | 90 | 493 | 4282 | 177.8 | 196.1 | 600 |
| 22 | 1e-6 | 4 | [6, 6, 12, 13] | 185 | 9.61e-07 | False | False | 1.98e-05 | – | 96 | 529 | 4660 | 191.2 | 210.7 | 600 |
| 23 | 10·floor | 5 | [5, 6, 7, 10, 100] | 640 | 3.86e-06 | True | False | 1.95e-05 | – | 448 | 2216 | 12256 | 752.2 | 839.1 | 600 |
| 24 | 10·floor | 5 | [6, 6, 7, 17, 27] | 315 | 1.51e-05 | False | False | 1.98e-05 | – | 162 | 890 | 6475 | 306.0 | 339.9 | 600 |
| 25 | 1e-6 | 4 | [6, 6, 10, 9] | 155 | 7.07e-07 | False | False | 1.97e-05 | – | 80 | 443 | 4083 | 161.9 | 177.6 | 600 |
| 26 | 1e-6 | 4 | [5, 6, 10, 13] | 170 | 9.71e-07 | False | False | 1.94e-05 | – | 88 | 486 | 4346 | 176.2 | 194.0 | 600 |
| 27 | 1e-6 | 4 | [6, 4, 12, 15] | 185 | 6.54e-07 | False | False | 1.93e-05 | – | 96 | 529 | 4643 | 191.0 | 210.0 | 600 |
| 28 | 1e-6 | 5 | [4, 7, 6, 7, 17] | 205 | 7.70e-07 | False | False | 1.92e-05 | – | 108 | 591 | 4806 | 209.5 | 231.2 | 600 |
| 29 | 1e-6 | 4 | [4, 6, 6, 7] | 115 | 6.18e-07 | False | False | 1.91e-05 | – | 64 | 347 | 3305 | 129.1 | 141.3 | 600 |
| 30 | 10·floor | 5 | [5, 7, 7, 8, 22] | 245 | 1.25e-06 | False | False | 1.9e-05 | – | 124 | 687 | 5596 | 242.4 | 268.1 | 600 |

**Weak heater 128³ at 400× h_RK3, 6c preconditioner, 15 steps planned** — entry status: running (no entry yet)

| step | stop | passes | inner its per pass | exact-L apps in preconditioner | ‖G‖/‖G0‖ | capped | stalled | step err | RK3 ref own err | n_f | n_L | n_Lk | counted t_f | wall t_f | RK3 3M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | pass cap | 10 | [24, 40, 20, 23, 100, 100, 100, 100, 100, 100] | 3535 | 2.24e-06 | True | False | 4.28e-05 | 1e-10 | 1878 | 10116 | 68538 | 3451.3 | 3848.7 | 1200 |
| 2 | 10·floor | 7 | [30, 30, 22, 28, 100, 100, 100] | 2050 | 6.63e-05 | True | False | 5.45e-05 | – | 1078 | 5831 | 34172 | 1921.5 | 2156.7 | 1200 |
| 3 | 10·floor | 7 | [28, 28, 20, 25, 100, 100, 100] | 2005 | 4.96e-05 | True | False | 6.02e-05 | – | 1070 | 5758 | 41881 | 1999.5 | 2226.6 | 1200 |

**Weak heater 128³ at 60× h_RK3, 6c preconditioner, 10 steps planned** — entry status: ok

| step | stop | passes | inner its per pass | exact-L apps in preconditioner | ‖G‖/‖G0‖ | capped | stalled | step err | RK3 ref own err | n_f | n_L | n_Lk | counted t_f | wall t_f | RK3 3M |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1e-6 | 3 | [3, 3, 3] | 45 | 2.64e-07 | False | False | 4.76e-07 | 4.3e-11 | 32 | 165 | 976 | 55.3 | 61.5 | 180 |
| 2 | 1e-6 | 3 | [2, 3, 3] | 40 | 3.74e-07 | False | False | 5.34e-07 | – | 30 | 153 | 870 | 51.1 | 56.6 | 180 |
| 3 | 1e-6 | 3 | [2, 3, 3] | 40 | 3.46e-07 | False | False | 7.6e-07 | – | 30 | 153 | 879 | 51.2 | 57.1 | 180 |
| 4 | 1e-6 | 3 | [2, 3, 3] | 40 | 3.25e-07 | False | False | 8.36e-07 | – | 30 | 153 | 881 | 51.2 | 56.9 | 180 |
| 5 | 1e-6 | 3 | [2, 4, 3] | 45 | 3.91e-07 | False | False | 9.56e-07 | – | 32 | 165 | 993 | 55.5 | 60.9 | 180 |
| 6 | 1e-6 | 3 | [2, 4, 3] | 45 | 3.62e-07 | False | False | 1.03e-06 | – | 32 | 165 | 1002 | 55.6 | 61.3 | 180 |
| 7 | 1e-6 | 3 | [2, 3, 3] | 40 | 3.34e-07 | False | False | 1.12e-06 | – | 30 | 153 | 898 | 51.4 | 56.8 | 180 |
| 8 | 1e-6 | 3 | [2, 4, 3] | 45 | 4.02e-07 | False | False | 1.22e-06 | – | 32 | 165 | 1013 | 55.7 | 62.2 | 180 |
| 9 | 1e-6 | 3 | [2, 4, 3] | 45 | 3.76e-07 | False | False | 1.29e-06 | – | 32 | 165 | 991 | 55.4 | 61.8 | 180 |
| 10 | 1e-6 | 3 | [2, 3, 3] | 40 | 3.87e-07 | False | False | 1.33e-06 | – | 30 | 153 | 892 | 51.3 | 57.1 | 180 |

### A7. Deciding runs v2, new scheme on Taylor–Green 128³ at 20× h_RK3, first 50 of 200 steps (job 25167230, running)
steps 50; stops: 10\u00b7floor 13, 1e-6 37; capped 6; stalled 0; inner-cap hits 7; max inner its 100
passes mean 7.54; counted t_f mean 435.6; wall t_f mean 536.6; RK3 60; err range 3.3e-08–1.55e-07; G/G0 range 7.89e-08–3.43e-05

| step | stop | passes | inner its per pass | ‖G‖/‖G0‖ | floor/‖G0‖ | step err | RK3 ref own err | n_f | n_L | n_Lk | counted t_f | wall t_f |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 10·floor | 7 | [3, 7, 12, 12, 16, 12, 22] | 1.79e-05 | 3.52e-06 | 7.1e-08 | 2.8e-10 | 238 | 1261 | 6390 | 384 | 472 |
| 2 | 1e-6 | 7 | [4, 6, 7, 6, 8, 8, 9] | 6.13e-07 | – | 4.7e-08 | 2e-10 | 140 | 738 | 3639 | 224 | 280 |
| 3 | 10·floor | 7 | [4, 12, 9, 10, 10, 13, 10] | 1.03e-06 | 1.03e-06 | 4.31e-08 | 1.8e-10 | 190 | 1013 | 5082 | 307 | 385 |
| 4 | 1e-6 | 8 | [4, 7, 11, 9, 9, 8, 9, 8] | 9.44e-07 | – | 4.06e-08 | 1.6e-10 | 192 | 1005 | 5038 | 308 | 377 |
| 5 | 1e-6 | 5 | [4, 7, 7, 7, 8] | 7.23e-07 | – | 4.18e-08 | 1.6e-10 | 100 | 523 | 2556 | 159 | 195 |
| 6 | 10·floor | 9 | [4, 8, 12, 9, 100, 11, 12, 12, 49] | 1.57e-06 | 1.56e-06 | 4.32e-08 | 1.5e-10 | 590 | 3158 | 16520 | 962 | 1190 |
| 7 | 1e-6 | 8 | [4, 10, 11, 9, 8, 15, 11, 12] | 3.09e-07 | – | 4.11e-08 | 1.4e-10 | 238 | 1241 | 6059 | 379 | 465 |
| 8 | 1e-6 | 6 | [4, 10, 8, 9, 8, 8] | 5.36e-07 | – | 3.48e-08 | 1.3e-10 | 144 | 747 | 3644 | 229 | 282 |
| 9 | 1e-6 | 6 | [4, 10, 8, 8, 9, 9] | 2.50e-07 | – | 3.3e-08 | 1.3e-10 | 142 | 745 | 3618 | 226 | 278 |
| 10 | 1e-6 | 8 | [3, 7, 9, 14, 8, 34, 13, 13] | 4.72e-07 | – | 3.54e-08 | 3.2e-10 | 294 | 1542 | 7584 | 470 | 576 |
| 11 | 1e-6 | 9 | [3, 19, 100, 11, 13, 9, 10, 9, 12] | 9.19e-07 | – | 4.4e-08 | 3.6e-10 | 528 | 2786 | 14226 | 852 | 1049 |
| 12 | 1e-6 | 8 | [4, 7, 6, 10, 9, 8, 7, 8] | 4.07e-07 | – | 3.89e-08 | 2.6e-10 | 178 | 926 | 4555 | 284 | 348 |
| 13 | 1e-6 | 5 | [4, 6, 6, 7, 11] | 9.36e-07 | – | 3.43e-08 | 2.4e-10 | 98 | 521 | 2625 | 158 | 194 |
| 14 | 1e-6 | 6 | [3, 13, 10, 19, 9, 8] | 3.32e-07 | – | 4.35e-08 | 3e-10 | 178 | 941 | 4856 | 288 | 359 |
| 15 | 10·floor | 5 | [4, 22, 8, 7, 24] | 3.43e-05 | 2.80e-05 | 1.18e-07 | 2.5e-10 | 192 | 1005 | 5009 | 307 | 384 |
| 16 | 1e-6 | 5 | [3, 7, 6, 9, 12] | 4.74e-07 | – | 5.65e-08 | 2.3e-10 | 110 | 578 | 2905 | 177 | 216 |
| 17 | 1e-6 | 9 | [4, 20, 11, 10, 14, 14, 14, 16, 14] | 6.61e-07 | – | 5.47e-08 | 2.2e-10 | 328 | 1741 | 8884 | 530 | 651 |
| 18 | 1e-6 | 6 | [4, 11, 12, 12, 8, 11] | 4.75e-07 | – | 4.67e-08 | 2e-10 | 168 | 886 | 4438 | 270 | 331 |
| 19 | 10·floor | 6 | [4, 6, 7, 10, 11, 14] | 6.26e-06 | 4.11e-06 | 1.55e-07 | 1.9e-10 | 146 | 779 | 3943 | 236 | 290 |
| 20 | 1e-6 | 8 | [4, 15, 10, 8, 11, 9, 9, 10] | 8.63e-07 | – | 1.38e-07 | 2.7e-10 | 226 | 1179 | 5910 | 362 | 448 |
| 21 | 1e-6 | 10 | [4, 13, 10, 12, 9, 8, 7, 8, 8, 6] | 5.42e-07 | – | 9.71e-08 | 2.3e-10 | 258 | 1336 | 6556 | 410 | 512 |
| 22 | 1e-6 | 9 | [4, 9, 6, 8, 8, 8, 8, 8, 8] | 5.14e-07 | – | 9.04e-08 | 2.1e-10 | 202 | 1050 | 5109 | 321 | 394 |
| 23 | 1e-6 | 7 | [4, 9, 6, 8, 9, 9, 9] | 9.44e-07 | – | 8.48e-08 | 2e-10 | 160 | 838 | 4147 | 256 | 314 |
| 24 | 1e-6 | 7 | [3, 10, 6, 8, 8, 8, 10] | 3.93e-07 | – | 8.55e-08 | 2e-10 | 158 | 826 | 4089 | 252 | 310 |
| 25 | 10·floor | 8 | [3, 9, 7, 7, 8, 8, 13, 9] | 2.72e-06 | 1.57e-06 | 8.64e-08 | 2e-10 | 188 | 986 | 4934 | 301 | 374 |
| 26 | 1e-6 | 7 | [4, 14, 100, 13, 16, 14, 100] | 9.11e-07 | – | 8e-08 | 2.6e-10 | 698 | 3756 | 19524 | 1139 | 1402 |
| 27 | 1e-6 | 7 | [4, 13, 7, 8, 7, 100, 11] | 4.07e-07 | – | 7.63e-08 | 2.8e-10 | 426 | 2249 | 11367 | 686 | 842 |
| 28 | 10·floor | 8 | [4, 11, 10, 11, 9, 12, 10, 14] | 3.26e-06 | 1.62e-06 | 1.07e-07 | 2.5e-10 | 236 | 1239 | 6060 | 377 | 465 |
| 29 | 1e-6 | 7 | [4, 11, 8, 9, 10, 11, 8] | 6.32e-07 | – | 8.18e-08 | 2.3e-10 | 178 | 936 | 4589 | 285 | 350 |
| 30 | 1e-6 | 6 | [3, 7, 7, 9, 10, 9] | 4.71e-07 | – | 7.7e-08 | 2.2e-10 | 132 | 695 | 3438 | 211 | 261 |
| 31 | 1e-6 | 9 | [4, 6, 11, 13, 12, 8, 11, 10, 9] | 8.12e-07 | – | 7.26e-08 | 2.1e-10 | 240 | 1268 | 6585 | 389 | 484 |
| 32 | 1e-6 | 7 | [3, 7, 5, 9, 11, 13, 15] | 5.64e-07 | – | 6.85e-08 | 2e-10 | 182 | 960 | 4859 | 293 | 363 |
| 33 | 10·floor | 9 | [3, 7, 9, 13, 17, 14, 8, 25, 25] | 1.10e-06 | 1.00e-06 | 6.58e-08 | 2.2e-10 | 352 | 1845 | 9196 | 564 | 691 |
| 34 | 1e-6 | 10 | [3, 13, 10, 21, 10, 11, 10, 11, 10, 11] | 7.54e-07 | – | 6.58e-08 | 2.1e-10 | 320 | 1678 | 8385 | 513 | 629 |
| 35 | 1e-6 | 7 | [4, 11, 12, 20, 13, 11, 13] | 7.78e-07 | – | 6.32e-08 | 2e-10 | 246 | 1289 | 6376 | 393 | 482 |
| 36 | 1e-6 | 8 | [4, 10, 16, 12, 13, 14, 12, 12] | 4.82e-07 | – | 6.34e-08 | 1.9e-10 | 270 | 1418 | 6970 | 432 | 539 |
| 37 | 1e-6 | 6 | [3, 9, 11, 11, 10, 9] | 9.40e-07 | – | 6.31e-08 | 1.9e-10 | 154 | 812 | 4023 | 247 | 309 |
| 38 | 1e-6 | 9 | [4, 10, 12, 13, 12, 10, 11, 13, 11] | 9.50e-07 | – | 6.07e-08 | 2.6e-10 | 278 | 1461 | 7228 | 445 | 545 |
| 39 | 1e-6 | 10 | [4, 12, 9, 9, 13, 13, 14, 14, 13, 13] | 6.53e-07 | – | 5.86e-08 | 2.5e-10 | 330 | 1733 | 8515 | 527 | 648 |
| 40 | 10·floor | 8 | [4, 16, 10, 12, 9, 8, 10, 15] | 4.63e-06 | 1.55e-06 | 6.55e-08 | 2.6e-10 | 240 | 1268 | 6342 | 386 | 479 |
| 41 | 1e-6 | 7 | [4, 9, 11, 23, 9, 16, 8] | 7.89e-08 | – | 5.94e-08 | 2.2e-10 | 228 | 1206 | 5962 | 366 | 449 |
| 42 | 1e-6 | 8 | [3, 8, 12, 16, 10, 9, 8, 9] | 6.97e-07 | – | 5.82e-08 | 2.1e-10 | 216 | 1139 | 5758 | 348 | 426 |
| 43 | 1e-6 | 7 | [4, 9, 9, 12, 16, 15, 10] | 2.49e-07 | – | 5.57e-08 | 2.1e-10 | 214 | 1132 | 5752 | 345 | 424 |
| 44 | 1e-6 | 10 | [4, 12, 19, 32, 21, 12, 11, 25, 8, 8] | 9.93e-07 | – | 5.45e-08 | 2e-10 | 426 | 2259 | 11787 | 692 | 846 |
| 45 | 10·floor | 9 | [4, 23, 17, 18, 20, 14, 15, 16, 13] | 1.85e-06 | 1.85e-06 | 5.64e-08 | 2e-10 | 392 | 2080 | 10723 | 635 | 780 |
| 46 | 1e-6 | 8 | [4, 100, 26, 23, 38, 10, 11, 15] | 6.79e-07 | – | 5.51e-08 | 1.9e-10 | 616 | 3299 | 17554 | 1008 | 1252 |
| 47 | 10·floor | 8 | [4, 100, 27, 29, 15, 20, 17, 13] | 5.74e-06 | 4.63e-06 | 7.65e-08 | 1.9e-10 | 604 | 3247 | 17430 | 992 | 1213 |
| 48 | 1e-6 | 8 | [4, 22, 24, 13, 14, 17, 17, 18] | 7.26e-07 | – | 7.13e-08 | 1.9e-10 | 356 | 1899 | 10000 | 580 | 710 |
| 49 | 10·floor | 7 | [4, 21, 33, 19, 17, 37, 10] | 1.27e-05 | 1.14e-05 | 1e-07 | 2e-10 | 390 | 2078 | 10922 | 635 | 785 |
| 50 | 10·floor | 8 | [4, 26, 9, 17, 21, 34, 16, 15] | 2.76e-06 | 2.54e-06 | 1.18e-07 | 1.9e-10 | 392 | 2090 | 10957 | 638 | 786 |
