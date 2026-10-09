# The remaining runs (every row of the master table not yet shown)

**Source.** `experiments/E11_overnight_autonomy/report/ALL_RUNS_TABLE.md`, sections 1–3. Checked against `FULL_REPORT.md`, `PENDING_RESULTS.md` and the fetched Track D-6c tables (`results/trackD/d6c_final_20261008/trackD_tables.md`).

**Rows covered here.** 22–80, 87–91, 103–112, 119–144, 147–157c.
**Rows left out (already shown):** 1–21; deciding runs v1 and v2 (92–102, 158–159i); cheap-variant reuse and levers C1–C4 and C6 (81–86, 113–118, 145–146); cheap-variant priority study (160–186p); solve-limit study (187–189j); sound-in-L laptop team (190–225).
Two inclusions on request: the lever-3 rows (119–120, 141–143) are part of C5, and the rows 105–108, 125, 138–140, 144, 147–148 are deciding-run follow-ups D2–D7.

**Conventions.**
- 3D cases sit on the unit periodic box, so Δx = 1/N. h = h_RK3, the RK3 step of the case. M = Δt/h.
- **h per case:** weak heater 128³ 2.3097e-5; weak heater 64³ 9.2677e-5; strong heater 128³ 2.8021e-6; Taylor–Green 64³ 4.0802e-4; Taylor–Green 128³ 1.0200e-4; shocked blast 64³ 4.3337e-3; shocked blast 128³ 1.0115e-3; seeded sound wave 64³ 1.4316e-2; hot conduction bump 64³ h_cond = 3.2305e-8.
- **Error.** Each field is divided by max|u_field| of the reference. Take the RMS over all cells, then the RMS over the 5 fields. There is no mask: the population is every cell.
- **Cost.** "Counted" = n_f + 0.055 n_L + 0.012 n_Lκ, in f units per step. "t_f-wall" = wall time ÷ one f evaluation. RK3 costs 3M per new-scheme step on both measures.
- **Old stop rule S0.** Stop when ‖G‖ ≤ max(1e-6‖G0‖, 10·floor). Known defect: the floor can be ‖G0‖, so steps were accepted at up to 10‖G0‖.
- **Stop counts** are written "by 1e-6 / 10·floor / pass cap".
- **"Production" new scheme** = option-B weights; exact-L SBDF2 predictor (τ_P = 1e-3); chord matrix frozen at u_n with 2 FD products per A·v; heat-only preconditioner (five frozen-κ Jacobi-CG solves at 1e-3, no κ′); FGMRES(10), τ_in = 1e-3; caps of 10 passes and 100 inner iterations.
- **"Earlier scheme"** = slope and top rung frozen at the predictor u^P; 1 f per residual; chord frozen at u^P with 1 FD product per A·v.

---

## 1. First GPU marches, continued (2026-10-06, ORCD L40S)

### 1.1 Taylor–Green marches (rows 22–27)

- **Scheme:** new scheme, production, old rule S0.
- **Compared against:** accumulated RK3 at h. That is ⌈M⌉ substeps per step; at M = 1.5 it is 2 substeps of Δt/2.
- **Why:** the earlier scheme grows by 1.04–1.3 per step here. Does the new one?
- **What it does:** a march. Error vs RK3 and the ratio err_k/err_{k−1} at every step.
- **Criterion:** no growth over the march; every step finite and converged.

| # | case (Δx) | Δt = M·h (abs) | t₀ → T; steps | result (finite / conv / capped; max err; final err; max ratio) | cost per step: counted / t_f-wall (RK3) | verdict |
|---|---|---|---|---|---|---|
| 22 | Taylor–Green 64³ (1/64) | 1h = 4.080e-4 | 1.2000025 → 1.220812; 50 | 50/50/0; 1.11e-9; 7.78e-10; 2.024 | 41.8 / 61.5 (3) | Stable; 14× RK3 counted |
| 23 | Taylor–Green 64³ | 1.5h = 6.120e-4 | → 1.231216; 50 | 50/50/0; 4.11e-9; 3.82e-9; 2.006 | 58.2 / 86.2 (4.5) | Stable; 13× |
| 24 | Taylor–Green 64³ | 2h = 8.160e-4 | → 1.241621; 50 | 50/50/0; 7.22e-9; 6.28e-9; 3.040 | 73.7 / 110.1 (6) | Stable; 12× |
| 25 | Taylor–Green 64³ | 3h = 1.224e-3 | → 1.213467; 10 | 10/10/0; 4.54e-9; 3.86e-9; 1.421 after step 3 | 81.8 / 123.3 (9) | Stable; 9× |
| 26 | Taylor–Green 128³ (1/128) | 1h = 1.020e-4 | 1.2000250 → 1.202167; 20 | 20/20/0; 2.41e-11; 2.33e-11; 2.152 | 25.5 / 31.1 (3) | Stable; 8.5× |
| 27 | Taylor–Green 128³ | 2h = 2.040e-4 | → 1.204309; 20 | 20/20/0; 1.47e-9; 1.29e-9; 5.182 | 55.2 / 67.1 (6) | Stable (the jumps follow RK3's own jumps, row 55) |

### 1.2 Shocked blast marches (rows 28–30)

- **Scheme:** new scheme, production, S0. **Compared against:** accumulated RK3 at h.
- **Why:** find where positivity fails. **What:** a march. **Criterion:** the first negative p or T.

| # | case (Δx) | Δt (abs) | t₀ → T; steps | result (finite / conv / capped / stalled; max err; final err; max ratio) | cost: counted / t_f-wall (RK3) | verdict |
|---|---|---|---|---|---|---|
| 28 | blast 64³ (1/64) | 0.5h = 2.167e-3 | 0.5020681 → 0.6125775; 50 | 50/48/0/2 (steps 22, 44); 2.63e-6; 2.61e-6; 1.340. Min p 6.0e-4, min T 1.0e-3 | 37.6 / 53.0 (1.5) | Finite; no positivity failure; 2 unconverged steps |
| 29 | blast 64³ | 1h = 4.334e-3 | → 0.7230868; 50 | 50/49/0/1 (step 43); 1.14e-5; 1.08e-5; 2.110 (1.145 after step 3) | 56.4 / 80.0 (3) | Finite; 19× RK3 counted |
| 30 | blast 128³ (1/128) | 1h = 1.0115e-3 | 0.5007576 → 0.5118841; 10 | 10/10/0/0; 8.71e-7; 8.71e-7; 1.819 | 41.4 / 49.2 (3) | Finite; 14× |

### 1.3 Earlier scheme as control, τ_P = 1e-3 (rows 31–34)

- **Scheme:** earlier scheme, τ_P = 1e-3, S0, heat-only preconditioner.
- **Compared against:** the new scheme on the same cell (rows 13, 14, 22, 24) and accumulated RK3 at h.
- **Why:** compare the two schemes on identical cells. **What:** a 50-step march. **Criterion:** none recorded.

| # | case | Δt (abs) | t₀ → T; steps | result (earlier: finite / conv / capped; max err; max ratio) | new scheme, same cell | cost: counted / t_f-wall (RK3) | verdict |
|---|---|---|---|---|---|---|---|
| 31 | weak heater 128³ (1/128) | 20h = 4.619e-4 | 0.6000004 → 0.6235593; 50 | 50/50/0; 5.43e-6; 1.826 | max err 1.91e-7 | 56.9 / 63.6 (60) | Finite; error 28× the new scheme's |
| 32 | weak heater 128³ | 30h = 6.929e-4 | → 0.6353388; 50 | 50/46/3 capped (15, 31, 33) + 1 stalled; 5.03e-5; 3.162 | 4.88e-7 | 185.3 / 214.7 (90) | Finite; 100× the new error |
| 33 | Taylor–Green 64³ (1/64) | 1h = 4.080e-4 | 1.2000025 → 1.220812; 50 | 50/50/0; 8.62e-7; 1.975 | 1.11e-9 | 35.2 / 52.4 (3) | Finite; 780× the new error |
| 34 | Taylor–Green 64³ | 2h = 8.160e-4 | → 1.241621; 50 | 50/50/0; 7.17e-6; 1.961 | 7.22e-9 | 67.0 / 104.7 (6) | Finite; about 1000× the new error |

Note: FULL_REPORT §2.12 gives the new scheme's max ratio as 2.244 (20h) and 1.413 (30h). Rows 13–14 give 1.268 and 1.142. These are different measures: over all steps vs after step 3. Not a contradiction.

### 1.4 Linear sound-wave test (rows 35–39)

- **Case:** seeded sound wave 64³ (1/64), 16 cells per wavelength, amplitude 1e-4, κ₀ = 0.
- **Scheme:** new scheme, production, S0.
- **Compared against:** RK3 at h (ratio per step), and the scalar ρ at z = M(−6.2e-5 + 0.3534i).
- **Why:** no growth, and ratios within 2% of ρ. **What:** the amplitude of the k_x = 4 density mode; mean ratio over steps ≥ 3. **Criterion:** ratio within 2% of ρ.

| # | Δt (abs; y) | t₀ → T; steps | result (finite / conv / capped; ratio; ρ; RK3 ratio; inner its per pass) | cost: counted / t_f-wall (RK3) | verdict |
|---|---|---|---|---|---|
| 35 | 1h = 1.432e-2; y = 0.353 | 0 → 0.730; 50 | 50/44/6; 0.99993; 0.9999; 0.99931; 19.6 | 317 / 475 (3) | Matches ρ, but the inner solve already caps at 1h |
| 36 | 2h = 2.863e-2 | 0 → 1.460; 50 | 50/0/50; 0.99981; 0.9998; 0.99862; 78.6 | 1481 / 2306 (6) | Ratios of unconverged iterates |
| 37 | 3h = 4.295e-2 | 0 → 2.190; 50 | 50/0/50; 0.99917; 0.9992; 0.99794; 89.0 | 1861 / 2937 (9) | Unconverged steps |
| 38 | 5h = 7.158e-2 | 0 → 0.787; 10 | 10/0/10; 0.98832; 0.9883; 0.99656; 100 | 2715 / 4239 (15) | Unconverged steps |
| 39 | 10h = 0.1432 | 0; 5 steps, non-finite at step 6 in f(u^P) | 5/0/5; 4.77; 0.8316; 0.99313; 100 | 464 / 734 (30) | **FAILED** (non-finite): past the sound cap |

### 1.5 Conduction-bump test, first version (row 40)

- **Case:** conduction bump 64³ (1/64): gas at rest, T and p = medians of the weak heater 64³, Gaussian bump with peak 4× and σ = 6 cells, κ = 0.216T³.
- **Scheme:** new scheme, production, S0. **Compared against:** accumulated RK3 at h.
- **Why:** test the heat axis. **What:** 50-step marches planned. **Criterion:** finite, converged, ratio → 1.
- **Δt:** 20h / 30h / 50h / 100h with h = 0.2232 (the acoustic step). Absolute: 4.46 / 6.70 / 11.2 / 22.3. The conduction RK3 step was 767.
- **t₀ → T; steps:** t₀ = 0; non-finite at step 4 / 4 / 4 / 3.
- **Result:** every pass hit 100 inner iterations. Max errors 6.06 / 5.95 / 5.86 / 20.7. p and T went negative before the blow-up (at M = 50: min p −5.5, min T −2.0e4).
- **Cost:** counted 487 / 349 / 354 / 285 per step (RK3 60 / 90 / 150 / 300). t_f-wall 735 / 520 / 525 / 420.
- **Verdict: FAILED, and not a heat-axis test.** M was counted from the acoustic step, so the runs sat at acoustic CFL 18–90, far past the sound cap. The heat axis was tested properly later on the hot bump (rows 57–60, 132–133).

### 1.6 Mode-family consistency (row 41)

- **Case:** the march cells of rows 12–30. **Scheme:** scalar model of the new scheme on each case's measured Ritz spectrum, scaled by M. No march.
- **Compared against:** the measured max error ratio after step 3.
- **Why:** is any march growing where the model says ρ ≤ 1? **Criterion:** max ρ ≤ 1.
- **Result:** heaters max ρ 0.99893–0.99973 (measured 1.14–3.01). Taylor–Green 64³ 1.0026–1.0078 (physical growth). Taylor–Green 128³ 1.00003–1.00007. Blast 1.00005–1.00030. Cost n/a.
- **Verdict:** the model predicts ρ ≈ 1. The measured jumps are not growth (row 55).

### 1.7 Cost arms: loose stop S1 and error-estimate stop S2 (rows 42–46)

- **Scheme:** new scheme, production except the stop (S1: ‖G‖ ≤ 2e-2‖G0‖; S2: ‖G‖ ≤ max(0.1·e_est2, floor_S2)) and τ_in = 1e-2.
- **Compared against:** the S0 march on the same cell (rows 13, 14, 17) and RK3 at h.
- **Why:** cost against error. **What:** a 50-step march. **Criterion:** none recorded. All 50/50 finite and converged under their own rule.

| # | case | stop | Δt (abs) | t₀ → T; steps | result (max err; final err; S0 error) | cost: counted / t_f-wall (RK3) | verdict |
|---|---|---|---|---|---|---|---|
| 42 | weak heater 128³ | S1 | 20h = 4.619e-4 | 0.6000004 → 0.6235593; 50 | 1.24e-6; 1.24e-6; S0 1.91e-7 | 14.0 / 16.3 (60) | 4× cheaper than RK3; error 6.5× S0's |
| 43 | weak heater 128³ | S2 | 20h | same; 50 | 1.91e-7 = S0 | 49.3 / 57.7 (60) | S0's error at 76% of S0's cost |
| 44 | weak heater 128³ | S1 | 30h = 6.929e-4 | → 0.6353388; 50 | 2.37e-6; 2.37e-6; S0 4.88e-7 | 16.4 / 18.9 (90) | Cheap; error 5× S0's |
| 45 | weak heater 128³ | S2 | 30h | same; 50 | 4.88e-7; 4.84e-7 = S0 | 67.3 / 78.1 (90) | S0's error at 83% of S0's cost |
| 46 | strong heater 128³ (1/128) | S1 | 20h = 5.604e-5 | 1.1000020 → 1.10286; 50 | 6.54e-7; 6.54e-7; S0 1.75e-9 | 13.7 / 16.2 (60) | Error 374× S0's |

### 1.8 RK3 + split implicit heat, baseline (row 47)

- **Case:** weak heater 128³ (1/128).
- **Scheme:** RK3 + split implicit heat. Strang splitting: conduction(Δt/2), RK3 flow(Δt), conduction(Δt/2). Two-stage SDIRK on the energy row, Jacobi-CG at 1e-6.
- **Δt:** the acoustic step at CFL 0.9, recomputed each step. 3 steps of mean 340h = 7.85e-3.
- **t₀ → T:** t₀ → t₀ + 51 × 20h = t₀ + 2.36e-2.
- **Compared against:** the new scheme with S0 at 20h, 50 steps (row 13), to the same end time. Accumulated RK3 at h is the reference for both.
- **Why:** a yardstick for the heater marches. **What:** one run to the end time. **Criterion:** none recorded.
- **Result:** error at the end 3.017e-4. New scheme 1.912e-7.
- **Cost (total to the end):** counted 14 (new scheme 3234; RK3 3060). t_f-wall 22 (new 3753).
- **Verdict:** split is about 230× cheaper and about 1580× less accurate. No equal-accuracy comparison here.

---

## 2. Order diagnosis: why the order was ≈ 1.8 (2026-10-06 evening; rows 48–60)

Order tests use stop T9 (‖G‖ ≤ 1e-9‖G0‖, cap 50 passes). Background: the gate order test (row 7) gave slopes 1.86 / 1.80 / 1.71 on the weak heater with κ₀/100.

### 2.1 Toy order tests on the laptop (rows 48–49)

| # | case (Δx) | scheme / variant | Δt (abs); t₀ → T; steps | compared against | why / what / criterion | result | cost | verdict |
|---|---|---|---|---|---|---|---|---|
| 48 | 8³ toy (1/8): scalar heat term κ = 0.05T³, γ = 1.4, −0.3 × a central difference, 0.01(ρ−1)² | new scheme, production step, T9 | M = 1, 2, 4, 8 × 2e-4. Global: t₀ → t₀ + 64h (63/31/15/7 steps). One step from t₀ + 8h | RK3 at h/16, Richardson (p = 3) against h/8 | Does the step itself lose order? Global and one-step errors on a smooth f. Pass: global ≥ 3.8, one-step ≥ 4.8 | Global 6.365e-12 / 1.255e-11 / 2.428e-11 / 4.427e-11 (slopes 0.98 / 0.95 / 0.87). One-step 7.089e-13 / 2.560e-12 / 8.471e-12 / 2.489e-11 (slopes 1.85 / 1.73 / 1.55). Reference error ≤ 0.49% of the scheme error | not recorded | **FAIL.** The loss is in the step (f is smooth here) |
| 49 | 8³ toy | new scheme with the slope's J f from FD at c = 1e-5 … 1e-9, from an exact JVP, and with L = 0 | M = 1–8 × 2e-4; the exact slope also at 4–32h, to t₀ + 128h | compensated RK3 at h/16, Richardson (own error ≤ 1.1e-15) | Locate the order loss. Only the slope line changes. Pass: one-step slope ≥ 4.8 | FD errors scale 10× per decade of ε. Exact slope, one-step: 2.31e-14 / 6.19e-13 / 1.65e-11 / 3.96e-10 at 4 / 8 / 16 / 32h (slopes 4.75 / 4.74 / 4.59; global 3.31 / 3.90 / 3.78). Size check: δṄ·‖Ṅ‖·Δt²/8 = 8e-13 predicts the measured 7.1e-13 | not recorded | On the toy the FD slope costs one order; the exact slope restores 4th order. Fix not applied |

### 2.2 GPU job 1 (job 25080449; rows 50–53)

| # | case (Δx) | scheme / variant | Δt (abs); t₀ → T; steps | compared against | why / what / criterion | result | cost | verdict |
|---|---|---|---|---|---|---|---|---|
| 50 | weak heater 128³ with κ₀/100 (1/128) | new, production, T9; slope FD (c = 1e-7) or exact JVP | M = 1, 2, 4, 8 × 2.3097e-5 to t₀ + 64h; M = 8, 16, 32, 64 to t₀ + 512h; one step at M = 1–64 from t₀ + 64h. t₀ = 0.6000004; up to 63 steps | compensated RK3 at h/8, Richardson against h/4 (error 4.4e-12 = 3.2% of the smallest error) | Does the exact slope restore 4th order on the real code? Separate the slope error from other sources | Global FD 1.379e-10 / 5.008e-10 / 1.745e-9 / 5.714e-9 (slopes 1.86 / 1.80 / 1.71); exact identical to 4 digits. M = 8–64: 2.196e-8 / 8.722e-8 / 3.940e-7 / 1.628e-6 (1.99 / 2.18 / 2.05). One-step slopes 2.31 / 3.04 / 3.04 / 2.43 / 2.91 / 2.67. Capped at 32× / 64×: FD 8 and 7 steps, exact 2 and 1. max\|x\| grows 0.70 → 1.84 at 64× | not recorded | The slope is not the limit on the real case |
| 51 | Taylor–Green 128³ (1/128), original κ | as row 50 | M = 1, 2, 4, 8 × 1.02e-4; t₀ = 1.2000250 → t₀ + 64h; one step from t₀ + 8h | compensated RK3 at h/8, Richardson (error 1.4e-11) | as row 50 | Global FD 3.310e-10 / 1.156e-9 / 2.638e-9 / 7.357e-9 (1.80 / 1.19 / 1.48); exact 3.293e-10 … 7.352e-9. One-step slopes 3.23 / 2.75 / 2.96. max\|x\| = 1.16 already at M = 1 | not recorded | Cannot settle the order: the whole ladder is stiff |
| 52 | weak heater 128³, original κ | new, production, S0; slope FD, exact JVP, or central (c = 1e-5) | 10h / 20h / 30h = 2.310e-4 / 4.619e-4 / 6.929e-4; one step from t₀ | RK3 at h from the same u_n (own error 5.2e-12 / 2.2e-11 / 3.7e-11) | Does the slope choice change the answer or the cost? Cost split by element, t_f = 44.29 ms. No criterion | Errors 3.822e-9 / 2.155e-8 / 1.255e-7, equal to 4 digits for every slope. 2 / 3 / 3 passes. Chord products are 56–67% of every step. One residual: 2.06 t_f (FD), 3.87 (exact), 3.10 (central) | t_f-wall per step: FD 38.1 / 73.3 / 85.0; exact 44.1 / 80.4 / 92.5; central 41.5 / 77.0 / 88.9 (RK3 30 / 60 / 90) | Same answer. Exact costs +9–16%, central +5–9% |
| 53 | weak and strong heater 128³; Taylor–Green 128³; blast 64³ and 128³ | FD product, c = 1e-7 | A built at 20h (heaters), 1h (others); no march | AD (stable WENO tangent) | Redesigned gate: J_FD f vs J_AD f along v = f/‖f‖. Pass: ≤ 1e-6 | Along f: 7.80e-7 / 5.35e-7 / 1.79e-5 / 1.14e-6 / 9.77e-7 (pass / pass / fail / marginal fail / pass). Worst additivity of A: 2.89e-3 / 2.09e-4 / 7.54e-6 / 1.51e-1 / 1.24e-1 | n/a | Accurate along f on the heaters and the blast 128³. Random-direction products strongly non-additive |

### 2.3 GPU job 2 (job 25091103; rows 54–60)

| # | case (Δx) | scheme / variant | Δt (abs); t₀ → T; steps | compared against | why / what / criterion | result | cost | verdict |
|---|---|---|---|---|---|---|---|---|
| 54 | weak heater 128³, κ₀/100; limiters on and off | RK3 alone at Δt = Mh; new scheme (FD slope, T9) with limiters off | M = 1, 2, 4, 8 × 2.3097e-5, t₀ → t₀ + 64h; one RK3 step at M = 1–64 from t₀ + 64h | Kahan-summed RK3 at h/16; compensated RK3 h/8 Richardson against h/4 (the two references differ by 9.0e-13) | Is RK3 itself 3rd order here? Are the limiters the cause? No criterion | RK3 global 4.203e-11 / 1.857e-10 / 6.861e-10 / 2.888e-9 (slopes 2.14 / 1.89 / 2.07). RK3 one-step slopes 1.77 / 2.38 / 1.22 / 4.78 / 3.31 / 2.31 (smooth f gives 4). New scheme with limiters off: equal to limiters on to 3–4 digits | not recorded | **RK3 is order ≈ 2: f is not smooth in time.** Limiters are not the cause |
| 55 | Taylor–Green 128³ | new, production except stop 1e-9 (cap 50); run twice | 2h = 2.04e-4; 1.2000250 → t₀ + 51Δt = 1.210429; 50 | accumulated RK3 at h; RK3's own error (RK3 at h vs compensated RK3 h/4 Richardson against h/2) | Is the 5.2 jump of row 27 an instability? Error ratio vs RK3's own ratio | The two runs agree to 1e-18. Each jump in the scheme's error (3.29, 5.06, 2.89) coincides with a jump in RK3's own error (3.26, 2.08, 11.0). Late ratios 0.96–0.98. No capped step. Final G/G0 3.4e-10 – 7.3e-10 | not recorded | Not an instability: the jumps are non-smooth events in f |
| 56 | seeded waves 64³, 16 and 4 cells per wavelength | new, production; chord products AD (jax.jvp at u_n) or FD | y = 0.35, 0.7, 1.5, 3 (Δt = (y/y₁)·1.4316e-2; y₁ = 0.353 / 1.265); t₀ = 0; 20 steps | accumulated RK3 at h; FD cells at y = 1.5 and 3 from rows 68–70 | Does an exact chord lift the sound cap? No criterion | 16 cells: y = 0.35 both unconverged (ratio 0.99993); y = 0.7 AD 19 stalled steps (ratio 0.814–3.308), FD 20 capped; y = 1.5 AD non-finite after 7 steps; y = 3 both non-finite. 4 cells: y = 0.35 both ok (0.939–0.963); y ≥ 0.7 capped or stalled; y = 3 non-finite | not recorded | The cap does not move. AD makes it worse at y = 0.7–1.5 |
| 57 | hot conduction bump 64³ (1/64): T_bg = 0.392556, p = 6e-4, peak 4T_bg, σ = 6 cells, κ = 0.216T³ | new, production, S0 | 20h_cond = 6.46e-7 (z_L = −45.3); 0 → 3.30e-5; 50 | accumulated RK3 at h_cond (own error peak 1.4e-7) | Test the heat axis on a conduction-limited state. Criterion: stable and converged | Error step 1 1.40e-4, step 50 5.71e-7. Ratios steps 2–6: 0.26 → 0.81. Max ratio steps 5–50: 0.977. 0 capped. Passes mean 3.8, max 9 | not recorded | Stable; error decays |
| 58 | hot bump | same | 30h_cond = 9.69e-7 (z_L = −68.0); 0 → 4.94e-5; 50 | RK3 at h_cond (own error 8.3e-8) | same | Step 1 2.07e-4, step 50 1.03e-6; max ratio 0.978; 0 capped; passes 4.0 / 10 | not recorded | Stable |
| 59 | hot bump | same | 50h_cond = 1.62e-6 (z_L = −113.3); 0 → 8.24e-5; 50 | RK3 at h_cond (own error 4.0e-8) | same | Step 1 2.94e-4, step 50 1.98e-6; max ratio 0.978; 1 capped (step 1, pass cap); passes 4.7 / 10 | not recorded | Stable; one unconverged start step |
| 60 | hot bump | same | 100h_cond = 3.23e-6 (z_L = −226.7); 0 → 1.65e-4; 50 | RK3 at h_cond (own error 1.6e-8) | same | Step 1 4.59e-4, step 50 4.35e-6; max ratio 0.979; 2 capped (steps 1–2); min p 2.33e-4 | not recorded | Stable to z_L = −227; two unconverged start steps |

Small wording issue: row 54 prints the RK3 one-step slopes as "1.77 … 4.78". The full list (FULL_REPORT §3.6) has a minimum of 1.22.

---

## 3. Sound in L, laptop parts B, C and E (2026-10-06; rows 61–67)

"Sound in L" means L = L_heat + L_ac, with L_ac the acoustic operator at zero velocity (6th-order central D). So z_L = x_h + i·y_ac, and N keeps only convection plus WENO dissipation.

| # | case (Δx) | scheme / settings | Δt; T; steps | compared against | why / what / criterion | result | cost | verdict |
|---|---|---|---|---|---|---|---|---|
| 61 | Scalar model (part B): z_L = x_h + i·y_ac, x_h ∈ [−100, 0], y_ac ∈ [0, 100], \|z_N\| ≤ 3, both signs of Im z_N | new scheme with complex z_L, option B | folded into z; no march | none (scalar). Schur–Cohn matched the roots to 7e-15 | Does sound in L keep ρ ≤ 1 and Re μ > 0 for \|z_N\| ≤ 2? Maps of ρ, Schur–Cohn margins, Re μ | Same-sign z_N: max ρ 1.0000, min Re μ 0.500. Opposite sign (sound against the flow), \|z_N\| ≤ 2: max ρ 2.099 (0.18% of cells), min Re μ 0.105; \|z_N\| ≤ 3: 6.18. Mach-0.3 Doppler point: ρ 1.00134 / 1.0378 / 1.172 at y = 1 / 2 / 3. With x_h ≤ −2 nothing is unstable. WENO dissipation in N makes Re μ ≤ 0 from acoustic CFL 8.28 | n/a | **No:** ρ > 1 for sound against a flow with weak heat |
| 62 | Acoustic factor (part C1–C3, C5): 1D, uniform and heater-like backgrounds, N = 64, 128, 256 | elimination solve of (I − θΔtL): eliminate m and δρ, then Jacobi-CG on S δE | θ·CFL_ac = 1, 5, 20, 50; no march | direct 3N × 3N solve; production heat-only factor (cost) | An exact, cheap factor solve. 60 configurations; must match the direct solve | Spectrum ±icσ₆/Δx to 1.9e-14. All 60 configurations match direct to ≤ 3.5e-13. The non-symmetrised heat form makes S indefinite (CG fails) | 287–300 L_κ units per factor vs 75–114 for the heat-only factor (2.6–4×) | Pass: exact, at 2.6–4× the heat-only factor |
| 63 | 1D prototype (part C4): wave at rest, N = 64 (1/64), amplitude 1e-4, 16 cells per wavelength | sound-in-L step, option B, full WENO5-Z residual, production norm, S0 | y = 0.35 / 0.7 / 1.0 / 1.5 / 2.0 (acoustic CFL 0.89 / 1.78 / 2.55 / 3.82 / 5.09); t₀ = 0; 20 steps | linear prediction (3×3 symbols); \|R(iy)\| | Stable marches with flat inner iterations? Ratio vs prediction | Ratios 0.99994 / 0.99983 / 0.99945 (\|R\| 1.00000 / 0.99995 / 0.99962). Capped steps 15 / 20 / 20. y = 1.5 non-finite at step 13. y = 2 grew 1e4× in 5 steps. Inner its per pass 39–100 | not recorded | **FAIL:** unstable from y = 1.5; inner iterations not flat |
| 64 | 1D wave against a Mach-0.3 flow | as row 63, linear weights | y = 0.7 / 1 / 1.5 / 2 / 3.5; 20 steps | linear prediction | Measure the counter-flow growth | Growth 1.00010 / 1.00113 / 1.00975 / 1.0347 / 1.2323, equal to the prediction to 4–5 digits | not recorded | Counter-flow instability confirmed: it is the scheme, not the solver |
| 65 | 1D entropy spot in Mach 0.3, N = 128 (1/128) | as row 63 (WENO5-Z and linear weights) | convective CFL 0.5, 1, 2; 20 steps | linear prediction | as row 63 | WENO5-Z: non-finite at steps 19 / 10 / 7. S0 accepted G/G0 up to 5.5 (10·floor defect). Linear weights: 20 steps at CFL 0.5 and 1. **Incident:** the first run reported "ok" for non-finite marches; rerun, superseded | not recorded | **FAIL** with WENO5-Z |
| 66 | Fix 1, velocity in L (part E): scalar; 1D Mach-0.3 waves and spot; factor tests at Mach 0.05 / 0.3 / 0.9, N = 256 | L = full Euler flux Jacobian at the local velocity (+ heat); block FGMRES preconditioned by the at-rest elimination | θ·CFL_ac 1–50; y = 0.35–18; 1D marches of 20 steps | at-rest factor (cost); linear prediction | Remove ρ > 1 against a flow. Criterion: max ρ ≤ 1 | max ρ = 1 + 4e-16. 1D counter-flow wave at y = 2 now decays at 0.99762 (before 1.0347). Dissipation limit 8.3/(1 + Ma) acoustic CFL | Factor: 2–5× the at-rest factor at low Mach, θ·CFL ≤ 5; ≈ 20× at Mach 0.3, θ·CFL 5; ≈ 60× at θ·CFL 20; no convergence at Mach 0.9, θ·CFL ≥ 5 (later traced to the restart, row 218) | Removes the instability; the factor is expensive. Kept as the high-Mach route |
| 67 | Fix 2, re-derived weights (part E): scalar box; 1D waves | relaxed weights (orders [4, 3, 2, 1]) | y = 1–10; 1D marches of 20 steps | option B | Global search: joint 4th-order conditions, W_d < 0, no pole, ρ ≤ 1 on the target | Full target (whole Doppler line): no admissible set. Relaxed (\|z_N\| ≤ 2): max ρ = 1 − 1.4e-14 (option B 2.106); min Re μ 0.29 (0.105); inner limit acoustic CFL 15.6 (8.3); 1D counter-flow 0.99912 at y = 1, 0.9713 at y = 2. **Incident:** the first search returned an inadmissible optimum; redone with a hard barrier | n/a | The relaxed set is the sound-in-L candidate. Not run on the GPU |

Number check: the option-B maximum ρ appears as 2.099 (row 61), 2.106 (row 67) and 2.10567 (row 192, a later optimiser). These are a coarse-grid value and refined values of the same quantity. The table already flags it.

---

## 4. The sound cap measured on the GPU (2026-10-06 evening; rows 68–79)

Seeded sound wave 64³ (1/64), gas at rest with Taylor–Green 64³ means, κ₀ = 0, amplitude 1e-4. h = 1.4316e-2 = 0.9Δx/c_max. y = M·y₁ with y₁ = 0.35337 (16 cells per wavelength), 0.70541 (8), 1.26540 (4).

### 4.1 The cap on seeded waves, part A1 (chain 25088263 → 25088314; rows 68–70)

- **Scheme:** new scheme, production, S0. **Compared against:** accumulated RK3 at h.
- **Why:** measure the solver cap in Δt. **What:** a grid of y from 0.05 to 5, 20 steps each, t₀ = 0.
- **Criterion:** a cell fails at > 50 inner iterations, a cap hit, or a non-finite state. Cost not recorded.

| # | wave | cap (last pass → first fail) | acoustic CFL at cap | first > 50 inner its | first non-finite | other | verdict |
|---|---|---|---|---|---|---|---|
| 68 | 16 cells | y = 0.2 → 0.3 | 0.51 → 0.76 | y = 0.3 (15 of 20 steps at 0.5) | y = 2 (CFL 5.1) | capped marches stay damped: y = 1.5 ratio 0.995 (RK3 0.998) | Cap at Δt ≈ 0.85–1.4h |
| 69 | 8 cells | y = 0.5 → 1 | 0.64 → 1.28 | y = 1 | y = 3.5 (CFL 4.5) | y = 3: ratio 0.887 (RK3 0.960) | Same cap |
| 70 | 4 cells | y = 0.1 → 0.2 | 0.07 → 0.14 (outer stalls, contraction ≈ 0.56 per pass) | y = 1.5 (CFL 1.07) | y = 2.5 | — | The cap is set by the grid's fastest diagonal sound mode, not the seeded wave |

### 4.2 Taylor–Green 64³ beyond 3h, part A2 (rows 71–74)

- **Scheme:** new scheme, production, S0. **Compared against:** accumulated RK3 at h.
- **Why:** does Taylor–Green cap like the waves? **What:** 10-step march from t₀ = 1.2000025. **Criterion:** none recorded. Cost not recorded.

| # | Δt (abs) | T; steps | passes per step | max inner its | capped | largest final G/G0 | error at step 10 | verdict |
|---|---|---|---|---|---|---|---|---|
| 71 | 2h = 8.16e-4 | 1.208979; 10 | 3 | 5 | 0 | 2.3e-7 | 1.1e-9 | No cap |
| 72 | 3h = 1.224e-3 | 1.213467; 10 | 3–5 | 8 | 0 | 7.2e-7 | 3.9e-9 | No cap |
| 73 | 4h = 1.632e-3 | 1.217955; 10 | 4–6 | 10 | 0 | 8.2e-7 | 1.0e-8 | No cap |
| 74 | 6h = 2.448e-3 | 1.226932; 10 | 5–10 | 36 | 0 | 3.0e-5 (step 10 accepted by 10·floor after 10 passes) | 6.1e-8 | No cap, but the last step is unconverged |

### 4.3 Acoustic extremes re-measured, part A3 (row 75)

- **Case:** all states, including the waves and the first conduction bump. **Method:** 40-vector Arnoldi on h(J − L) with mode location, at 1h. No march.
- **Compared against:** the earlier gate values (reproduced to 5e-10). **Why:** explain why the cap follows Δt.
- **Result:** largest \|Im\| per h: Taylor–Green 64³ 0.078; Taylor–Green 128³ 0.040; blast 64³ 0.247; blast 128³ 0.124; weak heater 128³ 0.0046; strong heater 128³ 0.00076; bump 1.44; waves 1.90 / 1.87 / 1.82. Ritz residuals 2–28%. The largest \|Re\| is a 2-cell checkerboard in every state.
- **Verdict:** a diagonal sound mode at \|Im\| ≈ 1.9 per h sets the cap: 2√2/1.9 ≈ 1.5. The exact value was later found to be 2.45 (row 194).

### 4.4 Earlier vs new scheme on waves, the O arm (job 25091819; rows 76–78)

- **Scheme:** new scheme, production; earlier scheme, "fair" (τ_P = 1e-6); both S0.
- **Compared against:** each scheme's scalar ρ(iy). **Why:** show the earlier scheme's growth and the new scheme's damping.
- **What:** both schemes on the same cells, y = 0.5–2.5, t₀ = 0, 20 steps. Mean ratio over steps 3–20. **Criterion:** none recorded. Cost not recorded.

| # | wave | earlier scheme | new scheme | verdict |
|---|---|---|---|---|
| 76 | 16 cells | 4.45 (non-finite after 19) / 2.16 (12) / 547 (4) / 7.80 (5) / 3.46 (5) at y = 0.5 / 1 / 1.5 / 2 / 2.5. Its ρ: 1.0006 / 1.0393 / 1.3322 / 1.9200 / 2.7033 | 0.9999 [12 capped] / 0.9994 [18] / 0.9950 [18] / 3.27, non-finite after 7 / 3.61 after 6. Its ρ: 1.0000 / 0.9995 / 0.9953 / 0.9789 / 0.9445 | Earlier grows as its ρ predicts. New follows ρ, but on capped steps |
| 77 | 8 cells | non-finite from y = 1.5 | 0.9973 / 0.9943 / 0.9880 / 0.9707 / 0.9361 (11–18 capped) | As row 76 |
| 78 | 4 cells | within 1% of the new scheme to y = 1; at y = 2 grows 1.397 per step | at y = 2 grows 1.444 per step vs its ρ 0.847 | The 1.44 was solver pollution (resolved in row 105) |

### 4.5 Floored-norm arm (job 25091872; row 79)

- **Scheme:** new and earlier as rows 76–78, with the momentum scale floored at ρ̄c̄ = 1.0178 (stop test, FGMRES scaling and logged ratios).
- **Δt:** as rows 76–78, plus y = 3, 4, 5. t₀ = 0; 20 steps. **Compared against:** the production-norm arms.
- **Why:** is the norm what drives the cap? **Criterion:** none recorded. Cost not recorded.
- **Result:** inner iterations and cap counts essentially unchanged. One cell changed: new scheme, 16 cells, y = 2: 0.9786 over 20 capped steps (production norm: non-finite at step 7; ρ 0.9789). Earlier scheme, 16 cells, y = 0.5: 11.8, 20 steps finite.
- **Verdict:** the norm is not the driver.

---

## 5. Reuse study rows outside C1 (rows 80, 87)

| # | case | scheme | Δt; steps | compared against | why / what / criterion | result | cost | verdict |
|---|---|---|---|---|---|---|---|---|
| 80 | 8³ toy (1/8), laptop | base step and every reuse variant (items 1–5) | 20h and 2h with h = 2e-4; 3 steps | the base step | Check bookkeeping and the answer. Spec check \|u − u_B\|/\|u_B\| ≤ 10τ | Gate identities pass (item 1: 9.6e-17; item 2: 2.4e-12). At 2h every item-2 variant passes the spec check, but its error is 9–10× the base's (items 1+2: error ratio 10.09). At 20h error ratios ≤ 1.03 | items 1+2: 12.0 f per step | The spec check is too lenient (it divides by \|u\|). This led to the error-relative answer check |
| 87 | not recorded | not recorded | not run | n/a | planned reuse rerun (job 25093103) | **CANCELLED before it started**; no entries | n/a | Cancelled; no reason recorded beyond that |

---

## 6. Stability follow-ups on the GPU (2026-10-06 night; rows 88–91)

### 6.1 Strong heater at 90× (rows 88–90)

- **Case:** strong heater 128³ (1/128). Same start as the 30× march.
- **Δt:** 90h = 2.5219e-4 (max\|z_N\| ≈ 0.084, max\|z_L\| ≈ 99).
- **t₀ → T:** 1.1000020 → t₀ + 51Δt = 1.112864; 50 steps.
- **Compared against:** accumulated RK3 at h (90 substeps per step; own error 7.3e-13 at step 1). RK3 costs 270 per step.
- **Why:** stability, accuracy and cost at a large M (user request). **What:** a march; t_f = 43.17 ms. **Criterion:** none recorded.

| # | scheme / stop | result | cost per step | verdict |
|---|---|---|---|---|
| 88 | new, production, S0, τ_in 1e-3 | 50/50, all by 1e-6, 3 passes each. Max final G/G0 1.7e-7. Error step 1 6.22e-9, step 50 7.27e-8. Late ratio 1.010. Inner its mean 22.7, max 97 | counted 252.5 (n_f 159.6, n_L 566.7, n_Lκ 5138); t_f-wall 293.0 (steps 1–10: 275.0). RK3 270. Wall breakdown: chord products 204.4, preconditioner CG 67.9 | Stable and converged; about RK3's cost (0.94× counted, 1.09× wall). The high inner counts led to the κ′ fix (row 122) |
| 89 | new, S2, τ_in 1e-3 | every step hit the 10-pass cap: the S2 threshold sits below the residual floor (≈ 2e-8 relative) | not recorded | **Stop-rule defect:** S2 can never stop here |
| 90 | new, S1 (2e-2), τ_in 1e-3 | error at step 50 6.3e-6 (87× S0's) | 28 per step; measure not stated in the log (consistent with counted) | 0.10× RK3; error 87× S0's |

### 6.2 Earlier scheme, fair control, τ_P = 1e-6 (row 91)

- **Cells:** weak heater 128³ at 20h (4.619e-4) and 30h (6.929e-4); Taylor–Green 64³ at 1h (4.080e-4) and 2h (8.160e-4). 50 steps each.
- **Scheme:** earlier scheme, τ_P = 1e-6, S0. **Compared against:** the new scheme on the same cells (rows 13, 14, 22, 24).
- **Why:** a fair side-by-side (the earlier scheme not handicapped by a loose predictor). **Criterion:** none.
- **Result:** recorded as done ("results/fair_control" on ORCD). **No result file or summary on the laptop.** The 2026-10-08 fetch did not retrieve it either. Cost not recorded.
- **Verdict:** none possible.

---

## 7. The at-rest blocker, the GPU pilot and the frozen-weight residual (2026-10-06 night → 10-07; rows 103–112)

### 7.1 At-rest blocker, part F (laptop; row 103)

- **Cells (12, 1D):** wave at rest y = 0.35, 1, 2, 3.5, 7, 18; counter-flow Mach 0.3 y = 1, 2, 3.5 (Δx = 1/64); entropy spot at convective CFL 0.5, 1, 2 (Δx = 1/128).
- **Scheme:** sound-in-L step, relaxed weights, old rule S0. 16 combinations of chord, norm and residual variants.
- **Δt:** acoustic CFL = 2.55y (0.89–45.8); spot acoustic CFL 1.67 / 3.33 / 6.67. t₀ = 0; 20 steps; 240 s wall limit per cell.
- **Compared against:** linear prediction; RK3 with full WENO5-Z at acoustic CFL 0.4.
- **Why:** remove the at-rest WENO5-Z blocker. **Criterion:** pass = 20 finite steps, no capped step, ratio within 2%.
- **Result (cells passed of 12):** FD chord at c = 1e-7 / 1e-5 / 1e-4 (± floored norm): 0. Frozen-weight product: 0 (1 with floor). Linear-flux A: 2 (3). G frozen at u_n: 7. **G frozen at u_n + floored norm: 8.** G frozen at u^P: 6 / 7. G linearised about u^P: 6 / 6.
  - The old rule accepted G/G0 up to 7.4.
  - Freezing at u_n moves the answer by 0.7–5.7% of the scheme's own error. FULL_REPORT §8.1 still says 2–15%. That figure could not be reproduced and was corrected in row 190 (all forms: 0.2–18%).
  - **Incident:** the agent deleted its own smoke output (regenerated).
- **Cost:** not recorded.
- **Verdict:** the blocker is in G (WENO5-Z near flat states). Freezing the weights inside G works.

### 7.2 Sound-in-L GPU pilot code on a laptop toy, not submitted (row 104)

- **Case:** 16³ Euler WENO5-Z toy (Lax–Friedrichs split, ε = 1e-30) plus the production heat term (Δx = 1/16).
- **Scheme:** pilot step: L = heat + L_ac, elimination preconditioner, relaxed weights, residual linearised about u^P with frozen weights, floored norm. Production step as control.
- **Δt:** wave at y = 1, 2, 3.5; driver at M = 20 (acoustic CFL 6) and 60 (CFL 18). t₀ = 0; short marches.
- **Compared against:** production step; \|R(iy)\|. **Why:** plumbing test before any GPU run. **Criterion:** pass/fail.
- **Result:** L_ac vs numpy 7e-17; elimination vs dense 2.1e-14. y = 2: production NaN; pilot passes in 15–16 iterations (ratio 0.98877 vs 0.98916). y = 3.5: all fail. M = 20: control capped every pass (step-1 error 2.8e-3); pilot 2 passes, 0 capped (4.0e-6). M = 60: capped. Cost not recorded.
- **Verdict:** the code works on the toy. Not submitted: the user puts sound in L last.

### 7.3 Sound cap with raised caps, part A2 (job 25106388 → 25119311; rows 105–107)

- **Scheme:** new scheme, production except caps of 50 passes / 300 inner iterations and FGMRES(30). Diagnostic only; S0 tolerances unchanged.
- **Compared against:** scalar ρ at z = M·z₁ (z₁ = the Ritz value nearest the seeded mode); RK3 ratio.
- **Why:** is the wave damping real? Resolve the 4-cell "1.44". **What:** ratios over converged steps only, t₀ = 0, 20 steps. **Criterion:** match ρ on converged steps. Cost not recorded.

| # | wave (z₁) | M range (y range) | measured ratio (converged steps) vs ρ | verdict |
|---|---|---|---|---|
| 105 | 4 cells (−0.156 + 1.265i) | M = 0.395–1.581 (y = 0.5–2) | y = 0.5: 0.9329 (17) vs 0.9404; y = 1: 0.8554 (12) vs 0.8861; y = 1.5: 0.8425 (5) vs 0.8412; y = 2: **0.8059 (2) vs 0.8051**. Under production caps at y = 2, 0 of 20 steps converged; stalled steps inject non-seeded x-modes that outgrow the seeded mode 1.4–12× | Damping real on converged steps. The 1.44 was solver pollution. Only 1–17 converged steps per cell |
| 106 | 8 cells (−0.0039 + 0.705i) | M = 1.418–4.253 (y = 1–3) | y = 1 / 2 / 3: 0.9943 (11) / 0.9707 (5) / 0.8847 (1) vs 0.9941 / 0.9702 / 0.8862 | Real |
| 107 | 16 cells (−0.00006 + 0.353i) | M = 1.415–5.660 (y = 0.5–2) | 0.9999 / 0.9994 / 0.9950 / 0.9787 (6 steps; 20 steps finite) = ρ to 4 digits. Majority onset of > 50 inner its at M ≈ 1.42 (2.77 for 4 cells) | Real; cap onset at M ≈ 1.42 |

Note: the 4-cell y = 1 cell matches ρ only to 3.5% (0.8554 vs 0.8861). The other cells match to 0.1–0.5%.

### 7.4 Are the deciding cells past 2√2? Part A2.5 (row 108)

- **Cases:** Taylor–Green 128³; blast 64³ and 128³. **Method:** 40-vector Arnoldi on h(J − L) from random and checkerboard starts, plus the direct acoustic CFL of h. No march.
- **Compared against:** prediction from the wave states' \|Im\| (0.032 / 0.22 / 0.11 predicted vs 0.040 / 0.247 / 0.124 measured; agree within 10–25%).
- **Why:** do the deciding runs sit past y = 2√2 = 2.83? **Criterion:** y_max = M·max\|Im\| vs 2.83.
- **Result:** largest \|Im\| 0.0401 / 0.247 / 0.124. y_max: Taylor–Green 128³ 0.80 (20×), 1.20 (30×); blast 64³ 1.24 (5×), 2.47 (10×, 87% of the limit); blast 128³ 0.62 (5×), 1.24 (10×). Cost n/a.
- **Verdict:** no deciding cell is past 2√2. The Taylor–Green stall is not acoustic.

### 7.5 Frozen-weight residual, part G (laptop; rows 109–111)

| # | case (Δx) | scheme / settings | Δt; T; steps | compared against | why / what / criterion | result | cost | verdict |
|---|---|---|---|---|---|---|---|---|
| 109 | 1D: rest wave y = 1, 2; counter-flow y = 1, 2; spot convective CFL 1 | sound-in-L step (relaxed, floored norm) with three residual forms; tight solve (τ_in 1e-9, stop 1e-8, floor clause off, 15 passes); predictors τ_P 1e-3, 1e-6, u^P = u_n | as those y / CFL; t₀ = 0; 1 step | fine RK3 from the same u_n | Does the answer depend on the predictor? Largest pairwise difference ÷ one-step error | Frozen at u_n: 1.0e-6 / 8.0e-8 / 4.7e-7 / 2.0e-8 / 9.0e-8. Linearised about u^P: 0.170 / 9.8e-3 / 2.3e-2 / 3.9e-3 / 2.5e-2. Full residual: 3.7e-6 / 1.6e-2 (not converged) / 1.7e-7 / 1.73 (not converged) / 3.2e-3 (not converged) | not recorded | Frozen at u_n is predictor-free. Linearised leaks 0.4–17% |
| 110 | 1D smooth wave (amplitude 1e-2, N = 64); entropy spot (amplitude 0.2, Mach 0.3, N = 128) | as row 109 | M = 1, 2, 4, 8 × h (acoustic CFL 0.5 / convective CFL 0.125); t₀ = 0 → 64h | RK3 at CFL 0.1 with full WENO5-Z (own error 1.75e-6 wave, 1.3e-8 spot) | Do the frozen forms keep 4th order? Slopes ≈ 4 | Wave slopes: full 1.69 / 4.19 / 4.14; frozen at u_n 1.90 / 4.14 / 4.15; linearised 2.13 / 4.05 / 3.94. Spot: full 3.98 / 3.97 / non-finite at M = 8; frozen at u_n 2.41 / 3.95 / 3.88 (M = 1 error 1.27e-6 = 3× the full residual's); linearised 3.55 / 3.94 / 3.88 | not recorded | Frozen forms are 4th order for M ≥ 2. The u_n lag shows at M = 1 (first order as Δt → 0) |
| 111 | standalone JAX-Fluids WENO5Z (laptop copy); 64×2×2 toy (1/64) | wrapper that captures the weights at u_n and reuses them (the "frozen primal") | rest y = 1, 2, 3.5; counter-flow y = 2; 5-step marches | original method; the 1D frozen step | A faithful, linear, recompile-free frozen flux. Max differences | Capture vs original 6.7e-16; linearity 1.9e-16; JIT cache 1/1. Pilot vs 1D step 5.4e-10 / 1.2e-9 of the step change. Rest y = 3.5: full residual NaN at step 3, linearised capped every pass, frozen passes. Flag: at rest y = 2 the pilot needs 10 passes vs 3 in 1D | not recorded | Verified on the laptop copy only. It failed on ORCD (row 112) |

### 7.6 Frozen-weight residual on the GPU, first job, part H (job 25112506; row 112)

- **Case:** Taylor–Green 128³ (1/128); blast 64³ conditional.
- **Scheme:** new, production vs G with weights frozen at u_n (only G changed).
- **Δt:** 20h = 2.04e-3 (blast 5h); 10 steps planned. **Compared against:** RK3 at Δt/⌈M⌉ (one-step error).
- **Why:** is the Taylor–Green stall in G? **Criterion:** the frozen arm meets 1e-6 on ≥ 8 of 10 steps.
- **Result: FAILED, no data.** The job ran 35 s, exit 0, status=error at the first call: AttributeError "'WENO5Z' object has no attribute 'weno5z'". The lane's JAX-Fluids differs from the laptop copy. Blast not run (condition). **Deploy incident:** CRLF line endings, caught by the deploy guard.
  - Laptop smoke (64×2×2, M = 20, 2 steps): production accepted by 10·floor at 2.8e-4 and 1.0e-2; frozen met 1e-6 in 3 passes.
- **Cost:** 35 s wall.
- **Verdict:** failed (library mismatch). Rerun as job 25166741 (rows 147–148).

---

## 8. Cost levers not yet shown (2026-10-07; rows 119–125)

### 8.1 Lever 3 and lever 3T, failed attempts (rows 119–121)

| # | job | cells | scheme | Δt | why | result | verdict |
|---|---|---|---|---|---|---|---|
| 119 | 25095344 | weak heater 128³ 20h (4.619e-4); Taylor–Green 64³ 2h (8.160e-4); blast 64³ 1h (4.334e-3); 10 steps planned | new + reuse; chord products from a frozen-weight JVP (3a) or float32 (3b); vs production FD products (answer check) | as listed | cheaper, linear chord products | **FAILED, no data.** TypeError (int32/int64 clash in JAX's gather) on all three cells. The float32 arm traced the x64 residual under x64-off. Both arms were built in one block, so 3a never ran | Failed (precision-switching bug) |
| 120 | 25113617 | same | same, float32 arm made optional | same | same | **FAILED the same way.** The failed float32 trace had poisoned the production residual object (second occurrence). Machine check added: no float32 product is built | Failed; 3a resubmitted alone (rows 141–143) |
| 121 | 25106436 | Taylor–Green 128³ 20h = 2.04e-3, 10 steps planned (blast 64³ conditional) | new, production; FD vs frozen-weight chord | 2.04e-3 | is FD non-linearity what stalls Taylor–Green? (criteria: additivity; stops) | **FAILED, no data** (same float32 pollution). Blast: not_run:condition | Failed; rerun as row 144 |

No cost recorded for any of the three.

### 8.2 Lever 6: κ′ in the preconditioner (job 25098241; rows 122–124)

- **Scheme:** new scheme, plain (no reuse), production except the preconditioner arm: production (heat-only) / 6a (exact-L factors by FGMRES to 1e-2) / 6b (the same to 1e-1) / 6c (one exact-L Richardson correction per factor).
- **Compared against:** the production arm (it marches; the others run in lockstep); RK3 at 3M.
- **Why:** cut the inner iterations, which were high at 90× although the wave part is tiny. **What:** 10 lockstep steps. **Criterion:** answer ratio ≤ 0.1.

| # | case | Δt (abs) | t₀ → T; steps | inner its per pass (mean, max); answer ratio | f per step | t_f-wall per step (RK3) | verdict |
|---|---|---|---|---|---|---|---|
| 122 | strong heater 128³ | 90h = 2.5219e-4 | 1.1000020 → 1.102776; 10 | production 26.1 (69); 6a 2.6 (4), 0.040; 6b 24.2, 0.028; **6c 2.1 (3), 0.041** | 182.4 / 29.6 / 170.2 / 26.8 | 342.0 / 71.1 / 425.5 / **52.7** (270) | κ′ was the cause. 6c costs 0.20× RK3 |
| 123 | weak heater 128³ | 20h = 4.619e-4 | 0.6000004 → 0.6050817; 10 | production 4.9; 6a / 6b 3.4 / 4.9; 6c 2.1 (3), 3.2375e-5 | 43.8 / 34.8 / 43.6 / 26.8 | 71.9 / 74.7 / 92.6 / **47.8** (60) | 6c −33%: 0.80× RK3 |
| 124 | weak heater 128³ | 40h = 9.239e-4 | → 0.6101631; 10 | production 8.1; 6a / 6b 6.9 / 8.1; 6c 2.7 (3), 3.2291e-5 | 62.4 / 55.6 / 62.4 / 30.0 | 107.6 / 126.5 / 142.2 / **56.2** (120) | 6c −48%: 0.47× RK3 |

Reconciled number: on the strong heater, 52.7 vs 342.0 is −85%. The source quotes −81%, against the 275 that the 90× march (row 88) spent on the same 10 steps. The production inner counts scatter between runs (step-1 last pass 47 vs 69). The errors agree to 4 digits. The repeated answer ratios 3.2e-5 are a rounding coincidence (3.2375e-5, 3.2401e-5, 3.2291e-5).

### 8.3 Lever 6 on Taylor–Green (job 25119647; row 125)

- **Case:** Taylor–Green 128³ (1/128), the deciding-run start. **Scheme:** new, plain; production vs 6c preconditioner.
- **Δt:** 20h = 2.04e-3. **t₀ → T:** 1.2000250 → 1.212265; 5 steps.
- **Compared against:** production arm; RK3 60. **Why:** is part of the Taylor–Green stall the missing κ′? **Criterion:** stops; answer ratio.
- **Result:** production 1 of 5 by 1e-6, 9 inner-cap hits, 4.8 passes. 6c 4 of 5 by 1e-6, 0 cap hits, 7.4 passes. Answer ratio 0.048 where both met 1e-6 (step 2). Ratios > 1 (1.01, 3.21, 1.14, 3.39) only where production was unconverged.
- **Cost:** t_f-wall 1190 (production) vs 438 (6c), −63%.
- **Verdict:** much of the stall is κ′. Still 7× RK3.

---

## 9. Overnight extra tracks (2026-10-07 early)

### 9.1 Track S: order on smooth real problems (job 25097017; rows 126–127)

- **Scheme:** RK3 alone; new scheme, production except stop T9; FD and exact slopes.
- **Compared against:** RK3 alone at Mh. References: compensated RK3 at h/16, and Richardson (h/8 vs h/4), re-estimated with the observed order.
- **Why:** a real-code demonstration of 4th order. **What:** global error at t₀ + 64h and one-step errors. **Criterion:** RK3 ≈ 3, new ≈ 4. Cost not recorded.

| # | case (Δx) | Δt (abs); T | result | verdict |
|---|---|---|---|---|
| 126 | Taylor–Green 128³ with κ = 0.0005T³ (κ₀/100) (1/128) | M = 1, 2, 4, 8 × 1.02e-4 (max\|ΔtL\| 0.0116 … 0.0927); t₀ → t₀ + 64h; one step from t₀ + 8h | RK3 global 9.80e-11 / 2.19e-10 / 6.61e-10 / 3.21e-9 (slopes 1.16 / 1.59 / 2.28). New FD 1.87e-10 / 7.80e-10 / 2.00e-9 / 5.27e-9 (2.06 / 1.36 / 1.40); exact equal to 3 digits. One-step: RK3 slopes 4.12 / 2.51 / 3.96; new FD 2.67 / 2.60 / 2.85. One exact step at M = 2 hit the 50-pass cap at 1.1e-8. Reference margin: 111× (Kahan) but only 53× (Richardson); the original "more than 100×" claim was corrected | Taylor–Green is not smooth in time either |
| 127 | weak heater 128³, κ₀/100, linear weights (1/10, 6/10, 3/10), limiters on | M = 1, 2, 4, 8 × 2.31e-5; t₀ → t₀ + 64h | RK3 6.75e-8 / 1.37e-7 / 2.96e-7 / 6.51e-7 (slopes 1.02 / 1.11 / 1.13). New (exact slope) 1.45e-7 / 3.69e-7 / 7.46e-7 / 1.36e-6 (1.35 / 1.02 / 0.87). Reference error 2.9e-8, only 2.3× below the smallest RK3 error | Confounded: no number on this case is reliable |

### 9.2 Track D: largest Δt on heat cases (job 25096776; rows 128–137)

- **Scheme:** new scheme, production (heat-only preconditioner, no κ′), S0.
- **Compared against:** accumulated RK3 at h (own error 4e-13 to 1e-10). RK3 costs 3M per step.
- **Why:** find where accuracy, positivity or the solver gives out. **What:** a march. **Criterion:** "converged" = every step finite and stopped by 1e-6.

| # | case | Δt (abs; z_L) | t₀ → T; steps | stops (1e-6 / floor / cap); errors | cost per step: counted; t_f-wall (÷ RK3) | verdict |
|---|---|---|---|---|---|---|
| 128 | weak heater 128³ | 60h = 1.386e-3 (−65.5; max\|z_N\| 0.347) | t₀; 30 (T not recorded) | 30/0/0; max 42 inner its; step-1 error 4.8e-7; final 1.9e-6 | 236 (RK3 180); 272 (1.51×) | Largest converged M on the weak heater without κ′ |
| 129 | weak heater 128³ | 100h = 2.310e-3 (−109.1; 0.578) | t₀; 30 | 0/30/0 (all floor stops; step 1 at G/G0 0.022); inner cap hit; step-1 error 8.5e-5 (180× the 60h error; truncation would give ≈ 13×); final 1.4e-3 | 1022 (300); 1153 (3.84×) | Unconverged, not a scheme result |
| 130 | weak heater 128³ | 200h = 4.619e-3 (−218.3; 1.157) | t₀; 30 | 0/30/0; step 1 at 0.27; 2.2e-4 → 2.9e-3 | 719 (600); 825 (1.37×) | Unconverged |
| 131 | weak heater 128³ | 400h = 9.239e-3 (−436.5; 2.313) | t₀; 11 of 15, non-finite at step 11 | 0/10/0; step 1 at 0.50; 1.9e-3 → 9.0e-3 (step 10) | 812 (1200); 918 (0.76×) | **FAILED** (non-finite). Cheaper than RK3 only because unconverged |
| 132 | hot conduction bump 64³ | 200h_cond = 6.46e-6 (−453) | 0; 30 | 28/1/1; step-1 error 5.4e-3; final 1.7e-4 | 71 (600); 92 (0.15×) | Converged except two start steps |
| 133 | hot conduction bump 64³ | 500 / 1000 / 3000 h_cond (−1133 / −2267 / −6800) | 0; non-finite in step 1 | step-1 errors 0.55 / 14.8 / 5.1e3. The first chord pass sends p and T negative at the bump centre, then G is non-finite | n/a | **FAILED** (positivity in the first pass) |
| 134 | strong heater 128³ | 200h = 5.604e-4 (−219.8) | t₀ → t₀ + 1.68e-2 (6000h cap); 30 | 5/24/1; step-1 error 1.0e-4; final 1.5e-3 | 1347 (600; 2.25×); 1564 (2.61×) | Unconverged |
| 135 | strong heater 128³ | 500h = 1.401e-3 (−549.5) | same end; 12 | 0/12/0; 3.0e-5 → 1.9e-4 | 1349 (1500); 1542 (1.03×) | Unconverged |
| 136 | strong heater 128³ | 1000h = 2.802e-3 (−1099) | same; 6 | 0/6/0; 2.4e-4 → 5.2e-4 | 1298 (3000); 1466 (0.49×) | Unconverged; not a win |
| 137 | strong heater 128³ | 2000h = 5.604e-3 (−2198) | same; 3 | 0/3/0; 7.5e-4 → 1.6e-3. Errors not monotone in M | 1408 (6000); 1602 (0.27×) | Unconverged; not a win |

---

## 10. Blast chord refresh (job 25118675; rows 138–140)

- **Case:** shocked blast 64³ (1/64). **Δt:** 5h = 2.167e-2. **t₀ → T:** 0.5020681 → t₀ + 11Δt = 0.7404216; 10 steps.
- **Scheme:** new, production; only the chord refresh differs. A refresh reuses f(u^k), so it costs no extra f.
- **Compared against:** RK3 at h from the same u_n (one-step error); RK3 15 per step.
- **Why:** is the frozen chord matrix what slows the blast's outer contraction? **What:** three lockstep arms. **Criterion:** none recorded.

| # | arm | stops (1e-6 / floor / cap) | final G/G0; one-step errors; contraction per pass | cost: counted mean; t_f-wall step 1 | verdict |
|---|---|---|---|---|---|
| 138 | a: A frozen at u_n (marches) | 0 / 2 / 8 | 7.3e-3 – 1.17e-1; 2.55e-4 – 7.04e-4; 0.38–0.49 → 0.71–0.92 | 204.9; 363.8 (others not tabulated) | Frozen A slows the contraction |
| 139 | b: A rebuilt at u^k every pass | 3 / 6 / 1 | 2.9e-7 – 2.2e-3; 2.52e-4 – 4.93e-4; 0.07–0.12 early, then stalls at 0.93–0.99 near 1e-4 – 2e-3 | 174.1; 234.6 | Fast early contraction; a floor from non-smooth f remains |
| 140 | c: A rebuilt once, before pass 3 | 1 / 5 / 4 | not tabulated per arm | 201.9; 256.0 | Between a and b. All arms 12–14× RK3 counted |

Under-solving adds 40–70% to the one-step error (FULL_REPORT §11.1). The 128³ follow-on was not triggered.

---

## 11. Jobs launched on the morning of 2026-10-07 (rows 141–144, 147–151)

### 11.1 Lever 3a rerun: frozen-weight chord products (job 25166674; rows 141–143)

- **Scheme:** new + reuse (items 1+2+3+5 on the heater; item 1 on Taylor–Green and the blast), CG 1e-3, τ_in 1e-3, S0. Chord products FD (production, marches) vs a JVP with weights frozen at u_n (lockstep). G unchanged.
- **Compared against:** the production arm; RK3 at 3M. **Why:** cheaper, linear chord products. **What:** 10 lockstep steps from t₀. **Criterion:** answer ratio ≤ 0.1.

| # | case | Δt (abs) | one-step error | result (passes; answer ratio) | f per step (n_f): prod / frozen | t_f-wall per step (RK3) | verdict |
|---|---|---|---|---|---|---|---|
| 141 | weak heater 128³ | 20h = 4.62e-4 | 2.15e-8 | 4.6 / 4.7; 5.7e-4; 0 capped | 25.1 / 7.1 | 60.6 / 86.8, +43% (60) | No gain |
| 142 | Taylor–Green 64³ | 2h = 8.16e-4 | 2.33e-10 | 3.0 / 4.2; **0.29 FAIL** (9 of 10 steps > 0.1) though both converged; absolute gap ≈ 7e-11 | 34.0 / 10.4 | 75.2 / 150.0, +99% (6) | No gain; answer check fails (unreconciled U-3) |
| 143 | blast 64³ | 1h = 4.33e-3 | 2.27e-6 | 4.6 / 6.1; 2.7e-5 | 38.0 / 14.2 | 78.1 / 120.0, +54% (3) | No gain |

The frozen JVP costs 2.0–2.3 t_f; the stable JVP 2.4–2.8 t_f. The frozen product is linear to 3e-16.

### 11.2 Lever 3T rerun (job 25166676; row 144)

- **Case:** Taylor–Green 128³ (1/128). **Δt:** 20h = 2.04e-3. **t₀;** 10 lockstep steps.
- **Scheme:** new, production (heat-only preconditioner, not κ′); FD vs frozen-weight chord. A changes, G does not.
- **Compared against:** production arm; RK3 60. **Why:** is FD non-linearity what stalls Taylor–Green? **Criteria:** additivity on 5 pairs; stops.
- **Result:** additivity: FD up to 9.5e-4, frozen 1.7e-15. Production 1 / 9 / 0, 23 inner-cap hits. Frozen 7 / 3 / 0, 9 cap hits. One-step errors: frozen 1.6e-8 – 4.7e-8; production 2.5e-8 – 5.4e-6. Blast cell: not_run:condition. Step 2 shows a 1.21× answer gap between near-converged arms (U-2).
- **Cost:** n_f 784 / 14 per step (frozen also 686 JVPs). t_f-wall 1338 / 2125 (+59%).
- **Verdict:** linear products help (1 → 7 of 10 converged), but not alone, and cost +59%.

### 11.3 Frozen-weight residual, rerun, part H (job 25166741; rows 147–148)

- **Scheme:** new, production (heat-only preconditioner) vs G with weights frozen at u_n (portable wrapper). Self-check passed: captured f = production f exactly.
- **Compared against:** RK3 at Δt/⌈M⌉ (one-step error); RK3 60 / 15. **Why:** is the stall in G? **Criterion:** the frozen arm meets 1e-6 on ≥ 8 of 10 steps.

| # | case | Δt (abs); steps | production: stops; median G/G0 | frozen: stops; median G/G0 | answer | t_f-wall per step: prod / frozen | verdict |
|---|---|---|---|---|---|---|---|
| 147 | Taylor–Green 128³ | 20h = 2.04e-3; t₀; 10 | 1 / 9 / 0; 30 inner caps; 4.2e-5; median one-step error 8.3e-7 | **10 / 0 / 0**; 0 caps; 3.0 passes; 2.6e-8; median error 2.4e-7 | Ratio 0.99–18.3. At step 2 (production converged, error 2.43e-8) the frozen answer is 8.1 converged errors from the true root | 1495 / 388 (−74%) | The stall is in G. But the frozen root is off the true root by about its own error |
| 148 | blast 64³ | 5h = 2.167e-2; t₀; 5 | 0 / 2 / 3; median 3.8e-2; error 4.8e-4 | **5 / 0 / 0**; 3.0e-7; error 1.6e-3 (3× production's; production never converged) | Ratio 0.99–1.17. A tight production solve stalled at 6.9e-3 | 319 / 327 | Converges; the root cannot be verified |

Reconciled number: PENDING_RESULTS gives the step-2 Taylor–Green ratio as 0.99, and the master table gives 8.1. The denominators differ. 0.99 is the gap ÷ the frozen arm's error (2.0e-7). 8.1 is the gap ÷ production's converged error (2.43e-8). Check: 0.99 × 2.0e-7 / 2.43e-8 = 8.1.

### 11.4 Track S2b: is WENO weight switching the cause? (job 25167225; rows 149–151)

- **Case:** Taylor–Green 128³ with κ₀/100 (1/128). **Scheme:** RK3; new scheme with exact slope, T9.
- **Δt:** M = 1, 2, 4, 8 × 1.02e-4. **T:** t₀ → t₀ + 64h (64 / 32 / 16 / 8 steps); one step from t₀ + 8h.
- **Compared against:** RK3 alone at Mh; a fresh compensated RK3 reference (h/16 … h/2) per arm.
- **Why:** is WENO weight switching what makes f non-smooth? One change against Track S. **Criterion:** RK3 → 3, new → 4.

| # | arm | result | t_f-wall per step (RK3) | verdict |
|---|---|---|---|---|
| 149 | linear weights (limiters on; inactive everywhere); reference order 2.92–3.00 | RK3 global 4.84e-12 / 3.89e-11 / 3.14e-10 / 2.56e-9 (slopes 3.01 / 3.01 / 3.03). New global 3.75e-13 / 1.11e-12 / 5.05e-12 / 6.12e-11 (1.57 / 2.18 / 3.60). New one-step slopes (2.57, unreliable) / 3.90 / 4.94. All steps by 1e-9 | 35–36 / 50–51 / 55–56 / 62–63 (3 / 6 / 12 / 24) | RK3 → 3; new reaches 4 one-step; beats RK3 at equal Δt (see the flag below) |
| 150 | WENO-Z ε = 1e-6 (default 1e-30); reference order 2.16–3.54 | RK3 global slopes 3.01 / 3.01 / 3.03. New global 1.25e-12 / 4.58e-12 / 1.90e-11 / 9.10e-11 (1.87 / 2.06 / 2.26); one-step slopes 1.65 / 1.91 / 2.81; new ÷ RK3 0.29 → 0.04 | as row 149 | RK3 → 3; new stays ≈ order 2 (still 3.5–26× better than RK3) |
| 151 | weak heater 128³, κ₀/100, linear weights, limiters off; 8 entries | **FAILED:** all 8 entries error:context:AssertionError. f at the stored state is non-finite with linear weights and limiters off (likely a negative face density or pressure at the heater front; not confirmed). Not resubmitted | n/a | Failed, no data |

**Flag (row 149):** the master table and FULL_REPORT say the new scheme beats RK3 "by 12–50×". Recomputed from the listed errors, the factor is 12.9 / 35.0 / 62.2 / 41.8 at M = 1 / 2 / 4 / 8, so the range is **13–62×**. The "50" comes from rounding 0.016 to 0.02. Row 150 recomputes to 3.5 / 7.7 / 15.0 / 25.6 (quoted 3–25×; fine).

---

## 12. κ′ heater runs, Track D with κ′ (job 25166991; rows 152–157c)

- **Scheme:** new + κ′ preconditioner (6c), production otherwise, old rule S0.
- **Compared against:** accumulated RK3 at h (own error 4e-11 – 1e-10 weak; 6e-13 – 1.6e-12 strong); Track D without κ′ (rows 128–137); RK3 at 3M per step.
- **Why:** push the largest converged M once κ′ is in the preconditioner. **What:** a march. **Criterion:** converged = every step by 1e-6.

| # | case | Δt (abs) | t₀ → T; steps | stops (1e-6 / floor / cap); inner its; errors | cost per step: counted; t_f-wall (÷ RK3) | verdict |
|---|---|---|---|---|---|---|
| 152 | weak heater 128³ | 60h | 2-step smoke | SMOKE_PASSED | not recorded | Pass |
| 153 | weak heater 128³ | 60h = 1.39e-3 | t₀ → t₀ + 0.01386; 10 | 10/0/0; inner median 3, max 4; step-1 error 4.76e-7; last 1.33e-6; 40–45 exact-L applications per step (κ′ wired) | 53.4 (0.30×); 59.2 (0.33×) | Converged; −78% wall vs row 128 |
| 154 | weak heater 128³ | 100h = 2.31e-3 | → t₀ + 0.06929; 30 | 29/1/0; inner median 4, max 8; 1.92e-6 → 5.45e-6 | 87.3 (0.29×); 96.4 (0.32×) | 97% by 1e-6 (one floor stop; U-5) |
| 155 | weak heater 128³ | 200h = 4.62e-3 | → t₀ + 0.1386; 30 | 19/10/1 (3 capped; first failure step 3); inner median 7, max 100; 6.94e-6 → 1.90e-5 | 259.2 (0.43×); 287.4 (0.48×) | Fails a 90% rule (63%) |
| 156 | weak heater 128³ | 400h = 9.24e-3 | → t₀ + 0.1386; 15 | 15 finite; 0/14/1; 11 capped and 6 stalled; inner at the cap; 4.28e-5 → 8.41e-5 | 1572 (1.31×); 1747 (1.46×) | Unconverged; 400h is past the solver's reach even with κ′ |
| 157a | strong heater 128³ | 200h = 5.604e-4 (max\|z_N\| 0.186) | 1.1000020 → t₀ + 0.01121; 20 | 20/0/0; max 7 inner its; 7.38e-8 → 3.29e-7 | 59.4 (0.099×); 66.6 (0.111×) | Converged. Without κ′: 5 of 30 by 1e-6 |
| 157b | strong heater 128³ | 500h = 1.401e-3 (0.464) | → t₀ + 0.02802; 20 | 20/0/0; max 7; 8.08e-7 → 2.81e-6 | 94.9 (0.063×); 104.5 (0.070×) | Converged at 0.07× RK3 |
| 157c | strong heater 128³ | 1000h = 2.802e-3 (0.928) | → t₀ + 0.05604; 20 | 20/0/0; max 38; 4.29e-6 → 1.18e-5 | 226.9 (0.076×); 246.0 (0.082×) | Converged at 1000h |

- The 400h entry (row 156) supersedes the partial copy in PENDING_RESULTS (3 of 15 steps, counted 2457, at that time).
- U-5 is resolved: "every step converged" at 100h was wrong. It is 29 by 1e-6 and 1 floor stop.
- Successor job 25170785 is listed in CHAIN_JOBS but not in sacct. The strong-heater cells ran inside 25166991.
- The "−78%" of row 153 is on t_f-wall (59.2 vs 272). On the counted measure it is −77% (53.4 vs 236).

---

## Numbers checked

- Every ratio quoted in a verdict was recomputed from the listed values. All agree except the row-149 range (13–62×, not 12–50×).
- Different measures, not contradictions:
  - The new scheme's max ratio at 20h / 30h: over all steps vs after step 3 (rows 13, 14, 31).
  - Lever 6 on the strong heater: −85% vs −81%, from production run-to-run scatter (row 122).
  - Part H answer ratio: 0.99 vs 8.1, from different denominators (row 147).
- Stale figure: FULL_REPORT §8.1 says the freezing answer change in part F is 2–15%. Row 190 could not reproduce it and corrected it to 0.7–5.7% (row 103). FULL_REPORT was not updated.
- Minor: row 54's printed RK3 one-step slope range omits the minimum, 1.22.
- Track D-6c, partial vs final: the final entries supersede the partial copy (row 156).

## What these runs established

- **The new scheme damps where the earlier scheme grows.**
  - Taylor–Green, blast and heater marches stay finite.
  - The error jumps follow RK3's own jumps; they are not growth (rows 22–30, 41, 55).
  - The earlier scheme's error is 28–1000× larger on identical cells (rows 31–34).
  - On seeded waves the earlier scheme grows as its ρ predicts (rows 76–78).
- **The wave damping is real on converged steps.** It matches ρ at the complex z to 0.1–0.5%. The 4-cell "1.44" was solver pollution (rows 105–107).
- **The sound cap is a solver cap, not a scheme instability.**
  - It sits at Δt ≈ 0.85–1.4h on every wavelength. The grid's fastest diagonal sound mode sets it (rows 68–70, 75).
  - Exact chord products and a floored norm do not move it (rows 56, 79).
  - No deciding cell is past y = 2√2 (row 108).
- **The ≈ 1.8 order is a property of f, not of the scheme.**
  - The FD slope costs one order only on the smooth toy (rows 48–49). On the real cases FD and exact slopes agree to 3–4 digits (rows 50–52).
  - RK3 itself is order ≈ 2 there; limiters are not the cause (row 54).
  - With linear weights, RK3 returns to 3.01–3.03. The new scheme reaches one-step slopes 3.90 / 4.94 and beats RK3 at equal Δt by 13–62× (row 149). WENO-Z weight switching is the cause.
- **The heat axis is stable.** The hot conduction bump is stable to z_L = −227 with a decaying error (rows 57–60), and converges at z_L = −453 (row 132).
- **κ′ was the missing preconditioner term.**
  - It cuts inner iterations from 26 to 2 per pass at 90× (row 122).
  - With κ′, the strong heater converges every step at 200h / 500h / 1000h for 0.10 / 0.063 / 0.076× RK3 counted (rows 157a–c).
  - The weak heater converges to 100h at 0.29× counted (rows 153–154).
  - Without κ′, Track D converged only weak 60h, at 1.31× counted (rows 128–137).
- **The Taylor–Green stall has several causes.** κ′ (1 → 4 of 5 converged, row 125), FD non-linearity (1 → 7 of 10, row 144) and WENO weights inside G (1 → 10 of 10, row 147) each explain part of it.
- **The blast stall is partly the frozen chord matrix.** Rebuilding it every pass restores fast early contraction (0.07–0.12). A floor from non-smooth f remains (rows 138–140).
- **The frozen-at-u_n residual is predictor-free and 4th order for M ≥ 2 in 1D** (rows 109–110). On the GPU, however, its root sits about one one-step error from the true root (rows 147–148).
- **Velocity in L and the relaxed weights each remove the counter-flow instability** (rows 66–67). The acoustic elimination factor is exact at 2.6–4× the heat-only factor (row 62).

## Open items from these runs

- **Earlier-scheme fair control** (row 91): recorded as done on ORCD, but no results on the laptop. Fetch `E8 results/fair_control`.
- **Stop S2 can never stop** when its threshold sits below the residual floor (row 89). This led to the repaired S2, which has not been run on the strong heater.
- **Frozen-weight chord products fail the answer check on Taylor–Green 64³** although both arms converged (row 142, U-3). The step-2 gap in lever 3T is also unexplained (row 144, U-2).
- **Weak-heater linear-weight order test** (rows 127, 151): confounded (reference only 2.3× below RK3), then failed (f non-finite with limiters off). No clean heater order result exists.
- **Global vs one-step slope mismatch at small M** with linear weights (row 149, U-4). Also, the new scheme stays ≈ order 2 with ε = 1e-6 (row 150).
- **Hot bump at ≥ 500h_cond:** the first chord pass breaks positivity (row 133). No positivity safeguard has been tested.
- **Weak heater at 200h and 400h with κ′** fails the 90% rule (rows 155–156). The weak heater has no converged cell past 100h on the production scheme.
- **Frozen-weight G:** what to do with it is still open. Options: accept the root shift; use it as a predictor or inner solve followed by a true-G correction. The blast root cannot be verified (rows 147–148).
- **The levers have not been combined on Taylor–Green:** κ′ together with frozen-weight products or a frozen G.
- **Run-to-run scatter of the production arm between jobs** (row 122; U-1, U-12).
- **Sound-in-L GPU pilot** (row 104): never submitted, held by the user's sequence. Two choices are pending: the residual form (frozen at u_n vs linearised about u^P) and the moving-gas route (relaxed weights vs velocity in L).
