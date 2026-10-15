# What landed before Stage 1 — WENO fix, grid checks, cheap wins (15 Oct 2026)

Autonomous Opus judgment, 15 Oct 2026, written from the result files fetched at 12:20 EDT (one entry file per cell, plus the offline rescoring of the cells that ran before their references existed). No cell was rerun for this report. The verdicts are also recorded in `spec/E31_rulings.md` (ruling 29) and in `LOG.md`.

## How to read the numbers

- **Rung M.** The step is Δt = M·Δt_RK3, where Δt_RK3 is the explicit RK3 step at the case's own grid. M = 10 therefore means a step ten times the explicit one. On a finer grid Δt_RK3 is smaller, so the same M is a smaller physical step.
- **Steps done / planned.** These are regular steps after the start ramp. "Completed" means the whole window ran. A failure names the step and the clause: "cap hit" (10 Newton passes without acceptance), "floor > 1e-3" (the solve stalled above 10⁻³‖G⁰‖), "nonfinite" (the state blew up).
- **Error.** e = ‖u − u_ref‖ in the scheme norm of §0.1: an RMS difference with each conserved variable divided by its maximum in the reference. The reference is RK3 at Δt_RK3/4 on the same grid with the same reconstruction. It is taken at the window end, or at the last good saved state of a failed cell (the unit is given in brackets).
- **Cost.** The headline is the FD-equivalent count (E36 §3, ruling 26). The run uses exact Jacobian-vector products, but it is charged as if it had used finite differences: f_eq = the family's FD f-law on the run's own pass and inner-iteration counts, and W_eq = W − n_tan·t_tan + (f_eq − f)·t_f, with t_tan and t_f the cell's own measured median walls on the same GPU. Raw counts (true f, number of tangents, true wall) are printed beside it.
- **Ceiling.** The largest M of the ladder that completes the window.

**Consistency checks done before any verdict (lesson L003):**
- The identity cell at the head of each of the four chains (grid check, WENO fix, both grid checks, cheap wins) reads 5.218646823913908e-9 / 5.344722958653048e-9 / 5.484508254404822e-9 at units 10/20/30. That is the required value. The deployed runner is therefore the audited one.
- In-run versus offline scoring: the weak heater 400× Hermite-start cell gives 6.08e-5 at unit 1600 in-run and 6.0785e-5 from the offline rescoring. The two scoring paths agree, so ratios that mix them are valid.
- Every ratio quoted below was recomputed from the two errors. Example: weak heater, fixed arm against live WENO5-Z: 2.1645e-4 / 6.0913e-5 = 3.553.
- Cheap-wins cell count: 113 switch cells were queued. 90 are recorded and 23 are missing; 90 + 23 = 113. The table's "124 cells" is 90 switch cells plus 34 base cells. The two counts measure different things, so they do not contradict each other (details in §4).
- One apparent coincidence was checked: in the cloud with WENO5-Z, the 50× and 100× cells have bit-identical last-good errors, 1.8629e-4 at unit 100. The ramp explains it. Its first size is fixed at 6.25 units, so 50× (ramp to 50, then one regular step of 50) and 100× (ramp ending with a step of 50 from 50 to 100) visit the same nodes with the same history spacing. The match is consistent, not a defect.


## 0. Definitions shared by every test (formulas with their implementation)

Paths are relative to `experiments/`. Line numbers refer to the files as committed with this report.

### 0.1 The scheme under test (the current, locked scheme)

One step from t_n to t_{n+1} = t_n + Δt, with x = ΔtL (`E8_implicit_slope_first_march/code/e8_formulas.py:1-10, 28-41`; configuration `E31_lock_scheme/code/e31_run.py:4-23`):

  E(x) u_{n+1} − Δt W_{n+1}(x) N(u_{n+1}) − Δt² W_d(x) Ṅ(u_{n+1}) = P(x) u_n + Δt W_n(x) N_n + Δt W_{n−1}(x) N_{n−1}

The ingredients:
- N(u) = f(u) − L u and Ṅ(u) = J(u) f(u) − L f(u). Here f is the full spatial right-hand side and L is the exact heat Jacobian at u_n.
- J f is the exact Jacobian-vector product. This is the "exact products" base; the accounting charges it as if it were a finite difference (§0.4).
- E, P, W_• are the pe_pfloor weight polynomials, applied in Horner form.

The Newton residual (code sign) is G(u) = F − Lhs(u), with F = P u_n + Δt W_n N_n + Δt W_{n−1} N_{n−1} and Lhs(u) = E u − Δt W_{n+1} N(u) − Δt² W_d Ṅ(u) (`e8_formulas.py:28-36`). G⁰ = G(u^P) at the predictor u^P (SBDF2 predictor with the exact L).

The Newton–chord pass solves A d = G and sets u ← u + d, with A v = E v − Δt W_{n+1}(Jv − Lv) − Δt² W_d (J − L) J v (`e8_formulas.py:43-48`). The linear solver is GCRO(10); the caps are 10 passes per step and 100 inner iterations (`e31_run.py:13-14`).

**Acceptance clauses** (`E15_final_config_validation/code/e15_gpu.py:269-335`; guard `E25_e1_guard/code/e25_guard.py:189-198`, c from `e31_run.py:162`; stall and divergence `e31_run.py:478-500`):
- **E1:** accept at pass k when ŝ_k ≤ F_E1 · e_est and ‖G_k‖ ≤ c‖G⁰‖. Here F_E1 = 0.1 in the current scheme, and c = 1e-3 on heater and smooth cases, 1e-2 on shocked cases.
  - ŝ_k = ρ_k/(1 − ρ_k) · ‖d_k‖, with ρ_k = ‖d_k‖/‖d_{k−1}‖ (ŝ = ∞ if ρ_k ≥ 0.9). This is the geometric estimate of the remaining Newton error (`e15_gpu.py:290-296`).
  - e_est = ‖(7/1440) Δt⁵ N⁽⁴⁾‖ is the step's local-error estimate, with Δt⁴N⁽⁴⁾ = 4ΔtṄ_{n+1} − (22/3)N_{n+1} + 12N_n − 6N_{n−1} + (4/3)N_{n−2}. Step 1 uses the confluent form (`e8_formulas.py:51-68`).
  - The guarded value is max(e_est, the last three e_est, 1e-7‖G⁰‖) (`e15_gpu.py:286-288`).
- **Fail-safe:** accept if ‖G_k‖ ≤ 1e-6‖G⁰‖.
- **Floor:** once two consecutive passes fail to reduce ‖G‖ by 10 %, the floor = min ‖G‖. If the floor is ≤ 1e-3‖G⁰‖, accept at ‖G_k‖ ≤ 10·floor; otherwise the step **fails** ("floor > 1e-3").
- The step also fails at once if ‖G_k‖ > 10‖G⁰‖ or the state is non-finite.
- **"Cap hit"** = 10 passes without acceptance.

**Norm and error** (`E8_implicit_slope_first_march/code/e8_scheme.py:77-90`; `E31_lock_scheme/code/e31_rescore.py:23-28`; error `e31_run.py:697-703`):
- ‖x‖ = [ (1/(5 N_c)) Σ_{i=1..5} Σ_cells (x_i / s_i)² ]^{1/2}, with s_i = max |u_ref,i| (one scale per conserved variable) and N_c the number of cells.
- The **error** is e = ‖u − u_ref‖. u_ref is the RK3 reference at Δt_RK3/4 on the same grid with the same reconstruction, at the same time.
- So e is an RMS difference scaled by each variable's maximum. It is not divided by ‖u_ref‖.

### 0.2 Start and rung

- Δt = M · Δt_RK3. The start is the ramp (`e31_run.py:283-290`): sizes h_r, h_r, 2h_r, …, Δt/2 with h_r = Δt/2^K and K = ⌈log₂(M/8)⌉ ≥ 1. Then regular steps follow.
- "Steps" in the tables count regular steps: steps = ⌊window/M⌋ − 1 (the first Δt is covered by the ramp). The window is rounded down to a whole number of steps; for example, the cloud at 62× ends at unit 372.

### 0.3 The case setups (in words)

All grids are uniform cubes of side 1 (Δx = 1/64 or 1/128). Each window starts from a saved developed state at t0. "Units" are multiples of Δt_RK3.

| case | physics (as named in the case files) | grid | Δt_RK3 | window (units, t0 → T) | rungs used here (regular steps) |
|---|---|---|---|---|---|
| Taylor–Green vortex, largest Mach, accuracy window | compressible Taylor–Green vortex at the largest Mach number of the set | 64³ | 2.731e-4 | 400 (production) / 1200 (extended), 0.3001 → 0.4094 / 0.6278 | 10 (39), 50 (23), 150 (7) |
| Taylor–Green vortex, late window | compressible Taylor–Green vortex, late window | 64³ / 128³ | 4.080e-4 / 1.020e-4 | 600 / 1200 extended, 1.2000 → 1.4448 / 1.3224 | 64³: 10 (59), 40 (14), 98 (5); 128³: 20 (59), 80 (14), 200 (5) |
| Kelvin–Helmholtz, lowest stiffness | shear-layer roll-up, lowest stiffness state | 64³ | 3.835e-4 | 400, 1.6004 → 1.7537 | 5 (79), 20 (19), 61 (5) |
| Kelvin–Helmholtz, largest Mach | shear-layer roll-up, largest Mach | 64³ | 1.127e-4 | 400 / 1200 extended, 0.3000 → 0.3451 / 0.4352 | 5 (79), 50 (23), 173 (5) |
| slab with pressure | slab with a pressure jump (smooth family) | 64³ | 1.230e-3 | 400, 0.7204 → 1.2123 | 2 (199), 5 (79), 10 (39), 20 (19) |
| cloud–shock interaction | Mach-2 shock through a dense cloud (density ratio 5, radius 0.08, γ = 5/3, κ = 2.5e-2, μ = 1e-6), largest-Mach state | 64³ (and 128³ for the grid check) | 1.473e-4 (128³: 3.346e-5) | 400, 0.1500 → 0.2090 (128³: 1760 units, same span) | 1, 2, 5, 10, 20, 50, 62 (399 … 5) |
| blast wave | blast wave (shock family) | 64³ | 4.334e-3 | 400, 0.5021 → 2.2355 | 1 (399), 2 (199), 5 (79) |
| hot conduction bump | pure heat conduction of a hot bump (unit = Δt_cond) | 64³ | 3.230e-8 | 31·M units from t0 = 0 (a fixed 31 steps of Δt per rung; 100×: 3100 units) | 100, 500, 2000, 2450 (30 each) |
| strong heater | heater, strong heating (nonlinear conduction) | 128³ | 2.802e-6 | 9000 / 13000 extended, 1.1000 → 1.1252 / 1.1364 | 90 (99), 450 (19), 2250 (5) |
| weak heater | heater, weak heating | 128³ | 2.310e-5 | 2700 / 4000 extended, 0.6000 → 0.6624 / 0.6924 | 50 (53), 90 (29), 400 (9) |

### 0.4 FD-equivalent accounting (E36 §3; `e31_run.py:1361-1369, 2140-2165`)

Per step, f_eq = 2(n_p + 1) − δ + c_v n_K (+ the WENO-fix extras, `e31_run.py:1852-1866`):
- n_p = passes and n_K = Krylov vectors;
- c_v = 1 on heater cases, 2 on smooth and shocked cases;
- δ = 1 on heater regular steps after the first, else 0.

The start adds 2 f for its first history. The FD-equivalent wall is W_eq = W − n_tan t_tan + (f_eq − f) t_f. Here W is the true device-synced wall, n_tan the number of exact tangents, and t_tan, t_f the cell's own median tangent and f walls (11 interleaved timings on the same GPU).


## 1. The WENO fix (criterion 1c)

**Test card: the WENO fix.**
1. *What it decides.* Can the WENO5-Z versions of the four cases run the exact-product scheme on the rungs where it now fails? And can they do it without losing accuracy against the WENO5-Z reference? This decides whether those four cases get WENO5-Z (plus the fix) or stay on linear upwind-5.
2. *Setup.* §0.3 rows "cloud–shock interaction", "blast wave", "slab with pressure", "weak heater". Every cell: WENO5-Z, exact products, ramp start, production window (weak heater: extended window, 4000 units). Rungs and steps are in the tables below.
3. *Formulas.*
   - **WENO5-Z reconstruction** of a face value from u_{i−2..i+2}, live JAX-Fluids class (`U1_weno_stable_tangent_upstream/code/jaxfluids_upstream/src/jaxfluids/stencils/reconstruction/shock_capturing/weno/weno5_z.py:48-72`; the same arithmetic restated in `E31_lock_scheme/code/e31_run.py:1419-1435, 1585-1596`):
     - β0 = (13/12)(u_{i−2} − 2u_{i−1} + u_i)² + (1/4)(u_{i−2} − 4u_{i−1} + 3u_i)²
     - β1 = (13/12)(u_{i−1} − 2u_i + u_{i+1})² + (1/4)(u_{i−1} − u_{i+1})²
     - β2 = (13/12)(u_i − 2u_{i+1} + u_{i+2})² + (1/4)(3u_i − 4u_{i+1} + u_{i+2})²
     - τ5 = |β0 − β2|, α_k = d_k (1 + τ5/(β_k + ε)), d = (0.1, 0.6, 0.3), ε = 1e-30, ω_k = α_k / Σ_j α_j
     - face value = Σ_k ω_k p_k(u), with p_k the three third-order candidate stencils.
     - The weights ω(u) switch sharply where β_k changes. That makes f(u) and its exact tangent nearly non-smooth, which is what stalls Newton.
   - **Weights frozen in residual, from predictor (fwr_p)** (`e31_run.py:1540-1562` block comment; frozen reconstruction W_0p_0 + W_1p_1 + W_2p_2 at `1599-1640`, line 1631; predictor hook `1693-1715`; step `1728-1775`):
     - W := ω(u^P), computed once per step right after the predictor.
     - Within the step the residual uses f_W(u) = f with every face value Σ_k W_k p_k(u).
     - The slope Ṅ = J_W f_W − L f_W and the chord products use the exact JVP of f_W.
     - So the step solves G_W(u) = 0, a smooth system. W is recomputed at the next step.
   - **From u_n (fwr_n):** the same, with W := ω(u_n).
   - **Correction pass (fwr_fix)** (`e31_run.py:1777-1830`):
     - Run fwr_p to acceptance, giving u*.
     - Then run ONE Newton pass of the stock step with live weights, started at u* (pass cap 1): u** = u* + A⁻¹ G_live(u*). The step returns u**.
     - The extra cost (2 residuals, 2 slopes, 2 n_K chord tangents) is charged in full (`e31_run.py:1852-1866`).
   - **Smoothed weights (sweno_k)** (`e31_run.py:1419-1435, 1894-1930`):
     - τ5 → ((β0 − β2)² + δ²)^{1/2} and ε → δ, with δ = 10^{−k}, k = 6 or 4.
     - It acts in both residual and tangent, so it changes f itself (a different spatial discretisation).
   - Newton residual, clauses, error and accounting: §0.1 and §0.4.
4. *Procedure.*
   - (i) Run the identity cell first; it must reproduce 5.2186e-9 / 5.3447e-9 / 5.4845e-9.
   - (ii) For each failing live WENO5-Z rung in the queue (cloud 1, 2, 5, 10; blast 1, 2, 5; slab 10; weak heater 400 extended), run the five arms, each one change against the live cell of the same id.
   - (iii) Compute the error against the WENO5-Z RK3 Δt_RK3/4 reference at every saved unit. Cells that ran before their reference existed are rescored offline.
   - (iv) Compute the ratio to live WENO5-Z at every common saved unit, up to the live cell's failure.
   - (v) Judge (`E31_lock_scheme/code/stage1/preS1_judge.py:309-372`).
5. *Criterion (formula).* Let Q be the set of queued rungs and U(M) the saved units both cells reached.
   - An arm passes ⇔ ∀M ∈ Q: completed(arm, M) ∧ max_{t ∈ U(M)} e_arm(t)/e_live(t) ≤ 1.10 (`preS1_judge.py:60, 336-345`).
   - The approved arm is the passing arm with the least Σ_M W_eq.
6. *Result and verdict:* below.

**What was tried.** On the WENO5-Z versions of four cases (cloud–shock interaction, blast wave, slab with pressure, weak heater), the WENO5-Z scheme with exact products fails on low rungs. Each failure is a stalled Newton solve, because the nonlinear WENO weights switch while the solve is iterating. Five arms were tried, each one change against the failing cell of the same rung:
- **weights frozen in residual, from predictor**: the WENO5-Z weights are computed once per step at the predictor u^P and held fixed in the residual, slope and chord.
- **weights frozen in residual, from u_n**: the same, with the weights taken at u_n.
- **frozen from predictor + one live-weight correction pass**: the first arm, then one last Newton pass with the live weights, started from the frozen solution (cap 1). This removes the frozen-weight consistency error at the accepted state. Measured: live-weight residual ‖G_live‖/‖G⁰‖ ≤ 0.012 to 0.23 after the pass.
- **smoothed weights**: δ_w = 10⁻⁶ or 10⁻⁴, in both residual and tangent.

**Criterion 1c.** APPROVED if (i) the previously failing WENO5-Z rungs now complete, and (ii) the error against the WENO5-Z reference is no worse than live WENO5-Z where both run. The declared tolerance is "worst ratio over the common saved units ≤ 1.10".

**Verdicts per case:**

| case | arm approved | rungs that failed before and complete now | worst ratio vs live WENO5-Z | verdict |
|---|---|---|---|---|
| cloud–shock interaction 64³ | correction-pass arm | 1×, 2×, 5×, 10× (failed at steps 32, 4, 41, 23) | 1.011, 0.999, 1.031, 1.083 | **APPROVED** on 1–10× |
| blast wave 64³ | correction-pass arm | 1×, 2×, 5× (failed at steps 201, 50, 50) | 1.053, 1.055, 1.034 | **APPROVED** on 1–5× |
| slab with pressure 64³ | correction-pass arm | 10× (failed at step 30) | 1.013 (one common unit) | **APPROVED** on 10× only |
| weak heater 128³ | none | 400× extended window completes (failed at step 5) | 3.55 at the one common unit (1600) | **REJECTED**: all five arms fail 1c |

The correction-pass arm is the only arm that passes anywhere. The other four complete many rungs but are wrong by 2× to 8600× against live WENO5-Z. The frozen-weight error is a consistency error: it solves a different equation. Only the correction pass removes it.

**What the fix costs.** Measured where live WENO5-Z ran (FD-equivalent f per completed step): cloud 1× 23.2 against 16.0 for live (31 steps), blast 1× 23.8 against 15.9. That is about 1.5× per step, from the extra live-weight pass. Against the linear-upwind cloud at the same rung (1×: 5616 f_eq / 97.0 s): 9241 / 150.0 s, which is 1.65× in f and 1.55× in wall.

**Coverage limits (stated, not hidden).**
- The WENO-fix queue tested only the lowest failing rungs. These rungs still fail under live WENO5-Z and were NOT run with the fix: cloud 20×, 50×, 62×, 75×, 100×; blast 10×, 20×; slab 20×, 32×, 50×; weak heater 540×, 675×, 900×.
- The ceiling of the fixed WENO5-Z scheme is therefore unknown above 10× (cloud), 5× (blast) and 10× (slab).
- On the slab and the weak heater the accuracy comparison rests on ONE common saved unit: the live cell's last good state, from the offline rescoring. On the cloud and the blast it rests on every saved unit up to the live failure (3 to 200 units).

**The weak heater, in numbers.**
- At 400× on the extended window, the correction-pass arm completes 9/9 steps (end error 2.59e-4 at unit 4000). Live WENO5-Z stops at step 5.
- At unit 1600 the arm's error is 2.16e-4 against live 6.09e-5.
- The excess appears at the first regular step: 1.64e-4 at unit 800, against 4.94e-5 for the Hermite-start live cell.
- It is not a resolution effect, since the same grid and the same reference are used. It is the frozen-weight error that one correction pass does not remove on this case.
- The weak heater therefore keeps linear upwind-5 everywhere (as now). Its WENO5-Z version stays held.

**Full per-cell tables** (every rung of the live WENO5-Z ladder; the arms only where they were queued):


### cloud–shock interaction 64³

| rung M | arm | steps done / planned | completed? | failed at step (clause) | error vs WENO5-Z reference (at unit) | worst ratio vs live WENO5-Z over common units (n units, last) | FD-eq f | FD-eq wall s | raw f | raw wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | current scheme (live WENO5-Z) | 31 / 399 | no (failed_step) | 32 (FAIL_floor_gt_1e-3) | 5.94e-08 (31) | - | 496 | 10.3 | 103 | 15.4 |
| 1 | weights frozen in residual, from predictor | 399 / 399 | yes | - | 2.24e-05 (400) | 611.824 (31, unit 31) | 6017 | 90.5 | 1605 | 147.6 |
| 1 | weights frozen in residual, from u_n | 399 / 399 | yes | - | 3.43e-05 (400) | 450.563 (31, unit 31) | 6017 | 91.2 | 1605 | 149.0 |
| 1 | frozen from predictor + one live-weight correction pass | 399 / 399 | yes | - | 6.89e-08 (400) | 1.011 (31, unit 31) | 9241 | 150.0 | 2407 | 239.3 |
| 1 | smoothed weights, delta 1e-6 | 399 / 399 | yes | - | 1.4e-05 (400) | 512.785 (31, unit 31) | 5682 | 110.5 | 1214 | 169.2 |
| 1 | smoothed weights, delta 1e-4 | 399 / 399 | yes | - | 0.000379 (400) | 8598.605 (31, unit 31) | 5638 | 110.5 | 1208 | 168.5 |
| 2 | current scheme (live WENO5-Z) | 3 / 199 | no (failed_step) | 4 (FAIL_floor_gt_1e-3) | 5.58e-08 (6) | - | 100 | 2.2 | 18 | 3.3 |
| 2 | weights frozen in residual, from predictor | 199 / 199 | yes | - | 9.55e-06 (400) | 20.758 (3, unit 6) | 3017 | 45.6 | 805 | 74.6 |
| 2 | weights frozen in residual, from u_n | 199 / 199 | yes | - | 6.84e-05 (400) | 116.521 (3, unit 6) | 3017 | 46.2 | 805 | 75.1 |
| 2 | frozen from predictor + one live-weight correction pass | 199 / 199 | yes | - | 2.48e-07 (400) | 0.999 (3, unit 6) | 4645 | 76.0 | 1207 | 120.4 |
| 2 | smoothed weights, delta 1e-6 | 199 / 199 | yes | - | 1.4e-05 (400) | 65.515 (3, unit 6) | 2840 | 55.4 | 605 | 85.0 |
| 2 | smoothed weights, delta 1e-4 | 199 / 199 | yes | - | 0.000379 (400) | 1083.911 (3, unit 6) | 2816 | 55.5 | 604 | 84.6 |
| 5 | current scheme (live WENO5-Z) | 40 / 79 | no (failed_step) | 41 (FAIL_floor_gt_1e-3) | 2.69e-06 (200) | - | 828 | 17.9 | 134 | 26.9 |
| 5 | weights frozen in residual, from predictor | 79 / 79 | yes | - | 2.46e-05 (400) | 17.713 (40, unit 200) | 1499 | 24.6 | 325 | 39.8 |
| 5 | weights frozen in residual, from u_n | 79 / 79 | yes | - | 0.000169 (400) | 107.298 (40, unit 200) | 1495 | 24.3 | 325 | 39.5 |
| 5 | frozen from predictor + one live-weight correction pass | 79 / 79 | yes | - | 2.11e-06 (400) | 1.031 (40, unit 200) | 2301 | 40.0 | 487 | 63.6 |
| 5 | smoothed weights, delta 1e-6 | 40 / 79 | no (failed_step) | 41 (FAIL_floor_gt_1e-3) | 1.59e-05 (200) | 8.843 (40, unit 200) | 776 | 16.3 | 131 | 24.8 |
| 5 | smoothed weights, delta 1e-4 | 79 / 79 | yes | - | 0.000379 (400) | 185.687 (40, unit 200) | 1440 | 30.3 | 244 | 46.0 |
| 10 | current scheme (live WENO5-Z) | 22 / 39 | no (failed_step) | 23 (cap_hit) | 8.83e-06 (220) | - | 596 | 13.5 | 82 | 20.1 |
| 10 | weights frozen in residual, from predictor | 39 / 39 | yes | - | 6.09e-05 (400) | 10.838 (22, unit 220) | 781 | 13.7 | 165 | 21.7 |
| 10 | weights frozen in residual, from u_n | 39 / 39 | yes | - | 0.000332 (400) | 55.833 (22, unit 220) | 781 | 13.6 | 165 | 21.6 |
| 10 | frozen from predictor + one live-weight correction pass | 39 / 39 | yes | - | 6.55e-06 (400) | 1.083 (22, unit 220) | 1217 | 22.5 | 247 | 35.0 |
| 10 | smoothed weights, delta 1e-6 | 9 / 39 | no (failed_step) | 10 (FAIL_floor_gt_1e-3) | 1.02e-05 (90) | 5.738 (9, unit 90) | 258 | 5.7 | 38 | 8.6 |
| 10 | smoothed weights, delta 1e-4 | 39 / 39 | yes | - | 0.000379 (400) | 85.394 (22, unit 220) | 740 | 16.1 | 124 | 24.3 |
| 20 | current scheme (live WENO5-Z) | 4 / 19 | no (failed_step) | 5 (cap_hit) | 2.09e-05 (80) | - | 416 | 10.3 | 32 | 15.3 |
| 50 | current scheme (live WENO5-Z) | 2 / 7 | no (failed_step) | 3 (FAIL_floor_gt_1e-3) | 0.000186 (100) | - | 506 | 14.0 | 24 | 20.2 |
| 62 | current scheme (live WENO5-Z) | 1 / 5 | no (failed_step) | 2 (FAIL_floor_gt_1e-3) | 4.93e-05 (62) | - | 1012 | 29.9 | 26 | 42.6 |
| 75 | current scheme (live WENO5-Z) | 0 / 4 | no (failed_start) | None (ramp step 5: FAIL_floor_gt_1e-3) | - (None) | - | 168 | 4.4 | 16 | 6.4 |
| 100 | current scheme (live WENO5-Z) | 1 / 3 | no (failed_step) | 2 (nonfinite_before_solve) | 0.000186 (100) | - | 396 | 10.9 | 22 | 15.8 |

### blast wave 64³

| rung M | arm | steps done / planned | completed? | failed at step (clause) | error vs WENO5-Z reference (at unit) | worst ratio vs live WENO5-Z over common units (n units, last) | FD-eq f | FD-eq wall s | raw f | raw wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | current scheme (live WENO5-Z) | 200 / 399 | no (failed_step) | 201 (FAIL_floor_gt_1e-3) | 6e-06 (200) | - | 3184 | 63.7 | 617 | 99.2 |
| 1 | weights frozen in residual, from predictor | 399 / 399 | yes | - | 0.000702 (400) | 97.667 (200, unit 200) | 6243 | 88.6 | 1605 | 153.3 |
| 1 | weights frozen in residual, from u_n | 399 / 399 | yes | - | 0.00487 (400) | 692.032 (200, unit 200) | 6245 | 89.0 | 1605 | 153.7 |
| 1 | frozen from predictor + one live-weight correction pass | 399 / 399 | yes | - | 5.73e-06 (400) | 1.053 (200, unit 200) | 9485 | 147.0 | 2407 | 245.0 |
| 1 | smoothed weights, delta 1e-6 | 209 / 399 | no (failed_step) | 210 (FAIL_floor_gt_1e-3) | 0.000262 (209) | 41.313 (200, unit 200) | 3206 | 61.3 | 640 | 95.8 |
| 1 | smoothed weights, delta 1e-4 | 399 / 399 | yes | - | 0.00521 (400) | 468.806 (200, unit 200) | 5752 | 109.2 | 1208 | 170.4 |
| 2 | current scheme (live WENO5-Z) | 49 / 199 | no (failed_step) | 50 (FAIL_floor_gt_1e-3) | 2.8e-05 (98) | - | 936 | 19.4 | 156 | 30.2 |
| 2 | weights frozen in residual, from predictor | 199 / 199 | yes | - | 0.00132 (400) | 25.478 (49, unit 98) | 3607 | 51.8 | 805 | 90.8 |
| 2 | weights frozen in residual, from u_n | 199 / 199 | yes | - | 0.00954 (400) | 223.330 (49, unit 98) | 3571 | 51.7 | 805 | 90.0 |
| 2 | frozen from predictor + one live-weight correction pass | 199 / 199 | yes | - | 3.87e-05 (400) | 1.055 (49, unit 98) | 5509 | 87.5 | 1207 | 147.0 |
| 2 | smoothed weights, delta 1e-6 | 49 / 199 | no (failed_step) | 50 (FAIL_floor_gt_1e-3) | 0.000131 (98) | 4.657 (49, unit 98) | 932 | 18.5 | 156 | 29.0 |
| 2 | smoothed weights, delta 1e-4 | 199 / 199 | yes | - | 0.00521 (400) | 60.613 (49, unit 98) | 3314 | 63.9 | 604 | 100.5 |
| 5 | current scheme (live WENO5-Z) | 49 / 79 | no (failed_step) | 50 (FAIL_floor_gt_1e-3) | 0.000319 (245) | - | 1826 | 37.9 | 213 | 60.2 |
| 5 | weights frozen in residual, from predictor | 79 / 79 | yes | - | 0.00218 (400) | 6.858 (49, unit 245) | 1743 | 26.8 | 325 | 46.6 |
| 5 | weights frozen in residual, from u_n | 79 / 79 | yes | - | 0.0211 (400) | 59.788 (49, unit 245) | 1711 | 26.0 | 325 | 45.2 |
| 5 | frozen from predictor + one live-weight correction pass | 79 / 79 | yes | - | 0.000266 (400) | 1.034 (49, unit 245) | 2691 | 44.8 | 487 | 75.1 |
| 5 | smoothed weights, delta 1e-6 | 63 / 79 | no (failed_step) | 64 (FAIL_floor_gt_1e-3) | 0.000651 (315) | 1.632 (49, unit 245) | 2334 | 47.1 | 273 | 74.9 |
| 5 | smoothed weights, delta 1e-4 | 79 / 79 | yes | - | 0.00536 (400) | 10.982 (49, unit 245) | 2406 | 48.5 | 322 | 76.6 |
| 10 | current scheme (live WENO5-Z) | 1 / 39 | no (failed_step) | 2 (nonfinite_before_solve) | 0.000583 (10) | - | 82 | 2.0 | 10 | 3.0 |
| 20 | current scheme (live WENO5-Z) | 0 / 19 | no (failed_start) | None (ramp step 3: nonfinite_before_solve) | - (None) | - | 82 | 2.0 | 10 | 2.9 |

### slab with pressure 64³

| rung M | arm | steps done / planned | completed? | failed at step (clause) | error vs WENO5-Z reference (at unit) | worst ratio vs live WENO5-Z over common units (n units, last) | FD-eq f | FD-eq wall s | raw f | raw wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | current scheme (live WENO5-Z) | 399 / 399 | yes | - | 9.15e-06 (400) | - | 5792 | 117.2 | 1239 | 179.2 |
| 2 | current scheme (live WENO5-Z) | 199 / 199 | yes | - | 3.78e-05 (400) | - | 3082 | 62.6 | 637 | 96.4 |
| 3 | current scheme (live WENO5-Z) | 132 / 132 | yes | - | 3.16e-05 (399) | - | 2306 | 48.2 | 444 | 73.9 |
| 5 | current scheme (live WENO5-Z) | 79 / 79 | yes | - | 0.000186 (400) | - | 1554 | 32.2 | 305 | 49.5 |
| 10 | current scheme (live WENO5-Z) | 29 / 39 | no (failed_step) | 30 (cap_hit) | 0.000308 (290) | - | 858 | 18.0 | 169 | 27.4 |
| 10 | weights frozen in residual, from predictor | 39 / 39 | yes | - | 0.00131 (400) | 2.356 (1, unit 290) | 869 | 13.7 | 182 | 23.2 |
| 10 | weights frozen in residual, from u_n | 39 / 39 | yes | - | 0.0105 (400) | 17.944 (1, unit 290) | 827 | 12.8 | 176 | 21.8 |
| 10 | frozen from predictor + one live-weight correction pass | 39 / 39 | yes | - | 0.000524 (400) | 1.013 (1, unit 290) | 1245 | 20.8 | 259 | 34.5 |
| 10 | smoothed weights, delta 1e-6 | 29 / 39 | no (failed_step) | 30 (cap_hit) | 0.000311 (290) | 1.009 (1, unit 290) | 858 | 17.6 | 169 | 26.9 |
| 10 | smoothed weights, delta 1e-4 | 29 / 39 | no (failed_step) | 30 (cap_hit) | 0.000553 (290) | 1.793 (1, unit 290) | 854 | 17.4 | 169 | 26.7 |
| 20 | current scheme (live WENO5-Z) | 2 / 19 | no (failed_step) | 3 (cap_hit) | 0.00112 (40) | - | 184 | 4.1 | 35 | 6.2 |
| 32 | current scheme (live WENO5-Z) | 1 / 11 | no (failed_step) | 2 (nonfinite) | 0.00046 (32) | - | 112 | 2.6 | 20 | 3.9 |
| 50 | current scheme (live WENO5-Z) | 0 / 7 | no (failed_start) | None (ramp step 4: FAIL_floor_gt_1e-3) | - (None) | - | 134 | 3.2 | 22 | 4.7 |

### weak heater 128³

| rung M | arm | steps done / planned | completed? | failed at step (clause) | error vs WENO5-Z reference (at unit) | worst ratio vs live WENO5-Z over common units (n units, last) | FD-eq f | FD-eq wall s | raw f | raw wall s |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | current scheme (live WENO5-Z) | 269 / 269 | yes | - | 6.28e-08 (2700) | - | 2022 | 265.4 | 854 | 546.6 |
| 20 | current scheme (live WENO5-Z) | 134 / 134 | yes | - | 2.13e-07 (2700) | - | 1099 | 164.9 | 412 | 337.5 |
| 50 | current scheme (live WENO5-Z) | 53 / 53 | yes | - | 1.38e-06 (2700) | - | 463 | 75.4 | 173 | 147.0 |
| 90 | current scheme (live WENO5-Z) | 29 / 29 | yes | - | 4.47e-06 (2700) | - | 386 | 67.3 | 131 | 127.7 |
| 300 | current scheme (live WENO5-Z) | 8 / 8 | yes | - | 3.98e-05 (2700) | - | 306 | 70.1 | 75 | 126.1 |
| 400 | current scheme (live WENO5-Z) | 4 / 9 | no (failed_step) | 5 (cap_hit) | 6.09e-05 (1600) | - | 311 | 77.7 | 67 | 137.4 |
| 400 | weights frozen in residual, from predictor | 9 / 9 | yes | - | 0.000841 (4000) | 11.933 (1, unit 1600) | 338 | 70.6 | 91 | 131.6 |
| 400 | weights frozen in residual, from u_n | 9 / 9 | yes | - | 0.00135 (4000) | 21.057 (1, unit 1600) | 337 | 68.8 | 94 | 128.1 |
| 400 | frozen from predictor + one live-weight correction pass | 9 / 9 | yes | - | 0.000259 (4000) | 3.553 (1, unit 1600) | 467 | 92.9 | 125 | 175.4 |
| 400 | smoothed weights, delta 1e-6 | 2 / 9 | no (failed_step) | 3 (cap_hit) | 6.06e-05 (800) | - | 193 | 43.3 | 46 | 81.0 |
| 400 | smoothed weights, delta 1e-4 | 9 / 9 | yes | - | 0.00186 (4000) | 13.373 (1, unit 1600) | 439 | 111.9 | 99 | 202.6 |
| 540 | current scheme (live WENO5-Z) | 1 / 6 | no (failed_step) | 2 (cap_hit) | 1.71e-05 (540) | - | 169 | 40.8 | 39 | 71.4 |
| 675 | current scheme (live WENO5-Z) | 1 / 5 | no (failed_step) | 2 (cap_hit) | 2.72e-05 (675) | - | 271 | 75.2 | 41 | 134.4 |
| 900 | current scheme (live WENO5-Z) | 1 / 3 | no (failed_step) | 2 (nonfinite) | 6.65e-05 (900) | - | 212 | 58.6 | 40 | 101.2 |


## 2. Cloud–shock interaction: 128³ grid check (criterion 1a)

**Test card: the cloud grid check.**
1. *What it decides.*
   - Does the 64³ grid resolve the cloud window well enough for its temporal-error numbers to mean anything?
   - Does the grid change the scheme's ceiling or failure?
   - For the WENO5-Z failure: is the cure resolution or the WENO residual? (criterion 1a)
2. *Setup.*
   - 64³ state: the cloud at t0 = 0.150037, 400 units of Δt_RK3,64 = 1.473e-4.
   - 128³ state: an independent 128³ run of the same case from t = 0, saved at t0 = 0.150017 (1760 units of Δt_RK3,128 = 3.346e-5, same span).
   - References: RK3 at Δt_RK3/4 on each grid, both reconstructions.
   - Scheme cells on 128³: linear 1×, 10×, 62×, 75×; WENO5-Z 1×, 2×, 5×.
3. *Formulas.*
   - R(u)_I = (1/8) Σ_{8 children of I} u, the conservative 2×2×2 average (`E31_lock_scheme/code/CDX/cdx_state.py:51-57`).
   - d(t) = R(u_128(t)) − u_64(t), with u_64 linearly interpolated in time between saved 64³ states (`CDX/cdx_dx_diff.py:1-14, 52-53`).
   - Reported:
     - the scheme norm ‖d‖, with the 64³ state's scales (§0.1; `e31_rescore.py:23-28`);
     - per variable, ‖d_i‖₂ / ‖u_64,i‖₂ (`cdx_state.py:71-78`);
     - the identity Σ R(u)(2Δx)³ = Σ u Δx³.
   - Compared with e(M), our temporal error at each 64³ rung, and with e_ref, the reference's own temporal error bar (2.9e-10 linear, 9.8e-9 WENO5-Z).
4. *Procedure.*
   - (i) Build the 128³ state and check its identity.
   - (ii) Run the RK3 references on 128³ (both reconstructions).
   - (iii) Run the 128³ scheme cells.
   - (iv) Compute d at 10 times (both arms).
   - (v) Judge (`stage1/preS1_judge.py:170-220`).
5. *Criterion (formula).*
   - PASS ⇔ documented ∧ max_t ‖d(t)‖ ≤ 1e-2 (`preS1_judge.py:16, 60, 214`) ∧ the coarse grid resolves the window's physics.
   - "Dominates" ⇔ ‖d‖ > e(M_ceiling). "Changes the ceiling" ⇔ completion at some rung differs between the grids.
   - If both hold, the verdict states it, and for WENO cases the fix is called "resolution".
   - My reading of "resolves" adds: per-variable ‖d_i‖/‖u_i‖ ≤ 1e-2.
6. *Result and verdict:* below.

**What was measured.** The grid difference is d = R(u_128) − u_64, taken at the same time t.
- R is the 2×2×2 conservative average, the restriction from 128³ to 64³. Its identity check on the totals is 3.5e-16.
- u_64 is the 64³ reference, interpolated in time to the 128³ time. The nearest stored state agrees to 3 digits.
- u_128 comes from an independent 128³ run of the same physical setup, started at t = 0 and saved at the 64³ window's start time.
- d is sampled 10 times over the whole 64³ window (units 0 to 400, t = 0.1500 to 0.2090), on both reconstructions. All 20 rows are present.

**Result:**
- The scheme norm of d is 5.6e-3 to 9.9e-3 (linear) and 4.8e-3 to 7.2e-3 (WENO5-Z).
- Per variable, d is 2.3 to 3.4 % in density and 2.4 to 5.8 % in energy. In the two transverse momenta it is **16 to 25 %**.
- d is already 5.8e-3 at the window's start and does not grow (max over start: 1.7 linear, 1.2 WENO5-Z). The grids disagree on the state they inherit from the shock's passage up to t = 0.15, not on how the window evolves.

**Against the temporal error at each rung** (64³, linear, exact products; temporal error bar of the reference 2.9e-10):

| rung M | our error at window end | grid difference d (scheme norm) over our error |
|---|---|---|
| 1 | 1.25e-9 | 5.7e6× (end) / 7.9e6× (max) |
| 2 | 4.74e-9 | 1.5e6× / 2.1e6× |
| 5 | 5.32e-8 | 1.3e5× / 1.9e5× |
| 10 | 7.47e-7 | 9.6e3× / 1.3e4× |
| 20 | 1.11e-5 | 640× / 890× |
| 50 | 3.67e-4 | 19× / 27× |
| 62 (ceiling) | 8.26e-4 (unit 372) | 8.6× / 12× |

**What "limited by resolution" means numerically.**
- (i) The grid difference exceeds our time-integration error at every completing rung, by 8.6× at the ceiling and up to 10⁷× at 1×.
- (ii) The coarse grid does not resolve the transverse momentum: 16–25 % grid difference. It passes the declared scheme-norm tolerance of 1e-2 by only 1 % (9.9e-3).
- (iii) The grid moves the ceiling. In step-ratio units, 75× fails on 64³ (step 2, nonfinite) but completes on 128³ (7.23e-5; 62× gives 3.36e-5). In physical step the 128³ ceiling is smaller, since Δt_RK3 is 4.4× smaller there.

So every cloud error number on 64³ measures the time integrator against the same-grid reference. None of them is a PDE error.

**Is the cloud's WENO fix "resolution" or "WENO residual"? WENO residual.** On 128³, live WENO5-Z still fails:
- 1× at step 863 of 1761;
- 2× at step 712 of 880;
- 5× at step 27 of 351;
- all by the pass cap.

The finer grid delays the failure but does not remove it. The failure is the weights switching inside the Newton solve, and the correction-pass arm cures it on 64³ (§1). Resolution is a separate limitation on top. The fix on 128³ was not run.

**Verdict 1a, cloud:** documented; **resolution-limited, not a clean PASS**. For Stage 1 this has no direct effect, since the cloud is not in the trimmed Stage 1. If the cloud enters a later stage, run it on 128³, or label every number as time-integration error against the same-grid reference.

## 3. Taylor–Green late window: 128³ → 64³ grid check (criterion 1a)

**Test card: the Taylor–Green grid check.**
1. *What it decides.* The same question as the cloud check, for the Taylor–Green late window on 64³ and 128³. The 128³ grid is a Stage-1 cost case.
2. *Setup.* Taylor–Green late window, linear upwind-5:
   - 64³: Δt_RK3 = 4.080e-4, extended window 600 units from t0 = 1.2000;
   - 128³: Δt_RK3 = 1.020e-4, 1200 units;
   - existing RK3 Δt_RK3/4 references.
3. *Formulas.* The same R, d, norm and per-variable ratio as for the cloud (`E31_lock_scheme/code/DXA/dxa_dx_diff.py:1-14, 55-56`, reusing `cdx_state.restrict2` / `rel_l2_per_var` and `e31_rescore.norm_err`).
4. *Procedure.*
   - (i) State check of the 64/128 pair.
   - (ii) Compute d at 13 times, 128³ units 0 to 1200.
   - (iii) Judge (`preS1_judge.py:170-220`).
5. *Criterion.* As for the cloud.
6. *Result and verdict:* below.

**What was measured.** The same d = R(u_128) − u_64 at 13 times, t = 1.2000 to 1.3224 (128³ units 0 to 1200), linear upwind-5. The restriction identity is 2.1e-16.

**Result:**
- The scheme norm of d grows monotonically from 9.6e-4 to 1.44e-3.
- Per variable it is at most 8.4e-3 (z-momentum), and 2e-4 in density and energy.
- Against the 64³ temporal error: 97 to 145× our ceiling error (98×: 9.94e-6). It is 2.5e5× at 10× (5.74e-9). The reference error bar is 2.8e-12.

**Verdict 1a, Taylor–Green late window 64³ and 128³: PASS (provisional), confirmed from the file.** The coarse grid resolves the window: all variables are within 1 % and the scheme norm is 1.44e-3, under the 1e-2 tolerance. As for the cloud, the accuracy numbers are time-integration error against the same-grid reference.

**Why only provisional:**
- (1) Coverage is t ≤ 1.3224. That is the whole 128³ window, but only units 0 to 300 of the 64³ extended window (600 units). The 64³ ceiling cell ends at unit 588, outside the covered span. Growth is smooth, about 1.5× over the covered span, so the result there is an extrapolation.
- (2) No scheme cells were paired across the two grids, so a grid effect on the ceiling cannot be measured. The 64³ ceiling is 98× and the 128³ ceiling 200×, in their own step units, from separate ladders.
- (3) The 128³ verdict is inferred from 64³ resolving; there is no 256³ run.
- (4) The 128³ state is admitted by the wrapper-versus-stepper verification rule. The re-check that records this admission was deployed at 12:09 but not submitted.

**What it means for Stage 1.** The Taylor–Green 128³ cells in Stage 1 are cost cells (120×, 200×), and their f and wall do not depend on the grid verdict. Their error columns are time-integration error against the same-grid reference.

**Full per-cell ladders behind §2 and §3** (exact products; FD-equivalent cost headline, raw beside; error against the same-grid reference). The cloud and Taylor–Green 64³/128³ ladders are below; the dx difference per variable and time follows them.



#### cloud–shock interaction 64³, linear upwind-5

| rung M | steps done / planned | completed? | error vs same-grid reference (at unit) | FD-eq f | FD-eq wall s | raw f | raw wall s |
|---|---|---|---|---|---|---|---|
| 1 | 399 / 399 | yes | 1.25e-09 (400) | 5616 | 97.0 | 1204 | 138.7 |
| 2 | 199 / 199 | yes | 4.74e-09 (400) | 2816 | 48.9 | 604 | 69.6 |
| 5 | 79 / 79 | yes | 5.32e-08 (400) | 1428 | 26.8 | 244 | 37.9 |
| 10 | 39 / 39 | yes | 7.47e-07 (400) | 740 | 14.6 | 124 | 20.4 |
| 20 | 19 / 19 | yes | 1.11e-05 (400) | 484 | 10.6 | 67 | 14.5 |
| 50 | 7 / 7 | yes | 0.000367 (400) | 496 | 12.7 | 34 | 17.1 |
| 62 | 5 / 5 | yes | 0.000826 (372) | 592 | 16.2 | 28 | 21.5 |
| 75 | 1 / 4 | no (failed_step, step 2 nonfinite_before_solve) | 3.3e-05 (75) | 122 | 2.9 | 17 | 3.8 |
| 100 | 1 / 3 | no (failed_step, step 2 nonfinite_before_solve) | 0.000122 (100) | 148 | 3.6 | 17 | 4.9 |

#### cloud–shock interaction 128³, linear upwind-5

| rung M | steps done / planned | completed? | error vs same-grid reference (at unit) | FD-eq f | FD-eq wall s | raw f | raw wall s |
|---|---|---|---|---|---|---|---|
| 1 | 1761 / 1761 | yes | 1.34e-10 (1762) | 24680 | 2367.7 | 5290 | 3973.8 |
| 10 | 175 / 175 | yes | 2.61e-08 (1760) | 2914 | 315.2 | 556 | 510.4 |
| 62 | 27 / 27 | yes | 3.36e-05 (1736) | 760 | 107.1 | 94 | 162.3 |
| 75 | 22 / 22 | yes | 7.23e-05 (1725) | 778 | 114.0 | 82 | 171.6 |

#### cloud–shock interaction 128³, live WENO5-Z (failed cells: no in-run error recorded, not yet rescored)

| rung M | steps done / planned | completed? | error vs same-grid reference (at unit) | FD-eq f | FD-eq wall s | raw f | raw wall s |
|---|---|---|---|---|---|---|---|
| 1 | 862 / 1761 | no (failed_step, step 863 cap_hit) | - (None) | 12196 | 1237.8 | 2601 | 2271.1 |
| 2 | 711 / 880 | no (failed_step, step 712 cap_hit) | - (None) | 10356 | 1061.7 | 2186 | 1942.2 |
| 5 | 26 / 351 | no (failed_step, step 27 cap_hit) | - (None) | 526 | 57.7 | 93 | 104.3 |

#### Taylor–Green late window 64³, linear upwind-5

| rung M | steps done / planned | completed? | error vs same-grid reference (at unit) | FD-eq f | FD-eq wall s | raw f | raw wall s |
|---|---|---|---|---|---|---|---|
| 2 | 99 / 99 | yes | 1.29e-10 (200) | 2010 | 35.5 | 403 | 50.7 |
| 5 | 39 / 39 | yes | 1.32e-09 (200) | 1044 | 20.6 | 163 | 28.9 |
| 10 | 59 / 59 | yes | 5.74e-09 (600) | 1950 | 41.5 | 243 | 57.6 |
| 20 | 29 / 29 | yes | 4.78e-08 (600) | 1210 | 28.7 | 110 | 39.1 |
| 40 | 14 / 14 | yes | 6.22e-07 (600) | 1278 | 36.3 | 59 | 47.7 |
| 80 | 6 / 6 | yes | 5.38e-06 (560) | 3830 | 175.2 | 42 | 211.0 |
| 98 | 5 / 5 | yes | 9.94e-06 (588) | 5698 | 256.7 | 50 | 310.1 |
| 120 | 1 / 4 | no (failed_step, step 2 cap_hit) | 3.77e-06 (120) | 2448 | 108.7 | 30 | 131.5 |

#### Taylor–Green late window 128³, linear upwind-5

| rung M | steps done / planned | completed? | error vs same-grid reference (at unit) | FD-eq f | FD-eq wall s | raw f | raw wall s |
|---|---|---|---|---|---|---|---|
| 2 | 199 / 199 | yes | 1.53e-10 (400) | 2816 | 277.9 | 604 | 460.9 |
| 5 | 79 / 79 | yes | 3.08e-11 (400) | 1666 | 174.2 | 323 | 285.3 |
| 10 | 119 / 119 | yes | 1.08e-09 (1200) | 2870 | 326.4 | 468 | 525.4 |
| 20 | 59 / 59 | yes | 1.14e-09 (1200) | 1952 | 248.5 | 249 | 389.2 |
| 40 | 29 / 29 | yes | 2.7e-08 (1200) | 1684 | 245.4 | 156 | 371.8 |
| 80 | 14 / 14 | yes | 2.04e-07 (1200) | 1542 | 276.1 | 70 | 397.8 |
| 120 | 9 / 9 | yes | 6.02e-07 (1200) | 2334 | 456.5 | 49 | 645.4 |
| 150 | 7 / 7 | yes | 9.05e-07 (1200) | 3592 | 703.3 | 49 | 996.2 |
| 200 | 5 / 5 | yes | 1.29e-06 (1200) | 8350 | 1711.1 | 65 | 2396.4 |
| 245 | 1 / 3 | no (failed_step, step 2 cap_hit) | - (None) | 2470 | 486.9 | 35 | 688.1 |
| 300 | 1 / 3 | no (failed_step, step 2 FAIL_floor_gt_1e-3) | 9.43e-07 (300) | 1840 | 363.3 | 35 | 512.7 |


**dx difference per variable and time** (relative L2 per variable of d = R(u_128) − u_64; scheme norm of §0.1):


#### cloud grid check, linear upwind-5 arm (temporal error bar of the 64^3 reference: 2.9e-10)

| time t (64^3 unit) | scheme norm of d | density | x-momentum | y-momentum | z-momentum | energy |
|---|---|---|---|---|---|---|
| 0.15002 (0) | 5.83e-03 | 0.025 | 0.052 | 0.245 | 0.244 | 0.032 |
| 0.15671 (45) | 5.68e-03 | 0.027 | 0.055 | 0.218 | 0.221 | 0.035 |
| 0.16340 (91) | 5.59e-03 | 0.030 | 0.051 | 0.176 | 0.177 | 0.033 |
| 0.17009 (136) | 7.44e-03 | 0.030 | 0.057 | 0.174 | 0.178 | 0.037 |
| 0.17678 (182) | 9.31e-03 | 0.033 | 0.073 | 0.181 | 0.181 | 0.047 |
| 0.18347 (227) | 9.89e-03 | 0.034 | 0.079 | 0.173 | 0.171 | 0.050 |
| 0.19016 (272) | 7.69e-03 | 0.032 | 0.071 | 0.170 | 0.166 | 0.046 |
| 0.19686 (318) | 6.76e-03 | 0.029 | 0.064 | 0.170 | 0.175 | 0.040 |
| 0.20355 (363) | 6.47e-03 | 0.029 | 0.070 | 0.172 | 0.175 | 0.045 |
| 0.20897 (400) | 7.14e-03 | 0.034 | 0.089 | 0.168 | 0.167 | 0.058 |

#### cloud grid check, WENO5-Z arm (temporal error bar of the 64^3 reference: 9.8e-09)

| time t (64^3 unit) | scheme norm of d | density | x-momentum | y-momentum | z-momentum | energy |
|---|---|---|---|---|---|---|
| 0.15002 (0) | 5.83e-03 | 0.025 | 0.052 | 0.245 | 0.244 | 0.032 |
| 0.15671 (45) | 5.33e-03 | 0.025 | 0.049 | 0.221 | 0.224 | 0.031 |
| 0.16340 (91) | 5.21e-03 | 0.026 | 0.045 | 0.183 | 0.181 | 0.028 |
| 0.17009 (136) | 5.60e-03 | 0.025 | 0.040 | 0.172 | 0.172 | 0.025 |
| 0.17678 (182) | 6.58e-03 | 0.026 | 0.043 | 0.174 | 0.178 | 0.027 |
| 0.18347 (227) | 7.20e-03 | 0.027 | 0.049 | 0.169 | 0.167 | 0.030 |
| 0.19016 (272) | 6.50e-03 | 0.026 | 0.049 | 0.169 | 0.169 | 0.030 |
| 0.19686 (318) | 5.76e-03 | 0.025 | 0.045 | 0.173 | 0.178 | 0.027 |
| 0.20355 (363) | 4.94e-03 | 0.023 | 0.039 | 0.171 | 0.176 | 0.024 |
| 0.20897 (400) | 4.84e-03 | 0.024 | 0.047 | 0.165 | 0.164 | 0.029 |

#### Taylor-Green grid check, linear upwind-5 arm (temporal error bar of the 64^3 reference at T: 2.8e-12)

| time t (128^3 unit) | scheme norm of d | density | x-momentum | y-momentum | z-momentum | energy |
|---|---|---|---|---|---|---|
| 1.2000 (0) | 9.60e-04 | 1.52e-04 | 2.17e-03 | 3.62e-03 | 5.88e-03 | 1.48e-04 |
| 1.2102 (100) | 9.89e-04 | 1.52e-04 | 2.22e-03 | 3.77e-03 | 6.02e-03 | 1.47e-04 |
| 1.2204 (200) | 1.02e-03 | 1.57e-04 | 2.25e-03 | 3.92e-03 | 6.19e-03 | 1.53e-04 |
| 1.2306 (300) | 1.05e-03 | 1.60e-04 | 2.30e-03 | 4.08e-03 | 6.37e-03 | 1.56e-04 |
| 1.2408 (400) | 1.09e-03 | 1.61e-04 | 2.35e-03 | 4.25e-03 | 6.56e-03 | 1.56e-04 |
| 1.2510 (500) | 1.13e-03 | 1.65e-04 | 2.40e-03 | 4.43e-03 | 6.76e-03 | 1.58e-04 |
| 1.2612 (600) | 1.17e-03 | 1.70e-04 | 2.47e-03 | 4.62e-03 | 6.96e-03 | 1.61e-04 |
| 1.2714 (700) | 1.21e-03 | 1.76e-04 | 2.54e-03 | 4.81e-03 | 7.18e-03 | 1.64e-04 |
| 1.2816 (800) | 1.26e-03 | 1.81e-04 | 2.61e-03 | 5.00e-03 | 7.40e-03 | 1.68e-04 |
| 1.2918 (900) | 1.30e-03 | 1.86e-04 | 2.70e-03 | 5.19e-03 | 7.64e-03 | 1.72e-04 |
| 1.3020 (1000) | 1.35e-03 | 1.90e-04 | 2.78e-03 | 5.37e-03 | 7.89e-03 | 1.75e-04 |
| 1.3122 (1100) | 1.39e-03 | 1.95e-04 | 2.87e-03 | 5.56e-03 | 8.14e-03 | 1.79e-04 |
| 1.3224 (1200) | 1.44e-03 | 2.00e-04 | 2.97e-03 | 5.75e-03 | 8.39e-03 | 1.84e-04 |


## 4. Cheap wins (criterion 1b)

**Test card: the cheap wins.**
1. *What it decides.* Which of three cheap switches joins the Stage-1 base. A switch joins only if it wins on every case.
2. *Setup.*
   - All eleven cases of §0.3. For each case, the low, mid and ceiling rungs of the current scheme's table (listed per case below).
   - Exact products, linear upwind-5, ramp start; errors against the Stage-0 references.
   - The combination E1 1.0 + FFT runs at the mid rung only.
3. *Formulas.*
   - **E1 factor** (`X1_autonomous_improvements/code/x1_run.py:163-176`):
     - The E1 clause of §0.1 becomes ŝ_k ≤ F_E1 · e_est, with F_E1 = 0.1 → 1.0 or 0.3.
     - It is implemented by scaling ŝ by 0.1/F_E1 inside `E1Rule.shat`, so it also changes when E1 forces a true-residual evaluation (`e15_gpu.py:298-305`).
     - The guard ‖G_k‖ ≤ c‖G⁰‖ is unchanged.
   - **FFT heat preconditioner** (`x1_run.py:197-212, 217-258, 260-316`):
     - The heat block of each pole factor (coefficients c0, c1; complex for complex pole pairs) is solved by COCG/CG to τ_CG = 1e-3.
     - Its operator is B_c y = c0 D y + c1 Δt ∇_h·(κ ∇_h y), as coded by `e6_core._poly_B` on the temperature form.
     - Current preconditioner: Jacobi, i.e. diag B_c.
     - Switch: M⁻¹ r = W⁻¹ 𝔉⁻¹[ 𝔉(W⁻¹ r) / σ(k) ], with σ(k) = c0 D̄ + c1 Δt κ̄ λ(k).
     - λ(k) = Σ_a Re[g(θ_a)(1 − e^{−iθ_a})]/Δx_a², with g(θ) = (e^{−iθ} − 27 + 27e^{iθ} − e^{2iθ})/24 and θ_a = 2πk_a/N_a. This is the symbol of the 4th-order face-gradient Laplacian (lines 197-212).
     - κ̄ = the three-axis average of the mean face conductivity; D̄ = mean(D) (lines 277-278).
     - W = (diag B_c / a0)^{1/2}, with a0 = c0 D̄ − c1 Δt (27/12) κ̄ Σ_a 1/Δx_a² (lines 288-290).
     - So the switch inverts the constant-coefficient operator at the mean conductivity exactly, by FFT.
   - Accounting: §0.4.
4. *Procedure.*
   - (i) Run the identity cell.
   - (ii) For each case and rung: the current-scheme cell (already recorded), then each switch (one change), then the combination at the mid rung.
   - (iii) Build the tables (`E31_lock_scheme/code/WINS/wins_tables.py`) and run the judge.
5. *Criterion (formula)* (`wins_tables.py:25-33, 45, 75-90`). Per cell, with base = the current scheme at the same rung:
   - LOSS ⇔ (base completed ∧ switch failed) ∨ e_sw/e_base > 1.10 ∨ W_eq,sw/W_eq,base > 1.02.
   - WIN ⇔ ¬LOSS ∧ W_eq,sw/W_eq,base ≤ 0.98. Otherwise NEUTRAL.
   - A case is LOSS if any cell loses; WIN if at least one cell wins and none loses.
   - **LOCK ⇔ ∀ cases with an admissible rung: case = WIN.**
6. *Result and verdict:* below. Sanaa's equal-error and heater analyses are in §4A and §4B.

**The three switches**, each against the current scheme (exact products, linear upwind-5, ramp start) on the same rung:
- **E1 factor 1.0**: the E1 acceptance test's factor goes from 0.1 to 1.0, so a step is accepted once the solve error is below the full local-error estimate instead of a tenth of it.
- **E1 factor 0.3**: the same idea, with factor 0.3.
- **FFT heat preconditioner**: the heat-block complex solves use a diagonally scaled FFT preconditioner instead of Jacobi.

**Lock rule (orders 1b).** A switch is LOCKED only if it wins on EVERY case. Per cell, the declared thresholds are:
- LOSS if the switch fails where the current scheme completed (ceiling lost), or the error ratio is > 1.10, or the FD-equivalent wall ratio is > 1.02;
- WIN if the FD-equivalent wall ratio is ≤ 0.98 with no loss;
- NEUTRAL otherwise.

A case is LOSS if any rung loses. The blast is n/a, because the current scheme fails on every rung there.

**Lock verdicts. No switch locks:**

| switch | cases where it loses (cell, reason) | cases where it wins | lock |
|---|---|---|---|
| E1 factor 1.0 | Taylor–Green largest-Mach 64³ (150× fails at its last step, floor clause; the current scheme completes); Taylor–Green late 64³ (98×: error 1.18×; 10×: wall 1.026); Kelvin–Helmholtz lowest stiffness (5×: wall 1.023) | Kelvin–Helmholtz largest Mach (5×: wall 0.850); slab (2×: 0.913; 20×: 0.977); weak heater 50× / 90× (0.957 / 0.854; 400× missing) | **NOT LOCKED** |
| E1 factor 0.3 | Taylor–Green largest-Mach 64³ (150× fails; 50×: wall 1.021); Taylor–Green late 64³ (98×: error 1.13×); Kelvin–Helmholtz lowest stiffness (5×: 1.020); hot bump (500×: 1.026) | Kelvin–Helmholtz largest Mach (5×: 0.856; 173×: 0.979) | **NOT LOCKED** |
| FFT heat preconditioner | Taylor–Green largest-Mach 64³ (150× fails, pass cap; 10×: wall 1.056); both Kelvin–Helmholtz states (5×: 1.067 / 1.093); slab (2×: 1.072; 5×: 1.111); cloud (5×: 1.066; 20×: 1.041); hot bump (100×: 1.096); strong heater (90×: 1.195; 450×: 1.255); weak heater (50×: 1.220; 90×: 1.225) | Taylor–Green late window 64³ and 128³ only (heat CG per M⁻¹ 41 → 12; walls 0.75–0.96) | **NOT LOCKED** |

**These verdicts do not rest on wall noise.** The base cells ran earlier, on other nodes, so wall ratios of ±3 % are noise level. Each switch also has a loss far outside that band:
- All three lose the Taylor–Green largest-Mach 150× ceiling. There the current scheme itself needs 9 of its 10 passes on the last step, a marginal cell, but the rule forbids losing a ceiling.
- Both E1 switches raise the error by 1.13–1.18× at the Taylor–Green late-window ceiling.
- The FFT preconditioner costs 1.20–1.26× wall on both heaters, because heat CG barely improves outside Taylor–Green (83.6 → 81.6 iterations per M⁻¹ on the strong heater 90×).

The Stage-1 base therefore gains no cheap win.

**The "PENDING" in the earlier judge output (124 cells vs 113 expected): reconciled. Cells were missing, and the judge also had a precedence defect. Not a contradiction, so not a STOP.**
- *Counts.* 113 switch cells were queued: 90 are recorded and 23 missing. The 124 is the 90 recorded switch cells plus the 34 current-scheme base cells.
- *Why 23 are missing.* The first cheap-wins job (5 h 32 min) completed. Its successor (queued 05:38) is absent from the scheduler's accounting at 12:12. The ceilings, ordered last, never ran:
  - slab 20× (factor 0.3, FFT);
  - cloud 62×, blast 20×, hot bump 2000× and 2450×, strong heater 2250×, weak heater 400×, Taylor–Green 128³ 200× (all three switches each).
- *Judge defect.* `code/WINS/wins_tables.py` ranked PENDING above LOSS, both per case and in the lock row. A finished LOSS was therefore printed as PENDING whenever any cell was missing, and `preS1_judge.py` then held every case on "wins pending".
- No missing cell can change a lock verdict: each switch already has final losses on 3 to 9 cases.
- *Fix* (this commit): a recorded LOSS, or a final NEUTRAL, now outranks PENDING. Unit checks: 6/6 for the new lock function, 20/20 for the judge's existing unit file.
- After regeneration only five case-verdict lines and the lock row changed. Every per-cell verdict is unchanged. The lock row now reads "not lockable" for all three switches.
- The 23 missing cells are not needed for any decision. They may run later at low priority, for completeness only.

**Full per-case table** (cell by cell, with the lock rule applied to each cell):


### Taylor–Green vortex 64³, largest-Mach accuracy window

| rung M | switch | completed? (steps) | error vs reference at window end | error ratio vs current | FD-eq f (ratio) | FD-eq wall s (ratio) | raw f / tangents / raw wall s (raw wall ratio) | lock-rule verdict for this cell |
|---|---|---|---|---|---|---|---|---|
| 10 | current scheme | yes (39) | 6.92e-09 | - | 1122 (-) | 23.4 (-) | 162 / 960 / 32.4 (-) | - |
| 10 | E1 factor 1.0 | yes (39) | 7.04e-09 | 1.018 | 780 (0.695) | 16.0 (0.686) | 124 / 656 / 22.2 (0.685) | WIN |
| 10 | E1 factor 0.3 | yes (39) | 7.02e-09 | 1.015 | 820 (0.731) | 17.1 (0.732) | 128 / 692 / 23.5 (0.727) | WIN |
| 10 | FFT heat preconditioner | yes (39) | 6.92e-09 | 1.000 | 1122 (1.000) | 24.7 (1.056) | 162 / 960 / 33.6 (1.037) | LOSS (wall x1.06) |
| 50 | current scheme | yes (23) | 1.44e-06 | - | 1724 (-) | 48.0 (-) | 107 / 1617 / 63.2 (-) | - |
| 50 | E1 factor 1.0 | yes (23) | 1.46e-06 | 1.013 | 1712 (0.993) | 47.8 (0.997) | 105 / 1607 / 62.9 (0.995) | NEUTRAL |
| 50 | E1 factor 0.3 | yes (23) | 1.43e-06 | 0.995 | 1734 (1.006) | 49.0 (1.021) | 106 / 1628 / 64.3 (1.018) | LOSS (wall x1.02) |
| 50 | FFT heat preconditioner | yes (23) | 1.42e-06 | 0.989 | 1730 (1.003) | 45.4 (0.946) | 107 / 1623 / 60.8 (0.962) | WIN |
| 50 | E1 1.0 + FFT (combination) | yes (23) | 1.45e-06 | 1.012 | 1748 (1.014) | 46.3 (0.965) | 105 / 1643 / 61.6 (0.974) | WIN |
| 150 | current scheme | yes (7) | 9.28e-05 | - | 11406 (-) | 535.7 (-) | 83 / 11323 / 642.9 (-) | - |
| 150 | E1 factor 1.0 | no: failed_step (7) | - | - | 9574 (0.839) | 462.5 (0.863) | 73 / 9501 / 551.4 (0.858) | LOSS (arm fails) |
| 150 | E1 factor 0.3 | no: failed_step (7) | - | - | 9588 (0.841) | 459.6 (0.858) | 74 / 9514 / 549.5 (0.855) | LOSS (arm fails) |
| 150 | FFT heat preconditioner | no: failed_step (7) | - | - | 11414 (1.001) | 458.5 (0.856) | 83 / 11331 / 565.0 (0.879) | LOSS (arm fails) |

### Taylor–Green vortex 64³, late window

| rung M | switch | completed? (steps) | error vs reference at window end | error ratio vs current | FD-eq f (ratio) | FD-eq wall s (ratio) | raw f / tangents / raw wall s (raw wall ratio) | lock-rule verdict for this cell |
|---|---|---|---|---|---|---|---|---|
| 10 | current scheme | yes (59) | 5.74e-09 | - | 1950 (-) | 41.5 (-) | 243 / 1707 / 57.6 (-) | - |
| 10 | E1 factor 1.0 | yes (59) | 5.74e-09 | 1.000 | 1950 (1.000) | 42.6 (1.026) | 243 / 1707 / 58.6 (1.016) | LOSS (wall x1.03) |
| 10 | E1 factor 0.3 | yes (59) | 5.74e-09 | 1.000 | 1950 (1.000) | 42.6 (1.027) | 243 / 1707 / 58.6 (1.017) | LOSS (wall x1.03) |
| 10 | FFT heat preconditioner | yes (59) | 5.74e-09 | 1.000 | 1950 (1.000) | 39.8 (0.961) | 243 / 1707 / 55.9 (0.970) | WIN |
| 40 | current scheme | yes (14) | 6.22e-07 | - | 1278 (-) | 36.3 (-) | 59 / 1219 / 47.7 (-) | - |
| 40 | E1 factor 1.0 | yes (14) | 6.24e-07 | 1.003 | 1206 (0.944) | 34.5 (0.950) | 57 / 1149 / 45.3 (0.949) | WIN |
| 40 | E1 factor 0.3 | yes (14) | 6.24e-07 | 1.003 | 1206 (0.944) | 34.2 (0.943) | 57 / 1149 / 45.1 (0.946) | WIN |
| 40 | FFT heat preconditioner | yes (14) | 6.22e-07 | 1.000 | 1278 (1.000) | 30.8 (0.850) | 59 / 1219 / 42.3 (0.887) | WIN |
| 40 | E1 1.0 + FFT (combination) | yes (14) | 6.24e-07 | 1.003 | 1206 (0.944) | 28.7 (0.793) | 57 / 1149 / 39.6 (0.831) | WIN |
| 98 | current scheme | yes (5) | 9.94e-06 | - | 5698 (-) | 256.7 (-) | 50 / 5648 / 310.1 (-) | - |
| 98 | E1 factor 1.0 | yes (5) | 1.17e-05 | 1.179 | 4274 (0.750) | 195.3 (0.761) | 42 / 4232 / 235.3 (0.759) | LOSS (error x1.18) |
| 98 | E1 factor 0.3 | yes (5) | 1.12e-05 | 1.126 | 4678 (0.821) | 213.0 (0.830) | 44 / 4634 / 256.9 (0.829) | LOSS (error x1.13) |
| 98 | FFT heat preconditioner | yes (5) | 9.89e-06 | 0.994 | 5698 (1.000) | 212.8 (0.829) | 50 / 5648 / 265.7 (0.857) | WIN |

### Kelvin–Helmholtz 64³, lowest stiffness

| rung M | switch | completed? (steps) | error vs reference at window end | error ratio vs current | FD-eq f (ratio) | FD-eq wall s (ratio) | raw f / tangents / raw wall s (raw wall ratio) | lock-rule verdict for this cell |
|---|---|---|---|---|---|---|---|---|
| 5 | current scheme | yes (79) | 3.57e-08 | - | 1848 (-) | 37.1 (-) | 268 / 1580 / 51.9 (-) | - |
| 5 | E1 factor 1.0 | yes (79) | 3.57e-08 | 1.000 | 1848 (1.000) | 37.9 (1.023) | 268 / 1580 / 52.7 (1.015) | LOSS (wall x1.02) |
| 5 | E1 factor 0.3 | yes (79) | 3.57e-08 | 1.000 | 1848 (1.000) | 37.8 (1.020) | 268 / 1580 / 52.6 (1.013) | LOSS (wall x1.02) |
| 5 | FFT heat preconditioner | yes (79) | 3.57e-08 | 1.000 | 1848 (1.000) | 39.6 (1.067) | 268 / 1580 / 54.4 (1.048) | LOSS (wall x1.07) |
| 20 | current scheme | yes (19) | 1.21e-06 | - | 976 (-) | 24.1 (-) | 67 / 909 / 32.6 (-) | - |
| 20 | E1 factor 1.0 | yes (19) | 1.21e-06 | 1.000 | 976 (1.000) | 24.3 (1.010) | 67 / 909 / 32.9 (1.007) | NEUTRAL |
| 20 | E1 factor 0.3 | yes (19) | 1.21e-06 | 1.000 | 976 (1.000) | 24.4 (1.014) | 67 / 909 / 33.0 (1.012) | NEUTRAL |
| 20 | FFT heat preconditioner | yes (19) | 1.21e-06 | 1.000 | 976 (1.000) | 24.4 (1.012) | 67 / 909 / 32.9 (1.009) | NEUTRAL |
| 20 | E1 1.0 + FFT (combination) | yes (19) | 1.21e-06 | 1.000 | 976 (1.000) | 24.6 (1.019) | 67 / 909 / 33.2 (1.017) | NEUTRAL |
| 61 | current scheme | yes (5) | 4.7e-05 | - | 3210 (-) | 144.9 (-) | 33 / 3177 / 174.8 (-) | - |
| 61 | E1 factor 1.0 | yes (5) | 4.7e-05 | 1.000 | 3210 (1.000) | 145.5 (1.004) | 33 / 3177 / 175.5 (1.004) | NEUTRAL |
| 61 | E1 factor 0.3 | yes (5) | 4.7e-05 | 1.000 | 3210 (1.000) | 145.7 (1.005) | 33 / 3177 / 175.7 (1.005) | NEUTRAL |
| 61 | FFT heat preconditioner | yes (5) | 4.7e-05 | 1.000 | 3210 (1.000) | 137.0 (0.946) | 33 / 3177 / 167.1 (0.956) | WIN |

### Kelvin–Helmholtz 64³, largest Mach

| rung M | switch | completed? (steps) | error vs reference at window end | error ratio vs current | FD-eq f (ratio) | FD-eq wall s (ratio) | raw f / tangents / raw wall s (raw wall ratio) | lock-rule verdict for this cell |
|---|---|---|---|---|---|---|---|---|
| 5 | current scheme | yes (79) | 1.96e-07 | - | 1354 (-) | 24.6 (-) | 275 / 1079 / 34.8 (-) | - |
| 5 | E1 factor 1.0 | yes (79) | 1.96e-07 | 1.000 | 1144 (0.845) | 20.9 (0.850) | 244 / 900 / 29.4 (0.844) | WIN |
| 5 | E1 factor 0.3 | yes (79) | 1.96e-07 | 1.000 | 1144 (0.845) | 21.1 (0.856) | 244 / 900 / 29.6 (0.851) | WIN |
| 5 | FFT heat preconditioner | yes (79) | 1.96e-07 | 1.000 | 1366 (1.009) | 26.9 (1.093) | 277 / 1089 / 37.2 (1.069) | LOSS (wall x1.09) |
| 50 | current scheme | yes (23) | 7.27e-05 | - | 988 (-) | 24.6 (-) | 93 / 895 / 33.1 (-) | - |
| 50 | E1 factor 1.0 | yes (23) | 7.27e-05 | 1.000 | 988 (1.000) | 24.7 (1.005) | 93 / 895 / 33.2 (1.002) | NEUTRAL |
| 50 | E1 factor 0.3 | yes (23) | 7.27e-05 | 1.000 | 988 (1.000) | 24.9 (1.010) | 93 / 895 / 33.3 (1.007) | NEUTRAL |
| 50 | FFT heat preconditioner | yes (23) | 7.29e-05 | 1.002 | 996 (1.008) | 26.1 (1.061) | 93 / 903 / 34.6 (1.044) | LOSS (wall x1.06) |
| 50 | E1 1.0 + FFT (combination) | yes (23) | 7.29e-05 | 1.002 | 996 (1.008) | 26.2 (1.066) | 93 / 903 / 34.7 (1.047) | LOSS (wall x1.07) |
| 173 | current scheme | yes (5) | 0.00487 | - | 5122 (-) | 252.7 (-) | 53 / 5069 / 300.0 (-) | - |
| 173 | E1 factor 1.0 | yes (5) | 0.00487 | 1.000 | 5122 (1.000) | 250.6 (0.992) | 53 / 5069 / 298.2 (0.994) | NEUTRAL |
| 173 | E1 factor 0.3 | yes (5) | 0.00487 | 1.000 | 5122 (1.000) | 247.4 (0.979) | 53 / 5069 / 295.3 (0.984) | WIN |
| 173 | FFT heat preconditioner | yes (5) | 0.0049 | 1.007 | 5338 (1.042) | 247.1 (0.978) | 55 / 5283 / 296.6 (0.989) | WIN |

### slab with pressure 64³

| rung M | switch | completed? (steps) | error vs reference at window end | error ratio vs current | FD-eq f (ratio) | FD-eq wall s (ratio) | raw f / tangents / raw wall s (raw wall ratio) | lock-rule verdict for this cell |
|---|---|---|---|---|---|---|---|---|
| 2 | current scheme | yes (199) | 0.00012 | - | 3068 (-) | 54.0 (-) | 643 / 2425 / 76.8 (-) | - |
| 2 | E1 factor 1.0 | yes (199) | 0.00012 | 1.000 | 2834 (0.924) | 49.3 (0.913) | 604 / 2230 / 70.4 (0.917) | WIN |
| 2 | E1 factor 0.3 | yes (199) | 0.00012 | 1.000 | 2846 (0.928) | 49.8 (0.922) | 606 / 2240 / 71.0 (0.924) | WIN |
| 2 | FFT heat preconditioner | yes (199) | 0.00012 | 1.000 | 3068 (1.000) | 57.9 (1.072) | 643 / 2425 / 80.6 (1.050) | LOSS (wall x1.07) |
| 5 | current scheme | yes (79) | 0.000528 | - | 1324 (-) | 24.0 (-) | 247 / 1077 / 34.2 (-) | - |
| 5 | E1 factor 1.0 | yes (79) | 0.000528 | 1.000 | 1318 (0.995) | 24.1 (1.004) | 246 / 1072 / 34.2 (0.998) | NEUTRAL |
| 5 | E1 factor 0.3 | yes (79) | 0.000528 | 1.000 | 1318 (0.995) | 23.9 (0.996) | 246 / 1072 / 34.0 (0.994) | NEUTRAL |
| 5 | FFT heat preconditioner | yes (79) | 0.000528 | 1.000 | 1324 (1.000) | 26.7 (1.111) | 247 / 1077 / 36.8 (1.075) | LOSS (wall x1.11) |
| 5 | E1 1.0 + FFT (combination) | yes (79) | 0.000528 | 1.000 | 1318 (0.995) | 26.5 (1.104) | 246 / 1072 / 36.5 (1.068) | LOSS (wall x1.10) |
| 20 | current scheme | yes (19) | 0.000389 | - | 752 (-) | 14.9 (-) | 109 / 643 / 20.9 (-) | - |
| 20 | E1 factor 1.0 | yes (19) | 0.000394 | 1.012 | 720 (0.957) | 14.5 (0.977) | 104 / 616 / 20.3 (0.967) | WIN |
| 20 | E1 factor 0.3 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 20 | FFT heat preconditioner | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |

### cloud–shock interaction 64³

| rung M | switch | completed? (steps) | error vs reference at window end | error ratio vs current | FD-eq f (ratio) | FD-eq wall s (ratio) | raw f / tangents / raw wall s (raw wall ratio) | lock-rule verdict for this cell |
|---|---|---|---|---|---|---|---|---|
| 5 | current scheme | yes (79) | 5.32e-08 | - | 1428 (-) | 26.8 (-) | 244 / 1184 / 37.9 (-) | - |
| 5 | E1 factor 1.0 | yes (79) | 5.32e-08 | 1.000 | 1428 (1.000) | 26.8 (0.999) | 244 / 1184 / 38.0 (1.003) | NEUTRAL |
| 5 | E1 factor 0.3 | yes (79) | 5.32e-08 | 1.000 | 1428 (1.000) | 26.9 (1.002) | 244 / 1184 / 38.0 (1.002) | NEUTRAL |
| 5 | FFT heat preconditioner | yes (79) | 5.32e-08 | 1.000 | 1428 (1.000) | 28.6 (1.066) | 244 / 1184 / 39.8 (1.049) | LOSS (wall x1.07) |
| 20 | current scheme | yes (19) | 1.11e-05 | - | 484 (-) | 10.6 (-) | 67 / 417 / 14.5 (-) | - |
| 20 | E1 factor 1.0 | yes (19) | 1.11e-05 | 1.000 | 484 (1.000) | 10.5 (0.996) | 67 / 417 / 14.5 (0.997) | NEUTRAL |
| 20 | E1 factor 0.3 | yes (19) | 1.11e-05 | 1.000 | 484 (1.000) | 10.6 (0.999) | 67 / 417 / 14.5 (0.997) | NEUTRAL |
| 20 | FFT heat preconditioner | yes (19) | 1.11e-05 | 1.000 | 484 (1.000) | 11.0 (1.041) | 67 / 417 / 14.9 (1.025) | LOSS (wall x1.04) |
| 20 | E1 1.0 + FFT (combination) | yes (19) | 1.11e-05 | 1.000 | 484 (1.000) | 11.1 (1.051) | 67 / 417 / 15.0 (1.032) | LOSS (wall x1.05) |
| 62 | current scheme | yes (5) | 0.000826 | - | 592 (-) | 16.2 (-) | 28 / 564 / 21.5 (-) | - |
| 62 | E1 factor 1.0 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 62 | E1 factor 0.3 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 62 | FFT heat preconditioner | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |

### blast wave 64³

| rung M | switch | completed? (steps) | error vs reference at window end | error ratio vs current | FD-eq f (ratio) | FD-eq wall s (ratio) | raw f / tangents / raw wall s (raw wall ratio) | lock-rule verdict for this cell |
|---|---|---|---|---|---|---|---|---|
| 1 | current scheme | no: failed_step (11) | - | - | 212 (-) | 3.9 (-) | 41 / 171 / 5.5 (-) | - |
| 1 | E1 factor 1.0 | no: failed_step (11) | - | - | 212 (1.000) | 3.9 (1.002) | 41 / 171 / 5.5 (1.001) | n/a (base fails) |
| 1 | E1 factor 0.3 | no: failed_step (11) | - | - | 212 (1.000) | 3.9 (1.008) | 41 / 171 / 5.5 (1.006) | n/a (base fails) |
| 1 | FFT heat preconditioner | no: failed_step (11) | - | - | 212 (1.000) | 4.1 (1.066) | 41 / 171 / 5.7 (1.042) | n/a (base fails) |
| 5 | current scheme | no: failed_step (30) | - | - | 976 (-) | 18.0 (-) | 130 / 846 / 25.9 (-) | - |
| 5 | E1 factor 1.0 | no: failed_step (51) | - | - | 1152 (1.180) | 21.1 (1.173) | 173 / 979 / 30.2 (1.166) | n/a (base fails) |
| 5 | E1 factor 0.3 | no: failed_step (30) | - | - | 966 (0.990) | 17.8 (0.989) | 129 / 837 / 25.8 (0.993) | n/a (base fails) |
| 5 | FFT heat preconditioner | no: failed_step (30) | - | - | 976 (1.000) | 19.2 (1.066) | 130 / 846 / 27.1 (1.046) | n/a (base fails) |
| 5 | E1 1.0 + FFT (combination) | no: failed_step (51) | - | - | 1152 (1.180) | 22.5 (1.248) | 173 / 979 / 31.7 (1.221) | n/a (base fails) |
| 20 | current scheme | no: failed_start (0) | - | - | 62 (-) | 1.4 (-) | 9 / 53 / 1.9 (-) | - |
| 20 | E1 factor 1.0 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 20 | E1 factor 0.3 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 20 | FFT heat preconditioner | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |

### hot conduction bump 64³

| rung M | switch | completed? (steps) | error vs reference at window end | error ratio vs current | FD-eq f (ratio) | FD-eq wall s (ratio) | raw f / tangents / raw wall s (raw wall ratio) | lock-rule verdict for this cell |
|---|---|---|---|---|---|---|---|---|
| 100 | current scheme | yes (30) | 8.09e-06 | - | 358 (-) | 8.8 (-) | 128 / 390 / 13.6 (-) | - |
| 100 | E1 factor 1.0 | yes (30) | 8.09e-06 | 1.000 | 358 (1.000) | 8.8 (1.000) | 128 / 390 / 13.6 (1.000) | NEUTRAL |
| 100 | E1 factor 0.3 | yes (30) | 8.09e-06 | 1.000 | 358 (1.000) | 8.8 (1.001) | 128 / 390 / 13.6 (1.001) | NEUTRAL |
| 100 | FFT heat preconditioner | yes (30) | 7.99e-06 | 0.988 | 352 (0.983) | 9.7 (1.096) | 127 / 381 / 14.3 (1.052) | LOSS (wall x1.10) |
| 500 | current scheme | yes (30) | 3.51e-05 | - | 451 (-) | 13.0 (-) | 145 / 525 / 19.5 (-) | - |
| 500 | E1 factor 1.0 | yes (30) | 3.51e-05 | 1.000 | 451 (1.000) | 13.2 (1.014) | 145 / 525 / 19.7 (1.007) | NEUTRAL |
| 500 | E1 factor 0.3 | yes (30) | 3.51e-05 | 1.000 | 451 (1.000) | 13.3 (1.026) | 145 / 525 / 19.8 (1.014) | LOSS (wall x1.03) |
| 500 | FFT heat preconditioner | yes (30) | 3.51e-05 | 1.001 | 442 (0.980) | 13.9 (1.065) | 144 / 510 / 20.2 (1.032) | LOSS (wall x1.06) |
| 500 | E1 1.0 + FFT (combination) | yes (30) | 3.51e-05 | 1.001 | 442 (0.980) | 14.0 (1.073) | 144 / 510 / 20.3 (1.037) | LOSS (wall x1.07) |
| 2000 | current scheme | yes (30) | 8.58e-05 | - | 664 (-) | 27.5 (-) | 163 / 897 / 38.8 (-) | - |
| 2000 | E1 factor 1.0 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 2000 | E1 factor 0.3 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 2000 | FFT heat preconditioner | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 2450 | current scheme | yes (30) | - | - | 690 (-) | 29.5 (-) | 167 / 937 / 41.3 (-) | - |
| 2450 | E1 factor 1.0 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 2450 | E1 factor 0.3 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 2450 | FFT heat preconditioner | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |

### strong heater 128³

| rung M | switch | completed? (steps) | error vs reference at window end | error ratio vs current | FD-eq f (ratio) | FD-eq wall s (ratio) | raw f / tangents / raw wall s (raw wall ratio) | lock-rule verdict for this cell |
|---|---|---|---|---|---|---|---|---|
| 90 | current scheme | yes (99) | 1.42e-05 | - | 745 (-) | 103.6 (-) | 316 / 738 / 183.5 (-) | - |
| 90 | E1 factor 1.0 | yes (99) | 1.42e-05 | 1.000 | 736 (0.988) | 102.2 (0.986) | 313 / 729 / 181.3 (0.988) | NEUTRAL |
| 90 | E1 factor 0.3 | yes (99) | 1.42e-05 | 1.000 | 742 (0.996) | 102.7 (0.991) | 315 / 735 / 182.4 (0.994) | NEUTRAL |
| 90 | FFT heat preconditioner | yes (99) | 1.42e-05 | 1.000 | 745 (1.000) | 123.8 (1.195) | 316 / 738 / 203.7 (1.110) | LOSS (wall x1.19) |
| 450 | current scheme | yes (19) | 7.07e-05 | - | 282 (-) | 56.6 (-) | 99 / 303 / 89.0 (-) | - |
| 450 | E1 factor 1.0 | yes (19) | 7.07e-05 | 1.000 | 282 (1.000) | 56.6 (1.001) | 99 / 303 / 89.1 (1.001) | NEUTRAL |
| 450 | E1 factor 0.3 | yes (19) | 7.07e-05 | 1.000 | 282 (1.000) | 56.6 (1.000) | 99 / 303 / 89.0 (1.000) | NEUTRAL |
| 450 | FFT heat preconditioner | yes (19) | 7.07e-05 | 1.000 | 281 (0.996) | 71.0 (1.255) | 99 / 301 / 103.2 (1.160) | LOSS (wall x1.25) |
| 450 | E1 1.0 + FFT (combination) | yes (19) | 7.07e-05 | 1.000 | 281 (0.996) | 71.1 (1.256) | 99 / 301 / 103.2 (1.160) | LOSS (wall x1.26) |
| 2250 | current scheme | yes (5) | 0.000408 | - | 326 (-) | 125.1 (-) | 67 / 459 / 175.2 (-) | - |
| 2250 | E1 factor 1.0 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 2250 | E1 factor 0.3 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 2250 | FFT heat preconditioner | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |

### weak heater 128³

| rung M | switch | completed? (steps) | error vs reference at window end | error ratio vs current | FD-eq f (ratio) | FD-eq wall s (ratio) | raw f / tangents / raw wall s (raw wall ratio) | lock-rule verdict for this cell |
|---|---|---|---|---|---|---|---|---|
| 50 | current scheme | yes (53) | 5.75e-05 | - | 488 (-) | 71.9 (-) | 181 / 537 / 130.3 (-) | - |
| 50 | E1 factor 1.0 | yes (53) | 5.75e-05 | 1.000 | 467 (0.957) | 68.8 (0.957) | 174 / 516 / 125.1 (0.960) | WIN |
| 50 | E1 factor 0.3 | yes (53) | 5.75e-05 | 1.000 | 476 (0.975) | 70.1 (0.975) | 177 / 525 / 127.3 (0.977) | WIN |
| 50 | FFT heat preconditioner | yes (53) | 5.75e-05 | 1.000 | 489 (1.002) | 87.7 (1.220) | 181 / 539 / 146.3 (1.123) | LOSS (wall x1.22) |
| 90 | current scheme | yes (29) | 0.0001 | - | 323 (-) | 50.2 (-) | 116 / 354 / 88.5 (-) | - |
| 90 | E1 factor 1.0 | yes (29) | 0.000101 | 1.001 | 277 (0.858) | 42.9 (0.854) | 103 / 301 / 75.6 (0.854) | WIN |
| 90 | E1 factor 0.3 | yes (29) | 0.0001 | 1.000 | 309 (0.957) | 48.3 (0.961) | 112 / 338 / 84.9 (0.959) | WIN |
| 90 | FFT heat preconditioner | yes (29) | 0.0001 | 1.000 | 321 (0.994) | 61.5 (1.225) | 116 / 350 / 99.3 (1.122) | LOSS (wall x1.22) |
| 90 | E1 1.0 + FFT (combination) | yes (29) | 0.000101 | 1.001 | 279 (0.864) | 53.5 (1.066) | 103 / 305 / 86.6 (0.979) | LOSS (wall x1.07) |
| 400 | current scheme | yes (9) | 0.00049 | - | 370 (-) | 89.0 (-) | 93 / 477 / 140.7 (-) | - |
| 400 | E1 factor 1.0 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 400 | E1 factor 0.3 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 400 | FFT heat preconditioner | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |

### Taylor–Green vortex 128³, late window

| rung M | switch | completed? (steps) | error vs reference at window end | error ratio vs current | FD-eq f (ratio) | FD-eq wall s (ratio) | raw f / tangents / raw wall s (raw wall ratio) | lock-rule verdict for this cell |
|---|---|---|---|---|---|---|---|---|
| 20 | current scheme | yes (59) | 1.14e-09 | - | 1952 (-) | 248.5 (-) | 249 / 1703 / 389.2 (-) | - |
| 20 | E1 factor 1.0 | yes (59) | 1.16e-09 | 1.020 | 1944 (0.996) | 247.4 (0.996) | 248 / 1696 / 387.4 (0.995) | NEUTRAL |
| 20 | E1 factor 0.3 | yes (59) | 1.14e-09 | 1.000 | 1952 (1.000) | 248.3 (0.999) | 249 / 1703 / 389.1 (1.000) | NEUTRAL |
| 20 | FFT heat preconditioner | yes (59) | 1.14e-09 | 1.000 | 1952 (1.000) | 217.7 (0.876) | 249 / 1703 / 358.5 (0.921) | WIN |
| 80 | current scheme | yes (14) | 2.04e-07 | - | 1542 (-) | 276.1 (-) | 70 / 1472 / 397.8 (-) | - |
| 80 | E1 factor 1.0 | yes (14) | 2.03e-07 | 0.994 | 1404 (0.911) | 247.3 (0.896) | 65 / 1339 / 358.0 (0.900) | WIN |
| 80 | E1 factor 0.3 | yes (14) | 2.04e-07 | 0.997 | 1470 (0.953) | 260.1 (0.942) | 68 / 1402 / 376.1 (0.946) | WIN |
| 80 | FFT heat preconditioner | yes (14) | 2.04e-07 | 1.000 | 1540 (0.999) | 207.0 (0.750) | 70 / 1470 / 328.6 (0.826) | WIN |
| 80 | E1 1.0 + FFT (combination) | yes (14) | 2.03e-07 | 0.994 | 1408 (0.913) | 186.6 (0.676) | 65 / 1343 / 297.3 (0.747) | WIN |
| 200 | current scheme | yes (5) | 1.29e-06 | - | 8350 (-) | 1711.1 (-) | 65 / 8285 / 2396.4 (-) | - |
| 200 | E1 factor 1.0 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 200 | E1 factor 0.3 | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |
| 200 | FFT heat preconditioner | not recorded (queued, chain ended) | | | | | | PENDING (missing cell) |


## 4A. E1 factor at equal error, the error estimate on the heaters, and the strong-heater order

**Which Taylor–Green grid produced the 0.69× headline:** the 64³ grid, accuracy window at the largest Mach number, rung 10.
- FD-eq wall 16.0 s against 23.4 s, so 0.686; equal-error ratio 0.688.
- Passes per step fall from 2.95 to 2.00.
- ‖G‖/‖G⁰‖ at acceptance rises from 7.4e-8 to 1.5e-5. The error moves from 6.92e-9 to 7.04e-9 (+1.8 %).

**Lock rule at equal error.** For each switch cell, the current scheme's FD-equivalent wall is interpolated at the switch's own error. The interpolation is log-log, between the two consecutive rungs of the current-scheme ladder whose errors bracket it, on the same window. There is no extrapolation: a switch error outside the ladder's error range is reported as such.

| case | rung M | switch | error | W_eq switch | current-scheme W_eq at the same error (rungs bracketing) | equal-error W_eq ratio | same-rung W_eq ratio | f_eq ratio at equal error |
|---|---|---|---|---|---|---|---|---|

| Taylor–Green 64³ largest Mach | 10 | e1f1 | 7.04e-09 | 16.0 | 23.3 (10–20) | 0.688 | 0.686 | 0.698 |
| Taylor–Green 64³ largest Mach | 10 | e1f03 | 7.02e-09 | 17.1 | 23.3 (10–20) | 0.734 | 0.732 | 0.733 |
| Taylor–Green 64³ largest Mach | 10 | fftpc | 6.92e-09 | 24.7 | 23.4 (5–10) | 1.056 | 1.056 | 1.000 |
| Taylor–Green 64³ largest Mach | 50 | e1f1 | 1.46e-06 | 47.8 | 48.4 (50–100) | 0.989 | 0.997 | 0.988 |
| Taylor–Green 64³ largest Mach | 50 | e1f03 | 1.43e-06 | 49.0 | outside the base ladder's error range (no extrapolation) | — | 1.021 | — |
| Taylor–Green 64³ largest Mach | 50 | fftpc | 1.42e-06 | 45.4 | outside the base ladder's error range (no extrapolation) | — | 0.946 | — |
| Taylor–Green 64³ late | 10 | e1f1 | 5.74e-09 | 42.6 | 41.5 (10–20) | 1.026 | 1.026 | 1.000 |
| Taylor–Green 64³ late | 10 | e1f03 | 5.74e-09 | 42.6 | 41.5 (10–20) | 1.027 | 1.027 | 1.000 |
| Taylor–Green 64³ late | 10 | fftpc | 5.74e-09 | 39.8 | 41.5 (10–20) | 0.961 | 0.961 | 1.000 |
| Taylor–Green 64³ late | 40 | e1f1 | 6.24e-07 | 34.5 | 36.3 (40–80) | 0.948 | 0.950 | 0.942 |
| Taylor–Green 64³ late | 40 | e1f03 | 6.24e-07 | 34.2 | 36.3 (40–80) | 0.941 | 0.943 | 0.942 |
| Taylor–Green 64³ late | 40 | fftpc | 6.22e-07 | 30.8 | 36.3 (20–40) | 0.850 | 0.850 | 1.000 |
| Taylor–Green 64³ late | 98 | e1f1 | 1.17e-05 | 195.3 | outside the base ladder's error range (no extrapolation) | — | 0.761 | — |
| Taylor–Green 64³ late | 98 | e1f03 | 1.12e-05 | 213.0 | outside the base ladder's error range (no extrapolation) | — | 0.830 | — |
| Taylor–Green 64³ late | 98 | fftpc | 9.89e-06 | 212.8 | 255.8 (80–98) | 0.832 | 0.829 | 1.004 |
| Kelvin–Helmholtz lowest stiffness | 5 | e1f1 | 3.57e-08 | 37.9 | 37.1 (2–5) | 1.023 | 1.023 | 1.000 |
| Kelvin–Helmholtz lowest stiffness | 5 | e1f03 | 3.57e-08 | 37.8 | 37.1 (2–5) | 1.020 | 1.020 | 1.000 |
| Kelvin–Helmholtz lowest stiffness | 5 | fftpc | 3.57e-08 | 39.6 | 37.1 (5–10) | 1.067 | 1.067 | 1.000 |
| Kelvin–Helmholtz lowest stiffness | 20 | e1f1 | 1.21e-06 | 24.3 | 24.1 (10–20) | 1.010 | 1.010 | 1.000 |
| Kelvin–Helmholtz lowest stiffness | 20 | e1f03 | 1.21e-06 | 24.4 | 24.1 (10–20) | 1.014 | 1.014 | 1.000 |
| Kelvin–Helmholtz lowest stiffness | 20 | fftpc | 1.21e-06 | 24.4 | 24.1 (20–50) | 1.012 | 1.012 | 1.000 |
| Kelvin–Helmholtz lowest stiffness | 61 | e1f1 | 4.7e-05 | 145.5 | 144.9 (50–61) | 1.004 | 1.004 | 1.000 |
| Kelvin–Helmholtz lowest stiffness | 61 | e1f03 | 4.7e-05 | 145.7 | 144.9 (50–61) | 1.005 | 1.005 | 1.000 |
| Kelvin–Helmholtz lowest stiffness | 61 | fftpc | 4.7e-05 | 137.0 | 145.0 (61–75) | 0.945 | 0.946 | 1.000 |
| Kelvin–Helmholtz largest Mach | 5 | e1f1 | 1.96e-07 | 20.9 | 24.6 (5–10) | 0.850 | 0.850 | 0.845 |
| Kelvin–Helmholtz largest Mach | 5 | e1f03 | 1.96e-07 | 21.1 | 24.6 (5–10) | 0.856 | 0.856 | 0.845 |
| Kelvin–Helmholtz largest Mach | 5 | fftpc | 1.96e-07 | 26.9 | 24.6 (5–10) | 1.093 | 1.093 | 1.009 |
| Kelvin–Helmholtz largest Mach | 50 | e1f1 | 7.27e-05 | 24.7 | 24.6 (50–100) | 1.005 | 1.005 | 1.000 |
| Kelvin–Helmholtz largest Mach | 50 | e1f03 | 7.27e-05 | 24.9 | 24.6 (50–100) | 1.010 | 1.010 | 1.000 |
| Kelvin–Helmholtz largest Mach | 50 | fftpc | 7.29e-05 | 26.1 | 24.6 (50–100) | 1.060 | 1.061 | 1.008 |
| Kelvin–Helmholtz largest Mach | 173 | e1f1 | 0.00487 | 250.6 | 252.7 (150–173) | 0.992 | 0.992 | 1.000 |
| Kelvin–Helmholtz largest Mach | 173 | e1f03 | 0.00487 | 247.4 | 252.7 (150–173) | 0.979 | 0.979 | 1.000 |
| Kelvin–Helmholtz largest Mach | 173 | fftpc | 0.0049 | 247.1 | outside the base ladder's error range (no extrapolation) | — | 0.978 | — |
| slab | 2 | e1f1 | 0.00012 | 49.3 | 35.8 (3–5) | 1.379 | 0.913 | 1.435 |
| slab | 2 | e1f03 | 0.00012 | 49.8 | 35.8 (3–5) | 1.392 | 0.922 | 1.441 |
| slab | 2 | fftpc | 0.00012 | 57.9 | 35.8 (3–5) | 1.619 | 1.072 | 1.553 |
| slab | 5 | e1f1 | 0.000528 | 24.1 | 16.1 (10–20) | 1.500 | 1.004 | 1.598 |
| slab | 5 | e1f03 | 0.000528 | 23.9 | 16.1 (10–20) | 1.489 | 0.996 | 1.598 |
| slab | 5 | fftpc | 0.000528 | 26.7 | 16.1 (10–20) | 1.661 | 1.111 | 1.605 |
| slab | 20 | e1f1 | 0.000394 | 14.5 | 14.9 (10–20) | 0.974 | 0.977 | 0.954 |
| cloud | 5 | e1f1 | 5.32e-08 | 26.8 | 26.8 (2–5) | 0.999 | 0.999 | 1.000 |
| cloud | 5 | e1f03 | 5.32e-08 | 26.9 | 26.8 (2–5) | 1.002 | 1.002 | 1.000 |
| cloud | 5 | fftpc | 5.32e-08 | 28.6 | 26.8 (5–10) | 1.066 | 1.066 | 1.000 |
| cloud | 20 | e1f1 | 1.11e-05 | 10.5 | 10.6 (10–20) | 0.996 | 0.996 | 1.000 |
| cloud | 20 | e1f03 | 1.11e-05 | 10.6 | 10.6 (10–20) | 0.999 | 0.999 | 1.000 |
| cloud | 20 | fftpc | 1.11e-05 | 11.0 | 10.6 (10–20) | 1.041 | 1.041 | 1.000 |
| hot bump | 100 | e1f1 | 8.09e-06 | 8.8 | 8.8 (50–100) | 1.000 | 1.000 | 1.000 |
| hot bump | 100 | e1f03 | 8.09e-06 | 8.8 | 8.8 (50–100) | 1.001 | 1.001 | 1.000 |
| hot bump | 100 | fftpc | 7.99e-06 | 9.7 | 8.8 (50–100) | 1.098 | 1.096 | 0.984 |
| hot bump | 500 | e1f1 | 3.51e-05 | 13.2 | 13.0 (200–500) | 1.014 | 1.014 | 1.000 |
| hot bump | 500 | e1f03 | 3.51e-05 | 13.3 | 13.0 (200–500) | 1.026 | 1.026 | 1.000 |
| hot bump | 500 | fftpc | 3.51e-05 | 13.9 | 13.0 (500–1000) | 1.064 | 1.065 | 0.980 |
| strong heater | 90 | e1f1 | 1.42e-05 | 102.2 | 103.6 (50–90) | 0.986 | 0.986 | 0.988 |
| strong heater | 90 | e1f03 | 1.42e-05 | 102.7 | 103.6 (50–90) | 0.991 | 0.991 | 0.996 |
| strong heater | 90 | fftpc | 1.42e-05 | 123.8 | 103.6 (50–90) | 1.195 | 1.195 | 1.000 |
| strong heater | 450 | e1f1 | 7.07e-05 | 56.6 | 56.6 (90–450) | 1.001 | 1.001 | 1.000 |
| strong heater | 450 | e1f03 | 7.07e-05 | 56.6 | 56.6 (90–450) | 1.000 | 1.000 | 1.000 |
| strong heater | 450 | fftpc | 7.07e-05 | 71.0 | outside the base ladder's error range (no extrapolation) | — | 1.255 | — |
| weak heater | 50 | e1f1 | 5.75e-05 | 68.8 | outside the base ladder's error range (no extrapolation) | — | 0.957 | — |
| weak heater | 50 | e1f03 | 5.75e-05 | 70.1 | outside the base ladder's error range (no extrapolation) | — | 0.975 | — |
| weak heater | 50 | fftpc | 5.75e-05 | 87.7 | outside the base ladder's error range (no extrapolation) | — | 1.220 | — |
| weak heater | 90 | e1f1 | 0.000101 | 42.9 | 50.2 (90–300) | 0.854 | 0.854 | 0.858 |
| weak heater | 90 | e1f03 | 0.0001 | 48.3 | 50.2 (50–90) | 0.961 | 0.961 | 0.957 |
| weak heater | 90 | fftpc | 0.0001 | 61.5 | 50.2 (90–300) | 1.225 | 1.225 | 0.994 |
| Taylor–Green 128³ late | 20 | e1f1 | 1.16e-09 | 247.4 | 248.5 (20–40) | 0.996 | 0.996 | 0.997 |
| Taylor–Green 128³ late | 20 | e1f03 | 1.14e-09 | 248.3 | 248.5 (10–20) | 0.999 | 0.999 | 1.000 |
| Taylor–Green 128³ late | 20 | fftpc | 1.14e-09 | 217.7 | 248.5 (20–40) | 0.876 | 0.876 | 1.000 |
| Taylor–Green 128³ late | 80 | e1f1 | 2.03e-07 | 247.3 | 276.0 (40–80) | 0.896 | 0.896 | 0.910 |
| Taylor–Green 128³ late | 80 | e1f03 | 2.04e-07 | 260.1 | 276.0 (40–80) | 0.942 | 0.942 | 0.953 |
| Taylor–Green 128³ late | 80 | fftpc | 2.04e-07 | 207.0 | 276.1 (40–80) | 0.750 | 0.750 | 0.999 |


**Reading the equal-error table.**
- Wherever the switch's error equals the current scheme's error at the same rung (most cells), the equal-error ratio equals the same-rung ratio to within 1 %.
- The two exceptions do not change the verdict:
  - **Taylor–Green 64³ late window, 98×.** E1 1.0 reaches 1.17e-5 and E1 0.3 reaches 1.12e-5. Both exceed the error of every completing current-scheme cell (its ceiling is 9.94e-6 at 98×). No equal-error comparison exists, and the switch is strictly less accurate there. It stays a LOSS.
  - **Slab.** The slab's error is not monotone in the step: 2× 1.20e-4, 3× 8.36e-5, 5× 5.28e-4, 10× 8.66e-4, 20× 3.89e-4. The cheapest current-scheme point at a given error therefore sits on another rung. Against it, even the current scheme's own 2× and 5× cells would score about 1.4–1.5. On the slab, the same-rung ratio is the meaningful one.
- E1 factor 1.0 at equal error: TGV 64³ largest Mach 0.688 at 10× (0.989 at 50×); KH largest Mach 0.850 at 5×; weak heater 0.854 at 90×; TGV 128³ 0.896 at 80×. Elsewhere it is 0.95–1.03.
- **The lock verdict at equal error is unchanged.** The Taylor–Green 64³ largest-Mach 150× ceiling is lost (a failure has no equal-error point). The Taylor–Green late 98× error rises 1.18×. **E1 factor 1.0: NOT LOCKED.**

**The error estimate and the residual at acceptance, per case and factor.** Read from the per-step records of every completed cell:
- the clause that accepted each step;
- passes per step;
- ‖G‖/‖G⁰‖ at acceptance;
- ŝ/e_est at acceptance. With factor F the E1 clause requires ŝ/e_est ≤ F, so a median far below 0.1 means E1 was not the binding test;
- Σ_steps e_est against the global error at the window end.

The last item is a consistency proxy for the calibration of e_est, not a local-error measurement. Global error accumulates with propagation, damping on heat-dominated cases.


| case | rung M | switch | steps | clause counts | mean passes per step | median ‖G‖/‖G⁰‖ at acceptance | median ŝ / e_est at acceptance | guard refusals | Σ e_est over steps | error at window end | (Σ e_est) / error |
|---|---|---|---|---|---|---|---|---|---|---|---|
| strong heater | 90 | base | 99 | E1 99 | 2.03 | 0.00012 | 0.011 | 0 | 1.82e-05 | 1.42e-05 | 1.28 |
| strong heater | 90 | e1f1 | 99 | E1 99 | 2.00 | 0.00012 | 0.0012 | 0 | 1.82e-05 | 1.42e-05 | 1.28 |
| strong heater | 90 | e1f03 | 99 | E1 99 | 2.02 | 0.00012 | 0.0041 | 0 | 1.82e-05 | 1.42e-05 | 1.28 |
| strong heater | 450 | base | 19 | E1 19 | 3.00 | 3.2e-05 | 0.00021 | 8 | 4.35e-05 | 7.07e-05 | 0.615 |
| strong heater | 450 | e1f1 | 19 | E1 19 | 3.00 | 3.2e-05 | 2.1e-05 | 19 | 4.35e-05 | 7.07e-05 | 0.615 |
| strong heater | 450 | e1f03 | 19 | E1 19 | 3.00 | 3.2e-05 | 6.9e-05 | 12 | 4.35e-05 | 7.07e-05 | 0.615 |
| strong heater | 2250 | base | 5 | E1 5 | 5.20 | 0.00017 | 0.00084 | 0 | 0.000195 | 0.000408 | 0.479 |
| weak heater | 50 | base | 53 | E1 53 | 2.15 | 0.00016 | 0.005 | 0 | 5.8e-05 | 5.75e-05 | 1.01 |
| weak heater | 50 | e1f1 | 53 | E1 53 | 2.04 | 0.00016 | 0.00051 | 0 | 5.8e-05 | 5.75e-05 | 1.01 |
| weak heater | 50 | e1f03 | 53 | E1 53 | 2.09 | 0.00014 | 0.0017 | 0 | 5.8e-05 | 5.75e-05 | 1.01 |
| weak heater | 90 | base | 29 | E1 28, S0_floor_passes 1 | 2.38 | 0.00079 | 0.022 | 0 | 8.17e-05 | 0.0001 | 0.814 |
| weak heater | 90 | e1f1 | 29 | E1 29 | 2.00 | 0.00082 | 0.0028 | 0 | 8.18e-05 | 0.000101 | 0.813 |
| weak heater | 90 | e1f03 | 29 | E1 28, S0_floor_passes 1 | 2.31 | 0.0008 | 0.0077 | 0 | 8.17e-05 | 0.0001 | 0.814 |
| weak heater | 400 | base | 9 | E1 8, S0_floor_passes 1 | 6.67 | 9e-05 | 0.027 | 1 | 0.000312 | 0.00049 | 0.638 |
| hot bump | 100 | base | 30 | E1 30 | 2.67 | 7.9e-07 | 0.0059 | 1 | 0.000951 | 8.09e-06 | 118 |
| hot bump | 100 | e1f1 | 30 | E1 30 | 2.67 | 7.9e-07 | 0.00059 | 1 | 0.000951 | 8.09e-06 | 118 |
| hot bump | 100 | e1f03 | 30 | E1 30 | 2.67 | 7.9e-07 | 0.002 | 1 | 0.000951 | 8.09e-06 | 118 |
| hot bump | 500 | base | 30 | E1 30 | 2.90 | 3.6e-06 | 0.0046 | 6 | 0.00228 | 3.51e-05 | 65 |
| hot bump | 500 | e1f1 | 30 | E1 30 | 2.90 | 3.6e-06 | 0.00046 | 6 | 0.00228 | 3.51e-05 | 65 |
| hot bump | 500 | e1f03 | 30 | E1 30 | 2.90 | 3.6e-06 | 0.0015 | 6 | 0.00228 | 3.51e-05 | 65 |
| hot bump | 2000 | base | 30 | E1 30 | 3.10 | 2.4e-05 | 0.0032 | 16 | 0.00608 | 8.58e-05 | 70.9 |
| hot bump | 2450 | base | 30 | E1 30 | 3.10 | 4e-05 | 0.0051 | 13 | 0.00731 | nan | nan |
| Taylor–Green 64³ largest Mach | 10 | base | 39 | E1 39 | 2.95 | 7.4e-08 | 0.00013 | 0 | 5.9e-09 | 6.92e-09 | 0.853 |
| Taylor–Green 64³ largest Mach | 10 | e1f1 | 39 | E1 39 | 2.00 | 1.5e-05 | 0.02 | 0 | 5.9e-09 | 7.04e-09 | 0.838 |
| Taylor–Green 64³ largest Mach | 10 | e1f03 | 39 | E1 39 | 2.10 | 1.2e-05 | 0.063 | 0 | 5.9e-09 | 7.02e-09 | 0.84 |
| Taylor–Green 64³ largest Mach | 50 | base | 23 | E1 23 | 3.00 | 9e-05 | 0.0067 | 0 | 4.44e-06 | 1.44e-06 | 3.09 |
| Taylor–Green 64³ largest Mach | 50 | e1f1 | 23 | E1 23 | 3.00 | 8.1e-05 | 0.00082 | 1 | 4.44e-06 | 1.46e-06 | 3.05 |
| Taylor–Green 64³ largest Mach | 50 | e1f03 | 23 | E1 23 | 3.00 | 9.5e-05 | 0.0022 | 0 | 4.44e-06 | 1.43e-06 | 3.1 |
| Taylor–Green 64³ largest Mach | 150 | base | 7 | E1 7 | 7.86 | 0.00051 | 0.04 | 2 | 0.000229 | 9.28e-05 | 2.47 |
| Taylor–Green 64³ late | 10 | base | 59 | E1 59 | 3.00 | 1.9e-08 | 0.0069 | 0 | 6.57e-08 | 5.74e-09 | 11.4 |
| Taylor–Green 64³ late | 10 | e1f1 | 59 | E1 59 | 3.00 | 1.9e-08 | 0.00069 | 0 | 6.57e-08 | 5.74e-09 | 11.4 |
| Taylor–Green 64³ late | 10 | e1f03 | 59 | E1 59 | 3.00 | 1.9e-08 | 0.0023 | 0 | 6.57e-08 | 5.74e-09 | 11.4 |
| Taylor–Green 64³ late | 40 | base | 14 | E1 14 | 2.14 | 0.00024 | 0.009 | 0 | 4.81e-06 | 6.22e-07 | 7.73 |
| Taylor–Green 64³ late | 40 | e1f1 | 14 | E1 14 | 2.00 | 0.00026 | 0.0016 | 0 | 4.81e-06 | 6.24e-07 | 7.71 |
| Taylor–Green 64³ late | 40 | e1f03 | 14 | E1 14 | 2.00 | 0.00026 | 0.0055 | 0 | 4.81e-06 | 6.24e-07 | 7.71 |
| Taylor–Green 64³ late | 98 | base | 5 | E1 5 | 5.40 | 0.00012 | 0.05 | 0 | 4.72e-05 | 9.94e-06 | 4.75 |
| Taylor–Green 64³ late | 98 | e1f1 | 5 | E1 5 | 4.00 | 0.00073 | 0.023 | 1 | 4.72e-05 | 1.17e-05 | 4.03 |
| Taylor–Green 64³ late | 98 | e1f03 | 5 | E1 5 | 4.40 | 0.00041 | 0.054 | 1 | 4.72e-05 | 1.12e-05 | 4.22 |
| Kelvin–Helmholtz largest Mach | 5 | base | 79 | E1 78, S0_rel1e-6 1 | 2.39 | 1.7e-06 | 0.016 | 0 | 2.78e-08 | 1.96e-07 | 0.142 |
| Kelvin–Helmholtz largest Mach | 5 | e1f1 | 79 | E1 79 | 2.00 | 2.8e-06 | 0.0089 | 0 | 2.78e-08 | 1.96e-07 | 0.142 |
| Kelvin–Helmholtz largest Mach | 5 | e1f03 | 79 | E1 79 | 2.00 | 2.8e-06 | 0.03 | 0 | 2.78e-08 | 1.96e-07 | 0.142 |
| Kelvin–Helmholtz largest Mach | 50 | base | 23 | E1 23 | 2.48 | 0.00043 | 0.011 | 10 | 0.000122 | 7.27e-05 | 1.68 |
| Kelvin–Helmholtz largest Mach | 50 | e1f1 | 23 | E1 23 | 2.48 | 0.00043 | 0.0011 | 11 | 0.000122 | 7.27e-05 | 1.68 |
| Kelvin–Helmholtz largest Mach | 50 | e1f03 | 23 | E1 23 | 2.48 | 0.00043 | 0.0035 | 11 | 0.000122 | 7.27e-05 | 1.68 |
| Kelvin–Helmholtz largest Mach | 173 | base | 5 | E1 5 | 5.20 | 0.00074 | 0.0063 | 5 | 0.00587 | 0.00487 | 1.21 |
| Kelvin–Helmholtz largest Mach | 173 | e1f1 | 5 | E1 5 | 5.20 | 0.00074 | 0.00063 | 14 | 0.00587 | 0.00487 | 1.21 |
| Kelvin–Helmholtz largest Mach | 173 | e1f03 | 5 | E1 5 | 5.20 | 0.00074 | 0.0021 | 9 | 0.00587 | 0.00487 | 1.21 |
| slab | 2 | base | 199 | E1 199 | 2.20 | 3.9e-06 | 0.013 | 0 | 0.000161 | 0.00012 | 1.34 |
| slab | 2 | e1f1 | 199 | E1 199 | 2.00 | 4e-06 | 0.0037 | 0 | 0.000161 | 0.00012 | 1.34 |
| slab | 2 | e1f03 | 199 | E1 199 | 2.01 | 4e-06 | 0.012 | 0 | 0.000161 | 0.00012 | 1.34 |
| slab | 5 | base | 79 | E1 79 | 2.04 | 4.7e-05 | 0.032 | 1 | 0.000547 | 0.000528 | 1.04 |
| slab | 5 | e1f1 | 79 | E1 79 | 2.03 | 4.7e-05 | 0.0032 | 1 | 0.000547 | 0.000528 | 1.04 |
| slab | 5 | e1f03 | 79 | E1 79 | 2.03 | 4.7e-05 | 0.011 | 1 | 0.000547 | 0.000528 | 1.04 |
| slab | 20 | base | 19 | E1 19 | 4.05 | 0.00026 | 0.018 | 2 | 0.00521 | 0.000389 | 13.4 |
| slab | 20 | e1f1 | 19 | E1 19 | 3.79 | 0.0005 | 0.0039 | 19 | 0.00521 | 0.000394 | 13.2 |
| Taylor–Green 128³ late | 20 | base | 59 | E1 9, S0_rel1e-6 50 | 3.00 | 4.5e-08 | 1.2 | 0 | 7.23e-09 | 1.14e-09 | 6.35 |
| Taylor–Green 128³ late | 20 | e1f1 | 59 | E1 21, S0_rel1e-6 38 | 3.00 | 4.5e-08 | 0.12 | 0 | 7.23e-09 | 1.16e-09 | 6.23 |
| Taylor–Green 128³ late | 20 | e1f03 | 59 | E1 9, S0_rel1e-6 50 | 3.00 | 4.5e-08 | 0.39 | 0 | 7.23e-09 | 1.14e-09 | 6.35 |
| Taylor–Green 128³ late | 80 | base | 14 | E1 14 | 2.50 | 0.00016 | 0.0053 | 0 | 8.49e-07 | 2.04e-07 | 4.15 |
| Taylor–Green 128³ late | 80 | e1f1 | 14 | E1 14 | 2.21 | 0.00019 | 0.0027 | 0 | 8.49e-07 | 2.03e-07 | 4.18 |
| Taylor–Green 128³ late | 80 | e1f03 | 14 | E1 14 | 2.36 | 0.00017 | 0.0035 | 0 | 8.49e-07 | 2.04e-07 | 4.17 |
| Taylor–Green 128³ late | 200 | base | 5 | E1 5 | 8.00 | 7.8e-05 | 0.065 | 0 | 6.42e-06 | 1.29e-06 | 4.97 |


**What this says about e_est on the heaters.**
- On both heaters the loosened factor changes almost nothing:
  - every step is accepted by E1 at all three factors (except one floor-clause step at the weak heater 90× and 400×);
  - ‖G‖/‖G⁰‖ at acceptance is identical (strong heater 1.2e-4 at 90×, 3.2e-5 at 450×);
  - the errors agree to 3 digits (1.42e-5 / 7.07e-5).
- The reason: at acceptance ŝ/e_est is 10⁻²–10⁻⁴, already far below the current factor 0.1. Newton converges so fast on these steps that the last pass overshoots every factor.
- The only heater cell where the factor acts is the weak heater 90×:
  - 0.38 fewer passes per step;
  - FD-eq wall 0.854;
  - error 1.00e-4 → 1.01e-4.
- Calibration proxy:
  - Strong heater: Σe_est/error = 1.28 at 90×, 0.62 at 450×, 0.48 at 2250×. The estimate falls behind the true error as the step grows, by about 2× at 2250×. This is consistent with an e_est calibrated at x = 0 and under-weighting stiff modes.
  - Weak heater: 1.01 → 0.81 → 0.64.
  - The hot bump sits the other way: 65–118, an over-estimate, because pure conduction damps the accumulated error.
- Even a 2–10× under-estimate does not let a less-converged step through on the heaters. Acceptance happens at ŝ ≤ 10⁻³ e_est, so factor 1.0 leaves at least 100× margin.
- The direct measure, the converged-solve step error, exists only at rungs 2/5/10 (the converged-solve cells), not at the heater rungs. The proxy above is what the data allow.

**Strong-heater observed order.**
- At factor 0.1 (current scheme, recorded ladder): errors 1.58e-6 / 3.11e-6 / 7.79e-6 / 1.42e-5 / 7.07e-5 at 10 / 20 / 50 / 90 / 450×. Pair orders p = ln(e₂/e₁)/ln(M₂/M₁) are **0.98 / 1.00 / 1.02 / 1.00**.
- On the extended window: 1.82e-4 / 2.80e-4 / 4.08e-4 / 4.49e-4 at 1000 / 1500 / 2250 / 2600×, p = 1.06 / 0.93 / 0.67.
- So **the strong heater already runs at first order at factor 0.1** in this window. This is the order deficit noted under ruling 17.
- At factors 0.3 and 1.0 WINS recorded only 90× and 450×. One pair: p = 0.998 at both factors, equal to the factor-0.1 pair (1.00). So no order drop is visible on the one pair available.
- **WINS lacks the rungs to fit an order at the loosened factors.** The ladder is written and NOT launched:
  - file: `E31_lock_scheme/code/queue_R_wins_h1order.txt`, sha256 8fbd181465706aeb79d270bf82f86f7b0ac05af2c329f729bde73ac4b72ed312;
  - contents: identity cell `SMOKE|TGVm_64|x10|n23` first, then factors 1.0 and 0.3 at 1000, 1500, 2250, 2600 (extended window) and 50, 20, 10 (production window): 14 cells, about 2.3 L40S GPU-h;
  - dry run: 15 ids, 0 refused; ASCII checked.
  - Sonnet launches it from `code/` (after deploying the file) with: `sbatch -J e31_H1ord -p mit_normal_gpu --nice=200 --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_wins_h1order.txt,E31_NICE=200 e31_job.slurm`.
  - Reading rule: if the fitted order at factor 1.0 or 0.3 falls below the factor-0.1 order on the same rungs, the heater saving is borrowed from accuracy and the switch is rejected on the heater family as well.
- It does not affect the lock verdict, which is already NOT LOCKED.

## 4B. FFT heat preconditioner on the cases where the heat block matters

**Heat-block share of the wall.** Defined as Σ (wall of the heat-factor preconditioner M⁻¹ application, which contains every heat CG iteration of the Newton solve) / Σ step wall, over the regular steps. Predictor heat solves and the ramp are excluded. Per case and rung, with the inner heat CG iteration counts of Jacobi (current) and FFT:


| case | rung M | preconditioner | heat CG iterations per M⁻¹ | total heat CG iterations | heat-block (M⁻¹) wall s | step wall s | heat-block share of wall | FD-eq wall s |
|---|---|---|---|---|---|---|---|---|
| strong heater | 90 | Jacobi (current) | 83.6 | 16811 | 36.1 | 175.2 | 21 % | 103.6 |
| strong heater | 90 | FFT | 81.6 | 16401 | 55.7 | 194.8 | 29 % | 123.8 |
| strong heater | 450 | Jacobi (current) | 169.5 | 14746 | 28.5 | 76.1 | 37 % | 56.6 |
| strong heater | 450 | FFT | 154.8 | 13314 | 41.7 | 89.0 | 47 % | 71.0 |
| strong heater | 2250 | Jacobi (current) | 265.2 | 43223 | 80.5 | 146.9 | 55 % | 125.1 |
| weak heater | 50 | Jacobi (current) | 73.3 | 12317 | 26.7 | 122.5 | 22 % | 71.9 |
| weak heater | 50 | FFT | 73.1 | 12352 | 42.1 | 138.0 | 30 % | 87.7 |
| weak heater | 90 | Jacobi (current) | 89.6 | 9318 | 19.6 | 77.4 | 25 % | 50.2 |
| weak heater | 90 | FFT | 88.5 | 9025 | 30.0 | 87.3 | 34 % | 61.5 |
| weak heater | 400 | Jacobi (current) | 148.9 | 25308 | 49.0 | 124.1 | 39 % | 89.0 |
| hot bump | 100 | Jacobi (current) | 59.2 | 6454 | 3.5 | 11.3 | 31 % | 8.8 |
| hot bump | 100 | FFT | 52.5 | 5672 | 4.4 | 12.1 | 37 % | 9.7 |
| hot bump | 500 | Jacobi (current) | 91.4 | 12526 | 5.4 | 14.4 | 37 % | 13.0 |
| hot bump | 500 | FFT | 60.6 | 8115 | 5.8 | 14.8 | 39 % | 13.9 |
| hot bump | 2000 | Jacobi (current) | 133.6 | 32334 | 12.1 | 26.3 | 46 % | 27.5 |
| hot bump | 2450 | Jacobi (current) | 139.5 | 33619 | 12.4 | 26.5 | 47 % | 29.5 |
| Taylor–Green 64³ largest Mach | 10 | Jacobi (current) | 37.8 | 14579 | 10.6 | 31.0 | 34 % | 23.4 |
| Taylor–Green 64³ largest Mach | 10 | FFT | 25.3 | 9747 | 11.6 | 32.2 | 36 % | 24.7 |
| Taylor–Green 64³ largest Mach | 50 | Jacobi (current) | 74.2 | 53437 | 25.7 | 60.0 | 43 % | 48.0 |
| Taylor–Green 64³ largest Mach | 50 | FFT | 30.7 | 22186 | 23.1 | 57.5 | 40 % | 45.4 |
| Taylor–Green 64³ largest Mach | 150 | Jacobi (current) | 119.3 | 656214 | 253.0 | 631.9 | 40 % | 535.7 |
| Taylor–Green 64³ late | 10 | Jacobi (current) | 41.3 | 29714 | 20.0 | 56.4 | 36 % | 41.5 |
| Taylor–Green 64³ late | 10 | FFT | 12.0 | 8640 | 18.0 | 54.7 | 33 % | 39.8 |
| Taylor–Green 64³ late | 40 | Jacobi (current) | 71.1 | 38257 | 18.6 | 44.1 | 42 % | 36.3 |
| Taylor–Green 64³ late | 40 | FFT | 11.6 | 6245 | 13.1 | 38.8 | 34 % | 30.8 |
| Taylor–Green 64³ late | 98 | Jacobi (current) | 97.2 | 262449 | 111.1 | 301.7 | 37 % | 256.7 |
| Taylor–Green 64³ late | 98 | FFT | 10.5 | 28477 | 64.9 | 258.0 | 25 % | 212.8 |
| Taylor–Green 128³ late | 20 | Jacobi (current) | 54.1 | 38165 | 86.1 | 376.7 | 23 % | 248.5 |
| Taylor–Green 128³ late | 20 | FFT | 12.1 | 8564 | 55.6 | 346.2 | 16 % | 217.7 |
| Taylor–Green 128³ late | 80 | Jacobi (current) | 87.3 | 56777 | 115.5 | 369.7 | 31 % | 276.1 |
| Taylor–Green 128³ late | 80 | FFT | 10.5 | 6813 | 48.7 | 302.3 | 16 % | 207.0 |
| Taylor–Green 128³ late | 200 | Jacobi (current) | 112.2 | 448856 | 887.0 | 2335.3 | 38 % | 1711.1 |
| Kelvin–Helmholtz lowest stiffness | 5 | Jacobi (current) | 29.3 | 18940 | 16.4 | 50.8 | 32 % | 37.1 |
| Kelvin–Helmholtz lowest stiffness | 5 | FFT | 21.5 | 13857 | 18.5 | 53.2 | 35 % | 39.6 |
| Kelvin–Helmholtz lowest stiffness | 20 | Jacobi (current) | 54.5 | 21513 | 12.2 | 30.4 | 40 % | 24.1 |
| Kelvin–Helmholtz lowest stiffness | 20 | FFT | 29.1 | 11486 | 12.4 | 30.6 | 40 % | 24.4 |
| Kelvin–Helmholtz lowest stiffness | 61 | Jacobi (current) | 86.7 | 130116 | 57.6 | 168.8 | 34 % | 144.9 |
| Kelvin–Helmholtz lowest stiffness | 61 | FFT | 31.8 | 47689 | 48.4 | 161.2 | 30 % | 137.0 |
| Kelvin–Helmholtz largest Mach | 5 | Jacobi (current) | 23.3 | 9166 | 9.5 | 33.8 | 28 % | 24.6 |
| Kelvin–Helmholtz largest Mach | 5 | FFT | 19.4 | 7732 | 11.2 | 36.1 | 31 % | 26.9 |
| Kelvin–Helmholtz largest Mach | 50 | Jacobi (current) | 67.8 | 25431 | 12.8 | 30.7 | 42 % | 24.6 |
| Kelvin–Helmholtz largest Mach | 50 | FFT | 43.8 | 16618 | 14.0 | 32.0 | 44 % | 26.1 |
| Kelvin–Helmholtz largest Mach | 173 | Jacobi (current) | 122.7 | 297343 | 117.6 | 292.3 | 40 % | 252.7 |
| Kelvin–Helmholtz largest Mach | 173 | FFT | 60.2 | 152455 | 109.8 | 289.0 | 38 % | 247.1 |
| slab | 2 | Jacobi (current) | 16.8 | 14867 | 20.2 | 75.8 | 27 % | 54.0 |
| slab | 2 | FFT | 17.0 | 15020 | 24.0 | 79.7 | 30 % | 57.9 |
| slab | 5 | Jacobi (current) | 17.9 | 7231 | 9.2 | 33.1 | 28 % | 24.0 |
| slab | 5 | FFT | 19.1 | 7723 | 11.6 | 35.7 | 33 % | 26.7 |
| slab | 20 | Jacobi (current) | 24.1 | 5887 | 5.9 | 18.9 | 31 % | 14.9 |
| cloud | 5 | Jacobi (current) | 25.3 | 11670 | 11.4 | 37.0 | 31 % | 26.8 |
| cloud | 5 | FFT | 22.8 | 10534 | 13.3 | 38.8 | 34 % | 28.6 |
| cloud | 20 | Jacobi (current) | 49.5 | 7778 | 4.8 | 12.8 | 38 % | 10.6 |
| cloud | 20 | FFT | 32.9 | 5167 | 5.1 | 13.1 | 39 % | 11.0 |
| cloud | 62 | Jacobi (current) | 71.3 | 16676 | 8.2 | 18.5 | 44 % | 16.2 |


**What the table shows:**
- **Heat share is not unique to the heaters.** On the current scheme it is 21–37 % on the strong heater at 90–450× and 55 % at 2250×. On the weak heater it is 22–39 %, on the hot bump 31–47 %. Elsewhere: Taylor–Green 23–43 %, Kelvin–Helmholtz 28–42 %, slab 27–31 %, cloud 31–44 %. It reaches 45–60 % only at the heater and hot-bump ceilings.
- **FFT cuts the CG count where the conductivity is nearly uniform:**
  - Taylor–Green late window: 41 → 12, 71 → 12, 97 → 10.5 (64³); 54 → 12, 87 → 10.5 (128³);
  - Taylor–Green largest Mach at 50×: 74 → 31;
  - Kelvin–Helmholtz at 20–173×: halved;
  - hot bump at 500×: 91 → 61.
- **On the heaters it barely cuts it:**
  - strong heater 83.6 → 81.6 (90×) and 169.5 → 154.8 (450×);
  - weak heater 73.3 → 73.1 (50×) and 89.6 → 88.5 (90×).
- Each FFT iteration costs more than a Jacobi one, so the heat-block wall rises by about 50 %: strong heater 36.1 → 55.7 s at 90×, 28.5 → 41.7 s at 450×.
- The 450–1500× heater rungs where Jacobi-CG grows with the step (265 per M⁻¹ at 2250×, 149 at 400×) are exactly among the 23 cells that never ran (§4). There, the FFT preconditioner was not measured.

**Conclusions, as Sanaa's rule requires:**
- **(i)** The FFT preconditioner also loses on the heaters: FD-eq wall 1.195 / 1.255 on the strong heater, 1.220 / 1.225 on the weak heater. **So the preconditioner is not the explanation for, nor a remedy of, the heater cost. Item 1, the heater-cost hypothesis that this heat preconditioner would cut heater cost, is wrong as tested.**
  - Physical reading: the heaters' conductivity κ(T) varies strongly, so the constant-coefficient inverse at the mean conductivity κ̄ is a poor approximation of B_c, and the CG count does not fall.
  - A variable-coefficient preconditioner would be a different test, not this switch.
- **(ii)** It wins only on the Taylor–Green late window. It loses on Taylor–Green largest Mach (rung 10 wall 1.056; the 150× ceiling fails), on both Kelvin–Helmholtz states, the slab, the cloud, the hot bump and both heaters. The every-case rule rejects it as a global lock.
- **(iii) Per-family switch.**
  - Smooth family: it wins on Taylor–Green late but loses on Taylor–Green largest Mach, both Kelvin–Helmholtz states and the slab.
  - Heater family: it loses on every case.
  - Shocked family: it loses on the cloud.
  - **No family exists on which it wins every case, so a per-family switch is not justified by these data either.**

**Proposed ruling for Sanaa (not an autonomous lock):**
- Keep the Jacobi heat preconditioner in the base.
- Optionally allow the FFT preconditioner as a per-case switch, only where the heat CG count with Jacobi exceeds about 40 per M⁻¹ AND the conductivity is near-uniform (measured on the Taylor–Green late window: wall 0.75–0.96 at every rung).
- Close the question on the heaters with the three missing heater-ceiling cells (strong heater 2250×, weak heater 400×; FFT and both E1 factors), which are already in `code/queue_R_wins.txt`.



## 5. What this means for Stage 1

**The Stage-1 base is unchanged:**
- the locked scheme with exact products, charged as FD (FD-equivalent f and wall as the headline, raw beside);
- linear upwind-5 on every case;
- ramp start;
- no cheap win.

The WENO5-Z versions of the cloud, the blast and the slab use WENO5-Z plus the correction-pass fix, on the rungs where it was verified. The weak heater's WENO5-Z version stays held, because the fix was rejected there.

**Case by case, for the trimmed Stage 1** (accuracy block: Taylor–Green largest-Mach 64³, hot bump 64³, slab 64³; cost block: Taylor–Green 128³ at 120× and 200×, Kelvin–Helmholtz largest Mach at 100× and 173×):

| case | grid check | WENO fix | cheap wins | Stage-1 verdict |
|---|---|---|---|---|
| Taylor–Green vortex 64³, largest-Mach accuracy window | not scheduled by the orders (limitation stated) | not applicable (linear) | none lock (decided) | **READY** |
| Kelvin–Helmholtz 64³, largest Mach (cost block) | not scheduled; the Kelvin–Helmholtz grid check on the lowest-stiffness state is still pending | not applicable | decided | **READY** for the cost reading (f, wall at 100× / 173×). Its accuracy columns stay provisional until the Kelvin–Helmholtz dx difference lands |
| Taylor–Green vortex 128³, late window (cost block) | provisional PASS (§3) | not applicable | decided | **READY**. Cost cells do not depend on the grid verdict; 120× and 200× both complete on the current scheme (6.02e-7, 1.29e-6) |
| slab with pressure 64³, linear upwind-5 | not scheduled (limitation stated) | not applicable to the linear arm | decided | **READY** |
| slab with pressure 64³, WENO5-Z + fix | as above | approved on 10× only | decided | **HOLD**. Its Stage-1 queue includes 20×, 32×, 50×, which were never run with the fix and fail under live WENO5-Z. First run the three fix cells at 20×, 32×, 50× (the missing part of the WENO-fix check), then launch |
| hot conduction bump 64³ | **pending**: the dx-difference references are deployed (12:09) but not submitted; the eighth-step reference takes about 4.4 h | not applicable | decided | **NOT READY**. The grid check is its only open item, and the orders give convergence checks priority, so wait for its dx difference. If the dx difference passes, launch at once |
| cloud, blast, strong heater, weak heater, Kelvin–Helmholtz lowest stiffness, Taylor–Green late 64³ | — | — | — | not in the trimmed Stage 1 |

The judge script (`results/preS1_verdicts.json`, regenerated after the fix) now reads ready for Taylor–Green largest-Mach 64³, Kelvin–Helmholtz largest Mach, Taylor–Green 128³, and the linear slab. It also marks the WENO5-Z slab ready. This Opus verdict overrides that one entry to HOLD, for the coverage reason above. The Stage-1 queue files were regenerated (`code/stage1/s1_percase.py --from-verdicts`). Their contents are unchanged except the WENO5-Z slab queue, which now carries the fix token. Nothing was launched.

**Still open before the remaining grid checks can close:**
- the grid-check references and dx differences for Kelvin–Helmholtz lowest stiffness, the blast, the strong heater, the weak heater and the hot bump (the fix is deployed, not submitted);
- the state re-check for Taylor–Green 128³;
- the fix cells at the WENO5-Z cloud rungs 20× to 100×, blast 10× and 20×, slab 20× to 50×, and on the cloud at 128³.
