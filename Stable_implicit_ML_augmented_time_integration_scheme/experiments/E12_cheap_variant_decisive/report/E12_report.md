# E12 — decisive runs of the cheap variant with κ′ in the preconditioner: status report

Updated 2026-10-07 ~20:00 EDT (laptop clock). **Status: RUNNING on ORCD, laptop-free.** The socket was refreshed, v2
was deployed (checksums verified), and smoke2 passed. The weak heater 128³ is complete: see
report/E12_interim_weak_heater.md (interim tables). The strong heater 128³ is running. Queued after it: smoke3 (tests
the repaired-S2 arm and the instrumented RK3 and split counters), then the weak and strong heater resume jobs (the
measured RK3 and split baselines and the S2 arm), then Taylor–Green 128³, Taylor–Green 64³, blast 64³ and blast 128³.
Each chain rebuilds report/E12_tables.md and report/plots on ORCD when it ends. Parts 2 and 3 below (the first smoke
test, the tolerances) still stand.

## Part 1. What is ready

- **Spec:** spec/SPEC.md. Part A = the request verbatim. Part B = the concrete choices. Part C = the user's rulings of
  2026-10-07, which replace B3, B4 and B8. B10 = the two-column cost order.
- **Code v2:** code/e12_gpu.py (sha256 7e93fd11…e7c0). Laptop-checked for syntax, the plan arithmetic, the stop rule
  and the probe logic. No laptop JAX is available, so the GPU smoke (v2) is still the gate.
  - The stop rule is the user's ruling, as class `S0Ruling`. The floor is taken over the passes only. A step is
    accepted on the floor only if floor ≤ 1e-3‖G0‖. A floor above that fails the step. The pass cap also fails the
    step. A failed step ends the march.
  - The rule is swapped into e10_reuse.StepR through its module global. No E8 or E10 file is edited.
  - The scheme under test is E10 step C, with κ′ in the preconditioner (6c) in both configurations:
    - heaters: items 1+2+3+5, τ_in 3e-2;
    - flow cases: item 1, τ_in 3e-3.
  - The blast arm b rebuilds the chord matrix at every pass. It reuses f(u^k), so there is no extra f. It clears the
    kept GCRO space at every rebuild, because that space belongs to the old matrix.
  - A 20-step bisection probe sets M_obs. It runs before the long marches.
  - The h/4, h/2 and RK3 marches are separate entries, and each can resume after a stop.
  - The split method runs on the same Δt ladder, plus once at its own max step.
  - The heater test arms: (a) a second exact-L correction; (b) the δρ, δm → δT coupling inside the CG factor.
- **Plan per case (from the rulings):**
  - weak heater 128³: M = 10, 20, 50, 100, plus M_obs;
  - strong heater 128³: M = 10, 20, 50, 90, plus M_obs;
  - Taylor–Green 128³: M = 2, 5, 10, 20, plus M_obs;
  - Taylor–Green 64³: M = 1, 2, 5, plus M_obs;
  - blast 64³: M = 1, 2, 3, 5, plus M_obs, arms a and b;
  - blast 128³: M = 1, 2, 5, 10, plus M_obs, arms a and b.
  - T_end = t₀ + K·h_RK3. K is the smallest common multiple of all M used that is ≥ 20 × max M. It falls back to
    ≥ 10 × max M if the reference ladder would exceed ~4 GPU-h.
  - Errors are sampled at ≤ 50 intervals per M, plus the last one. Wall time and f-count are recorded at every
    interval.

## Part 2. Smoke test v1 (job 25189169, L40S node3204, v1 code, before the rulings) — machinery check only

These runs used the superseded plan: M = 10, the old 10·floor rule and 3 intervals. Under the user's stop rule, the
Taylor–Green step 3 below would FAIL. The error norm is the scheme norm, with the field scales of the h/4 reference at
that time. The population is every cell and all 5 fields, with no mask.

### 2.1 Reference and RK3, Taylor–Green 64³ (h_RK3 = 4.0802e-4, t₀ = 1.2000025; t_f = 6.03 ms)

| t/h_RK3 | ‖u_{h/2} − u_{h/4}‖ | ‖u_h − u_{h/2}‖ | observed p | reference error estimate | RK3 error | RK3 wall s per 10 steps |
|---|---|---|---|---|---|---|
| 10 | 6.32e-11 | 1.55e-10 | 1.29 | 4.36e-11 | 2.14e-10 | 0.146 |
| 20 | 6.22e-11 | 1.91e-10 | 1.61 | 3.02e-11 | 2.33e-10 | 0.148 |
| 30 | 6.67e-11 | 2.27e-10 | 1.77 | 2.78e-11 | 2.65e-10 | 0.148 |

The RK3 error at h_RK3 is only 5–10× the reference's own error estimate (margin 0.10–0.20, the rule needs ≤ 0.1).
So the Taylor–Green 64³ RK3 cells are **reference-limited**. The observed order is 1.3–1.8, not 3, as expected.

### 2.2 Reference and RK3, shocked blast 64³ (h_RK3 = 4.3337e-3, t₀ = 0.5020681; t_f = 6.33 ms)

| t/h_RK3 | ‖u_{h/2} − u_{h/4}‖ | ‖u_h − u_{h/2}‖ | observed p | reference error estimate | RK3 error | RK3 wall s per 10 steps |
|---|---|---|---|---|---|---|
| 10 | 7.36e-7 | 3.36e-6 | 2.19 | 2.07e-7 | 3.45e-6 | 0.155 |
| 20 | 8.83e-7 | 4.26e-6 | 2.27 | 2.31e-7 | 4.48e-6 | 0.157 |
| 30 | 8.85e-7 | 4.79e-6 | 2.44 | 2.01e-7 | 5.08e-6 | 0.157 |

Here the margin e_ref / RK3 error is 0.04–0.06 (≤ 0.1), so RK3 at h_RK3 is NOT reference-limited on the blast.

### 2.3 Split implicit heat, intervals of 10 h_RK3

| case | j | x = 10 h / Δt_split,max | substeps | error | f-count | wall s |
|---|---|---|---|---|---|---|
| Taylor–Green 64³ | 1 | 0.392 | 1 | 1.12e-6 | 3.34 | 0.101 (includes the first-call overhead) |
| Taylor–Green 64³ | 2 | 0.392 | 1 | 1.86e-6 | 3.34 | 0.031 |
| Taylor–Green 64³ | 3 | 0.392 | 1 | 2.47e-6 | 3.34 | 0.030 |
| blast 64³ | 1 | 1.234 | 2 | 5.19e-4 | 6.67 | 0.132 |
| blast 64³ | 2 | 1.179 | 2 | 6.09e-4 | 6.67 | 0.060 |
| blast 64³ | 3 | 1.149 | 2 | 6.00e-4 | 6.65 | 0.058 |

- Split's max step at t₀: Taylor–Green 64³ ≈ 25.5 h_RK3; blast 64³ ≈ 8.1 h_RK3.
- At its own max step, to t₀ + 30 h_RK3:
  - Taylor–Green 64³: 2 steps (25.5 h, then 4.5 h), error 1.17e-5, wall 0.063 s;
  - blast 64³: 4 steps, error 3.49e-3, wall 0.122 s.

### 2.4 New scheme, Taylor–Green 64³ at 10× h_RK3 (Δt = 4.0802e-3), arm a

| j | stop clause (v1 rule) | passes | inner its per pass | final ‖G‖/‖G0‖ | under the ruling | n_f | n_L | n_Lκ | f-count | wall s | error | E₄(p) | E₄(ρ) | min ρ | min p | min T |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1e-6 | 9 | 3,5,4,3,3,3,2,2,1 | 3.3e-7 | accepted | 72 | 388 | 1784 | 114.7 | 1.450 | 5.32e-8 | 9.49e-6 | 1.17e-5 | 0.99510 | 0.57186 | 0.95402 |
| 3 | pass cap | 10 | 3,5,5,4,3,3,2,1,2,1 | 1.0e-5 | **FAIL** (pass cap) | 80 | 431 | 1987 | 127.5 | 1.641 | 7.03e-8 | 9.46e-6 | 1.18e-5 | 0.99492 | 0.57163 | 0.95390 |

- The 6c preconditioner was in use: n_L includes 130 and 145 exact-L products inside it.
- The inner solves are short (1–5 iterations). The limit is the outer chord contraction, not the inner solve.
- Start-interval wall: **invalid**. It was timed with JIT compilation inside. This is fixed in v2; see the incident log.
- Per interval of 10 h_RK3: RK3 costs 0.146 s and gives an error of 2.3e-10, which is reference-limited. The split
  method costs 0.031 s and gives 1.9e-6. The new scheme costs 1.45 s and gives 5.3e-8.

### 2.5 New scheme, blast 64³ at 10× h_RK3, arm b

The march was non-finite before the first solve: f at the predictor u^P is non-finite (1 f, 0.03 s). This is an
outcome at 10× (y = 2.47, 87% of 2√2), not a code fault. The new ladder for the blast 64³ stops at M = 5.

### 2.6 Arnoldi re-measured (40 vectors, h_RK3 (J − J_heat), as E9 A2.5)

| case | random start: largest-|Im| Ritz value (rel. residual) | checkerboard start: same | max|Im| per h_RK3 | handed-over value |
|---|---|---|---|---|
| Taylor–Green 64³ | −0.0168 + 0.0778i (0.15) | −0.0198 + 0.0761i (0.23) | 0.0778 | 0.078 |
| blast 64³ | −0.0648 + 0.2415i (0.09) | −0.0744 + 0.2466i (0.05) | 0.2466 | 0.247 |

The re-measured values agree with the handed-over values to within 0.3%. The M_th arm that used them was dropped by
the user's ruling.

## Part 3. Tolerances and stop criteria (every tolerance of the v2 runs)

| item | value |
|---|---|
| Predictor | exact-L SBDF2, FGMRES(10) on the energy row to τ_P = 1e-3, right-preconditioned by Jacobi-CG at τ_CG,pred = 1e-3 |
| Outer stop, 1e-6 clause | ‖G‖ ≤ 1e-6‖G0‖ |
| Outer stop, floor clause (user ruling) | floor = min ‖G_k‖ over passes 1…s, where s is the first stall pass (‖G_k‖ ≥ 0.9‖G_{k−1}‖); accept at ‖G‖ ≤ 10·floor only if floor ≤ 1e-3‖G0‖; otherwise the step FAILS |
| Pass cap | 10 passes; reaching it without acceptance FAILS the step; a failed step ends the march |
| Inner solver | GCRO(10) (reuse item 1: kept space across restart cycles and passes), restart 10, inner cap 100 new vectors per pass |
| Inner tolerance τ_in | 3e-3 (flow cases); 3e-2 (heaters) |
| Heat preconditioner | 5 factors (I − γΔt L), γ = 0.2780538411364523. Each factor: frozen-κ energy-row Jacobi-CG at τ_CG = 1e-3, plus ONE exact-L Richardson correction (6c, κ′ included): w = w0 + M_κ⁻¹(r − (I − γΔt L) w0) |
| Heater test arm (a) | 6c plus a second exact-L correction per factor |
| Heater test arm (b) | 6c with the right side z_E + γΔt L_κ[δT(δρ, δm)] inside each CG factor |
| FD slope | Ṅ = [f(u + εf) − f]/ε − L f, ε = 1e-7 (1 + ‖u‖₂)/‖f‖₂ |
| FD chord products | J v = [f(u_A + εv) − f(u_A)]/ε, ε = 1e-7 (1 + ‖u_A‖₂)/‖v‖₂; u_A = u_n (arm a, heaters) or the iterate (arm b); two products per A·v (one with item 3, heaters) |
| Reuse items | heaters 1+2+3+5 (item 2: linear residual between true residuals; item 3: one FD product per vector; item 5: extrapolated pass-0 slope); flow cases item 1 |
| Weights | option B (e8_weights) |
| Split method | Strang: conduction Δt/2, RK3 flow Δt, conduction Δt/2. Conduction = SDIRK2 L-stable (γ = 1 − 1/√2), energy row, κ frozen at the substep start, each stage one Jacobi-CG at τ_CG = 1e-6. Max step 0.9·min Δx / max(\|u_i\| + c), recomputed every substep |
| Probe | 20 steps; pass = ≥ 18 by the 1e-6 clause and no failed step; grid 1–10, then steps of 5 to 50, of 10 to 200, of 50 to 1000 |
| Reference | RK3 at h_RK3/4, certified against h_RK3/2 and h_RK3; observed p = log₂(d₂/d₁); e_ref = d₁/(2^p − 1) (if p > 0.3), else d₁; reference-limited if e_ref > 0.1 × the error |
| Error norm | per field: RMS over all cells of x / max\|u_ref,field\|; then RMS over the 5 fields; no mask |
| Cost columns | f-count = RK3 3 per step; split 3 per flow substep + 0.012 n_Lκ; new scheme n_f + 0.055 n_L + 0.012 n_Lκ. Plus plain wall seconds, compilation excluded |
| Precision | float64 throughout (x64 asserted); reference states stored as float64 |

## Unreconciled numbers

- **U-E12-1. RK3 wall per step.** Smoke v1 measured 14.6–15.7 ms per RK3 step at 64³, which is 2.4–2.5 t_f, not 3
  t_f. The user's note says RK3 costs about 3.6–3.8 t_f per step. Here t_f is the Ctx-timed f, at 6.0–6.3 ms. The
  difference is not explained yet: a fused RK3 kernel, or the t_f measurement, are candidates. Plain wall seconds are
  the reported measure, so this does not change any comparison. It does mean the f-count and the wall ratios will
  differ.
- **U-E12-2. Reference margin.** On Taylor–Green 64³, RK3 at h_RK3 is only 5–10× above the h/4 reference's own
  error estimate (margin 0.10–0.20). Those cells will be flagged reference-limited unless the observed order rises.
  On the blast 64³ the margin is 0.04–0.06, which passes. An h/8 level would cure the Taylor–Green margin. It is not
  in the ruled plan.
