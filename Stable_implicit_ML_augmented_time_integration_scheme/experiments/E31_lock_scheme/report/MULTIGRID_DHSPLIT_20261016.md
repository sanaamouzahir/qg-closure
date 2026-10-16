# Multigrid heat preconditioner and the preconditioned split comparator (2026-10-16, Opus judge)

Data: the fetched result entries at commit a3fe0be4. No steps/ files were needed: every cell records its per-step counts inside the entry.
- Our scheme, multigrid arm and logged-Jacobi arm: ORCD job 26002022, 12 entries, all `ok`. Runner e31_run_x3.py sha 151f52a4. Identity cell `SMOKE|TGVm_64|x10|n31` reads 5.218646823913908e-09 / 5.344722958653048e-09 / 5.484508254404822e-09: **PASS**. The GPU self-check cell (strong heater, 1000×, ramp + 1 step) is `ok` with `self_check.pass = true`: JAX vs numpy V-cycle rel 3.9e-18 / 3.8e-17, solution rel 5.6e-17 / 1.6e-16, equal iteration counts (8 real, 9 complex, at 1e-12).
- Split comparator, multigrid arm and logged-Jacobi arm: ORCD job 26002025, 6 entries, all `ok`. Runner e31_dh_x3.py sha 25d0336e. That runner has no identity cell. Its logged-Jacobi arm reproduces the earlier recorded split cells exactly (section 4), which is the substitute check.
- Extraction: throwaway scripts in the session scratchpad. They read the entries only, in float64.

Words used below:
- **heat solve**: one CG (or complex COCG) solve of one partial-fraction factor (I − (Δt/p_j)L_κ) of the heat block, to relative residual τ_CG.
- **heat-block apply**: one application of the whole factored heat preconditioner M⁻¹ inside the outer Krylov solve. It contains 6 heat solves per stage pair (2 real, 4 complex).
- **operator applies (S)**: applications of the frozen heat operator L_κ (one CG iteration = 1, plus 1 initial residual per solve).
- **fine-eq**: S plus the V-cycle cost in fine-grid operator equivalents (coarse levels weighted 8^−l). One V-cycle = 4.6 fine-eq.
- **Jacobi**: the production preconditioner. The logged-Jacobi arm has the same numerics as production plus the per-step record. Its errors equal the recorded production cells to every digit (section 4).
- Production heat-solve tolerance: τ_CG = 1e-3 for our scheme. The split uses 1e-10.
- Cost columns follow the ruling of 2026-10-15: raw f count, then plain measured wall. Heat solves are not in f for any scheme.

## 1. Multigrid: CG iterations per heat solve, per cell

Per step: min / median / max over that cell's regular steps (the ramp start is listed apart). Every cell is reported on its own; nothing is pooled across cells.

### 1a. Iterations per heat solve (the solvability numbers)

| case (grid) | M | steps | multigrid: its per solve (real / complex / all) | Jacobi: its per solve (real / complex / all) | ramp start, its per solve (MG / Jacobi) |
|---|---|---|---|---|---|
| strong heater 128³ | 50 | 179 | 2/2/3 · 2/3/4 · **2/3/4** | 3/8.5/11 · 8/14/19 · **3/14/19** | 2/2/4 · 4/5/14 |
| strong heater 128³ | 1000 | 12 | 2/3/3 · 1/4/5 · **1/3/5** | 3/14/34 · 1/47/63 · **1/42/63** | 2/3/4 · 2/12/49 |
| strong heater 128³ | 2600 | 4 | 2/3/4 · 3/4/5 · **2/3/5** | 4/19/48 · 7/60/123 · **4/57/123** | 2/3/5 · 2/16/59 |
| weak heater 128³ (linear upwind-5) | 400 | 9 | 2/3/3 · 1/3/4 · **1/3/4** | 3/12.5/24 · 1/32/41 · **1/28/41** | 2/3/4 · 3/9.5/29 |
| hot bump 64³ | 1000 | 30 | 2/3/4 · 2/3/5 · **2/3/5** | 3/15/22 · 7/21/32 · **3/18/32** | 2/3/4 · 4/17/27 |

### 1b. Per step and per cell: CG iterations, operator applies, f, wall, end error

CG iterations, heat-block applies and operator applies are per step (min/median/max). "CG per heat-block apply" is the cell total divided by the cell's heat-block applies.

| case | M | precond. | CG its per step | heat-block applies per step | CG per heat-block apply | S per step | fine-eq per step | f (cell) | plain wall, steps / whole cell (s) | heat-block share of step wall | end error (unit) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| strong heater 128³ | 50 | MG | 33/35/52 | 2/2/3 | 17.5 | 45/47/70 | 251/262/390 | 551 | 299.1 / 306.0 | 0.17 | 7.788311e-6 (9000) |
| strong heater 128³ | 50 | Jacobi | 136/146/221 | 2/2/3 | 73.0 | 148/158/239 | 148/158/239 | 551 | 308.0 / 314.9 | 0.19 | 7.788317e-6 (9000) |
| strong heater 128³ | 1000 | MG | 95/116/229 | 5/6/12 | 19.4 | 125/152/301 | 697/847/1678 | 85 | 54.3 / 69.8 | 0.22 | 1.8179e-4 (13000) |
| strong heater 128³ | 1000 | Jacobi | 749/1557/5926 | 4/7.5/31 | 202.7 | 773/1602/6112 | same as S | 96 | 111.0 / 128.5 | 0.45 | 1.8202e-4 (13000) |
| strong heater 128³ | 2600 | MG | 284/335/413 | 14/16.5/20 | 20.4 | 368/434/533 | 2052/2420/2971 | 71 | 41.5 / 65.1 | 0.25 | 4.5403e-4 (13000) |
| strong heater 128³ | 2600 | Jacobi | 9720/13259/20867 | 35/48.5/71 | 281.3 | 9930/13550/21293 | same as S | 68 | 190.4 / 219.8 | 0.55 | 4.4910e-4 (13000) |
| weak heater 128³ | 400 | MG | 232/286/504 | 12/15/27 | 19.1 | 304/376/666 | 1695/2096/3713 | 89 | 87.5 / 104.2 | 0.25 | 4.8588e-4 (4000) |
| weak heater 128³ | 400 | Jacobi | 2087/2573/4520 | 14/18/32 | 148.9 | 2171/2681/4712 | same as S | 93 | 124.9 / 141.5 | 0.40 | 4.8974e-4 (4000) |
| hot bump 64³ | 1000 | MG | 30/46/255 | 2/3/11 | 16.9 | 42/64/321 | 235/358/1798 | 146 | 12.3 / 17.0 | 0.32 | 5.7411e-5 (31000) |
| hot bump 64³ | 1000 | Jacobi | 207/240.5/6843 | 3/3/47 | 111.2 | 225/258.5/7125 | same as S | 153 | 19.5 / 27.6 | 0.32 | 5.7273e-5 (31000) |

Not in the heat-solve counts: the predictor's own CG solves. They are not multigrid-preconditioned in this arm; the predictor preconditioner is wired but was not queued. They take 31 / 157 / 280 CG iterations per step at 50× / 1000× / 2600× on the strong heater, 112 at 400× on the weak heater, and 0 on the hot bump. They are equal in both arms.

Footnote (aggregate, after the table): multigrid CG per heat-block apply is 16.9 to 20.4 in every cell. Jacobi gives 73 to 281.

### 1c. Comparison with the earlier FFT-preconditioner cells (cheap-wins run 25890347; there are no Chebyshev cells)

Those cells ran at other rungs, so the comparison is against their own Jacobi twin at the same rung.

| case | M | CG per heat-block apply, Jacobi → FFT | step wall (s), Jacobi → FFT |
|---|---|---|---|
| strong heater 128³ | 90 | 83.6 → 81.6 | 175.2 → 194.8 |
| strong heater 128³ | 450 | 169.5 → 154.8 | 76.1 → 89.0 |
| weak heater 128³ | 50 | 73.3 → 73.1 | 122.5 → 138.0 |
| weak heater 128³ | 90 | 89.6 → 88.5 | 77.4 → 87.3 |
| hot bump 64³ | 100 | 59.2 → 52.5 | 11.3 → 12.1 |
| hot bump 64³ | 500 | 91.4 → 60.6 | 14.4 → 14.8 |

The FFT preconditioner cut iterations by at most 34 % and lost wall in every cell. Multigrid cuts CG per heat-block apply 4–14× and wins wall in four of the five cells. The fifth (strong heater 50×) is a near tie: 0.97.

### 1d. Where the wall saving comes from (per cell, regular steps)

| case | M | step wall (s), Jacobi → MG | heat block (s) | outer Krylov (s) | rest (s) | heat-block applies (cell) | exact tangents (cell) |
|---|---|---|---|---|---|---|---|
| strong heater 128³ | 50 | 308.0 → 299.1 | 58.3 → 50.9 | 114.4 → 114.0 | 135.2 → 134.2 | 359 → 359 | 1256 → 1256 |
| strong heater 128³ | 1000 | 111.0 → 54.3 | 49.9 → 12.4 | 41.0 → 26.0 | 20.1 → 15.9 | 129 → 82 | 327 → 223 |
| strong heater 128³ | 2600 | 190.4 → 41.5 | 105.5 → 10.3 | 64.3 → 21.2 | 20.6 → 10.0 | 203 → 67 | 438 → 167 |
| weak heater 128³ | 400 | 124.9 → 87.5 | 49.5 → 21.7 | 53.8 → 46.3 | 21.6 → 19.5 | 170 → 146 | 409 → 357 |
| hot bump 64³ | 1000 | 19.5 → 12.3 | 8.1 → 4.3 | 6.4 → 3.9 | 4.9 → 4.1 | 175 → 106 | 469 → 327 |

Two effects add up:
- **The heat solve itself is cheaper.** Wall per heat-block apply is 0.142 / 0.151 / 0.154 s for multigrid at 50× / 1000× / 2600× on the strong heater: flat. Jacobi takes 0.162 / 0.387 / 0.520 s.
- **The outer Krylov solve needs fewer heat-block applies.** At 2600× it drops from 203 to 67. The more accurate preconditioner gives a better M⁻¹, so the outer solve needs fewer iterations.

The X3 laptop forecast was at most 25–40 % off the step wall at the ceiling rungs. Measured: 51 % off at 1000× and 78 % off at 2600×. The forecast left out the second effect.

### 1e. The solvability sentence

**It can be written, for the production tolerance and the tested range:**

> With the geometric multigrid V-cycle preconditioner, each heat-factor solve (real or complex shift) converges to τ_CG = 1e-3 in at most 5 CG iterations: median 3, max 4–5 in every cell. This holds over a 52× range of step size on the strong heater 128³ (M = 50, 1000, 2600 times the RK3 step), at M = 400 on the weak heater 128³ and at M = 1000 on the hot bump 64³. The same median on 64³ and 128³ shows the count is grid-independent. One iteration costs one operator apply plus one V-cycle (4.6 fine-operator equivalents), so one heat solve costs about 22 fine-operator equivalents at the median (3 iterations) and at most about 34 (5 iterations), independent of M. Jacobi-preconditioned CG needs median 14 → 42 → 57 and max 19 → 63 → 123 iterations per solve over the same three step sizes.

Caveats that must go with the sentence:
1. **It bounds the cost of one heat solve, not the heat cost per step.** The heat-block applies per step grow with M: median 2 → 6 → 16.5 on the strong heater. That growth comes from the Newton / outer-Krylov count, a property of the nonlinear solve, not of the heat solve. So the per-step heat cost is not independent of M: multigrid CG per step has median 35 → 116 → 335.
2. **It is a statement at τ_CG = 1e-3.** At tight tolerance the multigrid count grows slowly with stiffness:
   - split comparator at 1e-10: median per solve 2.5 / 7 / 8, max 6 / 11 / 12, at M = 50 / 1000 / 1500;
   - 3-D twin of the novelty lane at 1e-10, GMRES with one V-cycle per iteration: 7–8 cycles at |x| = 10 rising to 19–20 at |x| = 1e4.

   It stays far below Jacobi, which needs median 6.5 / 48.5 / 62 and max 23 / 112 / 144 on the same split cells.
3. **The predictor's CG solves are not yet multigrid-preconditioned.** That would be the predictor-preconditioner arm, which is wired but not queued. They are up to 280 CG iterations per step at 2600×, on top of the 335 heat-solve iterations.
4. **Range.** The largest rung tested is 2600× on the strong heater 128³. The ceiling there is 3000× (cap_hit); see the grid-check verdict.

## 2. Split comparator on the strong heater 128³: ours vs split at 50 / 1000 / 1500×

All numbers are at the equal-error table's window T = 9000 units (cumulative f and wall up to unit 9000). Errors are on the 128³ grid against the 128³ reference. Ours has no multigrid cell at 1500×, so the recorded Jacobi cell stands there.

| M | scheme, precond. | error at T = 9000 | raw f | heat operator applies S (fine-eq) | CG its | plain wall (s) | f + heat at measured cost* |
|---|---|---|---|---|---|---|---|
| 50 | ours, MG | 7.788e-6 | 551 | 14,538 (53,828) | 6,386 | 306.0 | 959 |
| 50 | ours, Jacobi | 7.788e-6 | 551 | 34,643 | 26,490 | 311.5 | 809 |
| 50 | split, MG | 4.456e-6 | 540 | 11,520 (64,223) | 8,640 | 53.8 | 1039 |
| 50 | split, Jacobi | 4.456e-6 | 540 | 30,782 | 27,902 | 51.9 | 787 |
| 1000 | ours, MG | 1.453e-4 | 65 | 3,392 (11,613) | 1,359 | 51.3 | 153 |
| 1000 | ours, Jacobi | 1.453e-4 | 73 | 20,231 | 18,046 | 85.6 | 225 |
| 1000 | split, MG | 5.751e-4 | 27 | 1,136 (6,333) | 992 | 3.59 | 77 |
| 1000 | split, Jacobi | 5.751e-4 | 27 | 8,447 | 8,303 | 6.15 | 90 |
| 1500 | ours, Jacobi (no MG cell) | 2.198e-4 | 52 | 19,191 | 17,026 | 74.9 | 195 |
| 1500 | split, MG | 1.090e-3 | 18 | 832 (4,638) | 736 | 2.55 | 54 |
| 1500 | split, Jacobi | 1.090e-3 | 18 | 6,975 | 6,879 | 4.81 | 70 |

\* The heat solves priced at the cell's own measured cost of one frozen heat-operator apply: t_L_frozen / t_f = 0.0075 (ours) and 0.0077 (split) f per apply.
- V-cycles are priced at their fine-eq. This is the 2nd-order surrogate operator, so it is an upper estimate.
- Ours: S includes the predictor's solves.
- Split: also includes f_heat calls × 0.016 and κ evaluations × 0.0028.
- Exact heat-Jacobian applications and exact tangents are not included for ours. They are not heat solves (section 2c).

Whole-window cells (to their own end) for completeness:
- split 50× / 1000× / 1500× (MG): end error 5.474e-6 (13500) / 6.495e-4 (13000) / 1.235e-3 (13500), f 810 / 39 / 27, wall 80.4 / 5.12 / 3.77 s;
- per split step, MG: CG 48 / 110 / 123, S 64 / 126 / 139, fine-eq 357 / 702 / 775, wall 0.30 / 0.38 / 0.40 s;
- per split step, Jacobi: CG 155 / 925 / 1156, S 171 / 941 / 1172, wall 0.29 / 0.68 / 0.79 s;
- 16 solves per step in every cell, one substep per step.

### 2a. Does the equal-error comparison change? (strong heater 128³, same targets and interpolation as the RAW table)

The interpolation is re-run with the RAW table's method: log-log between adjacent completed rungs, no extrapolation. It reproduces the RAW table exactly: ours 1583 / 229 / 60, split 862 / 184 / 53, raw/split 1.837 / 1.244 / 1.134.

"MG where measured" means:
- ours uses the multigrid cells at 50× and 1000×, Jacobi elsewhere;
- the split uses multigrid at 50 / 1000 / 1500×, Jacobi elsewhere.

So the 2.21e-5 target has no multigrid rung on either side, and the 2.67e-6 target has one only on the split side.

| target error | raw f ratio ours/split (Jacobi / MG where measured) | f + heat ratio (Jacobi / MG where measured) | plain wall ratio ours/split (Jacobi / MG where measured) |
|---|---|---|---|
| 2.67e-6 | 1.837 / 1.837 | 1.775 / 1.549 | 10.96 / 10.77 |
| 2.21e-5 | 1.244 / 1.244 | 1.160 / 1.160 | 6.56 / 6.56 |
| 1.83e-4 | 1.134 / 1.077 | 1.477 / 1.276 | 8.31 / 7.17 |

What this says, per item:
- **Raw f: unchanged.** The split's multigrid arm changes no split f (810 / 39 / 27, identical) and no split error (≤ 6e-9 relative, the 1e-10 solve tolerance). Our multigrid arm moves our f at 1000× from 73 to 65 at T = 9000 and the error by −0.005 %. The 1.83e-4 target moves 1.134 → 1.077. The band "ours within 1.1–1.8× of the split on the strong heater" stands.
- **Counting heat solves at measured operator cost leaves the band where it is: 1.16–1.78 (Jacobi), 1.16–1.55 (MG where measured).** The heat-solve cost is a small fraction of f on both sides at these rungs: 0.0075 f per apply. At low error it moves the ratio slightly in our favour, because the split's 16 tight solves per step cost about as much as our looser ones. At high error it moves it against us (1.13 → 1.48), because our large-M heat blocks need many outer-Krylov applies. Multigrid on both sides pulls that back to 1.28.
- **Plain wall does not support the raw-f band.** At equal error our measured wall is 6.6–11× the split's on the strong heater 128³. This is the cost-ruling headline, so it must accompany any raw-f sentence. Section 2c gives the cause.

### 2b. Plain-wall decomposition (L003 coherence check of the wall against counts × unit times)

Strong heater 1000× at T = 9000. Unit times are from the cells: t_f 61.4 ms, t_jvp 144 ms (2.35 f), exact heat Jacobian 2.32 ms, frozen heat operator 0.465 ms.

| cell | f | exact tangents | exact heat-Jacobian applies | frozen heat applies + V-cycles | sum | measured | unattributed |
|---|---|---|---|---|---|---|---|
| ours, Jacobi | 73 × 61.4 ms = 4.5 s | 268 × 0.144 = 38.6 s | 1792 × 2.33 ms = 4.2 s | 20,231 × 0.466 ms = 9.4 s | 56.7 s | 85.6 s | 34 % (Krylov / CG vector work, diagnostics) |
| ours, MG | 65 → 4.0 s | 210 → 30.2 s | 1436 → 3.3 s | (3,392 + 8,221) × 0.465 ms = 5.4 s | 42.9 s | 51.3 s | 16 % |
| split, Jacobi | 27 → 1.66 s | — | — | 8,447 × 0.474 ms = 4.0 s | 5.7 s | 6.15 s | 8 % |

The counts reproduce 66–92 % of every measured wall, and the remainder has the expected sign and size. No contradiction.

### 2c. Why the raw-f band and the wall disagree

The exact tangents are not in raw f, and they are about 45–60 % of our step wall. At 1000× they cost 38.6 s of 85.6 s; at 50× the outer Krylov, which is tangent-dominated, plus the rest are 249 of 308 s. The heat solves are a secondary factor.
- The FD-equivalent f column of the RAW table prices the tangents. It gives ours/split = 4.3 / 3.1 / 3.9 at the three targets (3692 / 569 / 208 vs 862 / 184 / 53).
- That is closer to the wall ratio than raw f is.
- Neither raw f nor FD-eq f explains the whole 6.6–11× wall gap on the strong heater. Per accepted step, the split is one RK3 step plus 16 cheap, well-conditioned solves at 0.30–0.40 s. Ours is 3.4–6.7 s.

## 3. L003 consistency checks: no contradiction, no STOP

1. **Logged-Jacobi arm = production, to every digit.**
   - Our scheme: end errors 1.820195102380398e-4, 4.49100317541347e-4, 7.788317333271374e-6, 4.897366396663779e-4 and 5.727255736226336e-5 equal the recorded cells (job 25751400). f, CG and heat-block counts are equal too.
   - Split: 5.750515205120933e-4 and 1.0902560365437393e-3 at T = 9000, and CG totals 12,036 / 10,383 / 41,931, equal the recorded split cells.
   - Per-step consistency flags (`cg_its_equal`, `n_Minv_equal`, `solve_its_equal_runner`) are true in every logged step of all 16 cells.
2. **Multigrid changes errors only at the solve-tolerance level** (τ_CG 1e-3 on our side): −0.13 % / +1.1 % / −0.8 % / +0.24 % / −0.0001 % at strong 1000× / 2600× / weak 400× / hot bump / strong 50×. Split cells at 1e-10 tolerance change by ≤ 6e-9 relative. f moves by −11 % to +4 %, because inexact solves change the Newton path. No pathology.
3. **Errors agree with the grid-check verdict, on the right grid.**
   - Strong heater 128³: 50× 7.79e-6 (9000), 1000× 1.82e-4 (13000), 2600× 4.49e-4 (13000). These equal the verdict's 128³ rows. Bar 2.29e-8 gives R_t = 340 / 8.0e3 / 2.0e4, so none is reference-limited.
   - Weak heater 128³ linear upwind-5: 400× 4.90e-4 (4000) equals the verdict row. Bar 1.62e-7 gives R_t = 3.0e3.
   - Hot bump: 1000× 6.98e-4 at unit 2000 equals the verdict's 64³ row. Bar ≤ 6e-10. This is a **64³** error and is labelled so. It is not a 128³ number: the 128³ start fails at Δt ≥ 9.9e-6, and nothing here is quoted as 128³.
   - No strong-heater 64³ number is used anywhere.
4. **Split rungs equal the RAW table's split rung list:** 4.46e-6 / 5.75e-4 / 1.09e-3 at T = 9000, f 540 / 27 / 18. The RAW table's three raw ratios are reproduced to the printed digits.
5. **Multigrid iteration counts agree across three independent measurements.** τ = 1e-3 in 3–5 iterations means a contraction of about 0.1–0.25 per V-cycle. At that rate, 1e-10 needs about 10–17 iterations. Measured: split 4–12 (smaller shift γΔt/2), 3-D twin 15–20 at large |x|, self-check 8–9 at 1e-12 on a ramp-size step.
6. **Wall vs counts** (section 2b): 66–92 % attributed. Coherent.

## 4. What would strengthen the sentence (no ORCD call made, nothing launched)

- **A multigrid cell at 1500× and 450× on the strong heater 128³** (our scheme), so that every equal-error target has a matched multigrid pair. Cost about 0.05 GPU-h.
- **The predictor-preconditioner arm** (wired, not queued), to bound the remaining unpreconditioned CG work: up to 280 iterations per step at 2600×.
- **One tight-tolerance cell** (heat-solve tolerance 1e-8) at 1000× and 2600×, to state the tight-tolerance growth on our own operator rather than borrowing it from the split and the twin.
- No steps/ fetch is needed for anything in this report.
