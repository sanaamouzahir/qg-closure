# E17 — Taylor–Green with LINEAR reconstruction weights

Written 2026-10-08 ~18:50 EDT by the E17 coordinator. Part A = the approved table and orders as handed over (binding).
Part B = the concrete choices made to execute them. Where Part B interprets, it says so.

## Part A. Approved plan (binding)

### The single change: reconstruction weights
WENO5-Z's nonlinear weights are replaced by the fixed linear weights d = (1/10, 6/10, 3/10):
û = 0.1 p₀ + 0.6 p₁ + 0.3 p₂ (fifth-order upwind). Applied EVERYWHERE f is evaluated: residual G, FD chord products,
slope, predictor, RK3, split scheme and the reference. Everything else unchanged: HLLC flux, positivity limiters on
(activation counts recorded), viscous and heat terms. Verified at the start: f with linear weights differs from WENO-Z f;
the reconstruction step alone is exactly linear (additivity test ≤ 1e-14); the code path is identical for all methods.

### Our scheme (both arms)
- Arm "adopted": new scheme (implicit slope), option-B weights, FD slope; SBDF2 predictor at 1e-3; true G; chord frozen at
  u_n; κ′ preconditioner (5 factors, Jacobi-CG 1e-3 + one exact-L correction); GCRO(10) with the Krylov space kept
  (item 1), τ_in = 3e-3; E1 stop in the loop with the ruled floor fail-safe (floor over passes only; accept on the floor
  only if floor ≤ 1e-3‖G0‖, else fail and end the march); caps 10 passes / 100 inner iterations; pass cap = fail.
- Arm "current best": identical, but with the fixed 1e-6 stop (ruled rule) instead of E1.

### Approved run table
Case: Taylor–Green 128³ (Mach 0.35, κ = 0.05T³). Δx = 1/128, h_RK3 = 1.02e-4. Window t₀ = 1.2000250 → 1.240825
(400 h_RK3): the same start state and window as E12/E15.

| # | method (linear weights) | Δt | steps |
|---|---|---|---|
| 1 | adopted: 20-step probe | bisection on M from 5h upward (5, 10, 20, 40, …, extend while it passes) | 20 per try |
| 2 | adopted | 2h, 5h, 10h, 20h, 30h, 40h, 50h, 60h, 70h, plus M_obs if not in the list | as fits the window |
| 3 | current best (fixed 1e-6) | the same ladder as row 2 | same |
| 4 | RK3 at h_RK3 | 1.02e-4 | 400 |
| 5 | RK3 + split heat, tight conduction CG 1e-10 | 2h, 5h, 10h, 20h, plus its own max step (acoustic CFL 0.9, ~50h) | 200 / 80 / 40 / 20 / ~8 |
| 6 | reference: RK3 at h/4 and h/2 | 2.55e-5, 5.1e-5 | 1600, 800 |

User addition (2026-10-08, binding): rows 2 and 3 extended with 60h = 6.12e-3 and 70h = 7.14e-3, same end-time rule as
30h/40h. Split and RK3 rows unchanged.

### Compare and report
1. Cost at equal error and error at equal cost: log–log interpolation on the cost–error curves of rows 2, 3, 4, 5, in both
   MEASURED columns (instrumented f-calls; wall seconds with warm-up and device sync). Against RK3 (one point) it is
   equal-time; labelled so.
2. Linear weights vs WENO-Z side by side for each method and Δt: M_obs, stop-clause counts (E1 / floor / fail;
   1e-6 / floor / fail), passes, inner iterations, true ‖G‖/‖G0‖, error, cost. WENO-Z sources: E15 Taylor–Green part
   (adopted config; fetched or noted pending), E12 rows 186g–186m (current best, 1e-6), E15 tight-CG split runs on
   Taylor–Green. Direct test of whether WENO-Z switching causes the Taylor–Green stall; verdict stated plainly.
3. Order: RK3 global order (≈ 3 expected) and our scheme's error vs Δt (≈ 4 expected) across converged cells. Reference
   certified with the OBSERVED order.

### User additions of 2026-10-08 ~18:55 EDT (binding)
4. Limiter count: positivity-limiter activations per step for EVERY method and cell (our scheme both arms, every chord
   pass and the predictor; RK3; split; references). Both the NASA positivity (flux) limiter and the interpolation limiter,
   separately, per field if available. A number per cell (total and max per step). WENO-Z counters for the side-by-side
   if readable from E12/E15, else "not recorded".
5. Cross-reference difference at t₀ + 400 h_RK3 = 1.240825 between the linear-weight h/4 reference and the WENO-Z h/4
   reference (same start state, sha-checked): by field (scheme norm with the normalising max stated, and absolute RMS);
   by wavenumber band (3D FFT of the full periodic 128³ box, no window, no mask; spherical shells |k| ∈ [1,2), [2,4),
   [4,8), [8,16), [16,32), [32,64], plus the corner modes; energy of the difference and of each reference per shell);
   population every cell / every mode; a z mid-plane slice plot of the difference per field (imshow, interpolation
   gaussian, cmap seismic, symmetric limits, raw units, no annotations on the canvas).

## Part B. Concrete choices

### B1. Linear-weight reconstruction (the E11 Track S2b mechanism, reused exactly)
- UPWIND5 = subclass of JAX-Fluids' WENO5Base (its stencil slices, its polynomials p_k, its _dr = (1/10, 6/10, 3/10))
  whose reconstruct_xi returns Σ_k d_k p_k. Inserted in memory into jaxfluids.stencils.DICT_SPATIAL_RECONSTRUCTION (the
  dict read_conservatives validates against). The functions make_upwind5 / register_upwind5 are verbatim copies of E11
  code/trackS/e11s_gpu.py (sha recorded in PROVENANCE.md). No solver file is edited.
- The state class used by every context (e6_state.State) is replaced in memory by LinState: lane numerics with
  godunov.reconstruction_stencil = "UPWIND5"; the stable WENO tangent is never installed (it is WENO5Z-only; with fixed
  weights the stock JVP is exact; our scheme uses FD products anyway). Its check of f against the stored WENO-Z lane f
  ASSERTS that they differ (> 1e-8 relative) instead of asserting equality, and records the difference.
- Positivity limiters: the lane block is kept (flux limiter "NASA", interpolation limiter on), as in E12/E15.

### B2. One f for every method, counted
- f_lin = a copy of e2_wrapper.E2Residual.f (same stage sequence) that also returns JAX-Fluids' PositivityCounter:
  [interpolation-limited cell faces, flux-limiter count] (None → 0). This is E11 Track S2b's make_counted.
  JAX-Fluids sums the counters over the three directions and over the fields; per-field counts are NOT available from
  the solver (stated in the report).
- Our scheme: cx.ops._f (the only f entry point of StepR, the FD products, the predictor's history, the true G and the
  diagnostics) is replaced by a wrapper around the jitted f_lin that accumulates the counter on the device (no host
  sync inside the timers). Each call is tagged with its purpose (StepR.fcat category, "diag", outside a step) and its
  pass index (number of GCRO solves begun in the step). The predictor (exact-L SBDF2 from stored N) evaluates no f; its
  output's residual G0 is pass 0.
- RK3 (row 4), the split flow step (row 5), the references (row 6) and the RK3 start interval of every new-scheme march
  use RK3 builders that call the same f_lin inside one jit and return the per-stage counters.
- The uncounted ops.RC.f is disabled after setup (replaced by a function that raises): no method can use it silently.
- Smoke check: in every new-scheme step, counted f calls = n_f + n_f_diag of the step record.
- WENO-Z counters: E12 and E15 discarded the counter (their f returned only the right-hand side): "not recorded" for
  their runs. Supplement: SETUP evaluates the counted WENO-Z f at every stored E12 WENO-Z h/4 reference state (82
  states).
- The counted and uncounted compilations of the same f agree to ~1e-16 relative (measured in SETUP); every E17 method
  uses the counted one.

### B3. Window and end-time rule
- K = 400 h_RK3 window from the stored start (t₀ = 1.2000250, the E12/E15 state; sha checked by e6_state).
- End-time rule: each cell ends at T_M = ⌊400/M⌋ M h_RK3, the largest multiple of Δt ≤ 400 h_RK3:
  2h: 400h (200 intervals, 199 new-scheme steps); 5h: 400h (79); 10h: 400h (39); 20h: 400h (19); 30h: 390h (13 intervals,
  12 steps); 40h: 400h (9); 50h: 400h (7); 60h: 360h (5); 70h: 350h (4); M_obs: ⌊400/M_obs⌋ M_obs.
  Note: the hand-over note listed "360h" for 30h but also "12 steps" for 30h; 12 steps + the RK3 start interval =
  13 intervals = 390h, which is the largest multiple of 30h ≤ 400h. 390h is used. Interval 1 of every march is RK3 at
  h_RK3 (M substeps), as in E12/E15, so the new-scheme step count is ⌊400/M⌋ − 1.
- Every cell is compared with the reference at ITS OWN end time T_M (the reference has a checkpoint there), and RK3 at
  the same T_M (equal-time). Reference checkpoints: every 10 h_RK3, every multiple of M_obs, every T_M.
- Cost–error curves (rows 2, 3, 5): the error at T_M and the cost from t₀ to T_M scaled to 400 h_RK3 (× 400/(T_M/h)),
  i.e. cost per unit simulated time; declared (T_M differs from 400h by ≤ 12.5 %). The unscaled cost is listed too.
- Order of our scheme: local slopes log(e₂/e₁)/log(Δt₂/Δt₁) between neighbouring Δt at the latest reference checkpoint
  common to both marches.

### B4. Rows
- Row 1 (probe): E15 run_probe (E12 grid: 1–10; 15–50 by 5; 60–200 by 10; 250–1000 by 50), started at 5h, doubling
  while it passes, then bisection on the grid between the last pass and the first fail; 20 new-scheme steps after the RK3
  start interval; pass = no failed step and ≥ 18 of 20 accepted by a converged clause (E1 or 1e-6) — the E15 criterion.
  M_obs joins rows 2 and 3 if ⌊400/M_obs⌋ ≥ 2 (at least one new-scheme step in the window).
- Row 2 (adopted): E15 march15 with the flow settings of E15 Part D (6c, GCRO(10) item 1, τ_in 3e-3, chord at u_n = E12
  arm a, E1 stop with the ruled fail-safe, caps 10/100). Diagnostic true-G time subtracted from the wall (E15 rule).
- Row 3 (current best): E12 march_new arm a (the same StepR, 6c, item 1, τ_in 3e-3, chord at u_n) with E12's ruled S0
  rule (1e-6; floor over passes ≤ 1e-3‖G0‖ accepts at 10·floor, else fail; pass cap fails). Diagnostic time also
  subtracted (same rule as row 2; E12's own walls included it).
- Row 4: RK3 at h_RK3, 400 steps, instrumented f count (traced per call, verified at run time), wall per interval end of
  every cell's intervals, errors and observed order at every reference checkpoint.
- Row 5: Strang split (conduction dt/2 SDIRK2 on the energy row, frozen κ, Jacobi-CG τ_CG = 1e-10; RK3 on f − f_heat;
  conduction dt/2) at 2h, 5h, 10h, 20h (one substep per interval while Δt ≤ its CFL-0.9 max; subdivided and flagged
  otherwise) and at its own max step (CFL 0.9 recomputed each step, last step shortened to land on 400h). E15 run_split /
  run_splitfree logic with the counted flow step.
- Row 6: RK3 at h/4 (1600 steps) and h/2 (800 steps) from the stored start, saved at every checkpoint; d₁ = ‖u_{h/2} −
  u_{h/4}‖, d₂ = ‖u_h − u_{h/2}‖, observed p = log₂(d₂/d₁), e_ref = d₁/(2^p − 1) if p > 0.3 else d₁; reference-limited
  (RL) when e_ref > 0.1 × the cell's error.
- Errors: scheme norm (per field RMS over every cell of x / max|u_ref,field|, then RMS over the 5 fields; no mask)
  against the linear-weight h/4 reference. The WENO-Z cells of E12/E15 are measured against their own WENO-Z h/4
  reference (each discretisation against its own converged solution).

### B5. Cross-reference difference (part of the final CPU job; no marching)
- Files: E17 h4 at c = 400 (linear) and E12 /orcd/pool/005/sanaamz/E12/ref/TGVr_128/h4_000400.npy (WENO-Z). Same start
  state: E12 REF4 row t₀ and h_RK3 equal E17's; sha256 of both files recorded and the E12 file's sha compared with E15's
  REFCHK manifest when that entry exists.
- By field: absolute RMS of d = u_lin − u_WZ over all 128³ cells; scheme-norm per field = RMS(d)/max|u_WZ,field|
  (normalising max printed; max|u_lin,field| printed too).
- Spectrum: numpy FFT over the full periodic box, no window, no mask. Integer wavenumber index k (mode numbers), |k| =
  √(kx² + ky² + kz²). Shells [1,2), [2,4), [4,8), [8,16), [16,32), [32,64], corner modes (|k| > 64, up to 64√3), and
  the k = 0 mode separately. Energy per shell = Σ_shell |q̂_k|² / N⁶ (Parseval: shells + k = 0 sum to the mean of q²),
  for d, u_lin and u_WZ, per field.
- Plot: report/plots/xref_diff_slice_zmid.png, z index N/2 = 64, five panels in field order ρ, m_x, m_y, m_z, E, each with its
  own symmetric colour limits ±max|d| and a colour bar in raw units; nothing else on the canvas.

### B6. Jobs and safety
- Smoke first (job e17_smoke, Taylor–Green 64³ with linear weights, K = 20 h_RK3: SETUP, references, a 2-step probe,
  both arms at 5h and 10h, RK3, split at 5h and own max; then tables and plots on the smoke set). Writes
  results/SMOKE_PASS or SMOKE_FAIL. The chain runs only after SMOKE_PASS (afterok + marker).
- One chain (L40S, 6 h, guard 5 h, one successor at a time, generation cap 12, resumable, fresh process per entry, atomic
  lock, nice 300). No scancel anywhere (checked by code/test_chain_rules.sh). The chain that finds the case done submits
  the final CPU job (atomic marker) that builds report/E17_tables.md and report/plots on ORCD.
- float64 asserted (x64 on; stored references float64). No positivity clipping. E8/E10/E11/E12/E15 code imported or
  copied read-only; their in-memory output paths are redirected; nothing is written into their folders or pools.
