# conduction_sweep: 3-D KH / TGV with κ₀ × F — decisions, deviations, checks, review

1 Nov 2026. Spec: `experiments/S5_3d/spec/CONDUCTION_SWEEP_3D_spec.md` v1 (binding). Branch cond3d-sweep-20261101 off
e358c11c (cost3d-like-1d). Code: `code/cond3d.py` (job), `code/cond3d_report.py` (tables, checks, figures),
`code/test_cond3d.py`, `code/cond3d_stages.sh`, `cond3d.slurm` (ONE GPU job, prepared, not submitted),
`code/cond3d_stamp.py` (sha gates).

## 1. What is reused (never re-implemented)
- Case builder: `ml3d/g7/families.case_json` (the P3 base case JSON of the KH / TGV family, initial condition of the base
  parameters, conductivity law κ₀ T³ with κ₀ × F) + `experiments/S5_3d/code/ctx16.make_ctx` (JAX-Fluids residual, linear
  upwind-5, positivity limiters, exact heat Jacobian, h_RK3 = 0.9 × 2.51 / |λ_max(J(u))| by 40 power iterations) +
  `ctx16.context_at` (the context rebuilt at the spun-up state). The power iteration is the same rule written as a
  function (`cond3d.power_lambda`; ctx16 has it inline).
- Cost machinery of cost3d-like-1d (e358c11c), imported, unchanged: `c3d.make_scheme` (rhem3 rules g7, warm start off),
  `c3d.load_net`, `c3d.price_extras`, `c3d.newton_instrumented` (full-Jacobian Newton–Krylov with the added vector
  charges), `c3d.hidden_of / restore_hidden`, `c3d.cost_at_ladder` (the 1-D cost_at rule), `c3d.ck / unck`;
  `integrators/tools/prices3d.build_price_table`, `cost3d.cost_fields` (convention nofeat_nobk_arith_v1),
  `ledger3d`; `integrators/scheme/march3.march` (start 'ramp1d'); `integrators/baseline/rk3`.

## 2. h_RK3 and Δt / h_RK3 from the real builders (task item 2) — the spec's multiples are off; ladder re-derived
Laptop CPU, the real 64³ builder, at t = 0 (the job measures everything again at t0 = 0.3; a t = 0.3 state needs the
spin-up, which is the job's work):

| case | F | κ₀ | Péclet | h_RK3(0) | ρ(L)(0) | max(|v|+c) | spec Δt ladder | Δt/h_RK3(0) on the spec ladder | acoustic CFL of the spec ladder |
|---|---|---|---|---|---|---|---|---|---|
| KH | 1 | 3e-3 | 0.0352 | 4.69e-5 | 4.80e4 | 2.50 | 1.8e-3 / 2.9e-3 / 4.3e-3 / 5.8e-3 | 38 / 62 / 92 / 124 | 0.29 / 0.46 / 0.69 / 0.93 |
| KH | 4 | 1.2e-2 | 0.0088 | 1.18e-5 | 1.92e5 | 2.50 | same | 153 / 246 / 365 / 493 | same |
| KH | 16 | 4.8e-2 | 0.0022 | 2.94e-6 | 7.67e5 | 2.50 | same | 612 / 985 / 1461 / 1971 | same |
| TGV | 1 | 5e-2 | 0.198 | 1.61e-4 | 1.40e4 | 1.42 | 2.75e-3 / 4.4e-3 / 6.6e-3 / 8.8e-3 | 17 / 27 / 41 / 55 | 0.25 / 0.40 / 0.60 / 0.80 |
| TGV | 4 | 0.2 | 0.0495 | 4.04e-5 | 5.58e4 | 1.42 | same | 68 / 109 / 163 / 218 | same |
| TGV | 16 | 0.8 | 0.0124 | 1.01e-5 | 2.23e5 | 1.42 | same | 272 / 435 / 652 / 870 | same |

Independent anchor at t = 0.3, F = 1: the stored P3 states of the SAME two runs at t = 0.3 have h_RK3 = 1.127e-4 (KH,
context KHm_64) and 2.731e-4 (TGV, TGVm_64) (E31 runner E30DEF).

Findings.
1. Conduction sets h_RK3 in every cell, already at F = 1: |λ_max(J)| = ρ(L) to < 1 %, and h_RK3 scales exactly as 1/F
   (KH 4.69e-5 / 1.18e-5 / 2.94e-6; TGV 1.61e-4 / 4.04e-5 / 1.01e-5).
2. The spec's expected multiples are off. The spec took h_RK3 from the late test snapshots (KH t = 1.6: 3.83e-4; TGV
   t = 1.2: 4.08e-4), where the hot band has mixed. At t0 = 0.3 (the stored states) h_RK3 is 3.4× (KH) and 1.5× (TGV)
   smaller, and at t = 0 smaller still (8.2× / 2.5×). If h_RK3(t0) matches the stored states, the ladder at F = 1 is
   already Δt/h_RK3 ≈ 14–44 (KH) and ≈ 10–32 (TGV), not 4.7–15 / 6.7–22 (off by 3.4× / 1.5×; at t = 0 by 8.2× / 2.5×),
   and F = 4 / 16 reach M ≈ 55–700 (KH) and ≈ 40–520 (TGV). The spec's win threshold (M ≳ 60 KH, ≳ 130 TGV) is then
   reached from F = 4 on, not only at F = 16. The job measures h_RK3(t0) and reports the true multiples.
3. The spec's KH top rung (5.8e-3) is at acoustic CFL 0.93 (max(|v| + c) = 2.5 at 64³: c = 2 in the hot band plus |u| =
   0.5), above the spec's intended 0.25–0.8. The TGV ladder sits exactly at CFL 0.25 / 0.40 / 0.60 / 0.80 (max(|v| + c)
   = 1.42).
Adjustment (supervisor's coder brief: multiples off by > 1.5× → ladder to the spec's acoustic-CFL 0.25–0.8 intent).
The ladder stays ABSOLUTE and is fixed here, before the job (pre-registered; first draft computed it in the job from
u(t0) — withdrawn after review finding 1):
- TGV: the spec's ladder unchanged, 2.75e-3 / 4.4e-3 / 6.6e-3 / 8.8e-3 (CFL 0.25 / 0.40 / 0.60 / 0.80).
- KH: 1.5625e-3 / 2.5e-3 / 3.75e-3 / 5.0e-3 = CFL 0.25 / 0.4 / 0.6 / 0.8 at the measured max(|v| + c) = 2.50
  (spec 1.8e-3 / 2.9e-3 / 4.3e-3 / 5.8e-3 = CFL 0.29–0.93).
Each rung lands on the window end (Nt = round(T / Δt)); the spec's Δt, its CFL at u(t0) and its Δt/h_RK3 are printed
beside every rung (CELLS_3D.md). Δt/h_RK3 is reported per (case, F, Δt) from the actual h_RK3(t0) of each F. FOR THE
SUPERVISOR: the KH ladder deviates from the spec's numbers; to run the spec's numbers instead, set LADDER["KH"] in
cond3d.py to the spec values (one line) and restamp.

## 3. Decisions where the spec is silent
1. Window: [t0, t0 + T], T = 0.1 for KH (≈ 0.1 τ; top rung 20 steps) and 0.2 for TGV (≈ 0.44 τ; top rung 23 steps),
   so every rung has ≥ 20 steps and the start ramp (3 Δt) is ≤ 15 % of a run. Same window for every F and method.
2. Spin-up: RK3 from the base initial condition at t = 0 to t0 = 0.3, step = 0.9 × the h_RK3 rule re-estimated every 2000
   steps (power iteration at the current state; ≈ 1 % extra work), capped at acoustic CFL 0.8; finiteness + positive
   density and pressure checked every 50 steps (L018); a failing chunk is redone from its start at half the step (≤ 2
   times); on final failure the last clean and the first bad state are written and the cell stops. The spun-up state
   is stored (sha256 in the record) and every later stage rebuilds the same context from it.
3. Reference: RK3 at h_RK3(t0) / 4 over the window; its own error stated as |u(h/4) − u(h/2)| (≈ 7 × the h/4 error for a
   third-order method: an upper estimate). h/8 (c3d's check) would double the most expensive part of the job (KH F = 16).
   Any Δt whose error is within 10 × the reference's own error is flagged 'reference-limited' and never counts as a win.
4. Costs are the WHOLE window as paid (start ramp included); the same without the start ramp is a column beside it. The
   verdict uses the paid cost.
5. Wall: Picard / NN2 = the second of two identical runs on one scheme instance (rhem3 compiles per instance; the first
   run carries compile); counts of the two runs must be equal and the end states equal to 1e-12 (checked, flagged).
   Newton: one timed run after a warm-up of the ramp + one Newton step. RK3: one timed march after the jitted step's cold
   call.
6. Newton march: every step's root of the same three-step map by `c3d.newton_instrumented` (tol 1e-12 (1 + |u|), ≤ 12
   iterations, GMRES rtol 1e-8, ≤ 400 vectors) from the rational predictor (charged as 'pred'); not converged → one retry
   from u_n (paid); still not → the run is 'never completed' at that step (n/a, never a win). Same ramp start as Picard.
7. RKL2 estimate (spec section 2, NOT run): per Δt one RK3 step of the flow part (3 f; valid while acoustic CFL ≤ the RK3
   limit, true on this ladder) + s stages, s = the smallest s with (s² + s − 2)/4 ≥ Δt / Δt_FE, Δt_FE = 2 / ρ(L) (ρ(L)
   by power iteration on the exact heat Jacobian at u(t0)); a stage priced as one heat-Jacobian application (L_apply /
   f of this cell's table). Labelled "estimate" on every table and figure.
8. Rule check: R_rule = P / (1.5 M), P = f-eq per formula step (no start), next to the measured f-eq ratio against RK3 at
   2 h_RK3 over the window (when that rung is stable).
9. NN2 distribution marks: as the spec (KH F = 4, 16 and TGV F = 16 OUT). Computed Péclet: KH 0.0352 / 0.0088 / 0.0022,
   TGV 0.198 / 0.0495 / 0.0124. TGV F = 4 is 1 % below the family's lower bound 0.05: kept "in" per the spec, the table
   says so.
10. Prices: one table per cell (case, F) on the job's GPU model at u(t0) (prices3d protocol + c3d.price_extras keys: dL_apply,
   the g7 feature build, the net forward, axpy at n/2, n/4, n/8 for the arithmetic net price).

## 4. Tests
test_cond3d.py: (1) cells, Péclet round-trip, NN2 marks; (2) ladder; (3) RKL2 stages; (4) relabel; (5) L018 guard; (6) L025 stamps; (7) end to end on the real KH 8³ context (κ₀ × 4): base, Picard, NN2, Newton, report; (8) NaN-safe report. Output: section 6.

## 5. Job, estimate
`cond3d.slurm` + `code/cond3d_stages.sh`: ONE GPU job (mit_preemptable, 1 × L40S, `--exclude=node3006`, 8 cores, 64 GB,
24 h limit, `--requeue`, self-requeue 15 min before the limit; every stage resumes from complete-stamped records).
Stages: base per cell (F = 1, 4, then 16) → plain Picard → Picard + NN2 → Newton (F = 1, 4) → report. 22 python processes
(one context each). Trim switches for the launcher (only if the supervisor trims): `COND3D_SKIP_NEWTON=1`,
`COND3D_SKIP_CELLS="TGV:16"`.

Estimate (RK3 step at 64³ ≈ 25 ms on the L40S, from the high-q job: 30 f in 0.25 s; h_RK3(t0) assumed = the stored
t = 0.3 states / F: KH 1.13e-4 / F, TGV 2.73e-4 / F):
- spin-up to t0: ≈ 131 k RK3 steps (KH F = 16 alone ≈ 74 k) → ≈ 55 min;
- references h/4 + h/2 check: ≈ 204 k steps (TGV window 0.2) → ≈ 85 min;
- RK3 ladder 1–2.5 h over the window: ≈ 115 k steps → ≈ 48 min;
- prices: 6 tables × ≈ 5 min → 30 min; context builds: 22 × ≈ 1.5 min → 30 min;
- plain Picard and Picard + NN2, two runs each (cold + timed): ≈ 3 800 formula steps × 1.5–2.5 s → 1.6–2.6 h;
- Newton (F = 1, 4; two smallest Δt): ≈ 450 steps × ≈ 10 s (high-q job: 8–31 s per step at larger Δt) → ≈ 1.25 h.
Total ≈ 7 L40S-h (range 5–9 h; the uncertain parts are Newton at F = 4 and the h_RK3(t0) values). Memory: GPU < 10 GB
(Newton's 400 Krylov vectors × 10.5 MB ≈ 4.2 GB is the peak); host 64 GB requested. If the job passes 8 h, the spec's trim
applies: Newton is the last stage (drop it first), then TGV F = 16.

## 6. Test output
Laptop CPU, u1venv (jax 0.11.2), real modules, 1 Nov:
```
(1) cells ['KH:1', 'KH:4', 'KH:16', 'TGV:1', 'TGV:4', 'TGV:16']; Peclet KH:1 0.03516, KH:4 0.008789, KH:16 0.002197, TGV:1 0.1981, TGV:4 0.04951, TGV:16 0.01238 round-trip through families.params_of; marks {'KH:1': 'in', 'KH:4': 'OUT', 'KH:16': 'OUT', 'TGV:1': 'in', 'TGV:4': 'in per spec; Pe 0.04951 is 1.0 % outside the range 0.05-1', 'TGV:16': 'OUT'}
(2) ladder: absolute {'KH': (0.0015625, 0.0025, 0.00375, 0.005), 'TGV': (0.00275, 0.0044, 0.0066, 0.0088)}, acoustic CFL 0.25-0.8 at the builder's max(|v| + c), >= 20 steps per rung, every rung lands on t0 + T (T {'KH': 0.1, 'TGV': 0.2})
(3) RKL2 stages: (s^2 + s - 2) / 4 >= dt / dt_FE with s minimal; NaN inputs -> n/a
(4) relabel: kappa -> feat, stop / guard norms -> bk, GMRES Krylov norms kept; totals unchanged
(5) L018 guard: NaN at step 73 caught at the step-100 guard, last clean state = step 50; a clean march passes
(6) L025: complete only by the explicit stamp; NaN round-trips through json as 'nan'
(7) end to end, REAL KH 8^3 kappa0 x 4: h_RK3(0) 0.000758, h_RK3(t0) 0.00113 (rebuilt diff 0.0e+00), 2 spin chunks; RK3 1 x h stable True, 2.5 x h stable True; 6 rows priced (rc 1), counted = timed on every Picard / NN2 run, net forward arithmetic-priced, feature build excluded; ratios wall picard 38.1, nn2 38.9, newton 85.1, picard 41.3, nn2 38.6, newton 64.7
(8) NaN safety: a never-completed run -> ratio n/a, no win, counted as 'without a ratio'
ALL PASS
deleted test artefacts: C:\Users\mouza\AppData\Local\Temp\claude\cond3d_test_hz_l_y9u (stamp, run, models)
```

## 7. Review
One fresh-context Opus reviewer (read-only), given the spec and the diff only, 1 Nov. Verdict: wiring and cost
accounting sound (ICs = base JSON with only κ₀ changed; g7 rules, warm start off, NaN guard; full-sha net check; Newton
only F = 1, 4 at the two smallest Δt; relabel, arithmetic net price, restore_hidden between the two Picard runs, Newton
retry all correct); not ready before 6 major + 12 minor fixes. All fixed:
1. (major) ladder computed in the job from u(t0) = not pre-registered → absolute ladder fixed in code (section 2); the KH
   deviation from the spec's numbers is flagged for the supervisor.
2. (major) TGV top rung had 11 steps at T = 0.1 → per-case window, TGV T = 0.2 (≥ 20 steps per rung everywhere; test 2).
3. (major) reference's own error in no table → CELLS_3D.md column (scheme and raw), dashed line on the error figure, caption.
4. (major) the win rule used the plain wall, which includes NN2's feature build → wall minus the priced feature-build time
   drives the rule; plain wall and its ratio beside it.
5. (major) ungated imports → 4 package __init__ files + the main-tree E6 / E17 / X3 files ctx16 and jaxfluids_heat
   import (`chk $MAIN/experiments/...`, laptop bytes); deeper transitive E2 / E3 / KB imports stay ungated (as every S5 job).
6. (major) march's rung list from the spec ladder vs the prep record → from LADDER, checked against the record (the test
   caught the same IndexError).
7. stamped (41 gates + net), placeholders filled. 8. `unset COND3D_TEST_NET COND3D_N C3D_TOY` in the slurm (L026).
9. NN2 column in RK3_STABILITY, per-cell OUT marks in every caption line and field-plot title. 10. the guard's jitted
check compiled before the timed RK3 marches. 11. no-start ratios per formula step vs RK3 per Δt; R measured on the no-start
cost; both n/a for runs that did not complete. 12. RK3 stable at 2.5 h → 'ladder-capped', never a win. 13. a superseded
.failed.json is ignored (and renamed when the rung completes). 14. trimmed cells reported as INFO, not STOP. 15. a run that
does not complete dumps last clean / first bad states (L018). 16. the counted-vs-timed flag fires only on real differences.
17. docstring matched to the code. 18. the manifest's weights_sha256 compared with the pinned sha in the slurm.

## 8. Deploy and dry run
- 8fbb5afd deployed to /home/sanaamz/s5_trees/8fbb5afd (266 files, sha-checked both sides). Its dry run STOPPED at the new
  main-tree gate: ORCD's experiments/E17_tgv_linear_weights/code/e17_gpu.py (sha 66257361…) differs from the laptop main
  tree's (c6b4d359…). The ORCD file is newer (record-only additions of 8–9 Oct: poly_tests gate, E17 job order);
  register_upwind5, the only function the job uses, is unchanged. The gate now pins the ORCD bytes (cond3d_stamp.ORCD_SHA).
  Tree 8fbb5afd is superseded (left in place: no deletes on ORCD).

## 9. Job 27576175: Picard / NN2 dtype failure, fix and resume (1 Nov)
- Symptom: every plain-Picard and Picard + NN2 rung of all 6 cells failed at the ramp start's first jvp (e6_core.py:207,
  primal float32 vs tangent float64). Base stages (spin-up, prices, reference, RK3 ladder) all complete. Cancelled at 16:40
  during TGV:16 NN2; Newton never ran.
- Root cause: cond3d.cell_context converted the stored u(t0) with `jnp.asarray` before build_ctx0 switched x64 on. Each job
  stage is its own process, so in `march` that array was float32. The base processes ran prep (x64 on) first, so their
  records used the float64 u(t0): log shows restarts 0, all 6 preps in their own base process, no SKIP.
- Why the tests missed it: one process, x64 enabled at the test's `__main__` before anything else.
- Fix: jax64() before the first array (cell_context, load_ref, build_ctx0); need64() refuses any non-float64 state at the
  boundary (stored and device u(t0), rebuilt context u0, u_ref). base() skips the context build when prices / ref / rk3
  are all stamped. New test (9): march()'s path (Picard and NN2 with the toy net) in a fresh interpreter, JAX_ENABLE_X64
  unset; pre-fix it failed with "u0 is float32".
- Resume: same run dir (cond3d.slurm default OUT = $MAIN/experiments/S5_3d/conduction_sweep/run_20261101). Re-runs: picard
  and nn2, 6 cells x 4 rungs (only r<i>.failed.json there, no complete stamp); newton KH:1, TGV:1, KH:4, TGV:4 x 2 rungs;
  report. Skipped: prep, prices, ref, rk3 of all 6 cells (complete stamps). Incident log entry: docs/INCIDENT_LOG.md.
- Tests after the fix (laptop CPU, u1venv, real modules): (1)-(9) ALL PASS; (9) "FRESH OK picard float64 float64; FRESH OK
  nn2 float64 float64". Reviewer (fresh-context Opus, read-only): code fix correct and complete; the two process findings
  (stale cond3d.py sha pin, no green run yet) closed by the restamp (41 gates ok) and this run; NN2 fresh-process variant
  added on its advice. Artefacts deleted (cond3d_test_eiuqcuyz).
