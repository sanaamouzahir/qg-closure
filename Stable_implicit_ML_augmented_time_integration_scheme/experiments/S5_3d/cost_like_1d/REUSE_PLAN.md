# REUSE PLAN: 3-D cost from EXISTING records (Sanaa redirect, 30 Oct)

**Status:** inventory and plan only. Nothing was submitted or deployed, and nothing was regenerated. `c3d.slurm` is withdrawn.

**What I read:**
- the laptop copies fetched on 27 Oct, under `experiments/S5_3d/` in the main tree;
- two bounded, read-only listings on ORCD through the `orcdw` socket.

## 1. What exists

**Every record listed below holds the full per-component ledger and a measured wall.**

| campaign (laptop path under experiments/S5_3d/; ORCD same path under $MAIN) | rules | cases × Δt (M = dt/h_RK3 only as the file name; tables give absolute dt) | methods | per-component counts | wall | writer |
|---|---|---|---|---|---|---|
| `nn12_job/run_20261026/json/cells/<arm>/` (29 cells per arm) | **g7** | H1 ×7, KHr ×8, Q1a ×6, TGVL ×8 | `base` = plain Picard g7; nn1; nn2; nn2newton; nn2offline; nn1nn2 (the OLD ml3d/nn12 nets, 1152 MAC/pt); rk3 (×3–4); ark3 (×2–4) | `ledger`, `ledger_by_comp`, `counters`, `steps_log` (per step); also `Cmeas`, `T_model_s`, `C_features_excluded` | `wall_s` (median), `walls_s`, `wall_cold_s`, `compile_s` | nnj.py:496-500 (row), 670 (costs); s5_run.py:337 / 371 / 489-492 |
| `full_campaign_four_test_cases/run_20261025` (64³) and `run_128_20261026` (128³) | 1d | H1, KHr, Q1a, TGVL × 4 rungs (+128³ twins) | production three-step; best ML arm (learned estimate); rk3; ark3 | `ledger`, `ledger_by_comp`, `counters` | `wall_s`, `walls_s`, `compile_s` | s5_run.py:337, 489-492 via cam/full.py |
| `cost_at_matched_accuracy/run_20261025` + 3 conduction sub-campaigns | 1d | **all six** 64³ cases × 4 rungs; HOT/H1/Q1a long and small-step ladders; 128³ conduction | production; best ML arm; rk3 (×5); ark3; exact-start; converged-solves | same | same | cam.py:122 + s5_run.py |
| `warm_start_and_learned_estimate`, `learned_predictor` (25 Oct) | 1d | six cases × 2 rungs | production; warm-started solves (± learned estimate); rational / quintic / learned predictor | same (+ `warm_resid_*`, `feat[...]`, `nn[...]`) | same | wle.py / lp.py → s5_run.py |
| ORCD `/orcd/pool/005/sanaamz/S5_3d/g7port/v4/records/n2_v3_3d_base/{train,val}` (Job 1: 72 + 24 runs) | **g7** | 32 family points (KH, TGV, SLABp, HOT) × r0..r2 | plain Picard g7 | per STEP: `steps.json.gz` rec `ledger` ('comp\|key') and `wall_s`; `meta.json` has `counters` | `meta.wall` (whole run), `meta.wall_targets` (the target solves, apart) | rhem3.py:825-826 / 843-844 / 906-907 (per step); data.py:1269 (steps), 1292 (meta) |
| ORCD `…/records/n2_v3_3d_picard_loop1` (Job 2P: train 72, val 22 of 24) | **g7** | the same family points | Picard + NN2 with the **pinned Picard net 58901b3c** in the loop (`meta.loop_net`) | same | same | same |
| ORCD `…/records/n2_v3_3d_newton_loop1` (Job 2N: train 72, val 16 of 24; still running) | **g7** | the same family points | Picard + NN2 with the **pinned Newton net 45d409bf** in the loop | same | same | same |
| family records `r_*.npz` scalars + `meta.nk` / `stats.nk_its` | — | drawn records (18 per run) | the full-Jacobian Newton–Krylov u* solve, from the predictor (tol 1e-12, maxit 12, gmres_max 400) | NK iterations and GMRES iterations per Newton step only; no ledger | none per record (only the run total `wall_targets`) | data.py ustar_of / newton_target (962-1033) |

**Caveat on the family-record walls.** They ran with the data recorder on:
- κ(u) is evaluated on every pass row; it appears as `main|kappa`;
- the rows are copied to the host.

So the residual of measured wall minus T_model is biased upward. The recorder's κ charges are booked as excluded (feature build / recorder) and listed as their own column.

## 2. Prices that exist

All prices below were measured on an NVIDIA L40S, the GPU of every run above. Each table holds one price per key and keeps the raw timings.

| table | cases | keys |
|---|---|---|
| ORCD `$MAIN/experiments/S5_3d/prices/step_profile_20261022/<case>/N64/csv/prices3d_<case>_N64_gpu_NVIDIA_L40S.csv` | all six 64³ test cases (+128³ twins; scaling tables at N = 32 / 64 / 128 for some cases) | f, jv, hv, L_apply, L_form[3d], admissible, axpy / scale / norm / dot / vop[n], rfft3, kappa, speed, solve_r/c (overhead), gmres_it_r/c (per iteration), solve_setup_r/c |
| `nn12_job/run_20261026/prices/<case>/…` (laptop copy) + `json/prices/net_prices_<case>.json` | H1, KHr, Q1a, TGVL | the same, plus `feat[est_features]`, `feat[pass_channels]`, `feat[pred_channels3]`, `feat[nn1_channels]`, `feat[nn2_channels]`, `nn[nn1]`, `nn[nn2_*]` (timed) and their arithmetic prices (`b_axpy` slope) |

**Missing prices** — needed for runs that do exist:
- (a) the g7-port keys: `nn[n2_v3_3d_picard]`, `nn[n2_v3_3d_newton]`, `feat[pass_channels_g7]`, `dL_apply` (Newton only);
- (b) any table for the 32 family points. Their records are 64³ but at different states and physics. The fallback is the same-family test-case table (KH → KHr_64, TGV → TGVL_64, SLABp → SLABprm_64, HOT → HOT_64), flagged as approximate.

## 3. Coverage per (case, Δt, method)

| case set | plain Picard g7 | Picard + NN2, pinned Picard net | Picard + NN2, pinned Newton net | full-Jacobian Newton (whole run) | RK3 | ARK3 |
|---|---|---|---|---|---|---|
| H1, KHr, Q1a, TGVL × the nn12 ladders | AVAILABLE (nn12 `base`) | MISSING (only the OLD nn12 nets: available) | MISSING (old `nn2newton`: available) | MISSING (never a method) | AVAILABLE | AVAILABLE |
| HOT_64, SLABprm_64 | MISSING under g7 (only 1d-rule production in cam / wle / lp) | MISSING | MISSING | MISSING | AVAILABLE (cam) | AVAILABLE (cam) |
| 32 family points × r0..r2 | AVAILABLE (Job 1 base; recorder-on wall) | AVAILABLE (2P: train all, val 22 / 24) | PARTIAL (2N: val 16 / 24; train 72 done; still running) | PARTIAL (NK iteration / GMRES counts per drawn record; no ledger, no wall) | MISSING | MISSING (not to run on ORCD) |
| six cases, 1d rules (production, ML arms, warm start, predictors) | AVAILABLE (older rule set) | — | — | — | AVAILABLE | AVAILABLE |

**Gaps.** Listed only; none will be filled without a ruling. Estimates are from the recorded walls of the same cells.
1. **Pinned g7 nets on the six test cases.** Two arms × about 8 rungs × 6 cases. The nn12 arms took about 850 s each for all four cases, so this gap is ≈ 1 GPU-h. It needs the HOT and SLAB base runs too, ≈ 0.3 h.
2. **Full-Jacobian Newton as a per-step method.** Count + wall per iteration, as in the 1-D study. This is `c3d.py measure` restricted to the Newton part on recorded step histories. It cannot be built from records, because the step histories are not stored (data.py ruling e). Cost ≈ 5 min per measured step.
3. **RK3 on the family points.** RK3 is cheap: minutes per cell, ≈ 1 GPU-h for the 24 val cells.
4. **2N val runs.** These complete with Job 2N itself (8 of 24 remaining); nothing to do.

## 4. The one short price-only job (minutes, no marches)

- **Keys:** append the missing keys to a COPY of each test-case table:
  - `nn[n2_v3_3d_picard]`, `nn[n2_v3_3d_newton]` (timed; the arithmetic price comes from the slope of axpy at n, n/2, n/4, n/8);
  - `feat[pass_channels_g7]`, `dL_apply`.
- **Family tables:** measure one table per val family point (8) at its u0, optionally the 24 train points too. This is the prices3d protocol: 1 warm call + 3 × 11 synchronised calls; solves fitted as a + b·k.
- **Code:** already written. It is `c3d.py prices --cell … --nets …` (`price_extras` + `prices3d.build_price_table` / `append_rows`), which does not march.
- **Estimate:** ≈ 2–4 min per table, so ≈ 30–60 min for 14 tables on one L40S.

## 5. Minimal code change: `c3d.py recost --from-records`

Everything else is reused: `cost3d.cost_fields` (the 1-D convention), `cost3d.find_table` / `load_prices`, `cost3d.counts_of`, and the c3d_report writer.

1. **Readers.**
   - (a) S5 / nn12 / cam / wle / lp cell json: `counts_of(row)` gives the per-component counts; the wall is `wall_s` (median of the timed repeats), with `compile_s` kept apart.
   - (b) g7port runs: `meta.json` + `steps.json.gz` give the per-step `ledger`, summed per run and kept per step. The recorder's `kappa` is booked as excluded. The wall is `meta.wall` (march) and `meta.wall_targets` (excluded).
2. **Price lookup.** Order: the run's own `price_table` field (nn12) → `step_profile_20261022` → the price-only job's tables. The GPU model must match. Family points use their own table, or the flagged same-family fallback.
3. **Output per run.**
   - Per component: n_i, p_i, n_i·p_i, and its share of T_model.
   - T_model = Σ n_i·p_i, both kept-only and with excluded parts.
   - Recorded wall, residual = wall − T_model, and ratio = T_model / wall.
   - Per (case, Δt, method / arm), never pooled.
   - Tables: `COST_BREAKDOWN_3D.md` and a csv.
   - One check (L003): the recomputed Cmeas equals the records' own `Cmeas` / `T_model_s` where they exist (nn12), key by key.
4. **Size.** About 150 lines, CPU only. It can run on the laptop for the fetched campaigns. For the ORCD records, either a small CPU job on mit_normal, or a fetch of `meta.json` + `steps.json.gz` only (≈ tens of MB; to be confirmed).
