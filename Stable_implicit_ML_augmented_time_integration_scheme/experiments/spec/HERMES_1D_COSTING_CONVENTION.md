# Plain-Picard 1-D rerun: the costing convention of the final 3-D runs, triple-checked

Written 3 Nov 2026, read-only. Nothing was run or edited. This is the costing input to
`HERMES_1D_RERUN_spec_DRAFT.md`.

## The three sources

- **Source 1, the 3-D code used for the final runs.** These are the NN2 high-q full runs with the halves fallback compared with ARK3 (job 27728303), and the new finite-difference J·f / relative-piece-stop job. The code is in the worktree
  `…/scratchpad/wt_hfa2/Stable_implicit_ML_augmented_time_integration_scheme/`:
  `experiments/S5_3d/halves_fullT_vs_ark3/code/hfa_report.py`, `hfa.py`,
  `experiments/S5_3d/halves_fd_relstop/code/hfr_report.py`,
  `experiments/S5_3d/fullT_group_meeting_plots_3d/code/ft3d.py` (the reports price through its `cost_of`, `reclass` and `nn_specs`),
  `integrators/tools/cost3d.py`, `integrators/tools/ledger3d.py`, `integrators/scheme/rhem3.py`.
- **Source 2, the written rulings.** These are the memory notes (named below) plus
  `experiments/S5_3d/spec/HALVES_FULLT_VS_ARK3_spec.md` v1.4, `HALVES_FD_RELSTOP_spec.md`, `COST_3D_like_1D_spec.md`,
  `experiments/S5_3d/halves_fullT_vs_ark3/run_hfa/RESULTS_NOTE_hfa_20261103.md` and `docs/INCIDENT_LOG.md` (qg-closure root).
- **Source 3, the 1-D code a rerun would use.** It is in `HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/`:
  `benchmark/ledger.py`, `benchmark/group.py` (`ledger_cost_fields`), `benchmark/main_plots_v3_adjusted.py` (C_adj),
  `benchmark/cost.py` (`cost_at`), `integrators/sanaa/rhem3.py`, `rhem2.py`, `integrators/base.py`.

Short names used below: **S1** = 3-D code, **S2** = rulings, **S3** = 1-D code. Paths are relative to each source's root.

---

## Item by item

### 1. The f count and the f-equivalent unit
- Convention: cost = Σₖ nₖ·πₖ / π_f. Here nₖ is the exact ledger count of operation k, πₖ is its measured unit price on the same device and grid, and π_f is the price of one f. The raw f count is always reported beside it.
- S1: `cost3d.py:4-6` (definition), `cost3d.py:141-143` (f unit, raw f always reported), `cost3d.py:226-253` (`cost_fields`), `ledger3d.py:325-363` (`price_run`: Cmeas = T_model/π_f), `hfa_report.py:154-165` (n_f count).
- S2: memory `cost-reporting-f-and-plain-wall` ("f count per cell … plain measured wall"). `HALVES_FULLT_VS_ARK3_spec.md:15` (v1.4: "Cost = COUNTS × unit prices (as in 1-D) … f-eq = counts × the existing unit-price table"). `COST_3D_like_1D_spec.md:21`.
- S3: `benchmark/ledger.py:211` (`price_run`), `benchmark/group.py:216-254` (`ledger_cost_fields`: kept charges × prices / π_f). `cost3d.py:128-137` says it copies this file line for line.
- **AGREES.**

### 2. J·f and its price
- Convention in the final runs: the exact J·f is one counted primitive (key `jv`) at its own measured price. The finite-difference variant is J(u)v ≈ [f(u + εv) − f(u)]/ε with ε = √ε_mach·(1 + ‖u‖)/‖v‖ and f(u) reused. Each such J·f costs one extra f (key `f_fd`; a cache miss adds one more, `f_fd_base`), priced as f. It also costs its two norms (key `fdnorm`, counted as part of the operator and priced as a norm) and 2 axpy + 1 scale.
- S1: `rhem3.py:657-662` (exact path, key `jv`), `rhem3.py:669-701` (finite-difference path), `hfa_report.py:38-89` (the finite-difference f priced as f, `fdnorm` priced as `norm`), `hfa_report.py:165` (n_Jf = jv + f_fd).
- S2: `HALVES_FD_RELSTOP_spec.md:13` (formula, one extra f per J·f), `:20` (finite-difference f counted apart from ordinary f).
- S3: exact J·f only, by complex step. `equations/base.py:25-26`, charged as `jv` at `integrators/base.py:155-157`. There is no finite-difference option in the 1-D package.
- **AGREES** for the exact-J·f arms, which were both arms of job 27728303. If the 1-D rerun wants a finite-difference arm, the 1-D package does not have one (fix F6).

### 3. E⁻¹ actions and shifted solves
- Convention: one E⁻¹ action = one real shifted solve + one complex shifted solve (the partial fractions of the Padé (2,3) denominator). Each is priced by what it actually costs on that platform.
  - 3-D (GMRES): every counted GMRES iteration × the per-iteration price, plus one per-solve overhead, plus the set-up of each new shift. Nothing is rescaled.
  - 1-D (direct banded solve): one factorisation per shift (gbtrf, plus the Woodbury set-up when there are periodic corners) and one back-substitution per apply (gbtrs, plus the Woodbury apply), each at its own measured price.
- S1: `cost3d.py:10-11`, `cost3d.py:113-117`. `hfa_report.py:169-172` (the reported count of E⁻¹ actions is the scheme's action counter; the Krylov vectors are reported beside it). `run_hfa/md/EINV_BREAKDOWN_20261103.md:3` (one action = 1 real + 1 complex solve).
- S2: `HALVES_FULLT_VS_ARK3_spec.md:15` (count every "E⁻¹ action / shifted solve, Krylov vector").
- S3: `benchmark/main_plots_v3_adjusted.py:54-58` (which factor and apply keys the 1-D code charges), `:61,71`.
- **AGREES** in principle: count what the solver does × its measured price. The per-solve prices are different by construction (direct solve against GMRES). That is not a fix. The 1-D tables must still show an "E⁻¹ actions" column. Check which 1-D counter (`nphi` or `nS` in `integrators/base.py:12`) equals one action before mapping it (fix F7).

### 4. The L refresh counted once (the double-counting bug)
- The bug, from the 23 Oct log entry: with L re-formed at the iterate after every pass and an exact L(u), the in-pass "slow-pass refresh" re-formed the same L at the same state. Each refresh charged a second L form + E⁻¹ set-up + G and changed nothing (0 of 2879 refreshes changed d_k).
- Convention since rule set g6 and kept in g7: on a formula step, L is formed once per pass at the iterate. A slow pass (0.98 < rate ≤ 1) is only counted, and nothing is recomputed. The 4th slow pass rejects the attempt. In the one-step pieces and the start, L is formed on pass 0 and refreshed only when the rate exceeds 0.2 (at most 3 times). Each of those refreshes is a new L at a new state, so it is real work and is counted once.
- S1: `rhem3.py:333-334` ("a slow pass is counted, no refresh recompute (rule 2)"), `rhem3.py:2076-2078` (slow-pass counter and reject), `rhem3.py:1254-1259, 1362-1368` (one-step refresh, counted `n_Lrefresh_sub`). The old 1-D-rules path keeps the refresh under its own sticky ledger component `refresh` so it can be deducted: `rhem3.py:2589-2603`. That path is not used by the g7 runs.
- S2: memory `hoi-rulings-20261023-rate-refresh-phifirst` item 2. Memory `hoi-adopted-conventions-20261024` (no refresh recompute). `docs/INCIDENT_LOG.md:2126-2135`.
- S3: `integrators/sanaa/rhem3.py:50-53` (rule 2), `:459-462` (`_slow_noop` = rules g6/g7/g8 and L formed at the iterate and an exact L and no Anderson history), `:780-781` (slow pass only counted), `:981` (L formed once per pass at the iterate). For older rows, `benchmark/main_plots_v3_adjusted.py:4,10-18` deducts C_refresh. Under g7 that term is 0.
- **AGREES** under g7 when every case has an exact L(u). Caveat: a 1-D case built with a lagged or frozen L (`equations/conduction.py:17,43-45`, `equations/lowmach.py:20,54-61`) keeps the old refresh (`rhem3.py:53`). There it is real work, not a duplicate, so it stays in the cost. The rerun must use exact L(u) only (fix F8).

### 5. Feature builds excluded, net forward counted
- Convention: no feature-build cost anywhere (ledger component `feat`, `feat[…]` keys; in 3-D also the `kappa` and `speed` builds). The excluded amount appears only in its own column. The net forward is counted at its arithmetic price, (MAC/point + tanh/point) × points × b, where b is the least-squares slope of axpy[n] against n in the same price table. There is no fixed per-call part. 3-D points = N³.
- S1: `ft3d.py:65, 394-405` (`kappa`, `speed` → feat; `norm[…]` → bookkeeping), `ft3d.py:408-419` (net specs from the manifest, points = N³), `cost3d.py:156-169, 186-223`. `RESULTS_NOTE_hfa_20261103.md:9` (net at (540 + 4)·64³·b_axpy; repricing gap 2.1e-16).
- S2: memory `no-feature-build-cost` (22 Oct: features excluded from every cost, net forward counted at its arithmetic price). `HALVES_FULLT_VS_ARK3_spec.md:40`. `COST_3D_like_1D_spec.md:22`.
- S3: `benchmark/ledger.py:254-265` (`split_cost`, `is_feat_charge`), `benchmark/group.py:100-115, 146-165, 197-214, 227-233`.
- **AGREES.**

### 6. Bookkeeping operations (norms, dots, secants, tests)
- Ruling: no bookkeeping in the cost. Bookkeeping means norms for the rate and stop tests, secants, stop-bound arithmetic and logging. The excluded amount appears only in its own column.
- S1: the 3-D ledger has no bookkeeping component. At pricing time, every `norm[…]` key is moved to bookkeeping and excluded (`ft3d.py:394-405`; `cost3d.py:138-140`). Everything else stays counted, including:
  - the 2 axpy of every q_Φ secant (`rhem3.py:2126-2127`);
  - the axpys of the retry start test (`rhem3.py:2036-2040`).

  Dots and norms inside GMRES are part of the priced iteration, not separate keys (`ledger3d.py:40-48`). The finite-difference J·f norms are counted on purpose (item 2).
- S2: memory `no-feature-build-cost` line 13. `COST_3D_like_1D_spec.md:22`.
- S3: bookkeeping is booked at the charge site under component `bk` and excluded (`integrators/sanaa/rhem3.py:31-42`). That covers the norms and the secant axpys (`:750, 765, 807, 887`), the predictor guard (`:677`), the retry start test (`:988`), and also the error estimates (item 10).
- **DIFFERS (small).** 1-D excludes the secant and guard vector operations. 3-D excludes only the norms and keeps those axpys (about 2 axpy per pass, far below one f). The written ruling sides with 1-D on secants (fix F2).

### 7. The ramp
- Two different things are called "ramp":
  - **(a) The fallback ramp** (sub-steps Δt/16, Δt/16, Δt/8, Δt/4, Δt/2). It is not used. The strategy is halves: Δt/2 + Δt/2, a failed piece halved again, depth ≤ 4, no ramp. S2: memory `nn2-policy-halving-20261101`, `HALVES_FULLT_VS_ARK3_spec.md:6, 21`. S1: `rhem3.py:280` (`SUBSTEP_SIZES_HALVES`), `hfa.py:5-6` (option `fallback_schedule` = halves). S3: the 1-D package has only the ramp sub-step fallback (`integrators/sanaa/rhem2.py:153-154, 277-282`). It has no halves schedule. This is a scheme gap, not a costing gap (fix F9).
  - **(b) The start ramp** (the one-step start that builds the history). See item 9.

### 8. Rejected attempts
- Convention: everything the run does is paid. That includes every pass of a rejected attempt, rejected retries, rejected pieces, and attempts refused before their first pass. The 3-D report prices each attempt's own ledger and checks that the parts add up exactly.
- S1: `hfa_report.py:217-220` (each attempt priced; rejected and accepted split), `hfa_report.py:325-335` (exact-accounting checks), `hfa.py:464-471` (every attempt recorded, rejected ones included).
- S2: `COST_3D_like_1D_spec.md:23` ("Rejected / fallback sub-steps are part of the cost (they are paid)"). `HALVES_FULLT_VS_ARK3_spec.md:36` (record rejected attempts' passes).
- S3: the ledger is cumulative over the whole run, so rejected work stays in Cmeas. Retry and fallback work are also priced apart: `benchmark/run_metrics.py:10, 24, 38-39, 65`; `benchmark/group.py:219-221, 256-261`.
- **AGREES.**

### 9. The start phase (the start ramp)
- S1 (the final 3-D numbers): the start ramp is charged under a sticky ledger component `start` (`rhem3.py:1620, 2921-2953`). It is **included** in the reported f-eq total. `hfa_report.py:256` prices the whole run through `cost_fields`, which does not subtract `start` (`cost3d.py:226-253`). `hfa_report.py:303` keeps the start amount as a separate raw-csv column only. Check: Kelvin-Helmholtz NN2 at 20·h_RK3 gives 4419 + 13920 + 7159 + 3034 + 358.1 (start) = 28890 ≈ the 28893 total (`RESULTS_NOTE_hfa_20261103.md:39`). ARK3 has no start ramp.
- S2 contradicts itself:
  - The 22 Oct 1-D ruling defines C_adj = Cmeas − C_start − C_refresh for the SANAA arms only; comparators keep Cmeas (`benchmark/main_plots_v3_adjusted.py:1-19`). `cost3d.py:60-66` carries this as `C_adj`, but the final 3-D reports never use it.
  - `HALVES_FULLT_VS_ARK3_spec.md:40` (v1.4) says "Cost = everything the run does … Do NOT show feature-build or start-phase columns in the comparison tables (… they may stay in the raw csv)". That means the start is in the cost but not shown as a column.
  - The rerun draft says "the ramp not in the cost" (`HERMES_1D_RERUN_spec_DRAFT.md:17`).
- S3: Cmeas includes the start (component `start`: `integrators/base.py:242, 294, 324`). C_adj and `steady_rows` remove it (`benchmark/main_plots_v3_adjusted.py:4, 9`; `benchmark/cost.py:125-138`).
- **DIFFERS. Sanaa must decide (fix F3).** The final 3-D numbers include the start. The draft and the 22 Oct ruling exclude it.

### 10. Reference and estimate solves
- Reference: the reference solution (RK3 at h_RK3/4, checked against h_RK3/8) is never part of any cost, and its own error is reported.
  - S1: `hfa.py:8-10, 327-414` (reference built and extended; its walls are kept apart).
  - S2: `HALVES_FULLT_VS_ARK3_spec.md:16-17`, `RESULTS_NOTE_hfa_20261103.md:12`.
  - S3: references are cached and never costed (`benchmark/refcache.py`).
  - **AGREES.**
- Error estimate: the embedded estimate e = ‖h·E⁻¹·Horner(α)‖ costs one E⁻¹ action on an accepted step. The first-step estimate at the predictor costs f, J·f and one E⁻¹ action.
  - S1: both are **counted** (ledger component `est`, kept). See `rhem3.py:251` (roles), `run_hfa/md/EINV_BREAKDOWN_20261103.md` ("est|f count = e_sharp + est_first"; action roles d and g are counted in f-eq), and `hfa_report.py:246` (`feq_rest_predictor_estimate_bookkeeping`, which is part of the total).
  - S2: the bookkeeping ruling (memory `no-feature-build-cost` line 13) lists norms, secants, stop-bound arithmetic and logging. It does not list the estimate's solve.
  - S3: both estimates are booked as **bookkeeping and excluded**: the first-step estimate at `integrators/sanaa/rhem3.py:694-698`, the α of the step-3 estimate at `:1044-1050`, and the exact estimate h·E⁻¹·Horner(α) with its norm at `:1073-1075`. The tracked f and J·f at `:1042` are kept because they are the next step's history.
- **DIFFERS (fix F1).** This is the largest gap. 1-D leaves out about one E⁻¹ action per accepted step, plus f, J·f and one E⁻¹ action on every first step.

### 11. Units and wall
- Units: f-equivalents, computed per case, grid and device from that run's own price table. **AGREES** (S1 `cost3d.py:76-92`; S2 memory `cost-reporting-f-and-plain-wall`; S3 `benchmark/group.py:216-225`).
- Wall:
  - S1: each run was executed once. The single wall includes the JIT compile and is recorded only as a by-product, never as a cost (`hfa.py:15`; `hfa_report.py:90-92`; `hfa_report.py:370` still forms the wall ratio).
  - S2 contradicts itself. Memory `hoi-v3-cost-lane-20261021` says wall = 1 warm-up + median of 3 (Sanaa 21 Oct). `COST_3D_like_1D_spec.md:25` says compile excluded, "the 1-D way". `HALVES_FULLT_VS_ARK3_spec.md:15` (v1.4) says executed ONCE, wall a by-product.
  - S3: 1 warm-up discarded, 3 timed repeats, median wall, and all repeats must give identical counts (`benchmark/group.py:699-741`).
- **DIFFERS (fix F4).** I recommend keeping the 1-D rule. It is the 21 Oct ruling and the cleaner measurement. Report it beside f-eq and never as the cost.

### 12. Equal-error method
- S1: exact integer search, no interpolation. For each run with error e at T, find the smallest whole comparator step count N* with err(N*) ≤ e and confirm err(N* − 1) > e. Both runs are measured, a non-monotone pair is flagged, and an extra check is made at N* − 2. Probe guesses use the order-3 slope but never enter a result (`hfa.py:967-1040`). The report gives both runs and the ratio at N* (`hfa_report.py:352-377`). The new job reuses stored comparator runs only when two of them bracket the error (`hfr_report.py:8-9, 260-273`).
- S2: `HALVES_FULLT_VS_ARK3_spec.md:17, 29` ("never interpolate"); `HALVES_FD_RELSTOP_spec.md:17`; `RESULTS_NOTE_hfa_20261103.md:11` (30 of 30 exact).
- S3: `benchmark/cost.py:108-123` (`cost_at`) interpolates log-log between the bracketing rungs of the ladder. `benchmark/main_plots_v3_adjusted.py:24` uses it.
- **DIFFERS (fix F5).**

---

## Fixes the 1-D rerun needs (every DIFFERS between the 1-D code and the final 3-D convention)

- **F1. Count the error estimates.** Move the exact embedded estimate h·E⁻¹·Horner(α), its α arithmetic, and the first-step estimate (f, J·f, E⁻¹) out of the bookkeeping block. Keep only their norms as bookkeeping (`integrators/sanaa/rhem3.py:694-698, 1044-1050, 1073-1075`). Alternative: re-class them at pricing time. 3-D counts them, and the ruling does not list them as bookkeeping.
- **F2. Secant and guard vector operations.** 1-D excludes the axpys; 3-D keeps them. The ruling sides with 1-D. Proposal: keep 1-D as it is and write the difference down, because it is tiny (about 2 axpy per pass). Sanaa should confirm.
- **F3. The start ramp.** The final 3-D total includes it; the draft and the 22 Oct C_adj exclude it. Sanaa decides. Whatever she picks, report both Cmeas (with the start) and the start amount for every row in the raw json, and use the same choice for the comparators. ARK3, RK3 and BDF have no start ramp.
- **F4. Wall.** Use 1 warm-up + median of 3 (the 1-D rule); the 3-D final ran each case once. Record the rule per row and give compile time separately.
- **F5. Equal error.** Replace the log-log interpolation in `cost_at` with the exact integer search: run each comparator at whole step counts over the same window, measure both N* − 1 (misses) and N* (meets), flag non-monotone pairs, and never interpolate. Breaks are reported as "comparator breaks before reaching this error".
- **F6. Finite-difference J·f.** Only needed if the rerun includes a finite-difference arm. If it does, port the 3-D rule (one extra f per J·f, priced as f; its two norms counted and priced as norms).
- **F7. E⁻¹ action column.** Map one 1-D counter to "one real + one complex shifted solve" (check `nphi` against `nS` in `integrators/base.py:12`). Report it with the factor and apply counts, as 3-D reports actions and Krylov vectors.
- **F8. Refresh.** Confirm that every rerun case uses an exact L(u) with rules g7 or g8. Then the slow-pass refresh is never recomputed and C_refresh = 0. A lagged or frozen L case would bring back a real, counted refresh.
- **F9. Not costing, but needed for the rerun.** The 1-D package has no halves fallback (only the Δt/16 … Δt/2 ramp sub-steps, `integrators/sanaa/rhem2.py:153-154`). The rerun scope (halves, depth ≤ 4, no ramp) needs it ported from 3-D (`rhem3.py:280`, the `fallback_schedule` option).

The items that agree and need no change: the f unit and f count, the exact J·f price, how E⁻¹ is counted in principle, the refresh counted once under g7, features excluded with the net at arithmetic price, rejected work paid, and reference solves not costed.
