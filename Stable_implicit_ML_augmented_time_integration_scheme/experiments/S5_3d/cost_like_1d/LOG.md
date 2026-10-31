# cost_like_1d: 3-D cost measured the 1-D way — decisions, deviations, review

30 Oct 2026. Spec: `experiments/S5_3d/spec/COST_3D_like_1D_spec.md` v1 (binding). Code: `code/c3d.py` (job), `code/c3d_report.py` (pricing, tables, figures), `code/breakeven_core.py` (the 1-D core, verbatim), `code/test_c3d.py`, `code/c3d_stages.sh`, `c3d.slurm` (GPU), `c3d_smoke_cpu.slurm` (CPU smoke), `code/c3d_stamp.py` (sha gates).

## 1. Methods
- **Plain Picard**: u_{k+1} = u_k + d_k, d_k = Φ_{L(u_k)}(u_k) − u_k, L formed at the iterate (rhem3 `hist_ops`, the g7 rule). 60 passes from u_0, no stop rule.
- **Picard + NN2**: the production iterates of attempt 0 of the g7 scheme with the net in the loop (gate q_Φ > 0.2, Φ-first, stop on D_k). Two arms, each its own recorded run: the Picard-target net (sha 58901b3c…) and the Newton-target net (sha 45d409bf…). The weights folder is an argument (`--net`; slurm env `C3D_PICARD_NET`, `C3D_NEWTON_NET`), so the in-loop nets `n2_v3_3d_<variant>_loop1` drop in with no code change.
- **Newton**: exactly the data lane's u* solver, `rhem3.fixed_point_full_nk`: Newton–Krylov on G(u) = u − Φ_{L(u)}(u) with the FULL Jacobian (L(u) differentiated by forward-mode dual arithmetic, `pass_map_full`); GMRES rtol 1e-8, at most 400 Krylov vectors; stop |Φ(u) − u| ≤ 1e-12 (1 + |u|); at most 12 iterations; no line search. No Jacobian assembled, nothing factorised, nothing frozen or reused across iterations. Each Krylov vector = one A(v) = 2 jv + 1 hv + L and dL applications + one real and one complex shifted solve. c_N0 = the residual at u_0 (one `pass_map_full`). Under the g7 rules the production scheme itself never runs Newton (`newton_switch` False); this Newton is the one of the data lane (targets, u*), as the 1-D study used the Newton of the convergence plots.
- **Competitors** (folder `integrators/baseline/`):

| file | what | one step | status |
|---|---|---|---|
| rk3.py | explicit SSP RK3 (Shu–Osher) | 3 f, 5 axpy, 2 scale (`count_step`); one jitted step | costed and RUN (sub-step ladder M ∈ {0.5, 1, 1.25, 1.5, 2} × h_RK3 over [t_n, t_n + Δt] from u_n) |
| ark3.py | ARS(3,4,3) IMEX, heat term linearly implicit at L(u_n) | 4 f, 1 L form, 8 L applications, 3 real shifted solves (+ their GMRES iterations) | costing path BUILT and tested (n_sub ∈ {1, 2, 4, 8}); **NOT TO RUN on ORCD** until Sanaa rules: `--allow-ark3` is never passed by the slurm, and c3d.py refuses it inside a Slurm job unless `C3D_ARK3_RULED=1` |
| strang.py (+ rhs/jaxfluids_split.py) | corrected Strang split: conduction SDIRK2 Δt/2, flow RK3 on f − f_heat, conduction Δt/2, acoustic sub-steps | per sub-step 3 (f − f_heat) + 2 × 2 SDIRK2 stages (≤ pic_max Picard updates, Jacobi-CG each) | NOT costed: its adapter runs E31-only kernels with no ledger (cx.ops RC/RG, e8_scheme); needs a ruling and a ledger port |
| sbdf2.py | SBDF2 (2nd-order semi-implicit BDF) | 1 real shifted solve + 2 L applications | not a comparator: the retired E-form predictor (its own docstring) |
| enright2.py | Enright k = 2 second-derivative multistep, dense Newton | dense Jacobian + Hessian columns + dense solve per Newton iteration | 1-D laptop check only (dense on 5 N³ unknowns is not feasible) |

## 2. Reuse (L004 / L009 / L011), with file:line of the 1-D originals (HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/)
- `ml/nn2_1d_cost_breakeven/breakeven_core.py` — copied VERBATIM (sha256 b9d5933e…, pinned in `REUSED_1D.sha256`, test (1) compares the bytes with the 1-D file): cumulative (27-32), k_conv (34-39), cost_to_converge (41-44), cost_at_error (46-51), extend (53-61), breakeven (63-76), k_pn_star (78-81), mean_min_max (83-95), ranking / same_ranking (97-104), identity_ok (106-113).
- `ml/nn2_1d_cost_breakeven/breakeven_job.py` — the protocol: constants (54-60), q_values / select_rule (144-160), steps_of (162-164), wall_median (167-172), newton_instrumented (175-231: listeners, added charges for unledgered vector algebra, clock-only wall repeats), root_starts / same_start (278-292), measure_step (328-443), price_item (470-485), analyse (487-515).
- `benchmark/group.py` — COST_CONVENTION 'nofeat_nobk_arith_v1' (104), the arithmetic net price (105-113, axpy_slope 136-153, nn_arith_overrides 189-201), ledger_cost_fields (216-262). `benchmark/ledger.py` — split_cost / is_feat_charge (254-265), feat_excluded_cost (272-279). Ported into `integrators/tools/cost3d.py` (`cost_fields`, `split_cost`, `excluded_cost`, `axpy_slope`, `nn_arith_overrides`).
- `benchmark/cost.py:108-125` — cost_at (the competitor ladder rule) → `c3d.cost_at_ladder`.

## 3. Existing 3-D cost code: kept / changed
- `integrators/tools/cost3d.py` — UPDATED (additive): the 1-D convention above. `price`, `cost_row`, `find_table`, `load_prices` unchanged (the S5 re-pricing keeps working: `integrators/tests/test_cost3d.py` ALL PASS).
  - Note: `experiments/S5_3d/s5_cost.slurm` and `ml3d/jobs/SHA256.txt` gate cost3d.py; both were ALREADY stale before this change (rhem3.py, march3.py, jaxfluids_heat.py, models3d.py differ), so they were not restamped here.
- `integrators/tools/ledger3d.py` (counts, price_run, coverage) and `prices3d.py` (component price tables: one warm call, 3 rounds of 11 synchronised calls; solves fitted a + b k) — KEPT, used as they are. The study appends its own keys through `prices3d.build_price_table(extra=…)` / `append_rows`.
- `experiments/S5_3d/cost_at_matched_accuracy/cam.py` — KEPT; its LADDER (the test-case Δt rungs) and RK3 ladder are reused. It costs whole runs by wall per h_RK3 under the earlier (pre-g7) rules; this study costs per step the 1-D way.
- `experiments/cost_step_count_run_stats/` (E2 inventory) — read, not used: E31-era per-run cost law (f per step), superseded by the ledger.
- No cost code exists under `ml3d/g7/` (it records `n_MAC`, `feat`, `nn` charges through rhem3's ledger only).

## 4. Cost definitions (both units always)
- Per pass / per iteration / per competitor step, counted on the ledger of a private scheme on the SAME step map. Picard pass c_P = setup(u) (L form + Horner r) + G(u) (f, jv, the E⁻¹ action = one real + one complex shifted solve with their GMRES iterations and set-ups) + the 3 axpy production's G charges (hist_ops' G does not) + scale + axpy + vop (the update). Test (5): this equals the production g7 pass key by key (ledger snapshots of the real loop, 236 pass pairs, with and without a net).
- c_PN = c_P + kappa(u) and the feature build (both EXCLUDED, booked 'feat': in 1-D κ is evaluated inside the builder) + the net forward (kept, arithmetic price) + scale + axpy (D = d + c). Bookkeeping ('bk', excluded, shown): |d|, |c|, |D|, the gate secant after a net pass (2 axpy, 2 norms), Newton's stop norms.
- c_N0, c_N,j: Newton as above; added charges for the vector algebra `pass_map_full` / A(v) / the update do not ledger (listed in `newton_instrumented`), plus one extra dL_apply per complex-w application (two real evaluations, one atomic key).
- Units: f-equivalents = Cmeas = Σ n_k π_k / π_f over the kept charges (price table of THIS GPU model, measured in the job at u0 of the cell context, every key incl. dL_apply, the g7 feature build, both nets, axpy at n/2, n/4, n/8 for the arithmetic slope); f_count = raw f evaluations; wall = device-synchronised perf_counter, per counted pass 1 warm-up + median of 5, Newton per iteration the median of 3 clock-only runs; compile = first (cold) call minus the median, apart.
- Rejected / fallback work is paid: a rejected attempt-0's last pass is reported (`picard_nn2_rejected_last_pass`); the WHOLE step as production paid it (all attempts, retries, sub-step fallbacks) is priced from the step ledger (`step_total_production`, κ → feat, norms → bk).
- Errors: e_k = |u_k − u*| (scheme norm, and raw ℓ2 over all 5 N³ entries; population = every cell, every field). u* = the first converged Newton root among the 1-D starts (predictor, u_n, 2u_n − u_{n−1}, last Picard + NN2 iterate, accepted state; bit-identical starts counted once); uniqueness verified when ≥ 3 distinct converged starts agree to 1e-8 (1 + |u*|). e_ref_k = |u_k − u_ref|, u_ref = RK3 from u_n at h_RK3/4, its own error |u_ref(h/4) − u_ref(h/8)| reported.
- Break-even, k_conv, k*_PN, identity check, f-vs-wall ranking: the 1-D definitions (breakeven_core). Cost at equal error vs the reference: the three methods (pass work only, and with the step's fixed overhead) and RK3 (/ ARK3) by the 1-D cost_at rule on their ladder.

## 5. Deviations from the 1-D protocol (stated in the tables / captions too)
1. Per-pass costs are counted PER PASS (not one constant c_P): the inner MG-GMRES iteration counts differ from pass to pass in 3-D (exact banded solves in 1-D). The check "pass counts iterate-independent" becomes "pass counts equal except the solve-iteration keys".
2. Net-correction check: the recomputed correction's norm equals the pass log's |c_k| to 1e-8 (the 1-D tolerance), and u_k + (d_k + c_k) equals the recorded next iterate to 1e-12 (1 + |u|). The 1-D compared vectors; in 3-D the recorded vector c_k is not kept and the difference u_{k+1} − u_k − d_k cancels (|c_k| is often 1e-14 |u|).
3. Newton's final residual evaluation belongs to the last iteration (it is the convergence test; 3-D `fixed_point_full_nk` has no separate report evaluation, unlike 1-D nk_root's trailing one).
4. Prices are measured at u0 of the cell context (no developed state is stored by the study), as PRICING.md's 128³ tables.
5. Shifted solves at 1e-12 everywhere (the g7 data lane's S5_SOLVE_TOL) — also for the test-case contexts.
6. Cells: the six 64³ test cases × their 4 LADDER rungs (absolute Δt) + the 8 val family points of the in-loop jobs × r0..r2 (the val points are out of sample for every net). The train points are offered (`--set train|all`) but not in the default.

## 6. Job, estimate, deploy plan (prepared, NOT submitted)
- `c3d.slurm`: ONE packed GPU job (mit_preemptable, 1 × L40S, `--exclude=node3006`, 8 cores, 128 GB, 24 h, self-requeue at 15 min before the limit; every stage resumable). Stages: select every cell (plain Picard) → prices per high-q case → measure every high-q cell (priority by q_map) × both arms → report.
- Estimate (from Job 1's walls of the same runs): select ≈ 4 GPU-h (val family runs ≈ 2.6 h, the 24 test-case cells ≈ 1–1.5 h); measure ≈ 45 min per (cell, arm) (≈ 15 min recorded run + 4 steps × ≈ 7 min: 2 + 3 Newton runs and ≤ 4 root solves, 60 Picard passes × 6 timings, the Picard + NN2 passes, RK3 reference + ladder); with ≈ 15 high-q cells × 2 arms ≈ 22 GPU-h; prices ≈ 0.5 h; report minutes. Total ≈ 27 GPU-h (range 15–40 h, set mostly by how many cells the rule calls high-q), i.e. 1–2 allocations of 24 h.
- `c3d_smoke_cpu.slurm`: CPU (mit_normal, 8 cores, 32 GB, 4 h), the 16³ Taylor–Green (real JAX-Fluids), 1 step per arm, forced, then the report. Pass: log ends `== c3d stages rc=0`, BREAKEVEN_3D.md rows say `ok`.
- Deploy (L017): after the commit, `experiments/S5_3d/deploy.sh --wt <worktree root> --dest s5_trees/<commit>` → a NEW tree `/home/sanaamz/s5_trees/<commit>/` with the sha256 of every shipped file checked on both sides and DEPLOY_COMMIT.txt; the 36 `chk` gates of both slurms (c3d_stamp.py) refuse any changed file. Submit with `--export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/<commit>/Stable_implicit_ML_augmented_time_integration_scheme`.

## 7. Tests (laptop, u1venv jax, real modules; artefacts in a temp folder deleted at the end)
See the handoff for the output. (1) the 1-D core is the 1-D file byte for byte; (2) cumulative identity, break-even exists / not / tie, NaN safety; (3) the cost convention (feature-build exclusion incl. κ, bookkeeping exclusion, arithmetic net price, Cmeas × π_f = T_model, coverage, refusal of an unpriced kept key); (4) competitor per-step accounting (RK3, ARK3 on the toy); (5) counted pass = production g7 pass key by key; (6) end to end on the 4³ toy (select → measure, every check → report: identity in 3 units, tables, figures); (7) ARK3 refused inside a Slurm job; (8) the two production context paths on the real JAX-Fluids stack at 16³ (no march) and the study's price keys.

## 8. Review
One fresh-context reviewer, read-only, 30 Oct (a first reviewer stalled and was replaced). Verdict: the cost accounting is confirmed correct (Picard / net pass = production charges; the Newton wrappers are hit and attribute c_N0 / iterations as 1-D; the added vector-op charges match the code lines; cost_fields = 1-D ledger_cost_fields semantics; series and cost lists aligned; NaN safety). 11 findings, 0 blockers; fixed:
1. (major) paid work never reached the tables → BREAKEVEN_3D.md has "whole step as paid (f, n_f)" and "rejected last pass (f)" columns; both are rows of per_pass_costs.csv.
2. (major) compile time ≈ 0 by construction and not shown → the private scheme's FIRST map evaluation and the RK3 step's first call are timed cold; compile column in BREAKEVEN_3D.md.
3. wall protocol now in the BREAKEVEN_3D.md header and every caption.
4. gates: ml3d/features3d.py added (37 gates). Not gated: e6_core.py, x3_heatpc.py, imported by jaxfluids_heat.L3D from the MAIN experiments tree on ORCD (not in the deploy payload; no S5 job gates them).
5. kappa counted twice in the excluded amount → the priced feature build takes a precomputed kappa (kappa has its own key).
6. one bad item aborted the report → per-item guard, recorded as a failed check.
7. the series check compares the instrumented Newton with an UNinstrumented fixed_point_full_nk from the same start.
9. Φ-first exit pays axpy without vop; a rejected last pass pays no update → both corrected.
11. docstring and dead constant fixed; the competitor inventory printed in BREAKEVEN_3D.md.
Stated, not changed: 8. f_count counts the f of the kept charges (no f is ever excluded, so equal to 1-D's). 10. the Newton wall intervals include one host sync and two uncounted diagnostic norms per residual (small upward bias, mostly on c_N0).

## 9. Reuse phase (Sanaa redirect + approval, 30 Oct)
- `c3d.slurm` / `c3d_smoke_cpu.slurm` WITHDRAWN (existing records are reused, nothing regenerated). Inventory and plan: `REUSE_PLAN.md`.
- New: `code/c3d_recost.py`. It reads every existing run (S5 / nn12 / cam / wle / lp cell rows; the g7port records `meta.json` + `steps.json.gz` on the pool). Per run it gives:
  - per part the count n_i, the price p_i and n_i·p_i;
  - T_all = Σ n_i p_i over every part, at timed prices;
  - the recorded wall, the residual wall − T_all and the ratio T_all / wall;
  - Cmeas (the 1-D convention).
  - Outputs: `COST_BREAKDOWN_3D.md` (one row per run, per (case, Δt, method)) and `cost_components.csv`.
  - The g7port walls INCLUDE the data recorder; the table says so. Their wall = the sum of the steps that carry a ledger (the start ramp has none; its wall is listed apart).
- New: `code/c3d_gaps.py`.
  - `g7eval` (gap 1): the nn12_job evaluation path unchanged (nnj.run_arm: rules g7 + warm start on, S5R.cell, nnj's rungs and windows, repeats 1 as nn12). Arms: the pinned g7 nets on the six test cases, plus plain g7 on HOT / SLAB.
  - `rk3fam` (gap 3): RK3 whole runs on the val family points, M ∈ {0.5, 1, 1.5, 2} × h_RK3, error vs the point's own RK3 at h_RK3/4 (that reference's own error is not computed: stated).
  - Gap 2 = `c3d.py select / measure` on the HIGH-q test-case cells, 2 measured steps per cell (`C3D_STEPS`).
- `c3d.py prices`:
  - `--seed-table` copies an existing step_profile table (same GPU model, refused otherwise) and appends only the missing keys.
  - `--models3d` prices the older ml3d nets no table holds (nn[learned_estimate], nn[learned_predictor]) with ml3d/nnprice.net_price_calls.
- Job: `c3d_reuse.slurm` + `code/c3d_reuse_stages.sh`, ONE packed GPU job. Stages: prices → recost of the existing records → gap 1 → gap 3 → gap 2 → recost + report. The recost is CPU work done inside the same job (it needs the new price tables; no separate CPU job). 43 sha gates; dry run rc 0.

## 10. Review of the reuse code (one fresh-context reviewer, read-only, 30 Oct)
Verdict: 0 blockers, 4 major, 4 minor; all fixed.
- **T_all, the g7port reader, the cell reader, the Cmeas path, imports, gates:** checked correct.
- **g7eval:** confirmed to reproduce the nn12 evaluation conditions.

Fixes:
1. **Price lookup is now merged key by key.** Order: the row's own table (nnj copies holding the nn12 net / feature keys), then this job's completed copies, then step_profile, then nn12. Before, every nn12 ML-arm row came out "unpriced".
2. **Grid size from the case label.** 128³ runs now find their N128 tables; the g7 net points are N³.
3. **rk3fam resume.** It skips a point whose rungs are done, and stores and reloads the reference state (npz under work/), so a requeue no longer redoes the references.
4. **g7port walls labelled.** They include the data recorder AND compile (one cold march each), stated in the header and the row flag.
5. **Recost books norms as bookkeeping**, as c3d.step_total does.
6. **INFO label:** "informational, not priced".
7. **Empty val list now stops the job** (it used to pass silently without pipefail).
8. **Log directory.** The sbatch line now creates the `-o` log directory.

Lesson checker: the remaining S12 findings are prose in a docstring / string; the other flagged lines are waived with reasons.

## 11. High-q measurement (spec `experiments/S5_3d/spec/COST_3D_highq_measure_spec.md` v1, 31 Oct)
Job prepared: `c3d_highq.slurm` + `code/c3d_highq_stages.sh` (ONE GPU job; not submitted). Output root `run_highq/`.
- **Cells** (`c3d.HQ_CELLS`, pre-registered before any measurement; `cells --set highq`; cell kind `hq:<case>:<M>`): the NN1 rule
  (nn1u_data.py, branch nn1u-3d-20261030 0b61de15: rate > 1 rejections in >= 10 % of the formula steps, OR design CFL > 1)
  applied to the measured plain g7 runs of nn12_job/run_20261026 (nnj EVAL_M rungs, EVAL_CEND windows; read by `nnj_literal`,
  never re-typed) and, for the hot bump, run_reuse base. 8 cells: KHr_64 M 20/25/30/40, TGVL_64 M 25/30/40/50 (all 100 % of steps
  rate-rejected). Test (11) re-derives the list from the laptop records.
- **Deviations (stated):** (a) a test case has no design rung value, so "design CFL" = the acoustic CFL at u_0 > 1.01 (the
  HOT rule of nn1u_data.cfl_gt1). (b) "TGV" of the spec = TGVL_64. (c) warm start: the cells were read from nnj runs with
  warm_start "on"; this job uses the data-lane scheme (rules g7, warm_start "off" = the scheme the in-loop net was trained in).
  The in-job select re-measures the rule's numbers under this scheme and records whether it confirms each listed cell.
- **Fallback fix (spec 3):** each measured step's three methods are taken COMPLETED and AS PAID: the production step replayed
  from the recorded state (`completed_step` / `replay_step`; the scheme state a step reads is snapshotted by a hook on
  `sch.step`), counted on its own ledger (every attempt, retry, rejected pass, sub-step) and timed 1 warm-up + median of 3
  (feature builds excluded from the wall: n net calls x one kappa + channel build, own column). Check: the counted replay's
  end state and ledger equal the record (kappa keys apart). Report: when attempt 0 is rejected, e_target = the completed
  step's error vs u_ref (a sub-step state is not a point of the three-step map), Picard + NN2's cost to converge = the paid
  step, plain Picard = its own paid step, Newton = iterations + the step's own overhead (predictor, estimate, new-state f, J f).
  'n/a' only for never-completed steps, counted in FALLBACK_3D.md (fallback fraction and cost share per (case, dt, arm)).
- **Identical arms (spec 4):** correct, not wiring. In run_reuse both arms load their own net (c3d.py measure: load_net + the
  variant check, make_scheme(cx, net, grab)); the corrections differ (step 0 pass 1 |c| 9.744e-6 vs 9.998e-6). Both attempts
  are rejected at the same pass, the GMRES iteration counts coincide, and both nets have the same architecture (540 MACs,
  4 tanh per point), so the arithmetic net price is the same: the ledgers differ only in the net key name.
- **ZLASCL (spec 4):** from the 60-pass plain Picard series diverging at q > 1 (NaN in the shifted-solve Hessenberg ->
  LinAlgError at pass 55 / 58): the failing pass is not counted, its iterate not kept; no cost or error number touched.
  Root solves that raise are now caught (the completed steps are still measured).
- **Second NN arm:** the old out-of-loop Picard net 58901b3c in the loop, `--light` (its completed steps only).
- **Review (one fresh-context Opus reviewer, 31 Oct):** replay judged sound. 1 blocker, 7 major, 9 minor. Fixed: B1 empty gates
  (restamped; the slurm now STOPs with fewer than 40 gates); M1 completed steps lost on root failure / LinAlgError (caught,
  completed steps measured, skipped items priced); M2 fallback target vs u* (now vs u_ref); M3 Newton scope (overhead added);
  M4 feature-build wall (excluded, own column); M5 plain Picard as paid in the headline; M7 manifests checked at job start and
  in the dry run; minors: paid identity check (replay f = recorded f), Newton e "0 by construction", wall mean/min/max,
  internal name off the canvas legend, never-completed vs not-attempted split, timing replay guarded, nnj_literal note.
  M6 (warm start) logged above as deviation (c), for the supervisor.
