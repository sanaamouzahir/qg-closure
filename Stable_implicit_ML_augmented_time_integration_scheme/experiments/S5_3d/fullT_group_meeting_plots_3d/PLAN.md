# PLAN — 3-D full-T runs + the 1-D group-meeting plot set in 3-D

Spec: `experiments/S5_3d/spec/FULLT_3D_group_meeting_plots_spec.md` (v1 + v2, 31 Oct 2026).
Phase 1 deliverable (spec §5). Opus lead, 31 Oct 2026. Nothing coded, deployed or submitted for this plan.

Sources read: mseas group_meeting_plots folder (read-only: `ls`, `cat` of the manifest and the 4 captions files;
copies of the file list / manifest / captions in the session scratchpad, deleted after use); the HOI laptop tree
(`C:/Users/mouza/Downloads/qg-closure/HighOrderIntegration_18oct_v2/HighOrderIntegration/`); this repo through
`git show` on branches `cost3d-like-1d` (0d9076d3) and `nn1u-noslab-3d-20261030` (0b61de15); the laptop copies of
`nn12_job/run_20261026` and `cost_at_matched_accuracy/*_20261025`.
ORCD: the `orcdw` socket answered `ssh -O check` (master running) but two read-only commands hung to their timeout.
Stopped there (fail2ban rule). Nothing on ORCD was verified in this phase (model folder, sha, reference files).

---------------------------------------------------------------------------------------------------------------------

## 1. The 1-D set

### 1.1 Where it is

- mseas: `/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/group_meeting_plots/`.
  No laptop copy exists (bounded search of the HOI laptop root).
- 354 files: 349 PNG, 4 `captions.txt`, 1 manifest
  (`manifest_group_meeting_plots_20261027_223518.csv`, source → destination, all "copied").
- The folder is a COPY. Sources (manifest) on mseas, under `.../data/comparators/testing/png/Step1_NoML_Step2_NNcorrection_Step3_NNest_NN2only/`:
  - `full_T_test_groups_1_and_5/inloop_net_Dk_stop_gate_q0p2/run_2026-10-26_2004_rules_g6_20261023_high_q_cases_all_rungs_curves/<kind>/...`
  - `high_q_throughout_test_cases/<case>/{inloop_net_Dk_stop_gate_q0p2,base_picard_no_net}/run_2026-10-26_2105_rules_g6_20261023_all_rungs_curves/<kind>/...`
  - `high_q_throughout_test_cases/all_cases_vs_q/run_2026-10-26_2105_.../` (cross-case canvases)
  - plus the two g7 folders copied 28–29 Oct (iteration convergence; Newton vs Picard + NN2).

### 1.2 Code that made them (HOI laptop tree, `HighOrderIntegration/`)

| what | file |
|---|---|
| full-T ladders (the runs) | `HighOrderIntegration/ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/evaluate.py` (+ `ml/validation/fullT.py`) |
| per-arm plot set (9 kinds) | `HighOrderIntegration/benchmark/arm_plots.py`, folders `benchmark/arm_tree.py` (`KIND_FOLDERS` l.55–65) |
| high-q cases, curves over all rungs | `HighOrderIntegration/benchmark/high_q_curves.py` (+ `high_q_plots.py`, `high_q_vs_q.py`, `high_q_cost_error.py`, `main_plots_v3.py`, `figures.py: equation_title` l.44) ; submit `scripts/submit_nn2_high_q_curves.sh` |
| high-q-throughout cases (base_only kinds, vs_q) | `HighOrderIntegration/benchmark/high_q_throughout_curves.py` ; submit `scripts/submit_nn2_high_q_throughout_curves.sh` |
| iteration convergence (g7) | `HighOrderIntegration/ml/nn2_1d_iteration_convergence_plots/itconv_job.py`, `itconv_plots.py` |
| Newton vs Picard + NN2 (g7) | `HighOrderIntegration/ml/nn2_1d_cost_breakeven/breakeven_job.py`, `breakeven_core.py`, `breakeven_plots.py` |

### 1.3 The 1-D full-T convention

- **T**: each case's own end time; every run from the same start; constant Δt = T / N_t.
- **Cases**: test groups 1 and 5 (advection F6, bistable, Burgers F3 with n = 0 and 1, low-Mach F5; M = 256…2048
  grid points) + 5 generalisation equations (Buckley–Leverett, cubic flux, Fisher–KPP, traffic, Zeldovich; M 256, 1024)
  + 7 "high-q-throughout" cases (Buckley–Leverett dense ladder / T 0.5 / low diffusion, Burgers steep shock, bistable
  Burgers ×2, Zeldovich stiff). In 1-D, **M is the number of grid points**, not a step ratio.
- **N_t ladders**: generalisation [4, 6, 8, 12, 16, 32, 128]; advection [32 … 256]; low-Mach [8 … 256];
  Burgers [32 … 512]; bistable [128 … 2048]; high-q-throughout e.g. N_t 8–40, 16–64, 24–64, 32–128, 48–192.
- **Arms**: base = plain Picard (`base_picard_no_net`); Picard + in-loop NN2 (`inloop_net_Dk_stop_gate_q0p2`:
  net n2_v3_loop1, stop on |D_k|, net only when q_Φ > 0.2); rules g6_20261023 (main set), g7_20261024 (the two
  g7 folders). Comparators (`main_plots_v3.PAIRS`): ARK3, ARK3-NI, SDIRK3, SSPRK3, ETDRK4, EXPRB43, ROS3P, BDF4.
- **Error**: ‖u_N(T) − u(T)‖₂ / ‖u(T)‖₂ over all M grid points, at T only, against a cached Radau reference
  (`evaluate.py` l.11, refcache).
- **Cost**: C_meas = Σ_k n_k π_k / π_f (exact ledger counts × the (family, M) price table; feature builds and
  bookkeeping excluded; net at arithmetic price) and plain wall = median of 3 uninstrumented runs after 1 warm-up.
- **Population**: stable, non-rejected rungs (rejected regime = sub-step fallbacks on more than half the steps).

### 1.4 Plot list (kinds; the full PNG list is the Appendix)

Titles: per-case canvases carry `equation_title(family, params, M)` = the PDE in LaTeX with its parameters and M;
g7 folders use "Step 2: ML increment correction vs plain Picard" + the equation line. Legends name the arms in words.

| 1-D folder (count) | axes | arms | cases |
|---|---|---|---|
| `order_of_accuracy_base_only/base` (10) | error at T vs Δt, log-log | plain Picard | high-q-throughout |
| `order_of_accuracy_vs_base/nn_g6` (10) | same | net arm + plain | high-q-throughout |
| `order_of_accuracy_vs_comparators/nn_g6` (16) | same | net + plain + 8 comparators | groups 1, 5 |
| `cost_vs_error_base_only/base` (10) | C_meas vs error at T (x inverted) | plain | high-q-throughout |
| `cost_vs_error_vs_base/nn_g6` (35) | same; + cross-cell pairs canvas `00_all_...` | net + plain | all high-q cases |
| `cost_vs_error_vs_comparators/nn_g6` (16) | same | net + plain + comparators | groups 1, 5 |
| `cost_vs_M_at_equal_error_vs_comparators/nn_g6` (6) | C_meas / C_meas(comparator) at equal error vs grid M | net, per comparator pair | groups 1, 5 |
| `largest_stable_step_{base_only,vs_base,vs_comparators}` (10/10/20) | Δt_max (largest stable rung), bars | plain / +net / +comparators | |
| `passes_per_step_{base_only,vs_base}` (10/33) | passes per step (start excluded) vs Δt | plain / net + plain | |
| `passes_per_step_vs_q/nn_g6` (2) | passes per step vs measured base q, fit in 1/(1−q) | both arms | cross-cell |
| `fallbacks_vs_base/nn_g6` (33) | steps redone as sub-steps vs Δt | net + plain | |
| `fallbacks_vs_q/nn_g6` (2) | fallbacks vs q | both | cross-cell |
| `net_calls_per_step/nn_g6` (33) | n_NN / n_steps vs Δt | net | |
| `cost_breakdown/nn_g6` (33) | stacked C_c / C_meas per rung, plain (plain bars) vs net (hatched), bookkeeping above 1 in grey | both | |
| `cost_at_equal_error_vs_q/nn_g6` (2) | C_base(e_arm)/C_base and C_arm/C_base vs q + fits | both | cross-cell |
| `iteration_convergence_q_above_one_and_base_fallback/.../convergence_order_one_step` (3) | e_{k+1} vs e_k; e_k vs k | plain, plain map iterated, net, Newton | BL, 3 steps (q>1 reject, 60-cap stall, normal) |
| `.../iteration_convergence_one_step` (3) | e_k, ‖D_k‖, ρ_k, cumulative net calls vs k | plain vs net | same 3 steps |
| `.../iteration_work_per_step` (1) | passes vs largest pass rate; first-attempt fraction; cumulative passes vs t | plain vs net | 70 generalisation cells |
| `.../cost_vs_error_ladder_with_fallback_rungs` (16) | C_meas vs error at T, every rung, fallback / reject markers; ratio at equal error | plain vs net | generalisation + groups 1, 5 |
| `Newton_vs_Piccard_plus_NN2/.../cost_at_equal_error` (12) | cumulative cost C_k vs e_k = ‖u_k − u*‖, f-equivalents and wall | plain, +NN2, Newton | BL, cubic flux, Fisher–KPP cells |
| `.../cost_vs_iteration_number` (12) | C(k) vs k | same | same |
| `.../cost_per_pass` (11) | c_P, c_PN (net forward + excluded feature build), c_N, c_N0 | same | same |

---------------------------------------------------------------------------------------------------------------------

## 2. The 3-D mirror of each kind

All per case (5 cases), PNG only, Δt on the axes, raw units, LaTeX title = the 3-D energy equation with the case's
parameters, captions in CAPTIONS.md, no canvas text, `interpolation='gaussian'` wherever imshow appears (none of
these kinds draws a field). Port = copy of the 1-D plotting functions with sha pins (as c3d did with
breakeven_core), adapted only for the 3-D row fields.

| 1-D kind | 3-D | note |
|---|---|---|
| order_of_accuracy ×3 | YES | comparators = RK3 (+ ARK3 if ruled in) |
| cost_vs_error ×3 + pairs canvas | YES | C_meas from cost3d.cost_fields (the 1-D convention) |
| cost_vs_M_at_equal_error_vs_comparators | **NO as is** | 1-D M = grid size; scope is 64³ only. Option: add the 128³ twins (references exist for H1/Q1a/KHr/TGVL/HOT_128; net untrained at 128³; +~4 GPU-h). Default: skipped, listed. |
| largest_stable_step ×3 | YES | stable = finite end + not rejected regime |
| passes_per_step ×2, fallbacks_vs_base, net_calls_per_step, cost_breakdown | YES | from counters / ledger |
| passes_per_step_vs_q, fallbacks_vs_q, cost_at_equal_error_vs_q | YES, thin | needs the measured plain-Picard q per rung (recorded by the plain run, c3d.Grab scalars); only ~4 high-q rungs in the stable band |
| iteration_convergence (convergence_order, iteration_convergence one step) | YES | one-step replay with the full-Jacobian Newton root u* (c3d machinery: Grab, root starts) on 3 steps: plain 60-cap/slow stall (KHr Δt 5.68e-3), plain rate>1 reject (first rejected step found in the plain run), normal step (KHr Δt 1.92e-3) |
| iteration_work_per_step, cost_vs_error_ladder_with_fallback_rungs | YES | from the full-T steps logs |
| Newton_vs_Picard_plus_NN2 ×3 | YES | c3d.py measure (per step, Picard / Picard + NN2 / Newton from the same start) on the high-q cells, net = the new no-slab weights. Not duplicated if the costing lane's job already measures the same net (question 6). |

Extra (spec §2 records, not a 1-D kind): error vs time per (case, Δt, arm). Recorded; one extra plot kind
`error_vs_time` proposed (question 10).

---------------------------------------------------------------------------------------------------------------------

## 3. Cases, T, Δt ladder

Cases: 64³, UPWIND5 (linear upwind-5), periodic unit box; slab removed. Start = the E31 stored state at t0;
start ramp `ramp1d`; T = t0 + c_end h_RK3. The windows are those of the existing 3-D full-T evaluation
(`nn12_job/code/nnj.py` EVAL_CEND l.68) and, for HOT, the long-window conduction campaign (6200 h_RK3; the s5_run
window of 1600 gives only 4–32 steps).

In-distribution for the net (training families HOT, KH, TGV, whole runs from t = 0):
- KHr, TGVL: seen equation and family, unseen parameter point, and a different START (developed late-time state).
- HOT: same family name; the E31 HOT_64 and the g7 HOT family are described differently (SLIDE_FACTS §5) — to confirm.
- H1, Q1a: OUT of distribution (heater source term in no training family; extreme temperature contrast).

| case | h_RK3 | t0 | c_end | T | M = Δt/h_RK3 (ladder) | Δt (absolute) | high-q (plain Picard, g7, nn12 26 Oct) |
|---|---|---|---|---|---|---|---|
| Kelvin–Helmholtz KHr | 3.8346e-4 | 1.60036 | 400 | 1.75374 | 2.5, 5, 10, 15, 20, 25, 30, 40 | 9.59e-4, 1.92e-3, 3.83e-3, 5.68e-3, 7.67e-3, 9.59e-3, 1.18e-2, 1.53e-2 | Δt 3.83e-3 (7 passes/step), 5.68e-3 (51 passes/step, q ≈ 0.92); Δt ≥ 7.67e-3 every step falls back (acoustic CFL ≥ 0.98) |
| Taylor–Green TGVL | 4.0802e-4 | 1.20000 | 400 | 1.36321 | 2.5, 5, 10, 20, 25, 30, 40, 50 | 1.02e-3, 2.04e-3, 4.08e-3, 8.16e-3, 1.02e-2, 1.26e-2, 1.63e-2, 2.04e-2 | 4.08e-3 (3 passes), 8.16e-3 (28 passes); Δt ≥ 1.02e-2 all fallback |
| strong heater H1 | 1.1149e-5 | 1.10001 | 3393 | 1.13784 | 28.25, 56.5, 113, 170, 226, 300, 400 | 3.15e-4, 6.30e-4, 1.26e-3, 1.89e-3, 2.52e-3, 3.44e-3, 4.73e-3 | none (≤ 2.1 passes/step, no fallback) |
| weak heater Q1a | 9.2677e-5 | 0.60002 | 1010 | 0.69363 | 16.75, 33.5, 67, 100, 134, 200 | 1.56e-3, 3.12e-3, 6.24e-3, 9.36e-3, 1.17e-2, 1.87e-2 | none (≤ 3 passes/step) |
| hot bump HOT | 3.2305e-8 | 0 (ramp4 start) | 6200 | 2.0029e-4 | 16, 50, 100, 200, 400, 800, 1550 | 5.16e-7, 1.62e-6, 3.23e-6, 6.46e-6, 1.25e-5, 2.50e-5, 5.01e-5 | unknown under g7 (no g7 run yet; 1d-rule production ≤ 2 passes/step) |
| RK3 rungs | | | | | KHr, TGVL 0.5, 1, 1.5, 2; H1, Q1a 1, 2, 3; HOT 1, 2 | | |

Δt is rounded to land on T (S5R.rung: N_t = round(c_end / M)), identical in every arm (checked per cell).
Why not the 1-D N_t ladder literally: N_t = 4 … 128 over these windows gives M = c_end / N_t, e.g. KHr 100 … 3.1 —
five of seven rungs sit in the all-fallback band above acoustic CFL ~0.9. The nnj ladders already span
accurate → high-q → fallback, which is what the 1-D ladders do (question 1).

---------------------------------------------------------------------------------------------------------------------

## 4. Arms and wiring

Same start (case.u0 at t0), same Δt, same window, same rules, same price table, same code commit for every arm.
Records per (case, Δt, arm): error vs time and at T, f count, C_meas, plain wall (median of timed repeats, cold run
and compile apart), C_features_excluded (own column), passes per step, rejections, fallbacks, retries, q statistics
(per-pass |d_k|, secants), net calls, blow-up (status + t of the first non-finite state, runtime guard).

1. **Plain Picard (g7 + NaN guard)** — `nnj.run_arm(case, M, "base", {})` (`nn12_job/code/nnj.py` l.449–505) with
   `nnj.scheme` (l.142–148: `RULES_G7` + warm start on); rules `integrators/scheme/rhem3.py` l.240 (`RULES_G7`);
   NaN guard l.232–236 + reject `rate_nonfinite` l.1527–1529; accepted-state guard l.840–848, sub-step guard l.892–893;
   pass loop `_passes_g7` l.1546. Stop cost: every pass of every attempt, retries and sub-step fallbacks are on the
   ledger (`sch.led`), so they are paid.
2. **Picard + in-loop NN2 (new weights)** — the same path with `pass_net` = the net:
   `c3d_gaps.g7eval --arm g7picard --net DIR --expect-sha 66884ca4…` (`cost_like_1d/code/c3d_gaps.py` l.50–90),
   net loader `c3d.load_net` (`cost_like_1d/code/c3d.py` l.359–375: manifest complete, sha256 prefix match →
   Refused), net pass `rhem3._nn2_corr` l.1437. DIR = `/orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/n2_v3_3d_picard_loop1_noslab/`;
   the job verifies the full sha 66884ca4ca914d2aad492d2f3e87594ad220c2d5e7d9d7f5b70ce8b571fc15ab at start and STOPS on mismatch.
3. **Comparators** — the reference-schemes folder `integrators/baseline/`:
   - `rk3.py` — SSP RK3 (Shu–Osher; = the 1-D SSPRK3). Runner `s5_run.run_rk3` (`experiments/S5_3d/code/s5_run.py` l.350). RUN.
   - `ark3.py` — ARS(3,4,3), linearly implicit in heat (= the 1-D ARK3). Runner `s5_run.run_ark3` (l.376).
     **Built, NOT run on ORCD** (ruling). Existing pre-ruling ARK3 rows exist (nn12 26 Oct: KHr/TGVL Δt 1.92e-3, 3.83e-3 /
     2.04e-3, 4.08e-3; H1 4 rungs; Q1a 3 rungs; cam 25 Oct: HOT) — plotted only if Sanaa allows, marked "earlier run" (question 4).
   - full-Jacobian Newton — `rhem3.onestep_full_nk` / `fixed_point_full_nk` (l.1039): a per-STEP method (as the
     1-D Newton-vs-Picard set), not a full-T arm. Used in the one-step replays (§2).
   - `strang.py` — corrected Strang split (needs the `rhs/jaxfluids_split.py` adapter; no S5 runner). Not run (no runner; question 4b).
   - `sbdf2.py` — predictor of the retired E-form; `enright2.py` — 1-D dense small systems only. Not comparators in 3-D.
   - Not present in 3-D: ARK3-NI, SDIRK3, ETDRK4, EXPRB43, ROS3P, BDF4.
4. **Reference for errors** — E31 RK3 at h_RK3/4 (`s5_run.Case.ref_state/err` l.117–133; files `h4_<c>.npy`).
   Own error |h/4 − h/8| at T: H1 6.5e-8, Q1a 5.3e-7; HOT refchk e_ref 2.0e-12 (c = 6200); KHr, TGVL: no h/8 file at
   c = 400, own error not known (question 9). Norm = the scheme's field-weighted norm (`R31.err_at`); the raw relative
   l2 over all 5·64³ entries is recorded beside it (question 3).
   **FLAG (lesson 3):** on H1 and Q1a every method converges at order ~1, including RK3 against its own reference
   (H1 RK3 Δt = 1, 2, 3 h_RK3: 2.1e-7, 4.3e-7, 6.5e-7; refchk p < 0). Order plots on the heaters would show a
   first-order component of unknown origin. Must be explained before any order verdict on H1/Q1a (question 8).

---------------------------------------------------------------------------------------------------------------------

## 5. Code, output tree, fetch

- Code folder (this folder): `experiments/S5_3d/fullT_group_meeting_plots_3d/` on a new branch
  `fulltd3d-group-meeting-20261031` in a new worktree `<session scratchpad>/wt_fullT3d`, base = merge of
  0b61de15 (no-slab lane) and 0d9076d3 (cost lane; disjoint files, checked). Files: `code/ft3d.py` (driver: thin
  wrapper over nnj / c3d_gaps / s5_run / c3d, no scheme code), `code/ft3d_plots.py` (port of arm_plots /
  high_q_curves / itconv_plots / breakeven_plots kinds), `code/ft3d_stamp.py`, `code/test_ft3d.py`,
  `ft3d.slurm`, `code/ft3d_stages.sh`, `LOG.md`, `CAPTIONS` written by the plot stage.
- ORCD code: `/home/sanaamz/s5_trees/<commit>/` with a sha stamp of every file.
- ORCD results: `$MAIN/experiments/S5_3d/fullT_group_meeting_plots_3d/run_<YYYYMMDD>/`
  (`$MAIN = /home/sanaamz/Stable_implicit_ML_augmented_time_integration_scheme`, as every S5 campaign):
  ```
  json/cells/<arm>/<case>_M<tag>.json        arm in plain_picard | picard_inloop_nn2 | rk3 (| ark3_earlier)
  json/replay/<case>_dt<tag>_step<k>.json    one-step replays (iteration convergence, Newton vs Picard + NN2)
  json/prices/  csv/  md/  log/  status/
  png/fullT_3d_group_meeting/
     1_plain_Picard_vs_Picard_plus_inloop_NN2/<kind>/<arm folder>/<case words>.png
         base_only kinds → plain_Picard/ ; vs_base, net_calls, fallbacks, cost_breakdown → Picard_plus_inloop_NN2/
         all_cases_vs_q/<kind>/Picard_plus_inloop_NN2/all_rungs_all_cases.png
         iteration_convergence_q_above_one_and_base_fallback/<sub>/...
     2_Picard_plus_inloop_NN2_vs_3D_comparators/<kind>/Picard_plus_inloop_NN2/<case words>.png
         Newton_vs_Picard_plus_NN2/<kind>/<case words>__dt<tag>.png
     every kind folder: CAPTIONS.md
  ```
- Laptop fetch (png, md, json, csv, log only):
  `C:/Users/mouza/Downloads/qg-closure/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/fullT_group_meeting_plots_3d/run_<YYYYMMDD>/`.

---------------------------------------------------------------------------------------------------------------------

## 6. The job (ONE, spec v2)

`ft3d.slurm`: `-p mit_preemptable --requeue --signal=B:USR1@900 --gres=gpu:l40s:1 --exclude=node3006 -c 8
--mem=128G --time=24:00:00`. L40S because every price table is L40S. Every stage resumable (finished cells skipped).

| stage | content | estimate (from nn12 26 Oct log + cam walls) |
|---|---|---|
| S0 | sha of weights (STOP on mismatch), tree stamp check, price extras (new net key, feat[pass_channels_g7], dL_apply) | 0.3 h |
| S1 | per case (one process each): RK3 rungs, plain Picard rungs, Picard + NN2 rungs; cold run records errors vs time, q, first non-finite; 2 timed repeats | KHr 0.5 h, TGVL 0.35 h, H1 0.15 h, Q1a 0.1 h, HOT 0.4 h, contexts 0.25 h → 1.8 h |
| S2 | one-step replays: 3 iteration-convergence steps + Newton-vs-Picard on ~4 high-q cells × 4 steps (≈ 5 min/step) | 1.5 h |
| S3 | tables + all plots (CPU in the same allocation) | 0.3 h |
| total | | ≈ 4 h wall, ≈ 4 GPU-h; memory peak a few GB at 64³ (128G requested, as c3d_reuse) |

Well under 48 h. One slot of the 5-job cap.

---------------------------------------------------------------------------------------------------------------------

## 7. Open questions for Sanaa

1. Δt ladder: the nnj ladders above (spanning accurate → high-q → fallback), or the literal 1-D N_t ladder
   (mostly all-fallback in 3-D)?
2. Windows: nnj's (KHr/TGVL 400, H1 3393, Q1a 1010 h_RK3) and HOT 6200, or the shorter s5_run windows (200/200/904/670/1600)?
3. Error norm on canvases: the 3-D field-weighted scheme norm (as every 3-D campaign) or the 1-D relative l2?
4. ARK3: show the earlier (pre-ruling) ARK3 rows, marked, or leave ARK3 out? 4b. Strang split: wire a runner or skip?
5. Plain Picard: rerun (same code, prices and error-vs-time as the net arm; planned) or reuse the 26 Oct rows?
6. Newton vs Picard + NN2: measured in this job with the no-slab net, or taken from the costing lane's job (which net does it use)?
7. cost-vs-grid plot: skip (planned) or add the 128³ twins (+~4 GPU-h, net untrained at 128³)?
8. Heaters: first-order error for every method incl. RK3 vs its reference — investigate before order plots are shown?
9. KHr/TGVL: reference own error at T = 400 h_RK3 unknown — accept, or compute h/8 at T?
10. Add an error-vs-time plot kind (not in the 1-D set)?
11. Is the E31 HOT_64 case a point of the g7 HOT training family (in-distribution)?
12. Warm start 'on' in the solver guess (nnj path) for all arms, while the net's training records ran with it off — OK?

---------------------------------------------------------------------------------------------------------------------

## 8. Supervisor rulings (31 Oct; Sanaa: no approval wait) — they OVERRIDE the sections above

1. Δt ladder = the nnj ladders (section 3). 2. Windows = the nnj windows; hot bump 6200 h_RK3.
3. Both norms recorded; plots in the 1-D relative l2 (captions say so).
4. ARK3 out entirely (no earlier rows either); no Strang runner. Comparators drawn: RK3 only.
5. Plain Picard rerun in this job (same code and rules as the net arm).
6. Newton vs Picard + NN2: NOT measured here; the costing lane (cost3d-like-1d, no-slab net 66884ca4…) produces it;
   its folder `2_Picard_plus_inloop_NN2_vs_3D_comparators/Newton_vs_Picard_plus_NN2/` holds a CAPTIONS.md note only.
   Same for the e_k panel and the convergence-order figure of the iteration-convergence kinds (they need the step root u*).
7. No 128³ / cost-vs-grid-size kind.
8. Heater order ≈ 1 for every method: known cause (JAX-Fluids evaluates the forcing once per step at t_n and reuses it in
   every RK stage; exact only for constant sources). Not investigated; stated in every heater caption.
9. KH / TGV reference error: computed in the job (stage `ref8`: RK3 at h_RK3/4 and /8 from the start state, ≈ 3 min,
   ≪ 1 GPU-h); reported as |h/4 − h/8|; the own h/4 run is checked against the stored h/4 file (if not reproduced, the
   caption says the stored reference error stays unknown).
10. Error vs time: added (`error_vs_time`, `error_vs_time_vs_comparators`).
11. Hot bump vs the HOT training family — determined from the code: **NOT a point of the family.** E31 HOT_64
    (TRAINING_SPEC_nets_3d.md "Hot conduction bump", source E8b_order_diagnosis/code/e8b_gpu2.py:393-464): Q1a gas and κ,
    T = T_bg(1 + 3 e^{−r²/(2σ²)}), T_bg = 0.392556, σ = 6 dx, p = 6e-4 uniform, from t = 0. g7 HOT family
    (ml3d/g7/families.py l.27-29, 82-85): T = 1 + A e^{−r²/(2σ²)}, A ∈ [2, 10], σ ∈ [0.05, 0.11], p = 0.6, κ0 from
    R ∈ [0.3, 300], μ = 2.1e-7. Same bump shape (A = 3, σ = 0.094 inside the ranges), but a different gas state
    (pressure 1000× lower, temperature scale 0.39, the heater gas's κ0) → out of distribution.
12. Warm start OFF in both Picard arms (ft3d.warm_start_off; every row checked).

Δt / T / cases unchanged from section 3. Job: section 6, without ARK3 and without the one-step replays (−1.5 h):
≈ 2.5 h wall, ≈ 2.5 GPU-h, one L40S, 128 G requested (a few GB used at 64³).

---------------------------------------------------------------------------------------------------------------------

## Appendix — every PNG of the 1-D folder (relative to group_meeting_plots/)

`./Newton_vs_Piccard_plus_NN2/run_2026-10-29_2350_rules_g7_20261024/cost_at_equal_error/`
- Buckley-Leverett__M1024__dt0p04167.png
- Buckley-Leverett__M1024__dt0p0625.png
- Buckley-Leverett__M256__dt0p007812.png
- Buckley-Leverett__M256__dt0p03125.png
- Buckley-Leverett__M256__dt0p04167.png
- Buckley-Leverett__M256__dt0p0625.png
- Fisher-KPP__M1024__dt0p08333.png
- Fisher-KPP__M256__dt0p08333.png
- cubic_flux__M1024__dt0p04375.png
- cubic_flux__M1024__dt0p0875.png
- cubic_flux__M256__dt0p05833.png
- cubic_flux__M256__dt0p0875.png

`./Newton_vs_Piccard_plus_NN2/run_2026-10-29_2350_rules_g7_20261024/cost_per_pass/`
- Buckley-Leverett__M1024__dt0p0625.png
- Buckley-Leverett__M256__dt0p007812.png
- Buckley-Leverett__M256__dt0p03125.png
- Buckley-Leverett__M256__dt0p04167.png
- Buckley-Leverett__M256__dt0p0625.png
- Fisher-KPP__M1024__dt0p08333.png
- Fisher-KPP__M256__dt0p08333.png
- cubic_flux__M1024__dt0p04375.png
- cubic_flux__M1024__dt0p0875.png
- cubic_flux__M256__dt0p05833.png
- cubic_flux__M256__dt0p0875.png

`./Newton_vs_Piccard_plus_NN2/run_2026-10-29_2350_rules_g7_20261024/cost_vs_iteration_number/`
- Buckley-Leverett__M1024__dt0p04167.png
- Buckley-Leverett__M1024__dt0p0625.png
- Buckley-Leverett__M256__dt0p007812.png
- Buckley-Leverett__M256__dt0p03125.png
- Buckley-Leverett__M256__dt0p04167.png
- Buckley-Leverett__M256__dt0p0625.png
- Fisher-KPP__M1024__dt0p08333.png
- Fisher-KPP__M256__dt0p08333.png
- cubic_flux__M1024__dt0p04375.png
- cubic_flux__M1024__dt0p0875.png
- cubic_flux__M256__dt0p05833.png
- cubic_flux__M256__dt0p0875.png

`./cost_at_equal_error_vs_q/nn_g6/`
- 00_all_cases_all_rungs__highq_throughout.png
- 00_all_selected_high_q_cells__fullT_groups1and5.png

`./cost_breakdown/nn_g6/`
- bistable_burgers_two_front_start__M1024__Nt48-192.png
- bistable_burgers_two_front_start__M256__Nt48-192.png
- bistable_burgers_two_front_start_more_diffusive__M1024__Nt32-128.png
- buckley_leverett__M1024__Nt4-128__fullT_groups1and5.png
- buckley_leverett__M256__Nt4-128__fullT_groups1and5.png
- buckley_leverett_dense_step_ladder__M1024__Nt8-40__highq_throughout.png
- buckley_leverett_dense_step_ladder__M256__Nt8-40__highq_throughout.png
- buckley_leverett_longer_time_window_T0p5__M1024__Nt16-64.png
- buckley_leverett_low_diffusion_sharp_fronts__M1024__Nt24-64.png
- burgers_steep_shock__M1024__Nt24-64.png
- burgers_steep_shock__M512__Nt24-64.png
- cubic_flux_transport__M1024__Nt4-128.png
- cubic_flux_transport__M256__Nt6-128.png
- fisher_kpp__M1024__Nt6-128.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M1024__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M2048__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M512__Nt32-256.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M1024__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M2048__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M256__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M512__Nt128-2048.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M2048__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M256__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M512__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M1024__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M2048__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M256__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M512__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__M1024__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__M1024__Nt16-256.png
- zeldovich_combustion__M1024__Nt8-128.png
- zeldovich_combustion__M256__Nt8-128.png
- zeldovich_stiff_reaction_control__M256__Nt16-48.png

`./cost_vs_M_at_equal_error_vs_comparators/nn_g6/`
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__Mall.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__Mall.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__Mall.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__Mall.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__Mall.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__Mall.png

`./cost_vs_error_base_only/base/`
- bistable_burgers_two_front_start__M1024__Nt48-192.png
- bistable_burgers_two_front_start__M256__Nt48-192.png
- bistable_burgers_two_front_start_more_diffusive__M1024__Nt48-128.png
- buckley_leverett_dense_step_ladder__M1024__Nt8-40__highq_throughout.png
- buckley_leverett_dense_step_ladder__M256__Nt8-40__highq_throughout.png
- buckley_leverett_longer_time_window_T0p5__M1024__Nt16-64.png
- buckley_leverett_low_diffusion_sharp_fronts__M1024__Nt24-64.png
- burgers_steep_shock__M1024__Nt24-64.png
- burgers_steep_shock__M512__Nt24-64.png
- zeldovich_stiff_reaction_control__M256__Nt16-48.png

`./cost_vs_error_vs_base/nn_g6/`
- 00_all_cases_all_rungs__highq_throughout.png
- 00_all_selected_high_q_cells__fullT_groups1and5.png
- bistable_burgers_two_front_start__M1024__Nt48-192.png
- bistable_burgers_two_front_start__M256__Nt48-192.png
- bistable_burgers_two_front_start_more_diffusive__M1024__Nt32-128.png
- buckley_leverett__M1024__Nt4-128__fullT_groups1and5.png
- buckley_leverett__M256__Nt4-128__fullT_groups1and5.png
- buckley_leverett_dense_step_ladder__M1024__Nt8-40__highq_throughout.png
- buckley_leverett_dense_step_ladder__M256__Nt8-40__highq_throughout.png
- buckley_leverett_longer_time_window_T0p5__M1024__Nt16-64.png
- buckley_leverett_low_diffusion_sharp_fronts__M1024__Nt24-64.png
- burgers_steep_shock__M1024__Nt24-64.png
- burgers_steep_shock__M512__Nt24-64.png
- cubic_flux_transport__M1024__Nt4-128.png
- cubic_flux_transport__M256__Nt6-128.png
- fisher_kpp__M1024__Nt6-128.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M1024__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M2048__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M512__Nt32-256.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M1024__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M2048__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M256__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M512__Nt128-2048.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M2048__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M256__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M512__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M1024__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M2048__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M256__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M512__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__M1024__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__M1024__Nt16-256.png
- zeldovich_combustion__M1024__Nt8-128.png
- zeldovich_combustion__M256__Nt8-128.png
- zeldovich_stiff_reaction_control__M256__Nt16-48.png

`./cost_vs_error_vs_comparators/nn_g6/`
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M1024__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M2048__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M512__Nt32-256.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M1024__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M2048__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M256__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M512__Nt128-2048.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M2048__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M256__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M512__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M1024__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M2048__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M256__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M512__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__M1024__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__M1024__Nt16-256.png

`./fallbacks_vs_base/nn_g6/`
- bistable_burgers_two_front_start__M1024__Nt48-192.png
- bistable_burgers_two_front_start__M256__Nt48-192.png
- bistable_burgers_two_front_start_more_diffusive__M1024__Nt32-128.png
- buckley_leverett__M1024__Nt4-128__fullT_groups1and5.png
- buckley_leverett__M256__Nt4-128__fullT_groups1and5.png
- buckley_leverett_dense_step_ladder__M1024__Nt8-40__highq_throughout.png
- buckley_leverett_dense_step_ladder__M256__Nt8-40__highq_throughout.png
- buckley_leverett_longer_time_window_T0p5__M1024__Nt16-64.png
- buckley_leverett_low_diffusion_sharp_fronts__M1024__Nt24-64.png
- burgers_steep_shock__M1024__Nt24-64.png
- burgers_steep_shock__M512__Nt24-64.png
- cubic_flux_transport__M1024__Nt4-128.png
- cubic_flux_transport__M256__Nt6-128.png
- fisher_kpp__M1024__Nt6-128.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M1024__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M2048__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M512__Nt32-256.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M1024__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M2048__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M256__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M512__Nt128-2048.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M2048__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M256__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M512__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M1024__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M2048__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M256__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M512__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__M1024__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__M1024__Nt16-256.png
- zeldovich_combustion__M1024__Nt8-128.png
- zeldovich_combustion__M256__Nt8-128.png
- zeldovich_stiff_reaction_control__M256__Nt16-48.png

`./fallbacks_vs_q/nn_g6/`
- 00_all_cases_all_rungs__highq_throughout.png
- 00_all_selected_high_q_cells__fullT_groups1and5.png

`./iteration_convergence_q_above_one_and_base_fallback/inloop_net_Dk_stop_gate_q0p2/run_2026-10-28_0342_rules_g7_20261024/convergence_order_one_step/`
- captions.txt
- contrast__GBL_Nt32.png
- rho_gt1__GBLhiM_Nt6.png
- stall__GBL_Nt8.png

`./iteration_convergence_q_above_one_and_base_fallback/inloop_net_Dk_stop_gate_q0p2/run_2026-10-28_0342_rules_g7_20261024/cost_vs_error_ladder_with_fallback_rungs/`
- Buckley_Leverett_M1024.png
- Buckley_Leverett_M256.png
- Burgers_M2048.png
- Fisher_KPP_M1024.png
- Fisher_KPP_M256.png
- Zeldovich_M1024.png
- Zeldovich_M256.png
- advection_M1024.png
- advection_M2048.png
- advection_M512.png
- captions.txt
- cubic_flux_M1024.png
- cubic_flux_M256.png
- low_Mach_M1024_n0.7.png
- low_Mach_M1024_n1.png
- low_Mach_M512_n0.7.png
- low_Mach_M512_n1.png

`./iteration_convergence_q_above_one_and_base_fallback/inloop_net_Dk_stop_gate_q0p2/run_2026-10-28_0342_rules_g7_20261024/iteration_convergence_one_step/`
- captions.txt
- contrast__GBL_Nt32.png
- rho_gt1__GBLhiM_Nt6.png
- stall__GBL_Nt8.png

`./iteration_convergence_q_above_one_and_base_fallback/inloop_net_Dk_stop_gate_q0p2/run_2026-10-28_0342_rules_g7_20261024/iteration_work_per_step/`
- captions.txt
- iteration_work_all_generalisation_cells.png

`./largest_stable_step_base_only/base/`
- bistable_burgers_two_front_start__M1024__Nt48-192.png
- bistable_burgers_two_front_start__M256__Nt48-192.png
- bistable_burgers_two_front_start_more_diffusive__M1024__Nt48-128.png
- buckley_leverett_dense_step_ladder__M1024__Nt8-40__highq_throughout.png
- buckley_leverett_dense_step_ladder__M256__Nt8-40__highq_throughout.png
- buckley_leverett_longer_time_window_T0p5__M1024__Nt16-64.png
- buckley_leverett_low_diffusion_sharp_fronts__M1024__Nt24-64.png
- burgers_steep_shock__M1024__Nt24-64.png
- burgers_steep_shock__M512__Nt24-64.png
- zeldovich_stiff_reaction_control__M256__Nt16-48.png

`./largest_stable_step_vs_base/nn_g6/`
- bistable_burgers_two_front_start__M1024__Nt48-192.png
- bistable_burgers_two_front_start__M256__Nt48-192.png
- bistable_burgers_two_front_start_more_diffusive__M1024__Nt32-128.png
- buckley_leverett_dense_step_ladder__M1024__Nt8-40__highq_throughout.png
- buckley_leverett_dense_step_ladder__M256__Nt8-40__highq_throughout.png
- buckley_leverett_longer_time_window_T0p5__M1024__Nt16-64.png
- buckley_leverett_low_diffusion_sharp_fronts__M1024__Nt24-64.png
- burgers_steep_shock__M1024__Nt24-64.png
- burgers_steep_shock__M512__Nt24-64.png
- zeldovich_stiff_reaction_control__M256__Nt16-48.png

`./largest_stable_step_vs_comparators/nn_g6/`
- buckley_leverett__M1024__Nt4-128__fullT_groups1and5.png
- cubic_flux_transport__M1024__Nt4-128.png
- fisher_kpp__M1024__Nt6-128.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M1024__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M2048__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M512__Nt32-256.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M1024__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M2048__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M256__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M512__Nt128-2048.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M2048__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M256__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M512__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M1024__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M2048__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M256__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M512__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__M1024__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__M1024__Nt16-256.png
- zeldovich_combustion__M1024__Nt8-128.png

`./net_calls_per_step/nn_g6/`
- bistable_burgers_two_front_start__M1024__Nt48-192.png
- bistable_burgers_two_front_start__M256__Nt48-192.png
- bistable_burgers_two_front_start_more_diffusive__M1024__Nt32-128.png
- buckley_leverett__M1024__Nt4-128__fullT_groups1and5.png
- buckley_leverett__M256__Nt4-128__fullT_groups1and5.png
- buckley_leverett_dense_step_ladder__M1024__Nt8-40__highq_throughout.png
- buckley_leverett_dense_step_ladder__M256__Nt8-40__highq_throughout.png
- buckley_leverett_longer_time_window_T0p5__M1024__Nt16-64.png
- buckley_leverett_low_diffusion_sharp_fronts__M1024__Nt24-64.png
- burgers_steep_shock__M1024__Nt24-64.png
- burgers_steep_shock__M512__Nt24-64.png
- cubic_flux_transport__M1024__Nt4-128.png
- cubic_flux_transport__M256__Nt6-128.png
- fisher_kpp__M1024__Nt6-128.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M1024__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M2048__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M512__Nt32-256.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M1024__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M2048__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M256__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M512__Nt128-2048.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M2048__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M256__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M512__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M1024__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M2048__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M256__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M512__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__M1024__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__M1024__Nt16-256.png
- zeldovich_combustion__M1024__Nt8-128.png
- zeldovich_combustion__M256__Nt8-128.png
- zeldovich_stiff_reaction_control__M256__Nt16-48.png

`./order_of_accuracy_base_only/base/`
- bistable_burgers_two_front_start__M1024__Nt48-192.png
- bistable_burgers_two_front_start__M256__Nt48-192.png
- bistable_burgers_two_front_start_more_diffusive__M1024__Nt48-128.png
- buckley_leverett_dense_step_ladder__M1024__Nt8-40__highq_throughout.png
- buckley_leverett_dense_step_ladder__M256__Nt8-40__highq_throughout.png
- buckley_leverett_longer_time_window_T0p5__M1024__Nt16-64.png
- buckley_leverett_low_diffusion_sharp_fronts__M1024__Nt24-64.png
- burgers_steep_shock__M1024__Nt24-64.png
- burgers_steep_shock__M512__Nt24-64.png
- zeldovich_stiff_reaction_control__M256__Nt16-48.png

`./order_of_accuracy_vs_base/nn_g6/`
- bistable_burgers_two_front_start__M1024__Nt48-192.png
- bistable_burgers_two_front_start__M256__Nt48-192.png
- bistable_burgers_two_front_start_more_diffusive__M1024__Nt32-128.png
- buckley_leverett_dense_step_ladder__M1024__Nt8-40__highq_throughout.png
- buckley_leverett_dense_step_ladder__M256__Nt8-40__highq_throughout.png
- buckley_leverett_longer_time_window_T0p5__M1024__Nt16-64.png
- buckley_leverett_low_diffusion_sharp_fronts__M1024__Nt24-64.png
- burgers_steep_shock__M1024__Nt24-64.png
- burgers_steep_shock__M512__Nt24-64.png
- zeldovich_stiff_reaction_control__M256__Nt16-48.png

`./order_of_accuracy_vs_comparators/nn_g6/`
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M1024__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M2048__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M512__Nt32-256.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M1024__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M2048__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M256__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M512__Nt128-2048.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M2048__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M256__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M512__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M1024__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M2048__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M256__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M512__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__M1024__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__M1024__Nt16-256.png

`./passes_per_step_base_only/base/`
- bistable_burgers_two_front_start__M1024__Nt48-192.png
- bistable_burgers_two_front_start__M256__Nt48-192.png
- bistable_burgers_two_front_start_more_diffusive__M1024__Nt48-128.png
- buckley_leverett_dense_step_ladder__M1024__Nt8-40__highq_throughout.png
- buckley_leverett_dense_step_ladder__M256__Nt8-40__highq_throughout.png
- buckley_leverett_longer_time_window_T0p5__M1024__Nt16-64.png
- buckley_leverett_low_diffusion_sharp_fronts__M1024__Nt24-64.png
- burgers_steep_shock__M1024__Nt24-64.png
- burgers_steep_shock__M512__Nt24-64.png
- zeldovich_stiff_reaction_control__M256__Nt16-48.png

`./passes_per_step_vs_base/nn_g6/`
- bistable_burgers_two_front_start__M1024__Nt48-192.png
- bistable_burgers_two_front_start__M256__Nt48-192.png
- bistable_burgers_two_front_start_more_diffusive__M1024__Nt32-128.png
- buckley_leverett__M1024__Nt4-128__fullT_groups1and5.png
- buckley_leverett__M256__Nt4-128__fullT_groups1and5.png
- buckley_leverett_dense_step_ladder__M1024__Nt8-40__highq_throughout.png
- buckley_leverett_dense_step_ladder__M256__Nt8-40__highq_throughout.png
- buckley_leverett_longer_time_window_T0p5__M1024__Nt16-64.png
- buckley_leverett_low_diffusion_sharp_fronts__M1024__Nt24-64.png
- burgers_steep_shock__M1024__Nt24-64.png
- burgers_steep_shock__M512__Nt24-64.png
- cubic_flux_transport__M1024__Nt4-128.png
- cubic_flux_transport__M256__Nt6-128.png
- fisher_kpp__M1024__Nt6-128.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M1024__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M2048__Nt32-256.png
- test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3__M512__Nt32-256.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M1024__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M2048__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M256__Nt128-2048.png
- test_group_1__bistable__r_5__a_1p35__eps_0p04__kappa0_0p04__n_exp_1__M512__Nt128-2048.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M2048__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M256__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_0__M512__Nt32-512.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M1024__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M2048__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M256__Nt16-256.png
- test_group_1__burgers__case_sindecay__mean_2p2__amp_1p1__kappa0_0p15__n_exp_1__M512__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_0p7__M1024__Nt16-256.png
- test_group_5__lowmach__S_10__kappa0_0p02__n_exp_1__M1024__Nt16-256.png
- zeldovich_combustion__M1024__Nt8-128.png
- zeldovich_combustion__M256__Nt8-128.png
- zeldovich_stiff_reaction_control__M256__Nt16-48.png

`./passes_per_step_vs_q/nn_g6/`
- 00_all_cases_all_rungs__highq_throughout.png
- 00_all_selected_high_q_cells__fullT_groups1and5.png
