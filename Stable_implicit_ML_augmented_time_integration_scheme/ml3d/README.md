# ml3d — the 3-D ML lane (JAX + Flax)

This package holds the 3-D versions of the 1-D ML codes:
- the features;
- the nets;
- the data lane;
- the trainers;
- the splits and the leak audit;
- the net price hook.

The 3-D scheme it works with is `integrators/scheme/rhem3.py` (the three-step scheme), run through `integrators/scheme/march3.py`.

The framework is JAX with Flax **linen** (flax 0.12.9 in the ORCD environment) and optax. Linen keeps the parameters as a plain tree of arrays, so a weights file is a pickle of numpy arrays and its manifest can be read without jax. No module here imports jax when it is imported, so everything imports on the laptop. Every jax-dependent test skips there and runs in the ORCD GPU job (`integrators/tests/gpu/rhem3_3d.slurm`, stage 4).

The folder names are short (`ml3d/v3`, `ml3d/v2`) because Windows has a path-length limit on the laptop. The table below maps every 1-D module to its 3-D module one to one.

## 1-D → 3-D map

1-D root: `HighOrderIntegration/` (HOI). Under "v3" the 1-D path is `ml/Step1_NoML_Step2_NNcorrection_Step3_NNest/`.

| 1-D module · function | 3-D module · function | what changes |
|---|---|---|
| v3 `features.py` · `pass_channels` | `features3d.py` · `pass_channels` (+ `pass_scales`, `n2_target`) | Every scale is taken per field (5 fields). There are 17 field channels: dup, the previous dup and u − uₙ for each of the 5 fields, plus κ and the speed. The 4 constants go to the net through FiLM instead of as constant channels. σΔt = h max κ Σ_d 4/Δx_d². The Courant number is C = h max(speed)/min Δx. The full-field scales are stored, so a channel built on a crop equals the run-time channel on the same cells |
| v3 `features.py` · `spectral_estimate`, `est_features` | `features3d.py` · `spectral_estimate`, `band_shares`, `est_features` | The 9 scalars are unchanged. FFTs are 3-D (rfftn). The spectral filter acts on the energy field only; the other fields get the constant EW_ω(0)/E(0). Norms use the run's field weights. The three bands are spherical shells. The 1-D quirk (E₃ pair inside e_spec) is kept, see D-B1 |
| `ml/features.py` · `pred_channels3`, `quintic_u`, `hermite_u` | `features3d.py` · `pred_channels3` (+ `pred_scales`, `p1_target`), `quintic_u`, `hermite_u` | 32 field channels (6 for each of the 5 fields, plus κ and the speed). The 3 constants become 7 (log₁₀(s_Q/s) per field) and go through FiLM |
| `equations/*` · `diffusivity`, convection speed | `fields3d.py` · `Fields.kappa` (κ(T)/(ρ c_v)), `Fields.speed` (\|velocity\| + c) | Both are built from the case context (`e6_core.ScalarAny`: γ, R, c_v, κ(T), the clamp), with a numpy fallback |
| v3 `models.py` · `ConvNet`, `MLP`, `build`, `save_net`, `load_net`, `is_v3_model`, `infer`; `ml/models_jax.py` · `arch`, `macs`, `measured_macs` | `models3d.py` · `Conv3dNet` (full \| separable), `MLP`, `build`, `save_net`, `load_net`, `is_3d_model`, `Net3D.infer`, `layer_spec`, `macs_per_point`, `macs_from_params`, `mac_table` | The convolutions are periodic 3-D with dilations and FiLM. MACs per cell are exact and cross-checked against the parameter tree. Weights and the forward pass are float32; inputs and outputs are float64 |
| `ml/models_jax.py` · `fit`, `ResumeMismatch`, `NonFiniteLoss`, `data_digest`, state files; `train_estimator_jax.resume_setup` | `fit3d.py` · `fit`, `ResumeMismatch`, `NonFiniteLoss`, `data_digest`, `resume_setup`, `group_by_shape` | Adam with coupled L2 (optax). Epoch schedules: `step3` (v3), `drop80` (v2), `cosine`, `constant`. Per-sample weights (v3). True resume |
| v3 `train.py` · `build_n2`, `_consts_n2`, `fit`, `band_table`, `train_n2`, `build_n3`, `train_n3` | `v3/train.py` · `build_n2`, `consts_n2`, (`fit3d.fit`), `band_table`, `train_n2`, `build_n3`, `train_n3` | Each sample is one 32³ crop. Records with floor_bad are left out. The manifest has the 1-D field set plus framework, variant, FiLM and receptive field |
| v3 `data.py` · `generate_setting`, `generate`, `load_passes`, `load_steps`, `count`, `code_hash`, `BASE_OPTS`, `PASS_KEYS`, `RECORD_KEYS`, `TRACE_KEYS` | `v3/data.py` · `generate_run`, `generate`, `count`, `code_hash`, `BASE_OPTS`; `v3/train.py` · `load_passes`, `load_steps`; `io3d.py` · the key tuples | Records are appended as memmaps as the run goes. Pass records are stored as float32 crops (8 × 32³), and dup_prev is rebuilt from the previous pass. Fields are kept on 1 step in 5, and passes on the first 10 steps then 1 in 4. The floor flag is set, and the run is resumable |
| `io/records.py` · `write_records`, `read_records` | `io3d.py` · `RunWriter`, `RunReader`, `crop`, `random_origins`, `runs`, `is_finished`, `clear_run` | One raw .bin file per key and a meta.json |
| `ml/training/train_predictor_jax.py` · `load_groups`, `main` (+ `train_predictor.build`) | `v2/train_pred.py` · `build_p1`, `main` | Trained on crops of full-field channels; the target is the data lane's tight u₁ |
| `ml/training/train_estimator_jax.py` · `main` | `v2/train_est.py` · `main` (= `v3.train.train_n3` with the v2 constants) | The same 9 features and target |
| `ml/training/splits.py` · `settings`, `labels`, `physics_labels`, `test_settings`, `make_equation`, `size` | `splits3d.py` · `settings`, `labels`, `physics_labels`, `test_settings`, `setting`, `runs_of`, `size` | Labels are cases (case, κ₀, N, M) instead of equation families |
| `ml/validation/leak_audit.py` · `audit`, on-disk scan; `train_estimator_jax.leak_check` | `leak3d.py` · `audit`, `audit_on_disk`, `check_training` | As in 1-D |
| v3 `evaluate.py` (a-priori / in-loop parts) | `v3/evaluate.py` · `apriori_n2`, `apriori_n3`, `apriori_p1`, `inloop`, `run_arm`, `write` | Per (case, N, rung) tables, never pooled: the band table and the Newton gain of the pass net, e_ML/e_sharp, the predictor gain against the quintic and against the recorded predictor, and the nets in the loop against the scheme without nets (err_vs_base, passes, counts) |
| v3 `training_artefacts.py`, `benchmark/perf_plots.py` (first port) | `plots3d.py` · `plot_history`, `plot_band_table`, `plot_network_inputs_n2`, `plot_field_views`, `plot_inloop`, `all_plots` | 3-D mid-plane slices and axis means; 'Step N:' LaTeX titles; no code names; gaussian imshow; seismic only for signed fields; captions in md; PNG-only folders |
| (laptop test bed, no 1-D twin) | `toy3d.py` (synthetic 3-D gas with the problem interface), `laptop.py` (16³ problem factories: JAX-Fluids `ctx16` contexts and the toy), `e2e16.py` (the 16³ end-to-end wiring run) | Wiring only, never a reported number |
| `benchmark/perf_plots.py` (comparator rows) | `perf3d.py` · `load_rows`, `perf_table`, `fig_E`, `fig_M`, `fig_order`, `fig_D`, `make`; `v3/arms.py` · `run` (the ML arms as S5 rows: same case, reference, cell() measurement and file schema as experiments/S5_3d/code/s5_run.py) | The 1-D main plot set (see 'Performance plots' below): cost (C_meas; C_adj for the ML variants) only, the three ML variants against RK3 and ARK3. One table per case, never pooled |
| (no 1-D twin) | `ctxguard.py` · `fresh_context_caches`, `assert_caches_current` | Guard against the production adapter's per-mode kernel cache: it empties the cache whenever a new case context is built in the same process. Test: `tests/test_ctxguard.py` |
| job scripts | `jobs/ml3d_lane.slurm` (one bundled, resumable GPU job, stages data / train / apriori / loopdata / train_loop / inloop / arms, `DRYRUN=1`), `jobs/ml3d_plots.slurm` (CPU, env_plots: the lane plots and the performance plots), `jobs/make_sha.sh` (writes the sha gate list) | LF only; `bash -n` passes; experiments/S5_3d/code/dryrun_jobs.py passes; not launched |
| `benchmark/group.price_arm_nets`, `benchmark/prices.py` net / feature rows | `nnprice.py` · `price_callables` (the hook `integrators/tools/prices3d.py` calls), `price_calls`, `write_rows`, `COLUMNS` | Keys are `nn[<name>]` and `feat[<builder>]`. Each call ends with `block_until_ready`. Protocol: 1 warm-up, then 11 timings × 3 interleaved rounds |

## Net sizes (numbers from `python -B -m ml3d.models3d`)

MAC per cell counts the convolutions only. "FiLM/smp" is counted once per sample. RF is the receptive field in cells per axis.

| net | arch | variant | MAC/cell | FiLM MAC/sample | params | RF |
|---|---|---|---|---|---|---|
| N₂ (17 → 5, 4 constants) | dil4 (4,4,4; dilations 1,2,4,8) | full 3×3×3 | 3240 | 168 | 3450 | 31 |
| N₂ | dil4 | separable | 1080 | 168 | 1290 | 31 |
| N₂ | dil2t (2,2; dilations 1,4,8) | full | 1296 | 104 | 1426 | 27 |
| N₂ | dil2t | separable | 432 | 104 | 562 | 27 |
| P₁ (32 → 5, 7 constants) | small (4,4) | full | 4428 | 160 | 4622 | 7 |
| P₁ | small | separable | 1476 | 160 | 1670 | 7 |
| N₃ | MLP 9-16-16-1 | – | 416 | – | 449 | – |

## Decisions for Sanaa (recommendation first)

- **D-B1, the spectral-estimate quirk.** The 1-D v3 `spectral_estimate` uses the rHEM₂(E₃) pair, E = [1, −11/16, 5/24, −1/32] and EW_ω = 7/48. The bound e_bound uses the rHEM₃ value EW_ω(0) = 0.3. Recommendation: keep `poly='as_1d'` for the one-to-one port. The option `poly='q23'` uses the rHEM₃ Padé(2,3) pair instead.
- **D-B2, the data-lane L.** The data lane runs with `L_at='iterate'`, as the 1-D records were generated. The 3-D production rule is `L_at='pred'`, and each refresh of L costs a few f in 3-D. Recommendation: keep `iterate` for the first data, then compare against `pred` in the data pilot.
- **D-B3, the rungs.** Four rungs per setting are proposed in `splits3d.CASES`, all inside the E31 ladders. They need confirming.
- **D-B4, the missing context builder.** The Taylor–Green, Kelvin–Helmholtz, slab and hot-spot settings come from P3/P1 case folders. Nothing in the integrators package can build their context yet, so the generator refuses them with a message. The 64³ strong heater has to be built first.
- **D-B5, the constants.** The predictor's constants are 7 (log₁₀(s_Q/s) per field) instead of 1, and the pass net's constants enter through FiLM, not as constant channels. Recommendation: keep both (FiLM saves about 20 % of the MACs, plan §2.9).
- **D-B6, ported only on request.** These 1-D round-2 options were not ported: the predictor's regime features, its yscaled and hinge variants, the estimator's asymmetric loss, and the size sweep.
- **D-B7, the floor rule.** The fixed-point floor is the error left in u*. A pass is excluded from the targets when that floor exceeds 1e-3·θ·e_prev (the plan's D10 rule) OR when it exceeds 1e-3·q·|δu_k| (a new per-pass rule: the floor must be small next to the pass's own target size). Default `--floor-rule both`. On the 16³ test bed the plan's rule alone flags whole steps whose e_prev is tiny, and the per-pass rule removes the last passes of every loop, where δu_k is at the floor.
- **D-B8, accepting an unconverged data step.** By default the data lane accepts a tight loop that ends at the scheme's pass cap without converging (the 1-D rule). The switch `--fail-unconverged` (default OFF) fails such a step instead (StepFail, then dt is halved and the run restarts; test `test_fail_unconverged_switch`). Numbers on 16³ Taylor–Green, κ₀ = 0.025, rung 2:
  - In the e2e process, after the κ₀ = 0.05 context, the loop diverged (rate 1.08, 59 passes, floor 6e-4). This was the cross-context cache artefact below.
  - In a clean process: 0 unconverged steps out of 2, and 12 pass rows, both with L at every iterate and with L at the predictor. With the 1-D measured-rate options: n_J 321 (333 under the 3-D predicted-rate rule) and n_f 27. Re-forming L at every iterate costs 21 L builds against 10.
  - Recommendation: keep OFF (1-D parity), with the switch available.
- **D-B9, the q fed to the pass net on pass 0.** The trainer takes q from the record's `rate`; on pass 0 that is the carried min(1, crate_p), as in 1-D. At run time the scheme feeds `q_in`, the last measured secant rate. `--q-source rate|q_in` sets the trainer's source. Default `rate` (1-D parity). `q_in` exists only in records made with a net in the loop; on other rows it falls back to `rate`, and those rows are counted.
- **D-B10, the data lane's base options.** These are now the 1-D options in full: `fallback='measured'` and `newton_switch=False` (Agent A's review) on top of `stop_bound='exact'`, `picard_rate=0.9` and `L_at='iterate'`. All are recorded in meta.json and can be overridden with `--fallback`, `--newton-switch` and `--L-at`.

## Cross-context kernel cache (found 2026-10-22, guarded)

`integrators/rhs/jaxfluids_heat.L3D` caches its compiled energy-row kernels by mode only. The cached kernels close over the heat residual of the FIRST case context built in the process. `x3_heatpc._JK` is keyed by the grid spacing only. A second context in the same process therefore solves the first context's (I − gΔtL). This was measured on 16³ Taylor–Green, κ₀ = 0.025, rung 2, after the κ₀ = 0.05 context:
- base: passes [0, 2] instead of [0, 4];
- predictor arm: deviation from base 3.3e-2 instead of 3.6e-8 (alone in its process);
- with both guards off: 2.7e-2.

The adapter is not edited (identity contract). Two defences:
- every data, in-loop and arms run gets its own process;
- `ctxguard.fresh_context_caches` empties the caches when a new context is built, and `assert_caches_current` checks after the run that every cached kernel belongs to the current context.

`tests/test_ctxguard.py` runs the same case three ways: alone, after a different context with the guard on (identical to alone: same passes, 0.0 relative), and after a different context with the guards off (passes [0, 2], deviation 2.7e-2). Agent A guards the S5 driver the same way (`experiments/S5_3d/code/kcache.py`).

## Scope and splits (Sanaa's binding ruling, 2026-10-22)

Only six cases are trained or validated on: H1, Q1a, HOT, TGVL, KHr and SLABprm, linear weights (upwind-5; the WENO paths stay in the code but are unused), all training at 64³. Each run covers the case's reference window (`splits3d.CEND`) and lands exactly on T.

Default design `sanaa_1022` (whole cases held out):

| split | cases (grid) | window (h_RK3 units) | stored |
|---|---|---|---|
| train | KHr, SLABprm, H1 (64³) | 400, 400, 3393 | fields + passes |
| val | HOT (64³) | 31000 (the transient; env `ML3D_HOT_CEND` overrides) | fields + passes |
| test `T_case` | Q1a, TGVL (64³) | 1010, 600 | fields + passes |
| test `T_res` | H1, TGVL (128³) | 13500, 1200 | a-priori metrics only: step scalars + `steps_log.jsonl`, no fields |

- The 128³ references: E31 `REF__H1_128` (to c = 13500, the full H1_64 window) and `REF__TGV128` (to c = 1200 = the first half of the TGVL_64 window). h_RK3(64) = 4 h_RK3(128), so the 128³ rungs are 4 × the 64³ rungs (the same physical Δt); rungs with fewer than 4 steps in the window are dropped and recorded (`rungs_dropped`).
- Test runs write under the data folder `test/` (`splits3d.folder`); the readers pick each group's own run labels.
- Leak audit (`leak3d.audit`): physics labels (case, κ0, N) of train / val / every test group are pairwise disjoint. H1 at 64³ (train) and H1 at 128³ (`T_res`) are the same physics on another grid: the audit prints them as a **resolution-test pair** (allowed, intended), not a leak (`leak3d.resolution_pairs`).
- Other designs stay selectable with `ML3D_SPLIT_DESIGN`, none by default: `six_case` (env-configured: `ML3D_VAL_CASES`, `ML3D_TEST128`), `six_rung` (rung split, run-level audit), `e31`, `p3kappa`.

## Training on full periodic fields (no crops)

The pass net and the predictor train on the full 64³ periodic fields. One sample is one pass row or one saved step, built from its record when its batch is drawn (`lazy3d.py`). Circular padding then wraps over the true period, exactly as at run time.

A wrap-padded crop is not periodic. On it the net's output differs from the full-field output on the same cells (`tests/test_full3d.py`: up to 6.4, and still 3.5 at the crop centre). `lazy3d.assert_full` refuses any record that is not the run's full (N, N, N) grid. `io3d` keeps its crop helpers for diagnostics only.

## Saved inputs per net (written by `v3/data.py` on the saved steps)

Every array is full-grid float32. Differences from u_n (`du`, `dstar`, `d_*`) are formed in float64 before the cast. Scalars are float64.

| net | input / target | saved as | where it comes from |
|---|---|---|---|
| pass net (step 2) | δu_k, the Picard increment | pass `dup` (5×N³) | `record_passes` of the scheme |
| | δu_(k−1) | rebuilt from the previous pass row's `dup` | the same |
| | u^(k) − u_n | pass `du` | scheme iterate − u_n |
| | κ(u^(k)) | pass `kappa` (N³) | `Fields.kappa` at the iterate |
| | speed(u^(k)) | pass `vel` (N³) | `Fields.speed` at the iterate (what the net sees) |
| | h, dx, q (`rate`, `q_in`) | pass scalars | the scheme |
| | full-field scales s_d, s_u, max κ, max speed, raw constants | pass `sd`, `su`, `kmax`, `vmax`, `craw` | `features3d.pass_scales` |
| | target u* − u^(k) − δu_k | pass `dstar` and `dup` | the tight fixed point u* |
| | also kept: u^(k), the applied δ, the net's correction, bound, θ·e_prev, floor flags | pass `u`, `delta`, `corr` (in-loop runs only), scalars | the scheme |
| estimator (step 3) and v2 estimator | α (the ALPHA3 combination) | step `alpha` | the scheme record |
| | κ(u_n), h, dx, weights w | step `kappa`, scalars, meta `fields.w` | the scheme and `Fields` |
| | the 9 features (computed in-run) | step `feats` | `features3d.est_features` |
| | target e_sharp / e_bound | step `e_sharp`, `e_bound` | the scheme's exact estimate and its bound |
| predictor (step 1) and v2 predictor | u_(n−2) − u_n, u_(n−1) − u_n | step `d_uq`, `d_um` | scheme history − u_n |
| | f_(n−2), f_(n−1), f_n | step `fq`, `fm`, `fn` | scheme history |
| | κ(u_n), speed(u_n), h, dx | step `kappa`, `vel`, scalars | `Fields` |
| | scales s, s_Q, x_max | step `s`, `sQ`, `xmax` | `features3d.pred_scales` |
| | target u_(n+1) − u_n | step `d_u1` | the tight fixed point |
| | the scheme's own predictor | step `d_uP` | the recorded rational predictor |
| | also kept: u_n, (Jf)_n, (Jf)_(n+1) | step `un`, `upp`, `Jf1` | the scheme |

## Save tree (V:/PLAN_3D_SAVE_TREE.md)

Pool root `ML3D_POOL` = `/orcd/pool/005/sanaamz/ml3d`:

```
data/training_data_20261022/<train|val|test|train_loop|val_loop>/<case>/<run_label>/
    passes/<key>.npy      pass rows, full fields float32: u, du, dstar, dup, delta, (corr); kappa, vel  (standard .npy)
    passes/scalars.npz    per pass: t, k, rate, q, q_in, bound, thr = theta e_prev, refresh flags, floor flags, scales, ...
    steps/<key>.npy       saved-step fields float32: un, d_um, d_uq, d_uP, d_u1, fn, fm, fq, alpha, upp, Jf1; kappa, vel
    steps/scalars.npz     per accepted step (every step): e_sharp, e_bound, e_spec, the 9 features, scales, stop data, field_row
    steps_log.jsonl       every step, the shared section-2.1 log (ml3d/stepslog.py; the probe writes the same columns)
    trace.npz             the pass trace of the stop rule
    meta.json             setting, rung (planned / effective M), options (rules 1d), counters, ledger, save choice, floors, sha
models/nets_20261022/<model name>/{weights.pkl, manifest.json, state/}    state/ = the per-epoch resume state, removed when final
results/apriori_20261022/<case>/N<size>/{json,md}
results/inloop_20261022/<arm>/<case>/{json,md}     the in-loop table and the S5-style arm rows (+ _runs/: per-run resume files)
results/plots/{training_20261022/<model>, fields_20261022/<case>, performance_20261022/<case>}/{png,md}
```
Logs: `ml3d/jobs/logs/<campaign>/` (the lane job under `training_data_20261022`, each stage also into its campaign's folder).

`steps_log.jsonl` columns (`stepslog.COLUMNS`, then the data lane's `quarter, spooled, spool_size`): t, dt, step_index, npass, q (every pass), q_med, band, e_est, e_bound, nsubfb, nLrefresh, Lrefresh_at, n_floor_bad, n_floor_pass_bad, substep_fallback, wall_s (GPU-synced), n_solves, gmres_its (= V-cycles), gmres_its_max, solve_kind, res_true_max, min_rho, min_p, min_E, acfl, drift_mass, drift_mom (3), drift_E, pred_err, stop_margin. Cheap logs only: no reference file is read, no reference error, no residual history (Sanaa 2026-10-22).

## Save selection and storage

- Default (Sanaa 2026-10-22): `--save-select strat:16` (also `--save-spacing strat:16`): the 16 saves are chosen on the fly (`v3/stratsave.py`). Quotas: 4 per time quarter, one per contraction-rate band ([0, .01), [.01, .1), [.1, .4), [.4, 1] by the step's median pass rate), saves at least Nt/(2K) steps apart, a disk spool of at most 4 candidates per (quarter, band). At each quarter's end the slots go round-robin from the rarest band; an empty band's slot goes to the nearest band (higher-q neighbour first), then by time spacing. Runs with Nt − 3 ≤ K save every step. meta.json `save_select` records the per-cell counts, the band coverage, every fill and any shortfall.
- `--save-spacing even:16` stays selectable: 16 steps evenly over [t0, T], all passes of each.

Sizes at 64³ float32: one pass row 28.3 MB (33.6 MB in-loop, + corr); one saved step's fields 59.8 MB. Estimated passes per step (tight to 1e-12): H1 5, Q1a 6, HOT 4, TGVL 10, KHr 10, SLABprm 8. Saves per run = min(16, Nt − 3).

| split | case | rungs M | saves per run | base | in-loop |
|---|---|---|---|---|---|
| train | KHr | 1, 2, 5, 10, 20, 30 | 16 ×5, 10 | 30.1 GB | 34.8 GB |
| train | SLABprm | 1, 2, 5, 10, 20 | 16 ×5 | 22.4 GB | 25.7 GB |
| train | H1 | 3, 28, 113, 226, 452, 754 | 16, 16, 16, 12, 5, 1 | 13.0 GB | 14.7 GB |
| **train** | | | | **65.5 GB** | **75.1 GB** |
| **val** | HOT (31000) | 3, 100, 500, 1000, 2000, 2450 | 16 ×4, 13, 10 | **14.7 GB** | **16.5 GB** |
| test T_case | Q1a | 3, 17, 67, 134 | 16, 16, 12, 5 | 11.0 GB | – |
| test T_case | TGVL | 1, 2, 5, 10, 20, 40 | 16 ×5, 12 | 30.8 GB | – |
| **test T_case** | | | | **41.8 GB** | |
| **test T_res** | H1, TGVL (128³) | 4 × the 64³ rungs | metrics only | **≈ 0** (scalars, logs) | |
| **all** | | | | **121.9 GB** | **91.6 GB** (train + val) |

The rungs are the current defaults (pre-probe); with `ML3D_RUNGS` overrides the totals scale with the number of runs.

## Launch and resume

Every stage of `jobs/ml3d_lane.slurm` is resume-safe; resubmit THE SAME command after a kill or time-out:

The job follows the separate-tree pattern of `experiments/S5_3d/s5_probe.slurm`: the code runs from `S5_CODE_ROOT` (a tree deployed by `experiments/S5_3d/deploy.sh --dest s5_trees/<short>`; default the main tree), while the python env, the E31 code and references, the logs and the price outputs are the main tree's, and the bulk data / nets / results are on the pool.

```
mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/ml3d/jobs/logs/{training_data,nets,step_profile,apriori,inloop}_20261022
cd $HOME/s5_trees/<short>/Stable_implicit_ML_augmented_time_integration_scheme
sbatch --export=ALL,S5_CODE_ROOT=$PWD,STAGES=data ml3d/jobs/ml3d_lane.slurm                     # data only
sbatch --export=ALL,S5_CODE_ROOT=$PWD,STAGES="train price apriori" ml3d/jobs/ml3d_lane.slurm
sbatch --export=ALL,S5_CODE_ROOT=$PWD,STAGES="loopdata train_loop price inloop arms" ml3d/jobs/ml3d_lane.slurm
```
`DATA_SPLITS="train val"` (default `train val T_case T_res`) limits the data stage to some groups; `ARMS` (default `rhem3_N3,rhem3_N2N3,rhem3_N2loopN3`, the three ML variants) the arms stage.

- **Data:** finished runs are skipped; an unfinished run folder is cleared and redone.
- **Training:** true resume from each trainer's per-epoch state (`<model>/state/train_state.pkl`; a finished model has a complete manifest and no state/, and is skipped).
- **In-loop evaluation and arms:** completed runs or arms are skipped. Results live in the stable save tree (`$ML3D_RESULTS`, default `<pool>/results`).
- **Price stage:** `PRICE_CLI` is Agent A's trained-net price command.
- **The in-loop arm** (`rhem3_N2loop`, `--n2loop`) loads the model retrained on base + `<split>_loop` records (manifest `data.loop` true). A base model there is refused, and every row records the manifests it loaded.

## Scheme settings of every run (ruling 4, refined 2026-10-22)

The data lane, the in-loop evaluation and every arm run the 1-D data lane's rules exactly: `RHEM3(..., rules='1d')` with the march start `ramp1d`. In detail:
- rational predictor, and the first step uses the embedded estimate at the predictor;
- L is re-formed at every Picard iterate, with the slow-rate L refresh (at most 3);
- NO Newton anywhere;
- a pass loop that does not contract triggers the 1-D substep fallback: the macro step is redone as one-step substeps h/16 … h/2 and leaves no records, nsubfb is counted, e_prev is reset, there is no halving, and the run keeps its rung;
- the ramp start with three levels;
- picard_rate 0.9, stop rule 'exact', θ 0.1, pass_tight 1e-12.

The single source is `schemeopts.base_opts()`. Every meta.json and every row records `scheme_opts`, `newton_mode` and the 1-D counters (`counters_1d`: substep fallbacks, L refreshes, Newton switches, which must be 0). If a run nevertheless halves Δt (another option set), meta.json records `rung_planned`, `rung_actual` and `run_label_actual`. The folder keeps the planned label as the resume key.

Rungs: the defaults are the two S5 rungs per case. Env `ML3D_RUNGS='H1:1,2,56.5,113;TGVL:1,3,5,10,20;…'` overrides them per case. Sanaa: the data rungs should span M ≈ 1–3 up through the two-step limits and beyond, with the values taken from the stability-probe job.

## Performance plots (`perf3d.py`; the 1-D plot set)

The same figures as HOI `benchmark/perf_plots.py`, per case under `results/plots/performance_20261022/<case>/{png,md}`:
- **F-E:** cost against the error at T (one line per scheme over its stable, non-rejected rungs). Cost only, no wall figure (Sanaa 2026-10-22).
- **F-M:** the cost to reach |e| = 1e-3, 1e-6, 1e-8 (columns) against the grid N (the 1-D 'M' is the grid), one figure per case family in the folder of its coarsest grid.
- **order:** the error at T against dt, with the observed order p in the legend (the 1-D fit: stable rungs with 10 × floor ≤ err ≤ 1e-2, at least 3).
- **F-D:** the largest stable dt and the dt reaching each error level against the stiffness σ, per family and grid, in `max_dt_<flows|heaters>_N<N>/`.
  - σ is the row's `sigma`, else σ_eff = C_RK3 / h_RK3.
  - dt_max is the largest stable rung of the ladder (rejected-regime rungs included, as the 1-D v3 arms).

Cost currency: C_adj = Cmeas − C_start − C_refresh (Agent A's `cost3d` fields) for the three-step scheme and its nets; Cmeas for the comparators.

Colours:
- SANAA + NN3 red, SANAA + NN2 + NN3 (out-of-loop training) blue, SANAA + NN2 + NN3 (in-loop training) green.
- SSP-RK3 and ARK3 in the 1-D colours.
- Only these five series are drawn: no exact-scheme series and no other arm (`perf3d.PLOT_SCHEMES`).

Titles: 'Step 5: …' plus the case's equation. Arms `rhem3_N2N3` and `rhem3_N2loopN3` (`v3/arms.py`) produce the two NN2 + NN3 variants.
