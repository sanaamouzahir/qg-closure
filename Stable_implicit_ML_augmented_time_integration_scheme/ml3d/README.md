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
| `benchmark/perf_plots.py` (comparator rows) | `perf3d.py` · `load_rows`, `perf_table`, `fig_err_vs`, `make`; `v3/arms.py` · `run` (the ML arms as S5 rows: same case, reference, cell() measurement and file schema as experiments/S5_3d/code/s5_run.py) | Error at T against f, against the plain wall and against Cmeas once the rows carry it. One table per case, never pooled. The comparators are dashed, the three-step scheme is black and the ML arms are in colour |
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
