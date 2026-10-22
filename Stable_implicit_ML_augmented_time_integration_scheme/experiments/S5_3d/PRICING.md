# How the 3-D lane prices a run (the 1-D rule)

**During a simulation, nothing is timed for the cost.** Every scheme only COUNTS the calls of each component in its ledger (`integrators/tools/ledger3d.py`). This holds for:
- the three-step scheme;
- RK3;
- ARK3;
- the two-step control;
- the ML arms.

**The cost of a run** is

  T_model = Σ_k n_k π_k (seconds),   Cmeas = T_model / π_f (in units of one right-hand-side evaluation f),

where n_k is the counted number of calls of component k and π_k is its measured price. So the cost does not depend on node load or on other jobs running at the same time. The wall (one warm-up run, then the median of three) is reported beside the cost, and never used as the cost. The coverage T_model / wall is printed as a consistency check.

**Prices are measured component by component.** Each component is timed BY ITSELF on the GPU, at a fixed realistic state of the case (the reference in the middle of the window). Every timing is one warm call, then three interleaved rounds of eleven calls; every timer waits for the device. One table is measured per (case, grid N, GPU model) (`integrators/tools/prices3d.py`). A run is priced only with a table of its own GPU model.

| component | key | priced as |
|---|---|---|
| right-hand side, exact tangent, Hessian product, heat Jacobian applied | `f`, `jv`, `hv`, `L_apply` | one call |
| forming L at a new point | `L_form[3d]` | one call (without the shift set-ups) |
| set-up of a new shift (γ, Δt) on a new L | `solve_setup_r`, `solve_setup_c` | one set-up, timed on fresh L objects |
| one GMRES iteration of (I − γΔtL)⁻¹ (one V-cycle, one operator application, its orthogonalisation) | `gmres_it_r`, `gmres_it_c` | per iteration (see below) |
| per-solve overhead (right side, energy-row reduction, final true residual) | `solve_r`, `solve_c` | per solve (see below) |
| vector operations of the state size 5N³ | `axpy`, `scale`, `norm`, `dot`, `vop` | one operation |
| 3-D real FFT of an N³ field | `rfft3[N]` | one transform |
| κ/(ρc_v) and \|u\|+c fields | `kappa`, `speed` | one field |
| the inputs of the pass net, the estimator and the predictor | `feat[pass_channels]`, `feat[est_features]`, `feat[pred_channels3]` | one build, on fields already computed (the fields have their own keys: nothing is priced twice) |
| one forward pass of a trained net | `nn[<manifest name>]` | one call, the trained net loaded from its manifest |

**Shifted solves.** A solve's cost grows with its number of GMRES iterations k.
- The price measurement times converged solves at several Δt, which give different k, and fits t = a + b·k. Then b is the price of one iteration and a the per-solve overhead.
- In a run, the ledger counts every solve (`solve_*`), its measured iterations (`gmres_it_*`) and every set-up of a new shift (`solve_setup_*`). So the measured iteration count enters the cost exactly, with no rescaling.
- The V-cycle count (`vcycle_*`) equals the GMRES iterations. It is kept as information only, never priced.

**RK3** is counted per component, per stage: three f, five `axpy` and two `scale` per step. The jitted step runs as one fused kernel. Its cost is still the sum of these components × their prices, and its fused wall is reported apart.

**Coverage preflight.** The re-pricing refuses any row that has a counted key without a price. Every priced row shows its coverage T_model / wall; a coverage outside 0.8–1.25 is flagged in the table.

**Key-coverage machine test** (`integrators/tests/test_price_keys3d.py`). It checks, on every scheme path (three-step with its options and with nets, ARK3, RK3):
- every key it charges is priced;
- solves are priced per iteration and no rescaling exists;
- the feature prices contain no κ / speed evaluation, and every κ / speed evaluation of a run is a charged key.

**Trained nets.** Their prices are measured AFTER training, by the price stage below. It appends one `nn[<manifest name>]` row per net, the exact key the arms charge, to the case's table measured on the same GPU model:

    python -B experiments/S5_3d/code/s5_cost.py netprices --case TGVL_64,KHr_64,SLABprm_64,Q1a_64,H1_64,HOT_64 --models-root $ML3D_MODELS --out experiments/S5_3d

`--out` (alias `--root`) is the `experiments/S5_3d` folder; the rows go into the 64³ tables `prices/step_profile_20261022/<case>/N64/csv/`. A key the table already holds is skipped (resume-safe; `--replace` re-measures); a net not yet trained is skipped and reported; a table measured on another GPU model is refused. One python process per case.

**What each price table's json holds** (`prices/<campaign>/<case>/N<size>/json/`, beside the csv):
- every raw timing: 3 rounds × 11 synchronised calls per key (`timings.raw_s`), the calls per batch, n, min, max, the quartiles and the IQR;
- the state the prices were measured on: case, N, t, shape and the sha256 of its float64 bytes (and, for a scaling table, whether it is Fourier-resampled and how many cells were clipped);
- per shifted solve kind: the fit coefficients a (overhead) and b (per iteration), the rule used, and per fit point (Δt multiple) the GMRES iterations, the true residual, the raw timings, the fitted time and the relative residual;
- provenance: node, platform, time, Slurm job, sha256 of the pricing code; appended net rows add an `appended` entry.

The scaling table gives, per component, the least-squares exponent p of t ∝ (N³)^p over every N and its rms residual (in decades). The re-pricing json gives the coverage T_model / wall and its flag per re-priced run. All of this is cheap: the timings are taken anyway, and only kept.

**Folders** (rule `<what>/<campaign>/<sub>`, campaign `step_profile_20261022`, under `experiments/S5_3d/`):
- `prices/step_profile_20261022/<case>/N<size>/{csv,json}`: the table, and its json (every row with the raw round medians, the solve fits, and the provenance: node, GPU, time, Slurm job, sha256 of the pricing code);
- `tables/step_profile_20261022/scaling/{md,csv}`, `plots/step_profile_20261022/scaling/{png,md}`;
- `costs/step_profile_20261022/recost/{md,json}`, `profiles/step_profile_20261022/<case>/{json,md}`, `logs/step_profile_20261022/`.

**Scaling.** `s5_cost.py scaling --case <64³ case> --N 32,64,128` measures the same components on the case's mid-window state at 64³ and Fourier-resampled to 32³ and 128³ (one price table per N, label `<case>_scaling`). `s5_cost.py scaling-report` then writes the table `tables/step_profile_20261022/scaling/md/SCALING_TABLE.md` (and `.csv`): per case and component, the time per call and t/t_f at each N, plus the exponent p in t ∝ (N³)^p. It also writes one PNG, `plots/step_profile_20261022/scaling/png/component_scaling.png` (per component the median over the cases, their range as a band), with its caption in `plots/step_profile_20261022/scaling/md/captions.md`.
