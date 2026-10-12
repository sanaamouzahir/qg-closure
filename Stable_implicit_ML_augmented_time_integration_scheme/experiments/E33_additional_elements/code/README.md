# E33 code: arms as add-ons to the E31 runner

Prepared on 2026-10-12 against E33 spec version 1.1 and E31 spec version 2.2. Nothing here has run on a GPU yet. E33 starts only after Sanaa confirms E31 Stage 3.

The E31 runner `experiments/E31_lock_scheme/code/e31_run.py` is **imported, never edited**. Each arm reaches the scheme through a name that the runner looks up at call time. The drift check (`python e33_run.py --selftest`, and `TestDrift` in the tests) fails if lane R renames or bypasses one of those names. **No runner hook is needed.**

## Files

| file | what it is |
|---|---|
| `e33_arms.py` | pure Python. The switch registry, the T8 combiner (`parse_arms`) and the stop-rule factories (T2a, T2b–T2d with the shadow). It also holds the chord-rebuild class (T3a), the f(u⁰) capture (T4a), the predictor wrapper (T4a/T4b), the T1 instrument class, the generic Arnoldi–Ritz routine, the limiter-mask and HLLC counters, and the code that saves and restores the heat-preconditioner counters. |
| `e33_ledger.py` | pure Python, run offline on the step records. It builds the per-pass rows, the mechanism-ledger classifier, the band-records check and the mask-constancy check. It also holds the T8 identity check, the T2 shadow statistic and the T1 tables. |
| `e33_run.py` | the driver. It imports `e31_run`, installs the base in the same order as `E31.run_entry`, installs the arms, runs `E31.march` or `E31.one_step`, and writes the entries to `E33/results/<lane>/`. |
| `test_e33.py` | the laptop unit tests (CPU, numpy, no jax): `python -m unittest test_e33 -v` (27 tests). |

## Arm → switch → test

Every switch is off by default. The entry id names the switches that are on (`E33|<arms>|<case>|x<M>|<mode>`). Every entry records the full switch set with its parameters (`row.e33.switch_record`). Every step records which switches fired (`e33_fired`).

| arm | the one change (spec) | how the switch acts | proof that switch off = base | proof of the change |
|---|---|---|---|---|
| T1 | instrumented base, diagnostics only | `make_t1_class` is put outermost on the step class. For every counted f call it records limiter faces limited, newly limited and released since the previous f call, the pressure-limiter count, and (iterate to iterate) the same on the `res_base` calls. On K it also records the HLLC selection-code changes. For every pass it records GCRO claimed vs true linear residual. At pass 1 of the first scheme step it runs a 40-vector Arnoldi on M⁻¹A and records the Ritz extremes. The diagnostic f calls go through `fdiag` or `o1_frozen` capture, never into `n_f`. The time is added to `t_diag` and subtracted from the wall. The heat-preconditioner counters are restored after the Arnoldi run. | `TestStepArms.test_off_returns_same_object` | `test_t1_instruments`: one record per counted f call, categories and pass indices right, Ritz computed exactly once at pass 1, `nf` identical to the bare class. `test_arnoldi`: matches the full eigenvalues, and the extremes at m = 40. `test_mask_stats`. |
| T2a | stall2g off; divergence guard kept | `make_t2a_rule` = the guarded rule, plus the divergence guard copied verbatim, with no deferral. It counts the passes where stall2g would have deferred; those are its fires. | `TestT2Rules.test_t2a`: decisions and logs identical to the stall2g rule on sequences with no would-be deferral | the stall sequence fails at pass 2 with `FAIL_floor_gt_1e-3`. `test_divergence_guard_verbatim` checks the copied guard. |
| T2b | after pass 1 accept if ‖G1‖ ≤ 1e-2‖G0‖ | `make_onepass_rule(..., "T2b")` over the stall2g rule; clause `T2b_onepass_G` | `test_onepass_no_fire_is_base` | `test_onepass_fire` |
| T2c / T2d | after pass 1 accept if d̂2 = d1‖G1‖/‖G0‖ ≤ {0.1, 0.05}·e_est | same factory; e_est is the raw estimate E1 uses at that iterate; clause `T2c_onepass_dhat` / `T2d_onepass_dhat` | same | `test_onepass_fire` (the boundary: 0.1 fires, 0.05 does not) |
| T2 shadow | ‖δ2‖/e_est on a 10 % sample of the fired steps | Taken on the 1st, 11th, 21st … fired step. Pass 2 is rerun on a separate step object built from the same inputs, with `SHADOW` on (pass 1 never accepts, pass 2 does). A pass-1 identity flag is recorded. The shadow's f, wall, heat counters and stall2g counters are restored or never charged. | n/a (it runs only after a fire) | `test_shadow`, `TestDriver.test_t2_shadow_sampling` (sampled at fires 1 and 11, heat-counter capture restored) |
| T3a | chord rebuilt every pass (kept space cleared; item 3 off on H) | `make_rebuild_class`: E12 `StepRB` copied verbatim, plus `geval_extrap`, which records the chord point when item 5 forms the pass-0 residual. Items (1, 5) on H. `E31.CV["H"] = 2`, because there are now 2 f per Krylov vector. Same as the base on K (the driver records "identical to base"). | `test_off_returns_same_object`; on K, `apply_class_arms` returns the same S | `test_rebuild_verbatim_e12`; `test_t3_items_and_rebuild`: a rebuild at every pass, the first at u⁰, kept space cleared, no extra f |
| T3b | chord frozen, item 3 off (H only) | items (1, 5) and `CV["H"] = 2`; class unchanged. Same as the base on S and K. | same | `test_t3_items_and_rebuild`, `TestDriver.test_switch_installs` |
| T4a | restart from u⁰ = u_n if f(u^P) is non-finite (logged) | `make_fu0_class` records whether f(u⁰) is finite. `run_one_step33` reruns the step with `PRED.force_un` when the stop is `nonfinite_before_solve` and f(u^P) was non-finite. The failed attempt's f and wall are charged to the step, and the f-count law is checked on the restarted step plus that overhead. The restart writes a log line. Same as the base on the hot bump. | `TestDriver.test_switch_installs` (the original predictor is called) | `test_t4a_restart_and_flaw` |
| T4b | u⁰ = u_n on every step | the predictor wrapper returns u_n. It copies the hot-bump path of `e16_gpu.pred16` arm ii. | `TestDriver.test_off_identity` (the same predictor object) | `test_switch_installs` |
| T7 | h_ramp = 32 | `E31.H_RAMP = 32.0` (read by `ramp_sizes` at call time). Same as the base where K = 1 under both (M ≤ 16). | `test_off_identity` | `test_switch_installs` (M = 120: sizes 30, 30, 60), `test_ramp_sizes_match_runner` |
| T8 | combination; no fire → base bit for bit | `parse_arms("T2c+T3a+T4a")`. The alternatives T2b/T2c/T2d, T3a/T3b and T4a/T4b are refused together; T1 runs alone. `--identity <E33 id>` compares the cell step by step with the E31 base cell on G0, every ‖G_k‖, passes, inner iterations, clause, n_f, e_est and error, and also on the end-state sha256 where both cells carry one. | `test_switches_default_off_and_parse`, `TestDriver.test_off_identity` (every numerics object is unchanged, and `run_one_step` returns the original tuple) | `TestLedger.test_identity_and_fired` |

The mechanism ledger, the band records and the mask constancy are tested in `TestLedger.test_classifier`, `test_band_and_mask` and `test_tables_and_rows`. The ledger was also smoke-read on a real E31 record: weak heater 10× fails at step 198, on the floor clause. It is reported as unclassified because the mask data is missing, as expected without T1.

## Running (GPU jobs only; lanes and the coordinator, after E31 Stage 3)

```
python e33_run.py --plan T2c                 # E33 ids over the E31 queues' OURS/ONE cells (n/a and =base listed as comments)
python e33_run.py --entry "E33|T2c|TGVL_128|x40|base"
python e33_run.py --identity "E33|T2c+T4a|TGVL_128|x40|base"
python e33_run.py --t1-tables
```
The E31 slurm wrapper can be reused with `e33_run.py` in place of `e31_run.py`. The lane is env `E33_LANE`, defaulting to `E31_LANE`.

## Runner coupling (names relied upon; drift-checked)

- `E31.march`, `E31.one_step` and `E31.ramp_start` resolve `step_setup`, `run_one_step`, `post_step` and `KEEP_RAMP` as module globals.
- `ramp_sizes` resolves `H_RAMP`, and `f_law` resolves `CV`.
- `E31.run_entry` installs the base in this order: setup_process, make_ctx31, O._capture, forbid_rk3, stall2g_install, install_ramp_predictor, [install_conv], O.install_set, OG.heat_form_install. It knows the options {lim, weno5z, allst, oracle, ts1, conv, rampie}. `run_entry33` replicates this order. A new install call or option in `run_entry` fails the drift check, and `run_entry33` must then be updated.
- `F.E1Rule` is resolved by `F.rule_factory` at call time. The predictor is resolved through the `e10_reuse.S8` shim at call time.

## Interpretations and points for the reviewer

1. **T2c/T2d guard.** The spec lists no guard ‖G1‖ ≤ c‖G0‖ for the one-pass clauses, so none is imposed. Every evaluation records whether the E1 guard would have held (`e33_t2.e1_guard_would_hold`).
2. **The first scheme step for the Ritz run** is read as the first step at Δt after the ramp, not ramp step 1. Table 1 uses "the first scheme step of a march" distinctly from "ramp steps".
3. **Mechanism thresholds** (`e33_ledger.CLASSIFY`) are judgement calls:
   - noise = floor registered and the last update ≤ 1e-9, which is the ruling-8 stall level;
   - inner cap = the ending pass, or at least half of the passes, at 100;
   - limiter = the mask changed between iterates and some ‖G_k‖ > ‖G_{k−1}‖ or ≥ 0.9‖G_{k−1}‖.
4. **Reconstruction.** E33 §1 says "WENO5-Z on K". E31 v2.2 §1 says linear everywhere, plus a WENO5-Z arm on the cloud, the blast and both KH states. `--plan` follows E31 v2.2: the queues' `+weno5z` cells are kept and the linear cells are added. This is ORDERS inconsistency (d).
5. **T4a "slab 50× and 100×".** The slab ladder stops at 50 (ORDERS inconsistency (e)). The arm needs no ladder of its own.
6. **The base is the E31 runner as it is today** (pe_pfloor, ramp start, ramp predictor default). After Stage 3 the runner carries the approved start and weight set and E33 inherits them; `row.e33.base` records what was used. If Stage 1 adopts a non-ramp start, T7 is refused as not applicable.
7. **The identity check is valid on the same GPU kind only.** Deterministic XLA ops are deterministic per device type. Every entry records the GPU.
8. **Memory.** The T1 Ritz run holds 41 vectors. At 128³ with 5 fields that is about 3.4 GB of GPU memory at the first pass of the first step, where the kept space is still empty.
