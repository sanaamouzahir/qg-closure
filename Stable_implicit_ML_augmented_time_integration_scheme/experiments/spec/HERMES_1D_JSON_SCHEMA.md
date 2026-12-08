# HERMES 1-D rerun: raw per-case JSON schema `hermes_1d_rerun_v1`

Version 1, 2026-11-03. Written by the plotting agent. The job driver writes exactly this; the plotting script
`HighOrderIntegration_18oct_v2/HighOrderIntegration/HighOrderIntegration/benchmark/hermes_1d_rerun_plots/hermes_plots.py` reads it
and refuses anything else.

## Files
- One JSON file per case. A case is one (equation setting, grid size M). Name: `<case_stem>__M<M_grid>.json`.
- The file holds every run of that case: HERMES and every comparator, every Δt rung, with nothing interpolated and nothing reduced.
- Write NaN, inf and "no value" as `null`.

## Top level
```json
{ "schema": "hermes_1d_rerun_v1", "case": { ... }, "rows": [ { ... }, ... ] }
```

## `case` (all keys required)
| key | type | meaning |
|---|---|---|
| `case_stem` | str `[A-Za-z0-9_.-]+` | The setting in words, without M. Use `arm_plots.setting_info(family, setting)[0]` with the group prefix, as the 27 Oct file names do, e.g. `test_group_1__advection__A_1p5__nu_0p3__b_0p4__kappa0_0p1__n_exp_3`. It must be the same across the M of one setting, because the cost-vs-M canvas groups on it. |
| `M_grid` | int | Number of grid points M (256, 512, 1024, 2048). This is the M on the cost-vs-M x axis. |
| `test_group` | str | The group in words, e.g. `test_group_1`. |
| `family` | str | The family key, e.g. `F6`. |
| `setting` | str | The setting kwargs as a JSON string, exactly as in the full-T tables. |
| `title_tex` | str | `figures.equation_title(family, params, M)`. Mathtext with M. |
| `title_tex_all_M` | str | `figures.equation_title(family, params)`. Mathtext without M. |
| `T` | float | Final time. |
| `h_rk3` | float | The h_RK3 used to form `dt_over_h_rk3`. State its definition in `notes`. |
| `scheme_rules` | str | e.g. `g7_20261024` or `g8_...`. It must be one value across all files. |
| `cost_convention` | str | The tag of the pricing convention. It must be one value across all files. |
| `job_id` | str | The SGE job id. |
| `unit_prices` | object | Optional but recommended. `{count_name: price_in_f_eq}`, the prices that turn counts into `cost_feq`. |
| `notes` | str | Optional free text: h_RK3 definition, the reference solution, and so on. |

## `rows[]`: one per (scheme, Nt) run
Required keys:
| key | type | meaning |
|---|---|---|
| `scheme` | str | Exactly `HERMES`, or one of `ARK3`, `ARK3-NI`, `SDIRK3`, `SSPRK3`, `ETDRK4`, `EXPRB43`, `ROS3P`, `BDF4`. Any other name is refused. |
| `Nt` | int | Number of main steps. |
| `dt` | float | Δt = T / Nt. |
| `dt_over_h_rk3` | float | Δt / h_RK3. Not plotted (the 1-D plots use Δt and grid M); stored for Sanaa. |
| `err_T_rel_l2` | float or null | ‖u_N(T) − u(T)‖₂ / ‖u(T)‖₂ over all M grid points. |
| `err_T_rel_linf` | float or null | The same in the max norm. |
| `cost_feq` | float or null | C_meas = Σ_k n_k π_k / π_f, in f-equivalents. Feature builds, bookkeeping and the ramp are excluded, and the L refresh is counted once. |
| `cost_components_feq` | object | `{component: f-eq}`. Keys come only from `main`, `pass`, `newton`, `einv`, `est`, `pred`, `start`, `gmres`, `jacbuild`, `precond_build`, `phi`. They must sum to `cost_feq` (relative 1e-9); otherwise the cost breakdown is refused. For comparators, `{}` is allowed. |
| `bookkeeping_excluded_feq` | float | The bookkeeping cost kept OUT of `cost_feq`. Use 0 if none. |
| `counts` | object | Every raw counter, `{name: int}`. For HERMES these keys are required: `steps_main`, `passes_total`, `passes_start`, `substep_fallbacks` (steps redone as Δt/2 + Δt/2), `pass_cap_rejects`. Recommended: `rate_gt1_rejects`, `max_halving_depth`, and every count that is priced (f evals, E⁻¹ solves, ...). Comparators: their counters, `{}` allowed. |
| `wall_s` | float or null | Plain measured wall time of the run, in seconds. |
| `status` | str | `ok`, `rejected_regime`, `unstable`, `failed` or `not_run`. |
| `stable` | bool | Finite error at T (evaluate's definition). |
| `rejected_regime` | bool | Every step was redone by the fallback (evaluate's definition). |

HERMES-only key:
| key | type | meaning |
|---|---|---|
| `q_map` | float or null | Measured q of the rung, as in the full-T rows. It is the x axis of the three vs-q canvases. |

Extra keys are allowed and ignored. Examples: `stop_reason`, `node`, `git_hash`, `ref_source`.

## What the plots derive (nothing else is computed)
- Passes per step = (`passes_total` − `passes_start`) / `steps_main`.
- Fallbacks = `substep_fallbacks`.
- Order p = least-squares slope of log err against log Δt, over the rungs with `stable` and not `rejected_regime`.
- Δt_max = the largest Δt with `stable`. The marker is open if no rung is unstable.
- Cost at equal error ε = log-log interpolation of `cost_feq` against err along one scheme's ladder at one (case, M), as in `evaluate._cost_at`. It is never extrapolated.
- The fits on the vs-q canvases are log y = a + b log(1/(1−q)).
- Plotted population: rungs with `stable` and not `rejected_regime`. The ladder-with-fallback canvas shows every stable rung, with markers.
