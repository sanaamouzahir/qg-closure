# L-form speed-up: re-measure the prices, re-cost job 1904765 (re-costing only)

Date: 10 Nov 2026. Survey: `herm_1d_g7_cost_optimizations_20261110.md`, items 1 and 2.
No scheme is run. No numerical rule changes. `L_at` is untouched.

## What changed in the code (shared, every scheme)
- **Item 1.** `equations/operators.py` `banded_jacobian`: the comb columns are scattered with numpy indexing, not a Python double loop.
  Same probes, same order, same entries and same corner order. The operator is bit-identical.
- **Item 2.** The conduction Jacobian is written in closed form (`operators.diffusion_jacobian_diags`). This covers every
  `Diffusive1D` family (F1 heater, F2 hot spot, F3 Burgers, F4 bistable, F6 advection, F7 Fisher-KPP, F8 Buckley-Leverett,
  F9 Zeldovich, F10 traffic, F11 cubic flux) and the F5 low-Mach conduction block. All diff2/diff4, arith/harm, exact/frozen/lagged.
  It equals the probed L to round-off. The acceptance test is max|L_new − L_probe| / max|L_probe| ≤ 1e-12. The worst value
  observed was 6.6e-16.
- **Switch:** `HOI_LFORM = legacy | vec | analytic` (default `analytic`). `legacy` is the old code path, kept for A/B runs.
- **Every scheme gets the same speed-up.** Any scheme that forms L calls `Integrator._L → problem.L` and is charged
  `L_form[bw=B]`. This covers HERMES, HERM, ARK3, ARK3-NI, SBDF2, CNAB2, ETDRK4, the EAM/EAB/HEM2 exponential multistep
  schemes, ROS3P, SDIRK3 and BDF2/BDF4.
  A Newton, Rosenbrock or exponential scheme that builds the banded Jacobian of f calls `Integrator._jac → banded_jacobian`.
  It is charged `jac_assemble[bw=B]` and gets item 1. This covers HERMES/HERM (start pieces), ROS3P, SDIRK3, BDF4, EXPRB43
  and the exponential multistep schemes.
  SSPRK3 forms no L and gets no change.
- The cost key names are unchanged. Only the measured prices of `L_form[...]` and `jac_assemble[...]` move.

## What the job does
1. **prices.** It measures every (family, M) table of job 1904765 three times: `HOI_LFORM=legacy`, `vec` and `analytic`.
   - The CLI and protocol are the same as 1904765: `benchmark/prices.py --state u0 --gmres-m-max 1000`, one table at a time,
     single thread.
   - Results go to `prices_<mode>/`.
   - The legacy table is the A/B baseline, measured on the same node in the same job.
   - Cost: about 7.5 min per table × 30 tables × 3 modes ≈ 11 h.
2. **recost.** It prices every stored run file `runs/<case>/<scheme>/Nt*.json` of 1904765. It uses
   `hermes_core.price_record`, the function the 1904765 assemble stage used.
   - **Consistency check:** pricing with the ORIGINAL 1904765 table must reproduce the stored `cost_feq` to 1e-12 relative.
     If it does not, the run is flagged and the job exits 1. On the laptop, rebuilt from the per-case JSON rows, the
     difference is at most 2.2e-16 on every scheme.
   - **Equal-error pairs:** it uses the stored N\* of each pair (never re-searched). The ratio is HERMES cost / comparator
     cost at N\*, under each table.

## Outputs
Paths: `R = D/data/comparators/testing`, `C = HERMES_1d_rerun/lform_speed_recost_job1904765`.

- `R/csv/C/run_<date>_<HHMM>/`
  - `prices_{legacy,vec,analytic}/csv|json/`: the new tables. `LFORM_MODE.json` records the mode.
  - `unit_prices.csv`: per (family, M), the f-unit prices of `L_form[*]`, `jac_assemble[*]`, `jv`, `jv_stiff`, `cond`, `kappa`
    and `L_apply`. Columns: stored / legacy / vec / analytic. f is also given in seconds.
  - `recost_runs.csv`: one row per stored run (all schemes). It gives:
    - `cost_feq` stored, old-table check, legacy, vec and analytic;
    - the L_form and jac_assemble f-eq inside each;
    - `factor_vec_over_legacy` and `factor_analytic_over_legacy`.
  - `recost_pairs.csv`: one row per (HERMES run, comparator, norm), with the ratio under each table.
  - `recost_by_scheme.csv`: per (case, scheme), the min / median / max factor over that cell's runs.
  - `SUMMARY.json`: counts, the reproduction maximum and the flags.
- `R/json/C/run_<date>_<HHMM>/<case_stem>__M<M>.json`: per case (schema `lform_recost_v1`).
- `R/log/C/job_<JOB_ID>/lform_recost.log`.

The job reads the 1904765 folders and never writes to them.

## Submit (Sanaa, on mseas)
```
cd /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/HighOrderIntegration/ml && mv lform_speed_recost lform_speed_recost_failed_1906625 && unzip -n HOI_lform_speed_recost_20261111.zip && rm HOI_lform_speed_recost_20261111.zip
bash lform_speed_recost/submit_lform_recost.sh --dry-run
qsub lform_speed_recost/submit_lform_recost.sh
```
To resume, submit the same qsub line again.

## Expected factors (EXPECTATIONS, not measurements)
Source: `expected_factors.py`, arithmetic on the stored 1904765 counts, the same method as the survey. It replaces the changed
prices with assumed values from the same stored table:

| change | assumed new price |
|---|---|
| item 1, `L_form` | p probes × `jv_stiff` + `op_add[bw]` |
| item 1, `jac_assemble` | `op_add[bw]` |
| item 2, `L_form` | `cond` + `kappa` + `op_add[bw]` |

The full tables are `EXPECTED_by_cell.csv` (case × scheme) and `EXPECTED_pairs.csv` (every stored pair).

Factor = new cost / old cost. The table gives the cell medians, min – median – max over the 52 cells (48 for EXPRB43):

| scheme | item 1 | items 1 + 2 |
|---|---|---|
| HERMES (HERM gets the same L-side saving) | 0.55 – 0.70 – 0.86 | 0.44 – 0.57 – 0.73 |
| ARK3 | 0.60 – 0.74 – 0.88 | 0.52 – 0.64 – 0.77 |
| ARK3-NI | 0.61 – 0.77 – 0.87 | 0.48 – 0.65 – 0.79 |
| BDF4 | 0.67 – 0.91 – 0.97 | 0.60 – 0.86 – 0.95 |
| ROS3P | 0.68 – 0.92 – 0.97 | 0.61 – 0.89 – 0.95 |
| SDIRK3 | 0.85 – 0.97 – 0.99 | 0.82 – 0.95 – 0.98 |
| ETDRK4 | 0.94 – 0.98 – 1.00 | 0.91 – 0.98 – 1.00 |
| EXPRB43 | 0.93 – 0.98 – 1.00 | 0.93 – 0.98 – 1.00 |
| SSPRK3 | 1.00 | 1.00 |

Expected HERMES / comparator ratio at the stored equal-error N\* (L2 norm). The median is over all pairs; "cheaper" counts the
pairs where HERMES is cheaper. The full per-pair table is `EXPECTED_pairs.csv`.

| comparator | ratio now → item 1 → items 1 + 2 | HERMES cheaper in |
|---|---|---|
| ARK3 | 0.49 → 0.46 → 0.43 | 239 / 241 / 240 of 361 |
| ARK3-NI | 0.13 → 0.12 → 0.12 | 324 / 324 / 323 of 361 |
| SDIRK3 | 0.10 → 0.07 → 0.06 | 358 / 361 / 361 of 361 |
| SSPRK3 | 0.38 → 0.25 → 0.21 | 247 / 259 / 275 of 338 |
| BDF4 | 0.28 → 0.24 → 0.21 | 331 / 344 / 352 of 358 |
| ROS3P | 0.19 → 0.16 → 0.14 | 348 / 358 / 358 of 361 |
| ETDRK4 | 0.14 → 0.11 → 0.09 | 342 / 351 / 354 of 361 |
| EXPRB43 | 0.17 → 0.12 → 0.09 | 323 / 328 / 328 of 333 |

Against ARK3, most of the saving is shared, because ARK3 also forms L every step. Against SSPRK3 the saving is real, because
SSPRK3 forms no L.
