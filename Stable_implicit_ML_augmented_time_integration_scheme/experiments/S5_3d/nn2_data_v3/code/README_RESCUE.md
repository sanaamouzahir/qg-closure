# Rescue records (N2D3_RESCUE, default off)

Training records for the full-step attempts that g10p rejects at q > 1.

## The problem
- Every g10p full attempt is rejected, mostly at pass 2 (q > 1).
- The generator stops recording at the first q > 1.
- At run time the net IS called there (the gate opens from pass 2, also at q > 1). No training data covers those passes.

## What the option does (full attempts only; pieces untouched)
1. `install_rescue` wraps two methods on the production scheme object: `_passes_v3` and `_v3_decide`. `rhem3.py` is not edited.
2. At the first reject (q > 1 at pass k0 >= 2) the attempt keeps iterating its own map for up to M more passes.
3. The window also ends on:
   - a floor or theta stop,
   - a non-finite pass,
   - |d_k|/nu > DMAX (the blow-up guard).
4. The attempt then raises production's exception, `_Reject(kind0, k0, q0)`. The fallback runs exactly as in production.
5. Every pass k >= 2 of that attempt that is not already a production record becomes a rescue record:
   - any q, including q > 1;
   - no floor drop.
6. Label = the solve's production target from `solve_target`:
   - status `diverged` -> exact-J.f Newton from `newton_start`;
   - the start is the last useful iterate, else the predictor;
   - the same convergence rule as production;
   - if Newton does not converge, the rows are dropped and counted.
7. Rescue records are outside BUDGET. They are written after all production records, so production file names and bytes are unchanged.

## Environment
| variable | default | meaning |
|---|---|---|
| `N2D3_RESCUE` | unset (off) | `1` = on |
| `N2D3_RESCUE_M` | 6 | extra passes after k0 (0..50; 0 = the rejecting pass only, production untouched) |
| `N2D3_RESCUE_DMAX` | 1.0 | the window ends at the first \|d_k\|/nu > DMAX (that pass is recorded); `inf` = off |
| `N2D3_RESCUE_K1` | unset | `1` = also record pass 1 of a rescued attempt (needs `N2D3_RESCUE=1`); for analysis only |

## Extra record scalars (rescue records only)
- `rescue` (True) and `rescue_class`: `reject_pass` / `past_reject` / `pre_reject_not_useful` / `pre_reject_budget_unpicked` / `pass1`.
- `q_phi = q_D = q_d` (no net), `pass_index`, `attempt_kind`, `attempt`.
- `k_reject`, `q_reject`, `past_production_reject`, `at_production_reject`.
- `max_abs_d_f` and `max_abs_d_prev_f` (per field), `n_fields`.
- `label_route`, `label_ok`, `label_status`.
- `rescue_M`, `rescue_dmax`, `rescue_k1`, `rescue_n_extra`, `rescue_end`.

`DONE.json` gets a `rescue` block (attempt log, counts, record names) and `kept.rescue`. The summary gets a rescue table.

## Caveats
- The walls and ledger of a rescue run include the rescue passes. Do not use them as production cost.
- Pass 1: the label is well defined (same u*). But the rate q_1 is pre-asymptotic: the scheme never acts on it and the gate never calls the net there.
- Tests: `python -B test_n2d3_rescue.py` (numpy toy). The toy's full-step Newton uses a dense central-difference stub (no jax on the laptop). The route around it is production code.
