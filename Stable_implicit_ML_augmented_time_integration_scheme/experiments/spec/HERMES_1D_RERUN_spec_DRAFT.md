# HERMES (plain Picard) 1-D rerun on mseas — spec DRAFT (requirements collected, not yet built)

**Draft 2026-11-03.** Supervisor, from Sanaa's requests of 3 Nov. It is finalised after the plain-Picard inventory
(experiments/PLAIN_PICARD_INVENTORY_20261103.md) comes back. Built by a 3-agent laptop lane; code-only to Downloads,
and Sanaa submits on mseas.

## Scope
- The scheme is plain Picard, called **HERMES** in every output and plot, with the same colour in all plots.
- Halves fallback (Δt/2 + Δt/2, re-halve a failed piece, depth ≤ 4); NO ramp.
- Rules: g7 or g8, whichever the inventory shows performs best.
- Cases:
  1. the best cases from the inventory ranking (plain Picard under g7/g8);
  2. ALL inventory cases not yet run under g7/g8.

## Costing (to be listed and TRIPLE-CHECKED against the final NN2 high-q runs before launch)
- The final convention, as in job 27728303 / the halves fd-relstop job: counts × unit prices, plus plain measured wall.
- No feature-build cost, no bookkeeping ops, the L refresh not double counted, the ramp not in the cost.
- The exact list goes to Sanaa for confirmation before launch.

## Outputs
- **Raw per-case JSON (Sanaa 3 Nov):** for every case and every run (HERMES and each comparator), rows of
  (Δt, M = Δt/h_RK3, error at T in both norms, cost in f-eq, every count, wall, status), with no interpolation and nothing
  pre-reduced. This lets Sanaa compute r_c at a fixed ε herself and redo the ranking exactly.
- Plots: exactly as in /gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/group_meeting_plots/,
  but for cost_vs_M_at_equal_error_vs_comparators plot the CURVES (cost vs M per scheme, distinct colours, HERMES always
  the same colour) instead of ratios.
