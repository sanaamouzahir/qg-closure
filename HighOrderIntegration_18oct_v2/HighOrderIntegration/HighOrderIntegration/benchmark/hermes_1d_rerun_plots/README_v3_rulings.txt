HERM 1-D plots v3 (10 Nov 2026, Sanaa's rulings as revised the same day). herm_plots_v2.py and herm_exact_tables.py.

- Work is NOT scaled: work = cost_feq, the priced work after the start, as before. Start steps of every run: cost_rows.csv only.
- Short runs (start >= 25 % of the steps, e.g. HERM N <= 12): hollow marker with a centre dot, listed in captions.txt.
- Stability-limited pairs (N*-1 unstable, err(N*) < eps*/10): a star in the method colour, explained in captions.txt only.
- Fallback-dominated HERM runs left out of the ratio-vs-dt panels (work panels keep them).
- Every ratio axis logarithmic. Work label: "work (RHS-evaluation equivalents)".
- Every multi-panel figure whose panels show one quantity: ONE x label and ONE y label for the figure; titles and panel titles
  keep the case equation as before.
- Log-log everywhere, except axes of M: linear M, log y. (Fallback %, cost-breakdown bars and the largest-step dot plot keep
  their percent / categorical axes.)
- Short-run and stability-limited points stay on their curve (open marker, the line passes through).
- --by-case: one sub-folder per equation (full per-case figures); cross_case/ = regime composites + ratio vs q; the output
  folder itself = the combined set, one panel per case: A work ratio at equal error vs M, one PNG per decade level (M linear,
  y log); B error vs dt, one PNG per M; C work vs error, one PNG per M (log-log).
- wins_only/ (in the output folder): every combined figure again with only the cases where HERM wins in that slice (suffix
  __wins_only): for every comparator drawn, HERM cheaper in more than half of its exact l2 pairs (non-fallback-dominated
  HERM runs of the slice). captions.txt lists included and excluded cases (with the comparators that beat HERM).
- Unchanged: exact pairs only, nothing interpolated, the figure set, colours, titles with the eps* norm.
