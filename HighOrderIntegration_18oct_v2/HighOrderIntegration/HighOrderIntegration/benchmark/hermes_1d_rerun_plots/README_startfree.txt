HERM 1-D plots v3 start-free (10 Nov 2026). herm_plots_v2.py and herm_exact_tables.py, cost metric startfree_v1.

What changed (Sanaa's rulings after the cost audit herm_1d_cost_audit_20261110)
- Start-up not counted. Every method's post-start work is scaled to the same full horizon [0, T]:
  work = post-start work x T / (T - t_start) = x N / (N - s), s = start steps (HERM 3, one-step comparators 1, BDF4 3).
  One function (steady_cost) feeds every figure, caption and table. The tag startfree_v1 is in every caption, the manifest
  and the record csvs.
- Runs whose start covers >= 25 % of the steps: hollow marker with a centre dot, listed in captions.txt, never dropped.
- Stability-limited pairs (N*-1 unstable, err(N*) < eps*/10): a star in the method colour; defined in captions.txt only.
- Fallback-dominated HERM runs left out of the ratio-vs-dt panels (work panels keep them).
- Every ratio axis logarithmic (ratio vs q included). Work label: "work (RHS-evaluation equivalents)".
- --by-case: one sub-folder per equation with all its PNGs; cross_case/ = regime composites + ratio vs q; the output folder
  itself = the combined figures: work at equal error vs dt (one panel per case, one PNG per M) and ratio at equal error vs M
  (one panel per equation, one PNG per level ..._eps1e-06, plus ..._all_levels with level = line style, key in captions.txt).
- Records: startfree_cost_rows.csv (every run: raw post-start work, start steps, t_start, factor, scaled work),
  startfree_pairs.csv (every exact pair: ratio raw and start-free, verdict flip, marker classes).
- Unchanged: exact pairs only, nothing interpolated, the figure set, colours, titles with the eps* norm.

Commands: see the report that came with herm_1d_plots_v3_startfree.zip.
