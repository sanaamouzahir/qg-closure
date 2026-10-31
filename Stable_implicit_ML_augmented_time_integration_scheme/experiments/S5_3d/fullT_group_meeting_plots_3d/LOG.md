# LOG — 3-D full-T group-meeting set (spec FULLT_3D_group_meeting_plots_spec.md v1 + v2)

## 1. Phase 1 (31 Oct, Opus lead)
- PLAN.md written (sections 1-7); supervisor rulings recorded in PLAN.md section 8.
- ORCD socket: `ssh -O check` reports the master running, but every remote command hung to its timeout (18:0x EDT).
  Retried with one `echo ok` (timeout 30) at most every ~15 min.

## 2. Phase 2 code (branch fulltd3d-group-meeting-20261031, worktree <scratchpad>/wt_fullT3d)
- Base: 0b61de15 (no-slab lane) merged with 0d9076d3 (cost lane); the two touch disjoint files.
- `code/ft3d.py` driver: no numerical code. Runs = nnj.run_arm / s5_run.run_rk3 inside s5_run.cell (the nnj stage_eval
  and c3d_gaps g7eval path). Additions are records only: warm start off (wrapper over nnj.scheme, checked per row), the
  relative l2 at every reference point beside the scheme norm, the first non-finite time of the cold run, the
  reference-error stage, the costed table.
- Costing: cost3d.cost_fields on the c3d booking rule (kappa / speed -> feat, norm[...] -> bookkeeping), copied as
  `ft3d.reclass` with a test that its Cmeas equals c3d_recost.recost on the same rows (L003). The net's arithmetic price
  uses the row's own manifest MAC/pt (c3d.load_net), not a hard-coded table.
- Price tables: `c3d.py prices` (the cost lane's stage, unchanged) seeds from step_profile_20261022 and appends the
  no-slab net key, feat[pass_channels_g7], dL_apply, axpy at n/2, n/4, n/8.
- Plots: `code/ft3d_plots.py`, the 1-D kinds with the 1-D look (axis labels verbatim, colours, DPI, legend under the
  canvas, captions in CAPTIONS.md). Deviations from the 1-D code, stated: the plotting functions are re-written for the 3-D
  rows (the 1-D arm_plots module reads 1-D table columns and imports the HOI package); the passes-vs-q fit is a
  least-squares power law in 1/(1-q) (the 1-D high_q_vs_q.fit_curve is not importable here); the iteration-convergence
  one-step figure draws |D_k|, rho_k and net calls only (e_k needs the step root: costing lane).
- Hot bump: window 6200 h_RK3 (references every 50 h_RK3), rungs M 16 … 800, RK3 M 1, 2.

## 3. Fresh-context review (31 Oct, one Opus reviewer) and what was done
- B1 ref8 imported jax before nnj (s5_run's import-order assert): FIXED (nnj first); test now runs ref8 in a fresh process.
- M2 q re-implemented: FIXED, q_measured = c3d.q_map_of (the cost lane's / 1-D breakeven rule); pooled secants kept as
  extra columns.
- M3 "median" of 2 timed runs = the slower one: FIXED, --repeats 3 (the 1-D median of 3 after one warm-up).
- M4 empty blow-up record for the Picard arms: FIXED, ft3d.blowup_of (first non-finite observed state, non-finite end,
  or the run's status / fail reason / time reached).
- M5 hot-bump ladder: FIXED, M = 1550 added (PLAN section 3).
- m6 halved runs drawn at their nominal dt: FIXED (excluded from the curves). m7 reference-error norm: FIXED (norm named;
  E31 refchk e_ref as fallback). m8 unpriced excluded charges: FIXED (columns kept, cost_status not ok).
  m9 costing claim: FIXED in the docstring (manifest arithmetic price = the c3d_report convention). m10 passes caption:
  FIXED. m11 heater note on cross-case canvases: FIXED. m13 "NN2" in the legend: FIXED (words). m14 largest stable step:
  FIXED (s5_run.stability_limits, dt_max_formula). m17 dead code: removed.
- NOT changed, stated: m12 title parameters for the heaters / hot bump (amplitudes not verified from the case files;
  titles carry the equation and the case name only); m15 the reference file is read twice per reference point in the
  cold run (R31.err_at + ref_state) -- the cold run only, never the timed walls; computing the scheme norm here instead
  would re-implement err_at; m16 the output folder is the fixed run_fullT3d (a requeued job must find its own folder;
  PLAN section 5's run_<date> is replaced by it; FT3D_OUT moves the outputs, not the Slurm log).
