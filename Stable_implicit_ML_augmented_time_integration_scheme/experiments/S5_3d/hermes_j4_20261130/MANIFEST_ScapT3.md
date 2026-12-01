# MANIFEST S-cap-T3 — in-loop data generation, A-L1 under T3 (Sanaa's direct order, 1 Dec 2026)

New files only, on top of c2923ed6: `j4_capt3.py`, `j4_capt3.slurm`, `test_j4_capt3.py`, this file. No existing file edited.
Exit rule ON on every run. Output `$NIGHT/cap_t3` only.

| Order item | File / function |
|---|---|
| A-L1 (adopted, tested map); R-1 not a launch value | `j4_capt3.STENCIL`, `stencil_guard` (sha256 084780b8...), parser `--stencil` choices |
| T3 = S-stop's wrappers, unchanged | `run_child` -> `j4_ss.run_child` (its `make_install_ss` around S-cheap's child); command = `j4_ss.cmd_ss(..., "A3")` + S-cap's flags (`cmd_t3`) |
| S-cap's rungs, capture, layout, label routes, checks 2 / 3, ledger | `j4_cap` imported unchanged: `pick_cap`, `want_every`, `install_acc`, `after_march`, `label_two_routes`, `check_dir`, `claim`, `estimate_run`; v2_rec unchanged |
| TO_LANE_053 s5 a (last Newton iterate, <= 1e-10 (1 + |u|), own rule name, Newton's residual) | `last_ok`, `pick_last`, `label_routes_t3`; `label_t3.keep_newton` (record-only wrapper of `sch.fixed_point_full_nk` for the call); rule `newton_maxit20_last_1e-10`; columns `ustar_newton_res`, `ustar_kept_last` |
| s5 b (label residual / |e| per record) | `extra_record_cols`: `label_res`, `label_res_over_norm_e`, `_e_dep`, `_e_tight` (records.csv); `label_res` in each npz |
| s5 c (|u_accepted - u_0| per captured step) | `extra_step_cols`: `acc_minus_start`, `acc_minus_start_over_e_ref` (steps.csv, every step, labelled or not) |
| s5 d (smoke only: one Newton run, inner solves 10x tighter, log only) | `label_t3.probe`: solve_tol TIGHT / 10, GMRES rtol 1e-11, from the present route's start, first captured step the present route fails on; `ustar_log.jsonl` `tight_probe`, steps.csv `tight_probe_*`; never a label |
| Columns added without editing j4_cap | `t3_columns()`: j4_cap's `step_scalars` / `capture_step` swapped in memory for the `after_march` call, restored after (test 3) |
| Check 1 vs S-stop A3 (read, never rerun) | `ref_dir` -> `NIGHT/sstop/runs/A3_AL1_ALT_g0p4_exiton_T3`; `tables` (`j4_sx.identity`, passes.csv identical); HERM vs the ladder |
| T3 gate on every capture run | `t3_ok` (variant T3, violations 0, theta_added 0, no gate after a fire, cross-check ok); smoke T3 check also needs `--check` and >= 1 pass after a fire |
| Size: estimate from A3's passes.csv, refuse > 32 GB | `refs_and_estimate`, `estimate_rows`; offline `j4_capt3.py estimate --passes ...` |
| Smoke | `smoke`, `smoke_items`: capture KHr_64 N 215 (31 steps, 21/24/27/30, >= 3 of 4 labelled by any rule, rules counted, checks 2/3, >= 1 fire, T3, probe); T3 check KHk0p0336_64 N 192 3 steps `--check`; HERM KHr_64 N 192 7 steps |
| Guards | slurm: required vars, disk rule F - 32 >= 20, output refused if read, tree, LIN, A-L1 sha, S-stop DONE, ss_table sha bd1006fe..., A3 folder, ladder, staged inputs, pool, L40S, 14-node exclude list, requeue on USR1; python: `out_guard`, `sstop_guard` (A3 ok row, theta_added 0, on all seven rungs) |
| Queue | 1 L40S, mit_normal_gpu, 3 h, requeue |

## Estimates (NOT measured)

- Bytes: KHk0p0336_64 N 192 exact from A3's laptop copy: 185 records, 5.53 GB. Other six rungs scaled from S-stop's table (fires per step): about 31.2 GB in all + smoke 0.44 GB = about 31.7 GB, against the 32 GB cap. The job recomputes it from A3's passes.csv and refuses above 32 GB (exit 2, before any run).
- Wall: about 2 h (march about 5–10 min per rung; labels up to about 36 s per captured step on KHr; 9 runs, <= 5 at once). Requested 3 h.

## ORCD values to fill (`j4_capt3.ORCD_TO_FILL`)

`a3_run_wall_s` (the last field of the A3 `.rc` files), `a3_bytes_gb` (`estimate` on the seven A3 passes.csv), `disk_free_gb` (CAPT3_DISK_F at submission).
