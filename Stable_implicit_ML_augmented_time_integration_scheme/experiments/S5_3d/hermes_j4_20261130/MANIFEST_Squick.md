# MANIFEST — S-quick (TO_LANE_015 section 3: S-X1 of TO_LANE_012 and the new S-X4)

Folder: `experiments/S5_3d/hermes_j4_20261130/` (new files only). No solver file is edited. Exit rule ON on every run.
Job script: `j4_sq.slurm` → `j4_sq.py all`. Output: `$NIGHT/sq` (`SMOKE_ONLY=1` → `$NIGHT/sq_smoke`). Reads `$NIGHT/j2r2` (never written).

| Item | File : function | Notes |
|---|---|---|
| S-X1: LIN ONE gates 0.3 and 0.2, six rungs of J2-fast | `j4_sq.py:SX1`, `plan`, `cmd_of` | hn_inloop's own child process, unchanged |
| S-X4 rungs (nine) | `j4_sq.py:SX4_RUNGS` | TGVk0p2_64 156 / 165 / 175, KHr_64 215 / 226 / 246, TGVk0p252_64 156, KHk0p0336_64 203 / 215 |
| LIN ALT gate 0.4 | `plan` (arm `LIN_ALT_g0.4`) | hn_inloop's own child: its ALT rule with threshold 0.4 |
| HYB | `j4_hyb.py:make_passes` (`aa_after=2`), `install`; `j4_sq.py:run_child` (`--sx4 HYB`) | BUILT without editing any file: a new full-step loop = eq_passes' 'corr' loop + eq_passes' 'aa' pass (both copied line for line), installed like eq_passes' variants; fire at k (LIN ONE 0.4), pass k + 1 plain, Anderson depth 1 from pass k + 2 (history starts at k + 1); the Anderson options are declared with `eq_passes.declare_aa`, as for AA1 |
| GRACE (diagnostic only) | `j4_hyb.py:make_passes` (`grace=2`) | BUILT: on the two passes after the fire a reject for `rate_gt1` or `pass_budget` is not applied; counted in `hyb_cnt`; every other test unchanged. Not a candidate rule (said in the table's `note`) |
| the loop is installed where hn_inloop installs its own | `j4_sq.py:run_child`: `eq_passes.install_corr` replaced in the child process by `j4_hyb.install` before `hn_inloop.run_one` | so gate, fit a, charge of the fire, recorder (`rate_trajectories.csv`), exit rule, pricing are hn_inloop's, unchanged; the run's own label is in `sx4_variant.json` and in the table |
| priced, table A next to HERM, Anderson, LIN ONE 0.4 of the ladder | `j4_sq.py:tables`; `j4_sx.py:price_row`, `fire_price`, `ref_row`, `ratios`, `fire_stats` | `report/sq_table_A.csv`: `C` (fire at its measured price), `C_ops` (arithmetic price), `C_without_fire`, their ratios to HERM, passes per accepted full step, fires per step, iteration of the fire, `steps_fell_back` (steps the arm redoes), rejections by reason, `hyb_*` counters |
| smoke / SMOKE_ONLY | `j4_sq.py:smoke`, `main` | every run class 3 steps, priced; `j4_hyb` loop with both additions off == LIN ONE 0.4 of hn_inloop bit for bit (gating) |
| packed on one card | `j4_sq.py:runs` (`cs.run_dag`, ≤ 9 processes) | 39 runs |

Laptop proof of the loop (`test_j4_sx.py:test_hyb`, real rhem3 / hermlocked / eq_passes, numpy toy): additions off == eq_passes' 'corr' loop for a zero, a ONE and an ALT correction; Anderson from the start == eq_passes' `aa:1`; both bit for bit (state, counters, ledger, pass sequences). HYB: one fire, a plain pass, then Anderson. GRACE: suppressed rejections only on the two passes after the fire.

## Limits

1. HYB's Anderson passes follow the AA1 arm exactly (stop rule on the plain residual and its rate, a stop accepts u + d). The passes up to k + 1 follow the stencil's loop (stop and floor read ‖D_k‖, rate q_d after the fire).
2. GRACE: when the exit rule's wrapper decides `pass_budget` on a grace pass, its own counters (`r4_pass_budget`, `r4_log`) have already counted that decision; the loop then does not apply it. The run's `hyb_cnt` gives the number not applied.
3. Reference rows are read from the ladder's priced records; a rung the ladder has not priced yet has an empty reference and says so.
4. HERM, Anderson and LIN ONE 0.4 are not rerun here.
