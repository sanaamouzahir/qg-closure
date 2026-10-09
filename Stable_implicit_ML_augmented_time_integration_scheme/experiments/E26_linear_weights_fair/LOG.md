# E26 log (background agent events; times EDT, laptop clock)

- 2026-10-09 14:30 brief received (Sanaa rulings 2026-10-09: cancel 25410133 / 25414956; guard = ‖G_k‖ ≤ c‖G0‖ alone;
  start-from-u_n dropped on the heaters; new study E26). Coordinator E17 audit received ~14:45 (items 1–5).
- 14:35 ruling 1 executed (both jobs verified empty, cancelled; E11 autonomy log). 14:40 ruling 2: E25 guard amended on
  the laptop only (docs + config + unit test; ORCD E25 chains keep their combined-form copy; decisions identical).
- 14:45 E17 laptop copy synced read-only from ORCD (coordinator item 5).
- Read for E26: E17 e17_gpu.py (UPWIND5, LinState, counted f, split, references), E25 e25_gpu.py/e25_guard.py, E23
  e23_gpu.py (corrected split loop), E19 make_cond_nl, E16 march16/make_ctx/run_ref16, E15 march15/run_lock/split_tools,
  E12 helpers, E10 StepR outer loop (stop-rule interface, FD ε locations).
- Findings used in the design: (1) E17's split froze κ per half step (coordinator item 1) → E26 uses E19 arm ii's
  conduction (make_cond_nl) with E15's flow step and subdivision loop, as E23; (2) E1's own test needs ρ < 0.9, so the
  amended guard decides identically to the combined form; (3) the FD ε lives in e8_step.EPS_C (production residual / FD
  slope) and in StepR's S8 shim (Krylov products) — the diagnostic arm (b) scales both; (4) TGV 64³ h_RK3 = 4.0802e-4 =
  4 h_RK3(128³): window chosen 200 h (twice the 128³ physical window; the 40 h cell then has 4 scheme steps);
  (5) heaters' and Taylor–Green's lane limiters are "on" (registry and state.json), asserted per context.
- ~15:00 code written: e26_gpu.py, e26_guard.py (copy of the amended E25 guard), test_e26_guard.py (incl. the E17 150 h
  refusal pattern, coordinator item 3), e26_job.slurm, e26_end.slurm, submit_e26.sh, deploy_e26.sh, test_chain_rules.sh,
  spec/SPEC.md. Laptop: guard test ALL PASS; entry order check OK.
- ~15:05 e26_tables.py written; tested on an empty set and on a fake set built from E17's entries (TGV 128³ arm a →
  'gt', E17 split cells): no crash, slopes reproduce E17's (0.92, 2.91, 2.43 at 400 h), equal-cost interpolation works.
- 14:56 deployed (deploy_e26.sh: DEPLOY OK, 11 files, sha256 equal). The imported E12/E14/E15/E16/E17/E19/E10 code is
  sha-equal laptop vs ORCD. ORCD login node: test_chain_rules.sh TEST PASS (compile, guard unit test, order check).
  E17 reference on ORCD: 40 h4 + 40 h2 files.
- 14:57 submitted (submit_e26.sh, nice 400): smoke e26_S 25428338; chains e26_T 25428339, e26_W 25428340, e26_H
  25428341, e26_B 25428342 (afterok smoke). Queue at submission: e25_H 25422247 and e25_T 25422249 running (per-user GPU
  limit 2), e25_W 25423274 / e23_gpu 25410129 pending on the quota with higher priority, E26 behind them by design.
- 15:05 Sanaa ruling relayed by the coordinator: order-4 recovery first. Before any E26 entry ran (smoke 25428338 still
  pending, results/ held only JOBS): SCHEME_PAUSED = True — every NEW ladder cell and LOCK answer check removed from the
  entry lists (nothing to label: no scheme cell had been written); comparators (RK3, corrected split ladder + own max,
  references, hot-bump setup) kept; the Taylor–Green 128³ order diagnostic kept, moved right after the reference check,
  with a 'base' variant added (the frozen scheme inside the arm, so the arm is self-contained); results/order_diag/
  (order_diag.md, order_diag.json, DONE) written by e26_tables.py --order-diag at the end of every group-T job and by
  the end job. Smoke gating relaxed accordingly (scheme step gates only on TGV 128³). Spec amended.
