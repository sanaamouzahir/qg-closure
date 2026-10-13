# X1 — autonomous improvements: log (EDT)

## 2026-10-12 ~20:00 — start
- Read: AUTONOMY_ORDERS_20261012, SPEC_INDEX, E31 v2.2 (whole), E31 ORDERS + rulings 1–11, E33 v1.1, E34 v1.1, L1 v1.1,
  LA v2.1, LA2 v1.1, weekend ledger parts A (cost sections A.35–A.37), B (whole), E (E.0, E.5–E.9).
- ORCD queue at 19:55: E31 lanes R, S, DH, DS, K running/pending → no X1 GPU job (orders: only when E31 queues drain).
- Laptop: L1 replay (PIDs 15836/48752) running on cores 0–9. X1 runs below-normal priority pinned to cores 10–13.
- Data fetched read-only (x1_fetch.sh = copy of L1's l1_fetch.sh): E4 states TGVr_64, TGVm_64 (15 MB each) → data/exp;
  E31 lane-DS references TGV64 h4_{0,2,5,10,20,40,200}, TGVm_64 h4_{0,2,5,10,20,50,400} → data/ref (gitignored).
- Ledger: IDEAS.md (7 ranked ideas, 13 dropped with reasons).
- Offline exact what-if of the E1 factor over all 62 Stage-0 base cells: results/e1_whatif.json (x1_e1_whatif.py).
  F = 0.3: −18 to −22 % whole-cell f on KHm 5×, TGVm 10×, 20× (skipped update median 0.11–0.29 e_est).
  F = 1: also H1 450× −17 %, Q1a 300× −19 %, Q1a 90× −12.5 %. Small M (1×, 2×): no change.
- Laptop driver code/x1_run.py: e31_run imported read-only, every path redirected into X1, variants base / i3 / i5 /
  e1f<F> installed in-process. Smoke X1|TGVL_64|x10|base (2 intervals) launched.
- 20:00 Smoke X1|TGVL_64|x10|base (2 intervals): reproduces the GPU Stage-0 cell OURS|TGVL_64|x10|base exactly in
  passes / inner its / n_f / heat-CG per M⁻¹ on both ramp steps and j=2; G⁰ agrees to 1e-10 relative (CPU vs GPU
  round-off). Laptop t_f = 1.12 s (4 cores, loaded). Harness validated. Smoke entry moved to data/smoke.
- 20:05 Queue started (code/queue.txt, x1_queue.sh): TGVm_64 10×/20× base vs e1f0p3; TGVL_64 5/10/20/40× base vs i3;
  i5 at 10×/20×; e1f1 bracket.
- 20:54 X1|TGVm_64|x10|base done: f_total 1122 (= the GPU Stage-0 cell's 1122), err_end 6.913e-9 at 400 units,
  wall 3102 s (laptop CPU, loaded; walls not comparable to GPU).
- ~21:40 Coordinator: L-A Arnoldi waiting for RAM while X1 ran → breach of the laptop priority rule. Stopped my own
  PIDs (19036, 9824, 8144, 41284); the e1f0p3 cell (25/40 steps) wrote nothing and stays queued. Incident logged in
  docs/INCIDENT_LOG.md. x1_queue.sh now gated (start only with no L1/L-A python process and ≥ 4 GB free RAM; a running
  cell yields if either appears / RAM < 2 GB). Queue restarted gated: WAIT (2 L1 procs, 1 GB free).
- 22:10 ORCD: E31 lanes still running/pending on both partitions → no X1 GPU job. Laptop: L1 128³ RK3 jobs (~2 h), then
  L-A1 Arnoldi, then L-A2 → the gated X1 queue (bash PID 42332, nohup) waits and runs unattended once the laptop is free;
  entries land in results/entries; analyse with `python code/x1_compare.py` (pairs each arm with its base, recomputes
  ratios, checks the laptop base against the GPU Stage-0 cell). Block-GCRO unit test (`python code/x1_gcro_block.py`,
  ~1 GB RAM) not yet run (gated on the same condition). Hand-back to the coordinator with the offline result.
- ~22:45 Block-GCRO unit test (code/x1_gcro_block.py; dense 1080-dim model, 5 passes with kept space carried, caps 200 and 25): PASS — inner counts, cycles, statuses, kept sizes identical; solutions agree to <= 2e-15 relative.
- 2026-10-13 Coordinator order received: no deletions of any kind until Sanaa reviews another study's permission incident; deletion candidates go into the report as lists only; a denied tool call is stopped and reported, never retried in another form. X1 has deleted nothing (the smoke entry was moved to data/smoke, not deleted); no tool call has been denied. The queue scripts delete nothing.
- 2026-10-13 09:35 Overnight: the e1f0p3 cell restarted at 22:59, then yielded at 23:07 when L1/L-A came back (killed own PID 31852; nothing recorded). Since then the gate stays closed: no L1/L-A process, but only 1–2 GB of RAM free, so a non-L1/L-A user holds the memory. Claude Code reaped eight of my idle background wait loops for low memory (wait loops only, not cells); they are not restarted. Queue bash 42332 is alive and gated. No X1 result since the TGVm 10× base cell.
- 2026-10-13 ~11:50 Coordinator (Sanaa wants the queue running): start gate 4 GB -> 1.5 GB free, yield 2 GB -> 0.75 GB;
  order: item 3 and item 5 on S first, then E1 factor 0.3, then the rest. Stopped my queue bash 42332 to change it.
- Memory check before relaxing the gate. Probe cell X1|TGVL_64|x10|i3, 2 intervals, entry in data/probe (x1_probe.sh,
  same guards). Peak working set of the cell process: 1.63 GB (psutil peak_wset, now recorded in every entry). Lowest
  system free RAM during the probe: 1.89 GB, from ~2.37 GB at the start, so the observed drop is ~0.5 GB (Windows
  reclaims standby pages). Verdict: a 64³ cell fits under the 1.5 GB start / 0.75 GB yield gate.
- Probe preview only (2 intervals, not a result): with item 3, ramp steps take 3 passes vs 2 and the first Δt step 4 vs 3,
  but f is 17 vs 18 per ramp step and 24 vs 32 at j=2. The f-law with c_v = 1 holds on all 3 steps.
- 12:09 Queue restarted, reordered (code/queue.txt): TGVL_64 10/20/5/40× base, i3, i5; then TGVm e1f0p3; then the rest.
- 2026-10-13 ~12:30 Spec versions held (version lines and changelogs read; every [2.3] / [1.2] passage read, plus E31
  §4.5, §4.6, §7 in full): SPEC_INDEX v2 (13 Oct 12:15), E31 v2.3 (13 Oct 12:15), E33 v1.2 (13 Oct 12:15),
  E34 v1.1, L1 v1.1 (closed), LA v2.1 (done), LA2 v1.2. Bearing on X1:
  - E33 v1.2 now has T2e (factor 0.3), T3c (item 3 on S) and T5 (item 5 on S/K). T3c and T5 are conditional on X1's
    laptop measurements. E31 v2.3 §7 takes block orthogonalisation into Stage 3 with a 3-cell identity check.
  - SPEC_INDEX v2 still names a 4 GB gate for this queue. The coordinator's later order (Sanaa: queue running;
    1.5 GB start / 0.75 GB yield) is what the queue uses. Noted here as a discrepancy for the reviewer.
- Role rule (SPEC_INDEX v2, coordinator): Opus writes code only; Sonnet launches and monitors. The queue already
  launched (bash, 12:09) continues as it is. Any NEW cell type or code change is posted here as "READY <sha>" with its
  checks logged, for a Sonnet launcher. Deletions: written list, Sanaa's yes; no kills by process name. X1 only ever
  stopped its own processes by PID, after listing them by command line.
- 12:25 YIELD as designed: an L1/L-A python process appeared (2 procs, 1820 MB free) while X1|TGVL_64|x10|base ran; the queue stopped its own PID 13680. Nothing recorded; the cell stays queued and restarts when the gate reopens.
- 2026-10-13 ~14:15 Spec versions held: SPEC_INDEX v4 (13 Oct 14:05); E36 v1 (14:05, new; read in full); E35 v1 (12:50;
  header and the lines bearing on X1 read: §1.5 cost arms use the X1 harness, R6 lagged slope); E31 v2.3; E33 v1.2;
  E34 v1.1; L1 v1.1 (closed); LA v2.1 (done); LA2 v1.2.
- Coordinator: E36 (exact products) has priority; E33 T3b and T5 wait for E36's verdict. The X1 item-5 cells (they
  feed T5) are moved to the back of code/queue.txt, marked "held for E36". The item-3-on-S cells (T3c) and the rest
  keep their order.
- Observation for the reviewer: E36 §1 switches item 3 off together with FD products, but its §5.4 verdict table
  lists only T3b and T5. T3c (item 3 on S, a lagged FD product) appears to belong to the same class. Kept in order
  as the coordinator ordered.
- Queue state: WAIT (2 L1/L-A python procs; 1.1–1.8 GB free); the 10× base cell has not completed.
