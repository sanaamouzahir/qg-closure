# E35 — Robustness and cost arms (non-ML): LOG

## 2026-10-13 12:50 EDT
Spec filed (`spec/E35_spec.md`, version 1). Laptop part (§1) may start now, behind L-A2 §2b and the improvement queue; cluster part (§2) waits for E33 T8 and runs alongside E34. Every arm is a switch, off by default, bit-identical when off; identity logged before READY.

## 2026-10-13 13:55 EDT — lane L (code, Opus): spec versions held
- Read whole, version lines and changelogs: SPEC_INDEX **version 3** (13 Oct 12:50), E35 spec **version 1** (13 Oct 12:50).
  Cross-checked for overlap (nothing repeated, no ML item): E31 v2.3 (§4.6(a)(b), Table 1, ramp), E33 v1.2 (T2–T5, T4a),
  E34 v1.1 (Arm 1 heat-CG tolerance, Arm 2 guard reference), L-A2 v1.2, L1 v1.1.
- Scope: E35 §1 (laptop) only; §2 (cluster) untouched until E33 T8. Code only; launches by a Sonnet launcher after READY.
- No runner hook needed: e31_run.py is imported read-only and every switch reaches the scheme through names the runner and
  the solver modules resolve at call time (RUNNER_HOOKS.md therefore not created).

## 2026-10-13 14:15 EDT — lane L: spec update received (coordinator)
- Spec versions now held: **SPEC_INDEX version 4** (13 Oct 14:05; version line, E36/E35 rows and the run order read),
  **E36 version 1** (13 Oct 14:05; version line, §5.4 table and the "kept whatever E36 shows" list read), **E35 version 1**.
- Effect on E35: arms **R6, M1, M9, R9 (and its literal variant R9d), R10 (d001, d002, rh, and the R10 one-step RK3 jobs)**
  are **HELD for E36** (E36 v1 §5.4). Their code stays written and tested; in code/queue_E35.txt they are commented
  '#HELD_E36' at the end (143 items) and run only on Sanaa's ruling after E36's verdict table. Independent arms
  (R1, R2, R3, R4, R5, R7, R8, R11, M2–M8) keep their order.

## 2026-10-13 15:25 EDT — lane L: code, checks, launch plan
**Code (code/):** e35_common (bootstrap: E31 runner read-only on the laptop CPU, float64, stock JAX-Fluids 819edcd on
PYTHONPATH asserted, every output redirected into E35, base install in run_entry's order) · e35_arms (every switch, off by
default) · e35_steps (saved-step registry, controls rule, arm rows) · e35_save (§1.1 CPU rerun of each Stage-0 ceiling cell
to its first failing step; dumps fail + 2 controls; CPU-vs-GPU trajectory table) · e35_replay (§1.2–1.4 one step × one arm
× one fresh process; base replay bitwise vs the saved CPU step; L1-source steps through l1_rep.job_rep; R10 RK3 one-step
job) · e35_march (§1.5 cost arms on short 64³ marches) · e35_m8_design (degree-4 denominator + ρ map) · e35_m9_1d (1D ε
signature) · e35_tables (§1.6 screening table from result JSONs only) · e35_checks · e35_plan · e35_queue.sh.
How the switches reach the scheme (no runner hook): cfg arms R1/M2/M3/M4 by wrapping e31_run.step_setup; step-loop arms
R2/R5/R6/R9 by StepR35 = e10_reuse.StepR.run's verbatim source with 4 marked insertions compiled in e10_reuse's namespace
(anchor drift check); R3 + a pass-through recorder on the S8-shim predictor; R7/M6/M7 by wrapping o1_gpu.make_mheat_r2;
R8 by wrapping e8_scheme.MHeat.__init__; R4 = E33 T3a code (imported); R11 = e31_run's own +jvp; R10 = L1's limiter switch
(imported) + tangent products, history re-evaluated.

**Checks logged:**
- Unit (pure, e35_checks --unit): PASS — EW η incl. safeguard, Armijo, cycle test, θ bisection, f-laws per arm, controls
  rule, 4 StepR35 anchors found once each, L1-path tangent class = e31_run.jvp_cls verbatim, E33 hooks present, the 15
  registry rows match the recorded GPU entries (case, M, failing j, clause), every spec arm present. results/checks/unit.json
- Identity on the full E31 stack, 8³ E8b toy context (production step code), S / H (item 5) / K (chord rebuilt):
  base × 2 and off_all (every machinery installed, every switch off: StepR35, predictor recorder, R8 patch, heat wrapper,
  step_setup wrapper) **bit for bit at every step on all three**. Every arm ON runs with its f-law holding per step;
  forced-path tests (TEST MODE env, never in the queue): R9 rescue (two halves, f accounting, ts1-defect estimate), R9d,
  R3 bisection (θ found, u⁰ admissible), R2 backtracking (+2 f per rejected α), M7 warm start (44.9 vs 47.9 CG its per
  M⁻¹, same passes), M6 float32 CG (138 solves, no dtype issue), install_l1 path (R1, R4-H, R6, R8, R9, tangent copy).
  results/checks/toy.json, results/checks/toy/*.json
- Real state, laptop CPU: TGVm_64 10× (ramp + 1 step) base run twice **bitwise identical** (3 steps, f-laws hold, peak
  1.56 GB, 234 s). The remaining real-state checks (TGVm off_all; B2_64 5× base×2 + off_all with the limiter switch in hard
  mode; blast 1× save → base replays bitwise → off_all replay → R2 / R10 replays → RK3) were running in an L-A2-safe window
  when Claude Code stopped my background runner for low system memory (15:05; nothing was holding L-A2; I stopped the
  leftover runner PID 32996 myself, not restarted). They are now the FIRST items of the queue ('chk_*', 17 items) and the
  queue STOPS if any of them fails (e35_queue.sh exits 2; --eval identity / --eval e2e decide).
- M8 / M9 smoke (scratch output): M8 runs end to end (degree-4 poly-exact system consistent, rank 24); M9: os1e-7 override
  vs production step bitwise at M = 16.

E35-L READY (see the next entry for the command list).

## 2026-10-13 15:30 EDT — E35-L READY (commit below) — command list for the Sonnet launcher
Priority (SPEC_INDEX v4): E36 first; then L-A2 §2b and the X1 queue before E35. Gate (built into e35_queue.sh): an item
starts only with **no L1 / L-A / X1 python process AND free RAM ≥ max(1.5 GB, the item's estimate)**; it yields (own PIDs,
by number) if one appears or free RAM < 0.75 GB.
1. Fetch (read-only, one batch, ORCD access rule): results/plan/fetch_list.txt (6 state folders: KHr_64, KHm_64,
   SLABprm_64, BLOBcm_64, H1_128, HOTCOND_64; 12 reference files for the short marches' end errors).
   The first 17 queue items need nothing fetched (TGVm_64 / B2_64 states already on the laptop).
2. Run, from experiments/E35_robustness_cost_arms/code (Git Bash), in the background:
     nohup bash e35_queue.sh > ../logs/queue.out 2>&1 &
   Stop between items: touch code/STOP_E35. Done markers: code/queue_E35.done; failures: code/queue_E35.failed.
3. Queue order (code/queue_E35.txt, 543 items, generated by `python e35_plan.py`):
   a. 17 gate checks 'chk_*' (real-state identity S + K, blast 1× save → base replays bitwise → off_all → R2 / R10 /
      RK3 code-path checks; `--eval identity`, `--eval e2e`). **Any failure stops the queue: report to the code lane.**
   b. saves (64³ first; blast WENO5-Z 200 steps and the two 128³ cells last); c. base replays of every saved step;
   d. robustness arms R1, R2, R3, R4, R5, R7, R8, R11 (fail slot + both controls); e. cost marches base, M5, M2 (m 5/20),
   M3, M4, M6 on TGV 64³ / P3 / KH largest Mach / cloud linear at 5/10/20/40× (10 intervals); M7 with its pe_run base
   (spec: only if Stage 2 picks pe_run — skip until then); f. M8 design (numpy); g. tables (`python e35_tables.py`
   -> results/tables_E35.md = Stop 1 screening table).
   **HELD for E36 (commented '#HELD_E36', 143 items): R6, M1, M9, R9, R9d, R10 (d001/d002/rh) and the R10 RK3 jobs.**
4. Not on the laptop: TGVL128_x245 (Taylor–Green 128³ 245×; kept space ~10 GB) → cluster single-step job, no driver yet.
Laptop memory per item: 64³ S cap-hit steps ~5.5 GB (kept space 200 pairs), 128³ heaters 4.5–6 GB, blast/cloud/slab ~2 GB.
