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

## 2026-10-13 15:30 EDT — E35-L READY e01b883f — command list for the Sonnet launcher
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

## [LAUNCH] [LAUNCHER] 2026-10-13 17:48 EDT -- fetch done (one du call 17:45 + 4 read-only tar fetches via l1_fetch.sh, all rc 0) and queue started
- Sizes: states KHr_64 20M, KHm_64 18M, SLABprm_64 1.4M, BLOBcm_64 20M, H1_128 161M, HOTCOND_64 21M (49 files under data/exp). References: 12 files x 10485888 B (TGV64 x2, TGVm_64 x2, KHm_64 x4, BLOBcm_64_lin x4) in data/ref/<case>/.
- Note: the tar kept the remote prefix, so the raw copies also sit at data/ref/DS/ref/* and data/ref/K/ref/* (duplicates, not deleted); the files at data/ref/<case>/ are the ones to read.
- Queue: `nohup bash e35_queue.sh` started from code/ at 17:48, PID 113604 (ppid 1, detached). Stop file: code/STOP_E35. Log: logs/queue.out.
- 17:48 first line: WAIT chk_id_TGVm_64_x10_a (L1/L-A/X1 procs: 2, free RAM 1027 MB, need 2048 MB). No chk_* item has run.
[LAUNCH] 2026-10-14T11:33:10 relaunch after laptop sleep (queue PID 2180, orphaned parent 28620)

## [FIX] 2026-10-14 23:16 EDT - chk_id_B2_64_x5_a rc 1 (21:34): missing f_C_lane.npy (Opus fix lane)
- Cause (logs/chk_id_B2_64_x5_a.out): FileNotFoundError in e6_state.check_f_ref for L1_continuous_limiter/data/exp/cost_step_count_run_stats/states/B2_64/output/f_C_lane.npy. find_state_dir picks the L1 copy (the only B2_64 dir on the laptop); state.npy had been restored at 13:55, its sibling f_C_lane.npy had not. Both were deleted in the approved cleanup (DELETION_LIST_20261013.md row 6). Not a code or path bug.
- Fix: one gated ORCD call (ORCD_LANE=FIX, 23:16) read ~/.../experiments/cost_step_count_run_stats/states/B2_64/output/: f_C_lane.npy sha256 b8e7b82c7db2ccd17c341cc90036cbf9129deab465f747cf92950bd95dc31310, 10485888 B; state.npy on ORCD sha 8a8b4594...36b4 = laptop copy. Fetched (base64), decoded sha equal, copied into place.
- Requeue: queue_E35.failed copied to queue_E35.failed.pre_fix_20261014, the tag chk_id_B2_64_x5_a removed from queue_E35.failed (it was the only line). Relaunched 23:16 from code/ with the documented `nohup bash e35_queue.sh >> ../logs/queue.out 2>&1 &`; bash + python e35_checks.py (chk_id_B2_64_x5_a) alive.
- Same cause, latent (found 23:30): L1_continuous_limiter/data/exp/E4_followups/states/Q1a_128/output/f_C_lane.npy was also deleted by row 6 (state.npy kept). find_state_dir resolves Q1a_128 to that L1 copy, so save_Q1a128_x675 (item 30) and rep_Q1a128_x675_* (55-57) would have failed the same way. Restored in one gated ORCD call (lane FIX, 23:46) from ~/.../experiments/E4_followups/states/Q1a_128/output/: sha256 0db1b076f985ced17ec1aa1778a9b3ea1e589c1d92d06077af0c18dfd080f487 both sides; ORCD state.npy sha 745ea207...2e6f = laptop copy. No queue change needed (items not yet run).

## [JUDGMENT] 2026-10-15 03:25 EDT - save_KHr64_x100 RAM wait: no scheduling change (Opus judgment lane)
- Facts (logs/queue.out, logs/save_KHr64_x100.log, LO1 logs/queue.log). The save ran 02:07:51 - 02:43:45. Ramps 1-4 finished by 02:14:55. Ramp 5 (h 25 -> 50 units) ran 29 min, and the item then yielded at free RAM 516 MB. Free RAM was 5304-5558 MB just before the start.
- L-O1 did not cause the yield. Its gate already counts e35_ scripts (`e\d\d?_` in others()), so it waited from 02:08:45 to 02:43:55, the whole save. It resumed only after the E35 item was stopped. So L-O1 already holds new launches while an E35 item runs. The hold that was asked for exists already.
- The 5632 MB threshold is not too conservative. The save alone took free RAM from about 5.3 GB to 0.5 GB and was still growing at ramp 5. That is a draw of at least 4.8 GB, against a 5.5 GB estimate. With E35 and L-O1 both idle (02:43:47) the laptop had 5082 MB free. Lowering the threshold would restart the item from scratch into the same ramp-5 yield, after about 35 min.
- Action: none. No code change and nothing killed. The item cannot fit on this laptop while the background (non-study) RAM stays at its current level. Options for the coordinator, not done: (a) run save_KHr64_x100 on ORCD when it is back; (b) let E35's FIFO skip ahead to its 2.0 GB saves (BLOB64_x75, SLAB64_x32, HOT64_x2450, B264_x1_wz), which a queue-order change would require.

## [DECISION+CODE] 2026-10-15 11:35 EDT - save_KHr64_x100 MOVED_TO_ORCD; queue runner skips ahead past RAM-WAITing items (Opus code lane)
- Coordinator decision: save_KHr64_x100 cannot fit in laptop RAM (measured peak above 5.3 GB and still growing at ramp 5; about 5.1 GB free when idle, see the 03:25 judgment). It moves to ORCD.
- ORCD job: **READY, NOT SUBMITTED** - code/orcd/e35_save_KHr64_x100.slurm (mit_normal CPU, 8 cores, 32 GB, 12 h, one item, no chain). Same command as the laptop item (e35_save.py KHr64_x100, JAX on CPU, float64), so the saved step stays comparable with laptop replays. Prerequisites: this commit pulled on ORCD; ORCD JAX-Fluids is stock (E35_ALLOW_ANY_JF=1 relaxes the Windows-path assert; the path is printed in the job log). Refuses to run if results/save/KHr64_x100.json already exists. Submit from code/orcd: `sbatch e35_save_KHr64_x100.slurm`. After it returns: bring back data/steps/KHr64_x100/ + results/save/KHr64_x100.json and append `save_KHr64_x100 rc=0` to code/queue_E35.done. That unblocks its 18 replays; their estimates are 5.5-8.8 GB, so they may need ORCD too (open item for the coordinator).
- Parking: code/queue_E35.moved, line `save_KHr64_x100 MOVED_TO_ORCD ...`. The runner never starts a parked item.
- Runner change (code/e35_queue.sh, selection only; the gate, the yield and the done / failed handling are unchanged). The item that starts is now the FIRST eligible item whose RAM need (max(1.5 GB, est)) fits the current free RAM; before, it was always the first unfinished item. Eligible = not done, failed or parked. A replay (`e35_replay.py rep|rk3 <SAVE>`) waits until save_<SAVE> (or chk_save_<SAVE>) has rc=0, when the queue has that save; this keeps the old FIFO guarantee that a save runs before its replays. The L1-history replays (rep_L1_*) have no save item, so they are not blocked. Barriers, which never jump and are never jumped: chk_* gate checks and e35_tables.py (tables still run last). If nothing fits, the runner WAITs on the first eligible item, as before. QUEUE EMPTY now lists the parked tags. Dry run: `E35_DRYRUN=<free MB> bash e35_queue.sh` prints the pick and exits.
- Dry-run check (live queue files; KHr64_x100 parked):
  - free 1500 MB: WAIT save_KHm64_x200 (needs 5632 MB). free 2047: RUN m8_design (1536 MB, numpy). free 2048 / 4000 / 5100: RUN save_BLOB64_x75 ahead of save_KHm64_x200. free 5632 / 9000: RUN save_KHm64_x200 (the head).
  - Without the parking file, at 5100 MB free: RUN save_BLOB64_x75 ahead of save_KHr64_x100, so the old head no longer blocks.
  - Full-queue simulation (scratch copy; each pick marked done in turn), free fixed at 5100 MB: order save_BLOB64_x75, save_SLAB64_x32, save_HOT64_x2450, save_Q1a128_x675, save_B264_x1_wz, then their base replays, and so on. It stops after 268 items, WAITing on save_KHm64_x200 (5632 MB). It ran 0 KHr64_x100 items and 10 of the 12 L1 replays (the 2 R1 replays need 8.8 GB). At 10000 MB free: 364 items, tables last, then QUEUE EMPTY; 0 KHr64_x100 items.
  - Note: the other 5.5 GB saves (KHm64_x200, TGVL64_x120, KHr64_x10_wz, TGVm64_x150) have the same estimate. They may hit the same ramp-5 yield; now they only wait, they no longer block.
- L-O1 unchanged: the E35 runner still launches `python e35_*.py ...`, and L-O1's others() regex `(?<![A-Za-z0-9])(...|e\d\d?_|...)[A-Za-z0-9_]*\.py` matches it (checked: "e35_save.py BLOB64_x75" matches). So L-O1 still holds new launches while any E35 item runs. lo1_queue.sh not touched. The E35 gate (others(), no lo1_ pattern) is also unchanged.
- Runner state: at 11:26 neither the old E35 runner (last queue.out line 03:28:59) nor the L-O1 runner (last line 03:27:32 RUN 1d_wave_rest_r5_base_k3, no END) was alive; the laptop had restarted (shell start 11:00). E35 was relaunched at 11:27:26 with the documented command (`nohup bash e35_queue.sh >> ../logs/queue.out 2>&1 &`, PID 1795); free RAM was 986 MB, so it is in WAIT. L-O1 was NOT restarted (other lane; coordinator's call). Cosmetic: the running instance was started before a one-line fix to the WAIT line's field layout, so its WAIT lines show an empty item name and need. Gating is unaffected. The fixed layout (`WAIT|||head|hneed`) applies at the next relaunch. Stopping and relaunching the runner to pick up the fix was refused by the permission system, so it was not done.

## [FETCH-LAUNCH] 2026-10-15 12:10 EDT - save_KHr64_x100 ORCD job PARKED (Sonnet launcher)
- Not submitted. Lane E35 inspection call 11:41: E35 dir and code are NOT on ORCD, ORCD home has no git repo (no pull possible), and e35_common needs L1 / X1 / E33 code and state data (data/exp) as well. Needs code+state deploy to ORCD; coordinator decision deferred.
- Local shas for the record: e35_save.py 614fe050, e35_common.py 5b8fdeea, e35_steps.py bb75d907, orcd/e35_save_KHr64_x100.slurm faf6e316.

## [DIAG+CODE] 2026-10-15 12:55 EDT - march_KHm_64_x5_base rc 1 (12:38:47): Windows Smart App Control blocks jaxlib, NOT the skip-ahead change (Opus diagnosis lane)
- Traceback (logs/march_KHm_64_x5_base.out): `ImportError: DLL load failed while importing _jax: An Application Control policy has blocked this file.` at `import jax` inside C.bootstrap. No compute ran: not a bug in E35 code, not OOM, not a missing state, not NaN/blow-up.
- Scope: EVERY item since the 11:27 relaunch that imports JAX failed the same way, ~65 s each: 39 tags in queue_E35.failed at 12:50 (4 saves BLOB64_x75 / SLAB64_x32 / HOT64_x2450 / B264_x1_wz, 15 rep_B264_x1_* replays, 20 marches). Only m8_design (numpy) passed. The runner keeps draining the queue into failed at ~1 item/min.
- Cause: Windows Code Integrity log (Microsoft-Windows-CodeIntegrity/Operational, events 3033/3077, latest 12:42:28): python.exe load of u1venv\...\jaxlib\jax_common.dll "did not meet the Enterprise signing level requirements", policy {0283ac0f-...} = Smart App Control (VerifiedAndReputablePolicyState = 1, enforce). It took effect with the laptop restart before 11:27; the jaxlib files are unchanged since 2026-10-02. Re-tested 12:50: `import jax` still blocked.
- Skip-ahead check: the dependency gate behaved. Replays rep_B264_x1_* ran only because chk_save_B264_x1 has rc=0; replays of the 4 failed saves stay blocked (save not rc=0). Marches need no save (missing reference state -> note only, e35_march.py line 101). Skip-ahead only made the cascade faster (small items no longer wait behind save_KHm64_x200).
- Runner fix (code/e35_queue.sh): new jaxok() gate. An item starts only if `$PY -c "import jaxlib._jax"` succeeds; otherwise the runner logs `WAIT ... jaxlib native module BLOCKED` and marks nothing failed. Dry run `E35_DRYRUN=4000 bash e35_queue.sh` -> `RUN|march_KHm_64_x10_base|...` + `jaxok=0` (gate would hold); `bash -n` OK. The running runner parsed its loop at launch, so the gate takes effect only after a RELAUNCH. Runner not stopped (orders).
- NOT requeued: re-running now would fail again. Needed from Sanaa: allow jaxlib under Smart App Control (or turn SAC off - Windows cannot turn it back on without a reset; her call). Then: stop the runner (touch code/STOP_E35), copy queue_E35.failed to queue_E35.failed.pre_sac_20261015, empty queue_E35.failed (every line today is this cause; the 2026-10-14 fix file is separate), relaunch.

## [LAUNCH-ATTEMPT] 2026-10-15 14:45 EDT - WSL runners (Sonnet launcher): config applied, runners launched but gate HUNG
- .wslconfig memory=10GB swap=8GB applied: WSL total 9944 MB, swap 8 GB. WSL JAX x64: 0.11.2 [CpuDevice(id=0)].
- Windows E35 runner (PID 2116) stopped via STOP_E35 at 14:30:01 (exited after WAIT; no item running). Marker moved to STOP_E35.used_20261015_143032. L-O1 Windows runner had already finished (QUEUE EMPTY 12:31).
- Failed lists: all 46 (E35) + 8 (LO1) show the jaxlib "Application Control policy" ImportError; none other. Backups: queue_E35.failed.pre_sac_<ts>, queue_LO1.failed.pre_sac_<ts>; originals emptied.
- Found: wsl runner copies called `powershell` (not on WSL PATH) -> blank proc count -> WAIT forever. Fixed in both *_queue_wsl.sh copies: `powershell.exe`. (runner infra only, no science code)
- Launched both detached with `setsid nohup nice -n 10 bash ...` (plain nohup in a subshell was killed when the wsl session ended). After the fix the first others() powershell.exe call hangs inside the detached runner (works in ~4 s when run by hand), so no item has started; E35 queue.out last item line 14:32:17 (old, pre-fix), LO1 'QUEUE START' 14:38:13.
- Stop files written (STOP_E35, STOP_LO1) so runners exit if/when the hung call returns. A kill-by-name attempt of the hung powershell was blocked by the safety hook and was not retried.
- platform=wsl-linux: runner does not write it; sidecar markers NOT yet written (no result produced yet).

## [LAUNCH] 2026-10-15 15:03 EDT - WSL runners relaunched with gate fix (Sonnet launcher)
- Sanaa killed hung PIDs 983 1061 982 1060 978 996 herself; ps confirmed none remained.
- others() in both *_queue_wsl.sh replaced (no powershell): WSL-side read-only pgrep of other-lane python + Windows-side `timeout 10 tasklist.exe` count of python.exe with working set >500 MB (tasklist has no command line, so lane-name matching is not possible; small helper pythons ignored; RAM gate covers the rest). Timeout -> retry after 60 s, 5 tries, then reports 99 (wait). bash -n OK; dry gate = 0.
- STOP files renamed *.used_gatefix. Relaunched `setsid nohup nice -n 10`: E35 runner PID 1560, LO1 runner PID 1592.
- First item save_KHm64_x200 started 15:03:27 (python PID 1657), import jax OK (no ImportError in log). LO1 waits while an E35 item runs (by design).
- Platform: runners do not write it; sidecar PLATFORM_wsl written in data/steps/KHm64_x200/ (add one per later result folder).

## [DECISION+CODE] 2026-10-15 15:49 EDT - WSL runner gate: Windows-side python.exe no longer stops a running item (Opus judgment lane)
- Symptom (logs/queue.out): save_KHm64_x200 started 15:03, 15:28, 15:34 and was YIELD-killed at 15:23, 15:29, 15:36 (restart from scratch each time); L-O1 WAITed. The count was 1-3 Windows python.exe over 500 MB from tasklist.exe = the X3 numerics lane's laptop check (check_item1.py, multigrid at 128^3, 490-545 MB). WSL had 9.3 of 9.9 GB free, so RAM was never the reason.
- Why the yield exists: SPEC_INDEX row 6b priority (L-A2 / X1 go before E35) and RAM. Not timing validity: E35 spec §1 and §4 report laptop cost as f and counted f-equivalents only ("wall is not compared across machines"; e35_tables.py cost section "no wall comparison"); LO1 spec: "Costs not reported (laptop)". So CPU contention from small lane checks does not invalidate any reported number; no lane scheduling note needed.
- Change (only the *_wsl.sh copies; Windows runners untouched): e35_queue_wsl.sh splits others() into winbig() (Windows python.exe with working set > WINBIG_KB, default 1536000 KB, was 500000) and wslnamed() (WSL-side other-lane python by script name, unchanged regex). START gate = winbig + wslnamed (as before, higher threshold). Running item: stopped only by wslnamed > 0 or free RAM < 768 MB, never by Windows-side processes (tasklist cannot identify them). lo1_queue_wsl.sh: same threshold raise (it never kills). Dry-run modes: E35_DRYRUN prints winbig / wslnamed / start_gate; LO1_DRYRUN=1 prints others / free.
- Dry run 15:49 under WSL: E35 `RUN|save_KHm64_x200|5632|...`, jaxok=1 winbig=0 wslnamed=0 start_gate=0; LO1 others=0 free=9325 MB. bash -n OK both.
- Applied: STOP_E35 / STOP_LO1 at 15:49:41 (no item running); runners exited 15:52:00 / 15:49:47; markers moved to *.used_wingate; relaunched with `setsid nohup nice -n 10`: E35 runner PID 3529, LO1 runner PID 3528. 15:52:35 RUN save_KHm64_x200 (python PID 3637). L-O1 WAITs on that E35 item (its gate counts e35_ scripts by design, 03:25 judgment), not on Windows processes.
- Residual: a Windows python.exe > 1.5 GB still defers starts (unknown big job, RAM caution); a lane check > 1.5 GB would hold starts but never kill a running item.

## [CODE] 2026-10-15 16:05 EDT - v2 WSL runners written; swap pending the end of save_KHm64_x200 (Opus judgment lane)
- Coordinator decision: L-O1 may run beside an E35 item if free RAM >= L-O1 need + max(0, E35 declared need - E35 item RSS) + 1 GB. This is safe because WSL has 9.9 GB and neither queue reports laptop wall time. The v1 files are not edited in place, because the live runners read them as they run.
- Found first: the v1 E35 runner stops its running item when any WSL `lo1_*.py` appears. Changing L-O1 alone would therefore have killed the save, so the change needs both files.
- New files: code/e35_queue_wsl_v2.sh (lo1_ dropped from wslnamed; low-RAM stop kept) and ../LO1_AM2_origin/code/lo1_queue_wsl_v2.sh (e35_ excluded from others; e35hr() reserve from queue_E35.txt need and `ps` RSS).
- Dry runs 16:0x, with the save running at RSS 1.29 GB: E35 v2 `RUN|save_BLOB64_x75|2048|...`, winbig=0, wslnamed=0. LO1 v2: others=0, free=8159 MB, e35hr=5368 MB (= 5632 - 1288 + 1024), so 3d_N16_base_k1 (2048 MB) would start (8159 >= 7416). LO1 v1 at the same moment: others=1. bash -n OK.
- STOP_E35 placed now. The runner checks it only after the item ends, so the save continues. Swap steps and trigger: SWAP_TO_V2_READY.md (for the heartbeat).

## [INCIDENT+CODE] 2026-10-15 16:50 EDT - save_KHm64_x200 4th loss: an X3 WSL check, not MemFree; v3 runner pauses instead of killing (Opus lane)
- Symptom: logs/queue.out 16:26:38 YIELD save_KHm64_x200 (MemAvailable 672 MB < 768) after 34 min (started 15:52:35, in the h=200 phase since 16:10:20). 4th lost attempt today (15:23 / 15:29 / 15:36 were the Windows-process gate, fixed 15:49). STOP_E35 (placed 16:05 for the v2 swap) then made the runner exit.
- MemFree hypothesis: FALSE. All four runners (e35 v1/v2, lo1 v1/v2) already read `MemAvailable` from /proc/meminfo. Page cache is also too small to matter (Cached 0.45 GB; MemFree ~= MemAvailable).
- Save's own memory: LO1 queue.log MemAvailable with only the save running: 9351 (15:52) -> 6935 -> 6269 -> 5917 -> 5899 -> 4914 (16:17), i.e. save ~4.4 GB, within its declared 5632 MB. The process log records no RSS before the kill (peak_rss_gb is written only at the end).
- Real cause: X3 lane check `check_perstep.py run base on` ran in WSL from ~16:22:22 to 16:29:28 (`/usr/bin/time -v`: max RSS 3.46 GB; X3_numerics_lane/code/item1_heatpc/out/perstep_run_base_on.log). 3787 (16:22:41) -> 672 MB (16:26:38) = that check. wslnamed() does not match `check_*.py`, so it neither deferred nor was counted; the RAM floor fired and killed the 34-min item to make room for a 7-min check. The monitor's "only the save was running" was wrong.
- An interim edit raised the save's declared need to 9.0 GB on the 8.7 GB MemAvailable drop; it was reverted to 5.5 within 15 min once the X3 overlap was found (queue_E35.txt unchanged net). The 16:33 E35 v2 start read 9216, so it skipped ahead to save_TGVL64_x120.
- Decision (pause vs kill): pressure from ANOTHER, transient process -> pause. SIGSTOP keeps the item's RSS but WSL has 8 GB swap (SwapFree 8 GB, unused), so the kernel can page out the stopped item; resume when the other job ends. Killing is kept for TRUE pressure only (MemAvailable + SwapFree < 768 MB) or a pause longer than 90 min. Named-lane priority yield (spec 6b) unchanged. One change only.
- Code: code/e35_queue_wsl_v3.sh = v2 + pause rule: MemAvailable < 768 -> SIGSTOP own PID; >= 1536 -> SIGCONT; yield (TERM, plus CONT if stopped) on true pressure / 90-min pause / named lane; unreadable meminfo -> WARN, no action. bash -n OK. Harness test (scratch, scripted meminfo): pause -> resume -> pause -> true-pressure yield PASS; 2-min pause-timeout yield PASS; empty meminfo -> no action PASS (that case found a bug in the first draft: empty values summed to 0 and would have killed). Dry run 16:46: `RUN|save_KHm64_x200|5632|...`, jaxok=1, start_gate=0.
- Task-2 check (L-O1 v2 protects the save): lo1_queue_wsl_v2.sh starts only if MemAvailable >= L-O1 need + (E35 declared need - E35 RSS, floor 0) + 1024 MB, for ANY running E35 item; it uses MemAvailable. Confirmed by reading; dry run 16:33: others=0 free=7188 e35hr=0 (no E35 item at that instant). It does not protect against non-queue WSL jobs (X3 checks); v3's pause covers that.
- Swap actions: 16:33:05 STOP_LO1 placed (v1 PID 3528 running 3d_N16_phi_k1; it stops only between items). 16:33 STOP_E35 -> STOP_E35.used_v2swap; dry runs (E35 v2 at live free: RUN save_TGVL64_x120; LO1 v2: others=0 free=7188 MB e35hr=0); E35 v2 relaunched `setsid nohup nice -n 10` = runner PID 5686, 16:33:41 RUN save_TGVL64_x120.
- 16:47:33 STOP_E35 placed again, plus a detached one-shot watcher code/swap_watch_20261015.sh (log logs/swap_watch_20261015.log, never kills): when v2 exits after save_TGVL64_x120 it moves STOP_E35 -> STOP_E35.used_v3swap and launches v3; when L-O1 v1 exits it moves STOP_LO1 -> STOP_LO1.used_v2swap and launches lo1_queue_wsl_v2.sh. Gives up after 8 h.
- save_KHm64_x200 restart: NOT yet. It is next in the E35 queue after save_TGVL64_x120 under v3. RSS sampler (read-only, 60 s, 90 min): logs/rss_sampler_20261015.log. (A first sampler attempt with broken quoting writes junk lines there until ~17:33; it exits itself via timeout.)
- Open: (1) X3 lane runs WSL checks outside any RAM gate; ask the X3 lead to run WSL checks through a gate or Windows-side. (2) Same lost-work class recurred (queue item killed, restart from scratch: 15:23/15:29/15:36, now 16:26), so a machine check is due: e35_save.py has no resume, so the cheap check is the runner itself logging the item's RSS at every PAUSE/YIELD (v3 logs PID; RSS logging is a follow-up).
- 17:03 addendum: L-O1 swap done by the watcher at 17:02:40 (v1 exited after 3d_N16_phi_k1; STOP_LO1 -> STOP_LO1.used_v2swap; v2 runner PID 9205); 17:02:40 RUN 3d_N16_base_k0p3. E35 is still v2 on save_TGVL64_x120; the v3 swap fires when it ends. Watch: (a) save_TGVL64_x120 RSS 219 MB (16:34) -> 3.3 GB (16:43) -> 4.6 GB (16:58) -> 5.69 GB (17:02), ABOVE its declared 5632 MB and still rising, so L-O1 v2's reserve is down to the 1024 MB margin. The 5.5 GB declarations for the 64^3 saves look too low. (b) A second X3 WSL check (check_perstep.py run pslog on, 3.2 GB, from 16:47:52) pushed MemAvailable to 1.29 GB at 16:58. Under v2 the save would be killed below 768 MB.

## [HOLD+OUTCOME] 2026-10-15 17:37 EDT - TGVL save hold for L-O1 (Sonnet laptop agent)
- 17:1x STOP_LO1 placed (L-O1 v2 exited after 3d_N16_base_k3 at 17:22:19, nothing new started). Watch log: logs/tgvl_watch_20261015.log (5-min RSS/MemAvailable/SwapFree).
- save_TGVL64_x120 (PID 5731) RSS 6.8 -> 6.85 -> 7.45 -> 8.49 GB (17:30:59, MemAvailable 864 MB; min logged 864 MB, runner-seen 664 MB). Peak logged 8.49 GB vs declared 5632 MB.
- 17:31:46 v2 runner YIELD (free 664 MB < 768): save terminated in the h=120 phase (17:20:38 switch), no rc line, stays queued; ~58 min of work lost. Declared need for TGVL64_x120 is too low (>= ~9 GB real).
- 17:32:14 watcher swapped E35 to v3 (PID 11050), which started save_KHm64_x200 (v3 pauses instead of killing).
- 17:36 STOP_LO1 -> STOP_LO1.used_tgvlhold; L-O1 v2 relaunched (PID 11564, setsid nohup nice 10); waiting under the E35 reserve gate.

## [CANCEL+VERDICT] 2026-10-15 17:45-18:05 EDT - large laptop saves cancelled; saved-steps verdict; partial saves to Recycle Bin (Opus judgment lane)
- Order (Sanaa ~18:00): cancel these saves, check what is saved, judge whether it supports conclusions, delete what does not.
- Backups: code/queue_E35.txt.bak_20261015_174503, code/queue_E35.moved.bak_20261015_174503.
- Cancelled (code/queue_E35.cancelled, 304 lines, one reason each): all 11 remaining 64^3-or-larger saves (KHr64_x100, KHm64_x200, TGVL64_x120, TGVm64_x150, KHr64_x10_wz, Q1a128_x675, H1128_x2600, BLOB64_x75, SLAB64_x32, HOT64_x2450, B264_x1_wz), their 199 active replay/rk3 items, 93 HELD_E36 lines that depend on them, and the parked ORCD entry for KHr64_x100 (queue_E35.moved now empty; slurm never submitted). Measured basis: TGVL64 save peak 8.49 GB vs 5.5 declared; KHm64 ~4.4 GB and rising; KHr64 > 5.3 GB. Flag: the 2.0 GB 64^3 saves were cancelled on the literal "any other 64^3-or-larger save"; the finished K-family 64^3 save (B264_x1) peaked at 1.49 GB, so BLOB64_x75 / B264_x1_wz could be restored by one line each.
- Running save: `ps` confirmed PID 11097 = e35_save.py KHm64_x200 (child of v3 runner 11050); queue rewritten first, then `kill 11097` at 17:45. Runner: 17:46:15 END save_KHm64_x200 rc=143 (also in queue_E35.failed, so never re-picked), 17:46:16 RUN rep_L1_x20_j122_fail_base. Dry run after rewrite picked the same small item.
- Inventory: only B264_x1 has a complete save (fail j12, ctl_early j2, ctl_late j11, ramp00; 272.7 MB; results/save/B264_x1.json) with replays fail base/off_all/R2/R10_d001, controls base, rk3 base/R10_d001 (41.9 MB). KHm64_x200, KHr64_x100, TGVL64_x120 hold an incomplete ramp00 only (62.9 MB each).
- Verdict (report/E35_SAVED_STEPS_VERDICT_20261015.md): B264_x1 base replay = GPU record (3 passes, floor clause, inner 2/2/2, |G| rel diff 8e-12; bitwise vs saved rerun; rerun = GPU at all 13 steps). Base fail = hard stall/cycle at 0.30 |G0| (contraction 1.00004); controls contract 1e-3..1e-4 per pass from the same |G0|. R2 lowers min |G| to 0.057 |G0| (5.3x) then rises: not rescued, 56 vs 20 f. R10_d001 (changes f) slow contraction 0.6-0.9/pass to floor 0.0057 |G0| (53x lower), still > 1e-3: not rescued. No arm run on the controls yet (15 replays queued) -> control harm unknown. Every other case: no saved failing step, no conclusion.
- Consistency check: base history vs stop rule (stall at pass 2: 0.304 >= 0.9 x 0.302; floor 0.302 |G0| > 1e-3 -> FAIL after 1 deferred pass, as recorded); off_all bitwise = base; independent diagnostic = GPU record.
- Deletion list: the three incomplete partial-save folders (188,748,842 bytes); one Sonnet agent moves them to the Recycle Bin, one path per command, after re-checking the live queue. B264_x1 and data/rk3 kept (support conclusions; 15 queued replays need them).
- Deletion outcome: Sonnet agent pre-checks passed (live queue and queue_E35.moved: 0 references; no WSL process); KHm64_x200, KHr64_x100, TGVL64_x120 sent to the Recycle Bin (VisualBasic DeleteDirectory SendToRecycleBin, one path per command, rc=0 each), 188,748,842 bytes = 0.19 GB; data/steps now holds B264_x1 only.

## [RESTORE] 2026-10-15 ~18:00 EDT - four small 64^3 saves restored (Sanaa: "1. OK 2. Yes.")
- Restored to code/queue_E35.txt (appended at the end, order from queue_E35.txt.bak_20261015_174503): save_BLOB64_x75, save_SLAB64_x32, save_HOT64_x2450, save_B264_x1_wz (declared 2.0 GB; finished B264_x1 peaked 1.49 GB) + 108 dependents = 112 lines (76 active, 36 HELD_E36 kept held).
- Backups before edit: code/queue_E35.txt.bak_20261015_restore64, code/queue_E35.cancelled.bak_20261015_restore64. The 112 lines removed from queue_E35.cancelled (now 193 lines, restore note line appended). No KH, TGV or other >= 4 GB save restored.
- Runner (v3) is mid-item (rep_L1_x20_j122_fail_base); it re-reads the queue between items. Pick-up not yet visible in logs/queue.out at 17:58.
- E31_rulings.md: cost-reporting ruling confirmed by Sanaa ('Yes') line appended; memory cost-reporting-f-and-plain-wall written.

## [DIAG+DATA] 2026-10-15 19:25 EDT - BLOB rc=1 is stale; L1 replay RAM needs corrected; x4 lane rule check; v3 pause check (Opus diagnosis lane)
- (1) save_BLOB64_x75 rc=1: the only run is 11:42:48-11:43:53 (logs/queue.out l.221-223), under the old WINDOWS runner (u1venv). Traceback: `ImportError: DLL load failed while importing _jax: An Application Control policy has blocked this file` (jaxlib import inside e2_common). Class: platform (Windows Smart App Control), not bug/OOM/NaN/input. Already fixed by the WSL move (pre_sac / wslfix). The restored line (queue_E35.txt l.248) has NOT run since the restore; it is in neither queue_E35.done nor .failed, so v3 will pick it up. No re-queue needed.
- (2) rep_L1_x20_j122_fail_R1 (PID 14756, started 18:28:02): VmHWM 8.00 GB, VmRSS 7.71 GB, VmSwap 2.00 GB at 19:15 -> footprint ~9.7 GB vs declared 7.2 (= 4.5 x 1.6). Base replay of the same step peaked 8.44 GB (rss_sampler 18:00) vs declared 4.5. Not a leak: the base RSS rose and fell within the item (4.05 -> 8.20 -> 8.04 -> 5.06 GB, released at end) = per-pass Krylov kept space; e35_steps.py's own formula (128^3 vector 84 MB, up to 59 pairs + 1.2 GB JAX) already bounds it near 10 GB, so 4.5 was inconsistent with its own docstring. R1 (pass cap 20) is larger because it runs more passes.
- Data fix (queue only, no code; backup code/queue_E35.txt.bak_20261015_l1mem): every rep_L1_* line on the L1 harness 4.5 -> 8.5 (active R2-R5 both steps, the two done base lines, HELD_E36 R6/R9/R9d/R10_*); rep_L1_x10_j198_fail_R1 7.2 -> 9.7 (measured lower bound, item still running). rk3_L1_* (different code path, unmeasured) unchanged. e35_steps.py mem_gb left as is (editing it would change code_shas mid-campaign); e35_plan.py would regenerate the old values - flagged.
- Consequence: 9.7 GB exceeds the largest MemAvailable seen today (~9.36 GB), so rep_L1_x10_j198_fail_R1 will never pass the start gate (skip-ahead runs everything else). It needs swap-tolerant running or ORCD: coordinator decision.
- (3) x4_eform_state (PID 15576, X4 E-form audit, eform/logs/x4_eform_g128.log): start 18:48:08 with MemAvailable 5796 MB >= declared peak 1700 + 1536; runs under `systemd-run --user --scope -p MemoryMax=2400M`, nice 10; VmHWM 1.62 GB. Rule RESPECTED, no note written. Gap (not a violation): the rule reads MemAvailable at one instant; it started in a trough of the oscillating L1 replay (~4 GB then, 8 GB peak), and the 18:51 pause followed. L-O1 v2's reserve (E35 declared - RSS) would have refused it.
- (4) v3 pause: correct. Four PAUSE/RESUME cycles today (17:52, 18:07, 18:37, 18:51), each SIGSTOP at < 768 MB, SIGCONT at >= 1536 MB, no kill; MemAvailable + SwapFree stayed >= 5.5 GB, so the true-pressure yield never fired. Live state 19:15: paused since 18:51:10, MemAvailable 750-1017 MB (the stopped item keeps 7.7 GB resident), so it resumes only when x4_eform ends. RISK: the 90-min pause timeout kills it (yield, item stays queued, ~53 min lost) at ~20:21 if MemAvailable has not reached 1536 by then. Also two waiting WSL loops (x3_run_perstep_checks.sh, x4_toy_run.sh) may take the freed RAM first.

## [INCIDENT] 2026-10-15 23:20 EDT - v3 admits L1 replays that break the laptop RAM rule; second lost attempt of rep_L1_x10_j198_fail_R2 (Opus code lane)
- Symptom: rep_L1_x10_j198_fail_R2 (declared 8.5 GB = 8704 MB) started 21:14:54, paused, yield-killed 22:46:59 after the 90-min pause cap (attempt 1); restarted 22:47:02 by skip-ahead (free 9359 MB), SIGSTOPped 22:49:03 (MemAvailable 192 MB), RSS 9.36 GB, VmPeak 15.96 GB; the pause cap will yield-kill it again at ~00:19 and leave it queued. ~2 h of laptop per loop, RAM pinned while stopped. Sibling rep_L1_x10_j198_fail_R1 measured 9.7-9.9 GB.
- Root cause: v3's admission gate is need <= MemAvailable (no margin) and items run with no memory cap. The laptop rule is MemAvailable >= peak + 1.5 GB plus a MemoryMax cap. WSL MemTotal is 9944 MB, so any need > 8408 MB can never be admitted under the rule; every 8.5 GB L1 replay is in that class. Same class as 17:31 (save_TGVL64_x120 under-declared, yield-killed) = second occurrence -> machine check required.
- Action (no process signalled, v3 script untouched): (1) v3 re-reads queue_E35.txt in every pick() and skips lines starting with '#'; rep_L1_x10_j198_fail_R1 (l.28) and rep_L1_x10_j198_fail_R2 (l.33) commented as `#HELD_ORCD <original line>   # HELD ORCD-only: exceeds laptop rule (need ~9.9 GB + 1.5 GB margin)`. Backup: code/queue_E35.txt.bak_20261015_holdL1j198. v3 dry run confirms both are skipped. (2) code/e35_queue_wsl_v4.sh written, NOT launched: admission need + 1536 <= MemAvailable; items with need > MemTotal - 1536 refused (logged, skipped, not marked failed); every item under `systemd-run --user --scope -q -p MemoryMax=<need+1536>M` (X4 x4_eform mechanism; user@ cgroup has the memory controller delegated); rc 137 noted as cap hit, not retried. (3) code/check_e35_queue.py static check (queue items vs MemTotal - margin, optional measured peaks, runner cap+margin). Run at 23:20: 10 violations - held R1/R2 estimates below measured peaks (9.7<9.9, 8.5<9.36); six PENDING items need 8704 > 8408: rep_L1_x20_j122_fail_R3/R4/R5, rep_L1_x10_j198_fail_R3/R4/R5 (l.37-40, 44-45); v3 lacks cap and margin.
- OPEN (coordinator decision, not held by this lane - out of the ordered scope): after the ~00:19 yield frees ~9.3 GB, v3 will start rep_L1_x20_j122_fail_R3 (dry run at 12000 MB picks it; need 8704 <= free), which breaks the same rule (j122 R1 footprint ~9.7 GB). Hold l.37-40, 44-45 the same way, or let it run (j122 R2 did finish rc=0 on the laptop).
- Adoption: v4 replaces v3 only when v3 exits naturally (QUEUE EMPTY or STOP_E35); never swap a running runner. Run `python3 check_e35_queue.py --runner e35_queue_wsl_v4.sh` before adoption and after every queue edit.
- Standing rule: no laptop runner starts an item without (a) MemAvailable >= need + 1.5 GB, (b) a MemoryMax cap, (c) need <= MemTotal - 1.5 GB; estimates raised to measured peaks before un-holding.
- 23:19 follow-up (coordinator, evening autonomy orders, Sanaa's peak + 1.5 GB rule): the six OPEN lines held the same way (#HELD_ORCD + original text): rep_L1_x20_j122_fail_R3/R4/R5, rep_L1_x10_j198_fail_R3/R4/R5 (l.37-40, 44-45); backup code/queue_E35.txt.bak_20261015_holdL1six. v3 dry run at 12000/9300/4000 MB free -> march_TGVm_64_x5_base (none of the 8 held items); check_e35_queue.py: pending 211, held 94, violations 0.
- 2026-10-16: Sanaa — shocked cases (blast, cloud, slab, replays) and FD cost arms are out of envelope; laptop E35 queue not restarted.
