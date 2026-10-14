# E36 — The exact-product variant: LOG

## 2026-10-13 14:05 EDT
Spec filed (`spec/E36_spec.md`, version 1). Priority over every FD- or linear-weights-related add-on. Batch 1 (WENO cases) starts as soon as the three switches are READY (off by default, bit-identical when off; identity logged). Stage 1 and Stage 2 decisions move to this base after Stop 2.

## [R] 2026-10-13 14:00 EDT — E36 READY 49cfb5d5
Switches, accounting and instruments are in E31's runner (`E31_lock_scheme/code/e31_run.py`, options `+e36` / `+xtan` / `+xslope` with `+weno5z` per §1.1). Batch-1 queue: `E31_lock_scheme/code/queue_R.txt`. Batch 2: `E31_lock_scheme/code/queue_R_e36_batch2.txt` (after Stop 1). Details and checks: E31 LOG.md, entry 'E36 READY'.

## [R] 2026-10-14 EDT - E36-1b READY (see commit below) + checks logged (ORDERS 17:50: batch 1a-add, slab table read, batch 1b; plus the e36_verdict fix)

**Files to deploy (sha256):**
- `E31_lock_scheme/code/e31_run.py` 60ee1d7193ee... (includes the coordinator's uncommitted encoding fix ebe9564a; adds +lin on cloud/blast, +fw / +fwh, 1b instruments)
- `E31_lock_scheme/code/e31_tables.py` 2d0aa7eab00d... (e36_verdict fix)
- `E31_lock_scheme/code/e31_rescore.py` 0fd740186010... (--verify mode; pure numpy)
- `E31_lock_scheme/code/queue_R_e36_1a_add.txt` 211fff691cdb...
- `E31_lock_scheme/code/queue_R_e36_1b.txt` 186f87564d28...
- unchanged, must stay as deployed: `queue_R.txt` adf0ad4a... (batch 2 untouched), `e31_job.slurm` e96b6686...
- laptop only (not deployed): `E36_exact_product_variant/code/e36_lap.py` 8618795340e3..., `e36_lap_queue.sh` 9cee74dacb91..., `queue_lap_E36.txt` 3d902c56665d..., `e36_unit_fw.py` 40a0330d8539...

**A. Batch 1a-add** (`queue_R_e36_1a_add.txt`, 16 ids, ASCII checked: 0 bytes > 127).
- Linear + exact on the cloud and the blast: `OURS|BLOBcm_64|x{1,2,5,10,20,50,62,75,100}|base+e36+lin`, `OURS|B2_64|x{1,2,5,10,20}|base+e36+lin` = the Stage-0 linear ladders, base window (400 units), references = the Stage-0 linear ones (lane K REF BLOBcm_64_lin / B2_64_lin, chosen by ref_key under UPWIND5). One code change: the `+lin` assertion now admits the four E36 WENO cases (was slab / weak heater only).
- Weak heater 400x / 540x: **finding - the premise does not hold.** The window is set by the mode token (`base` -> K = 2700 units, `ext` -> Kext = 4050, intervals = floor(K/M)). The Stage-0 linear rungs at 400x / 540x are `OURS|Q1a_128|x400|ext` and `x540|ext` (entries on the laptop: 10 and 7 intervals, 4000 / 3780 units; the base-window end 2400 / 2700 is saved and scored at T, rescore 4.20e-4 @2400 / 5.72e-4 @2700). Batch 1 ran the WENO cells with the same `ext` token, i.e. the same window. The ids that select the linear rungs' window are therefore the batch-1 ids themselves (`OURS|Q1a_128|x400|ext+weno5z+e36`, `x540|ext+weno5z+e36`); they are in the file and skip-if-done skips them if batch 1 recorded them. If Sanaa meant the base window (2400 / 2700 units, 6 / 5 intervals), the ids are `...|x400|base+weno5z+e36` and `...|x540|base+weno5z+e36` - not queued, coordinator's call.
- Dry run through run_entry's own validation (`code/S/s_dryrun_ids.py`): 1a-add + 1b = 79 ids, 0 refused. Negative ids refused as designed (5/5): +fw without +weno5z, +fw+fwh together, +lin on KHr, +fw without +e36, +lin+fw.
- Two chains, one lane: both chains run with E31_LANE=R, so they share results/R/entries (skip-if-done) and results/R/claims (an entry claimed by a RUNNING job is skipped by the other chain). Each chain uses its own job name, so its successor logic (`squeue -n <name> -t PD`) is not blocked by the main e31_R chain's pending successor; E31_QUEUE is inherited by the successor through --export=ALL.

**B. Slab 1x, linear + exact vs linear + FD (table read, no run).** Both entries are on the laptop. Same reference (lane DS REF SLABprm_64, UPWIND5, /orcd/pool/005/sanaamz/E31/DS/ref), same window (400 intervals of 1 h_RK3, t0 0.72042855 -> t_end 1.21226028), same reconstruction (UPWIND5).

| SLABprm_64 1x | err at T = 400 | passes | inner its | true f | true tangents | FD-equivalent f | wall (true / FD-eq) |
|---|---|---|---|---|---|---|---|
| linear + FD (Stage 0, OURS\|SLABprm_64\|x1\|base) | 4.349322e-05 | 801 | 1602 | 5634 | 0 | 5634 | 98.1 s |
| linear + exact (OURS\|SLABprm_64\|x1\|base+e36+lin) | 4.349322e-05 (4.34932163e-05) | 801 | 1602 | 1207 | 4427 | 5634 | 137.6 s / 95.7 s |

Ratio exact / FD = 1 - 9.4e-8. Consistency check: the errors at every saved unit agree to <= 6e-5 relative (1: 7.5634e-9 vs 7.5638e-9; 100: 1.26917e-4 both; 200: 3.23951e-5 both); identical n_p and n_K give FD-equivalent f = 5634 = the FD run's own true f (the accounting identity holds exactly); t_tan/t_f = 2.34. Reading: at 1x the products are not what sets the slab's error.

**C. Batch 1b - frozen-weight tangent (new options, default off).**
- `+fw`: the chord products J v of Newton use a second tangent in which the WENO5-Z weights are frozen: dy = sum_k omega_k dp_k, omega = stop_gradient(omega(u)) (the JVP of sum_k stop_gradient(omega_k) p_k). `+fwh`: the same plus stop_gradient on the HLLC wave speeds S_L, S_R (signal_speed) and S* (s_star) - these select the branch (sign S*, min(S_L,0), max(S_R,0)); the branch indicators themselves already carry no derivative. Declared interpretation of "freeze the selection".
- Residual unchanged: f, the true residual G and the exact slope Ndot = (J - L_n) f keep the exact tangent (ops._f / ops._jC are traced with the freeze flags off). Checked per cell at u0 (assert, recorded in row.e36.frozen_tangent): ops._f(u0) and ops._jC(u0, f0) bitwise equal to fresh jits taken BEFORE the wrappers were installed; the frozen tangent's relative difference from the exact one is recorded. Options: need +e36 (or +xtan) and +weno5z; one of the two; not with +lin.
- Gate: a 1b cell runs only if its batch-1 cell (the same id without +fw / +fwh) failed or is not recorded yet; a completed batch-1 cell -> `not_run:base_rung_completed`, no GPU.
- Instruments (every +e36 cell of the four WENO cases, base arm included, so the comparison is like for like), per Newton pass (iterate k vs k - 1) in the steps records, `rec.instr`: `w_dmax_per_pass`, `w_dmean_per_pass` (max / mean over reconstruction outputs of max_k |d omega_k|), `weno_moves_per_pass` (> 0.1, as before), `beta02_sign_flips_per_pass`, `hllc_branch_changes_per_pass` (branch 0 F_L, 1 F*_L, 2 F*_R, 3 F_R, 4 S* = 0; histogram per iterate in `instr_per_iterate`), `lim_flips_per_pass`, `pass_history_G` and `pass_history_G_over_G0`, `chord_tangent`. The capture wrappers are transparent in every traced f / tangent of the step (flags off); the s_star signature is pinned (L012). Batch-2 linear cells outside the four WENO cases are not touched.
- Cluster queue `queue_R_e36_1b.txt` (63 ids): the switch-off identity cell `SMOKE|TGVm_64|x10|n4+allst` first (must read 5.2186e-9 / 5.3447e-9 / 5.4845e-9 at 10/20/30, else STOP the 1b chain); then blast 1x and cloud 2x (the known lowest failing rungs), then the four ladders round-robin by rung index (cloud, blast, slab, weak heater incl. 400-900 ext), arms +fw then +fwh per rung. The gate drops the rungs that completed in batch 1, so the first cell that runs on the slab and on the weak heater is its lowest failing rung.

**Checks (laptop CPU):**
- `python e31_run.py --selftest`: all ok.
- `e36_unit_fw.py` (fake 1D WENO5-Z + HLLC context, the runner's install_fw itself): f and exact tangent bitwise unchanged with the wrappers installed (fw and fwh); the frozen tangent equals an independent autodiff of the frozen formula to 3.4e-16 (fw) / 1.8e-16 (fwh); it differs from the exact tangent (1.7e-2 / 0.87 relative); fwh differs from fw (0.87). fw_base_id / fw_gate unit: missing base -> runs, failed base -> runs, completed base -> not_run. PASS.
- e31_tables period2_tail: [1, .5] and [1, .5, .6] -> None ("too short to test", counted apart, no verdict); [1, .5, .6, .5] -> True; [1, .5, .25, .1] -> False; e31_tables.py runs end to end on the laptop entries.
- Switch-off identity: TGVm_64 10x (ramp + 1 step), laptop CPU, new e31_run.py (116d9e4e, before the refs-only edit) vs E35's fingerprints of the previous runner (214b5e23): **bitwise identical** on all 3 steps (G0, every |G_k|, passes, inner, clause, n_f, sha of u, f, q). Error at unit 20 = 5.344723190e-9 vs the ORCD identity value 5.3447e-9 (CPU, local reference). The ORCD identity numbers 5.2186e-9 / 5.3447e-9 / 5.4845e-9 are checked by the first id of the 1b chain (SMOKE|TGVm_64|x10|n4+allst).
- WENO identity with the 1b wrappers installed but off: PENDING. First try on B2_64 5x: base ran (3 steps, f-laws ok, peak 3.55 GB), but fwoff / fwhoff crashed in context creation because the laptop B2_64 state file (L1_continuous_limiter/data/exp/cost_step_count_run_stats/states/B2_64/output/state.npy) was deleted at 00:35 by another process while my chain ran (I delete nothing). Switched to SLABprm_64 1x, 3 intervals (state in E35 data/exp): base / fwoff / fwhoff / fw / fwh + eval are running now in the background (logs/wz_chain2.txt, results/checks/lap_identity.json); they are also the chk_* items of the laptop queue, which stops on failure. **The launcher must restore the B2_64 state on the laptop before the blast save (save_B264_x1_j201).**

**e36_verdict fix (coordinator add-on).** `e31_tables.py` line 1040: the period-2 test indexed gg[i + 2] with i up to len - 2, i.e. gg[len] - IndexError for ANY history of 4 or more passes (not only short ones). New `period2_tail(gg)`: None below 4 entries (reported as "too short to test", no verdict), else the last three differences alternate and |G_last| > 0.5 |G_last-2|. Verdict line now prints the too-short count.

**Exact sbatch lines** (ORCD, from E31_lock_scheme/code/, after deploying the four files above):
- `sbatch -J e31_R1a --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_e36_1a_add.txt e31_job.slurm`
- `sbatch -J e31_R1b --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_e36_1b.txt e31_job.slurm`
Check before: `E31_LANE=R E31_QUEUE=queue_R_e36_1b.txt python e31_run.py --next` -> `SMOKE__TGVm_64__x10__n4+allst`.

**Laptop replay start command** (Git Bash, from experiments/E36_exact_product_variant/code):
`nohup bash e36_lap_queue.sh > ../logs/lap_queue.out 2>&1 &`
Gate: an item starts only with no L1 / L-A / X1 python process and free RAM >= max(2 GB, estimate); it never stops or kills anything. Stop between items: `touch code/STOP_E36LAP`. Items: 6 identity checks + eval, saves (cloud 2x to step 4; blast 1x to step 201 - long), replays base / fw / fwh of both steps (base must equal the saved step bitwise). E35's queue does not yield to E36 items; if E36 should go first, the launcher may touch E35's STOP file (not done by me).

**Lessons check:** L003 applied to the slab read (consistency line above). L012: s_star positional args pinned by signature. L026: fw_gate on a missing / unreadable base entry runs the cell (no vacuous pass). L017: shas above; nothing inline. No violation found.

**Coordinator add-on 2 - WENO5-Z references + rescore.**
- `REFS_DEFAULT` gains `SLABprm_64@WENO5Z` (dir /orcd/pool/005/sanaamz/E31/DS/ref, key SLABprm_64_wz, recon WENO5Z) and `Q1a_128@WENO5Z` (dir /orcd/pool/005/sanaamz/E31/ref, key Q1a_128_wz, recon WENO5Z); folders read from the DS / DH REF entries, whose t0 and h_RK3 equal the runner's cases. New WENO slab / heater cells get in-run errors after the deploy. Note (L014): those two REF entries carry a stale "method" string ("linear-weight f") while their recon fields say WENO5Z live - the record text is wrong, not the reference.
- Rescore = the existing `e31_rescore.py` (pure numpy, no JAX): it reads the saved end / base-window-end states of run cells and writes results/<lane>/rescore/<id>.json; e31_tables merges these into errs (err at T) and STOPs on an in-run vs rescored difference > 1e-12. Added `--verify` (compare with the entry's in-run errors, no file written, exit 1 above 1e-12).
- Unit (laptop, `E36_exact_product_variant/code/e36_unit_rescore.py`, synthetic lane): refs resolve with recon WENO5Z; the WENO entry is scored only against the WENO key and the linear (+lin) entry only against the linear key; numpy norm vs the production e8_scheme.Norm (JAX CPU) bitwise equal; --verify rc 0, rel 0. PASS. On GPU-made errors bitwise is not guaranteed (reduction order); the tables' 1e-12 rule decides.
- Launcher (ORCD, short CPU job, no GPU, no JAX), from E31_lock_scheme/code/:
  - bit check on an already-scored linear cell: `E31_LANE=S ~/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python e31_rescore.py S --verify OURS__SLABprm_64__x1__base`
  - fill the WENO cells: `E31_LANE=R ~/Stable_implicit_ML_augmented_time_integration_scheme/env/bin/python e31_rescore.py R` (every R entry with saved states; writes rescore/*.json only, entries untouched); then fetch results/R/rescore and regenerate the tables.
  - If login-node load matters, wrap either line in `srun -c 2 --mem=8G -t 00:30:00 <partition of your choice> ...`.

**Commit: E36-1b READY 483e71d1 + checks logged.**

## [R] 2026-10-14 13:12 EDT - correction + WENO switch-off gate relaunched
- Correction: the READY entry said the SLABprm_64 gate chain was running; it had died with my process (no wz_chain2.txt). Not verified then - my error.
- Relaunched detached at 13:10 (nohup bash logs/run_gate.sh, bash pid 3929, ppid 1; python e36_lap.py pids seen alive; logs/wz_chain2.txt growing: START, RUN chk_wz_base). SLABprm_64 1x 3 intervals, +weno5z+e36: base vs fwoff vs fwhoff (wrappers installed, flags off), then eval -> results/checks/lap_identity.json (wz_fwoff_vs_base / wz_fwhoff_vs_base bitwise). GATE PASS / FAIL not yet known; whoever reads lap_identity.json when wz_chain2.txt shows DONE posts it.

## [LAUNCHER] 2026-10-14 13:32 EDT - GATE: NOT PASSED (STOP), nothing launched
wz_chain2: chk_wz_base rc 0; chk_wz_fwoff rc 0 (wz_fwoff_vs_base bitwise true, 4 steps); chk_wz_fwhoff rc 1: AssertionError in e31_run.py:1451 install_instruments36 `assert pn[6:8] == ["S_L","S_R"]`, got ['a','k'] (s_star signature) on SLABprm_64 (hllc=True). wz_fwhoff_vs_base key absent, so the gate (both keys bitwise equal) is not met. No ORCD deploy, no sbatch, no laptop queue. ORCD find call 13:25 (rc 0): B2_64 source = ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/cost_step_count_run_stats/states/B2_64/output/state.npy, 10485888 B, sha256 8a8b4594...6b4 (f_C_lane.npy same size beside it). B2 fetch not done.

## [R] 2026-10-14 13:35 EDT - WENO switch-off gate: PARTIAL (fwhoff bug found and fixed)
- SLABprm_64 1x 3 intervals (+weno5z+e36), laptop CPU: base vs fwoff (+fw wrappers installed, off) **bitwise identical, 4 steps**. TGVm_64 S-path identity bitwise (3 steps).
- fwhoff CRASHED (rc 1): AssertionError s_star signature [a, k] - my L012 pin in install_instruments36 saw install_fw's *a/**k wrapper, not the stock compute_sstar. Every +fwh cluster cell would have errored at context. Fix: functools.wraps on the three HLLC wrappers (signature follows __wrapped__). e31_run.py now d9205915 (selftest ok, 1b dry-run 0 refused) - **the launcher must deploy d9205915, not 60ee1d71**.
- fwhoff rerun launched detached 13:33 (logs/run_gate2.sh); GATE PASS/FAIL for fwhoff posted on DONE2 in logs/wz_chain2.txt / results/checks/lap_identity.json.

## [R] 2026-10-14 13:50 EDT - E36-1b READY (re-issue) + fail-soft instruments; full gate relaunched
- GATE (13:31): FAIL on fwhoff (s_star signature pin saw the *a/**k freeze wrapper). fwoff vs base bitwise over 4 steps; S path bitwise (3 steps).
- Fix: the HLLC hook binds each s_star call to the UNWRAPPED signature (inspect.unwrap + Signature.bind; S_L / S_R by name, else the last two positionals); no positional-name pin; the freeze wrappers carry functools.wraps. Instruments are fail-soft everywhere: install (run_entry), per-iterate capture (geval_cat) and instr_collect record "instrument unavailable" instead of raising.
- Scope (point 3): install_instruments36 runs on EVERY +e36 cell (base WENO cells, +lin, batch 2 linear, exact-base Stage 1); the HLLC hook only on the four WENO cases. The crash path existed only with +fwh (stock s_star otherwise passed the pin), but the fail-soft wrap now protects every E36 cell.
- Unit: hllc_capture_unit (stock / wraps / no-wraps wrapper give identical branch codes; missing s_star -> "instrument unavailable", no raise) PASS; e36_unit_fw PASS; selftest ok; dry-run 79 ids 0 refused.
- e31_run.py now b66f4e34 - deploy THIS one. Full gate relaunched detached (logs/run_gate3.sh, waits for the running fwhoff rerun, then SLABprm_64 1x base/fwoff/fwhoff + BLOBcm_64 1x base/fwhoff, eval -> lap_identity.json keys wz_fwoff_vs_base, wz_fwhoff_vs_base, wz_BLOBcm_64_fwhoff_vs_base). GATE PASS/FAIL not yet known.
