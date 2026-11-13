# pe_cfl_sweep: decision log

Branch pe-cfl-sweep-20261112 = cmp-gaps-3d-20261110 (4927a8eb) + this folder ONLY. No existing file is edited:
code/pec.py patches ljc / ltj in-process (P1 sweep labels + setup dispatch, P2 ltj.JOBS['pec'], P3 Monitor subclass +
probe wrapper) and reuses cgp.py's hfa arm g10p_plain (plain Picard, rhem3 preset g10p, stop rule v3).

## D1. 12 Nov: scope (Sanaa via the coordinator)
- Tier A: HERM only in this job (g10p plain Picard, smooth wave-speed flux, smooth positivity sigma 0.5). No comparators.
  HERMES joins later as its own job once the round-1 in-loop net is accepted.
- kappa0 calibrated to Pi targets at the developed start (anchors keep the production kappa0); eigen h_RK3 rule; strict
  verdict + the rejection-rate companion (<= 0.5 % of steps).
- Record as much as possible; tables only (md + all-columns csv), no PNG.
- GPU: PREALLOCATE false; admission by measured memory with budget 0.90 (10 % headroom); a per-process
  XLA_PYTHON_CLIENT_MEM_FRACTION set by code/pec_shim.py inside each task process (cap = 1.25 x the type's declared peak /
  card), because ltj_body-style bodies unset the fraction and ltj_sched's preflight refuses a job-level one.
  One job per case (TGV, KH) so both mit_normal L40S are used.

## D2. 12 Nov: start times (CORRECTION to the plan's KH t0 = 0.3)
- KHr_64 (the production high-q KH) IS the P3 case KH_dU1_Th4_Tc1_a0.03 kappa 3e-3 T^3, at its stored state t0 = 1.6004
  (E31 / E30 registries; dxa_state.py).  The conduction sweep's KH (t0 = 0.3) is the same PDE at the early state KHm_64.
  So the developed start of the production KH is t0 = 1.6, and the sweep uses t0 = 1.6 for every KH row.  The plan's
  "KH t0 = 0.3" came from reading the conduction sweep's start as the KH start; Sanaa to confirm before the pilot.
- TGVL_64 (high-q TGV) is stored at t0 = 1.2 (E31 TGV64) and TGC_64 (low-q TGV) was spun up to 1.2: both TGV ends already
  started developed.  The plan's remark that the high-q TGV cells started near the IC is withdrawn.
- Both cases: spin-up from u(0) by RK3 on the production f (ljc TGC rule) to t0, per kappa0; the 48 h_RK3 smooth-flux
  warm-up of sfc ref follows, as in every lean job.

## D3. Windows, rungs, Pi
- Window = the parent production window in physical time: TGV 2000 x 4.08015e-4 = 0.816; KH 2000 x 3.8346e-4 = 0.767.
- Rungs: N(c) = max(3, round_half_up(T rate / c)), c in {0.05, 0.1, 0.2, 0.4, 0.8, 1.2}; pilot = c in {0.1, 0.4, 1.2},
  rows 1, 3, 5 per case.  One arms task per (row, c) so cells pack on the card.
- Pi = acoustic CFL / heat r_cp = (smax / min dx) / (kappa_max_cv sum 1/dx^2 / gamma), at the spun-up start.

## D4. Tests (laptop, real modules, INTEGRATORS_EXPERIMENTS = the main tree): test_pec 43/43; test_cgp 40/40 unchanged.

## D5. 12 Nov: fresh-context review (closure-reviewer) and fixes
- BLOCKER fixed: the scheduler preflight sums the first wave's DECLARED peaks; setup declared 10240 MiB refused a 2-case /
  fill config.  Setup declared 4096 MiB (measured 2390 in the lean job); arms_plain declared 11264 (measured 10626).
  test_pec checks the preflight for pilot and fill, one and two cases.
- Shared rung: two CFL targets with the same N keep both table rows; the later one's arms task exits rc 0 ("same rung as
  CFL x") instead of failing; the record's rungs are the distinct N.
- Report docstring: no per-reference series CSV (the reference monitor stays in ltj's own record).
- Nits recorded, not changed: hfa's ladders/<arm>/<case>.json is last-writer-wins with one task per rung (the report reads
  runs/ only); the parents' gas constant R = 0.6 = ljc's (checked), so record and per-step Pi agree.
- Tests: test_pec 49/49.

## D6. 12 Nov: Sanaa's checklist answers
- States: at most three stills per simulation.  sfc.grid_of patched (in-process) -> the reference keeps its warmed
  start, W/2 and T only (no every-100-h_RK3 grid); every run's error is measured at W/2 and T only (no stored states, so
  no 100-h_RK3 error series: an on-the-fly comparison would need a reference integration inside every arms process).
  Spin-up: one checkpoint file, overwritten, deleted at the end (the end state is kept).  Arms: the last field only.
  Guard dumps on non-finite only.
- Cost: raw counts kept; repricing with the new component table (lowq_recost rcs.py, 65f87fd7) is a report-time step;
  the table itself is TGC_64-specific and must be built per sweep case (open decision, see the hand-back).
- Training records (out-of-loop n2d3 format; in-loop il_stage1 format is net-on only): not hooked into the HERM runs
  (needs rhem3's pass hook from another tree + ~37 MB per record); proposed as a separate sampled job on the sweep's
  references (see the hand-back).  test_pec 50/50.

## D7. 12 Nov (late): Sanaa's decisions + packing
- Price tables, option A: code/pec_rcs.py wraps lowq_recost/code/rcs.py (byte copy of 65f87fd7's blob e4137f69 added to this
  branch at its own path; not edited) by in-process patches (case = the sweep label, HERM only at the row's CFL-0.4 rung,
  HERM solve families only, no RK step keys, sample states by RK3 at dt = h_RK3); rows 1, 3, 5 per case (6 tables);
  pec_rcs.slurm runs them one at a time AFTER the HERM job.  pec_report reprices every row with its own table, else the
  nearest table of the same case by Pi (labelled); raw counts kept.
- NN2 training records: SKIPPED (Sanaa).  Diagnostics cross-check against nof_core PASS/SOLVE/STEP/PIECE_COLS and
  n2d3 record_scalars: this tree's rhem3 (0bbb0074..) has NO pass_hook, so nothing is added inside the scheme; every key
  the hfa row already records is now dumped (attempts, passes_all, pieces, solves (inexact shifted solves: tol, GMRES its,
  rel), stepsdetail, stepslog (e_est), rowseries (cfl + heat-CFL series)) plus every remaining row scalar; the monitor gains
  per-field means (rho, rho u, rho v, rho w, E: nof's field_mean, conservation drift) and T min / max.
- KH t0 = 1.6 confirmed.
- Packing: the old exclusive in-job price task is OFF by default (it waits for an empty card); order = setups, then
  references longest first, then arms with the pilot cells first; phase 'all' (every cell) fills the gap while the two
  long low-Pi references run; work-balanced label sets A / B (pec.GPU_SETS) for two cards; max_procs 12, budget 0.90.
- Tests: test_pec 66/66 (incl. raw tables on a real stored g10s row), test_cgp 40/40.

## D8. 12 Nov (night): dry-run gate fixed (main)
- The real-setup step of pec_dry.slurm no longer passes on timeout (a gate that scores rc 124 as "reached" cannot fail).
  Option (b): the REAL setup path completes inside the 15-min mit_quicktest slot on a 16^3 grid -- PEC_DRY_N=16 (dry only;
  refused outside PEC_DRY=1; ljc.N_GRID set per process), the real ctx16 / JAX-Fluids builder, the real P3 KH case files,
  the real kappa0 calibration INCLUDING the second spin-up at k1 (PEC_DRY_FORCE_K1=1; dry: out-of-band k clipped and
  recorded), 2 RK3 steps per spin-up, h_RK3 + Pi + the 6-rung table, setup_dry.json written.  Want rc 0 only; a check of
  setup_dry.json (k1 branch taken, 6 rungs) follows.  mit_quicktest's limit is 15 min, so option (a) was not possible.
  Body-to-preflight runs trimmed to TGV x2 + KH x1 to fit the slot.  test_pec 70/70.

## D9. 13 Nov: /orcd/pool reads hang (main) -> scratch, watchdog, excludes
- Working roots on SCRATCH: PEC_POOL / case root / OUT must not resolve under /orcd/pool (the body, pec_rcs.slurm and the
  import check refuse it, exit 4).  Inputs: the sweep reads NO pool data -- parent case files from the deployed tree /
  $MAIN/experiments (home), its own spun-up starts (written to the scratch case root), no stored production state, no
  low-q reference reused; the import check also refuses any imported module or parent setup that resolves (symlinks
  followed) under /orcd/pool.  So nothing had to be copied.  Only the final tables go to PEC_KEEP (pool keep), by a
  sha-checked, time-bounded copy at the end; Downloads by main.
- Stall evidence: every task process runs faulthandler (crash tracebacks) + periodic all-thread tracebacks every
  PEC_TB_EVERY_S (3600 s, the shim) + a heartbeat watchdog (pec.start_watchdog: beats on every observed state, every
  reference RK3 step, every 100 spin-up steps, every context build; no beat for PEC_STALL_S = 1800 s -> all-thread
  traceback + exit 75, the scheduler retries).  Import check (900 s) and report (1800 s) under timeout; price tables
  under timeout 3600 each with -X faulthandler.
- Exclude (all three slurm files): node3006,node4207,node4203,node4106,node1319,node3509,node3402,node3511,node4200,
  node4204,node1600.  test_pec 75/75.

## D10. 13 Nov: incidents of job 28922344 (both mine) and the additive fixes
- I1 (KH never ran): sbatch --export splits its value on commas, so PEC_CASES=TGV,KH arrived as PEC_CASES=TGV plus a stray
  variable KH; the job ran 5 TGV rows x (setup, reference, 6 CFL cells) = 40 tasks, all rc 0.  Fix (additive):
  pec2.slurm -> code/pec_body_v2.sh refuses (exit 4) a variable named KH / TGV and a PEC_CASES other than TGV / KH, then
  sources the unchanged pec_body.sh; one case per job.  The KH rerun (PEC_CASES=KH, run_KH, same pool) is prepared, NOT
  submitted (Sanaa decides).  (Submitted once as 28961721 before the hold arrived; cancelled while pending, nothing ran.)
- I2 ("0 cells HERM enough"): a REPORT bug, not a result.  g10p rows store the pass rate as clean_rate / raw_rate (not the
  g10 / g10s keys pec_report reads) and count a rejected full attempt only in the step's fallback reason (counter
  n_reject_rate_gt1 = 0) -> every q_map blank, every rejection 0, every verdict 'net needed'.  Fix (additive):
  code/pec_report_v3.py re-binds the q extraction (clean_rate first) and takes the rejections from the steps; its GATE
  exits 3 when every q_map is blank (machine check); pec_report_v3.slurm rebuilds into tables_v3 (old tables kept).
- test_pec_v3 9/9 (g10p-format rows, the gate, the comma guard run with KH set).

## D11. 13 Nov: three more q columns (main / Sanaa: record everything)
- code/pec_report_v4.py (wraps v3, nothing edited): per attempt the rate at the stopping / rejecting pass (q_last_*), the
  largest rate (q_attmax_*), and passes k >= 2 whose previous update is above 10 x the g10p plain floor,
  |d_(k-1)| / nu > 3e-9 (q_ge2_abovefloor_*; threshold also in q_ge2_floor_threshold_over_nu and q_columns_rule_v4);
  median / p90 / max / n / fraction > 1 each.  Why: q_map (the pre-registered median over all passes) hides the final
  divergence of rejected attempts (q_map 0.61 on a cell where every attempt crossed 1 at pass 3-6) and at small CFL is
  dominated by floor-level pass-1 rates (the non-monotone q_map in CFL).  pec_report_v4.slurm -> tables_v4.  test_pec_v4 5/5.

## D12. 13 Nov: KH sweep approved (Sanaa) -- dense packing, additive
- pec3.slurm -> code/pec_body_v4.sh (pec_body_v2's comma guard) -> code/pec_body_v3.sh (a copy of pec_body.sh with two
  lines changed: config by code/pec_v2.py, tables by pec_report_v4.py into $OUT/tables).  pec_v2: admission from the TGV
  job's MEASURED peaks x 1.25 (setup 2720, ref 5375, arms 5323 MiB; the job then uses its own measured KH peaks), per-
  process OOM cap decoupled = max(1.25 x declared, 11264 MiB), budget 0.85 of the card, max_procs 16.  Laptop: config
  of phase all, KH = 40 tasks (PK5..PK1), declared as above, caps 11264; comma guard exits 4 with KH set.

## D13. 13 Nov: KH rows 4 and 5 start from the stored production KH state + relax (Sanaa, option b)
- Why: the RK3 spin-up from u(0) to t0 = 1.6 needs 510k (row 4) / 1.19M (row 5) steps (h_RK3 at u(0) is tiny: hot layer
  Th = 4), ~0.1 s / step shared -> 12 h / 30 h.  Row 2 is in its SECOND spin-up (k1 = 0.011, 124,678 steps: its trial
  kappa0 0.0075 missed the Pi target), not a restart.
- code/pec_relax.py (pec_setup re-bound for PEC_RELAX_LABELS = PK4_64, PK5_64 only): start = the stored production KH
  state (E4 states KHr_64/output/state.npy, t = 1.6003562338, sha 79ff9fff..., copied pool -> scratch
  /orcd/scratch/orcd/010/sanaamz/pe_cfl_sweep/inputs/KHr_64_t1.6/ with sha), relax under the row's kappa0 by RK3 on the
  production f for T_relax = min(0.5, max(0.1, 3 a^2 / alpha_max)), a = 0.03 (>= 3 layer diffusion times, >= 3 shear
  times), constant dt <= h_RK3 at the stored state (a few thousand steps); kappa0 calibration as pec (second relax at
  k1 from the same stored state); t0 = 1.6003562338 + T_relax; label 'start: production KH at t0 = 1.6 + relax under
  kappa0' in every record (start_label) and every table row (pec_report_v5).  Config pec_v3 (= pec_v2 + every task
  enters via pec_relax.py); body pec_body_v5 (stored start required, sha-checked, refused on the pool) behind the comma
  guard pec_body_v6; pec4.slurm; CPU preflight pec_dry_relax.slurm (real stored state block-averaged to 16^3, real
  builder, forced k1, want rc 0).  test_pec_relax 11/11, test_pec_v3 9/9, test_pec_v4 5/5.
- Switch (keeps the job count): cancel 28964249 and resubmit IN PLACE (same run_KH, same pool): rc markers skip row 1's
  finished tasks, rows 2 / 3 resume their spin-ups from the last 5000-step checkpoint, rows 4 / 5 take the relax start.
