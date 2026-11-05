# fourth_order_cmp — decision log (coder, 5 Nov 2026)

Spec: experiments/S5_3d/spec/FOURTH_ORDER_COMPARATORS_spec.md v2 + the supervisor's relayed rulings of 5 Nov (final
scope, below). Worktree scratchpad/wt_fourth, branch fourth-order-cmp-20261105, off bbe05ff3 (the lowq-g10-20261105 tip:
it holds the g10 full-run machinery a6355ac9 and the low-q driver 0ad7ca28).

## D0. Final scope (Sanaa, relayed 5 Nov; supersedes the spec text where they differ)
- Low q (hot bump HOT_64 window 6200, strong heater H1_64 3393, weak heater Q1a_64 1010; job 27564772's Δt; the
  cancelled job 27993364's cells): plain Picard (g10) ONLY, plus RK3 (to its stability limit), ARK3 cold + warm, RK4,
  ARK4 cold + warm. Everything stored, including the last field of every run.
- High q (KHr_64 8 rungs, TGVL_64 7 rungs, window 2000): job 27911326's arm rows (plain, NN2 66884ca4, NN2 14ac168d) and
  its ARK3 cold / warm runs and exact searches are REUSED AS THEY ARE (no rerun, no last field for them). New: RK3 on the
  2000 h_RK3 window (never run there), RK4, ARK4 cold + warm, exact searches at those stored error levels.
- ONE job, the independent work in parallel on the one L40S (3–4 processes, PREALLOCATE false, a memory fraction per
  process); shared-GPU walls marked; one rung per case and method re-timed alone at the end. Do not submit.

## D1. What existed vs what is new
- Existed (reused unchanged, sha-gated): RK3 = integrators/baseline/rk3.py (SSP Shu–Osher) via s5_run.run_rk3; ARK3 =
  integrators/baseline/ark3.py (ARS(3,4,3), L_n = exact heat Jacobian frozen per step, N = f − L_n u explicit, stage
  solves = L3D.solve real shift) via s5_run.run_ark3, warm = hfa.ark3_warm_class; hfa.search (exact integer pair);
  hfa arms / ark3; lowq.py (wiring, refs, heat CFL, g7 identity); g10.py (identity vs job 27818706).
- New: integrators/baseline/rk4.py (classical RK4; s5_run.run_rk3's pattern, jitted fused step, ledger by stage
  component 4 f + 7 axpy per step); integrators/baseline/ark4.py (ARK4(3)6L[2]SA: the ARK3 class's primitives and
  ledger verbatim, γ = 1/4 shift, 5 real shifted solves, 6 f, 12 L applies (ARK3's N and LU per stage kept unfused, as
  ARK3), 1 L form; warm class = hfa's ARK3 rule with 5 implicit stages, guess = the previous step's same-stage energy row
  y[4] passed to L3D.solve_x0); experiments/S5_3d/fourth_order_cmp/ (driver foc.py, report foc_report.py, stages,
  slurm, stamp, tests).
- Coefficients: Kennedy & Carpenter, Appl. Numer. Math. 44 (2003) 139–181, ARK4(3)6L[2]SA, as transcribed in SUNDIALS
  ARKODE (ARK436L2SA_ERK_6_3_4 / _DIRK_6_3_4); kept as exact rationals in ark4.py.

## D2. Verification of the new schemes (integrators/tests/test_rk4_ark4.py, one numpy process, laptop): ALL OK
- Tableau in exact rationals: row sums c_E = c_I = c to 2.5e-26; the 14 coupled order-≤4 conditions (b·c³, b·(c∘A^σc),
  b·A^σc², b·A^σA^τc for σ, τ ∈ {E, I}) worst residual 6e-27; embedded b̂ order-3 conditions 6e-27; ESDIRK structure
  (a₁₁ = 0, diagonal 1/4, stiffly accurate). RK4: all 8 conditions exactly 0.
- Linear split system (12-point periodic diffusion = the implicit "heat Jacobian", skew advection explicit; exact matrix
  exponential), N = 10…160: RK4 orders 4.015 4.008 4.004 4.002; ARK4 3.969 3.985 3.993 3.996; ARK4 warm identical;
  controls RK3 3.01→3.00, ARK3 2.08→2.94 (its 10-digit coefficients).
- Nonlinear system κ(u) A u + B u − u³/4 with L_n = κ(u_n) A frozen per step (the ARK3 split rule), self-convergence:
  RK4 4.048→4.006; ARK4 3.969→3.997; ARK4 against an independent fine RK4 reference 3.970→3.997; controls RK3 3.05→3.01,
  ARK3 2.93→2.98.
- Ledger per step = stage count: ARK4 6 f / 1 L form / 12 L apply / 5 solves / 59 axpy; ARK3 4 / 1 / 8 / 3; ARK4 warm
  same counts, a guess on every stage solve after the first step; RK4 4 f, 7 axpy. Non-vacuous: a₄₃ + 1e-3 drops the
  measured order to 1.00.
- Also on every 3-D run: row['ledger_check'] (RK3/RK4 f = 3/4 per step; ARK4 f, solve_r, L_apply, L_form = 6/5/12/1 per
  step, ledger = counters); the report fails on a mismatch.

## D3. Driver design (foc.py; hfa / lowq / g10 unchanged, byte-identical, gated)
- Wrappers on top of lowq's (record only): case dispatcher (low q → lowq.wire_case_x, KH / TGV → hfa's own); the state
  at T captured from the runner's return and saved on the pool (FOC_LASTFIELD, float64 np.savez_compressed, sha256 +
  path in row['last_field']); row['wall_condition'] (FOC_WALL_CONDITION: "shared GPU (up to 4 processes on one L40S)" in
  the campaign, "alone" in the retime stage).
- New runners foc_rk4 / foc_ark4 / foc_ark4_warm: s5_run.run_rk3 / run_ark3 statement for statement, the class changed.
- cmp: explicit (RK3, RK4): stability record = exact pair N_lim (finite at T with rel l2 ≤ 0.1) / N_lim − 1 (lowq's RK3
  rule, started at dt = 2 h_RK3), then for every arm row and each norm hfa.search from N_lim, cap N = 4·window (dt =
  h_RK3/4, the reference's own step); ARK4: hfa.search from the arm's own N, the same cap. "Does not reach within the
  cap" is reported with the cap and the largest N probed, never interpolated. Runs under cmp/<scheme>[__warm]/, searches
  under cmpmatch/ (NOT match*/, which bn_report reads as ARK3).
- ARK3 (low q): hfa.ark3 unchanged (cold, warm), both norms.
- import (high q): byte copies, never overwritten, sha manifest, of job 27911326's 2 reference records (checked equal to
  job 27818706's), every window-2000 ARK3 run cold (KH 203, TGV 192) and warm (KH 118, TGV 101), its 45 arm rows of the 3
  arms, and their 180 ARK3 exact searches (both norms, cold + warm), each into the folder this job reads.
- Identity GATE (tree proof): lowq's (job 27564772 g7 plain strong heater N 8, bit for bit) and g10's (job 27818706 arm
  4 at KH N 65 and TGV N 50, bit for bit); a mismatch stops the job before any campaign run.
- retime: after every task, one rung per case and method that ran under sharing, alone (mem fraction 0.9): low-q plain
  (middle rung), and every comparator at its N* for plain Picard's middle rung (rel l2), else at N_lim. Runs land in
  retime_out/ (fields in FOC_LASTFIELD/retime), never read as campaign rows.
- The cheapest-qualifying rule: the report checks, per ε, that the cheapest measured run of each comparator meeting ε is
  N* (else flagged non-monotone).
- Low-q RK3 cross-check: job 27564772's 8 stored RK3 cells (same reference, step counts 3393/1696/1131, 6200/3100,
  1010/505/337) are not imported (other driver, no last field: a rerun is needed anyway for the field); where this job
  runs the same N, the report compares the errors bit for bit.

## D4. Job layout, run list, estimate
Stages (code/foc_stages.sh): 1 low-q references + high-q import (no jax) → 2 three identity processes (GATE) → 3a the
3 low-q plain ladders in parallel → 3b a pool of 26 comparator tasks, ≤ 4 alive, each task = one (case, method), both
norms serially inside it (they share that method's run cache; no two tasks write the same file), longest first:
- HOT_64: RK3, RK4, ARK3 cold, ARK3 warm, ARK4 cold, ARK4 warm (6)
- H1_64: the same 6;  Q1a_64: the same 6
- KHr_64: RK3, RK4, ARK4 cold, ARK4 warm (4);  TGVL_64: the same 4
→ 4 report → 5 retime alone (low q: plain + 6 comparators per case; high q: 4 comparators per case = 29 runs) → 6 report
--final. Every finished row / record / search is skipped on requeue.
Run counts: 13 low-q plain rows; comparator runs ≈ 15–30 per stability record + exact searches over 13 (low q) and 45
(high q) error levels × 2 norms, cached across targets.

ESTIMATE (walls of jobs 27911326 / 27564772; not measured for the new schemes):
- KH / TGV ARK4: ~1.6× ARK3's 0.13 s/step, N* ~150–350 → 30–60 s a run, ~60–100 runs per (case, variant): ~4–6 GPU-h
  for the four tasks. RK3 / RK4 at window 2000: N_lim ~1300–2000 steps, ~50 ms/step with the per-step CFL records →
  ~1.5–2 min a run, ~20 runs a task: ~2–3 GPU-h for the four tasks.
- Hot bump: RK3 errors at dt = h_RK3 are ~1e-12 (job 27564772), so N* sits near the stability limit (~3000–6200 steps,
  ~3–5 min a run): ~1–1.5 h per explicit task; ARK3 cold + warm ~2–3 h (lowq LOG estimate); ARK4 similar: HOT ~6–8
  GPU-h. Strong heater: RK3 error ~1e-6 at dt = h_RK3 with order ~1 (stored cells), so its searches may run to the cap
  13 572 steps (~11 min a run): ~4–6 GPU-h. Weak heater ~1–2 GPU-h. Low-q ladders + identities + retime ~1.5 h.
- Total ≈ 20–28 GPU-h of serial work. With 4 processes on one L40S (64³ kernels and per-step host syncs do not saturate
  it) the expected wall is ~8–11 h: ONE job (11:55) is expected to fit; if not, the USR1 self-requeue resumes it (every
  finished item skipped; restart cap 8), which is the second chained segment. Largest single task (critical path):
  hot-bump or strong-heater explicit search, ~1.5–3 h.

## D5. Tests (laptop, ONE python process each, numpy only)
- integrators/tests/test_rk4_ark4.py: ALL OK (D2).
- fourth_order_cmp/code/test_foc.py: ALL OK — (1) no jax at import, plan = spec Δt; (2) import of the laptop copy of job
  27911326's OUT: 45 rows, 180 searches, 614 ARK3 runs, byte-equal, re-import a no-op, a changed destination refused;
  (3) paths (RK4 / ARK4 never under ark3/ or match*/; ARK3 = hfa's); (4) ledger checks (a 3-solve ARK4 ledger fails);
  (5) 8 distinct last-field names, float64 save + sha; (6) order fit = 4 on e = 3Δt⁴; (7) report on a toy OUT with
  the real reused KH rows and synthetic RK3 / RK4 / ARK4 runs priced from real ledgers against the L40S tables: 11 ε
  levels on the KH Pareto front, ratios present, costs priced; --final flags the missing low-q rows, the unsearched TGV
  slots and the synthetic ARK4 ledger (a scaled ARK3 one); reused rows not flagged for a missing field.
- Static: py_compile of every file, bash -n of foc.slurm / foc_stages.sh, a local DRYRUN of the stage script (91
  commands printed in order).
- Worktree hygiene: this worktree was created with core.autocrlf true, so 4 gated manifests carried CRLF working copies;
  they were rewritten from `git show HEAD:` (content identical to HEAD, no diff) before stamping. Five earlier
  test temp folders (scratchpad/foc_test_*) could not be removed (delete not permitted here); the test now removes its own.

## D6. Fresh-context review (subagent, read-only; it recomputed the ARK4 order conditions in exact rationals itself)
No CRITICAL. Confirmed: ARK4 coefficients / structure / ledger, the warm class = hfa's ARK3 rule, RK4, patch order (hfa
resolves wire_case / watched / one_run at call time), last-field attribution and names, cmp/ vs ark3/ / match*/
folders, import never overwrites, dry run never initialises JAX. Findings and fixes:
1. MAJOR, report price cache keyed without the case (two cases sharing an N* would share an f-eq). FIXED: key
   (scheme, variant, case, N*), the same as the comparator-run loop.
2. MAJOR, ARK4 ledger check failed falsely on a run that broke inside the march (march returns steps = k − 1, step k was
   charged). FIXED: ARK3 / ARK4 checks use the executed steps (counters n_steps).
3. MINOR, a run that broke by an exception has no final state, so the missing-last-field check failed. FIXED: exempt
   (status broke:exception + "no final state"), still recorded on the row.
4. MINOR, hfa.ark3's provenance file name has no variant / norm (cold and warm tasks of one case overwrite each other).
   FIXED: foc.patch wraps hfa.provenance and appends the variant / norm.
5. MINOR, bn.Refused (import collision) not caught in main. FIXED.
6. MINOR, hfa.search's probe guesses assume order 3 (extra probes for order 4). Kept (hfa unchanged); a "search did not
   close" verdict is reported as non-exact and listed.
7. MINOR, --final flagged "not searched" for a row with no finite error in that norm. FIXED.
8. MINOR, a failed retime wrote its record, so a requeue never retried it. FIXED: recorded only when the run exists.
9. MINOR, order fits included runs at the reference floor. FIXED: runs whose scheme-norm error at T is ≤ 10 × the
   reference's own |h4 − h8| at T are excluded from the order table and counted in their own column.
10. MINOR, slot-limiter race (a finished job between jobs and wait -n delays a slot; no deadlock). Kept.
Re-run: test_foc ALL OK, test_rk4_ark4 ALL OK; restamped.

## D7. Commit, deploy, dry run (5 Nov) — NOT submitted
- Commit ee0add92 (path-limited, 10 files, no Claude lines), pushed without force to origin/fourth-order-cmp-20261105;
  `foc_stamp.py --check`: 70 gates ok; committed foc.slurm carries 0 CR bytes.
- deploy.sh --dest s5_trees/ee0add92 (ORCD socket checked through orcd_safe.sh first): DEPLOY OK 374 files.
- Login-node dry run (DRYRUN=1, venv python, through orcd_safe.sh): 72 sha gates ok, main-tree chain 21 ok, both net
  manifests ok, the 3 low-q references hold c 0 and T, job 27911326's rows (KH 3 × 8, TGV 3 × 7), ARK3 runs (KH 203 /
  118 warm, TGV 192 / 101 warm) and the 4 search folders complete for every row, extended + base references, the 5 L40S
  price tables, plan = spec Δt, import walk PASS (0 unlisted / 0 changed), g10 preset + RK4 / ARK4 + foc / foc_report
  import without jax, all 91 stage commands printed, rc 0.
- Queue at the time: 2 of our jobs queued -> not submitted (spec: the supervisor schedules it). The command:

      mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/fourth_order_cmp/run_foc/log
      cd $HOME/s5_trees/ee0add92/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/fourth_order_cmp && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=$HOME/s5_trees/ee0add92/Stable_implicit_ML_augmented_time_integration_scheme foc.slurm

  (mit_preemptable, 1 L40S, 11:55:00, requeue + USR1 self-requeue + resume, restart cap 8. If a hard second segment is
  preferred over the self-requeue, the same command with `--dependency=afterany:<first job id>` resumes and finishes.)
