# Task A (Sonnet helper, mechanical): recorded walls, reference coverage, two queue files, GPU-h

Repo root: C:\Users\mouza\Downloads\qg-closure\Stable_implicit_ML_augmented_time_integration_scheme (branch e1-land).
E31 = experiments/E31_lock_scheme. Write ONLY into experiments/X4_hem_novelty/scheme/queues/ and
experiments/X4_hem_novelty/scheme/tasks/TASK_A_RESULT.md. Do not edit any other file. No ORCD/ssh calls, no git
commits, no launches, no deletions. Python: plain `python` (Windows) is fine for reading JSON. Reduce over finite
values only (NaN-safe; lesson L016). Keep RAM small.

## A1. Recorded walls (read local JSON entries under E31/results/*/entries/)
For each id below report: lane folder, status, completed, n steps done, entry_wall_s, wall_start_s and wall_steps_s
(row["totals"]), err_end, fail_clause, start.starter, and the e36 accounting true_f / true_tangents if present.
- Hot bump: OURS|HOT_64|x{100,200,1000,2000,2450}|base+e36 and the same with +hermite, +ts1, +ts2, +oracle.
  (file names replace | by __)
- Any entry anywhere under experiments/ whose name contains HOT and perun (e.g. E31/results/R/entries/
  SMOKE__HOT_64__x200__n3+perun.json): status, fail clause, what failed (print the start block's ramp_steps stop_fired /
  passes). Also grep experiments/E27_order4_recovery/report/*.md and E27 LOG.md for "pe_run" near "hot" / "HOT" and
  quote (with file:line) the lines that record pe_run failing on the hot bump with the ramp. If nothing is found, say so.
- Strong heater: OURS|H1_128|x{10,20,50,90,450}|base+e36 and OURS|H1_128|x{1000,1500,2250,2600}|ext+e36: entry_wall_s,
  steps, mean passes per step, fraction of steps whose stop_fired == "E1".
- Identity cells: every local entry SMOKE__TGVm_64__x10__n* : entry_wall_s and errs at units 10/20/30.

## A2. Reference coverage for the hot bump
Find which unit indices c the HOT_64 reference holds (E31/results/DH/entries/REF__HOT_64.json: look inside "row" for
saved units / list; also E31/code/e31_run.py REFS_DEFAULT "HOT_64"). The hot-bump window is 31 intervals of M units.
For M in {200, 300, 500, 750, 1000}: are all multiples j*M (j = 1..31) covered? List the uncovered ones per M.

## A3. Queue 1 file: experiments/X4_hem_novelty/scheme/queues/queue_R_x4_hem1.txt
Header lines start with '#'. Header must state: purpose (plan v2 section 5.2: hot bump 200-1000x with pe_run + the
one-step HEM1 start, plus controls), PREPARED NOT LAUNCHED, the identity rule below, the GPU-h estimate with its basis,
and the launch form (placeholder line exactly:
`#   sbatch -J e31_X4h1 -p mit_normal_gpu --nice=200 --export=ALL,E31_LANE=R,E31_QUEUE=queue_R_x4_hem1.txt,E31_NICE=200 e31_job.slurm`).
Ids, in this order:
```
SMOKE|TGVm_64|x10|n36
SMOKE|HOT_64|x200|n3+e36+hem1start
SMOKE|HOT_64|x200|n3+e36+perun+hem1start
```
then for M in 200, 300, 500, 750, 1000 (cheap = large M first is NOT wanted here; keep this order: 1000, 750, 500, 300,
200), four ids per M:
```
OURS|HOT_64|x<M>|base+e36+perun+hem1start
OURS|HOT_64|x<M>|base+e36+perun
OURS|HOT_64|x<M>|base+e36+hem1start
OURS|HOT_64|x<M>|base+e36
```
Identity rule line (copy): `# (0) switch-off identity, FRESH id n36: MUST read 5.218646823913908e-09 /
5.344722958653048e-09 / 5.484508254404822e-09 at units 10/20/30, else STOP.`
Self-check lines: `# (1) GPU self-check of the new switch (legacy refs, 3 intervals): must complete, f-law held on every
step, start.starter == "hem1 (one-step HEM start, no ramp)".` Mark which OURS ids are already recorded (skip-if-done
makes them harmless) in a trailing comment on that line.

## A4. Queue 2 file: experiments/X4_hem_novelty/scheme/queues/queue_R_x4_embest.txt
MERGE with experiments/X3_numerics_lane/code/item4_e1sweep/queue_R_x3_e1sweep.txt (which already supersedes
E31/code/queue_R_wins_h1order.txt). Content: header (purpose: embedded estimator +embest on the strong-heater ladder
alongside the X3 E1-factor ladder; supersedes queue_R_x3_e1sweep.txt FOR LAUNCH, that file not edited; PREPARED NOT
LAUNCHED; GPU-h with basis; launch placeholder `#   sbatch -J e31_X4eb -p mit_normal_gpu --nice=200
--export=ALL,E31_LANE=R,E31_QUEUE=queue_R_x4_embest.txt,E31_NICE=200 e31_job.slurm`), then:
```
SMOKE|TGVm_64|x10|n37
SMOKE|H1_128|x50|n3+e36+embest
```
(identity rule line as above but n37; self-check line: must complete, f-law held, every step record has
"embest" with finite "e_emb" values), then EVERY non-identity id of queue_R_x3_e1sweep.txt in its order (its own
identity cell n32 dropped: one identity per queue; say so in the header), each id exactly once (no duplicates: check),
then the embest cells, cheap first:
```
OURS|H1_128|x450|base+e36+embest
OURS|H1_128|x90|base+e36+embest
OURS|H1_128|x1000|ext+e36+embest
OURS|H1_128|x1500|ext+e36+embest
OURS|H1_128|x2250|ext+e36+embest
OURS|H1_128|x2600|ext+e36+embest
OURS|H1_128|x50|base+e36+embest
OURS|H1_128|x20|base+e36+embest
OURS|H1_128|x10|base+e36+embest
```
Verify mechanically: no id appears twice; count ids; print the count in the header.

## A5. GPU-h estimates (L40S), write the basis next to each number
- Queue 1: a recorded counterpart wall where it exists (pe_pfloor + ramp at 200 / 1000); for 300 / 500 / 750
  interpolate linearly in log(M) between the recorded base+e36 walls of 200 and 1000; HEM1 arms = the same wall as
  the ramp cell of the same M and set (one step replaces K+1 ramp steps, so this is an upper bound); pe_run arms = 1.5x
  the pe_pfloor wall (safety factor, state it). Identity cell = the mean recorded identity wall; SMOKE self-checks =
  3/31 of the x200 wall each. Add 0.1 GPU-h job start-up.
- Queue 2: the X3 header's own estimate for its cells (copy: ~3.0 + ~2.3 GPU-h, unless A1 shows some already ran:
  then subtract their recorded walls); embest cells = the recorded base+e36 / ext+e36 wall of the same rung x 1.65
  (the upper multiplier X3 measured for F = 0.001: the embedded estimate is smaller than 7/1440 on stiff modes, so E1
  needs more passes; state this). Plus identity, self-check (3/k of the x50 wall, k = that cell's interval count), 0.1
  start-up.

## A6. Deliverable
experiments/X4_hem_novelty/scheme/tasks/TASK_A_RESULT.md: the A1 tables, A2 coverage, the two queue paths with id
counts, the GPU-h table, and a list of anything that did not match this task (e.g. a missing entry). Plain short
sentences. Then finish.
