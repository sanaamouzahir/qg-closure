# Task A2 (Sonnet helper A, mechanical): rewrite the queues (v2) + GPU-h

Same rules as Task A (write only under experiments/X4_hem_novelty/scheme/queues/ and scheme/tasks/TASK_A2_RESULT.md;
no ORCD, no launches, no commits, no deletions, no code). Renames since Task A: the start switch is now `+hems`
(HEM-S); `+hem1start` no longer exists. DELETE NOTHING: overwrite queue_R_x4_hem1.txt with a one-line comment
"# superseded by queue_R_x4_hot.txt (v2)" and keep queue_R_x4_embest.txt name (overwrite it with v2 content).

Every queue: header (purpose; PREPARED NOT LAUNCHED; "one change per arm" + the declared combinations listed below;
identity rule; GPU-h with basis; launch placeholder
`#   sbatch -J e31_<tag> -p mit_normal_gpu --nice=200 --export=ALL,E31_LANE=R,E31_QUEUE=<file>,E31_NICE=200 e31_job.slurm`),
then ids. Identity rule line: `# (0) switch-off identity, FRESH id nNN: MUST read 5.218646823913908e-09 /
5.344722958653048e-09 / 5.484508254404822e-09 at units 10/20/30, else STOP.` Self-check rule line: `# (1) GPU
self-checks of the new switches (legacy refs, 3 intervals): must complete, f-law held on every step.` Mark recorded ids
with a trailing `# recorded` (skip-if-done). Verify no duplicate ids; print the id count in the header.

## Q1 queue_R_x4_hot.txt (tag X4hot) — ORDER FIRST
```
SMOKE|TGVm_64|x10|n36
SMOKE|HOT_64|x200|n3+e36+edeg3+hems
SMOKE|HOT_64|x200|n3+e36+hems
SMOKE|HOT_64|x200|n3+e36+hpred
```
Block A (the first experiment), for M in 1000, 750, 500, 300, 200 (this order), five ids per M:
```
OURS|HOT_64|x<M>|base+e36+edeg3+hems      # target: degree-3 E + HEM-S (2 changes vs current: declared)
OURS|HOT_64|x<M>|base+e36+edeg3           # degree-3 E + ramp (one change: E)
OURS|HOT_64|x<M>|base+e36+hems            # locked E + HEM-S (one change: start)
OURS|HOT_64|x<M>|base+e36                 # locked E + ramp = current
OURS|HOT_64|x<M>|base+e36+perun+hems      # pe_run + HEM-S (2 changes vs current: declared)
```
Block B, for the same M order: `OURS|HOT_64|x<M>|base+e36+perun` (pe_run + ramp control).
Block C (predictor arms on the current base, one change each vs `base+e36`, whose hot-bump start is u0 = u_n), same M
order: `OURS|HOT_64|x<M>|base+e36+hpred` and `OURS|HOT_64|x<M>|base+e36+psbdf2`.
Header note (copy): "M = 300 and 750: the reference covers only some multiples (Task A A2): errors at the covered
units only."

## Q2 queue_R_x4_embest.txt (tag X4eb)
```
SMOKE|TGVm_64|x10|n37
SMOKE|H1_128|x50|n3+e36+embnd
SMOKE|H1_128|x50|n3+e36+embest
```
then every non-identity id of experiments/X3_numerics_lane/code/item4_e1sweep/queue_R_x3_e1sweep.txt in its order
(as in Task A), then the BOUND-form cells (first), then the rational-form cells, each in the order
x450, x90 (base), x1000, x1500, x2250, x2600 (ext), x50, x20, x10 (base):
`OURS|H1_128|x<M>|base+e36+embnd` / `OURS|H1_128|x<M>|ext+e36+embnd`, then the same with `embest`.

## Q3 queue_R_x4_tgv.txt (tag X4tg)
```
SMOKE|TGVm_64|x10|n38
SMOKE|TGVL_64|x100|n3+e36+p9pc
SMOKE|TGVL_64|x100|n3+e36+hpred
```
then for M in 100, 120, 150, 200 (Taylor-Green 64^3, extended window, 600 units): four ids per M:
```
OURS|TGVL_64|x<M>|ext+e36            # control (current chord)
OURS|TGVL_64|x<M>|ext+e36+p9pc       # P9, 10 inner GMRES iterations per preconditioner application
OURS|TGVL_64|x<M>|ext+e36+p9pc20     # P9, 20 inner iterations
OURS|TGVL_64|x<M>|ext+e36+hpred      # P10 predictor (separate arm)
```
Header note: "P9 is a preconditioner only: compare outer GCRO vectors per step, inner iterations (rec p9), tangents
(n_tan + p9.n_tan) and wall; the end-state error must equal the control's to the solve tolerance."

## GPU-h (L40S), basis next to each number
Use the recorded walls you found in Task A (TASK_A_RESULT.md) plus, for Q3, the recorded entries
`OURS|TGVL_64|x<M>|ext+e36` / `base+e36` (find them under E31/results/*/entries; report what exists). Multipliers:
edeg3 arms 1.0x the locked-E wall of the same start (3 factor solves vs 5: an upper bound); hems arms 1.0x; perun 1.5x;
hpred / psbdf2 1.0x; p9pc 3x and p9pc20 5x the control wall (inner tangents; state it); embnd 1.65x and embest 2.0x the
recorded base+e36 wall (state it); missing control walls: say so and use the nearest recorded rung scaled by steps.
Write TASK_A2_RESULT.md: paths, id counts, duplicates check, GPU-h per queue and total, mismatches. Then finish.
