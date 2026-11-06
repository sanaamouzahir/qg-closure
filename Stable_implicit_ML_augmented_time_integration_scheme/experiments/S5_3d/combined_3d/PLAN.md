# The combined 3-D job (6 Nov 2026): every pending 3-D component in ONE Slurm job

Order (Sanaa, Q15): the six separate jobs (full-run chains 28034451->52 and 28034453->54, low-q screening 28043340,
smooth-positivity validation 28044026) are cancelled; their work runs in ONE job. Rules written before the run.

## 1. Components (reused, not rewritten; each runs its OWN deployed tree and script, sha-gated by itself)
| | what | tree (s5_trees/) | script |
|---|---|---|---|
| A | full-T comparison, frozen-alpha0 smooth flux (all 5 cases, every method, own references) | 67a570ea | smooth_flux_cmp/sfc.slurm |
| B | the same, smoothed wave-speed flux | 2ad0550d | smooth_flux_cmp/sfc.slurm |
| C | screening of the 3 new low-q cases (pass rule: lowq_new_cases/PLAN.md section 3) | 49f80b94 | lowq_new_cases/lq.slurm |
| D | validation of the smooth positivity treatment (pass rule: smooth_positivity/PLAN.md section 5) | f3492d8b | smooth_positivity/spv.slurm |
| D arms | heaters + smooth positivity sigma 0.5, both fluxes | this tree (smooth speed) + the lf arm tree (frozen alpha0) | combined_3d/code/c3_chain.sh + spc.py |
| C arms | each passing new case, both fluxes, plain Picard + every competitor | same two arm trees | c3_chain.sh + lqc.py |
The two arm trees = the full job's code of each flux (sfc.py at 2ad0550d / 67a570ea, rhem3.py at the full job's bytes)
+ the merged component folders (smooth_positivity/code/spos.py, lowq_new_cases/code/lq_cases.py byte-equal to the
validated trees) + combined_3d/code (byte-equal in both trees: C3D_MANIFEST.sha256, compared at the start).

## 2. Stage 0 (every segment): identity gates
Each component's own dry run (DRYRUN=1 of its script: every sha gate, the read-only inputs, the plan, the import walk;
no jax), for all six trees, + the wrapper manifests + "no other sitecustomize in the venv". Any failure = STOP.
The GPU identity gates stay where each component runs them (A / B: the stock identity gate in their pools; the arm
chains: the low-q stock identity gate, foc.py identity --part lowq, before any smooth run).

## 3. Stage 1: the gates, in parallel; verdicts and membership before stage 2
AMENDED 6 Nov (LOG D3): C and D now run one after the other (each alone on the GPU, its own processes in parallel); a
budget preflight refuses any concurrent set > 0.92 of the card. The parallel text below is the original plan.
C and D run at the same time on the GPU, each its own script, pass rules unchanged. Declared deviations (scheduling
only): every `timeout S` of their scripts is scaled x2 (each was sized for a GPU alone); OUT = run_c3d/stage1_lq,
run_c3d/stage1_spv; restart caps 60 (pre-emption). GPU memory: each script keeps its own XLA memory caps (lq 9 x 0.1, spv waves ~0.9): together the caps reach ~1.8 x
the device (PREALLOCATE false: caps, not reservations; the real 64^3 working sets are smaller, unmeasured). An
out-of-memory or time-out in the shared run is caught by the next rule. A component that ends with rc != 0 in the shared run is rerun ALONE
once (its records resume: finished items are skipped). Then code/c3_gates.py reads the verdicts with the components'
own code (lq.verdict per case; spv's verdict.json) and writes run_c3d/state/verdicts.json + membership.json:
- always: A and B;
- D = PASS: the heater arms with smooth positivity under both fluxes (same arms, competitors, searches, records, final
  fields as A / B, their own references);
- for each new case with C = PASS: that case under both fluxes, plain Picard + every competitor.
membership.json is never rewritten (a later read that would change it is refused).

## 4. Stage 2: the full comparison
AMENDED 6 Nov (LOG D3): the member chains run one after the other (A, B, D arms lf0 / soft, C arms lf0 / soft).
- New cases first: their L40S price table (lqc.py prices: production f at u(0), prices3d protocol, ALONE on the GPU).
- Then every member chain at once: A, B (sfc.slurm, unchanged) and the gated chains (c3_chain.sh: sfc_stages.sh's pool,
  tasks and stages scoped to the chain's cases and the low-q stock gate).
- New-case rule (lqc.py, constants fixed here): window W = 128 m0 h_RK3 (m0 = the screening's step at acoustic CFL 0.04),
  rungs N = 128, 96, 64, 48, 32, 24, 16 (dt = m0 ... 8 m0 h_RK3, CFL ~0.04 ... ~0.32); start = u(0) + sfc's 48 h_RK3
  warm-up under the smooth flux; alpha0 from a production-flux RK3 h/4 trajectory over the window built in the chain
  (the E31 stored references' role); labels LQn_64.
- Recorded exactly as each component records (q, dt, N, passes, fallbacks, costs with the start separate, errors at T
  in both norms, per-field errors, final fields, exact cheapest-qualifying searches).

## 5. One job, one L40S
mit_preemptable, 2-00:00:00, --requeue, --signal=B:USR1@900 (the trap requeues; every stage resumes from its markers
in run_c3d/state and the components' own finished-run skips), --exclude=node3006. Stage-2 GPU sharing: ONE global limit
of 4 python processes (code/sitecustomize.py on PYTHONPATH for stage-2 processes only: a slot lock per process; a retime
waits until every chain is in its retime phase, then takes all 4 slots = alone). Scheduling only, no number path.

## 6. Expected wall time
Stage 0 ~0.3 h; stage 1 ~1.5-2.5 h (+ <= 1.5 h if a gate reruns alone); prices ~0.2 h; stage 2: A + B were 10-13 h
each alone on 4 slots -> ~20-26 h together, + D arms ~4-6 h, + C arms ~1.5-3 h per passing case (both fluxes), +
retimes ~1-2 h. Total ~25-40 h; under the 48-h limit (a requeue continues the rest).
