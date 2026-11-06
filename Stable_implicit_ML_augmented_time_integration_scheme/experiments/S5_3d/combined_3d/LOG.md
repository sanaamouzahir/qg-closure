# combined_3d: decision log

## D1. 6 Nov: build (Q15 order: every pending 3-D component in ONE job)
- The six old jobs (28034451/52, 28034453/54, 28043340, 28044026) confirmed gone from squeue (sacct: CANCELLED; the
  chains never started; lq / spv ran 2-4 min, no complete record).
- Branch combined-3d-20261106 = smooth-flux-cmp-20261105 (fa369177: sfc.py at 2ad0550d) merged with
  lowq-cases-20261105 and smooth-positivity-20261105 (both off the order-loss tip: they carry the faster_scheme
  rhem3.py change). rhem3.py is kept at the full job's bytes (c620d...): the full-job gates and the arm chains need
  it; the stage-1 components run from their own deployed trees (49f80b94, f3492d8b) with their own rhem3.
- Branch combined-3d-lf-20261106 = smooth-positivity-chain-lf-20261105 (e32910f0: sfc.py at 67a570ea) + the same two
  merges + the same rhem3 restore + combined_3d/code byte-equal: the frozen-alpha0 arm tree.
- New code (wrappers + scheduling, no number path): code/spc.py (the draft heater-chain wrapper + report / caselist),
  code/lqc.py (new cases into sfc / foc / hfa: case builder, registry, stock trajectory, prices), code/c3_chain.sh
  (sfc_stages.sh's pool scoped), code/c3_gates.py (verdicts + membership), code/sitecustomize.py (slot limit),
  c3d.slurm (the job), code/test_c3d.py.
- Review (fresh context): no CRITICAL; MAJOR = stage-1 memory caps ~1.8x the device when C and D share the GPU (declared in PLAN section 3; the rerun-alone rule covers an OOM); MINOR fixed: empty-array guard, status text; lf arm tree commit 111328d2 pinned in c3d.slurm.
- Laptop checks (ONE process, numpy only; S5_EXPERIMENTS = the laptop main tree): test_c3d.py ALL OK in both arm trees (22 checks; the slot shim needs fcntl: ORCD dry run).
