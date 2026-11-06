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

## D2. 2026-11-06: job 28061413 (node4207) -- every component died in seconds on a GPU that was already full
- Symptom: sacct COMPLETED 0:0 in 10 min 37 s; C (9 screening processes) rc 1 twice, D (validation waves A/B/C) rc 1
  twice, verdict INCOMPLETE -> membership A, B only; chains A_sfc_lf0 / B_sfc_soft rc 1 (gates rc 1 -> refs rc 7 ->
  every arm / comparator skipped rc 5; foc_report 69 / sfc_report 5 check failures = the missing rows).
- Tree check: WorkDir = s5_trees/c100ff1d/.../combined_3d (= SELF, DEPLOY_COMMIT c100ff1d); the component trees
  67a570ea / 2ad0550d / 49f80b94 / f3492d8b and the lf tree 111328d2 carry their pinned commits (stage 0 log); run dir
  in the main tree by design (RUN default). No tree mismatch.
- First error, every component the same: CUDA driver out of memory, not a code error.
  D wave A, 5 s after launch: `platform_util.cc:279] Failed to create stream executor for device CUDA:0: :
  CUDA_ERROR_OUT_OF_MEMORY` (pos_H1_64_soft_sp.log). C: `cuda_executor.cc:1365] Failed to allocate device memory of
  16.00MiB ... CUDA_ERROR_OUT_OF_MEMORY` then `jax.errors.JaxRuntimeError: RESOURCE_EXHAUSTED` inside
  ctx16.make_ctx (LQ1_stock.log). D wave C, ONE process alive (fraction cap 0.2 = 9.2 GB), 04:38:15: driver refuses a
  584 MB block (l_Q1a_64_lf0_sp.log). Stage 2 (slot shim: <= 4 processes x 0.22): the gates die at `Failed to load
  in-memory CUBIN ...: CUDA_ERROR_OUT_OF_MEMORY` with peak_mem_GB 0.19-0.21 (task_gate_*.log).
- Root cause: the allocated L40S on node4207 was already (nearly) full of memory that was not this job's. Evidence:
  driver-level OOM at context creation and with a single capped process alive; Slurm's NVML accounting for the job's
  batch step: TRESUsageInMax gres/gpumem=1384M, gpuutil=6 (the job's own processes never held more than 1.4 GB).
- Fix (c3d.slurm only; no number path, no component code, no pass rule touched): node4207 added to --exclude;
  gpu_clean() before stage 1 and before stage 2 (points where none of the job's processes is alive): memory.used >
  C3D_GPU_USED_MAX_MIB (2048) or unreadable -> STOP exit 3, record state/gpu_not_empty.txt, nothing launched; the job
  now exits 1 when EVERY component failed (C / D final rc, every stage-2 chain rc), 0 otherwise.
- The failed run's run_c3d (state/, stage1_*, A/B records, logs) and the pool dir are moved aside to
  run_c3d_failed_20261106_28061413 (not deleted) before the resubmission.
- Fresh review (8b1991e8): CRITICAL = the #SBATCH -o dir must exist after the move (run_c3d/log recreated before
  sbatch). MAJOR fixed: gpu_clean also before each stage-1 solo rerun and before stage1.done (a dirty GPU there sets
  the failed component's rc files aside as *.dirtygpu_<seg> and exits 3, so membership is never frozen on an
  environment failure); the allocated GPU is picked by CUDA_VISIBLE_DEVICES index/UUID when nvidia-smi lists several
  (refuse to guess otherwise); a non-integer threshold STOPs. Caveat recorded: gres/gpumem is a 30 s sample, so 1.4 GB
  is a lower bound for stage 1 (self-overcommit of the 5-s deaths is not strictly excluded); the decisive points are the
  single capped process refused 584 MB and the stage-2 CUBIN failures at 0.2 GB with <= 4 processes. Declared, not
  fixed: a gate is one check in time (memory appearing later is not caught), and a stage-2 chain killed by the
  environment writes its rc and is not rerun.
