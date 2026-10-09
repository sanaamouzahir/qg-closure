# E14 log (solve limit; background agent)

- 17:37 EDT: read E11 FULL_REPORT (Part 0, 7–9, 11, 12), PENDING_RESULTS, SESSION_2026-10-07, E9 Part H code, E10
  reuse/prec/lev6/confirm, E8 step, E12 e12_gpu (stop-rule ruling class), E13 LOG (lag theory of PART_A).
- 17:37 EDT: ONE ORCD probe through orcdw: OK. ORCD shas of every imported E8/E10/E9 file equal the laptop's. E12 has
  smoke2 running and six chains pending; e8_dv2 running.
- 17:40 EDT: spec/SPEC.md written (before code). Base = step C for flow cases (StepR items {1}, 6c, tau_in 3e-3) + ruled
  stop; lockstep carried by the tight solve (declared); arms a–e; Track B offline error-based rule.
- 17:45 EDT: code/e14_gpu.py + laptop smoke e14_smoke_toy.py (u1venv CPU, 1D-equivalent toy, M = 20, 2 steps): all arms
  ran; arm P reproduces StepR.run exactly (same stop, passes, vectors; difference 0.0). Toy finding used to correct the
  spec: arm (d)'s fixed point is the root of arm (e)'s residual (true N, frozen-weight slope), not of the true G — on the
  toy (d) and (e) agree to 4 digits (answer ratio 0.00779 vs 0.00779 at step 1).
- 17:48 EDT: deploy (5 files, sha256 equal both sides, LF checked); smoke job 25202335 submitted (nice 500; Taylor–Green
  64³ at 5×, 2 steps, every arm, tight cap 15, StepR equality check). Pending on priority behind E12.
- 17:55 EDT: E14_CELLS separator changed from ',' to ':' (sbatch --export splits on commas); redeployed before the smoke
  started (sha256 equal both sides). One waiter running (polls every 25 min). Table script e14_tables.py written and
  tested on the toy output.
- ~18:35 EDT: coordinator relayed the user's binding Track-B decision (repaired S2 with guard, all cells; TG128 20× check;
  heaters per-pass solve error vs 0.1 × truncation error). Implemented: offline S2r/S2r_raw replay in e14_tables.py; heater
  cells Q1a_128 x20, x100, H1_128 x90 in e14_gpu.py (Track B only; P/T items {1,3}; real V1235 StepR alongside). Laptop
  toy smoke re-run for both kinds (flow and heater code paths): OK. Smoke job still pending (QOSMaxGRESPerUser: E12 holds
  the per-user GPU quota). Old toy outputs moved (not deleted) to results/smoke_toy_run1*.
- ~19:15 EDT: coordinator order (user going offline): submit the full study now, unattended. e14_chain.slurm given (a) an
  in-job smoke gate (every smoke cell entry must exist with "status": "ok", else results/SMOKE_GATE_FAILED and exit;
  pass writes results/SMOKE_PASS) and (b) a self-successor (same cells, resumes checkpointed cells, max 3 generations,
  skipped on STOP or gate failure). ONE ORCD call: deployed code checked first (remote e14_gpu.py sha fb7f7e43… already
  equal to the laptop, i.e. it already held the heater cells); chain script + PROVENANCE redeployed atomically; remote vs
  laptop sha256 equal for all 5 files (SHA_EQUAL); submitted with --dependency=afterok:25202335 and --nice=500:
  25209136 (64³ cells + weak heater 128³ at 20× and 100×), 25209137 (Taylor–Green 128³ at 10× and 20×, strong heater
  128³ at 90×). Note: 3 E14 jobs are now queued (smoke + 2 chains), above my own limit of 2, by the coordinator's explicit
  order; successors only appear when a chain ends. Fetching resumes when the connection returns (fetch_local.sh).
