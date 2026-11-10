# NN2 data v3 (spec experiments/S5_3d/spec/NN2_DATA_V3_spec.md): log

## D1. 9 Nov evening: built and tested, NOT submitted (GPU)
- Branch nn2-data-v3-20261109 off g10p-test-20261109 (36b1cc93). Code commit 773742ce (spec v0.2).
- Sanaa's rulings implemented: useful passes only (clean q in [0.4, 1] from pass 2, until a solve's first q > 1), up to
  10 per step, full-dt attempt first, no per-solve cap; steps = the union of the three old runs' maps (670 of 681, every
  rung); P worker processes on one L40S, rename-claimed queue of reference groups, longest first, P from the smoke's
  measured peak memory (floor 5.5 GB + 0.6 GB context per worker: P = 6 at 82 % of 46 GB), OOM preflight (rc 8).
- Laptop tests: test_n2d3.py 61/61 with the v2.1 trainer extract (9a4fb3c8: n2v2_data / n2v2_train / n2v2_names) and
  58/58 without; n2d3_restart_test.py 12/12 (phase C, SIGTERM, POSIX only: on ORCD); test_g10p.py 51/51.
  One of ten laptop restart-test runs: a surviving worker's sample errored in D2 (rc 1), not reproduced in 9 reruns;
  suspected Windows file locking on os.replace; the Linux CPU job below is the authority.
- Fresh-context review (9 Nov) and actions:
  - MAJOR 1, the sample's full attempt starts with no estimate (rational predictor, no relative stop): declared in the
    spec (section 1). It is the production state after a fallback under g10p (pred_after_fallback = rational), and at
    high q no full step was ever accepted, so no estimate exists there either.
  - MAJOR 2, labels from two maps (FD-J.f continuation vs exact-J.f Newton): every Newton root is now polished by the
    scheme's own FD map (continued to 1e-12 / stall <= 1e-11); its root is the label when it converges, the gap is
    recorded; otherwise the exact-J.f root is kept and the record says target_map = exact J.f.
  - MINOR: pass-cap solves go to continuation first; the last iterate formed lazily; RefSweep levels computed once per
    group (one forward sweep); a missing stored state is a RuntimeError (sample error), not an exit; c recomputed from
    the step index; the USR1 trap installed before the smoke (which now runs in the background); the -o log path
    documented as mandatory.
- Line endings: this clone has core.autocrlf = true, so `git archive` emitted CRLF (sbatch refused the first CPU submit:
  "DOS line breaks"; no job was created). The committed blobs are LF. Redeployed with `git -c core.autocrlf=false
  archive`; checked: no CR byte in the payload.

## Deploy
- Tree /home/sanaamz/s5_trees/773742ce/Stable_implicit_ML_augmented_time_integration_scheme (472 files: integrators,
  ml3d, experiments/S5_3d + deploy_extra.txt; committed bytes of 773742ce by git archive with autocrlf off; every
  sha256 checked on ORCD against the local manifest, DEPLOY_MANIFEST.sha256 in the tree). Sent through the safe socket
  wrapper only (orcd_safe.sh).

## CPU job (restart test + dry run): 28548936
- mit_normal, 4 CPUs, 1.5 h limit; out /orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/dry (log/n2d3_dry.28548936.log).
- Outcome: see D2.

## D2. CPU job 28548936: COMPLETED, exit 0:0, 2 min 03 s; DRY worst rc 0
- Restart test 15/15 on Linux: hard kill mid-write (rc 137) -> resume: finished steps untouched, the interrupted one
  redone, records bit-identical to an uninterrupted run, no tmp file; SIGTERM (rc -15) -> resume: all done, identical,
  assemble OK; 3 workers on one queue: every sample run exactly once, queue drained; a worker killed inside its group:
  the others finish (rc 0), the restart rebuild reclaims exactly its 2 unfinished samples, identical records.
  (The one laptop D2 flake did not appear on Linux.)
- Plan: pilot 8 steps. The real KH path reached the GPU check (expected stop on CPU).
- 16^3 wiring case through the real run_step on CPU: M 1 -> 0 records (converged fast); M 6 -> 7 full-attempt records,
  target by continuation, assembled into the trainer layout. Pilot diagnostic on that solve: the exact-J.f Newton root
  (residual 7.7e-13) vs the continued FD-map target: gap 1.3e-11 x nu (Newton wall 16.8 s on CPU).

## GPU submit lines (NOT submitted: wait for the phase-1 test 28540274 and Sanaa)
n2d3.slurm: mit_preemptable, l40s:1, --time=04:00:00, --time-min=01:00:00, --requeue, --signal=B:USR1@600,
--exclude=node3006,node4207, 16 CPUs, 128 GB. On ORCD (login node: submission only):

    T=/home/sanaamz/s5_trees/773742ce/Stable_implicit_ML_augmented_time_integration_scheme
    # pilot (8 samples, ~30 min wall)
    O=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_pilot; mkdir -p $O/log && cd $T/experiments/S5_3d/nn2_data_v3 && sbatch -o $O/log/%x.%j.log --export=ALL,N2D3_WHICH=pilot,N2D3_OUT=$O,S5_CODE_ROOT=$T n2d3.slurm
    # full (670 samples, ~5-6 h wall at P = 6: two segments of the 4 h request, requeue resumes) -- after the pilot
    O=/orcd/pool/005/sanaamz/S5_3d/nn2_data_v3/run_full; mkdir -p $O/log && cd $T/experiments/S5_3d/nn2_data_v3 && sbatch -o $O/log/%x.%j.log --export=ALL,N2D3_WHICH=full,N2D3_OUT=$O,S5_CODE_ROOT=$T n2d3.slurm
    # reduced fallback: the same with N2D3_WHICH=reduced and O=.../run_reduced
