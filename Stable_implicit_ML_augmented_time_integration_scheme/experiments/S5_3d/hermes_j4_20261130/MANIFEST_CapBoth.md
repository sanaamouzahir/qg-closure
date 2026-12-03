# MANIFEST CapBoth — in-loop data generation, both arms in one job (Sanaa's direct orders, 2 Dec 2026)

17:45 "add the network arm"; 17:50 "both arms as one job"; 18:05 "two arms, one with the linear map update, and the
other one with the network update"; 18:45 GO: (a) every fire on every step, (b) byte cap per arm, (c) the relaxed label
rule kept; ~19:15 ruling: cap 90 GB per arm (option A; the all-labelled estimate is 87.0 GB), --time 6:00 with requeue.
New files only: `j4_capnet.py`, `j4_capboth.slurm`, `test_j4_capnet.py`, this file.  No existing file edited
(j4_capt3, j4_cap, j4_ss, j4_sc, j4_snet_entry, j4_snet: sha256 pinned at 2c70c877 in test 6).  Exit rule ON on every run.

| Arm | Corrector | Stop | Output | Check 1 reference (read only) |
|---|---|---|---|---|
| al1 | A-L1 (sha256 084780b8...) | T3 | `$NIGHT/cap_t3` (+ S-cap-T3's 2 HERM runs) | S-stop A3 / the ladder's HERM |
| net | NET-LS = R-1 + MLP 70-32-32-5 SiLU, L_log, seed 2 (sha256 2b0038c8...) | T3 | `$NIGHT/cap_net` | S-net NETT3 (`$NIGHT/snet_2`) |

Both arms: `j4_capnet.py all --which al1|net`; the child is S-cap-T3's `j4_capt3.run_child`, unchanged; NET-LS installed
as S-net installs it (`j4_snet_entry.extend`, `run_with_box`).  ALT, gate 0.4, T3, the seven capture rungs.

**Capture (a).** Every step's first full attempt: on n % 3 == 0 S-cap's pick (first fire, plain pass after it, later
fires); on every other step its fires only.  `--all-fires` binds `j4_cap.want_every / pick_cap / after_march` in the
child for the call, restored after.  HERM unchanged (every third step, scalars only).
**Labels (c).** S-cap-T3's route + rule a) (Newton's last iterate within 1e-10).
**Bytes (b).** `--cap-gb 90` per arm; estimate from the reference run's passes.csv with this rule (A3: 2,341 records,
1,928 fire records, 87.0 GB all labelled + smoke <= 1.1 GB); refused above 90 GB.
**Resume.** Finished runs are never rerun (cs.run_dag's done test = cap/cap_stat.json); an interrupted run reruns in a
new attempt folder.  Its earlier claim is removed before it starts (`drop_stale_claims`, same run only) and at every
driver segment start (`reconcile_ledger`, unfinished claims; `done/ledger_reconcile.json`), so no byte is counted twice.
Files of interrupted attempts stay on disk (nothing deleted) and are listed.
**Requeue.** `--signal=B:USR1@600` -> `stop_requeue`: both drivers stopped (their PIDs), `scontrol requeue`, exit 0
(test 10 runs the slurm's own trap block under bash).

**Job 31394952 (failed in 34 s at the unit tests) and its fix.** Test (5b) looked for S-stop's runs only at a laptop path
or CAPNET_NIGHT, which the job did not set.  Fix: the slurm's arm-2 test line exports CAPNET_NIGHT=$NIGHT; the test
reads CAPNET_NIGHT or NIGHT; with NIGHT exported (JOB MODE) no laptop copy is ever used.  Standing step (TESTS.txt):
both arms' unit-test block, read from the slurm, run under env -i with only the job's variables and a NIGHT mirror of
job paths (it fails on the old code with the job's own error).  Reuse of the failed job's `$NIGHT/cap_net` (done/JOB_ID,
W/, log/ only): only with CAPBOTH_REUSE_JOB=31394952, appended to done/REUSED.txt, nothing deleted or overwritten
(test 11).  `$NIGHT/cap_t3/done/unit_tests.ok` from 31394952 is kept: arm al1's test files are unchanged.

## Order inside the job (`j4_capboth.slurm`)
Guards (j4_capt3.slurm's verbatim + the network's); disk rule F - 180 >= 20; unit tests per arm; both smokes at once;
NET-LS's fire timed alone (S-net's time step); packing 2 + 2 (each arm's smoke peak, <= 0.9 card); both drivers at once;
walls (`cap_net/report/capboth_walls.csv`, SHARED GPU flag).

## Queue
1 L40S, 16 cores, 240G (v2_rec holds about 220 MB per captured step until the march ends: up to about 47 GB per child),
mit_normal_gpu,mit_preemptable, 6:00 h (mit_normal_gpu's maximum; the estimate x 1.5 is about 7.5 h; the requeue resumes),
requeue.  Estimate about 5.0 h: 1,249 labelled steps per arm x 21 s (median measured label wall, S-record job 31100163,
KHr_64 N 215, 15.5-36.5 s) + marches (S-stop A3 walls x 1.5) + HERM = 18.1 run-hours on 4 slots + 0.5 h.

## CapNet2 (2 Dec 2026 ~20:00 ruling, after job 31400399's network smoke stopped on check 2)
- The network arm's check 2 is RECORD ONLY. Per fire, `probe_dir` records the independent offline map against the stored
  c along four paths: jax default matmul precision on the default device (the GPU in the job), precision 'highest',
  the CPU, and numpy float64. Each path gets S-norm relative, max |diff| and max |diff| / max |c|.
- The precision probe stops (exit 5) if, on any fire, the default path's max |diff| / max |c| is >= 1e-3
  (`PROBE_STOP`, ~20:30 ruling, superseding 1e-5). TF32 differences between two float32 paths are ~1e-4 (measured
  6.3e-5 to 2.7e-4); a wiring bug is O(1e-2) or more. `tf32_confirmed` (recorded) = 'highest' farther from the stored
  c than the default path, and >= 1e-5.
- Check 3 (finite) stays gating (`finite_dir`).
- The network arm alone: `j4_capnet2.slurm` with `CAPNET_SUB=cap_net_2` (its own folder; `$NIGHT/cap_net` of job 31400399
  is read-only). New file; test 13 covers it; its unit-test block passes the clean `env -i` run (`clean_env2.sh`).
