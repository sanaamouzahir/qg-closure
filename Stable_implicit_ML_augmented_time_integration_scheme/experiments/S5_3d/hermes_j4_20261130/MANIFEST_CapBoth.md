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

## Order inside the job (`j4_capboth.slurm`)
Guards (j4_capt3.slurm's verbatim + the network's); disk rule F - 180 >= 20; unit tests per arm; both smokes at once;
NET-LS's fire timed alone (S-net's time step); packing 2 + 2 (each arm's smoke peak, <= 0.9 card); both drivers at once;
walls (`cap_net/report/capboth_walls.csv`, SHARED GPU flag).

## Queue
1 L40S, 16 cores, 240G (v2_rec holds about 220 MB per captured step until the march ends: up to about 47 GB per child),
mit_normal_gpu,mit_preemptable, 6:00 h (mit_normal_gpu's maximum; the estimate x 1.5 is about 7.5 h; the requeue resumes),
requeue.  Estimate about 5.0 h: 1,249 labelled steps per arm x 21 s (median measured label wall, S-record job 31100163,
KHr_64 N 215, 15.5-36.5 s) + marches (S-stop A3 walls x 1.5) + HERM = 18.1 run-hours on 4 slots + 0.5 h.
