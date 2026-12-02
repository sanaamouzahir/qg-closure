# MANIFEST CapBoth — in-loop data generation, both arms in one job (Sanaa's direct orders, 2 Dec 2026 17:45 / 17:50 / 18:05)

"Add the network arm in there"; "both arms as one job"; "when we are running herm, we keep two arms, one with the linear
map update, and the other one with the network update".  New files only, on top of 2c70c877: `j4_capnet.py`,
`j4_capboth.slurm`, `test_j4_capnet.py`, this file.  No existing file edited.  Exit rule ON on every run.

| Arm | Corrector | Stop | Code | Output | Check 1 reference (read only) |
|---|---|---|---|---|---|
| 1 | A-L1 (sha256 084780b8...) | T3 | `j4_capt3.py all`, unchanged, same arguments as `j4_capt3.slurm` (only `--cpus`) | `$NIGHT/cap_t3` | S-stop A3 / ladder HERM |
| 2 | NET-LS = R-1 + MLP 70-32-32-5 SiLU, L_log, seed 2 (sha256 2b0038c8...) | T3 | `j4_capnet.py all` = S-cap-T3's child (`j4_capt3.run_child`) inside S-net's binding (`j4_snet_entry.extend`, `run_with_box`) | `$NIGHT/cap_net` | S-net NETT3 (`$NIGHT/snet_2`) |

Arm 2: the seven capture rungs of S-cap-T3, same capture rule (every third step, all fires of a captured step), same
labels with u*, same npz/csv format, same gating checks (1 identity, 2 offline c to 1e-6, 3 finite, T3), its own 32 GB
byte cap.  Check 2's offline map: numpy features + numpy R-1 (`j4_cap.c_al1`) + j4_nn's network forward on float32
features; a numpy float64 forward is recorded only.

## Order inside the job (`j4_capboth.slurm`)
1. Guards: arm 1's lines verbatim from `j4_capt3.slurm`; arm 2: weights source + copy sha256, S-net DONE, `sn_table.csv`
   sha256 0e2eda5f..., NETT3 runs, fresh `$NIGHT/cap_net`.  Disk rule F - 64 >= 20.
2. Unit tests: arm 1's line verbatim; arm 2: `test_j4_snet.py`, `test_j4_capnet.py` (real weights, real D1 record).
3. Both smokes at once (arm 2 also S-net's memory gate).
4. The network fire timed alone on the card (S-net's `time` step) -> `cap_net/done/sc_timing.json`.
5. Packing (`j4_capnet.py pack`): per-arm cap from each smoke's peak (J.caps), 3 + 2 processes, <= 0.9 card, else
   fewer, else exit 6.
6. Both drivers at once, each with its own cs.run_dag, done markers and DONE.  One arm failing does not stop the other.
7. `report/capboth_walls.csv`: run walls of both arms, flagged SHARED GPU.

## Queue
1 L40S, mit_normal_gpu,mit_preemptable, 5:30 h, requeue (USR1 600 s / TERM -> both drivers stopped, requeue).
Estimate about 3.4 h (not measured): smokes 0.5 h; arm 2's 7 runs on 2 slots about 3 h (KHr 9.5 + 40 min labels, TGV
11 + 10, KHk 14 + 45; S-stop A3 walls 357-557 s x 1.5 for sharing).  x 1.5.
