# nn2_retrain_v2: decision log

Spec: experiments/S5_3d/spec/NN2_RETRAIN_V2_spec.md (v0.2 DRAFT, 9 Nov; not ratified). Branch nn2-retrain-v2-20261109 off
nn2-smoothflux-retrain-20261108 @ 7158c4c1 (v1; deployed 1baf2d98). Built by the 9 Nov audit's code builder (brief:
BUILD ONLY, never submit training).

## D1. 9 Nov: build (v0.1 design + the lead's amendments A1-A7)

### What the job does (ONE GPU job, n2v2.slurm -> code/n2v2_body.sh -> lean_two_jobs/code/ltj_sched.py)
Task graph (code/n2v2.py config): seed -> gen_out:KHr_64, gen_out:TGVL_64 (gate) -> train_out -> gen_in:KHr_64,
gen_in:TGVL_64 -> train_in -> evalnets (after train_out, ~train_in) -> report (~evalnets).
- seed = v1's n2sf.seed (reference records of run_ltj2, read only; v1's comparison copies come along).
- gen = v1's run path (ltj -> sfc -> foc -> hfa arms <preset>_plain / <preset>_net -> rhem3, smooth flux + positivity,
  verified install) with the v2 recorder (code/n2v2_data.V2Recorder) in the scheme and n2v2_data.write_run after each
  finished run: the draw, the targets, the record files (POOL/records_v2/<phase>/<split>/<case>/N####/r_<j>.npz + meta).
- train out = n2v2_train.train_out (fit train, early stopping on select); train in = n2v2_train.train_in ("data with
  the parent net in the loop, supervised"; warm from out; fresh fallback + v1's selection rule). Both use
  ml3d/g7/train.fit unchanged on float32 memmaps (POOL/models/_memmap/<name>/).
- evalnets = n2v2_train.ev_tables: v2 out / in, v1 out / in, net A, net B on every split and target column
  (json + csv under OUT/json/.../n2v2_eval/).
- report = OUT/md/N2V2_REPORT.md.
Not in the job: the arm ladders / equal-error searches with the v2 nets (follow-up, n2sf.py arms / cmp).

### Changes from v1 (each with its reason: spec; kept unless marked)
- C1 / A4: per-window reservoirs, pieces by (window, k band), passes k 1..60, gate q > 0.2, attempt share measured and
  capped at 10 %. AGAINST Sanaa's 8 Nov "keep kmax 6" (v1 D6): declared, needs her yes.
- C2 / A1 / A3: piece target = the piece's own map continued from u_acc (L at its last refresh point, FD J.f, tight
  solves) to 1e-13, stall acceptance <= 1e-11 (PROVISIONAL); full-step target = the step map's own fixed point (FD J.f,
  tight solves); d_tight recomputed after the run; trained column y_fd_tight; v1's target kept as y_exact with its distance;
  u* and the L point stored per record; the acceptance gate |u* - u_acc| <= 0.1 |u* - u_k - d_k|; the drop rule
  (K 10 x floor 3e-11, PROVISIONAL).
- C3: arch dil2t_w8 (2613 parameters, 2592 MAC / cell); one additive entry in ml3d/g7/models.ARCHS.
- C4: 330 / 168 records per run (out / in); fit split ~1760 (6.0x v1).
- C5 / A7: unrolled variant NOT built (reverse mode not traceable; forward mode ~31 days per epoch); the supervised
  round renamed. The dry run measures it (unroll probe).
- C6 / A5: train / select / test_rung / test_both; held-out rungs KH 80, 50, 33, 20, TGV 65, 40, 25.
- C7: ev_tables (EV0, EVm; both weightings) on the same records for every net.
- A6: N2V2_PRESET (g10s default, g10 allowed).

### Tests (laptop, numpy)
- code/test_n2v2.py: 47/47 OK (stand-in scheme driving the REAL recorder / targets / writer / loader / memmaps / EV:
  piece target = the fixed point the piece's passes converge to (5.7e-12), v1's L-at-root root is another point
  (1.3e-7), exact vs FD root differ by the FD error; d_tight with the right / wrong L point; a stalled full-step NK gives no
  target; allocate; gate counts, measured share, quotas, k bands, one window per macro step, L indices, drop rule; splits
  disjoint and alternate; the acceptance gate (3 of 24 stand-in records fail: the passes just before a piece's stop);
  features bit-identical to features.pass_channels; EV0 / EVm vs direct formulas and vs v1's 1 - val / zero; target
  cache restart (byte-identical); memmap kill + rebuild (subprocess, rc 137); dil2t_w8 counts; models.py old archs and
  dil2t init bit-identical to the base branch; integrators/ and ml3d/g7 train / data / features byte-identical; task
  graph; preset switch).
- v1 code/test_n2sf.py: 69/69 OK on this branch (old entry points).
- FINDING (stand-in): the A1 tolerance 1e-13 is below the FD J.f noise even there: the continuation stalls at 1.7e-12 and
  is taken by the stall rule. On the real map expect most pieces to end 'stalled_accepted' or with no target; the share
  is in every run's meta (stats.stalled_accepted, no_fd_root).

### Dry run (CPU, ORCD): n2v2_dry.slurm -- STAGED, NOT SUBMITTED (waits for the lead's slot; the ORCD socket was down
at build time, exit 99). Sections A (unit tests), B (body to the preflight, budget 0.92 rc 0 / 0.95 rc 4), C (every task
type on the TGV16 toy incl. the C5 probe and three restart paths: gen killed after one target and resumed with cache
hits; train killed mid-memmap, killed after epoch 0, resumed, equal to a clean twin), D (KHr_64 gen to the E31 context).
Submit (once the slot is free):
    mkdir -p /orcd/pool/005/sanaamz/S5_3d/nn2_retrain_v2/dry
    sbatch --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme \
      /home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_retrain_v2/n2v2_dry.slurm

### The GPU job (Sanaa submits after ratifying the spec; NOT submitted)
    mkdir -p ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_retrain_v2/run_n2v2/log
    sbatch --export=ALL,S5_CODE_ROOT=/home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme,N2V2_PRESET=g10s \
      /home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/nn2_retrain_v2/n2v2.slurm
(-p mit_preemptable, 1 L40S, -c 16, --mem 160G, 2 days, requeue; --exclude=node3006,node4207.)

### Wall / disk estimate (L40S, shared card)
- gen per run: march ~700-740 s (v1) + targets: one continuation per drawn piece (<= 500 passes, typically tens) +
  v1's exact NK for the diagnostic column (~10-20 s) + d_tight per record: ~1-1.5 h per run with ~150-250 solves;
  gen_out ~6-9 h (2 cases in parallel, rungs sequential), gen_in ~4-6 h.
- train out ~1-2 h (memmap read ~80 GB per epoch-equivalent for fit + select), train in ~1-2 h (+ fresh fallback).
- evalnets ~0.5-1 h (each record read once, 6 nets). Critical path ~14-20 h.
- Disk (pool): records ~46 MB each: ~230 GB out of loop + ~115 GB in loop; memmaps ~2 x the fit + select sets
  (~100-150 GB); spool per running run ~20-40 GB transient. EXACT_DIAG / RECORD_STATES are the switches to shrink it.

### Open points for Sanaa / the lead
1. Ratify the spec (all of C1-C7, A1-A7); kmax 6 -> 60 overrides her 8 Nov ruling.
2. PROVISIONAL numbers: NOISE_FLOOR 3e-11, DROP_K 10, STALL_ACCEPT 1e-11 (the lead's measured gap).
3. The A1 acceptance gate as literally specified removes the last passes before each piece's stop; confirm or replace.
4. Net B's model dir on ORCD (N2V2_NETB_DIR; the default in n2v2_body.sh is a guess, evalnets records a missing net).
5. The a-posteriori arms with the v2 nets: a follow-up job (not built here).
6. Production preset (g10s with its pass-1 stop defect, or g10): N2V2_PRESET.
