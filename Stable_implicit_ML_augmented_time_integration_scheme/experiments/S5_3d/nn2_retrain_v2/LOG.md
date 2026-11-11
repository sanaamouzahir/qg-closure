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
- code/test_n2v2.py: 47/47 OK at D1 (54/54 after D2) (stand-in scheme driving the REAL recorder / targets / writer / loader / memmaps / EV:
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

### Wall / disk estimate, open points: SUPERSEDED by D2 below.

## D2. 9 Nov: fresh-review fixes (spec v0.3 changelog R1-R7 + minors; nothing deployed or submitted, ORCD down)
- R1 (BLOCKER, yield): new task floorprobe per case (seed -> floorprobe:<case> -> gen_out:<case>): one rung (KH N 100,
  TGV N 80; own folder gen/probe), ~20 accepted pieces continued 120 passes, floor = median plateau ->
  json/.../n2v2_floor/<case>.json; every data process reads it (n2v2.apply_floor): tol 1 x, accept 3 x, drop 10 x floor;
  no json -> default 3e-11, recorded + WARN. Failed targets are not written and are refilled from their stratum;
  yield < 0.8 per run = WARN (record only). Continuation cap 200.
- R2: A1's gate replaced by the record-only sanity ratio |u* - u_acc| / F(q)|d|_last (<= 10 = ok). Checked: rhem3 has no
  post-step positivity fix (grep: none; smooth positivity is inside f), and the piece's u_acc is the iterate handed to
  sub_end by _onestep_1d_solve itself.
- R3: stall = no new minimum in 25 passes OR median of the last 5 ratios >= 0.999 (test: q 0.97 runs to the cap, not
  stalled; a noise plateau and q 0.9995 are stalled).
- R4: band reservoirs ceil(0.5 PER_WINDOW); cross-window piece redistribution; attempts <= floor(10 % drawn); shares in
  every run's meta (share_piece_usable, windows[-1].share_att_drawn).
- R5: cache key = solve sha + thresholds + code sha (n2v2_data.py, n2v2_names.py); failures not cached; cache deleted
  after the run's records.
- R6: compressed records; u* - u_k and Lpt - u_k float32; memmaps X19 + C (X23 wrapper; train.fit unchanged, its
  digest replaced in-process by digest_v2 for that call only, equal to train._digest on plain arrays: test); disk check
  before every data task (hard stop only if free < estimate; lfs quota recorded).
- minors: test_both headline / test_rung secondary with the time caveat (report); no pooled EV rows; evalnets failures
  loud ("== EVALNETS FAILURE", report section), rc unchanged; root_exact sys.path once; probe comment 8 x 220.
- Net B: /orcd/pool/005/sanaamz/S5_3d/n2rt/models/n2rt_A_newdata (the dir the earlier runs' scripts name for 14ac168d:
  beat_ark3_night/bn.slurm, faster_scheme/fs.slurm); net A /orcd/pool/005/sanaamz/S5_3d/g7port/v4/models/
  n2_v3_3d_picard_loop1_noslab; v1 out / in: /orcd/pool/005/sanaamz/S5_3d/nn2_smoothflux_retrain/run_n2sf/models/
  {n2sf_out_picard, n2sf_in_picard_loop1} = n2sf_body.sh's default -- NOT verified on ORCD (socket down); every sha is
  checked against its expected prefix by evalnets (a mismatch is a loud failure).
- Tests: test_n2v2.py 54/54, v1 test_n2sf.py 69/69, pyflakes clean.

### Wall estimate (honest; v1 measured 4.5 h per 60 epochs on 1899 records with dil2t, job 27409097)
Training scales as MAC x epochs x records: x 4.8 (dil2t_w8) x 2 (120 epochs) x 1760 / 1899.
- floorprobe ~0.3-0.5 h per case (one march + 20 x 120 map passes), in parallel.
- gen_out ~8-10 h (march ~700 s/run + ~200-250 continuations, exact NK diagnostic, d_tight; 2 cases in parallel).
- train_out 4.5 h x 4.8 x 2 x 0.93 = ~40 h (less if early stopping (patience 40) fires).
- gen_in ~5-7 h.
- train_in (warm, 60 epochs, fit 1760 + ~900 loop records): 4.5 x 4.8 x 1 x 1.40 = ~30 h; + ~60 h if the fresh-init
  fallback fires.
- evalnets ~1 h, report minutes.
Critical path ~85 h (~145 h with the fallback): 2-4 segments of the 2-day limit. Preemption / requeue: train.fit writes
its full state every epoch (params, Adam, lr, best, patience, rng) and resumes bit-exactly (old test (c); dry run C
repeats it); memmaps are reused (their json); data tasks resume per rung (markers) and per solve (target cache);
ltj_sched rc markers skip finished tasks. Options to shorten (need Sanaa): fewer epochs, width 4, a faster input
pipeline (v1's per-epoch time was host-bound, so the 4.8x MAC factor may overstate it).

### Disk estimate (pool)
- records <= ~45 MB each (compressed; float32): out of loop 4950 -> ~220 GB, in loop 2520 -> ~115 GB;
- memmaps (24 channels per record incl. Y; constants as scalars): out ~65 GB, in ~95 GB;
- transient: spool <= ~40 GB per running run (2 at once), the target cache per run (deleted when its records are written).
Peak ~0.55-0.6 TB. Switches to shrink: EXACT_DIAG (the y_exact column), RECORD_STATES.

### Open points for Sanaa / the lead
1. Ratify the spec (v0.3; kmax 6 -> 60 overrides her 8 Nov ruling).
2. The floor factors (tol 1x, accept 3x, drop 10x) and MIN_YIELD 0.8: declared defaults.
3. The wall time (~85 h critical path): accept, or shorten (epochs / width).
4. On ORCD: the floor probe (in the job and in the dry run), the dry run itself, the v1 / A / B model dirs.
5. The a-posteriori arms with the v2 nets: a follow-up job (not built here).
6. Production preset: N2V2_PRESET (g10s with its pass-1 stop defect, or g10).

## D3. 9 Nov: deployed 356b3fd2; CPU dry run submitted (lead's slot); disk is a DECISION FOR SANAA
- Deploy: /home/sanaamz/s5_trees/356b3fd2/ (DEPLOY OK 495 files). The four comparison nets exist with the expected
  weights sha prefixes (net B 14ac168d = n2rt/models/n2rt_A_newdata; net A 66884ca4; v1 out 8395a6bb; v1 in 5426eafa).
- Dry run: job 28498041 (n2v2_dry.slurm on tree 356b3fd2).
- Disk: the pool (/orcd/pool/005/sanaamz, 1.0 T) had 259 GB free on 9 Nov; the job needs ~575 GB (code:
  n2v2.job_disk_need_mb: records out 223 / in 113, memmaps 63 / 96, spool 80 GB). The builder does NOT change the plan.
  New (after 356b3fd2): `n2v2.py diskcheck` runs in the job body BEFORE the scheduler (nothing launched, exit 4) and refuses
  when free + what the run folder already holds < the whole job's estimate; the per-task check stays as a second guard.
  DECISION FOR SANAA (one or a mix):
  (a) free ~320+ GB on the pool (or point N2V2_POOL_BASE at another filesystem with room);
  (b) smaller per-window quotas (PER_WINDOW out 55 / in 28 -> e.g. 30 / 15: ~310 GB; the fit set falls to ~960 records,
      3.3x v1 instead of 6x);
  (c) EXACT_DIAG < 1 (the v1-target diagnostic column y_exact on a fraction of the solves: saves ~5 MB per record
      without it and its exact NK solve);
  (d) RECORD_STATES off (no u* - u_k / Lpt - u_k per record: saves ~10 MB per record; loses A1's stored states).

## D4. 9 Nov: CPU dry run 28498041 (tree 356b3fd2, mit_normal, ~10 min): 17 of 20 OK, 3 failures, all fixed after it
- OK: v1's test_n2sf (old entry points); body to the preflight (0.92 rc 0, 0.95 rc 4); dryprep; seed; data generation
  out (TGV16 N 6 and N 5: 7 + 10 usable records, quota met, 0 failed, piece share 1.0); the kill after one target
  (rc 137) and its resume (rc 0, 1 cache hit); training out killed mid-memmap (137), killed after epoch 0 (137),
  resumed (0) == the clean twin (weights sha ef6f08b5091b both: resume bit-identical); data in (net in the loop);
  training in; evalnets (3 nets incl. net A, 34 records, 288 rows); KHr_64 data generation to the GPU context (77).
- C5 probe on the real 16^3 piece map: jax.jvp AND jax.vjp both fail (ConcretizationTypeError: the map is not
  traceable); one map 0.032 s, one central-difference tangent 0.161 s (5.0x a map); forward mode at the production pass
  wall: ~7500 s per record per epoch, ~150 days per epoch at 1760 records (the spec's 31 days assumed tangent = map).
- FAIL 1, test_n2v2 (2 checks): the git-based old-entry-point / byte-identity checks cannot run in a deployed tree (no
  git). Fixed: skipped with a SKIP line outside a git repository (laptop: they run, 55/55 OK).
- FAIL 2, floorprobe rc 1: floor_probe wrote its json into a folder that did not exist (data._wjson does not create it).
  Fixed (makedirs); the laptop test now writes into a missing folder. The probe itself ran (one march + continuations);
  the data tasks then used the default floor 3e-11, recorded as 'default'. The measured toy floor is still to come.
- FAIL 3, report rc 1: the per-run 'windows' table ends with a totals row; the report summed a key that row lacks.
  Fixed; a laptop test now runs report() on a real write_run summary + a floor json.
- The disk preflight (c85b0e12) was not in 356b3fd2; the dry run's B section skips it (N2V2_NO_DISKCHECK) from now on.

## D5. 9 Nov: v2.1 = Sanaa's approved TRAINING list (spec NN2_RETRAIN_V2p1_spec.md v0.4); build + laptop tests only
Nothing submitted, no deploy, no dry run (Sanaa decides after the data part). Data-generation sampling unchanged.
Per item (done / already present / changed how):
1. Target normalisation, q-free: DONE. y = (u* - u_k - d_k) / (sigma_f max|d_k|_f); sigma_f = rms of the q-free target
   over the fit records only (n2v2_train.sigma_of), in the manifest as target_norm. Records store the q-free columns +
   sd. Run time: an INSERTED branch in rhem3._nn2_corr (manifest with target_norm only) with features.target_scale;
   nets A/B/v1 unchanged (tested bit for bit). In-loop warm + fresh fallback keep the parent's sigma (one unit for
   select_after_fallback).
2. Weight from the clean q: DONE. Recorder: L-refresh index per pass (pieces: Lfresh count; attempts: per attempt),
   q_clean = the gate secant only on same-L pass pairs, else missing with a status; w = min(1, max(q_clean, 1e-2)).
3. Input q = clean q: DONE (raw4_clean = log10 max(q_in_clean, 1e-3); q_in_clean = rhem3.g7_q_in on the clean secant).
4. Gate on the clean q: DONE in training selection (n2v2_data.train_filter); the draw still gates on today's q_in.
5. Floor drop |d_k|/nu <= 3 x 3e-10: DONE in training selection (FLOOR_DROP_FACTOR 3 declared).
6. dil2t_w8: ALREADY PRESENT, verified: 2613 parameters, 2592 multiply-adds per cell (+21 bias adds).
7. Scalar constants: ALREADY PRESENT (x19 + raw4 in records, X19 + C memmaps, X23); now also raw4_clean; tested byte
   identical to the 23-field build.
8. Splits: ALREADY PRESENT, verified on written records (disjoint files, rungs, thirds; headline test_both).
9. Early stopping on select only: PRESENT; CHANGED: evalnets scores test splits only; the report and the train line no
   longer print the select score.
10. One score: CHANGED: ev_tables takes net_specs (own consts, own q input, own output scale), maps every net to the
   q-free unit, one population (the v2.1 filter) for all nets, groups + per clean-q band, EV0 and EVm.
11. Loss share per (kind, clean-q band): DONE (manifest loss_share, training log, report section 2).
Record format n2v2-record-4. Consequence today: no full-step record and no piece pass-1 record has a clean q (L
re-formed every full-step pass; piece L refreshed after pass 0), so they are excluded until the new L-refresh rule.
Fresh review (separate agent, diff + list only): 1 BLOCKER, 1 MAJOR, 5 MINOR. Fixed: BLOCKER (no full-step record
has a clean q; invisible) -> n = 0 rows per kind x q band in every score table, per-kind fit / select counts in the
manifest, loud record-only WARN when a kind has no fit record; the coverage itself needs the new L-refresh rule (Sanaa).
MAJOR (run time fed / gated the cross-L q) -> rhem3: a v2.1 net is not applied on pass 0 or a pass right after an L
refresh (pieces and full steps), so it acts only where it was trained; older nets unchanged (tested). MINOR 2-4 fixed
(selection score labelled, no fallback to a wrong or capped secant, exclusion tally per reason x kind x k band);
MINOR 1 recorded (counts per k band / L index), MINOR 5 (features built twice per record) left: correct, cost only.
Tests: test_n2v2 79/79 (55 -> 79; old byte-identity check split into train.py/data.py byte-identical + features.py
behaviour bit-identical to the base branch + rhem3 pure insertion), v1 test_n2sf 69/69, integrators test_rhem3_hooks pass.
Shared files: features.py (+20/-1: signature gains target_norm=None), rhem3.py (+29/-0). train.py, data.py unchanged.
Earlier q-priority sampling (for Sanaa's data decision, NOT changed): ml3d/g7/data.py 'qquota' draw (commit 30be0cb1,
29 Oct; constants L96-112, q_band L344, pick_qquota L385, draw_thirds_qquota L415, draw_run L315).

## D5. 9 Nov night: cross-L fix (Sanaa, approved 9 Nov; must-fix before any training on g10p data)
- Defect: the v2.1 rule called every pass whose L was re-formed at its own iterate "cross-L". Under g10p L is re-formed
  at the iterate EVERY pass, so all passes from pass 2 are passes of ONE map Psi(u) = Phi(u; L(u)) and their successive
  rates are clean; the old rule would have switched a v2.1 net off on every g10p pass and dropped every g10p record.
- Fix: one rule, rhem3.v21_cross_l(k, fresh, fresh_prev), used by run time (pieces _onestep_1d_solve, full steps
  _passes_g7) and by the trainer (n2v2_data.clean_q; both recorder paths pass the previous pass's Lfresh). Clean when the
  L is unchanged (same L, as before) OR when L was re-formed at the iterate on passes k-1 AND k with k >= 2 (status
  'same map Psi'). Cross-L only on a true frozen -> re-formed switch; pass 0 and pass 1 stay excluded.
- Unchanged: older nets; every pattern of the earlier tests (refresh after passes 0, 3, 6; Lfresh 1,1,0,0,1,0).
- Not in scope: stop_v3 (g10p) is plain-only on branch g10p-test (asserts no pass net); a v2.1 net inside g10p still
  needs that loop wired to the net with this rule (merge of the two rhem3 lines), and n2v2_names.PRESETS_ALLOWED has no
  g10p entry (the v3 data come from nn2_data_v3, not from this branch's generator).
- Tests: test_n2v2 83/83 (79 -> 83: truth table, pieces with L re-formed every pass, full-step mixed pattern, run-time
  loops use the rule); integrators test_rhem3_hooks ALL PASS. Manifest updated.

## D6. 10 Nov: Sanaa's rulings 1-2 (data location is a job input; g10p label from the data)
- Ruling 1: `records_root()` = N2V2_RECORDS, REQUIRED (Refused when unset or not a directory); the POOL/records_v2 default
  is gone, no fallback.  The job body refuses (exit 2, before anything is written) when N2V2_RECORDS, N2V2_OUT, N2V2_POOL
  or N2V2_COMPARE_NETS is unset, the records path does not exist, a comparison-net dir is missing, or an output lies
  inside the records input.  Removed defaults: OUT (~/.../run_n2v2), POOL (/orcd/pool/.../nn2_retrain_v2/<run>), the
  v1 price root (not used by this job: unset), the run_ltj2 sources (plan full only: N2V2_SRC_OUT / N2V2_SRC_WORK
  required there), the four comparison nets (now an explicit input, 'none' allowed), the slurm header's -o path.
  last field / monitor / dumps derive from N2V2_POOL.
- Plans (N2V2_PLAN): outofloop (default) = train_out -> evalnets -> report on the input records (no seed / gen /
  in-loop round); full = the legacy generating pipeline (records written into N2V2_RECORDS).  Disk preflight is
  plan-aware (outofloop: the fit + select memmaps only).
- New job step 1b `n2v2.py inputs`: RUN_MANIFEST.json in N2V2_OUT with the resolved paths (records, out, pool, models,
  comparison nets), tree / DEPLOY_COMMIT, job segments, plan, the data's preset label and the DATA MANIFEST SHA (sha256 of
  the sorted [folder, sha256(meta.json), [record name, size, sha256(_scalars)]] list).  A resumed run re-checks: another
  records root or changed data -> refused (use a new N2V2_OUT).  train / evalnets re-check the inputs; the model
  manifest and the train json carry inputs {records root, preset, data manifest sha}; the report has a section 0.
- Ruling 2: PRESETS_ALLOWED += g10p.  The label is READ FROM THE DATA (n2v2_data.data_inputs: every meta.json + the
  first record's scalars per folder); refused when unlabelled, mixed labels, a label outside PRESETS_ALLOWED, a record's
  scalars disagreeing with its meta, another format, a missing record, or N2V2_PRESET set and different.  The body
  exports N2V2_PRESET = the data's label to every task.  The generator (gen / floorprobe) keeps g10s / g10 only
  (GEN_PRESETS) and refuses g10p (g10p records come from nn2_data_v3).
- Tests: test_n2v2 101/101 (83 -> 101; body refusals POSIX-only, run on ORCD), v1 test_n2sf 69/69, nn2_data_v3
  test_n2d3 74/74 with this trainer extract (N2D3_TRAINER_CODE).  n2v2_dry.slurm updated to the required inputs (plan
  full); new CPU dry run n2v2_inputs_dry.slurm (refusals + the nn2_data_v3 dry-run records).

## D7. 10 Nov: Sanaa ruling 3: the two rhem3 lines merged; a v2.1 net can run inside g10p's pass loop
- integrators/scheme/rhem3.py = this branch (v2.1: target_norm branch, v21_cross_l) + g10p-test-20261109 bb022135
  (stop_v3 / preset g10p), 3-way merge on base 4db4917c with no conflict (git merge-file; file-level, path-limited).
  The data branch's pass_hook (nn2-data-v3 86eeec09, +24 lines on 36b1cc93) is NOT in this merge.
- New (stop_v3 only): pass_net may be an NN2 v2.1 net (any other net refused at construction / first use).
  Full steps (_passes_v3): the net acts on a CLEAN pass (v21_cross_l false: k >= 2, L re-formed at the iterate on both
  passes) with min(1, q_gate) > pass_gate; q_gate = the g7 gate secant (plain previous pass: |d_k| / |D_(k-1)|; net
  previous pass: |d_k - d_(k-1) + D_(k-1)| / |D_(k-1)|); the net is fed q_in = g7_q_in (the trainer's q).
  D_k = d_k + c_k; the plain floor |D_k| <= 3e-10 nu, the reject q > 1 from pass 2 and the full-step relative stop all
  read |D_k| and q = |D_k| / |D_(k-1)| (as g7 tests the applied update).  Non-finite |D_k| -> reject (as g7).
  Pieces (_piece_v3): the same rule with substep_net 'on' only (as the old piece loop); non-finite |D_k| -> c_k = 0 for
  that pass (as _subnet_pass).  The start ramp is unchanged (no net).
- Without a net nothing changes: L re-formed at the iterate once per pass; plain floor; reject at q > 1 from pass 2; no
  skip; pieces floor-only; full-step relative stop with the same-dt e_ref, unscaled.
- Test test_rhem3_g10p_merge.py (production modules: this rhem3 vs bb022135's rhem3 by git show, march3 on the
  beat_ark3_night toy): no net, g10p / g10 / g10s x dt 0.25 / 0.9 x injected rejections: byte-identical (final state,
  counters, ledger, e_log, v3 counters, every full-step attempt's (k, |d|, |D|, test), every piece's |D| sequence, every
  accepted state, floor knobs); with a stubbed v2.1 net (_nn2_corr on the instance only): never on pass 0 / 1, D = d + c,
  q_in = gate secant, zero net = the plain run, legacy net refused, pieces only with substep_net on.  20/20.
  test_n2v2 101/101 (the integrators diff check now allows exactly bb022135's own 2 replaced lines), v1 test_n2sf 69/69,
  integrators test_rhem3_hooks ALL PASS, test_rhem3_nk PASS.  test_rhem3_id1d fails with the SAME assertion on
  bb022135 and 7158c4c1 (pre-existing, not this change).

## D8. 10 Nov: two trainer speed fixes, A + B BUNDLED by Sanaa's order (branch nn2-train-speed-20261110 off f8dbba3c)
Why: a read-only profile of job 28653738 (tree f8dbba3c): 4.2 min per epoch, about 5.9 s per step (32 records x 64^3,
dil2t_w8, 2,613 parameters); the GPU reads 100 % busy but draws 98 W of 350 W.  Main cause: XLA_FLAGS
--xla_gpu_deterministic_ops=true (code/n2v2_body.sh) forces slow deterministic algorithms for the weight-gradient
backward pass of the dilated 3-D convolutions.  Host side, about 12 %: the per-step gather and 23-channel build (X23),
the host-to-device copy, and the per-step float(loss) sync.
BUNDLE DECLARED: lab doctrine is one change at a time; Sanaa ordered A and B together.  Separation: B alone is proven
bit-identical under determinism (test below), so any loss difference of a run with A + B is A's.  B alone can be timed
on a GPU with N2V2_DETERMINISTIC=1; A + B with the default 0.
- Fix A (GPU determinism off for TRAINING only).  New job input N2V2_DETERMINISTIC=0|1, default 0 (n2v2_body.sh; any
  other value refused, exit 2).  The body still exports the flag for the whole job; n2v2.py drops it from XLA_FLAGS in
  the train task only (train_xla_flags: at main() before ltj wiring and again at the start of train(), refused if a jax
  backend already exists).  Every other task (evalnets, report; in plan full gen / floorprobe) keeps the flag; data
  generation, scheme runs and movies are other jobs and are untouched.  Recorded: RUN_MANIFEST.json
  training_gpu_determinism; the model manifest gpu_determinism (N2V2_DETERMINISTIC, XLA_FLAGS, deterministic_ops) and
  fit_path.
  CONSEQUENCES (0, the default): results are no longer bit-for-bit reproducible; a resumed fit (fit_state.pkl after a
  requeue) no longer exactly equals an uninterrupted one; final losses should agree within noise.  The resume path is
  unchanged (same state file, same cfg).  The bitwise resume checks: n2v2_dry.slurm's "train resume == uninterrupted"
  runs on CPU (deterministic), so it stays bitwise; test_n2v2_fit_overlap.py's resume check is bitwise when the run is
  deterministic and LOOSENED to rtol 5e-2 on the losses ONLY when determinism is off.  ml3d/g7's own resume tests
  (train.fit, other trainers) are not affected (train.py unchanged).
- Fix B (host overlap; results bit-identical).  n2v2_train.fit_overlap = train.fit's loop (same arguments, returns,
  resume file and cfg) with: the 19 field channels sent to the device and the 4 constants broadcast there (an exact copy
  in its own jitted function); a background thread gathering and device_put-ting the next batches (depth 2; validation
  chunks depth 1); the per-step loss kept on the device and pulled once per epoch, summed in python float64 in
  train.fit's order (host at most 2 steps ahead: a lagged block_until_ready, memory only).  Same rng / batch order,
  same jitted value_and_grad and Adam step, same validation functional.  New log line per epoch: epoch_time (wall
  seconds, train / val split) with the losses.  N2V2_FIT_PATH=original keeps the old train.fit path (reference).
  ml3d/g7/train.py is NOT changed.
- Tests.  Laptop: test_n2v2 101/101; test_rhem3_g10p_merge 20/20.  New test_n2v2_fit_overlap.py (needs jax; run on
  ORCD by n2v2_speed_test.slurm, CPU): the toy records written by test_n2v2.py through the real data path
  (N2V2_KEEP_RECORDS_TO), read by the trainer's loader (select / consts_of / sigma_of / build_memmap); each fit in its own
  subprocess: (1) original train.fit vs fit_overlap, batch 3 (5 steps per epoch, ragged last), 4 epochs: history, best
  and every weight byte-identical; (2) train_stage with N2V2_FIT_PATH original vs overlap: weights sha and history equal;
  (3) stop after epoch 1 + resume == uninterrupted; (4) the flag handling of fix A.

## D9. 11 Nov: in-loop round PREPARED (not submitted); branch nn2-inloop-round-20261111, commit 47460e5e, tree s5_trees/47460e5e
- One code line: e1823c11 (speed fixes) + merge 3ddc1b07 (g10p in-loop scheme + v2.1 net pass hook; only conflict the
  N2V2 manifest, restamped) + merge 09158701 (n2d3: no-polish labels, dynamic scheduler, P = min(memory P, 4); conflicts
  n2d3.py argparse choices and the n2d3 LOG, both sides kept). No net: g10p byte-identical (test_rhem3_g10p_merge 47/47,
  test_n2d3_inloop no-net vs 09158701 arrays byte-equal).
- Vehicle: a NEW plan 'inloop', not 'full' ('full' regenerates the out-of-loop data and retrains out of loop on v1's
  g10s / halves generator; the g10p records come from nn2_data_v3). Plan inloop = train_in -> evalnets -> report.
- Job inputs (nothing hard-coded): N2V2_PARENT_NET + N2V2_PARENT_SHA256 (refused unless complete True and weights sha ==
  manifest == pin; v2.1; labelled), N2V2_RECORDS_OUT (the parent's out-of-loop records; refused unless their data sha ==
  the parent's inputs.data_manifest_sha256) + N2V2_RECORDS_LOOP (refused unless every folder was made with the pinned
  parent and one stop-reads value). `n2v2.py combine` hard-links both into N2V2_OUT/records_combined (= N2V2_RECORDS).
- Spec citation (out-of-loop records included): NN2_RETRAIN_V2 C5 / A7, fit = train + train_loop, select = select +
  select_loop, warm from the out-of-loop net, lr / 3, epochs / 2, fresh-init fallback (n2v2_train.train_in unchanged).
- WHAT THE ROUND CHANGES vs out of loop (lab doctrine, one change): the training data gain the in-loop records (same
  generator, plan, cases, steps, split rule; the parent in the loop); init = warm from the parent. Nothing else.
- Stop reads with the net on: D = d + c, **Sanaa's ruling of 11 Nov, SETTLED** (no longer an open question). Job input
  N2D3_V3_NET_STOP_READS, default D; recorded in every in-loop record and folder meta; combine refuses mixed values.
- Evaluation: evalnets compares v2_out (the parent, sha pinned) with v2_in on test_both / test_rung / test_both_loop /
  test_rung_loop, per case x rung x third x kind (x q band); never pooled.
- Jobs: n2v2_inloop.slurm (mit_normal_gpu, 3 h, requeue, USR1 900, exclude node3006,node4207,node4203); CPU smoke
  n2v2_inloop_dry.slurm (toy parent -> toy in-loop records -> body to preflight + refusals -> train_in -> evalnets ->
  report). Plan + submit lines + wall estimates: INLOOP_PLAN_20261111.md.
- Laptop tests: test_n2v2_inloop 30/30 (new), test_n2v2 101/101, test_rhem3_g10p_merge 47/47, test_n2d3 82/82 (85/85
  with the trainer loader), test_n2d3_inloop 41/41. slurm_rc_lint 0 findings. Deploy: overlay of s5_trees/e1823c11 + 44
  files (sha256 OK), full manifest 529 files OK, N2V2 code manifest OK on ORCD.
- Declared, not changed: in-loop records' q_clean = the rate the stop read (D-rate); out-of-loop q_clean = plain rate.

## D10. 11 Nov: select on the gate rate q_Phi (Sanaa's ruling, SETTLED); commit 1a020498, tree s5_trees/1a020498
- Ruling: in the in-loop data the useful-pass window 0.4 <= q <= 1, k >= 2, is evaluated on q_Phi = q_gate (rhem3's uncapped
  gate secant), not on the D-rate the stop reads; both record sets share one population definition (net off: q_Phi = the
  plain rate). Supersedes D9's declaration "in-loop q_clean = the D-rate".
- Generator (n2d3_core.py:319-327 Collector selects on q_gate when a net is in the loop; :343 rr q_sel; :599 records
  q_clean = q_phi = q_gate, q_stop = q_D, select_rate 'q_phi'; :948 meta useful.select_rate; n2d3_names.py:18-24).
  Unchanged: recording stop at first q > 1 (stop rate), floor 9e-10, budget 10 even, split by step, Newton labels.
- Trainer: n2v2_data.py:105-128 is_loop / q_select (in-loop -> q_gate, out -> q_clean) used by train_filter;
  n2v2_train.py:108 weight_of, :275 group_keys q band, :404 loss-share q band, :783 manifest select_rate; n2v2.py:189,
  :324 INLOOP_CHANGES / COMBINE.json select_rate. The net's input (raw4_clean) is NOT changed.
- Reported, not changed: in-loop raw4 / raw4_clean (the q input channel) and the scalars rate / q_in / q_in_clean are
  built at q_D; the net at run time is fed g7_q_in(q_gate) (recorded as q_in_net). Needs a ruling.
- Tests (laptop, one file at a time): test_n2d3_inloop 45/45 (new: no net byte-identical to 47460e5e, arrays + scalars;
  Collector q_D 0.3 / q_Phi 0.6 selected, q_D 0.6 / q_Phi 0.3 and q_D 0.7 / q_Phi 1.2 not; toy-net run_step 88 passes,
  every flag = window on q_gate, 1 pass with q_D out / q_Phi in selected, 0 reverse), test_n2v2_inloop 33/33,
  test_n2v2 101/101, test_rhem3_g10p_merge 47/47, test_n2d3 85/85 (with the trainer loader).
- Deploy: s5_trees/1a020498 = overlay of s5_trees/47460e5e + 10 files (sha256 OK), rest 520 OK, full manifest 530 OK.
  Submit lines in INLOOP_PLAN_20261111.md now name tree 1a020498. Nothing submitted; jobs 28662367 / 28664342 untouched.
