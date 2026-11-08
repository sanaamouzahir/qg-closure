# nn2_smoothflux_retrain: decision log

Spec: experiments/S5_3d/spec/NN2_SMOOTHFLUX_RETRAIN_spec.md (v1, 8 Nov; copied onto this branch). Sanaa 8 Nov: "the 3D
lane prepares the retraining code (out and in loop) in one job". Part 1 (comparison) is in part1/ (not this build).

## D1. 8 Nov: build (Opus code agent; branch nn2-smoothflux-retrain-20261108 off lean-two-jobs-20261106 @ 728a2231)

### What the job does (ONE GPU job, n2sf.slurm -> code/n2sf_body.sh -> lean_two_jobs/code/ltj_sched.py)
Task graph (code/n2sf.py config):
- `seed` (no jax): byte copies from run_ltj2 (READ ONLY) into run_n2sf: the two smooth-flux reference records (also
  into gen/out and gen/in), the plain / netA / netB rows and ladders, the comparator run caches (cmp/, ark3/, stability)
  and the old arms' exact searches. bn._copy: never overwritten; manifest json/.../seed/SEED.json.
- `gen_out:KHr_64`, `gen_out:TGVL_64` (gate): the lean arm g10_plain (no net anywhere) through ltj.py's arms command
  (sfc -> foc -> hfa -> s5_run -> nnj -> rhem3 preset g10, halves, substep_net off), the run_ltj2 ladders (KH N 100..20,
  TGV N 80..20 over 2000 h_RK3 = dt 20..100 h_RK3), with the data recorder in the scheme. Rows to run_n2sf/gen/out.
- `train_out`: `ml3d.g7.train N2 n2sf_out_picard ... --variant picard --arch dil2t --train train --val val
  --rate-weight --per-run 18 --kmax 6 --epochs 120 --seed 0` = g7port_stages.sh:75 (n2_v3_3d_picard, 58901b3c).
- `gen_in:<case>`: the lean arm g10_net with the NEW OUT net in the attempt and in every piece (hfa substep_net on).
- `train_in`: `N2loop n2sf_in_picard_loop1 ... --loop --after <OUT> ... --exclude-families SLABp` =
  g7port_stages_2PS.sh:207 (66884ca4): warm stage lr 2e-3/3, 60 epochs, StepLR x0.3/20, gate vs the parent's epoch-0
  val, fresh fallback, selection. Each train task also writes the validation table (per split x case x window third x
  record kind, and per split x case x rung: rate-weighted mse of the net and of the zero net, EV).
- `arms:<case>__out|__in`: ltj.py arms, g10_net, `--net <models dir> --expect-sha <full sha from the manifest, checked
  against weights.pkl>`, the spec ladder, window 2000, into run_n2sf (rows beside the seeded plain / netA / netB).
- `cmp:<case>__<rk3|rk4|ark3|ark4>`: ltj.py cmp / ark3, cold, both norms; the searches are restricted to the NEW arm ids
  (foc.ARMS['highq'] set in-process; hfa --arm-prefix); comparator runs come from the seeded caches (new probes only
  where an error level needs one); locked L40S prices (report).
- `report`: md/N2SF_REPORT.md (data per phase x case x rung; training curves, best / zero val, selection, validation
  table; arms per case x rung x arm with fallbacks, skipped attempts, pass-1 / later q net on / off, NN2 calls in the
  attempt and in the pieces, pieces, piece passes, piece q, error at T both norms; every search) + sfc_report's priced
  tables. Never pooled.
Every process: stamped tree first on sys.path (ltj after fb21a303), the "[ltj] tree check" exit line, smooth flux (d of
the run_ltj2 reference record) + smooth positivity sigma 0.5 by sfc.apply_smooth -> ltj.install_x. In the data
processes the install runs with verify=True (ltj.install_flux_verified: f, J f, hvp along f; RECORD ONLY) and the
result is in every data record (gen/<phase>/json/.../n2sf_gen/). Kept refusals: memory preflight / admission
(ltj_sched), per-run finiteness guard (ltj), L40S check (body). Everything else record only. run_ltj2 (out and pool
work) is read only: hfa reads its reference extension from run_ltj2's work (`--work`), nothing is written there.

### The data (code/n2sf_data.py; all numerics from ml3d/g7/data.py of this tree)
- Recorder: data.Recorder unchanged for the full-dt attempts (every pass k <= 6 of every attempt, rejected ones
  included, spooled on stored steps, n_dt by families.S_STORE KH 30 / TGV 45), drawn after the run by the data lane's
  own draw (draw_thirds, 18 per run; in loop draw_thirds_qquota = the 2P 'qquota' draw; slim: no xN).
- Pieces: every halves FALLBACK piece pass (rhem3 sub_kind 'fallback') is a candidate; trainable = 1 <= k <= 6
  (k 0 is the placeholder). 18 per run (n2rt.PIECE_PER_RUN, 63288978), 6 per time third, chosen DURING the run by a
  per-third reservoir (Algorithm R, own generator): a halves run has ~1200-2300 piece passes (Part 1 table), the data
  lane's spool would hold ~40 MB each. Piece rows carry q_in = rhem3.g7_q_in(1, 1.0, gate secant, net on before) when
  _subnet_pass evaluated the gate (= what the net is fed), else the secant |d_k| / |d_(k-1)| (no net consulted).
- Targets (one rule for attempts and pieces): data.ustar_of = the root of the record's OWN step equation (three-step at
  the macro dt / one-step at the piece's h) by full-Jacobian Newton-Krylov from the predictor, no retry; no root -> no
  target key, not trained (ml3d/g7/data.py:26-33, 962-1000). This answers the lead's point (Part 1: under the smooth
  flux no full-dt attempt was ever accepted): the label never was the attempt's converged iterate, so a rejected
  attempt is labelled exactly as in the g7 lane (spec v4 1c: rejected / divergent attempts kept) when NK finds the root,
  and is unlabelled (counted, kept as a diagnostic row) when it does not. Nothing new is invented. Expect few attempt
  records (most steps skip the full-dt attempt after a fallback; rejects at pass 1): the piece records dominate.
- Split by whole time windows: window = time third of [t0, T] (the draw's own strata); the LAST third of each case is
  held out (split val / val_loop), the first two are train / train_loop. Each run writes one folder per split with
  the whole run's candidates.json.gz / steps.json.gz (data.rebuild_placeholders replays the full trace; rows keep
  their run positions). A self-check of that replay runs after every run (record only).

### Declared differences from the recipes (each needed by the spec or by this tree; nothing else changes)
1. Data source: the lean job-2 cases KHr_64 / TGVL_64 (warmed smooth-flux start, window 2000 h_RK3, rungs 20..100
   h_RK3) under g10 (halves, NN2 in the pieces, no ramp but the start) instead of the g7 family points from t = 0 under
   g7 + ramp fallback (data.generate). Spec item.
2. Pieces are training records (spec: "from the full-dt attempts AND the halves pieces"): train.SUBSTEPS = True set
   in-process in the train tasks (the module's own switch; the CLI's --with-substeps refusal concerns the old s_<j>
   files only). The piece draw (18 per run, reservoir) is new; the three-step draw is the data lane's.
3. Split by time thirds with one held-out third per case (spec), not by family design points.
4. One draw generator per run (seeded by the run key) instead of the data lane's chained generator (the per-case gen
   tasks run in parallel).
5. No Newton target x_N (the Picard recipe never reads it) and no full-Newton FD audit (data.fd_one) per run.
6. Pieces are drawn on every step; the three-step rows on stored steps only (n_dt), as the data lane.
7. netB's recipe (n2rt arm A: 20-epoch fine-tune of netA on mixed records) is NOT rebuilt (lead's decision).
8. ml3d/g7/n2rt.py is NOT brought from 63288978: it needs the n2rt lineage's data.py (EXTRA_SPLITS, EXTRA_CFL,
   piece_ok, piece recorder), models.py, features.py, families.py, which differ from this branch's existing files
   (data.py +485/-46, models.py +77/-25, features.py +50, families.py +7/-4 vs the merge base cf983b31). Per the brief:
   reported, not overwritten. The piece recording is done in study code on this branch's data.Recorder, whose
   sub_begin / sub_row / sub_end hooks rhem3 already calls for the halves pieces (rhem3.py:1391, 1543-1580).

### Tests and dry run
- code/test_n2sf.py (laptop, numpy only): 37/37 OK (task graph + deps + ltj_sched preflight; split rule; recorder on a
  toy run: candidates, reservoir bound / strata / eligibility, ctx bookkeeping, piece q_in; records read back by
  data.iter_passes, no leakage, the trainer's own filter with SUBSTEPS off / on; meta; replay self-check; the verified
  install wrapper; net / sha plumbing into arms / cmp / gen; recipes vs the g7port stage scripts; seed byte copies with
  run_ltj2 untouched; report row; stamped-tree order). lean_two_jobs/code/test_ltj.py still 73/73.
- n2sf_dry.slurm (CPU; for the lead to run on ORCD): A unit tests; B body to the preflight (rc 0) and budget 0.95
  refused (rc 4); C every task type's REAL entry point on TGV16 (N2SF_DRY=1: window 12, N 12, 2 epochs; hfa directly,
  smooth install by sfc's rule at u0, record only): seed (real run_ltj2 copies) / gen out / train out / gen in /
  train in / arms out / arms in / cmp (foc RK4 runner + hfa.search) / report, each with the tree-check OK line; D the
  production command lines (KHr_64) of gen out / gen in / arms / cmp rk4 / cmp ark3 to the E31 context (exit 77).
  Prints the RESULT list and ALL OK.

### Wall estimate (L40S, shared card; sources in brackets)
- gen per run: march ~690-740 s [n2rt piece runs, nn2_piecedata_3d LOG at 63288978 line 100; job 27590366 687 s/run]
  + 36 NK targets ~10-20 s each [27590366: 698 s per 18 runs' targets incl. x_N] ~ 0.3-0.45 h. gen_out ~3-3.5 h (KH 8
  runs, TGV 7, in parallel); gen_in ~3.5-4.5 h (more pieces / passes with a net, Part 1).
- train_out ~1.5-2.5 h, train_in ~1.5-2 h (+ ~3.5 h if the fresh fallback fires) [27409097: 60 epochs in ~4.5 h on
  1899 records; here ~400 / ~800 records]. Host RAM: ~85 MB / record at peak [n2rt D9: ~255 GB for ~3000 records] ->
  ~70 GB for the in-loop round (--mem 128G).
- arms ~1.5-2 h per ladder, 4 ladders (2 in parallel with gen_in) [lean LOG D4 estimate; run_ltj2's own task walls are
  in its sched.json / log on ORCD, not readable here]; cmp ~2-4 h (new error levels need new RK3 / RK4 / ARK4 probes;
  the KH RK4 / ARK4 searches were the lean job's critical path).
- Critical path seed -> gen_out -> train_out -> gen_in -> train_in -> arms_in -> cmp -> report: ~16-21 h (~20-25 h with
  the fallback); under the 2-day limit; requeue resumes per rung (gen / arms), per epoch (train), per run (cmp caches).

## D2. 8 Nov: fresh-review fixes (no CRITICAL; M1-M3, m1-m3, in-sample caveat)
- M1 (code/n2sf.py train): the model check (train.check_model) is RECORD ONLY: label PASS / FAIL in
  json/.../n2sf_train/<which>.json and the report; the task returns 0 when the manifest is complete and its weights
  sha256 equals weights.pkl's (resolve_net), else 1. A trainer refusal (SystemExit) is caught and recorded. (m3: the
  dry run's train check is covered by the same rule.)
- M2 (a) real g10 traces: the lead fetched run_ltj2's TGVL_64 N 65 rows (plain: 61 attempts, 1 skipped step; netA: 16
  attempts, 46 skipped). Trimmed to code/fixtures/ltj2_TGVL_64_N0065_steps.json (50 kB: step kinds / times, attempt
  names, crate_p_start, per-pass k / q_D / q_phi / q_phi_uncapped / net_on / reject / stop, piece counts). These are
  hfa run rows, not data.Recorder traces: the test BUILDS the recorder input from these step sequences (attempt order,
  skips, pass-1 rates, the placeholder rule; pieces 2 per step) and drives GenRecorder with n_dt 3, then
  data.rebuild_placeholders / iter_passes. FINDING: with data.Recorder's own non-stored-step rule (no candidates on a
  step that is not stored) the replay STOPS on the plain run ("min(1, p) of the Job-1-rule replay 0.7537 != stored
  rate 0.7960"): it then reads the scheme's attempt_rates for non-stored steps, which a g10 halves trace does not give
  in that form. FIX (code/n2sf_data.py GenRecorder._store): on a non-stored step the three-step rows become candidates
  WITHOUT arrays (stored 0), so the replay sees every attempt's pass-1 rate; the draw takes stored rows only (rows
  with a file, draw_three). With it both real runs replay (61 / 16 pass-0 rates reproduced) and load.
  (b) per-run isolation (n2sf.isolate_runs, train tasks): data.runs is wrapped; a run whose replay raises ValueError is
  left out (all its records), recorded with the reason (train json, report section 2); training fails only through the
  trainer's own empty-set refusal (no run left).
- M3 dry run: the old hfa-direct dry branches are REMOVED. N2SF_DRY=1 now runs the PRODUCTION path on the TGV16 toy:
  `dryprep` builds a smooth-flux reference record (ltj.install_x verify True + hfa's toy RK3 h/4 reference + sfc's
  smooth_flux / start fields with the f / J f fingerprint) in a dry stand-in for run_ltj2; `seed` copies it as in the
  job; gen / arms / cmp go through ltj.main -> sfc (apply_smooth on the record) -> foc -> hfa with the registries
  extended in-process (register_dry: foc ALL / HIGHQ / PART_OF) and hfa's test switches for the 12-h_RK3 window
  (ladder_argv); the verified install, one_run_gen, write_run, options_diff, foc's cmp (rk4) and the non-dry report
  branch (sfc_report / foc_report; the toy has no L40S price table: sfc_report's rc / exception is recorded, the task's
  rc is our report's) all run. Section D keeps the real KHr_64 command lines to the E31 context (exit 77; GPU needed).
  Not verifiable on the laptop (no jax here): ltj.make_probe on the ctx16 toy (falls back to e17_gpu.make_counted, the
  path job 1's ctx16 cases used on the GPU) -- if it fails on CPU, C gen / arms / cmp show it.
- m1: arms:<case>__out now waits for train_in (no JAX arms process beside training); n2sf.slurm --mem 160G.
- m2: gen_in's rows are NOT reused as the arms_out ladder: they live in gen/in's OUT with the recorder's overhead in
  their walls, and foc's cmp / the report read this run's OUT only; reusing them means copying rows across OUTs or
  pointing cmp at another OUT -- not a small change in the D7-D10 incident class. Cost: one duplicate ladder per case.
- In-sample caveat (report header + section 3 header, here): the evaluation ladders march the same cases, starts,
  windows and rungs that produced the training data; only the last time third is held out. The error at T is at the
  end of the held-out third: it measures the march through that third from a state reached through trained-on time,
  out-of-window for the final third only, not a test on unseen flow. The per-rung table names its error columns
  "error at T (held-out end)"; section 2 gives the a-priori numbers per window third.
- Tests: test_n2sf.py 48/48 (11 new: real-trace replay x 2 runs x 4, isolation, M1 x 2, the arms dependency);
  test_ltj.py 73/73; pyflakes clean.
- Wall estimate (critical path): seed -> gen_out ~3-3.5 h -> train_out ~1.5-2.5 h -> gen_in ~3.5-4.5 h -> train_in
  ~2.6 h (reviewer's figure, shared card; +~5 h if the fresh fallback fires) -> arms (4 ladders, parallel) ~1.5-2 h ->
  cmp ~2-4 h -> report: ~15-19 h, ~20-24 h with the fallback. Under the 2-day limit.

## D3. 8 Nov: rebased on the new stop rule g10s (Sanaa's order; spec G10_STOP_FIX v2.1)
- Names in ONE place: code/n2sf_names.py (PRESET g10s, ARM_PLAIN g10s_plain, ARM_NET g10s_net, RULE_LABEL). Every data and
  evaluation arm uses them. run_ltj2's g10_plain / netA / netB stay as comparison rows, labelled "old stop rule".
- n2sf.options_diff reads ONLY the option dictionary of an old-rule run_ltj2 row, for a record (diff, diff_outside_preset);
  nothing numeric from an old-rule run enters a run or a record. Seeded old-rule comparator caches and references are the
  shared flux references / comparator runs, independent of the arm's stop rule.
- Task graph: arms:<case>__plain (g10s_plain, after train_in) in the eval folder; cmp covers it (new_aids: plain + nets).
- Dependence on the stop rule: the target u* (data.ustar_of) is the NK root of the record's own step equation at NK_TOL
  1e-12 and does not read the stop rule; only the trajectory it is evaluated on (histories, pieces visited) changes. The
  pass-0 replay (data.rebuild_placeholders) replays the carried rate p = max(0.3 p, q_1) from the pass-1 q_D of each
  attempt; it contains no stop or floor test, so it needs no g10s logic. New in g10s: full steps may be accepted between
  fallbacks, which sends those steps down the replay's steps-trace path (test added: passes).
- Data effect of v2.1 (flag): where no full step has ever been accepted (Part 1: every rung), a piece has no e_ref, so the
  floor alone stops it: F(q) |D_k| <= 1e-10 (1 + |u^P|). Pieces then run MORE passes than under g10, but the recipe's kmax
  6 keeps passes k <= 6 only: the late passes of a piece are not in the training data, while the net is applied at every
  pass. Gen and arm walls rise with the pass count (not measured yet).
- Merge dependency: this branch has no g10s in hfa.py / rhem3.py; test_n2sf.py stubs hfa.ARMS['g10s_*'] (setdefault). The
  triple check compares what it reads to v2.1 (floor 1e-10, piece cap removed); wt_ltj's working copy on 8 Nov still had
  floor 1e-11 and the cap: its row will read "no" until the builder reaches v2.1.
- code/n2sf_triplecheck.py: last section (T) of n2sf_dry.slurm; record only; the dry work dir is kept.

## D4. 8 Nov: review of the g10s rebase (a46130f5), no CRITICAL
- g10s is now MERGED into this branch (interim 7c5d8ba8, final sha to follow; floor 1e-10 (1 + |u^P|) and piece cap removed per
  spec v2.1). This supersedes D3's merge-dependency line. The test stubs of hfa.ARMS are removed: the merged arms are read.
- M1: the priced report judged g10s rows against the g10 locks (g10_report.checks_of). n2sf.install_checks_preset wraps it
  in-process: a g10s row is checked against rhem3.PRESETS['g10s'] read live, with g10_report's own locks for what the preset
  does not set; every other row goes to the original check. g10_report / foc_report / sfc_report are not edited.
  Headers: the wrapper cannot reach their text, so N2SF_REPORT.md carries one line saying the new arms use g10s.
- m1: the triple check's e_ref row now tests the pieces' e_ref_src values, stop_unified on (floor_knobs and switches), n_firstest 0.
- m2: the rule row of the records tests the preset option only.

## D5. 8 Nov: Sanaa, "training job: it should not generate the plain Picard again. And let's have it take 10 instead of 6, fallbacks included."
- Recipe change AGAINST the old nets (66884ca4, 58901b3c: kmax 6, no piece records): pass cut kmax 6 -> 10 for the out-of-loop and
  the in-loop data and training, fallback pieces included (k 1..10). `n2sf_names.KMAX` = 10; ml3d/g7/data.py's default stays 6
  and a load at 6 is refused (per-run meta kmax vs iter_passes). The draw stays 18 + 18 per run: the record count is unchanged, only the
  eligible passes widen. The trainer takes kmax from its command line; no array, feature, normaliser or band is sized by k
  (features have no k input; the q-quota bands are by q).
- The plain stages are removed from this job: the stop-fix job runs `n2sf.py gen --phase out` for both cases (same N2SF_OUT /
  N2SF_POOL; it needs `seed` first for the reference records). New task `waitdata` (gate, after seed; train_out and cmp depend on
  it): every rung's data marker and plain row must exist (else the task fails: a missing genuine input), then the plain
  rows / ladders are byte-copied from gen/out into the eval folder (no overwrite, a differing copy is refused; sha in
  json/.../seed/PLAIN_ROWS.json), because foc.arm_rows and the report read the eval folder only. This supersedes D2's m2
  (reuse across folders) by Sanaa's order. The plain rows' walls include the recorder's overhead; costs are ledger counts
  and locked prices, so they are unaffected.
- Spool: the piece reservoir is unchanged (18 row files per run). A three-step attempt can spool up to 11 rows instead of 7, about
  42 MB each: worst stored step 105 MB ctx + 11 x 42 = 567 MB vs 399 MB; worst run (33 stored steps) ~19 GB vs ~13 GB, transient.
  In practice attempts reject in 2-3 passes. Device memory while a piece runs: up to 11 live rows x 33 MB = ~0.36 GB vs 0.23 GB.
  Record files and host RAM are unchanged (same record count).

## D6. 8 Nov: Sanaa, "training: let's keep 6". FINAL kmax = 6 (supersedes D5's kmax 10)
- Final recipe: kmax 6 for the out-of-loop and in-loop data and training, the same pass cut as the old nets, with the fallback pieces still included (k 1..6). 18 + 18 records per run. The number lives in one place: `n2sf_names.KMAX`. Kmax 10 (D5) was built and deployed in interim trees only; no GPU run used it.
- D5's other change stands: no plain Picard in this job (stop-fix job runs `gen --phase out`; `waitdata` gate). Preset: g10s at 9bb0566e (spec v2.2). The per-run draw is two literals: `PIECE_PER_RUN` (n2sf_data.py) for pieces, `D.PER_RUN` plus the recipe's `--per-run 18` for three-step records.

## D7. 8 Nov: Sanaa, "solve the target with exact Jacobian and change the 1e-12 to 1e-11."
- Why: fallback dry run 28351675 (toy, dt = 10 h_RK3): Newton-Krylov for u* ended "maxit" on all 30 records, residual stalled at 3e-12 to 1.4e-11 above the 1e-12 tolerance, so no record had a target and train_out refused (train.py:217).
- Change (declared; number path of the targets only): `n2sf_data.target_solve` runs data.ustar_of with J.f exact and NK tolerance 1e-11 (`n2sf_names.TARGET_JF`, `TARGET_NK_TOL`; ml3d/g7/data.py untouched, restored after each solve). Same scheme object, so the same f, smooth flux, smooth positivity, L and step equation; only J.f at the solve changes. The scheme's own runs stay on J.f by finite difference. Every record carries target_jf and target_nk_tol, each meta.json nk.tol and nk.jf.
- Two things the equation keeps as they were: the three-step history term S["Jf"] is the march's stored finite-difference value (it is context, not recomputed); for pieces the operators are rebuilt, so the J.f(u0) start term is exact too.
