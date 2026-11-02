# 3-D NN2 retrain where decisions happen -- LOG

Spec: experiments/S5_3d/spec/NN2_RETRAIN_3D_spec.md v1 (1 Nov 2026, binding). Branch n2-retrain-3d-20261101.
Code: ml3d/g7/n2rt.py (campaign), small switches in ml3d/g7/{data,families,features,models}.py, integrators/scheme/rhem3.py,
experiments/S5_3d/cost_like_1d/code/c3d.py. Job: n2rt.slurm + code/n2rt_stages.sh + code/n2rt_stamp.py. Tests: code/test_n2rt.py.

## 1. Decisions (each open to the supervisor; D-numbers are referenced in the code)

- **D1 base.** The branch starts at e358c11c (the high-q costing driver of job 27483236, branch cost3d-like-1d) and merges
  f676999e (branch noslab-3d-20261030: the code tree job 27409097 ran from, `code root .../s5_trees/f676999e` in its log;
  the retrain that produced 66884ca4). The two lines touch disjoint code (only docs/INCIDENT_LOG.md conflicted: both sides'
  entries kept). Merge commit d18e5721.
- **D2 new inputs (arm B), 12 channels after the 23 (features.pass_channels_x):** D_(k-1)/sd per field (5); a "D_(k-1)
  known" flag (1); log10(max|d_k| / max|u_k - u_n|) per field, standardised by the trained population's (mu, sd) (5,
  manifest aux_consts); pass k / 20 (1). The spec names the three inputs, not their form: this is the coder's reading.
- **D3 unknown D_(k-1).** The earlier in-loop records (Job 2P, 58901b3c in the loop) did not store the previous net
  correction, so D_(k-1) is unknown when the previous pass had the net on. Those records keep a ZERO D_(k-1) channel and
  flag 0 (never a stand-in value, L010); all arms train on the same population (one change at a time). Out-of-loop
  records: D = d exactly. New records: stored by the recorder. At run time the flag is always 1.
- **D4 new data.** KH and TGV, new acoustic-CFL rungs appended after (0.7, 1.0, 1.4), matched to the acoustic CFL of the
  8 costing cells (KH 0.98 / 1.22 / 1.51 / 1.96, TGV 0.88 / 1.09 / 1.41 / 1.77): KH r3 = 1.2, r4 = 1.5, r5 = 1.95;
  TGV r3 = 1.1, r4 = 1.75. Three KH costing cells and two TGV cells get pass 0-20 data at their own CFL; KH 0.98 and TGV
  0.88 / 1.41 sit at the existing rungs r1 / r2 (passes 0-6 only, old data): **deviation flagged for the supervisor**
  (covering them too = +12 runs, ~3.6 GPU-h, over budget). Nothing above the costed 1.96 (the old draft had KH 2.5).
  Points: 2 train points per family (the LHS points nearest the costing test cases) + 1 held-out point per family (the
  val point nearest the test case). Out of loop and in loop (66884ca4). 30 runs. kmax 20, PER_RUN 18 (unchanged, the qquota
  split needs 18), sub-step draw 0 and no sub-step arrays (spec: no fallback sub-step passes). Budget-limited (D9).
- **D5 held-out cells (5):** KH_dU0.88_a0.032_k0.002143 at r3, r4, r5; TGV_V00.38_k0.06488 at r3, r4 (all high-q by
  construction: acoustic CFL >= 1.1). Whole trajectories (split valx / valx_loop).
- **D6 recipe.** Warm from 66884ca4 with its constant normaliser; lr = 2e-3 / 3 (the in-loop warm recipe); 20 epochs (the
  66884ca4 run had 60: its val curve moved 0.3 % after epoch 20; budget); StepLR x0.3 every 6 epochs; batch 32. Early
  stopping on the OLD val + val_loop only (review 3): the held-out cells score the gate and are never used to pick the
  epoch.
- **D7 arm C weights:** 66884ca4's weight min(1, max(q, 1e-2)) x 3 on pass 0 x 3 on q_in >= 0.9 (renormalised by the
  training mean).
- **D8 the gate (item 9), operationalised:** per held-out (case, dt) cell, in- and out-of-loop records with k > 6 together;
  a cell is decidable with >= 5 records (a NaN EV never makes it undecidable: a NaN of A = not better, a NaN of the parent =
  STOP; review 2); PASS iff A's EV > 66884ca4's in every decidable cell and >= 1 cell is decidable; else B and C are not run. Acceptance: per cell the mean completed-step cost (f-eq) of the arm's own march < plain
  Picard's mean (27483236 items) and the arm's mean e_ref <= 1.5 x plain's (e_ref = |u - u_ref|, comparable across the two
  marches; e vs each march's own root is not); no never-completed step and the same measured steps as plain (a missing
  or failed arm step = a loss; review 9); ACCEPT with >= 4 of 8 cells.
- **D9 budget (item 11).** Per data run ~0.3 GPU-h (Job 1 / 2P meta times 860-1660 s per run; kmax 20 and the stored
  D_prev add spool writes, so this is a lower estimate; self-requeue covers an overrun) -> 30 runs 9.0 h; train: load
  ~0.6 h + ~5 min / epoch x 20 per arm (27409097: 60 epochs in ~4.5 h on 1899 records) -> A 1.7 h, B 1.9 h, C 1.9 h;
  validation ~0.3 h; costing a light arm on the 8 cells ~2.2 h (27483236's light stage 03:56 -> 06:07); prices + report
  0.3 h. With C: ~24.5 h > 22 h -> **arm C dropped by default** (N2RT_ARMS=A,B; A,B,C runs it). Without C: ~20.4 GPU-h
  (above the spec's 13-19 h range, under the 22 h trim line). Memory: ~255 GB peak in the train stage (--mem=400G).
- **D10 Anderson (item 10):** classical type-II Anderson acceleration on the g7 Picard passes, NO net: depth m = 3,
  mixing beta = 1, normal equations in the scheme inner product with a 1e-12 x trace Tikhonov shift; it takes the net's
  place under every g7 safeguard (gate q_Phi > 0.2, Phi-first, rate tests on D_k, slow-pass cap, 60-pass cap, stop on D_k,
  retry, sub-steps); history = the attempt's own iterates; a singular / non-finite system = a plain pass (counted). A
  non-ML comparator. Its dot products and axpys are counted on the ledger (priced as main work).

- **D11 validation scope.** EV and rho_k are a-priori (one-pass counterfactuals on states recorded with plain Picard or
  66884ca4 in the loop); the arms' own in-loop behaviour is measured by the costing marches (light items), not by an
  in-loop EV table: **deviation flagged** (an in-loop validation run per arm = +~0.6 GPU-h per arm per held-out cell).
  HOT no regression (pre-registered here): every old-val HOT cell EV_arm >= EV_66884ca4 - 0.02 (hot_check_arm_*.json;
  reported, not a stop).
- **D12 step-0 assert.** Exact (difference 0) on the run-time inference path (the base and extra input groups apart), on
  8 records (up to 4 new held-out records past pass 6 with a stored D_(k-1), then old val), before every arm's training;
  the training forward (one convolution over all channels) is reported beside it (float32 rounding).

## 2. Switches (off = as before; tested bit for bit, test_n2rt (1) and (4))
- models.forward(x_extra, W_extra) / Net cin_base: only for a net whose manifest has cin_base.
- rhem3: pass_accel 'off' default; _nn2_corr reads D_prev / k only for a net of features_version A-N.2-g7port-3d+x1;
  the recorder row carries D_prev (record only); a +x1 net is refused outside rules 'g7'.
- data: EXTRA_SPLITS / EXTRA_CFL empty; generate_run kmax / sub_per_run / rec_extras None / False.
- families.run_plan cfl_ext () default. c3d: new arms light only; _SCHEME_OPTS empty for every earlier arm.

## 3. Laptop environment note
The worktree path is longer than Windows MAX_PATH for the deepest files: Python cannot open them by that path. Tests and
edits run through a junction %TEMP%/claude/n2rt -> the worktree's SI root (deleted at the end).

## 4. Fresh-context review (Opus, 1 Nov) -> fixes
Blocking: (1) the slurm sha block was unstamped in the reviewed diff -> stamped at commit, --check in the deploy step;
(2) the gate let a NaN EV make a held-out cell undecidable -> fixed (D8). Should-fix: (3) early stopping on the held-out
records -> old val only (D6); (4) half the costing dt without late-pass data -> rungs re-matched to the cells' acoustic
CFL, 3 KH + 2 TGV covered, the rest flagged (D4); (5) step-0 batch / training-path gap -> D12; (6) a-priori only, no HOT
criterion -> D11; (7) cost-stage inputs checked only at hour ~15 -> checked in the slurm before any compute; (8) any plot
error killed the job -> caught; (9) accept could compare different step sets -> same steps required; (10) --expect-sha
hashed the file it checked -> the train stage's manifest sha (n2rt armsha, verified against the bytes). Notes: (11) train
marker keyed on ARMS; (12) a validation is reused only for the same weights sha; (13) the progress channel clipped at 1;
(14) budget recomputed (D9), KH 2.5 rung removed; (15) arm-B nets refused unless rules 'g7' with first 'estimate'.

## 5. 2 Nov: the retrain for the HALVES strategy (branch n2-retrain-3d-halves-20261102)
Sanaa (2 Nov): the 3-D strategy is NN2 + halves (a rejected step -> dt/2 + dt/2, NN2 in both, a rejected piece halved
again, NN2 in every piece, no ramp). The retrain must make NN2 better for that strategy.
- **Base.** 1191d67f (this retrain) merged with cf983b31 (ARK3 comparator: rhem3 fallback_schedule 'halves', substep_net,
  piece_start / piece_log, a3c part C driver + metrics + report): merge commit 3a758d8f. Conflicts resolved by keeping both
  sides (rhem3 OPTIONS + __init__ asserts; c3d.make_scheme = n2rt's _SCHEME_OPTS merged with the halves keywords;
  INCIDENT_LOG both sides, one duplicated entry dropped).
- **H1 the stop of job 27590366.** `check valx` STOPPED on "u* not found for 1 of 1 accepted-attempt records (> 0.05)": a
  share of a 1-record sample. Fix (data.ratio_gates, used by check and check_pieces): a share gate is judged only on >= 5
  records in its denominator (MIN_RATIO_DENOM); below, the counts are recorded in rep['small_sample'] (gate, numerator,
  denominator, limit, would_exceed) and printed; the split goes on. Both share gates (no root among accepted attempts;
  Newton unconverged among three-step targets) use it. Other ratio rules in reach checked: the n2rt gate already needs >= 5
  records per held-out cell (GATE_MIN); the accept rules count cells, not shares; the HOT check is report-only. FLAGGED,
  not changed (not this job; pre-registered elsewhere): part C's S-arm kill rule (a3c S_KILL_FRAC: guard fallback on
  > 0.5 of the pieces, judged from 1 piece) has the same small-denominator form.
- **H2 what the resume reruns.** The 15 out-of-loop runs (trainx 10, valx 5) are on disk and are SKIPPED (n2rt done: every
  rung drawn and in the chain; no jax), then re-checked. The 15 IN-LOOP runs (trainx_loop, valx_loop) were never started
  (the job stopped at check valx, before them): they are NOT on disk. N2RT_LOOP_DATA=on (default = spec item 3: in- and
  out-of-loop records) generates them (~6 GPU-h, from the 15 out-of-loop runs' measured 1384 s / run); off = arm A on the
  out-of-loop records only (stage marker data_noloop, so the two never mix).
- **H3 arm-B net inside the pieces (a merge defect, fixed).** rhem3 _subnet_pass (cf983b31) called _nn2_corr without the
  pass index: an arm-B net in the halves pieces raised ValueError. Now it passes D_prev and k (every other net ignores
  them: bit-identical). Test (2): the zero-extended arm-B net in the pieces = its parent bit for bit.
- **H4 the costing = the halves strategy.** n2rt_halves.py (thin driver): a3c.halves (part C's path: the recorded march of
  27483236 with 66884ca4, every step replayed as paid from the same state, piece_log, piece-end and step-end errors) with
  this job's arm table; a3c.halves gained table / words / arm_nets (None = part C as before; its items unchanged); the
  report is a3c_report._halves_cell with a spec (arms read from several outputs; None = as before) and a3c_metrics. Arms:
  rtA_halves_subnet, rtB_halves_subnet (if the gate passed), [rtP_halves_subnet], anderson_halves. Reference arms reused
  from part C's items (job 27632634, read only, not re-run): plain_ramp, plain_halves, nn2_ramp, nn2_halves_subnet
  (66884ca4); the slurm checks their 82 items each before any compute. The 1 Nov ramp light arms: N2RT_COST_RAMP (off).
- **H5 Anderson under halves.** The non-ML twin of "NN2 in every piece": rhem3 substep_accel 'anderson' (new, off by
  default: the code path is not entered) = Anderson (depth 3, mixing 1, _aa_corr) in the pieces in the net's place (same
  gate min(1, q_Phi) > 0.2 on k > 0, rate / stop on D_k, its own history per piece), with pass_accel 'anderson' in the
  attempt. One arm (anderson_halves).
- **H6 accept rule (pre-registered 2 Nov).** ACCEPT iff in >= 4 of 8 cells: paid cost (sum over the cell's steps, f-eq) <
  plain_halves AND < nn2_halves_subnet (66884ca4), error sum <= 1.5 x each, same steps, every step completed; a NaN, a
  missing reference or another step set = a loss. Gate after A unchanged.
- **H7 piece data (PREPARED, OFF: N2RT_PIECE_DATA=on; Sanaa decides).** Wanted: the halves pieces (dt/2, dt/4; the
  one-step member, k >= 1) as training records, so NN2 is trained on the map it runs on. On disk: NONE usable -- the 15
  out-of-loop runs kept sub-step scalars only (sub_per_run 0, sub_arrays False) and under the RAMP fallback; part C's items
  keep piece scalars only (u_start / iterates / u_end popped before writing; no targets). So it needs new marches: splits
  trainp / valp (plain halves) + trainp_loop / valp_loop (66884ca4 in the attempt and in every piece), the trainx / valx
  points and rungs (KH dU0.9333 / dU1.067 r3-r5, TGV V00.325 / V00.375 r3-r4 train; KH dU0.88 r3-r5, TGV V00.38 r3-r4
  held out): 30 runs, sub-step draw 18 per run restricted to fallback pieces of dt/2, dt/4 with k >= 1 (data.piece_ok), no
  three-step draw: up to 540 records (360 train, 180 held out), ~11.6 GPU-h (+ arm P training ~1.7 GPU-h). Arm P = arm A +
  these records (one change), validated on the held-out pieces too; not gated by the after-A gate (it changes data, not
  inputs). Recorder rows of the pieces now carry q_in (the g7_q_in the net is / would be fed) and D_(k-1) (record only).
- **Budget (L40S).** in-loop data ~6.0 h + train A 1.7 + B 1.9 + validation 0.3 + halves costing ~3.5 (part C: 8 arms x 82
  steps in 8.85 h) + report 0.2 = ~13.6 GPU-h (N2RT_LOOP_DATA=off: ~7.6). 24 h limit, self-requeue as before.
- **Fresh-context review (Opus, 2 Nov) -> fixes.** Blocker (1): a3c_report._halves_cell priced the plain_ramp and arm (4)
  comparators with the MEASURED arm's net spec: a counted nn[66884ca4] key without its spec -> PricingError -> every cell
  "REPORT FAILED" (pre-existing in part C for its plain arms) -> each item priced with its own item's net; test (5) forces
  a counted nn key into a reused arm (4) item. Blocker (2): slurm gates unstamped -> restamped (51 gates), --check before
  deploy. Major: (3) a custom arm with net but no arm_nets entry silently used the march net -> refused; (4) iva took
  'piece val' for every arm when P is on -> iva = old + new val only, the pieces validated apart (validation_pieces/,
  parent and arm); (5) accept compared step sets only between arms -> also = the march's planned formula steps. Minor:
  (6) q_in / D_prev on sub-step rows only for a recorder with the n2rt extras (other data lanes write what they wrote);
  (7) check_pieces requires D_prev on k > 0; (8) kill marker read from each arm's own root; (9) slurm counts part C items
  without .failed.json and prints the part-B ARK3 item count; (10) accept NaN-guards f. Not changed: (11) the seed price
  tables are still checked with N2RT_COST_RAMP off (harmless).
