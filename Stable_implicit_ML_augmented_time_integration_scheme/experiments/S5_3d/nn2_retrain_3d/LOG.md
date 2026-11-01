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
