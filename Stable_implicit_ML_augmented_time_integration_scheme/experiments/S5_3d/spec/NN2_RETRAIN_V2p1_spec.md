# NN2 training v2.1 (3-D, high q): spec

**Version 0.4 (DRAFT), 2026-11-09.** Builds on NN2_RETRAIN_V2_spec.md v0.3 (unchanged, not edited). This version adds
Sanaa's approved TRAINING list of 9 Nov (items 1-11 below). Data-generation sampling and the coverage are NOT changed
here (Sanaa decides them separately). Nothing is submitted. Numbers: experiments/S5_3d/nn2_retrain_v2/code/n2v2_names.py.

## Changelog 0.3 -> 0.4 (Sanaa's list, 9 Nov)
- 1 target normalised without q (new rule, run-time inverse in rhem3 behind the manifest).
- 2-3 clean same-L q recorded per pass; weight and input use it; missing -> excluded.
- 4 gate on the clean q; 5 Picard-floor drop 3 x 3e-10.
- 7, 8, 9, 6 verified (already built); 9 tightened (no select score in the report or the driver line).
- 10 one score function with an explicit per-net q input and output scale; test splits only; per q band.
- 11 loss share per (kind, clean-q band) in every manifest, log and report.
- Fresh review (9 Nov): BLOCKER no full-step record has a clean q today -> explicit n = 0 rows per kind and q band in
  every score table, per-kind fit / select counts, a loud record-only WARN when a kind has no fit record; MAJOR the
  run-time feed -> a v2.1 net acts only on same-L passes (below); minors: no fallback to a wrong / capped secant, the
  exclusion tally per reason x kind x k band, the selection score labelled 'selection only' in the training log.
- Record format n2v2-record-3 -> n2v2-record-4 (q-free columns, sd, raw4_clean, clean-q scalars). No v2 production
  data exists yet (dry run only), so no converter.

## Item 1. Target normalisation (q-free)
y = (u* - u_k - d_k) / (sigma_f · max|d_k|_f), per field f.
- max|d_k|_f: the per-field max of the recorded d_k. It is the input normaliser of the dup channels already
  (features.pass_channels' sd), so input and output share one unit, per record and per field.
- sigma_f: the rms over the TRAINING (fit) records and cells of (u* - u_k - d_k)/max|d_k|_f. Five numbers, fitted once
  per model from the fit split only (n2v2_train.sigma_of); stored in the manifest as target_norm = {rule 'dmax', sigma}.
- Why this choice: (a) no q anywhere, so the biased cross-L secant (audit section 1, D2) cannot inflate a target;
  (b) per-record max|d_k| keeps the per-record, per-field relative scale the old rule had, minus the q factor;
  (c) sigma only makes the outputs O(1) per field, so the summed mse weighs the five fields alike; it is a fixed
  constant of the model (like the input consts), never per record.
- Record files store the q-free columns (u* - u_k - d)/max|d_k| and sd = max|d_k| (from pass_channels itself, target_norm
  sigma = 1). The memmap target is column / sigma.
- Run time: rhem3._nn2_corr, ONLY when the manifest has target_norm (an inserted branch; nets A/B/v1 have none and take
  the unchanged path): s = features.target_scale = sigma · max|d_k|, c_k = s · y. Same builder, same sd as training.
  The other g7 pass-net loop in rhem3 (1-D data lane) refuses a target_norm net.
- Run-time missing rule (items 3-4 at run time; review MAJOR): a v2.1 net (rhem3._is_v21_net: g7 features + target_norm)
  is NOT applied on pass 0 or on a pass whose L was re-formed at that iterate (piece: Lpt is u; full step: Lpoint is u,
  the same test the recorder's Lfresh uses); there the pass is plain Picard (counted in _v21_off). On a same-L pass the
  q it is fed is g7_q_in(gate secant) = exactly q_in_clean. Older nets: unchanged path (tested).
- In-loop round: warm AND fresh fallback keep the parent's sigma, so the parent's epoch-0 val and both best vals are in
  one unit (select_after_fallback compares them).

## Items 2-3. The clean q
- q_clean(k) = the gate secant of pass k (after a plain pass |d_k|/|d_(k-1)|; after a net pass |d_k - d_(k-1) + D_(k-1)|
  / |D_(k-1)|), uncapped, ONLY when passes k-1 and k ran under the same L (same L-refresh index). Otherwise None, with a
  status ('missing: cross-L', 'missing: pass 0', 'missing: no / non-finite secant'). The cross-L secant is never used.
- L-refresh index per pass: pieces = the number of Lfresh rows so far (Lfresh = L re-formed at that iterate; rhem3
  refreshes after pass 0 and on slow passes, <= 3); full steps = per attempt, k restarts the count. Each record carries
  L_index, L_index_prev, q_clean, q_in_clean, q_clean_status; pieces also the L index series of the piece.
- q_in_clean = rhem3.g7_q_in applied to q_clean (the existing cap convention: min(1, .) after a net pass).
- Weight: w = min(1, max(q_clean, 1e-2)) / fit-set mean. Input: log10 max(q_in_clean, 1e-3), stored as raw4_clean.
- Records without a clean q are excluded from training AND scoring (counted per reason).
- Today's scheme: piece pass 1 is always cross-L (refresh after pass 0); full-step passes are always cross-L (L
  re-formed at every iterate under rules g7), so NO full-step record has a clean q today, and by the run-time rule the
  v2.1 net never acts on a full step today either. Under the new L-refresh rule (keep L while q < 0.9) the same code
  records them and the net acts on them. The score tables show the full-step rows with n = 0 ('not recorded').

## Item 4. Gate: min(1, q_clean) > 0.2. Item 5. Floor drop: |d_k| / nu <= 3 x 3e-10 (nu = 1 + |u^P|) -> dropped.
- Factor 3 declared: at the gate q = 0.2 the tail |c_k| ~ q/(1-q)|d_k| >= 0.25 x 9e-10 ~ 2e-10 per unit nu, against a
  target accuracy ~ the target tolerance (default 3e-11): label noise <~ 15 %. Factor 1 would allow ~40 %.
- Both are applied in training selection (n2v2_data.train_filter), not in the draw: the draw (sampling) is unchanged and
  still gates on today's q_in and drops at 10 x the measured floor.

## Items 6-9 (verified, already built in v0.3)
- 6 dil2t_w8: 23->8 (dil 1), 8->8 (dil 4), 8->5 (dil 8), separable 3 x 3 taps: 2613 parameters, 2592 multiply-adds per
  cell (weights; + 21 bias adds), receptive field 27.
- 7 records hold x19 (19 field channels) + raw4 / raw4_clean (4 scalars); memmaps hold X19 + C (n, 4); X23 broadcasts at
  load. Tested byte-identical to the 23-field build.
- 8 held-out rungs KH 80, 50, 33, 20; TGV 65, 40, 25. train = training rungs, thirds 0-1; select = training rungs, third
  2; test_rung = held-out rungs, thirds 0-1; test_both = held-out rungs, third 2 = HEADLINE.
- 9 early stopping on select only; evalnets scores the test splits only; the report states the selected epoch, never
  the select score.

## Item 10. One score function (n2v2_train.ev_tables)
- Every net is a net_spec: its predict, its own constants, its q input ('clean' for v2.1; 'legacy' = the record's q_in,
  what nets A/B/v1 are fed at run time) and its output scale (sigma for v2.1; the record's legacy s for A/B/v1).
- All outputs go to ONE unit: the q-free target (u* - u_k - d)/max|d_k|. Same records for every net (the v2.1
  population: clean q, gate, floor), same weights (clean q).
- Groups: split x case x rung x kind x third; split x case x rung x kind; split x case x rung x kind x clean-q band.
  Never pooled across kinds, cases or rungs. EV0 (uncentred) and EVm (centred), weight_w and weight_1.

## Item 11. Loss share
Per training run, per (kind, clean-q band): share of the weighted loss of the zero net (the targets' own) and of the
trained net, on the fit and the select sets. In the manifest (loss_share), the training log and the report.
Bands (clean q): (0.2,0.4], (0.4,0.6], (0.6,0.8], (0.8,0.9], (0.9,0.97], (0.97,1], (1,inf).

## Shared-file changes (additive)
- ml3d/g7/features.py: pass_channels gains target_norm=None (None = bit-identical, tested against the base branch);
  new target_scale().
- integrators/scheme/rhem3.py: 29 inserted lines, 0 removed (the v2.1 branch in _nn2_corr; _is_v21_net and the
  run-time same-L rule in _subnet_pass and the g7 full-step loop; a refusal in the 1-D data lane loop). ml3d/g7/train.py, data.py unchanged.

## Open (Sanaa)
- The run-time same-L rule is a scheme behaviour for v2.1 nets only (no effect on any existing net); confirm.
- Full steps: under today's L re-forming no full-step record exists for v2.1; the new L-refresh rule (or a record-only
  same-L re-evaluation in the data runs) is needed for full-step coverage. Data side: Sanaa.
- The clean piece population leans to late passes: the refresh trigger (rate > 0.2, at most 3) equals the gate, so an
  open-gate pass is clean only after a pass with rate <= 0.2 or once the refreshes are used up. Counts per k band and
  L index are recorded per fit set.
- The draw still gates on today's q_in; records with a clean q are fewer than drawn (pass 1 and full steps lost today).
  The sampling decision (back to the q-priority draw) is pending.
- sigma unweighted rms (declared); a w-weighted rms is the alternative.
