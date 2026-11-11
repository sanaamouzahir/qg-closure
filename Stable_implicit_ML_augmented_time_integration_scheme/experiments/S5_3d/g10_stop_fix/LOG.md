# g10_stop_fix: decision log

Sanaa's rulings, in order (8 Nov):
1. "not in their own arm, else that's too many runs": one arm, both changes together; the control is the production g10_plain rows.
2. "let's do 1.5e-10 then"
3. "OK THEN IN That case lets do 1e-11 pls"
4. Spec v2: one stopping rule for full steps and pieces, reference error from accepted estimates only, floor 1e-10 with F(q).
5. Spec v2.1, "build now and submit asap": both pre-build checks failed (below), so e_ref comes from accepted full steps only; a per-piece embedded estimate is a later improvement.
6. "lanes continue, they immediately submit the job with the fix and triple check that all the quantities we assume are computed / recorded are indeed computed / recorded."

Spec: experiments/S5_3d/spec/G10_STOP_FIX_spec.md v2.1. It supersedes the floor values 1e-12, 1.5e-10 and 1e-11 and the separate F(q) floor option.

## D1. The rule as built (rhem3 option stop_unified, preset g10s; production g10 untouched)
- One function, rhem3.stop_unified, called by the full-step loop and by the fallback pieces. Stop when F(q)‖D_k‖ ≤ 0.1·e_ref (recorded as kind 'theta' = the relative test) or F(q)‖D_k‖ ≤ 1e-10·(1+‖u^P‖) (kind 'floor'). F(q) = q/(1−q), q = min(0.98, rate), the same in both tests.
- Full step: e_ref = e_prev, the bound estimate at the last accepted full-step state. With no accepted full step since the start or the last fallback, there is no relative test and est_first is not computed (one E⁻¹ action, f and J·f saved per such step).
- Piece: e_ref = the last ever accepted full step's e_prev × (h/h_last)⁵. If none was ever accepted, the floor alone decides. Never the rejected attempt's estimate or the value carried from it. The 1e-7 piece cap is removed.
- Records: per piece stop_kind, e_ref_src ('accepted_full_step' / 'floor_only'), e_ref, e_piece, npass, h, depth, the |D| series and rates, stop_value; per attempt e_ref_exists; per full step the stop kind and e_ref_exists.
- Unchanged: rejections, halving depth, predictor, inexact solves, FD J·f, warm start, skip-after-fallback, the start ramp.

## D2. Interpretations awaiting Sanaa's confirmation (coordinator, from the fresh review of 7c5d8ba8)
1. A floor-only full step uses rate 1 at pass 0 (F = F(0.98) = 49) in the floor test, not the carried rate: such a step must not stop at pass 0 on a rate carried from a rejected attempt. Full steps with an e_ref keep the carried rate at pass 0, as g10.
2. Piece rejections are left unchanged (piece_reject default) rather than made identical to full-step rejections.

## D3. Pre-build checks of spec v2 (both failed; read-only, 8 Nov)
- Accepted pieces carry no error estimate. The piece solver computes only stop values; e_piece is a target derived from a full-step estimate.
- The start ramp records no error estimate, only iteration stop values (rates, ‖D‖, the 1e-7 abs rule).
- Consequence, stored finest high-q rungs: 100 % of steps fall back and no full step is accepted (KH N 100: 97/97; KH N 80: 77/77; TGV N 80: 77/77). So under v2.1 KH and TGV pieces are floor-only unless a full step gets accepted. Low-q finest rungs accept every full step.

## D4. Trace check from the stored per-pass rows (old rule, finest rungs; g1s.py noise)
Level of ‖D‖/(1+‖u^P‖) where contraction stops, per case:
- KH N 100 and N 80: full-size pieces of 10 and 12.5 h_RK3 contract at rates 0.05 to 0.3, then the rate jumps to 0.98–1.15 at about 1e-9 to 1e-8 (median 2e-9 at N 100, 5e-9 at N 80; 11 pieces of 216 and 91 of 336). Example: 1.2e-6, 6e-8, 1.4e-8, 4.20e-9, 4.17e-9, rate 0.99. Leaves of 5 and 6.25 h_RK3: clean to about 3e-11, the lowest level observed (about 70 samples below 1e-10).
- TGV N 80: pieces of 12.5 h_RK3 clean to about 1e-10 (median rate 0.21, none above 0.9). Nothing observed below.
- TGC N 1821 (full steps only): clean to 4e-11; rates fall as ‖D‖ falls.
- SHV N 3508: clean to 2e-13 (q about 1e-3).
- Verdict for the 1e-10 floor: KH full-size pieces stall above it (they already fail and halve today). The floor test has F(q) inside, so a piece at q = 0.45 needs ‖D‖ ≤ 1.2e-10·ν. Expect more rate rejects and halving on KH, possibly TGV. The leaves were clean at that level in the stored rows.

## D5. Job
- One GPU job, g10s_plain only, four cases: KHr_64 and TGVL_64 (lean ladders, window 2000 h_RK3) wired as ltj job 2; SHV_64 and TGC_64 (lean low-q ladders, resolved from the setup records; 22 and 13 rungs, windows 56129 and 29130 h_RK3) wired as ltj job 1.
- No comparator tasks. Equal error is computed in the report against the stored comparator runs: N* = the smallest stored N that meets the error with N* − 1 stored and missing or broken, otherwise 'not bracketed' (RK4 high q, RK3 TGV). A missing comparator is a table entry, never a failure.
- Why the last high-q report returned rc 1: foc_report counts every 'RK4 not searched' line as a check failure (144 lines); that report is not used here, and neither is hfr_report (it raises TypeError on the None threshold of a floor-only piece). Our report handles None.
- Staging (idempotent, before the scheduler): copied = reference records (OUT), low-q setups (case root, 37 MB), low-q price tables, and a snapshot on the pool of the control rows + stored comparator / ARK3 runs + match records (about 0.7 GB at stage time; run_ltj1t may still be running, so each stage records its file list; error and attempts rows are never copied). Symlinked = WORK/reference/<case> to the lean reference grids (read only: no ref or cmp task exists, and g1s.py refuses those commands). High-q price tables are read in place. Every write goes through a guard that refuses a destination under a source.
- One in-process fix of ltj.Monitor.dump (INCIDENT_LOG).
- S5_PIECE_FLOOR stays 1e-9 (the module default of the production rule); the preset carries its own 1e-10, recorded in floor_knobs.

## D6. Wall estimate
Basis: the lean g10_plain arm walls per case under a shared GPU: KH 1549 s (8 rungs), TGV 1351 s (7), SHV 4527 s (22), TGC 7038 s (13). Pass increase with the F(q) floor at 1e-10:
- KH: extra about 2.6 passes on about 6 per piece (q about 0.45), plus rejects and halving from the stall above: ×1.5 to ×2 → 0.65–0.9 h.
- TGV: about ×1.5 → 0.6 h.
- TGC: full steps stop on the floor; F(0.25)‖D‖ ≤ 1e-10·ν is a small tightening (≈ +0.4 pass on 1.8): ×1.2 to ×1.4 → 2.3–2.7 h.
- SHV: mostly stops on the relative test or at very small ‖D‖: ×1.1 → 1.4 h.
Tasks run in parallel on one L40S; per-case ladders are sequential. Total single-process work about 5–5.7 GPU-h; wall about 3–5 h (critical path TGC), plus staging about 10 min and the fingerprint checks minutes; ≤ 8 h if KH halving cascades. These are estimates.

## D7. Submit lines (the coordinator deploys and submits)
T=/home/sanaamz/s5_trees/<sha>/Stable_implicit_ML_augmented_time_integration_scheme
- Dry run (CPU): mkdir -p /orcd/pool/005/sanaamz/S5_3d/g10_stop_fix/dry && cd $T/experiments/S5_3d/g10_stop_fix && sbatch -o /orcd/pool/005/sanaamz/S5_3d/g10_stop_fix/dry/g1s_dry.%j.log --export=ALL,S5_CODE_ROOT=$T g1s_dry.slurm
- Job (GPU): R=$HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/g10_stop_fix/run_g1s; mkdir -p $R/log && cd $T/experiments/S5_3d/g10_stop_fix && sbatch -o $R/log/%x.%j.log --export=ALL,S5_CODE_ROOT=$T g1s.slurm

## D8. Tests and checks
- test_g1s.py (laptop, real rhem3 / hfa / ltj / g1s): the shared stop function at both call sites, e_ref sourcing, no est_first, floor-only cases, the pass-0 rule, g10 bit-identical to 728a2231, the g10 arms unchanged, config, staging guards, Monitor fix, equal-error search, verify on good and damaged records, the exit-13 path.
- g1s.py verify reads the written records and exits 1 when a required quantity is absent, non-finite or trivial. On the toy it says NOT EXERCISED for what the toy cannot produce (cost columns: no 16³ price table; these are exercised on stored rows relabelled by dryfake).
- The dry run prints fallback chains (reject → fallback → floor-only → reject) with g1s.py chains.

## D-note, 8 Nov: independent code trace (coordinator)
- Record fix (rhem3, record only): on a floor-only pass 0 the recorded q (ent q_D, hist rate, stop rate0) is now the q actually used (1, F = 49); before it was min(1, crate_p). Numbers unchanged.
- Inner-solve floor: tol_k = max(S5_SOLVE_TOL, min(1e-6, 0.1‖D_(k-1)‖/(1+‖u^P‖))); the job body sets S5_SOLVE_TOL = 1e-12, so the floor in effect is 1e-12, below the stop floor 1e-10 (to be confirmed from the dry-run log: floor_knobs inexact_floor).
- Existing behaviour, not changed, noted only: when the main attempt started from u_Q and ‖u_Q − u_H‖ ≤ h³‖u_n‖/120, the retry restarts from the same u_Q (rhem3 about L2086, L2390-2397).

## D-note, 8 Nov: spec v2.2 (Sanaa's correction)
Floor-only right after a fallback removed. Full step e_ref: e_prev if set (source prev); else the last accepted full step's estimate carried across fallbacks, scaled (Δt/Δt_acc)⁵ (source carried_across_fallback); floor alone only when no full step has been accepted in the run (source none). Pass 0 of the first attempt after a fallback or the start uses rate 1 (F = 49). The no-retry rule, the extra first-step reject and the other e_prev-None paths (Phi-first skip) are unchanged. e_ref source recorded per attempt.

## D-note, 8 Nov: short GPU check of the floor issue (Sanaa: "before you submit now the lane triple checks that the floor issue is gone, else we'll end up again with the floored error")
g1c.slurm, G1S_CHECK=1, G1S_RUN=run_g1c, own folders. g10s on KH N 80/40/20, TGV N 80/40/20, TGC N 1821/1300/929, SHV N 2506/1790, full windows. Tight controls (g10s, relative test disabled by giving the unified stop no e_ref, floor from preset_override): floor 1e-12 on KH N 80/20, TGV N 80, TGC N 1300, SHV N 2506; floor 1e-11 also on KH N 80/20, TGV N 80 in case 1e-12 stalls. The arms are registered in g1s.py, no rhem3 or hfa change: rhem3 bytes = 9bb0566e. Table: g1s.py checktable -> md/G10_FLOOR_CHECK.md.

## D-note, 8 Nov: four minors of the review of 7c5d8ba8..9bb0566e
Φ-first gated on the e_ref actually used, with q = 1 at pass 0 of the first attempt (net paths only); e_ref_used + e_ref_src recorded (e_prev_used untouched); chains() counts reject -> fallback -> reject; comments to v2.2. Plain g10s bit-identical to 9bb0566e on the toy (3 marches). The net path of the Φ-first change has no toy test (no net on the toy). The short GPU check runs on tree 807f6b49, whose rhem3 is 9bb0566e's.

## D-note, 8 Nov: spec v2.3 (Sanaa: "add it now and launch the job")
Per-piece estimate added: e = EW_ω(0)·h·‖α‖ over four equally spaced levels of accepted pieces (alpha_parts, ALPHA3, no extra solve; f and J·f from the pieces' start points and the macro step's end). e_ref(h) for full step or piece = the most recent accepted estimate of any kind × (h/h_last)⁵; floor alone only until the first estimate exists. Records: e_ref_used, e_ref_src (full_step / piece / none), est_prev, est_prev_h, four_levels on each piece (the estimate of the piece that ended at its start level), piece_est_end, four_levels_end on the macro step. Validation on the toy (forced fallbacks): per-piece estimate / true local error (RK4 reference), 39 pieces: min 0.849, median 0.986, max 1.15. L in α is the L currently set at the level (no extra L build): L at the piece start for the hook, the last piece's L at the macro end. Plain g10s without fallback stays bit-identical to 9bb0566e on the toy.

## D-note, 8 Nov: spec v2.3 job layout
The separate GPU check (g1c) was never submitted; removed. The full job's first tasks are the check rungs and tight controls: tight controls on all four cases, SHV / TGC check rungs, and the retrain's gen --phase out for the KH / TGV ladders (seed, then gen; from the retrain tree, G1S_N2SF_TREE, same g10s bytes; rows under run_n2sf/gen/out). A mid-job table (table:check) runs once those finish; the full SHV / TGC ladders follow and reuse the check rows. Dry-run C: when every task command fails the scheduler exits 10 (every task failed), non-zero; exit 13 (every arms task failed while others passed) is covered by the unit test.

## D-note, 8 Nov: split (Sanaa: "split the job now and launch now")
Part 1 (this job, tree of this commit): the floor-check rungs (KH N 80/40/20, TGV N 80/40/20, TGC N 1821/1300/929, SHV N 2506/1790) plain g10s without the training recorder, tight controls, check table, then the full SHV and TGC ladders. No retrain tree, no gen. The n2sf rows are read only when G1S_USE_N2SF_ROWS=1. Part 2 (later): KH / TGV gen on the retrain tree. Review minors of 4db4917c not applied (rhem3 frozen so the retrain tree stays the same g10s).

## D-note, 8 Nov: Part 1 = job 28363683 (COMPLETED 1 h 19 m, 17/17 tasks rc 0, tree d92c1b91); Part 2 built
Part 2 (Sanaa: "Part 2 uses the NEW rule ... SUBMIT NOW"): G1S_PART2=1, G1S_N2SF_TREE=<retrain tree s5_trees/1baf2d98>, G1S_RUN=run_g1s_p2, G1S_USE_N2SF_ROWS=1: tasks n2sf seed, then gen --phase out KHr_64 / TGVL_64 (full ladders, the retrain's recorder, its environment, cwd and S5_CODE_ROOT = that tree); rows in run_n2sf/gen/out, read by this job's report / verify. rhem3 of 1baf2d98 = this tree's (sha256 1cbd4950efe976ef0158...).

## D-note, 8 Nov: Part 2 = job 28376919; chain check items
Env of 28376919 verified (G1S_PART2=1, G1S_RUN=run_g1s_p2, G1S_N2SF_TREE=~/s5_trees/1baf2d98/Stable_implicit_ML_augmented_time_integration_scheme, G1S_USE_N2SF_ROWS=1, S5_CODE_ROOT 8e26e35d, -o set). Old-rule records and the 13 GB spool of cancelled 28338129 moved (not deleted) to run_n2sf/records_oldstop_cancelled_28338129 and spool_oldstop_cancelled_28338129 while 28376919 was PENDING. Future fix (not in the running job's tree): Part 2 exits 14 unless gen__KHr_64.rc and gen__TGVL_64.rc are both 0.
