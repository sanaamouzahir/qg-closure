# Faster-scheme campaign (3-D): decision log

Spec: experiments/S5_3d/spec/FASTER_SCHEME_CAMPAIGN_spec.md v1 (binding). Plan of the first job: PLAN.md. Code worktree:
scratchpad/wt_fs (branch faster-scheme-20261105, off a6355ac9 = the tip of g10-fullrun-20261104, the tree of job
27911326). Laptop python through `subst W:` (Windows MAX_PATH: the P3 case paths are too long from the scratchpad).

## D0. Orientation (5 Nov)
- Read: the spec; G10_LOCK_AND_FULLRUN_spec v1; g10_fullrun/run_g10/md/G10_FULLRUN.md (job 27911326);
  halves_fd_relstop/DIAG_error_floor_20261103.md and RESULTS_hff_20261104.md (job 27843588); beat_ark3_night/RESULTS_bn.md
  (job 27859760); docs/LAB_DOCTRINE.md; the g10 code (g10.py, g10_report.py, g10_stages.sh, g10.slurm, g10_stamp.py),
  hfa.py (ARMS, arms, ark3, _install_log, make_refgen, wire_case), hfr.compare_rows, rhem3 (_step_1d, _onestep_1d,
  _onestep_1d_solve, _skip_decide, piece log), the RHS adapter (rhs/jaxfluids_heat.py) and the 3-D context (ctx16.py:
  UPWIND5 reconstruction, positivity limiters on; numerical_setup: HLLC with Einfeldt speeds).
- Laptop read of the fetched job-27911326 json (no compute; scratchpad/fs_ana/waste2.py, leafcost.py): PLAN §0. The full
  step is rejected by the contraction test in every recorded case (never by the estimate); switch 5's retry predictor
  (pass-1 rate) is 5-10x too low, the piece's largest rate predicts the attempt's rate to ~10 %; failed pieces burn
  12-77 % of the E^-1 actions at dt/h_RK3 >= 40; kept pieces cost ~2x per unit time when their largest rate is > 0.7.
  The Newton-Krylov full step is excluded by the earlier pilot (job 26653878: 2.5-6.6x RK3).
- Lever-2 hypothesis to test (not a conclusion): the JAX-Fluids flux (HLLC + Einfeldt speeds) is only piecewise smooth
  (a derivative jump where the contact speed / the face-normal velocity changes sign). The local error of any one-step
  method over a step that contains such a switch is O(h^2) in that cell, so the global order -> 2 once the smooth
  truncation is small. It is consistent with p ~ 2 at L = 0, with exact history and in both members (job 27859760), with
  ARK3 still showing ~2.8 (its smooth h^3 error is larger), and with ARK3's own rho w order dropping to 1.74 at its
  smallest KH errors. The probes of PLAN §1 D2 test it; nothing is claimed before they run.

## D1. The rhem3 switches (lever 3), defaults bit-identical
- `skip_qhat` 'pass1' (default = today) | 'max': q_hat from EVERY piece of the fallback (any depth), (dt/h_p) x the
  piece's largest pass rate; a failed piece / an inadmissible end state counts max(1, rates); threshold SKIP_QHAT 0.5
  and the SKIP_M-th-step retry unchanged.
- `piece_size` 'halves' (default) | 'rate': the fallback starts at 2^d equal pieces of dt/2^d, d = size_select(q_full)
  = the smallest d in 1..3 with q_full / 2^d <= SIZE_Q = 0.6 (q_full = the previous fallback's 'max' q_hat; d = 1 before
  the first fallback and when no rate exists). The top pieces start at halving depth d - 1, so the nested halving keeps
  the same smallest piece dt/32. SIZE_Q = 0.6 is read off PLAN §0.4 (cheapest band of kept pieces).
- Mechanics: one list `_fb_rmax` (h, largest rate) filled only when a switch is on (None otherwise: the default path
  never touches it); `_ptop` = the depth of the top pieces (0 unless 'rate'), replacing the four `depth == 0` /
  `_pdepth == 0` top-piece tests (identical at 0). Record keys q_full_pred / piece_size_d / piece_size_d_next only when a
  switch is on.
- Neither switch is a preset key: an arm sets it on top of preset 'g10'; g10 itself is unchanged.

## D2. Driver fs.py (reuse hfa / hfr / bn / g10; new code = arms, the audit, import, identity, probes)
- Arms registered into hfa.ARMS at import: fs_audit_plain, fs_{rq,rs,rqrs,eta,pth}_{plain,net}; every arm = preset g10
  + its switch (lever 4: inexact_eta 0.3, piece_theta 0.3 are existing floor knobs). The job runs rq / rs / rqrs plain
  and net (14ac168d), eta / pth plain only.
- Audit (record only, unpriced): wraps the scheme's step and _piece_rec AFTER hfa's _install_log; the exact flow by the
  reference's own RK3 step (rk3.make_rk3 on case.prob._f, uncounted) in equal sub-steps <= h_RK3/2 from each object's
  start state; errors rel l2 / scheme norm / per field; the first 2 objects per run also at h_RK3/4 (the audit's own
  check). Written into hfa's per-step entry ('audit'), dropped before any identity compare.
- Identity: the audit arm at every rung is compared with job 27911326's g10 plain row of the same rung (the report
  checks errors and cost bit-equal at every rung); the GATE is KH N 65 / TGV N 50 for the audit arm AND for g10 + net
  14ac168d rerun on this tree (fs.judge = hfr.compare_rows + errors bit-equal + switches equal; the new options must be
  at their defaults).
- Import: byte-identical copies of job 27911326's reference records, ARK3 runs (cold + warm: 614 on the laptop copy),
  the g10 plain + net 14ac168d rows (15 each) and their 4 x 15 match records. The searches of this job's rows mostly hit
  that cache.
- Probes (lever 2): one-step order audit (formula from exact history, member alone; tight numerics: exact J.f, floors
  1e-14, solves 1e-13, theta 0.001) at c0 = 300 / 900 / 1500, dt/h_RK3 = 1, 2, 4, 8 (16 would pass the member's
  contraction limit: job 27843588 arm D broke at 12.5); the kink mask; the smoothness probe of f(u_ref(t)); the census.
  (Superseded by D4: c0 = 100 / 200 / 300, ff_A2 numerics.)
- Report fs_report.py: per (case, dt) tables of PLAN §4; checks (preset record + locked knobs except the arm's own
  switch, the new options at their defaults outside their arm, costs priced, exact N* error <= ours, completeness,
  identity, this job's rows from the identity tree, imported controls from job 27911326, the audit check <= 5 %).

## D3. Tests (laptop, one python process, numpy toys): test_fs.py 8 / 8 pass
(1) defaults bit-identical to a6355ac9 (5 toy marches incl. forced fallbacks; 'rate' pinned to d = 1 = halves bit for
bit); (2) skip_qhat 'max' recomputed from the piece log on 21 fallbacks, 'pass1' = today's rule; (3) piece_size 'rate':
size rule table, 2^d top pieces of dt/2^d, d seen {1, 2}, smallest >= dt/32; (4) the audit is bit-identical-invisible on
the toy (states, counters, ledger) and records every step / kept piece, flow check ~1e-9; (5) identity rule on the real
KH N 65 plain row (PASS with the record keys; 4 / 4 perturbations FAIL); (6) import of the laptop copy (766 items,
idempotent) + report (headline 13099 + start 297 = job 27911326's KH N 100 plain; pairs 1; missing / perturbed rows
flagged); (7) nnj-first import order (AST); (8) 63 slurm gates match and exist, bash -n.
- Not restamped: g10.slurm / bn.slurm / hfr.slurm / hff.slurm / hfa.slurm gate rhem3 and would now refuse to run from
  this tree. Those jobs are finished; refusing is the safe behaviour. Only fs.slurm runs from this tree.

## D4. Fresh-context review (Opus subagent, read-only) and fixes
Verified by the reviewer: rhem3 bit-identical at the defaults (_fb_rmax None, _ptop 0 and reset in finally); 'max' /
'rate' as documented; the audit uncounted and reading the arrays before hfa's harvest; judge() without a false PASS;
import byte-identical; Slurm settings, identity GATE (exit 7), 63 gates. Findings and actions:
1. CRITICAL probes would crash: past the stored base (c_base KH 400, TGV 600) only the 100-grid extension files exist,
   so gen(1501) is None. FIXED: c0 = 100 / 200 / 300 (c0 + 24 <= 400), every state checked, a skip recorded; the mask
   span stepped forward at h/4 from one stored state (no per-state reload).
2. MAJOR the audit divided own-norm estimates by a reference-scaled norm. FIXED: err_rec also records the run's own
   norm (case.prob.norm, uncounted, fixed u0 weights); R2 / R3 use it (the norm used is listed per row).
3. MAJOR the kink verdict lacked the smoothness AND clause. FIXED: per-entry slopes inside / outside the mask; verdict =
   order rule AND smooth rule (> half of the large entries in the mask with slope < 2, and more than outside).
4. MAJOR an exception inside the audit could fail a piece (it runs inside rhem3's try) and change the run. FIXED: both
   audit bodies guarded; the error string recorded, counted.
5. MAJOR R2 mixes history errors. FIXED: each step tagged history_clean (the two previous steps did not fall back);
   R2 on clean steps (all steps also listed); named a one-step defect in the record.
6. MINOR per-rung audit identity used only errors and cost. FIXED: fs.judge on every rung in the report.
7. FIXED formula probes that fell back excluded from the slopes. 8. FIXED inadmissible (not ok) pieces skipped in R3.
9. FIXED R4 uses every attempt's largest rate (kept and rejected). 10. STATED in PLAN: only the last rejected attempt
   of a step gets a flow. 11. FIXED probe numerics = ff_A2 (1e-12, proven). 12. FIXED one mask per c0.
13. NOT changed: rhem3 sizecnt is not in the row; the per-step d is (steps_detail[].fs.piece_size_d, histogram in the
   report). 14. FIXED census labels. 15. FIXED PLAN smoothness span (c0 ... c0 + 12). 16. FIXED test (3) also forces
   d = 3. 17. FIXED piece_size 'rate' asserts piece_start 'auto'. 18. FIXED the waste column is 'rejected full
   attempts'. 19. FIXED R1 from the structured attempt reason.
Re-run: test_fs 8 / 8 (d seen 1, 2, 3); a numpy check of face_flip_mask / masked_err / smooth_cells (2 flipped faces x
64, mask cells 0, 3, 4, 7, in-mask share 0.2 = 1 of 5 fields); fs.slurm restamped (63 gates).

## D5. Commit e1f4c70c, deploy, dry run STOPPED (gate) -> stamp fix
- Commit e1f4c70c (path-limited: rhem3.py + faster_scheme/), pushed (new branch, no force). Deployed with
  deploy.sh's payload sent ONLY through ~/.claude/orcd_safe.sh (scratchpad copy of deploy.sh, last line changed):
  DEPLOY OK 365 files into ~/s5_trees/e1f4c70c.
- Dry run rc 4: the gate of halves_fullT_vs_ark3/code/hfa_mainchain.sha256 (and hfa_mainall.sha256) was stamped from
  the laptop working copies, which carry CRLF (autocrlf); the deployed committed bytes are LF. The same class as the
  4 Nov g10 lesson (second occurrence -> machine fix): fs_stamp.sha now hashes `git show HEAD:<file>` whenever the
  working copy equals HEAD up to line endings. The two gates now read 54d6cc1e / 0b62649b, the values g10.slurm used.
  Nothing was submitted.

## D6. Commit bbeb2f75 deployed and dry run PASS; NOT submitted (queue cap)
- Deployed bbeb2f75 to ~/s5_trees/bbeb2f75 (safe wrapper only). Dry run (DRYRUN=1, login node): 63 sha gates, the
  main-tree chain, the net 14ac168d, every read-only input, import walk PASS (jax imported False, no backend), rhem3
  switches at their defaults, import inventory 766 items (2 references, 614 ARK3 runs, 30 control rows, 120 matches);
  stages listed in order, rc 0.
- squeue at 12:29 EST: 2 of our jobs already queued (27993364 lowq_g10, 27994778 lrf_videos, both PENDING; at 11:5x
  the queue was empty). The cap is 2, so this job was NOT submitted. To submit when a slot frees:
    T=$HOME/s5_trees/bbeb2f75/Stable_implicit_ML_augmented_time_integration_scheme
    mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/faster_scheme/run_fs1/log
    cd $T/experiments/S5_3d/faster_scheme && sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=$T fs.slurm
  Expected run time ~6.5-7.5 GPU-h (one 11:55 slot; requeue + resume beyond).
