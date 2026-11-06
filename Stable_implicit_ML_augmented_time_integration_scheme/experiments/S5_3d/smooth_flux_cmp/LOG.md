# smooth_flux_cmp — decision log (coder, 5 Nov 2026)

Order (coordinator, 5 Nov): prepare the next big 3-D job, to be submitted ONLY if the order confirmation job 28025536
(ol2) is clean. The fourth-order comparator job (spec experiments/S5_3d/spec/FOURTH_ORDER_COMPARATORS_spec.md v2 +
corrections; fourth_order_cmp/, commit ee0add92) rerun with EVERY method and EVERY reference on the smooth flux.
Worktree scratchpad/wt_sfc, branch smooth-flux-cmp-20261105, off 1b4c32b3 (the fourth-order-cmp tip).

## D0. Why
The order lane (order_loss/RESULTS_ol1.md, job 28022370): the production HLLC flux switches branch at velocity sign
changes, so f is not differentiable along the trajectory and every high-order time scheme falls to order ≈ 2. The
smooth flux F = ½(F_L + F_R) − ½α₀(U_R − U_L), α₀ frozen, restores ≈ 5 (formula) and ≈ 4 (member). Job 27911326's
rows (production flux) cannot be reused: nothing is imported here.

## D1. Scope (as ordered)
- All 5 cases: KH (KHr_64, 8 rungs), TGV (TGVL_64, 7 rungs), window 2000 h_RK3; hot bump (HOT_64, 6 rungs, 6200), strong
  heater (H1_64, 5 rungs, 3393), weak heater (Q1a_64, 2 rungs, 1010). Δt = window·h_RK3/N, the spec's Δt (plan check).
- Our arms (g10 preset, halves): plain Picard on every case; + in-loop NN2 66884ca4 and NN2 14ac168d on KH / TGV.
- Competitors: RK3, RK4 (stability limit by exact pair, then searches), ARK3 cold / warm, ARK4 cold / warm; exact integer
  searches keyed by each arm row's error, both norms, cheapest-qualifying check, start excluded (own column), every
  record, the last field of every run (pool). All of foc.py / hfa.py's machinery, unchanged and sha-gated.

## D2. The smooth flux and α₀ (sfc.py)
- Patch = ol.py's install_smooth_flux (commit c336b1a2) with α₀ GIVEN: the instance's single-phase Riemann solve →
  central + ½α₀(U_R − U_L); jax.clear_caches() so f, J v and the nested tangent retrace through it. The ref stage
  verifies the patch (f, J v, hvp change; finite).
- α₀ per case = max over the STORED production-flux reference states of the window (c 0 … T; ≤ 64 states, evenly in c:
  KH / TGV from the E31 base + the window-2000 extension, low q from the E31 folders) of max over cells of
  (max_d |v_d| + c_sound): the global Lax–Friedrichs (Rusanov) bound over the whole window. ol froze α₀ at the window's
  first state; over windows of 1000–6200 h_RK3 the heaters raise c_sound, so the window maximum is taken. The live max
  wave speed of the smooth reference / α₀ is recorded at every grid point (> 1 is a report note).
- ONE α₀ per case for every method and the reference: written in the reference record; every process installs that
  number and proves it by |f(u0)| and |J f| at the start vs the record (rel diff ≤ 1e-12; stock vs smooth differ by
  17–31 %); every row carries row['smooth_flux'] (α₀ repr, record sha256, start sha256); the report fails on any row
  without the case's tag.

## D3. Start state
Default as ordered: the stored u0 (c 0) + 48 h_RK3 of RK3 at h_RK3/4 under the smooth flux (ol2's lead 48 h: the
switch-on transient, f jumps by 17–31 % at the switch; ol1 showed local-order checks contaminated AT the switch and clean
16 h later). The warmed state is u0 of every method and c 0 of the reference; t0 += 48 h_RK3 (f is autonomous:
Prob3D.f ignores t). 48 h_RK3 in every case: h_RK3 is the case's acoustic-limited step, the transient's own scale.
Windows and ladders unchanged. The norm weights of the problem stay those of the stored u0 (one fixed norm per case).

## D4. References (in the job)
RK3 (integrators/baseline/rk3.make_rk3, the reference step of every earlier job) at h_RK3/4 from the warmed start over
the window, saved every 100 h_RK3 + T on the pool (WORK). Self-convergence as the order job (ol.py: |fine − finer|/7):
RK3 at h/8 AND h/2 from the same start; |h4 − h8|, |h2 − h4| at every grid point, both norms; observed order
p = log2(|h2 − h4|/|h4 − h8|) at T must lie in [2.5, 3.5] (or |h4 − h8| < 1e-13: round-off) else FLAG (recorded, the
case goes on, the report fails the check). Richardson error of the reference (8/7)|h4 − h8| recorded. The record is in
hfa's format (c_base 0, base folder = the start file only, extension = hfa.ref_dir(WORK, case)), so hfa.wire_case /
Ref / the error grid / foc's floor exclusion (10 × |h4 − h8|) work unchanged; case.err_ref returns the in-job |h4 − h8|.

## D5. Gates
- Stock identity GATE (tree proof, production flux, foc.py identity unchanged, separate out run_sfc/stock_gate): job
  27564772's g7 plain strong-heater N 8 and job 27818706's arm 4 at KH N 65 / TGV N 50, bit for bit. Any mismatch →
  no smooth arm or comparator runs (rc 7, STOPPED_IDENTITY.txt).
- sha gates: 72 files (this study + every file foc.slurm gates), the main-tree chain, both nets, the read-only inputs.

## D6. Job layout
sfc_stages.sh: one dependency-aware pool, ≤ 4 processes (mem fraction 0.22 each): 3 gates FIRST, 5 references (each
waits for every gate PASS), 9 arm ladders (each waits for its case's reference), 30 comparator tasks (each waits for every arm ladder of its case;
longest first: HOT / H1 explicit, KH / TGV ARK3 cold, …). Then report → retime alone (one rung per case and method, 39
runs) → report final. Resumable at run level (every finished reference / row / search skipped). Two 6-h segments on
mit_preemptable (job 2 = the same script, --dependency=afterany:job 1; --requeue for pre-emption; no self-requeue).
Pool test (fake interpreter, 47 tasks): dependencies respected, 4 concurrent, all rc 0.

## D7. Estimate (walls of jobs 27911326 / 27564772 and foc's estimate; not measured on the smooth flux)
references ≈ 1.1 GPU-h (RK3 19 ms/step: HOT 87k steps ≈ 28 min, H1 15, KH / TGV 9 each, Q1a 5); gates 0.1; arms ≈ 2
(KH / TGV 6 ladders ≈ 1.2, low q ≈ 0.7); KH / TGV ARK3 cold + warm ≈ 5, ARK4 ≈ 5, RK3 / RK4 ≈ 3; low q ≈ 11–16; retime
≈ 1.5. Total ≈ 30 GPU-h of single-process work (range 25–38). At 4 processes on one L40S (2.5–3× throughput) the wall
is ≈ 10–13 h: two 6-h segments (12 L40S-hours billed); if a tail remains, a third submission of the same command
resumes it. Critical path: the hot-bump / strong-heater explicit searches (≈ 1.5–3 h each).

## D8. Known limits (recorded, not fixed)
- Prices: the locked L40S unit prices are those of the production f; the smooth f's own wall is recorded per case
  (ratio smooth / stock, shared GPU) and never used as a price.
- The NN2 nets were trained on production-flux data; on the smooth flux they see shifted inputs (run as ordered).
- hfa.search's probe guesses assume order 3 (foc D6 item 6): a non-closed search is reported as non-exact, never
  interpolated.

## D9. Tests (laptop, ONE python process, numpy only): test_sfc.py ALL OK
(1) no jax at import, plan = spec Δt, grid; (2) wave speed by hand, non-positive pressure raises, α₀ samples evenly in c
with c 0 and T; (3) the LF formula exact; (4) install on a 1-D upwind-5 Burgers toy with a switching Riemann solve
(f changes, second install refused); (5) the reference triple on the toy: RK3 order 3.00 PASS, an order-1 step FLAG;
(6) apply: u0 / t0 swapped, tag, err_ref from the record; refused on another stock t0, another α₀ (fingerprint), a record
fingerprinted on the production flux, a changed start file; (7) row tag, report checks (untagged ARK3 run and another-α₀
row fail, FLAG reference fails, live wave > α₀ is a note), md rewrite. Static: py_compile, bash -n, local DRYRUN of the
stages (119 commands), the fake-interpreter pool run, sfc_stamp 72 gates, 0 CR bytes.

## D10. Fresh-context review (subagent, read-only; it traced every command path's patch chain): no CRITICAL
Confirmed: every path (arms, ark3, cmp, retime arm / comparator) builds the smooth case; case.err / ref_state / err_ref
all read the in-job reference; the record is hfa-compatible; clear_caches drops the pre-patch traces (kcache = heat-only
kernels); the fingerprint refuses rather than passes; order formula and 8/7 correct; no pool deadlock. Fixes:
1. MAJOR, the gate did not cover all smooth compute (references started before the gates; retime ran without a gate
   check; a complete reference of another commit was reused). FIXED: gates first, every reference waits for all gates
   PASS, retime only after the gates pass, a reference record of another code commit is refused (ref and every load).
2. MINOR, the live-wave record could raise on p ≤ 0 and kill a reference. FIXED (None).
3. MINOR, the 2/4/8 triple assumed. FIXED: asserted.
4. MINOR, retime runs were not tag-checked. FIXED: both retime folders in the report's check.
5. MINOR, rows carried hfa's E31 reference key. FIXED: replaced by the smooth record's identity.
6. MINOR, live wave / α₀ > 1 only a note. FIXED: > 1.1 is a check failure, (1, 1.1] a note.
7. MINOR, task logs truncated per segment. FIXED: appended.
8. MINOR, own-error norm Norm(h8)(h4 − h8) vs err_T's Norm(ref)(u − ref). KEPT: hfa.ref's own convention (every
   earlier job's floor used it); the scale difference is second order.
9. Norm weights of the stored u0: kept, now stated in the md.
Re-run: test_sfc ALL OK (29 checks), pool test, restamped.

## D11. Commit, deploy, dry run (5 Nov) — NOT submitted
- Commit 67a570ea (path-limited, 7 files, no Claude lines), pushed without force to origin/smooth-flux-cmp-20261105;
  sfc_stamp --check: 72 gates ok; 0 CR bytes.
- Deploy (deploy.sh with the send through orcd_safe.sh only) to s5_trees/67a570ea: DEPLOY OK 381 files.
- Login-node dry run (DRYRUN=1, venv python, through orcd_safe.sh): 75 sha gates ok, main-tree chain 21 ok, both net
  manifests ok, stored references (HOT 134 / H1 47 / Q1a 51 h4 files incl. c 0 and T; KH base 401 + 16 extension, TGV
  601 + 14, both reaching 2000), the 3 gate rows, the 5 L40S price tables, plan = spec Δt, import walk PASS (0 unlisted
  / 0 changed), g10 preset + RK4 / ARK4 + sfc / sfc_report import without jax, 119 stage commands printed, rc 0.
- Order-confirmation job 28025536 (ol2): COMPLETED, exit 0 (sacct); its verdict is the coordinator's to read.
- Commands (job 2 resumes whatever job 1 leaves):

      mkdir -p $HOME/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/smooth_flux_cmp/run_sfc/log
      cd $HOME/s5_trees/67a570ea/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/smooth_flux_cmp
      J1=$(sbatch --parsable --exclude=node3006 --export=ALL,S5_CODE_ROOT=$HOME/s5_trees/67a570ea/Stable_implicit_ML_augmented_time_integration_scheme sfc.slurm)
      sbatch --exclude=node3006 --dependency=afterany:$J1 --export=ALL,S5_CODE_ROOT=$HOME/s5_trees/67a570ea/Stable_implicit_ML_augmented_time_integration_scheme sfc.slurm

## D12. Q15 flux decision after the cause-test job 28030008 (ol3), 5 Nov late (3-D lane, Sanaa away): SUPERSEDES D2's flux
Job 28030008 ended FAILED rc 1 after 27 min: 15 of 17 processes rc 0; H1 fix and Q1a fix crashed (limiters off gives a
non-finite f at their first state, so the lfsoft install check refused). CAUSES.md printed NO VERDICT wherever the 2e-11
floor left fewer than 3 usable points (a rule-design STOP, as in ol1 / ol2). I READ THE PAIR ORDERS MYSELF from the json
(scheme norm, Δt/h 2→4, 4→8; laptop copy order_loss/run_ol3/):
- KH, live Rusanov max(|u|+c) (lflive): formula 2.13 / 1.99, member 2.03 / 2.01, which matches the production flux in
  ol2 (2.07). So the abs / max kink IS the cap, not something HLLC-specific. Confirmed.
- KH, smooth local speed (lfsoft): formula 4.93 / 5.03, member 4.08 / 3.99 (LS 4.04).
- TGV, lfsoft: formula 4.69 / 5.05, member 3.19 / 4.24. Three-point LS: formula 4.87, member 3.71.
  The Δt/h 2 errors (5.1e-13 / 5.4e-12) sit below the floor; the floor control moves them by 10 %. Clean pairs (4→8):
  formula 5.05, member 4.24.
- Q15 rule (formula ≥ 4.5 and member ≥ 3.5 on KH and TGV): MET at the clean pair, and also under every reading
  (lowest: TGV formula 4.69, member LS 3.71). ADOPTED: the smooth local wave speed replaces the frozen-α₀ flux for
  every method and the reference, in all 5 cases.
- Heaters (Sanaa's correction: ol3 decides). The limiters fire on 289 / 289 states from c 100 (interpolation-limited
  faces: max 10608 on the strong heater, 3936 on the weak heater; flux-limiter sum 0). Stock formula orders 0.74 / 1.91
  (strong) and -0.10 / 1.91 (weak), RK3 errors non-monotone. Limiters OFF: f is NON-FINITE at the first state (NaN) on
  both heaters, so they are not admissible and the fix arm could not run. So the limiters stay ON for the strong and weak
  heater. The cause is limiter-shaped: they fire everywhere, and the cap stays near order 1-2. But there is no
  limiter-free admissible variant, so a smooth positivity treatment would be needed: Sanaa's call. The hot bump: no
  limiter fires (0 / 289); stock = limiters off = fix to 3 digits; usable pairs formula 5.04, member 4.05 / 3.70. No cap
  in this window, limiters left as production.
- Other causes EXCLUDED: heater source frozen within a step (bitwise equal at the stage times), dt-dependence (0),
  float32 (none in f or J v), boundary (shift-equivariant to 2e-18), explicit t (0).
Change (minimal): sfc.py soft_flux = ol3 install_flux 'lfsoft' (d = 0.1 × mean c at the stored u0, frozen, in the
record; α₀ kept as a record only). Fingerprint and tags now key on d (d_repr + record sha256). A frozen-α₀ record is
refused. In the report, live wave / α₀ is a note only (the dissipation is local). Tests: toy is now a 5-component
upwind-5 Euler; test_sfc ALL OK (33 checks; run with the main tree's untracked E19_split_order/code on PYTHONPATH).
Fresh-context review (closure-reviewer): no CRITICAL / MAJOR. MINOR 1 fixed (a record missing the "d" key is now
Refused, not KeyError). MINOR 2 is old and cosmetic (inner pipes in the md header).

## D13. BOTH flux variants run (Sanaa's later Q15 change), submitted 5 Nov 19:39 EST
- Sanaa changed Q15: run the frozen-α₀ flux AND the smooth-speed flux as separate arms, each with its own references.
  Neither is inadmissible: frozen α₀ is finite with order 5.0 / 4.0 (ol2); smooth speed is finite on KH / TGV / hot bump
  (ol3). D12's "replaces" is therefore read as "added beside".
- Other ol3 causes: only the heater limiters are confirmed-shaped. They have no admissible limiter-off variant (f is
  NaN), so there is no safe fix and the limiters stay ON in both variants. Every other cause is excluded, so there are
  no further fixes.
- Frozen α₀: tree s5_trees/67a570ea (D11, unchanged), OUT run_sfc, WORK/lastfield pool run_sfc: jobs 28034451 →
  28034452 (-J sfc_lf, afterany).
- Smooth speed: commit 2ad0550d, deployed (DEPLOY OK 381 files, sent through orcd_safe.sh) to s5_trees/2ad0550d.
  Login-node dry run rc 0 with SFC_OUT=run_sfc_soft, SFC_WORK / FOC_LASTFIELD = pool .../run_sfc_soft (80 sha ok,
  main-tree chain 21 ok, import walk PASS). Jobs 28034453 → 28034454 (-J sfc_soft, afterany).
- The two chains share no written path (the stock gate's out is under each OUT; the kernel cache is in memory). They
  share only the read-only inputs.
