# 1-D lane LOG: g10 port + rerun of the losing cells and the high-q cells (spec HERM_1D_G10PORT_RERUN_spec.md v1)

5 Nov 2026. Opus 1-D lane. Read: the spec; HERMES_1D_COSTING_CONVENTION.md; HERMES_1D_JSON_SCHEMA.md;
G10_LOCK_AND_FULLRUN_spec.md; ml/hermes_1d_rerun/ (job, core, cases, scheme, tests, zip builder); integrators/sanaa/rhem2.py,
rhem3.py, integrators/base.py, integrators/linear/banded.py, solvers.py; results/hermes_1d_rerun_fetch/SUMMARY.md and
BEST_RUNS_EQUAL_ERROR.md; benchmark/high_q_throughout.py, benchmark/generalisation.py, ml/training/splits.py (HQ_CASES,
GEN_CASES); the 3-D g10 scheme (Stable_implicit_.../integrators/scheme/rhem3.py at 2e3e65c6).
Line numbers below are of the laptop tree = the pinned package of job 1904765 (721cff9d + working-tree rhem2.py sha256
45a5994e..., rhem3.py sha256 8ff1e020...; both files unchanged since 30 Oct, the zip was built 3 Nov).

## (a) Run list (ONE mseas job) -- REVISED 5 Nov after Sanaa's clarification

High-q set (part B) = exactly the (case, M) cells of mseas
/gdata/projects/ml_scope/Closure_modeling/Stable_linearily_implicit_ML_time_integrator/group_meeting_plots/ (listed read-only over
ssh BatchMode, ls / find -maxdepth 3, 5 Nov; manifest_group_meeting_plots_20261027_223518.csv; plot file names carry case, M, Nt
range). 31 cells (Buckley-Leverett default = the "dense step ladder" setting, one cell per M):
- NN2 generalisation cells: Buckley-Leverett T 0.25 M 256, 1024; cubic flux M 256, 1024; Fisher-KPP M 1024; Zeldovich M 256, 1024.
- High-q-throughout cells: two-front bistable Burgers M 256, 1024; the more diffusive one M 1024; Buckley-Leverett T 0.5 M 1024;
  Buckley-Leverett sharp fronts M 1024; steep Burgers shock M 512, 1024; Zeldovich r = 40 M 256.
- Full-T groups 1 and 5 selected high-q cells: transport with nonlinear diffusion n = 3 M 512, 1024, 2048; decaying sine Burgers
  n = 0 M 256, 512, 2048; decaying sine Burgers n = 1 M 256, 512, 1024, 2048 (NEW: not in the rerun); bistable Burgers r = 5,
  a = 1.35, eps = 0.04, kappa0 = 0.04, n = 1 at M 256, 512, 1024, 2048 (NEW); low-Mach heated gas n = 0.7 and n = 1, M 1024.
Part A = the 7 losing cells; all are high-q cells except Fisher-KPP M 256, which runs plain Picard only.
Traffic flow (F10) is NOT in the folder, so it is not run (the earlier draft of this list included it).

Delta-t ladders: the rerun job 1904765 ladders for every cell it ran (hermes_cases); the two NEW settings at the ladders of their
original g7 full-T runs (job 1904010, the plot file names): n = 1 sine Burgers Nt 16, 32, 64, 128, 256; bistable r = 5 Nt 128,
256, 512, 1024, 2048. These 8 NEW cells have no stored comparator runs (full new comparator ladders; F4 price tables at M 512 and
2048 measured in the job).

Arms (all: halves fallback dt/2 + dt/2, re-halved to depth <= 4, NO ramp):
- plain Picard, new rules (g10-1d): all 32 cells (parts A and B);
- Picard + NN2 (n2_v3_loop1, sha256 4d4b8858..., D_k stop, gate q_Phi > 0.2), new rules, NN2 ALSO INSIDE the halves pieces (Sanaa
  confirmed 5 Nov), with the relative piece stop (e_piece from the estimate) inside the pieces: the 31 high-q cells;
- (Picard + NN2 under g7 and the no-piece-net ablation: DROPPED, Sanaa 5 Nov. The net in the pieces is therefore part of the
  NN2 arm without an ablation; old-vs-new rules is reported for plain Picard only.)
- plain Picard, old rules g7: the stored rerun runs (not rerun; identity probe per cell).
Comparators: the same 8; stored runs reused; new points only where the exact search needs them.

## (b) Per-switch applicability for the 1-D solvers (decided from the code, before coding)

The 1-D solves: every E^-1 action is a DIRECT cyclic-banded LU solve. Back-end Banded (benchmark/protocols.py:37, the job sets
HOI_BACKEND=banded: ml/hermes_1d_rerun/submit_hermes_1d_rerun.sh:95); inv_op = partial fractions, one banded factor per pole
(integrators/linear/banded.py:153-191), factor = LAPACK gbtrf (banded.py:84), apply = gbtrs (banded.py:99). No tolerance, no
iteration, no initial guess. The scheme's tolerance hook itol() returns at once on this back-end: `if not hasattr(self.lin,
'tol'): return` (rhem3.py:595; Banded / KrylovRational have rtol, never tol: solvers.py:352).

1. FD J.f (with f(u) reused): APPLIES. Today every J.f is the exact complex-step tangent: Integrator._jvp -> p.jvp
   (integrators/base.py:155-157; equations/base.py:25-26, no 1-D family overrides jvp). Call sites: the pass map G
   (rhem3.py:618: f(u) then J(u) f(u)), the history / estimate J f (rhem2.py:145-149 _Jf_ft, used at rhem3.py:558, 1042), the
   first-step estimate (rhem3.py:695), the one-step member of the start and of the pieces (rhem2.py:182, 195). Port: switch
   jf = 'exact' | 'fd'; J(u) v ~ [f(u + eps v) - f(u)] / eps, eps = sqrt(eps_mach) (1 + |u|_2) / |v|_2, f(u) reused from the
   last f calls (identity cache, 4 entries) or from _fval's cache (_Jf_ft); ledger keys f_fd (priced as f), f_fd_base (cache
   miss, priced as f), fdnorm[n=M] x 2 (counted, priced as norm[n=M]), 2 axpy + 1 scale; n_f counts ordinary f only (3-D rule).
2. Relative piece stop, 1e-7 cap, e_ref fix: APPLIES. The halves pieces are RHEM2._one_step -> _one_step_solve, whose stop is
   min(1, rate) |D_k| <= start_tol (1 + |u^P|), start_tol = 1e-7 (rhem2.py:245, 271). Port: switch piece_stop = 'abs' | 'relative'
   (fallback pieces only; the start ramp keeps 'abs'): stop when F(q) |D_k| <= 0.1 e_piece AND min(1, q) |D_k| <= 1e-7 (1 + |u^P|),
   or the floor |D_k| <= 1e-9 (1 + |u^P|); q = min(0.98, rate) (pass 0: rate 1); e_piece = e_ref (h_piece / dt)^5; e_ref =
   min(the rejected attempt's estimate (the e_prev its stop rule used: rhem3.py:572, 701), the last accepted e_prev (dt/dt_acc)^5),
   else the run's last finite estimate, else the old 1e-7 rule (counted).
3. Quintic Hermite predictor, also after a fallback: APPLIES. pred = 'quintic' exists (rhem3.py:663) with the guard rational ->
   2 u_n - u_(n-1) -> u_n (rhem3.py:676-687). After a fallback e_prev = None (hermes_scheme.py fallback end; rhem2.py:396) and
   every e_prev-None step is forced rational (rhem3.py:653). Port: switch pred_after_fallback = 'rational' | 'free': the step
   after a fallback uses the quintic (with its guard); the first step after the START stays rational; the first-step estimate
   at the predictor is unchanged.
4. Inexact solves on passes k >= 1: DOES NOT APPLY. Every 1-D solve is a direct banded LU (above); there is no solve
   tolerance to loosen (itol is a no-op, rhem3.py:595). Not ported; recorded as 'n/a (direct banded solves)'.
5. Skip the full dt after a fallback (retry on the 4th step, or earlier when q_hat < 0.5): APPLIES. The fallback is
   hermes_scheme.RHEM3Halves._step_body. Port: switch skip_after_fallback = 'off' | 'on', 3-D rule: after a step that fell
   back, the next steps go straight to the halves until 3 were skipped (the 4th step after the fallback attempts the full dt)
   or q_hat = max over the top-level pieces of (dt / h_p) q_(p,1) < 0.5 (q_(p,1) = the piece's pass-1 rate; a failed piece, or
   one that stopped with an inadmissible end state, counts as q >= 1). A skipped step counts as a fallback (nsubfb), as in 3-D.
6. Warm start: DOES NOT APPLY (direct solves take no initial guess: gbtrs, banded.py:99). Not ported; recorded 'n/a'.
7. Estimate without the extra shifted solve: APPLIES. The accepted-step estimate is e = h |E^-1 EW_omega(X) alpha|, one E^-1
   action (rhem3.py:1073-1075; counted under the 1-D costing convention F1). Port: switch est_mode = 'sharp' | 'bound': e_prev =
   EW_omega(0) h |alpha|_2 (the record's e_bound, rhem3.py:1081), no E^-1. The first-step estimate is unchanged (3-D rule).

Extra switch (not a g10 change; it belongs to the NN2 arm): piece_net = 'off' | 'on' = the net in the halves pieces (3-D
substep_net): passes k >= 1 of a fallback piece, gate min(1, q_Phi) > 0.2 with q_Phi the 3-D piece secant, the v3 pass
features with u_n = the piece start, D_k = d_k + c_k, rate and stop on D_k, a non-finite D_k -> c_k = 0 (counted).

Every switch defaults to today's g7 behaviour. Implementation: a subclass of the rerun's RHEM3Halves; _step_core and
_one_step_solve are the PINNED sources with exact, asserted text patches (each patched line keeps the default arithmetic
when its switch is off; _step_core keeps its file name and line numbers, so the ledger's bookkeeping kinds by call site are
unchanged). Tests show bit identity to g7 at the defaults (counters, ledger, bookkeeping kinds, error at T).

## Decisions and deviations
- Costing: hermes_1d_v1 unchanged (counts x the (family, M) price tables, start excluded with its own column, features and
  bookkeeping excluded, estimates counted, nets at arithmetic price). Price tables copied from job 1904765 (measured there on
  ibfdr-compute-0-2); the F4 tables at M 512 and 2048 (new cells) are measured in this job on its own ibfdr-compute node. The new keys are aliases:
  f_fd, f_fd_base = price of f; fdnorm[n=M] = price of norm[n=M] (no new measurement).
- Rule-set field: rows and case carry rule_set ('g10-1d' or 'g7') and the full switch dict.

## Stored competitor runs of every cell (5 Nov, after Sanaa: "all cases in group_meeting_plots/ have competitor runs")
Traced read-only on mseas (ssh BatchMode, ls / find -maxdepth <= 3 / head):
- The 24 cells the rerun ran: job 1904765's full run records (runs/<case>/<comparator>/Nt*.json, both norms, ledger counts,
  start snapshot, ibfdr node, same refcache references) are copied and reused as before (seed stage).
- The 8 cells it did not run (sine Burgers n = 1, bistable r = 5, M 256-2048): the full-T comparator campaign rows,
  D/data/comparators/testing/csv/rows/T1/ (M 256) and T1hiM/ (M 512-2048), one csv per run, label
  <physics_label>__N<M>_Nt<N>_t<T>__<scheme>.csv: 7-14 doubling rungs per comparator (bistable M 1024 / 2048: no ARK3-NI rows).
  Compatibility, from the rows themselves:
  * reference: Radau rtol 1e-12, ref_path data/benchmark/references/<same file name as refcache>, ref_hash per row: SAME
    reference (the job installs it from that folder and imports a row only when ref_hash matches);
  * T: 1 (sine) and 5 (bistable), the same as the job's equations (checked per row);
  * errors: L2 only (column err); NO max-norm error;
  * costs: T1hiM rows have exact ledger counts (json/ledger/T1hiM/ledger_*.json, start as its own component) priced on the
    Step1 shared tables; T1 (M 256) rows have no ledger sidecar (older format); all rows were run on ibamd-compute nodes
    (AMD EPYC), wall single run (warmup0_median1), not this job's node type or wall rule;
  * flags: stable / rejected_regime / fail present.
  Decision: the rows are imported as L2 search probes only (stage rows): the doubling ladder and the L2 bisections read
  them; a row is rerun on this node (and replaced) whenever the max norm or a timed run is needed, so every reported pair
  (N*, N* - 1) is a fresh timed run in both norms under this job's costing; unreplaced rows are never priced or shown as
  rows. Per (cell, comparator) the smallest stored row is rerun first and must reproduce its L2 error to 1e-6 relative and
  its stability flag, else that unit's rows are set aside (*.rowrejected) and it searches fresh.

## 5 Nov: job 1906225 stopped in the refs stage (exit 1); fix g10_refshim.py
- Symptom: refs [29-32/32] FAIL F4_bistable_r5__M256/512/1024/2048: "reference cache ... does not match the equation in ['spec']".
- Cause: the four references were copied from the bundle cache D/data/benchmark/references (--ref-src, built 20-22 Oct). Commit
  62fea34c (26 Oct) added ic / fw (defaults: u0, f, label unchanged) to BistableBurgers1D; equation_spec writes every argument,
  so the expected spec gained 'ic=perturbation,fw=0.25'. Same class as job 1904703 (30 Oct).
- Fix: the 30 Oct option-A shim (ml/nn3_1d_online_vs_plain/online_core.RefSpecShim) ported verbatim as g10_refshim.py, installed
  in the parent before any refcache.install and in every pool worker. Accepts ONLY the default ic/fw spec difference for F4;
  every other meta field still compared; uses logged to <work>/ref_spec_shim/uses_<pid>.jsonl; refcache/burgers/protocols
  sha-pinned in preflight (same 721cff9d blobs as the 30 Oct pins). The old caches are kept on purpose: they are the references
  the stored full-T comparator rows carry (rows stage checks ref_hash). Machine checks: test_refs_stage_accepts_old_spec_F4_cache,
  test_refshim_pins_match_the_tree (26 laptop tests pass).
- Resubmit: the manifest changed, so the job starts a new run folder (seed ~12 min and refs ~1 min are redone); the dead run
  folder run_2026-11-05_2221_rules_g10-1d can be removed later.
