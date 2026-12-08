# beat_ark3_night — decision log (night lead, 4 Nov 2026)

Spec: experiments/S5_3d/spec/BEAT_ARK3_NIGHT_20261104_spec.md v1. Code worktree:
scratchpad/wt_night (branch beat-ark3-night-20261104, off afd2d2dc). Long Windows paths: the worktree is reached
through `subst W:` for python (MAX_PATH; git itself is fine).

## D0. Orientation (before the R files)
- Read: the spec, RESULTS_hfr_20261103.md, DIAG_error_floor_20261103.md, EINV_BREAKDOWN_20261103.md, hfa.py,
  hfr_stages.sh, hff.slurm, deploy.sh, rhem3.py (options, _step_1d, pieces, start ramp, _passes_g7, einv/solve),
  rhs/jaxfluids_heat.py (L3D: energy-row MG-GMRES, variable conductivity).
- Job 27843588 (floor fix) is RUNNING, but stages C, A1/A2/A3 (window 400), D and B (window 400) are FINISHED. Their rows
  were fetched (data only) into the scratchpad (hff_fetch/) and priced on the laptop with the L40S tables of job
  27564772 (cost3d.cost_fields; the retrained net's key priced at the old net's arithmetic price, 0.08 f — the net is
  0.3–0.4 % of the cost; FD f keys as f; fdnorm as norm). Start ramp = ledger component 'start' (sticky), priced apart.
  Scratch table: scratchpad/tools/hff_priced.txt. Used in PLAN.md as "existing counts".

## D1. Supervisor question: a structural lever (acoustics into L)
Checked the repo (E18, E28, E29_acoustic_factor_3D, memory heat-then-acoustic-roadmap, E27 GATE_STATUS):
- There is NO acoustic-implicit L for rhem3 that can be switched on. The E28/E29 "acoustic factor" is a PRECONDITIONER
  (product / Doppler / coupled A_lin forms, GCRO(10)) for the Newton–Krylov solve of a different scheme lane (the
  implicit-slope E-scheme). rhem3's E⁻¹ is the energy-row shifted solve of the conduction Jacobian only
  (rhs/jaxfluids_heat.L3D); putting acoustics in L means: L = the full linearised Euler + conduction Jacobian, both
  shifted solves (real and complex) become non-symmetric 5-field Krylov solves needing that acoustic preconditioner,
  a new price row, and new weights checks (the rational weights are applied to a non-normal L).
- E29's own GPU ladder (TGV 128³, 10 Oct): at acoustic CFL 1.4 the heat-only solve is not acoustic-limited; the
  acoustic factor saves 21 % raw f but costs +32 % wall. Its laptop ladder: past acoustic CFL ≈ 3 the error saturates at
  the acoustic content (≈1.4 % velocity, dilatational) for ANY implicit scheme. So the acoustic-implicit step advantage
  exists only above CFL ≈ 3, where the error is ≥ 1e-3 relative — far above the 1e-8–1e-10 regime where order 5 can win.
- Fairness: an acoustic-implicit rhem3 would have to be compared against an ARK3 whose implicit part also holds the
  acoustics (then ARK3 is fully implicit, needs the same preconditioner, and loses its explicit-stage cheapness); and
  against the IMEX ARK3 as today.
- DECISION: not built tonight. Scoped honestly in PLAN.md as a later job (estimated 2–4 days of code + a pricing job),
  with the E29 evidence that it pays only at CFL > 3 (error ≥ 1e-3). Tonight's primary route = low error with kept
  full steps (levers 1 + 5 + 2), per R1.

## D2. R1 and R3 read (00:25–00:50)
- R1: no step advantage in 3-D (acoustics explicit in both); break-even ≤ 13 actions per kept step at 1e-9 (20–25 h).
- R3: at low error A1 is 1.15–1.3× ARK3 (estimate); stalls on our order ≈ 2; order 4 would give 0.74–0.79×.
- My own pricing of the ff_B rows (production stops + bug fix, window 400; same code path as R3, start excluded) against
  R3's window-400 ARK3 ladder (log-log local interpolation, ESTIMATE): KH N 80 (Δt/h 5, ε 4.0e-9) ≈ 1.11×, KH N 160
  ≈ 1.22×, KH N 40 ≈ 1.41×; TGV N 40 (Δt/h 10, ε 2.3e-9) ≈ 1.14×, TGV N 80 ≈ 1.19×, TGV N 160 ≈ 1.24×. So ff_B is the
  cheapest low-error base (cheaper than A1 at the same ε on TGV); a 10–20 % saving per kept step would cross 1.

## D3. Lever 5 (order-2 cause): a scalar test, run on the laptop (one python process, < 1 s)
Prothero–Robinson y' = λ(y − φ) + φ', φ = sin t + cos 2t, T = 1, exact history; the rhem3 three-step formula and the
one-step member with the exact coefficients of integrators/scheme/rhem3.py (C3, ONE1D), solved exactly (linear), L = λ
(exact) and L = 0.5 λ (a wrong L, W-form). Script: scratchpad/tools/pr_toy.py. Orders between N 10 → 320:
- three-step formula: λ = −1: 4.9–5.0 (any L). λ = −1e2: 4.1 → 4.95. λ = −1e4 (|hλ| 30–1000): 3.0–3.2 for L = λ AND
  L = 0.5 λ.
- one-step member: λ = −1: 4.00. λ = −1e2: 2.9 → 4.0. λ = −1e4: 1.3–1.8. λ = −1e6: 2.00 with a LARGE constant
  (err 8.9e-7 at h 0.1, 9e-10 at h 3e-3).
Reading: classical stiff ORDER REDUCTION of the rational weights (they are accurate to O(X^p) at small X = hL, not
uniformly in X). Not a code bug, not the W-form lag (L = 0.5 λ behaves like L = λ), not the history (exact here).
The order-2 regime in 3-D sits where |hL| of the conduction modes is large at every tested Δt (64³, κ₀T³), and it is
the member (the pieces and arm D) that shows order 2 most — exactly what the toy shows. This is the E27 "order-4
recovery" finding (uniformly accurate weights) reappearing in rhem3. A fix needs new weights (not a switch): out of
scope tonight. The campaign job tests the hypothesis in 3-D with record-only diagnostics (error at T per field and per
wavenumber band; the stiff part must carry the order-2 error) and the supervisor's isolating arms (below).

## D4. R2 and R4 read; the build decisions (00:10–00:50, laptop clock EST)
(Timestamps of D2/D3 above are approximate; the laptop clock read 00:38 when D3 was logged.)
- R4: lever 2 cannot win where halves are cheap (kept full steps are 1.4–15× less accurate per step); the only
  arithmetic win zone is Δt/h_RK3 80–100; Anderson's 19× error = a false stop on the accelerated update. BUILT as one
  declared bundle (R4 L2-1 + L2-3): pass_accel 'anderson' = the 203d8e32 _aa_corr (verbatim, counters moved) inside a
  NEW loop _passes_aa (the old _passes_g7 untouched unless the option is on), stop + rate on the residual, accepted iterate
  u_k + d_k, windowed rate test. Plain Picard only (no net), with its own plain control aa_ctl. NOT built: early abort
  (L2-2; R4's own projection leaves the ratio at 1.3–1.9), carry-e_prev (L2-4), Newton–Krylov (L2-5), retrained net (L2-6).
- R2: BUILT the fused pair solve as rhem3 einv_pair + integrators/rhs/pair_solve.py (outside the verbatim classes),
  gated by a stage-0 GPU probe (bn_probe.py: per-iteration wall ratio pair / complex ≤ 1.3, solutions equal to 1e-8, true
  residual ≤ 10 tol). Priced by a NEW inner key gmres_it_pair (ledger3d) at the probe's measured ratio × the table's
  gmres_it_c price (open decision for Sanaa, PLAN §6). If vmap of the heat kernels fails, the code falls back to two calls
  per stack (mode 'loop', recorded); the probe then measures that mode.
- R2 fairness: ARK3 is searched BOTH ways: cold (as stored) and warm-started stage solves (hfa ARK3Warm, driver-side
  subclass; integrators/baseline/ark3.py unchanged; same warm rule as ours; the inexact rule has no ARK3 analogue: no
  Picard passes). Headline = Sanaa's decision (PLAN §6).
- Lead's own levers (from the ff_B step ledgers, D2): est_mode 'bound' (the action-free estimate: −1 E⁻¹ action per kept
  step), solve_tol 1e-10 (every solve outside the inexact rule). Each one change over the control bn_B (= ff_B).
- Lever 5 diagnostics (supervisor's list): plain (no net), member alone (dg_D), W-form lag (L_refresh 'frozen', new
  option), history / predictor (dg_rat: rational predictor), no-heat / linear = the Prothero–Robinson toy (laptop; a 3-D
  no-heat case needs a new case + reference: not built). Plus a record of the error at T per field and per |k| band on
  every row (hfa.field_band_errors) to test the stiff-order-reduction reading in 3-D.
- Cost convention fixed (Sanaa): every table's HEADLINE f-eq = total − the priced ledger component 'start' (sticky, so
  every start-ramp charge is in it); the start ramp in its own column; total beside (bn_report.py). The old hfa_report
  headline (start included) is unchanged in its own report.
- Equal error in BOTH norms: hfa ark3 --norm scheme runs the same exact search on the scheme norm (its own match folder).
- Windows: window 400 is the main ladder (5× cheaper per run, R3's ARK3 constants); window 2000 confirms the low-error
  cells (N 800 / 400) and hosts the Anderson cells (N 33 / 25 / 20).
- Combined arms: bn_win = the PRE-REGISTERED pick (bn.py pick; rule in PLAN §3), bn_all = every lever (declared bundle;
  bn_all_np when the probe fails).
- Imports for exact pairs (bn.py import, byte-identical, never overwritten, idempotent; re-run before the window-2000
  ARK3 stage so rows of 27843588 that finish later are taken): ff_A1 / ff_A2 / ff_B (R3's 83-run list and the window-2000
  rungs); 27728303's 116 stored ARK3 runs as the search cache (saves ≈ 1 GPU-h). NOT imported: ff_A3 (not deployable),
  ff_C (falsification), ff_D (context; re-run here as dg_D with the band record).
- Sanaa's order (via supervisor, 00:4x): the campaign is submitted only after 27843588 has finished; the supervisor
  submits. This lane does not submit.
- Tree hygiene: hfa.slurm, hfr.slurm, hff.slurm restamped (hfa.py / rhem3.py / ledger3d.py changed; every default
  bit-identical, tested); hfa_mainchain.sha256 / hfa_mainall.sha256 working copies normalised to LF (committed bytes are
  LF; the 3 Nov CRLF lesson); R3_low_error.md committed as UTF-8 / LF (the research file had CRLF + 28 cp1252 lines;
  content unchanged).

## D5. Tests (laptop, one python process, numpy toys; test_bn.py) — 8 of 8 pass
(1) defaults / one-change arms; (2) defaults BIT-IDENTICAL to afd2d2dc on a nonlinear-diffusion toy (4 marches incl.
forced fallbacks: states, counters, ledger equal); (3) each lever on the toy (est bound −14 % actions at the same error;
solve_tol routes every non-inexact solve; frozen L 40 vs 163 L forms, same error; Anderson converges, error 4.24e-4 vs
4.18e-4 plain; pair = separate to 3.7e-11, gmres_it_pair charged); (4) lockstep pair GMRES vs dense solves (cold, warm,
one system converged, zero right side); (5) Prothero–Robinson orders (5.0 / 3.05 / 1.99); (6) import / pick / report on
the fetched 27843588 rows + the laptop copies of 27818706 / 27728303 (158 items byte-identical, idempotent, tamper refused;
pick picks exactly the cheaper twin; headline = total − start on 76 rows; TGV ff_B N 80 headline 2703 f-eq vs my scratch
2764 — the scratch priced norms and the timed net, 2 % high; R3's code path = this one); (7) bn.slurm gates (56) match,
bash -n ok; (8) ARK3 warm = cold on the toy (dense solves), warm residuals charged; field / band record obeys Parseval.
NOT testable on the laptop (no jax): the vmap of the 3-D heat kernels (the probe gates it on the GPU), the 3-D band FFT
(numpy path tested), ARK3Warm against the real L3D.solve_x0 (same API as rhem3's warm path, which ran in 27818706).

## D6. Fresh-context review (Opus subagent, read-only, diff vs afd2d2dc) and fixes
Findings → actions:
1. CRITICAL, fused solve: the cached jitted vmaps CLOSED OVER er.params / erp.params of the first L3D at that (kernels,
   dt) key, so every later pair solve would have used the first linearisation point's operator and preconditioner (and
   reported convergence on the wrong system); neither the probe (one state) nor the toy (stub) could see it. FIXED: the
   parameters are un-batched ARGUMENTS of the cached vmaps (in_axes None). The probe now also solves at a SECOND state
   through the same cache and gates on it (fused = separate to 1e-8 at both, and the two states' solutions differ by
   > 1e-6), and requires mode 'vmap'.
2. Silent 'loop' fallback would be priced at the vmap ratio. FIXED: the fallback is removed (a failure raises: a code
   error row, the probe fails first); rows record pair_counts / aa_counts; bn_report flags any fused solve not in vmap mode.
3. est_mode 'bound' with est 'ml' silently ignored → assert added.
4. Anderson: data recorder / inloop_record now refused with pass_accel 'anderson'; docstring states rate-before-stop
   (as g7) and that fb does not apply.
5. Audit-row extras of the pair (Bapply / warm counts) and hfa_report's n_krylov ignoring gmres_it_pair: record-only,
   NOT changed (bn_report carries gmres_it_pair per row).
6. Lockstep iteration cap shared by the two systems (a restart can be starved near the cap of 80): NOT changed; the
   probe's true-residual check and every pair solve's rel_true (recorded) catch a starved system.
7. bn_report: md separator fixed (16 columns); docstring section numbers fixed; actions_per_step under-count with E3
   start members noted (record only; the 3-D start is ramp1d, no E3 members).
8. test_bn: removed the `or True` asserts; now asserts n_pair equality and no gmres_it_r / _c inside the pair.
9. bn import: an arm row rewritten at its source after the first copy is SKIPPED + logged (manifest 'skipped'), never
   overwritten; references / stored ARK3 runs still refuse (exit 5). Test (6) checks both.
10. hfa ark3: rows of another window are no longer matched against this window's ARK3 (before: the __T400 rows of job
   27843588 would have been matched against window-2000 ARK3 by the default command). A fix and a change of the
   default output set: logged here and in docs/INCIDENT_LOG.md.
Re-run: py_compile of every changed file; test_bn 8 / 8 pass; all four slurms restamped.

## D7. Job 27843588 COMPLETED (RESULTS_hff_20261104.md read) → leading diagnostics, one change each (supervisor 4 Nov)
- Its finding: arm D (the member alone) has p ≈ 2 too (KH 1.7–2.3, TGV 1.6–2.4); A1 = A2 = A3 to 3 digits. So the
  order-2 part is shared by both members, not the start / θ / stops / pieces / FD. Consistent with D3 (the PR toy).
- Added (rhem3 options, defaults = today, the bit-identity test re-run): L_refresh 'every' (pieces re-form L every pass:
  the member solved with L at its own root) and L_mode 'zero' (L = 0: X = 0, E⁻¹ = identity, plain Picard on the full f;
  removes the stiffness of the weights). Arms: dg_Dev, dg_L0, dg_L0D (+ dg_A2 at N 800, 320 as the same-Δt control; its
  N 160 / 80 are 27843588's imported ff_A2 rows). (a) converged Newton–Krylov on the full implicit member: NOT built
  (R4: 60–250 pass-equivalents per step, ≈ 1.7 h per run); dg_Dev reaches the scheme's own fixed point with L at the
  root. (b)+(c): dg_L0 / dg_L0D at the same Δt as the heat-L arms; a linear constant-κ 3-D case NOT built (new case +
  reference). (d): the case setup files name WENO5-Z + HLLC + positivity limiters (the lane runs linear upwind-5, memory;
  limiters may still act): the stage-0 probe now records the FD-vs-exact-J·v slope of f along f(u0) (slope 2 = smooth) and
  the runner's reconstruction / limiter keys (record only).
- The diagnostics are now the LEADING stage (2). Trims to stay < 10 GPU-h: dg_A2 at N 800, 320 only; dg_plain / Lfrz /
  rat at N 160, 80; Anderson at N 25, 20; no warm-ARK3 scheme-norm search at window 400. Estimate ≈ 8.7 GPU-h (PLAN §5).
- Its window-2000 A1 / B rows are all complete: imported at stage 1 (none of them is matched by a stored ARK3 run;
  this job runs the exact searches).

## D8. Deploy, dry run, submit (01:21–01:25)
- Commits 8d482fc4 and 2e3e65c6 on branch beat-ark3-night-20261104, pushed with no force. Every gate (161 lines, 4 slurms)
  checked against `git show HEAD:<file>`: 0 mismatches.
- deploy.sh --dest s5_trees/2e3e65c6 (BatchMode): the local process was reaped by Claude Code for low laptop memory
  AFTER the remote side finished. On ORCD: DEPLOY_COMMIT.txt = 2e3e65c6, DEPLOY_MANIFEST.sha256 written (350 files, the
  last step of the remote script), `sha256sum -c` in place OK. Not re-run.
- Login-node dry run (DRYRUN=1 bash bn.slurm): 57 sha gates ok (56 files + net), main-tree chain 21 modules ok, net
  manifest ok, stored ARK3 66 / 50, references ok, import walk PASS (0 unlisted, 0 changed), every stage's command
  printed, rc 0.
- Slot rule: only 27794414 running → submitted `sbatch --exclude=node3006 --export=ALL,S5_CODE_ROOT=$HOME/s5_trees/
  2e3e65c6/Stable_implicit_ML_augmented_time_integration_scheme bn.slurm` → job 27859760 (mit_preemptable, L40S,
  --time 11:55:00, requeue + resume). Output: ~/Stable_implicit_ML_augmented_time_integration_scheme/experiments/S5_3d/
  beat_ark3_night/run_bn.
