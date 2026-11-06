# Order-loss diagnostic job, 3-D: plan and pre-registered verdict rules (5 Nov 2026)

Spec: experiments/S5_3d/spec/ORDER_LOSS_3D_INVESTIGATION_spec.md v1 (binding). Static analysis and laptop checks:
LOG.md D1-D2 (no formula-path bug; the 3-D code keeps order 5 / 4 on smooth f). This job tests H1-H4 on the GPU.
Written BEFORE the run; the thresholds are also constants in code/ol_report.py (not edited after the run).

## 1. One job
- ONE Slurm job, mit_normal_gpu, one L40S, --exclude=node3006, --time=03:00:00, --requeue (every test resumes:
  a finished json is skipped). Script ol.slurm; code code/ol.py, code/ol_report.py.
- 10 independent processes run in parallel (h1 numpy on the CPU; the 9 others on the GPU, each capped at 10 % of
  its memory; 2 h 40 min wall each):
  h1 numpy, h1 jax, h24 KH, h24 TGV, h3 KH stock, h3 KH smooth, h3 TGV stock, h3 TGV smooth, h5 KH, h5 TGV. Then the
  report.
- Cases: Kelvin-Helmholtz 64³ (KHr_64) and Taylor-Green 64³ (TGVL_64), the production f (UPWIND5 + HLLC/Einfeldt,
  positivity block on). Reference from c0 = 200 h_RK3 (a stored reference file) over 48 h_RK3; the measured window
  is [c0 + 16, c0 + 48] (32 h_RK3), so every arm takes exactly 32/Δt steps in it (the formula's exact history sits at
  c0 + 16 − 2Δt, c0 + 16 − Δt, c0 + 16).
- Numerics of every scheme run = the faster lane's probe setting (fs.probe_opts = hfa ff_A2, plain Picard): exact
  J.f, shifted solves at 1e-12 (S5_SOLVE_TOL), every stop floor 1e-12, θ 0.001, no warm start; rules g7. The member
  arm = the same with the one-step member alone (member_only, one piece per step). H1 also runs the g10 preset.
- Expected wall: h3 processes ≈ 40-90 min each with 8-way sharing, the rest < 30 min. Budget 3 h.

## 2. The tests
- **H1 (formula path).** The 3-D scheme code (rhem3 + march3) on a (5, 8, 8, 8) array: f = Λu (exact solution) and
  f = Λu + 0.5 sin u (RK4 reference), L = the stiff diagonal of field 4 (−20 … −1), exact start, T = 0.5, N = 8, 16,
  32 steps; numpy and jax arrays; arms order / member / g10.
- **H2 (pure function of u).** On u(c0) of each case: f(u) bitwise after another f, after a J v, after building L at
  another point and a shifted solve (L3D sets ops.un), with a different t, through the scheme's own f at two t, and
  against a fresh jit of the pure residual; J v repeated. Positivity-limiter census: JAX-Fluids' own counters
  (interpolation-limited faces, flux-limiter sum) every h_RK3/4 over 48 h_RK3 from c0, stock AND smooth flux.
- **H3 (flux branch switches).** Per case, flux stock (production) and smooth (the same f with the Riemann flux
  replaced by central + constant dissipation, F = (F_L + F_R)/2 − α₀(U_R − U_L)/2, α₀ = max(|v| + c) frozen at u(c0):
  C^∞ in u). Own reference: RK3 at h_RK3/32 from u(c0) (check at h/16; stock also against the stored h/4 files).
  Global: formula and member marched over the window from exact history at Δt/h_RK3 = 1, 2, 4, 8; RK3 control at
  0.5, 1, 2. Floor control: the formula at Δt/h_RK3 = 1 rerun with every stop 100-1000× tighter (θ 1e-6, floors
  1e-14). Local: one formula step from exact history (c0, c0+Δt, c0+2Δt) and one member step, error at c0+3Δt.
  Errors: rel l2, the reference-scaled scheme norm, per field; LS slope over the Δt ladder. A point is used only if
  its error > max(1e-12, 10 × the reference self-error); the formula's Δt/h = 1 point only if the floor control agrees
  within 10 %; formula runs with a fallback excluded; fewer than 3 usable points = no slope (no verdict).
- **H4 (J v vs f).** On u(c0), v = f(u) and v = u(c0+1) − u(c0): ‖J v − FD‖/‖J v‖ (scheme norm) for forward and
  central FD at ε = s(1 + |u|)/|v|, s = 1e-1 … 1e-9. Along an RK3 h/32 trajectory: ‖[f(u(t+δ)) − f(u(t−δ))]/2δ −
  J f‖/‖J f‖, δ = h/32 … h; third differences of f at spacings 1-16 × h/32 (global and per-entry slopes, inside /
  outside the face-velocity sign-change mask: the faster lane's smoothness probe and kink census, fs.py). Stock and
  smooth flux.

- **H5 (start transient; the coordinator's addition, 5 Nov, from AUDIT_PIPELINE.md).** The production no-fallback
  ladder (plain Picard, g7 rules = nnj.scheme defaults, ramp1d start, ramp fallback) at Δt/h_RK3 = 2.5, 5, 10 over 300
  h_RK3 from the stored state at c = 0 and at c = 100 (error vs the stored reference at c + 300), KH and TGV; and one
  formula / member step from exact stored states at c = 0 and c = 100 (probe numerics), Δt/h = 1, 2, 4, 8.

## 3. Pre-registered verdict rules (code/ol_report.py applies them; per case, nothing pooled)
- **H1.** EXCLUDED if the formula LS order ≥ 4.5 and the member LS ≥ 3.5 (order arm), on both problems, numpy AND
  jax. Otherwise CONFIRMED: a bug in the 3-D path (fix + test required).
- **H2.** Hidden state EXCLUDED if every listed difference is exactly 0 (all seven, including the fresh jit of the
  pure residual traced after L was built at another point). Any nonzero difference: CONFIRMED. Separately: the positivity limiters are
  "active" if any counter > 0 in the census window (a non-smooth switch in f, recorded with its counts).
- **H3.** Valid only if every RK3 control has scheme-norm LS order in [2.6, 3.4]; else HARNESS INVALID, no verdict.
  - NOT REPRODUCED if the stock formula march has scheme-norm LS order > 3.0 in both cases: the loss lives outside one
    window from exact states (long march, start, fallbacks): the next job audits those.
  - KINKS CAUSE IT (CONFIRMED) if the stock formula march ≤ 3.0 in both cases AND the smooth-flux formula march ≥ 4.3
    (scheme norm and rel l2) AND the smooth-flux member march ≥ 3.5 (scheme norm), in both cases. Then no scheme switch
    can lift the order on the production f; the decision is about the flux, not the integrator.
  - KINKS DO NOT CAUSE IT (EXCLUDED) if the smooth-flux formula march ≤ 3.0 in either case.
  - Otherwise INCONCLUSIVE (stated with the numbers).
  - A missing slope (< 3 usable points) anywhere the rule reads gives NO VERDICT, never a pass or a fail.
  - Consistency (doctrine), checked by the report: local slope − global slope in [0.3, 1.7] for every (case, flux,
    arm); RK3 order stock vs smooth within 0.3; the in-job stock reference vs the stored h/4 files ≤ 1e-10 (rel l2).
    A failure is reported as a STOP ahead of the verdict, not as a finding.
- **H4.** EXCLUDED (J v is the derivative of f) if, for both v and both cases on the stock flux, the forward-FD
  difference falls with slope in [0.8, 1.2] over s = 1e-2 … 1e-5 and reaches ≤ 1e-6, and the central-FD slope over
  s = 1e-2 … 1e-4 is in [1.6, 2.4]. CONFIRMED if the forward-FD minimum stays ≥ 1e-4 (stall). Otherwise INCONCLUSIVE.
  Along the trajectory: slope of the time-difference error ≥ 1.6 = f(u(t)) smooth at this resolution; ≤ 1.2 in a case
  = kinks along the trajectory (supports H3).

- **H5** (the coordinator's rule, fixed before the run): every pair order from c = 100 (both norms, both cases) ≥ 4 =
  the start transient IS the cause; every one ≤ 2.5 = it is NOT, and H1-H4 decide; otherwise inconclusive. A c = 100
  ladder with any fallback or fewer than 3 rungs = no verdict. Counterpoint (ARK3 keeps 2.8-2.9 from c = 0 across the
  same transient): if H5 says "cause", the c = 0 vs c = 100 local-step slopes and the ladder errors are read to say why
  our scheme is more sensitive (history spanning the transient, the start ramp, the predictor).

## 4. Report
OUT/md/ORDER_LOSS.md (ol_report.py): the verdict list, then per hypothesis the full per-(case, flux, arm, Δt) tables
and the raw errors. RESULTS_*.md in this folder after the fetch.

Change log: v1 (first draft) -> v2 after the fresh-context review (LOG.md D3), before any run: window shift (equal step
counts), floor rules, no-verdict on missing slopes, consistency STOPs, census on both fluxes, fresh-jit check in H2.

## 5. Job 2 (ol2.slurm, prepared after job 28022370; NOT submitted): the H3 rerun with clean windows
Why: job 1's H3 STOP was reconciled in RESULTS_ol1.md (floor points in the slopes, local steps inside the smooth-flux
switch-on transient, an RK3 cross-check that assumed RK3 immune to the kinks). Changes (and only these):
- warm-up 48 h_RK3 after c0 (the smooth flux switched on at c0), window [c0 + 48, c0 + 144] = 96 h_RK3;
- Δt/h_RK3 = 2, 3, 4, 6, 8, 12 (every arm 96/Δt steps); RK3 control 1, 1.5, 2; floor control at Δt/h 2;
- a point is used only above max(2e-11, 10 x ref self-error) (job 1's floor ≈ 5e-12); local steps at c0 + 48;
- the RK3 stock-vs-smooth check is record only (the production flux bends RK3 too); every other rule of section 3
  unchanged, the local-vs-global STOP included.
4 processes (h3 KH / TGV x stock / smooth) on one L40S, 02:00:00 limit; job 1's h3 stage took 18 min at 32 h.

## 6. Job 3 (ol3.slurm, 5 Nov late): every remaining candidate cause, verdict rules fixed BEFORE the run
Why: job 2 confirms the flux kinks on KH / TGV (production formula 2.07 / 1.93, smooth flux 5.0, member 4.0). The
coordinator (Sanaa's order): every other candidate is tested, not listed, in ONE bundled job, and a confirmed cause gets a
smooth fix with its order shown. Code: code/ol3.py (march = ol.h3 on a modified f, aux = cheap checks), ol3_report.py
(-> OUT/md/CAUSES.md). Windows: lead 24 h, window 48 h, Δt/h 2, 4, 8 (formula, member), RK3 0.5, 1, 2; c0 = 200
(KH, TGV), 100 (heaters, hot bump: the stored reference files there). Floor 2e-11 as job 2.

Arms (modified f, installed at c0 before the own reference): lflive = Rusanov flux with the live local wave speed
max(|u_L|+c_L, |u_R|+c_R) (abs + max: kinks); lfsoft = Rusanov with the smooth local wave speed
0.5(sqrt(u_L²+d²)+c_L + sqrt(u_R²+d²)+c_R), d = 0.1·mean c (the proposed fix: local dissipation, C-infinity);
nolim = JAX-Fluids positivity flux limiter + interpolation limiter off; fix = nolim + lfsoft; stock.
Processes (17, one L40S): march KH lflive / lfsoft, TGV lfsoft; H1, Q1a, hot bump × stock / nolim / fix (9);
aux × 5 cases.

Rules (LS slopes in the scheme norm, over usable points as ol.summarize):
- **Wave-speed abs / max (KH decides).** CONFIRMED if lflive formula ≤ 2.6 and lfsoft ≥ 4.0; EXCLUDED if lflive ≥ 4.0
  (the cap is HLLC-specific: the star-state branch); FIX FAILS if lfsoft < 3.5; else inconclusive. TGV lfsoft reported.
- **Positivity limiters (each of H1, Q1a, hot bump).** EXCLUDED if the census finds no limited state over the span;
  CONFIRMED if limiters fire, stock RK3 ≤ 1.5 and nolim RK3 ≥ 2.5; NOT THE SOLE CAUSE if they fire and nolim RK3 ≤ 1.5;
  PARTIAL in between; nolim non-finite = positivity needs them (a smooth positivity treatment is required).
  STOP (not read) if the heater stock RK3 order is outside 0.6–1.4: the short window does not reproduce the full-T
  finding. ORDER RESTORED if the fix arm's formula slope ≥ 4.
- **Heater source frozen within a step.** EXCLUDED if JAX-Fluids' compute_custom_forcing at t, t+h/2, t+h, t+100h, t+1
  equals the frozen buffer bit for bit; else CONFIRMED.
- **dt-dependence.** EXCLUDED as a Δt dependence if f with the closed-over dt ×0.5 / ×2 is bitwise unchanged on states
  with no limited face (dt then enters only through the flux limiter, frozen at h_RK3 for every method); CONFIRMED otherwise.
- **float32.** EXCLUDED if no f32 / f16 / bf16 variable appears in the jaxpr of f and of J v and f is float64.
- **Boundary / ghost cells.** EXCLUDED if f commutes with periodic shifts (7, 13, 21, 32 cells; source subtracted) to
  ≤ 1e-12 relative.  **t-dependence:** EXCLUDED if prob.f(u, 0) == prob.f(u, t0 + 1e3) bitwise.
- Start mismatch (WENO5-Z states under the upwind-5 f): already decided by job 1 H5 (KH not, TGV mixed; job 2 from
  exact history at c0 + 48 still 2.0): not retested.
