# Order-loss diagnostic job, 3-D: plan and pre-registered verdict rules (5 Nov 2026)

Spec: experiments/S5_3d/spec/ORDER_LOSS_3D_INVESTIGATION_spec.md v1 (binding). Static analysis and laptop checks:
LOG.md D1-D2 (no formula-path bug; the 3-D code keeps order 5 / 4 on smooth f). This job tests H1-H4 on the GPU.
Written BEFORE the run; the thresholds are also constants in code/ol_report.py (not edited after the run).

## 1. One job
- ONE Slurm job, mit_normal_gpu, one L40S, --exclude=node3006, --time=03:00:00, --requeue (every test resumes:
  a finished json is skipped). Script ol.slurm; code code/ol.py, code/ol_report.py.
- 8 independent processes run in parallel on the one GPU (each capped at 13 % of its memory, 2 h 40 min wall):
  h1 numpy, h1 jax, h24 KH, h24 TGV, h3 KH stock, h3 KH smooth, h3 TGV stock, h3 TGV smooth. Then the report.
- Cases: Kelvin-Helmholtz 64³ (KHr_64) and Taylor-Green 64³ (TGVL_64), the production f (UPWIND5 + HLLC/Einfeldt,
  positivity block on). Window start c0 = 200 h_RK3 (a stored reference file), window 32 h_RK3.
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
  (interpolation-limited faces, flux-limiter sum) on 33 states, every h_RK3/4 over 8 h_RK3 from c0.
- **H3 (flux branch switches).** Per case, flux stock (production) and smooth (the same f with the Riemann flux
  replaced by central + constant dissipation, F = (F_L + F_R)/2 − α₀(U_R − U_L)/2, α₀ = max(|v| + c) frozen at u(c0):
  C^∞ in u). Own reference: RK3 at h_RK3/32 from u(c0) (check at h/16; stock also against the stored h/4 files).
  Global: formula and member marched over the window from exact history at Δt/h_RK3 = 1, 2, 4, 8; RK3 control at
  0.5, 1, 2. Local: one formula step from exact history (c0, c0+Δt, c0+2Δt) and one member step, error at c0+3Δt.
  Errors: rel l2, the reference-scaled scheme norm, per field; LS slope over the Δt ladder; errors < 1e-13 unused;
  formula runs with a fallback excluded.
- **H4 (J v vs f).** On u(c0), v = f(u) and v = u(c0+1) − u(c0): ‖J v − FD‖/‖J v‖ (scheme norm) for forward and
  central FD at ε = s(1 + |u|)/|v|, s = 1e-1 … 1e-9. Along an RK3 h/32 trajectory: ‖[f(u(t+δ)) − f(u(t−δ))]/2δ −
  J f‖/‖J f‖, δ = h/32 … h; third differences of f at spacings 1-16 × h/32 (global and per-entry slopes, inside /
  outside the face-velocity sign-change mask: the faster lane's smoothness probe and kink census, fs.py). Stock and
  smooth flux.

## 3. Pre-registered verdict rules (code/ol_report.py applies them; per case, nothing pooled)
- **H1.** EXCLUDED if the formula LS order ≥ 4.5 and the member LS ≥ 3.5 (order arm), on both problems, numpy AND
  jax. Otherwise CONFIRMED: a bug in the 3-D path (fix + test required).
- **H2.** Hidden state EXCLUDED if every listed difference is exactly 0 (the f-vs-t and scheme-f-at-two-t entries
  included; J v repeated exactly 0). Any nonzero difference: CONFIRMED. Separately: the positivity limiters are
  "active" if any counter > 0 in the census window (a non-smooth switch in f, recorded with its counts).
- **H3.** Valid only if every RK3 control has scheme-norm LS order in [2.6, 3.4]; else HARNESS INVALID, no verdict.
  - NOT REPRODUCED if the stock formula march has scheme-norm LS order > 3.0 in both cases: the loss lives outside one
    window from exact states (long march, start, fallbacks): the next job audits those.
  - KINKS CAUSE IT (CONFIRMED) if the stock formula march ≤ 3.0 in both cases AND the smooth-flux formula march ≥ 4.3
    (scheme norm and rel l2) AND the smooth-flux member march ≥ 3.5 (scheme norm), in both cases. Then no scheme switch
    can lift the order on the production f; the decision is about the flux, not the integrator.
  - KINKS DO NOT CAUSE IT (EXCLUDED) if the smooth-flux formula march ≤ 3.0 in either case.
  - Otherwise INCONCLUSIVE (stated with the numbers).
  - Consistency (doctrine): the local-step slopes must sit ≈ 1 above the global ones; RK3 stock and smooth must agree
    in order; the stock reference must agree with the stored h/4 files to ≲ 1e-10. A contradiction is reported as a
    STOP, not as a verdict.
- **H4.** EXCLUDED (J v is the derivative of f) if, for both v and both cases on the stock flux, the forward-FD
  difference falls with slope in [0.8, 1.2] over s = 1e-2 … 1e-5 and reaches ≤ 1e-6, and the central-FD slope over
  s = 1e-2 … 1e-4 is in [1.6, 2.4]. CONFIRMED if the forward-FD minimum stays ≥ 1e-4 (stall). Otherwise INCONCLUSIVE.
  Along the trajectory: slope of the time-difference error ≥ 1.6 = f(u(t)) smooth at this resolution; ≤ 1.2 in a case
  = kinks along the trajectory (supports H3).

## 4. Report
OUT/md/ORDER_LOSS.md (ol_report.py): the verdict list, then per hypothesis the full per-(case, flux, arm, Δt) tables
and the raw errors. RESULTS_*.md in this folder after the fetch.
