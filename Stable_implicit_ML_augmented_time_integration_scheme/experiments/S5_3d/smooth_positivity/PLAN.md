# Smooth positivity treatment for the heaters: plan (written before any run)

Spec: experiments/S5_3d/spec/SMOOTH_POSITIVITY_HEATERS_spec.md v1 (5 Nov). Decisions and status: LOG.md.

## 1. What fires, and where (read from the code and job 28030008)
- JAX-Fluids 0.2.1 (tumaer 819edcd, editable install on ORCD). The ORCD copies of
  `solvers/positivity/limiter_interpolation.py`, `positivity_handler.py`, `limiter_flux.py` and
  `solvers/convective_fluxes/high_order_godunov.py` were compared with a local copy (identical apart from line ends).
- The limiter that fires on the heaters is the INTERPOLATION limiter (job 28030008 census: up to 10,608 faces on the
  strong heater, 3,936 on the weak heater, on 289 of 289 states; the flux-limiter sum is 0 on every state).
- Stock rule (`PositivityLimiterInterpolation.limit_interpolation_xi`, single phase): at every face value of the
  upwind-5 reconstruction, if ρ_face < 1e-12 the face's (ρ, p) are replaced by the first-order (WENO1) value, i.e. the
  value of the upwind cell; then, if p_face + p_b < 1e-10, the same again. This is a 0/1 mask: f jumps when a face
  crosses the threshold.
- Hook: `HighOrderGodunov.compute_flux_xi` calls
  `positivity_handler.positivity_limiter_interpolation.limit_interpolation_xi(primitives, primitives_xi_j, j,
  cell_sizes, axis, apertures)`. We replace that method ON THE INSTANCE (our code; the installed package is never
  edited), then clear the jit caches so f, J v and the nested tangent retrace through it (the same mechanism as the
  smooth-flux patch of the Riemann solve).

## 2. The smooth treatment (candidate 1 of the spec: a smooth blend toward the first-order face value)
At every face value, with w_hi = the upwind-5 face primitives and w_lo = the first-order face primitives (the upwind
cell's own value, positive on an admissible state):

    s_ρ = ρ_hi / ρ_lo,      s_p = (p_hi + p_b) / (p_lo + p_b)                  (positivity margins, dimensionless)
    φ(x) = exp(−1/x) for x > 0, 0 for x ≤ 0
    S(x) = φ(x) / (φ(x) + φ(1 − x))                                              (C∞ step: 0 for x ≤ 0, 1 for x ≥ 1)
    θ = S(s_ρ / σ) · S(s_p / σ)
    w_face = θ w_hi + (1 − θ) w_lo              on (ρ, p) (on every primitive when the setup limits the velocity)

- Parameter: σ = 0.5 (the chain's value). Sensitivity arms in the validation only (soft flux, evidence, not part of
  PASS): σ = 0.25 (less change) and σ = 1 (gentler θ: smaller derivatives, more change).
- Smoothness: θ is a C∞ function of u wherever ρ_lo, p_lo > 0 (admissible cells); the old switch at ≈ 0 is gone. The
  flat ends of φ make θ exactly 0 below the limit (s ≤ 0) and exactly 1 above σ.
- Positivity (the smooth floor): θ > 0 needs s_ρ > 0 and s_p > 0, so w_face is a convex combination of two positive
  values; θ = 0 gives the first-order value. The face value is never below m(σ)·w_lo with
  m(σ) = min over s of 1 − θ(s)(1 − s) = 0.412 (σ = 0.5), 0.215 (σ = 0.25) (numerical minimum), against 1e-10 in
  production.
- Reduction to production: on every face with s_ρ ≥ σ and s_p ≥ σ (the face value at least half of the upwind
  cell's), θ = 1 and w_face = w_hi bit for bit, as in production. On faces with s ≤ 0 both give the first-order value.
  Only faces with 0 < s < σ change (more first-order weight than production). On a state where no face has s < σ, f is
  identical to production.
- Not changed: the flux limiter (it never fires in these windows: sum 0 on 289 / 289 states; it stays ON as in
  production and is COUNTED at every validated state; if it fires anywhere, that is a check failure, rule 1), the
  upwind-5 reconstruction, the heater source, the heat term.
- Why not the alternative (smooth Zhang–Shu scaling with smooth min / max over the cell): it couples both faces of a
  cell through a smooth min and needs a second tuning parameter (the smooth-min sharpness); the per-face blend toward
  the first-order value is the same scaling toward the cell value, face by face, with one parameter and an exact
  production identity above σ. Chosen for that reason; the validation gives the evidence.
- Counter (record only): the treatment reports the number of faces with θ < 1 as the interpolation-limiter count. A
  census mode (validation only) reports the number of faces with min(s_ρ, s_p) below a given threshold.

## 3. Switch
`spos.install_smooth_positivity(case, jax, jnp, sigma)` is one call on the case's solver instance: every method and
the reference of a process see the same f (f, J v, Hessian-vector products all trace through it). Refused when the
case is not single phase, has a solid level set, or has the interpolation limiter off (the treatment replaces it).

## 4. Validation job (one L40S, ≤ 1.5 h, parallel processes, --exclude=node3006). Arms per heater (H1_64, Q1a_64)
Flux variants as in the two full-job chains: `soft` = Rusanov with the smooth local wave speed (d = 0.1 × mean sound
speed at the window start), `lf0` = Lax–Friedrichs with α₀ frozen at the window start (order-loss rules, ol.py /
ol3.py). Treatments: `prod` = the production interpolation limiter, `sp` = smooth positivity σ = 0.5, `sp25` = σ = 0.25,
`sp100` = σ = 1.
- aux (per heater): at the stored states c 0 and c 100: census of faces by min(s_ρ, s_p) below 0, 0.05, 0.1, 0.25,
  0.5, 1; relative change of f (σ 0.5, 0.25, 1 vs prod, both flux variants); smoothness of f along the line
  u(λ) = u_100 + λ (u_108 − u_100), λ in [0, 1]: max third difference at spacings 1/512, 2/512, 4/512, 8/512 (the
  ratio max(h)/max(2h) tends to 1 for a smooth f as h shrinks, ~8 and growing for a jump: the laptop toy gives 1.77 →
  1.25 smooth, 11 production), prod vs sp.
- order (per heater): ol.h3 (order-loss job 3's machinery unchanged: c0 100, lead 24, window 48 h_RK3, own RK3 h/32
  reference of the same f, formula and member at Δt/h 2, 4, 8, floor control, RK3 at 0.5, 1, 2) for the arms
  soft+prod (flux only, the ablation), soft+sp, lf0+sp, soft+sp25, soft+sp100. The end state of every run records finite, min ρ,
  min p.
- positivity (per heater): RK3 at h_RK3/4 from the stored u0 (c 0) over 48 + window h_RK3 (window 3393 strong / 1010
  weak; the chains' warm-up + window) for soft+prod, lf0+prod, soft+sp, lf0+sp, soft+sp100: at every h_RK3 finite, min
  ρ, min p, the counters (interpolation, flux limiter). The state at c = window is saved and compared with the stored
  production reference there and with the same-flux prod arm.
- ladder (per heater): the plain Picard formula (the order audit's options, halves fallback) over the whole window at
  the coarsest rung of the full job (N 8 on both heaters), soft+sp and lf0+sp, from the stored u0: status, every step's
  end state finite with ρ, p > 0.

## 5. Pass rules (fixed before the run)
1. Positivity: for both heaters and both flux variants with σ = 0.5, every checked state of the positivity runs, the
   order runs (end states) and the ladder runs is finite with min ρ > 0 and min p > 0, and the flux-limiter sum is 0
   at every positivity-run state.
2. Order, both heaters, both flux variants, σ = 0.5, scheme norm: formula ≥ 4.5 and member ≥ 3.5. The slope is the
   least-squares slope over the usable points (error > the floor of ol.summarize: max(2e-11, 10 × the reference's
   self error), floor control agreeing); when fewer than 3 points are usable, the pair slope over the two largest Δt
   with both errors above the floor (D12's reading). No usable pair = FAIL (not measurable). Every measured value is
   reported either way.
3. Physics change: reported, no threshold: at c = window, rel l2 per field and of the temperature, sp vs prod (same
   flux) and sp vs the stored production reference; mid-plane T plots smooth vs production.
4. RK3 order (LS over Δt/h 0.5, 1, 2, scheme norm, usable points) ≥ 2.8 for both heaters, both flux variants, σ = 0.5.
PASS = rules 1, 2, 4 all met. σ = 0.25, σ = 1 and soft+prod are evidence only (not part of PASS). If it fails: record why
with numbers and stop (no chain).

## 6. After a PASS: the heater-only chain
The full job's code (smooth_flux_cmp, sfc.py at 2ad0550d) wrapped, not edited: the same arms (g10 plain Picard,
halves), competitors (RK3, RK4 to their stability limits, ARK3 / ARK4 cold + warm), exact searches both norms,
records and last fields, for H1_64 and Q1a_64, with the smooth positivity treatment σ = 0.5 installed with the flux
in every process (the reference fingerprint proves both), for BOTH flux variants (smooth wave speed; frozen α₀ = the
full job's 67a570ea rule), each with its own references and OUT; ≤ 6-h segments, chained.

## 7. Job layout (spv.slurm)
One L40S, three waves: A = 4 aux (0.08 of the GPU each) + 10 positivity runs (0.06); B = 10 order marches + the 2
strong-heater ladder runs (0.075, as job 28030008's marches); C = the 2 weak-heater ladder runs; then the report
(spv_report.py: OUT/md/SMOOTH_POSITIVITY.md + verdict.json). Wave time-outs 25 / 35 / 15 min; a ladder passes rule 1 only with status ok and t_end = window; job limit 1:30.
