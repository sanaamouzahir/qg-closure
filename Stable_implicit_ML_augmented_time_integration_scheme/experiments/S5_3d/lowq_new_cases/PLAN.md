# New low-q 3-D test cases: design and screening job (5 Nov 2026; rules written BEFORE the run)

Sanaa's request: low-q 3-D cases (not the hot bump) without what limits the current heaters. Code: code/lq_cases.py
(the candidates), code/lq.py (screening run + report), code/test_lq.py (laptop tests). Job: lq.slurm (GPU), smoke
lq_smoke.slurm (CPU, 16^3 wiring only, never a reported number).

## 1. What limits the current low-q cases (the design targets)
- Strong / weak heater (H1_64, Q1a_64): order 1 for every method. Job 28030008: the positivity limiters fire on
  289 of 289 states (interpolation limiter, up to 10608 faces), limiters off gives NaN. Cause: ambient p 6e-4, x1000
  pressure jump across a front narrower than one cell; binary limiter switches make f jump. The start states come from
  a WENO5-Z run (17 % f mismatch under the upwind-5 f).
- KH / TGV: order ~2 from the HLLC / Einfeldt min-max wave-speed kinks; a smooth flux restores 5 / 4 (jobs 2-3).
- Targets: p = O(1) everywhere (limiters never near their thresholds), an analytic smooth periodic start built by
  JAX-Fluids for our f, strong conduction (stiffness in L, the exact heat Jacobian), slow acoustics / convection at our
  dt (low q), no heater source, smooth flux variants run alongside the production flux.

## 2. Candidates (all: 64^3 unit periodic box, gamma 5/3, R 0.6, the production numerics = the hot bump's numerical
setup verbatim with the upwind-5 swap, positivity limiters ON, no forcing; T = p / (rho R), c = 1 at T = 1)
| case | initial state | conduction / viscosity | design numbers (numpy, code/lq_cases.py estimates) |
|---|---|---|---|
| LQ1 multi-mode temperature relaxation | u = 0, p = 0.6, T = 1 + 0.15 cos2πx cos2πy cos2πz + 0.07 sin(2π(x+2z)+0.3) cos2πy (T 0.80-1.20), rho = p/(RT) | λ = 1.0 T³, μ = 1e-6 | κ max 2.3, c max 1.10, h_RK3 ≈ 1.7e-5, dt(CFL 1)/h_RK3 ≈ 840 |
| LQ2 gentle hot bump at O(1) pressure | u = 0, p = 0.6, T = 1 + 0.5 exp(−s²/2σ²), σ = 0.1, s² = Σ sin²(π(x_d−½))/π² (periodic C^∞) | λ = 0.216 T³ (production law), μ = 1e-6 | κ max 1.2, c max 1.22, h_RK3 ≈ 3.3e-5, ratio ≈ 390 |
| LQ3 low-Mach conductive Taylor-Green | TG velocity U = 0.1 (Mach 0.1), phase 0.05 off the faces, TG pressure on p = 0.6, T = 1 + 0.15 cos(2πx+0.4) cos(2πy+0.2) cos2πz | λ = 1.0 T³, μ = 5e-4 (Re ≈ 32) | κ max 1.9, c max 1.15, h_RK3 ≈ 2.0e-5, ratio ≈ 670 |
Context: experiments/S5_3d/code/ctx16.make_ctx(name, N=64) (the S5 wiring builder: the same e2_wrapper residual,
e6_core operators, temperature tangent and upwind-5 registration as an E31 context; declared: the state is the analytic
initial condition at t = 0 and h_RK3 = 0.9 × 2.51 / |λ_max(J(u0))|, the hot bump's rule). JAX-Fluids' u(0) is checked
against a numpy evaluation of the same formula strings (STOP if > 1e-12).

## 3. Screening job and pass rule (constants in code/lq.py, not edited after the run)
- ONE Slurm job, mit_normal_gpu, one L40S, --exclude=node3006, 01:30:00; 9 parallel processes = 3 cases × 3 fluxes:
  stock (production HLLC / Einfeldt), lf (central + dissipation α0 frozen at u(0): ol.install_smooth_flux), lfsoft
  (Rusanov with the smooth local wave speed: ol3.install_flux 'lfsoft'). Then the report OUT/md/LOWQ_SCREEN.md.
- Per process: RK3 reference at h_RK3/8 from u(0) (check h_RK3/4); ladder dt = m0 × (1, 2, 4) h_RK3 with
  m0 = round(0.04 / (acoustic CFL per h_RK3)) (CFL 0.04 / 0.08 / 0.16); window [8 m0, 24 m0] h_RK3 (the largest dt's
  exact history starts at the analytic state); formula and member marches (probe numerics fs.probe_opts, exact history),
  local one-step orders, RK3 control at 1/4, 1/2, 1 h_RK3; limiter counters at every h_RK3 of the reference and at
  every scheme step state; face-velocity sign changes every h_RK3; third differences of f along the trajectory.
- **Pass rule per case** (all three):
  (a) q: the median Picard rate |D_k|/|D_(k−1)| (every pass k ≥ 1 of every formula attempt) < 0.2 at every ladder dt,
      on every flux (≥ 5 rates per cell, else no verdict);
  (b) limiters: 0 limited faces and 0 flux-limiter sum on every census state, every flux;
  (c) order: on at least one smooth flux, formula LS order ≥ 4.5 AND member LS order ≥ 3.5 (scheme norm, ≥ 3 usable
      points above max(2e-11, 10 × reference self-error), no formula fallback), with that flux's RK3 LS in [2.6, 3.4]
      (else that flux gives no verdict). The production-flux orders are reported, not ruled.
  PASS = (a) ∧ (b) ∧ (c); FAIL if any fails; else NO VERDICT. STOP (no verdict read) if u(0) differs from the formula
  or a reference is not finite.
- Passing cases go to the full comparison as a SEPARATE job (not submitted by this lane).
