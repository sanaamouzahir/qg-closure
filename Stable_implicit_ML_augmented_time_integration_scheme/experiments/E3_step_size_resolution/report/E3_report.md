# E3 report: step-size resolution (accuracy-limited step vs stability-limited step)

Status: DRAFT (being filled while runs complete). Spec: ../spec/E3_SPEC.md. Pre-registration of the order
discriminator: ../spec/E3_PREREG_discriminator.md. Data: results/{ladder.csv, norms.csv, h_acc.csv, checks.json,
summary.json} on ORCD (experiments/E3_step_size_resolution/results/).

## 1. Method (what was run)
- Fixed step: JAX-Fluids 819edcd native `conservatives.time_integration.fixed_timestep`, returned by
  `compute_time_step_size` instead of the CFL formula (read_conservatives.py l.79-84, time_step_size.py l.40-43).
  The case numerics are otherwise unchanged. The step loop is ours (as the E1 wrapper), so outputs land on exact
  step indices.
- 32^3 smoke (K1, Q1 with heater):
  - fixed dt = the adaptive first dt reproduces adaptive step 1 bitwise;
  - with the adaptive dt sequence set per step, 6 steps are bitwise;
  - checkpoint/resume into fresh managers is bitwise;
  - FD time derivative vs f(u) (E2 wrapper) agrees to 1e-7..1e-10.
- Ladder: dt0 = out_dt / ceil(out_dt / min dt_used of the archived adaptive 64^3 run), rungs dt0/m (m = 1, 2, 4),
  reference dt0/8, same output times (the case's save_dt).
- Restart ladders "<case>@K":
  - rungs restarted from the reference state u_ref(t_K), bitwise-checked against 8 stored reference steps;
  - base step dt0_K = out_dt / ceil(out_dt / min adaptive dt over (t_K, t_end]);
  - up rungs above dt0_K inside a pre-registered stability window: 0.8 x min(3.98 h_heat_cv, h_ac), with the
    E2-calibrated conduction eigenvalue ratio 1.05.
- Derivatives d1u..d5u are exact by AD at every output: E1's nested-JVP ladder on the E2 residual, with the E2
  stable-tangent WENO5-Z. FD at 7 spacings (1-64 reference steps) is the check (G7).
  The RK3 principal local-error vector is PE = [-f''(f,f'f) + f'(f''(f,f)) - f'(f'(f'f))]/24.
- Spatial tolerance: tol = max(||u_64ref(t128) - R u_128(t128)||_{2,P}, 1e-8 ||u||_{2,P}), with the 64^3
  reference Taylor-shifted to the 128^3 snapshot time by the AD derivatives. Cases without 128^3 use tol = 1e-2
  and 1e-3 x ||u||_{2,P}.
- Populations are built from the reference state at each output (definitions in code/e3_common.py):
  - blast: core = T > 0.5 T_max minus shell, shell = |r - R_s| <= 3 dx, ambient = rest;
  - hot spots: hot / rest;
  - slab: front, shock, between, hot, ambient;
  - turbulence: full.

## 2. Per-case table
(filled from results/summary.json by code/e3_table.py)

## 3. Where the time order degrades and why
(filled)

## 4. Verdicts per case (citing the gates)
(filled)

## 5. Deviations
(filled)
