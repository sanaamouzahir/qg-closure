# Paper reproductions (Peng & Yang 2018 TGV, San & Maulik 2018 KH) with JAX-Fluids: LOG

Spec: `experiments/spec/REPRO_3D_PengYang2018_SanMaulik2018_spec_v1.md` (v1, 15 Nov 2026; byte-identical to the
un-suffixed copy). Superseded specs read: `REPRO_PengYang2018_McNally2012_spec.md`, `TRUTH_REPRODUCE_PUBLISHED_TGV_KH_spec.md` v2.
Code: this folder (branch `repro-papers-20261115`). Lane: paper-reproduction background lane.

## Orders and amendments
- Sanaa 15 Nov ~17:00: one GPU job with parallel tasks, submitted as soon as ready.
- Main's decision on spec 1.4 vs the order: 256^3 runs alone on a GPU at fraction 0.9; 64^3/128^3 runs may share a GPU
  where the measured peak fits. **Declared deviation from spec 1.4 ("one simulation on the GPU at a time").**
- **Sanaa's amendment 15 Nov ~17:10 (supersedes "one job"):** two jobs.
  - Job A = TP1-TP4, KS1-KS3 (256^3); job B = TP5-TP10, KS4-KS6 (64^3 + 128^3), packed as parallel processes on one GPU.
  - Post-processing (spec 5) at the end of whichever job finishes last, guarded by all 16 DONE.json (+ a lock file);
    otherwise a short post job submitted by hand after both end (no afterok chain).
  - Resources = the truth campaign's: job B = truth_small 28861221 (mit_normal_gpu, gpu:l40s:1, 16 CPU, 128G, 6 h);
    job A = truth_big 28861220 (mit_preemptable, gpu:h200:3, 1 node, 24 CPU, 256G, 4:45, --requeue).
- **Sanaa via main, 15 Nov:** the 256^3 runs are NOT serial unless memory forces it. Truth_big used one 256^3 run per
  H200 (3 lanes, CUDA_VISIBLE_DEVICES per process), so job A runs one 256^3 run per GPU in parallel (option a); 2 per
  GPU only if the measured 256^3 peak (dry run A probe) leaves >= 15 % margin.
- Restart: ONE rolling scratch-only restart state per in-progress run (`work/ckpt.npz`: padded JAX-Fluids buffers +
  time control), overwritten every 30 min of wall and on USR1/TERM. **Declared deviation from spec 1.4 ("no full 3-D
  state on disk").** Never downloaded; kept after DONE (never delete needed data). Resume is bit for bit (smoke test).

## Paper vs spec: conflicts and notes (none changes the physics of the runs)
1. **Sutherland constant.** Peng Eq. 5: mu = 1.4042 T^1.5/(T + 0.40417) mu_inf. Spec: 1.40417 (so mu(1) = 1 exactly).
   Ratio 1.00002: negligible. The spec value is used.
2. **Table I is a time average.** Peng p. 8: "f-bar denotes the time averaged value from t = 0 to t = t_max". The spec
   says the table does not give the time and asks for the values at the first u' = 0.229 and at t = 7. The post writes
   all three: the spec's two readings AND the time average over [0, 10] (trapezoid on the 0.01 grid). Post-processing
   only.
3. **Their time step.** Peng p. 8: all their runs use dt = 5e-4 (fixed). Spec: CFL 0.5 (our truth setting); TP7 uses
   5e-4. Followed the spec (deliberate).
4. **Fig. 7 time.** Caption says t = 2.2, text says t = 2.5. The spec saves both (lines at t = 2.2 and 2.5).
5. **Pressure reading.** Peng Eq. 12 lists p in rho_inf U^2 units; Eqs. 13, 17 use p = rho T (rho_inf R T_inf units);
   Eq. 17 is "calculated from the pressure Poisson equation" (which gives a (1/16) perturbation in rho_inf U^2 units,
   i.e. the TP8 reading). The spec runs both (primary rhoRT, TP8 rhoU2); REPORT picks the one closer to Fig. 14.
   Physics note: in the rhoRT reading the perturbation is (1/16)/(gamma Ma^2) in rho U^2 units (2.86x the
   incompressible balance at Ma 0.5, 0.18x at Ma 2), consistent with the large early <p theta> at Ma 0.5 in Fig. 14b.
6. **Their numerics** (hybrid compact 8th-order + WENO7 with hyperviscosity, RK3 TVD; grids 128^3-512^3) differ from
   ours by design (spec 1.3: identical to our truth runs, no tuning).
7. **S&M Eq. 17.** The journal HTML renders omega = rho u; the PDF (figure captions, Eq. 17) says omega = sqrt(rho) u.
   The spec's sqrt(rho) u is correct.
8. **S&M time integrator / CFL** not given in the paper (details deferred to Maulik & San 2017). Spec: RK3 CFL 0.5.
9. **S&M Table 1** is in the 2-D section (16384^2); their 3-D values are not given (as the spec says).
10. **S&M Fig. 9a**: "the domain-integrated velocity amplitude (i.e. the root mean square values of the kinetic
    velocity) normalized with its initial condition" -- unweighted, as the spec's `urms_ratio`; `urms_rhow` kept too.
11. **S&M Fig. 9b** compensation exponent is not stated in the caption; the spec records the axis label (k^{7/3}).
12. S&M 3-D grid is 512^3; ours <= 256^3 by rule 1.1.

## Grid alignment and IC (KH)
JAX-Fluids evaluates the IC lambdas at cell centres (`material_fields_initializer.from_primitive_initial_condition`,
mesh grid of cell centres). Centres -0.5 + (j + 1/2)/N: y = -1/4 is the face j = N/4 and y = +1/4 the face j = 3N/4,
integers for N = 64, 128, 256; nearest centre is h/2 away, so the sharp step is identical on every grid
(test_repro_np: min distance 0.5 cells).

## Implementation (additive, new folder only)
- `repro_cases.py` run table, case files, schedules; truth numerical setup copied verbatim (identity with the repo's
  P3 TGV `numerical_setup.json`, sha256 bc774983..., checked in test_repro_np).
- `repro_diag.py` diagnostics (numpy and jax), `repro_run.py` one run (own loop around JAX-Fluids
  `do_integration_step`; output times hit exactly by shortening the step), `repro_campaign.py` slots / signals / post
  trigger, `repro_post.py` spec 5, `repro_bundle.py` spec 8.
- Extra columns beyond the spec (kept): `u_rms_mag` (always), `rho_mean`, `p_min`, `p_max`, cumulative limiter counts,
  `wall_s`. Plane products are saved for every TGV run (superset of the listed runs; small).

## Entries (newest last)
