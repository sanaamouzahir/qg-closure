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

### 15 Nov 17:35 -- CPU smoke 29237596 (node1410, 2 min 17 s): ALL PASS
numpy unit tests (Parseval, Helmholtz curl/div, M = lambda, planes, blocks, SF, CENTRAL4 order 3.96, truth numerics
identity) and real JAX-Fluids at 32^3 on CPU: output times exact; t = 0 checks (TGV Ek 0.125000, max Mach 0.493,
<rho> = 1, mu(1) = 1/400; KH Ek 0.187575 exact, rho in {1,2}, M = 0.01); resume after --t-stop bit for bit; TP7 100
steps of 5e-4; JAX diag on the JAX-Fluids IC == numpy diag on the analytic IC (1.5e-16).
Deploy note: the first deploy of code_84c99ace used `git archive` under core.autocrlf (CRLF bytes); caught by the
manifest-vs-blob comparison before any job ran and redeployed with core.autocrlf=false (LF, blob sha256 equal).

### 15 Nov 18:01 -- dry runs (code_84c99ace)
- A-dry 29239640 (node4300, H200, no preallocation): 256^3 20-step probes.
  TP1 (TGV, viscous + heat): 2.93 s/step, peak 24.6 GB, dt0 1.753e-3, compile 51 s, all products 0.09 s.
  KS2 (KH, Euler): 1.30 s/step, peak 22.9 GB, dt0 2.945e-4, compile 19 s, all products 0.19 s.
- B-dry 29239642 (node4205, L40S): TP10 64^3 full run to t = 10 (1001 rows, 2000 steps, 111 s, 0.038 s/step,
  peak 0.57 GB, dt 2.9e-3..7.1e-3, Ek(10) = 0.0578, eps(10) = 0.0075); KS5 64^3 to t = 5 (501 rows, 4430 steps, 107 s,
  0.020 s/step, peak 0.39 GB). 128^3 probes: TP9 1.39 s/step 3.54 GB; KS4 0.88 s/step 3.33 GB; TP5 1.39 s/step 3.54 GB.
- Compute-bound at 128^3 (L40S) and 256^3 (H200): steps scale with N (dry runs), time per step ~ x8 per doubling.
- Step-count extrapolation: steps(N) = steps(64^3 dry) x N/64, Mach-scaled by the initial acoustic dt
  (sum_i |u_i| + c: 7.3 / 4.3 / 3.3 / 2.8 at Ma 0.5 / 1 / 1.5 / 2; KH 6.1 / 6.7 / 5.85 at alpha 0.5 / 1 / 0.25);
  TP7 = 20,000 fixed steps; KS6 = 2 x KS4.
- Estimated alone-walls (h): KS2 7.0, TP1 6.5, KS1 6.4, KS3 6.1, TP2 3.8, TP3 2.9, TP4 2.3 (job A, H200);
  TP7 7.7, KS6 4.3, KS4 2.2, TP8 1.55, TP9 1.55, TP5 0.55, 64^3 runs ~0.04 each (job B, L40S).

### Packing decision (Sanaa's rule, via main)
- Job A: (a) one run per GPU is possible (3 H200 lanes as truth_big); (b) 2 per H200 fits: 2 x 24.6 = 49 GB of
  141 GB (65 % margin) -> **2 slots per H200, fraction cap 0.45 each, no preallocation**. Static lanes balance the
  estimated work: GPU0 KS1 + KS3 (12.5 h), GPU1 KS2 + TP2 (10.8 h), GPU2 TP1 + TP3 + TP4 (11.7 h). The runs are
  compute-bound, so sharing a GPU does not shorten its total; the lanes set the makespan (~12.5 h, x1.3 = 16.3 h =
  4 segments of 4:45 on mit_preemptable, self-requeue).
- Job B: all nine at once on the L40S, 9 slots, fraction cap 0.10 each (4.8 GB vs 3.54 GB peak: 35 % margin;
  total 0.9). Sum of work ~18 h (x1.3 = 23.4 h = 4 segments of 6 h on mit_normal_gpu, self-requeue). TP7 (7.7 h alone)
  is the longest single run.

### 15 Nov 18:16 -- job A 29241702 submitted (pending); job B 29241703 FAILED (OOM at cap 0.10)
TP10, KS5, TP6 (64^3) DONE in 29241703. The six 128^3 runs OOMed at the 4.6 GB cap (2.66 GB single allocation +
fragmentation; incident in docs/INCIDENT_LOG.md). Resubmitted as **29243309**: 6 slots, cap 0.15 (6.9 GB = 1.95x peak).
Runtime finiteness guard (driver): t and dt_next are read back after EVERY step and checked finite and > 0 (a NaN or Inf
anywhere in the state makes JAX-Fluids' CFL dt non-finite within one step); every 0.01 output also checks all scalars
finite and rho_min, p_min > 0. On a hit: FAILED.json (status, step, t), exit 3, no requeue loop. The clean scalars up to
the last checkpoint are in work/ckpt.npz (host json); the abort does not write a partial CSV (noted, not changed
mid-campaign).

### 15 Nov 19:28 -- tick; dry-run step times were inflated (second compile inside the probe average)
Steady state from job B logs: TP5 0.88 s/step with 6 runs sharing the L40S (alone about 0.15 s/step, not the probe's
1.39). Revised ETAs: B about 21:00, A about 22:00-22:45 (both one segment). Incident logged.
Job B 29243309 (node3408): TP5, TP8, TP9 DONE; TP7 t=2, KS4 t=2, KS6 t=1. Job A 29241702 started 19:17 on node4602
(3 H200): 6 runs started, t = 0 checks pass; TP1, TP2, TP3 at t = 1. DONE 6/16.

### 15 Nov 19:50 -- GPU0 tail (KS1 ETA 23:30-23:40 vs limit 00:02): moving KS1 to GPU2 REJECTED as not clean
- Main proposed to checkpoint KS1 when GPU2 frees (~21:30) and relaunch it pinned to GPU2.
- Why not: repro_campaign treats ANY child exit 99 as a stop request -- it forwards USR1 to every child, exits 99, and
  the batch script requeues the whole job (code f8713fda). Signalling KS1 alone would therefore checkpoint and requeue
  all running runs. A process started outside the campaign (srun --overlap) would not be covered by the job's USR1
  handler. Changing the campaign mid-job is not allowed (the running job uses the deployed code).
- Kept: the current plan. The --signal=B:USR1@900 (23:47) -> trap -> campaign forwards USR1 -> KS1/KS3 checkpoint
  (bit-for-bit tested resume) -> scontrol requeue. DONE runs are skipped on the next segment.
- Fallback if the requeued job A waits long for a 3xH200 node: cancel it (after the checkpoint is written) and
  submit the same script on ONE H200 with REPRO_LANES=0 REPRO_SLOTS=1 (dynamic slots: the queue holds only the
  runs without DONE.json, i.e. KS1, which resumes from work/ckpt.npz). No code change needed.

### 15 Nov 20:45 -- job B 29243309 COMPLETED rc 0 (2 h 09): all 9 runs DONE (TP7 20000 fixed steps)
### 15 Nov 22:47 -- ORCD socket down (exit 99) at the tick; no calls until the reconnect; jobs unaffected
### 15 Nov 23:22 -- job A 29241702 COMPLETED rc 0 (4 h 05, one segment, no requeue): 16/16 DONE; post rc 0
- 256^3 walls (2 per H200, shared): TP1 1.72 h, TP2 1.18, TP3 0.94, TP4 0.89, KS1 4.08, KS2 2.70, KS3 3.95; peaks
  25.3 GB (TGV), 23.6 GB (KH). No FAILED.json, no requeue, no limiter activations reported in the logs.
- **Pressure reading:** rhoRT (primary) reproduces Peng Fig. 14 at Ma 0.5: max <rho k> (t <= 1) 0.1414 at t = 0.50
  (paper ~0.142 at 0.5, read by eye); first max <p theta>/(gamma Ma^2) 0.0576 (paper ~0.057). TP8 (rhoU2) gives
  0.1250 and 0.0003: rejected.
- **Table I (Ma 2.0):** the time averages over [0, 10] (the paper's overbar) at 256^3: u' 0.2291 (paper 0.229),
  eps 0.00575 (0.0060), rho' 0.2746 (0.275). omega': ours 0.6548 with the spec's (<|w|^2>/3)^1/2; times sqrt(3) =
  1.134 = the paper's 1.134 exactly (128^3: 0.6531 x sqrt(3) = 1.131 vs 1.132). So **Peng's omega' is
  <|omega|^2>^1/2 (magnitude rms) while their u' is (<|u|^2>/3)^1/2** -- the spec's sqrt(3) check, answered:
  omega_rms x sqrt(3) = sqrt(omega2), both in the scalars CSV.
- **Table 1 (KH, t = 5, 256^3 3-D vs their 2-D 16384^2):** M_mean / M_max = 0.242/0.662 (alpha 1; paper 2-D
  0.55/1.40), 0.188/0.553 (0.5; 0.30/1.28), 0.141/0.325 (0.25; 0.15/0.73). Lower than 2-D, as expected in 3-D
  (energy goes to w and small scales); their 3-D values are not published.
- Note: at 64^3 and 128^3 Ma 2.0 the CFL step exceeds the 0.01 output spacing, so TP6 took every step at dt = 0.01
  (shortened to the output grid, spec 1.5) and TP5 at <= 0.01. TP7 (fixed 5e-4) is the time-step check.
