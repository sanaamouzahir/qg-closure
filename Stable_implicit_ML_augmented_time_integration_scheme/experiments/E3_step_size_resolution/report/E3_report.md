# E3 report: step-size resolution (accuracy-limited step vs stability-limited step)

Status: complete. 16 cases (incl. KH and the heater-free twin C3b/C3bp), 28 ladder specs (from-IC and restarts). Spec: ../spec/E3_SPEC.md. Pre-registered discriminator: ../spec/E3_PREREG_discriminator.md
(sha 68069bae..., deployed 2026-09-26 22:56, before any S/P1/T1 result).
Data (ORCD): results/{ladder.csv, norms.csv, h_acc.csv, checks.json, summary.json, table.md}; per-case post output under
runs/<case>/analysis[_sKK]/ (runs/ = symlink to /orcd/pool/005/sanaamz/E3/runs since the 2026-09-27 HOME-quota move).
Plots: plots/png/E3_<case>[_sKK]_{ladder,order,norms,hacc,fields}.png (+ pdf/, json/ sidecars).

## 1. Method
- Fixed step. JAX-Fluids 819edcd has a native fixed step,
  `conservatives.time_integration.fixed_timestep`, used by compute_time_step_size in place of the CFL formula
  (read_conservatives.py l.79-84, time_step_size.py l.40-43). Case numerics are otherwise unchanged and JAX-Fluids is
  not modified. The step loop is our own (as in the E1 wrapper), so outputs land on exact step indices. The 32^3 smoke
  (K1, and Q1 with heater) was bitwise on all four checks: fixed dt = the adaptive first dt; the adaptive dt sequence
  set per step; checkpoint/resume; restart into fresh managers.
- Ladders.
  - From the IC: rungs dt0/m (m = 1, 2, 4), reference dt0/8, with dt0 = out_dt/ceil(out_dt/min dt_used of the archived
    adaptive 64^3 run).
  - Restart ladders "<case>@K": all rungs start from the stored reference state at t_K. The restart is asserted
    bitwise equal to 8 stored reference steps, and it held (max diff 0) in every case.
  - Restart base step: dt0_K = out_dt/ceil(out_dt/min adaptive dt over (t_K, t_end]).
  - Up rungs: above dt0_K, inside a pre-registered window 0.8·min(3.98·h_heat_cv, h_ac). The factor 3.98 is RK3's
    real-axis limit 2.51 applied to the E2-calibrated conduction eigenvalue (|λ(J_G)|/λ_diff = 1.05).
- Source terms (numerics caveat, read in JAX-Fluids 819edcd): forcings are computed ONCE per step, at t_n and from the
  step-start state (Forcing.compute_forcings before do_runge_kutta_stages, simulation_manager.py l.585-607), and the same
  buffer is added to the right-hand side at every RK stage (space_solver.py l.394-410). This is exact only for a
  constant source (the Q1/Q10 heater: S(x), independent of t and state). A time- or state-dependent source would be
  frozen over the step (formally first order in time for the source term); any future such case must re-check this, and
  the E2 wrapper (which precomputes the buffer once at build) inherits the same restriction.
- Derivatives.
  - d1u..d5u are exact by AD at every reference output: E1's nested-JVP ladder on the E2 residual (heater included),
    with the E2 stable-tangent WENO5-Z. d1u equals the E2 f bitwise at every output of every case.
  - FD at 7 spacings (1-64 reference steps) serves as the independent check (G7).
  - PE = [-f''(f,f'f) + f'(f''(f,f)) - f'(f'(f'f))]/24 is RK3's principal local-error vector (Shu-Osher tableau).
- Tolerance.
  - tol = max(||u_64ref(t128) - R u_128(t128)||_{2,P}, 1e-8·||u||_{2,P}); the floor was pre-registered. R is the
    2×2×2 cell average, and the Taylor time shift uses the AD derivatives (G8 checks its last term is < 0.1 tol).
  - Cases without a 128^3 run (C3v, K0, T1) use tol = 1e-2 (table) and 1e-3 (csv) × ||u||_{2,P}.
- Populations are built from the reference at each output:
  - blast: core = T > 0.5 T_max minus shell; shell = |r - R_s| <= 3 dx; ambient = rest;
  - hot spots: hot / rest;
  - slab: hot, front, shock, between, ambient;
  - turbulence: full.
- h_acc bases (each row labelled):
  - RK3_top3: measured RK3 error at the largest tested step, extrapolated upward as h^3. This is the headline RK3
    basis; see §3.
  - RK3_fit: measured law with p_fit over all rungs.
  - RK-PE: e = h^3 τ ||PE||.
  - exact-LMM: e = C h^4 τ ||u^(5)|| with C = 12/125 (BDF4) and 19/720 (AM4). SBDF4 = the implicit BDF4 part only, so
    its h_acc is an upper bound.
  - norm-bound: C = 1; ARK4 is reported only as a norm bound, since RK-type schemes can cancel.
  - norm-RK3cal: C = C_cal.
  - τ = time since the ladder start (t or t - t_K). Every h_acc carries its extrapolation factor over the largest
    tested step.

## 2. Per-case table
h_RK3 = the adaptive 64^3 step (min over outputs). h_heat and h_ac are the JAX-Fluids formula limits (c_p form, CFL 0.5)
from the adaptive log; "-" means the old-lane log has no limit columns. p_c is the median, over (t, field ∈ {ρ, ρu, E}),
of the coarse-pair order p_c, i.e. the order between the two largest tested steps. Each h_acc cell gives
h_acc / gain / extrapolation. h_acc = min over t_k and fields of h_acc(t_k). GAIN = min over t_k of h_acc(t_k)/h_RK3(t_k)
(the time-resolved ratio at its worst time) - this is NOT (min h_acc)/(h_RK3 at the binding time): h_acc and h_RK3
reach their minima at different times (e.g. Q1 IC: gain 1.6 is set at t <= 0.2 where h_RK3 is large, while min h_acc
= 1.8e-3 lies x47 above the largest tested step). Extrapolation = h_acc / largest tested step at the time of min h_acc. Smooth populations are listed first, then the shell/shock.

| case | pop | h_RK3 | h_heat | h_ac | p_c med (frac in [2.7,3.3]) | RK3_top3 (h_acc / gain = min_t h_acc(t)/h_RK3(t) / extrap.) | RK-PE | BDF4 [exact-LMM] | AM4 [exact-LMM] | ARK4 [norm-bound] |
|---|---|---|---|---|---|---|---|---|---|---|
| Q1 (IC) | core | 3.9e-5 | 3.9e-5 | 3.4e-3 | 2.60 (0.28) | 1.8e-3 / 1.6 / ×47 | 5.9e-3 / 6.1 / ×150 | 7.6e-4 / 2.0 / ×20 | 1.0e-3 / 2.7 / ×27 | 4.2e-4 / 1.1 / ×11 |
| Q1 (IC) | ambient | | | | 2.44 (0.14) | 2.0e-3 / 3.2 / ×52 | 6.1e-3 / 5.4 | 7.2e-4 / 3.1 | 9.9e-4 / 4.2 | 4.0e-4 / 1.7 |
| Q1 (IC) | shell | | | | – | 3.2e-3 / 3.5 / ×83 | 8.3e-3 / 7.2 | 1.2e-3 / 1.0 | 1.7e-3 / 1.4 | 6.9e-4 / 0.55 |
| Q1@2 | core | | | | 1.99 (0.05) | 5.7e-3 / 9.9 / ×150 | 6.2e-3 / 19 | 7.8e-4 / 3.3 | 1.1e-3 / 4.5 | 4.4e-4 / 1.8 |
| Q1@2 | shell | | | | – | 5.6e-3 / 11 / ×140 | 8.6e-3 / 14 | 1.3e-3 / 3.2 | 1.8e-3 / 4.4 | 7.3e-4 / 1.8 |
| Q1@12 | core | | | | 1.77 (0.00) | 6.4e-3 / 124 / ×170 | 1.0e-2 / 155 | 1.1e-3 / 17 | 1.6e-3 / 24 | 6.3e-4 / 9.7 |
| Q1@12 | shell | | | | – | 5.6e-3 / 144 / ×140 | 1.2e-2 / 232 | 2.1e-3 / 41 | 2.9e-3 / 57 | 1.2e-3 / 23 |
| K1 (IC) | core | 3.4e-4 | 3.4e-4 | 5.3e-3 | 3.43 (0.39) | 7.1e-4 / 1.9 / ×8.4 | 6.7e-3 / 20 | 1.9e-3 / 5.6 | 2.6e-3 / 7.7 | 1.0e-3 / 3.1 |
| K1 (IC) | ambient | | | | 3.58 (0.06) | 3.3e-3 / 4.8 / ×39 | 4.3e-3 / 11 | 8.1e-4 / 2.4 | 1.1e-3 / 3.3 | 4.5e-4 / 1.3 |
| K1 (IC) | shell | | | | – | 1.2e-3 / 3.5 / ×14 | 6.7e-3 / 20 | 2.3e-3 / 2.9 | 3.1e-3 / 4.1 | 1.3e-3 / 1.6 |
| K1@2 | core | | | | 2.47 (0.42) | 2.8e-2 / 59 / ×39 | 2.1e-2 / 43 | 3.0e-3 / 8.3 | 4.2e-3 / 12 | 1.7e-3 / 4.6 |
| K1@12 | core | | | | 2.20 (0.06) | 5.8e-2 / 72 / ×130 | 7.5e-2 / 102 | 2.7e-2 / 36 | 3.7e-2 / 49 | 1.5e-2 / 20 |
| G125 (IC) | core | 1.8e-4 | 1.8e-4 | 2.7e-3 | 2.21 (0.11) | 4.7e-3 / 3.9 / ×26 | 8.8e-3 / 10 | 1.5e-3 / 1.6 | 2.1e-3 / 2.2 | 8.6e-4 / 0.90 |
| G125 (IC) | shell | | | | – | 7.3e-3 / 5.8 / ×40 | 7.2e-3 / 9.9 | 4.2e-4 / 0.25 | 5.8e-4 / 0.34 | 2.3e-4 / 0.14 |
| G125@2 | core | | | | 1.39 (0.03) | 1.2e-2 / 8.2 / ×33 | 1.0e-2 / 11 | 1.7e-3 / 1.7 | 2.4e-3 / 2.3 | 9.7e-4 / 0.94 |
| G125@12 | core | | | | 3.07 (0.78) | 3.9e-2 / 25 / ×14 | 3.1e-2 / 19 | 3.7e-3 / 2.3 | 5.1e-3 / 3.1 | 2.1e-3 / 1.3 |
| G125@12 | shell | | | | – | 4.7e-2 / 26 / ×17 | 2.4e-2 / 15 | 5.2e-4 / 0.31 | 7.2e-4 / 0.43 | 2.9e-4 / 0.17 |
| S (IC) | core | 2.4e-3 (acoustic) | – | – | 2.87 (0.83) | 1.2e-2 / 3.0 / ×4.9 | 8.2e-3 / 2.3 | 1.2e-3 / 0.36 | 1.7e-3 / 0.50 | 6.9e-4 / 0.20 |
| S@12 | core | | | | 2.96 (0.86) | 4.4e-2 / 8.6 / ×9.8 | 2.9e-2 / 5.4 | 3.8e-3 / 0.71 | 5.3e-3 / 0.98 | 2.1e-3 / 0.40 |
| S@12 | shell | | | | – | 6.4e-2 / 12 / ×14 | 1.4e-2 / 2.5 | 1.0e-3 / 0.19 | 1.4e-3 / 0.26 | 5.7e-4 / 0.10 |
| K0@12 (κ const) | core | 1.0e-5 | 1.0e-5 | 1.3e-2 | round-off floor | 7.6e-3 / 727 / ×730 | 9.2e-3 / 874 | 3.7e-3 / 266 | 5.1e-3 / 368 | 2.0e-3 / 148 |
| C3v (IC, μ = 0.1) | core | 1.1e-4 | 6.2e-4 | 3.7e-3 | 2.40 (0.04) | 1.9e-3 / 9.1 / ×23 | 6.3e-3 / 37 | 4.6e-3 / 31 | 6.3e-3 / 43 | 2.5e-3 / 17 |
| C3v@12 | core | | | | round-off floor | 2.0e-2 / 150 / ×90 | 8.2e-3 / 71 | 6.1e-3 / 53 | 8.5e-3 / 73 | 3.4e-3 / 29 |
| P1 (IC, hot spots) | hot | 8.6e-4 | – | – | 2.61 (0.38) | 4.6e-3 / 5.4 / ×5.6 | 4.2e-3 / 4.9 | 1.2e-3 / 1.3 | 1.6e-3 / 1.7 | 6.5e-4 / 0.70 |
| P1@6 | hot | | | | 2.90 (0.71) | 1.3e-2 / 13 / ×14 | 7.1e-3 / 7.0 | 1.8e-3 / 1.8 | 2.5e-3 / 2.5 | 1.0e-3 / 0.99 |
| P1@6 | rest | | | | 2.95 (0.98) | 1.4e-2 / 14 / ×15 | 8.6e-4 / 0.86 | 3.3e-5 / 0.03 | 4.5e-5 / 0.05 | 1.8e-5 / 0.02 |
| T1 (HIT) | full | 4.1e-3 | 8.3e-2 | 4.1e-3 | chaotic: pointwise tolerance saturates; h_acc not meaningful | | | | | |
| SLAB@3 (P3) | hot | 2.1e-4 | 2.1e-4 | 3.6e-3 | 1.59 (0.02) | 1.7e-2 / 16 / ×40 | 2.4e-2 / 30 | 1.1e-2 / 17 | 1.5e-2 / 23 | 6.1e-3 / 9.3 |
| SLAB@3 | between | | | | 3.58 (0.33) | 1.7e-2 / 14 / ×40 | 3.9e-2 / 32 | 1.2e-2 / 9.4 | 1.6e-2 / 13 | 6.5e-3 / 5.3 |
| SLAB@3 | shock / front | | | | – | 1.6e-2 / 14 ; 1.0e-2 / 13 | 1.4e-2 ; 1.2e-2 | 3.8e-3 ; 4.5e-3 | 5.3e-3 ; 6.2e-3 | 2.1e-3 ; 2.5e-3 |
| SLAB@9 | hot | | | | 2.33 (0.22) | 2.9e-2 / 26 / ×35 | 4.4e-2 / 37 | 2.4e-2 / 22 | 3.3e-2 / 30 | 1.3e-2 / 12 |
| TGV@4 (P3) | full | 2.0e-4 | 2.0e-4 | 2.2e-3 | chaotic: pointwise tolerance saturates; h_acc not meaningful | | | | | |
| TGV@20 | full |  |  |  | chaotic: pointwise tolerance saturates; h_acc not meaningful | | | | | |
| KH@2 (P3) | hot | 3.9e-5 | 3.9e-5 | 1.3e-3 | 1.94 | 4.3e-3 / 16.5 / ×88 (pre-roll-up t <= 0.3: gain 40; post t >= 0.5: 16) | 9.0e-4 / 3.6 | 3.4e-4 / 1.5 | 4.6e-4 / 2.1 | 1.9e-4 / 0.85 |
| KH@2 | rest | | | | 2.51 | 4.7e-3 / 20 / ×97 | 3.0e-3 / 18 | 2.5e-3 / 12 | 3.5e-3 / 16 | 1.4e-3 / 6.6 |
| KH@10 | hot | | | | 3.00 | 3.8e-3 / 13 / ×28 (post-roll-up) | 1.2e-3 / 4.1 | 5.1e-4 / 1.7 | 7.1e-4 / 2.3 | 2.9e-4 / 0.93 |
| C3b@12 (heater-free twin of Q1, own step) | core | 7.1e-4 | 7.3e-4 | 3.5e-3 | 2.99 | 5.5e-2 / 6.1 / ×11 | 5.9e-2 / 6.6 | 6.6e-3 / 0.80 | 9.1e-3 / 1.1 | 3.7e-3 / 0.44 |
| C3bp@12 (same twin, Q1 step range) | core | | | | 2.67 | 4.7e-2 / 5.2 / ×34 | 5.9e-2 / 6.6 | 6.6e-3 / 0.80 | 9.1e-3 / 1.1 | 3.7e-3 / 0.44 |

Cost per unit simulated time: with t_f = one residual evaluation, explicit RK3 costs 3 t_f / h. At h_RK3 (heat-bound)
versus a hypothetical accuracy-bound RK3 step h_acc(RK3_top3), the core cost ratio equals the gain column.
- Q1@12: 124×.
- K1@12: 72×.
- G125@12: 25×.
- K0@12: 727×.
- S@12: 8.6×. Not heat-bound: acoustic, gain < 10.
E2 per-step costs of the implicit schemes (M5-M7) exist only for the E2 states H1/H2 (Q10) and B1/B2 (baseline C3),
not for these cases, so no implicit cost per unit time is assembled here (numbers only, per spec). E2 at 128^3 gives
t_f = 43-44 ms, AM4/BDF4 full-Jacobian GMRES (E2 M6, 128^3) 201-241 ms per iteration (200.7-240.6 ms = 4.65-5.57 t_f) on the hf-RHS rows with 3-8 iterations, 190.4-240.6 ms/it (4.41-5.57 t_f) across all M6 128^3 rows (H1_128, H2_128), and 184.5 ms = 4.28 t_f per iteration for a steady restart-30 cycle (E2 audit A1; t_f = 43.16 ms, H1_128 set C lim on; ms/it = total wall / iterations, so few-iteration solves carry the cycle-end true-residual application), and 2-5 iterations to 1e-8 at
h = h_RK3. An implicit 4th-order step at gain G therefore pays off when (its iterations × ~5 t_f + overhead) < 3G t_f.

## 3. Where the time order degrades, and why
Two different phenomena must be kept apart: the order on the COARSE pair (the two largest tested steps, the regime
h_acc extrapolates from) and the order on the FINE pairs.

**Initial layer (from-IC ladders).** The Q1 from-IC error at t = 0.15 is ~400x the summed local truncation error,
peaks at t = 0.05 and decays ~1000x by t = 1.15: the tanh IC edge (width 1/128 < dx) excites stiff conduction modes
that dt0 (0.45x the t = 0 stable step) does not resolve in the h^4 regime. That error is created early, transported and
damped. The restart ladders remove it; the from-IC numbers are "the error a fixed-step run from the IC carries".

**Coarse-pair order - the pre-registered 2x2 discriminator** (spec/E3_PREREG_discriminator.md, fixed before any S, P1
or T1 result):
| case | conduction stiffness | shock / switches | coarse-pair p_c (median) | what it shows (at its tested steps only) |
|---|---|---|---|---|
| S, S@12 | none (kappa = 0) | yes | core 2.87 / 2.96, ambient 2.89 | h^2 term small at h = 1.1e-3..4.6e-3, mostly above its h* (1.3e-3..8.4e-3): does NOT refute (b) at small h |
| P1, P1@6 | yes (h lambda_diff <= 0.14) | no shock | hot 2.61 / 2.90, rest 2.95 | no stiff order reduction observed at its tested steps |
| T1 | negligible | WENO switches, turbulence | 1.1 (chaotic: trajectories diverge; not interpretable) | - |
Also: K1 from IC core p_c = 3.43 at h lambda_diff <= 0.25; K1@2 coarse pairs p = 3.0 at h lambda_diff = 0.7-1.5
(t = 0.15-0.3); G125@12 core 3.07 at h lambda_diff up to 0.7.
The discriminator was pre-registered assuming a step-independent order. The crossover fits below show the order
depends on h relative to h* = B/A, so each discriminator result holds only at that case's tested coarse steps.
Conclusion:
- (a) stiff order reduction: NOT OBSERVED (P1 ~2.9; K1@2 order 3.0 at h lambda_diff up to 1.5; G125@12 3.07 at 0.7).
- (b) switches/shock: the LEADING CANDIDATE for the small h^2 term; not refuted at small h (S was tested mostly above
  its h*, which only shows the h^2 term is small there), not proven (no switch-free residual was run).

Cases whose coarse-pair order is nevertheless below 2.7 (stated, not hidden): Q1 (every population and restart:
core 2.60 / 1.99 / 1.77, ambient 2.44 / 1.80 / 1.57, shell ~2 at h lambda ~ 0), G125@2 (core 1.39, ambient 1.81;
the window includes the collapse transient t ~ 0.25), K1@12 (core 2.20), SLAB@3 hot (1.59) and SLAB@9 between (0.71).
Q1 is the only case that is at ~2 in EVERY population and every window, including the shock shell where
h lambda_diff ~ 0, and it is the only case with a source term (the steady Gaussian heater). It is also the case with
the smallest tested steps (heat-bound by the heated core: 9.7e-6 .. 1.2e-4).
Heater test (coordinator, 2026-09-27):
- Stage coupling, read in JAX-Fluids 819edcd: Forcing.compute_forcings is called ONCE per step, before
  do_runge_kutta_stages (simulation_manager.py l.585-607), and the same ForcingBuffers is added to rhs_conservatives
  at EVERY RK stage (space_solver.py l.394-410). The custom forcing is compute_custom_forcing(primitives, t_n): the case
  lambda evaluated on the mesh; the heater lambda ignores both t and the state, so the source S(x) is constant. For a
  constant source "once per step, added at every stage" is exact (identical to per-stage evaluation), so the RK3 order
  is not reduced by the coupling itself. e3_ladder uses JAX-Fluids' own do_integration_step, hence the same coupling;
  the E2 wrapper precomputes the same buffer once at build (same values). Per-step coupling WOULD matter for a
  time- or state-dependent source; not the case here.
- Heater-free twin, restart @12 on blast_g1.667_kappa0.216T3_mu1e-6_T01e-3 (same IC, same kappa, no heater), two ways:
  (i) C3b@12, same protocol (restart base step dt0_K = 5.0e-3, the twin's own adaptive minimum over (0.6, 1.2], which is
  acoustic-bound): rungs 5.0e-3 / 2.5e-3 / 1.25e-3, coarse-pair p_c core 2.99, ambient 2.94, shell 2.73
  (fraction in [2.7, 3.3]: 0.75 / 0.75 / 0.53).
  Consistency check (L003): the twin's RK3_top3 h_acc from the two independent rung ranges agrees within 15%
  (core 5.5e-2 from 1.25e-3..5e-3 vs 4.7e-2 from 2.1e-5..1.35e-3), i.e. the upward p = 3 extrapolation is robust to
  which regime the top rung sits in.
  (ii) C3bp@12, the SAME twin forced onto Q1's step range (from-IC base dt0 = 8.5e-5 plus up rungs to 16 dt0: ten rungs
  1.35e-3 .. 2.1e-5): order ~2 again, shell pair orders 1.9-2.4 at every pair over two decades of h, core p_c median
  2.70 with pairs scattering 1.0-3.3, ambient 2.07. That is the same behaviour as Q1@12 (rungs 1.16e-4 .. 9.7e-6:
  core 1.77, shell 1.80).
  VERDICT: the heater is NOT the cause (and its stage coupling is exact for a constant source). The order depends on
  the STEP-SIZE REGIME, not on the case: the RK3 error behaves as e = A h^3 + B h^2 with a small B; the h^3 term
  dominates above h ~ 1e-3 (C3b coarse rungs), the h^2 term below (C3bp, and all of Q1, whose heat-bound steps are
  3.9e-5 .. 1.2e-4). The shell shows the h^2 law most cleanly (constant pair order ~2 from 2e-5 to 1.35e-3), which points
  at the non-smooth parts of the residual (HLLC/Einfeldt min/max wave speeds, WENO-Z tau = |beta0 - beta2|, the shock
  itself) - a low-order term of RK3 applied to a residual that is not C^4 in the state. Stated as the leading
  interpretation, not proven (no switch-free residual was run).
  The crossover h* = B/A is NOT universal (coordinator L003 item): per (case, population) from non-negative fits of
  e = A h^3 + B h^2 to every output with >= 3 rungs (code/e3_crossover.py -> results/crossover.csv; median over t and
  rho/mom/E with 10-90% range; "inf" = pure h^2 over the tested range):
  | case | h tested | core | shell | ambient / other |
  |---|---|---|---|---|
  | K1 (IC) | 2.1e-5 .. 8.5e-5 | 1.7e-6 (2e-7..1.5e-5) | 2.7e-6 | 0 (pure h^3) |
  | K1@2 | 9.1e-5 .. 7.3e-4 | 3.1e-4 | 1.2e-3 | 5.8e-4 |
  | K1@12 | 1.1e-4 .. 4.4e-4 | 1.1e-3 | 3.4e-3 | 1.6e-3 |
  | S (IC) | 6.0e-4 .. 2.4e-3 | 1.3e-3 | 7.8e-5 | 5.7e-4 |
  | S@12 | 1.1e-3 .. 4.6e-3 | 8.4e-3 | 2.4e-3 | 6.4e-3 |
  | P1 / P1@6 | 2.1e-4 .. 9.3e-4 | hot 1.2e-3 / 1.6e-4 | - | rest 2.0e-4 / 9.4e-5 |
  | C3b@12 (twin, own step) | 1.3e-3 .. 5.0e-3 | 5.6e-4 | 1.7e-3 | 8.0e-4 |
  | C3bp@12 (twin, Q1 steps) | 2.1e-5 .. 1.35e-3 | inf (50% pure h^2) | 1.2e-2 | 3.2e-2 |
  | Q1@2 / Q1@12 | 9.7e-6 .. 1.6e-4 | 1.7e-3 / inf | inf / inf | inf / inf |
  | G125@12 | 3.6e-4 .. 2.8e-3 | 1.8e-3 | 1.4e-3 | 2.0e-2 |
  | G125 (IC), G125@2 | 4.5e-5 .. 7.3e-4 | inf | inf | inf |
  | C3v (IC) / C3v@12 | 2.1e-5 .. 2.3e-4 | 6.9e-5 / inf (round-off floor) | 8.4e-5 / 1.0e-3 | 2.2e-4 / inf |
  | SLAB@3 / @9 | 1.1e-4 .. 8.3e-4 | hot inf / 4.2e-3 | shock 6.6e-4 / 7.0e-4 | between 7.2e-5 / inf |
  | K0@12 | 2.6e-6 .. 3.1e-5 | inf (round-off floor) | inf | - |
  h* ranges from ~2e-6 (K1 from the IC: h^3 throughout its tested range) to beyond the tested range (Q1, G125 IC/@2,
  K0): the size of the h^2 term relative to the h^3 term is case-, population- and time-window dependent (it grows as
  the flow develops: K1 IC 2e-6 -> K1@2 3e-4 -> K1@12 1e-3). Where h* is above the largest tested step the order is ~2
  over the whole ladder (Q1, C3bp, G125 early); where h* is below it the coarse pairs show ~3 (K1, S, P1, C3b, G125@12).
  Consequence for h_acc: the upward extrapolation uses p = 3 from the largest tested step (RK3_top3). Where the top rung
  is in the h^2 regime this OVER-estimates the error at larger h (h^2 grows slower than h^3), so the RK3 h_acc of Q1 is
  conservative (a lower bound).

**Fine-pair order.** (The C3b/C3bp test above identifies this as the same h^2 component, not a separate floor, wherever
the relative error is above ~1e-12; K0@12 and C3v@12 sit at the genuine round-off floor.) In every case the order falls on the finer pairs, not the coarse ones (K1 IC core: coarse 3.2-3.5,
fine 2.5-2.8; S@12 core: 3.1 vs 0.9-2.0; Q1@2 core at t = 0.6: 2.38 -> 2.10 -> 1.96). Stiff order reduction predicts the
opposite trend. This is an h-independent floor contaminating the finest rungs - consistent with low-order switch
terms (WENO-Z tau, HLLC/Einfeldt min/max) and/or amplified round-off: K0@12 and C3v@12 errors sit at 1e-14..1e-12
relative and barely change with h; T1 and TGV lose pointwise convergence (trajectory divergence) after t ~ 0.4 / the
transition. It lies below the tested range, so it does not change h_acc (extrapolated upward from the largest step);
RK3_top3 (p = 3 upward) is the conservative headline RK3 basis.

**Limiters.** S from the IC fires the interpolation limiter in its first steps (72 / 168 / 312 / 624 counts on the
four rungs, a constant rate per step), so G5 fails for S (IC); the S@12 rungs are limiter-free (0 counts).

## 4. Verdicts per case (gates G1-G8, checks.json)
- All cases (checks that pass except where stated):
  - G3 (reference vs dt0/4 << tol) passes everywhere with 128^3, and G8 (Taylor shift) passes.
  - G4 (FD1 = f) passes except S (3e-3), P1 (1e-4..4e-4), T1 (0.1) and TGV (2e-4), where the FD window (6·dt0) spans
    moving shocks or turbulence.
  - G6 (R_s vs fronts.csv) is within 0.5-1.5 cells for all blasts.
  - G5 limiters are zero everywhere except S (IC).
- G1 order (p_succ on the fine pairs) FAILS in essentially every case: this is the fine-end floor of §3. The coarse-pair
  order is ≈ 3 in S, S@12, P1@6, K1 (IC), G125@12 and SLAB "between" (p_c fraction in band 0.78-1.0 in the best
  populations).
- G2 / G2PE (global error vs τ h^3 norm or PE) FAIL (0-0.7 of cells within ×2): the constant-J transport model does not
  hold for these time-varying, damped problems.
- G2LPE (local error vs h^4 PE; h = dt0/2 of the plan, the step the one-step test takes from u_ref(t_k)).
  - PASSES (1.0) in every testable cell of Q1, Q1@2, Q1@12, K1, K1@2, K1@12 ambient, C3v and C3v@12. It also passes
    in P1 hot (0.93), P1@6 hot (0.90) and S@12 core (0.83). So the PE vector itself is right.
  - Partial: S core 0.78, G125 / G125@2 / G125@12 0.39-0.68, TGV@4 / TGV@20 0.61-0.62. Fails: S ambient
    0.28-0.35, P1 / P1@6 rest 0.33-0.36, KH@2 hot 0.21, T1 / T1@6 0.07-0.15, KH@10 hot 0 (3 cells).
  - No testable cell, because h^4||PE|| is below the 1e-14 rms(u) round-off floor at every t: K1@12 core, K0@12,
    C3b@12, C3bp@12, SLAB@3, SLAB@9, KH@2 rest and KH@10 rest. results/table.md prints these as "FAIL (nan)"; read
    them as n/a.
  - G2L (local error vs (h^4/24) N_4) fails everywhere (best: P1 hot 0.68, P1@6 hot 0.62). N_4/24 is a norm bound, not
    RK3's error vector.
  - Correction 2026-09-29: before this date, the restart specs divided by the restart rung step dt0_K/2 instead of
    dt0/2, a factor (dt0_K/dt0)^4 of up to 59^4 (C3b@12). The earlier statement "fails at round-off in K1@2, G125@12"
    was an artifact of that error. See docs/INCIDENT_LOG.md, 2026-09-29.
- G7 (FD at its plateau vs AD, ≥80% within 1e-2) passes only in the Q1, C3v and SLAB cores. Elsewhere the misses are
  cells where the AD norm lies below the FD floor.
- Per-case verdicts:
  - Q1: stiff heater case. The RK3 time error at every stable step is 10^5-10^7 below the spatial error. RK3 would be
    accurate at 1.8-6.4e-3 (RK3_top3), i.e. gain 1.6 (IC, bound by the initial layer) to 124 (restart t = 0.6), with
    extrapolation ×47-170.
  - K1: gain 1.9 (IC, t ≤ 0.2 bound) to 59-72 (restarts); clean order 3 on coarse pairs.
  - G125: gain 3.9 (IC) to 25 (restart t = 0.6); the collapse transient t ≈ 0.25 sets the IC minimum (h_RK3 min at
    t = 0.25).
  - S (control, acoustic-bound): gain 3-9 only. RK3 is near its accuracy limit, as expected without conduction.
  - K0 (linear diffusion): time error at round-off at every stable step; gain ≥ 727.
  - C3v (viscous): gain 9-150; time error at round-off at t ≥ 0.6.
  - P1: gain 5-14; hot-spot order ≈ 3.
  - T1: chaotic: pointwise tolerance saturates (trajectory divergence after t ~ 0.4); h_acc not meaningful.
  - SLAB: gain 13-26.
  - TGV: chaotic after the transition: pointwise tolerance saturates; h_acc not meaningful (numbers in h_acc.csv
    only, pre-transition window).
- Implicit schemes. With exact-LMM constants on the AD ||u^(5)|| (exact principal error for multistep schemes):
  - BDF4 reaches h_acc 0.76e-3..27e-3 (gain 1.6-36) in the stiff cores, and 3.7e-3 (gain 266) in K0;
  - AM4 gains 1.4× more than BDF4 (smaller constant);
  - ARK4 is given only as a norm bound (gain 0.1-30).
  - Headline: in the heat-limited cases (Q1, K1, G125, K0, C3v, SLAB) a 4th-order implicit/IMEX step is accuracy-
    permissible at 2-36× (BDF4; 266× in K0) the RK3 heat-limited step. In the acoustic-bound S it is ≤ 1×;
    in chaotic T1/TGV h_acc is not meaningful.

## 5. Deviations from the spec
1. Restart ladders (from u_ref(t_K), t_K = developed states) were added. The gates are evaluated on them; the from-IC
   ladder is reported as "the error a fixed-step run from the IC carries" (coordinator-approved).
2. Up rungs above dt0 were run inside a pre-registered stability window, and the restart base step dt0_K > dt0.
3. The AD derivatives (nested JVP, stable tangent) replace FD as the norm source; FD is the check (coordinator-approved).
4. The P3 cases were run as restart ladders only (from-IC m = 1, 2, 4 rungs skipped for cost; KH alone would need about
   7 GPU-h). K0 was also run restart-only (reference + K0@12).
5. G1 was supplemented by the coarse-pair order p_c (§3). The RK3 headline basis is RK3_top3, not the norm model,
   because G2/G2PE fail.
6. SBDF4 is the implicit part only (its explicit-extrapolation error needs d^4 g/dt^4 of the explicit part, not
   computed), so it is an upper bound.
7. T1: E1 HIT case, with its own adaptive log (e3_adaptive.py), horizon t ≤ 1.0 with out_dt 0.05; h_heat/h_ac come
   from Prandtl conduction and acoustics.
9. Heater test (coordinator): heater-free twin C3b@12 (own protocol) and C3bp@12 (restart forced onto the from-IC
   base step dt0 + up rungs to 16 dt0, sharing the C3b reference by symlink). Crossover h* = B/A per case/population
   from code/e3_crossover.py (results/crossover.csv).
8. HOME quota (2026-09-27): S reference interrupted and re-run from its checkpoint; runs/ moved to POOL
   (sha-verified, 46.5 GB, 4516 files).
