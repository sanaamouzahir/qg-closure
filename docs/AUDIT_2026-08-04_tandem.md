# Tandem / mask / rollout full audit — 2026-08-04

Three passes: (1) three fresh-context reviewers (rollout core, metrics/verdict,
mask/build chain); (2) six lens auditors (spectral, control-flow, statistics,
loaders, build second-pass, ORCD job scripts + live solver); (3) supervisor
verification of every single-sourced claim against code and stored run data.
Live ORCD solver and deployed tandem scripts verified byte-identical to the
local worktree/solver_patches — all findings transfer to the actual runs.

## Standing convention (Sanaa correction, BINDING)

The dealias band (radial 240.4–362 on the 512^2 coarse grid) is viscously
damped through the scheme's linear treatment; Pi's band content is legitimate
filtered-fine physics; representing up-to-Nyquist content is a goal. BYPASS is
the standing convention (injection not dealiased). Mission: bug-or-real for the
high-k anomalies and jumps; if real, characterize and justify.

Data anchors: none-arm zb_ratio decays 1 -> 2.8e-19 over 3 T_shed (band
empties without injection: damping real, metric window-leakage immaterial).
Raw-arm zb_ratio ~ 2e4 = candidate driven-damped equilibrium under bypass;
corr_band ~ -0.2 = candidate open-loop drive phase lag (D4 decides). Band
columns arm-independent (identical raster vs gmask): linear ops + identical
injection, deterministic.

## Certified clean

- Injection algebra: sign matches training target; rate picks up exactly one dt
  (Euler); bypass placement after operator dealias verified live ("bypass LIVE"
  assert valid).
- Filter chain: byte-same G both legs (tandem Jf_bar leg == build src_f leg,
  exact rfft round-trip proof); DC gain exactly 1; avg-pool phase identical.
- Force integral: eta_pen = penalty*dt matches solver Brinkman exactly; chi
  orientation and dA per-grid correct.
- A/B fairness: sbatch pair differs ONLY in --coarse-mask; IC, penalty, sponge,
  dealias, seedless-deterministic path all shared.
- Full-field corr/rel: populations explicit, constant, identical twin vs arms.
- Loaders: units inversion exact (pi*D^2/U^2 round-trip), bracket interp
  clamped, valid-mask single-sourced across all three consumers.

## Confirmed defects (ledger)

H1. Twin `_lp` lacks the M2 valid-zeroing (introduced by ad6c1b6 itself: fixed
    the arm, missed the twin). Both twin k100 channels non-comparable with arm
    k100. Fraction-of-intrinsic UNAFFECTED (full corr identical twin/arm).
    -> Block A (unified metrics.py; twin recompute from stored fields).
H2. Provenance-check theater: N1 assert vacuous (G[x]==G[x], never loads the
    stored chi_obs_bar); N3 gate uses a fabricated rasterizer (hard threshold +
    3x3 binomial blur) while the solver mask is sdf_raster's one-cell clamp
    ramp -- the "IDENTICAL, no GPU pair needed" branch can never fire; N2's
    "old" baseline is that same mock on a linspace grid vs cell-center ring ->
    the retrofit's motivating reduction factor characterized a mask no run ever
    used. -> Block B (cross-boundary asserts; params from meta; H1-ruling grid;
    recompute reduction factor -- retrofit benefit stands or falls on it).
H3. Ross composite was effectively spectra-only all along: PDF leg numerically
    inert (1-2 orders below the log-spectra leg); bin clipping also rewards
    divergence. -> C2 SIMPLIFIED (Sanaa): drop the composite, report legs
    separately.

M1. truth_forces (50-100x inflated coarse-chi integral) survives as a silent
    fallback in tandem_stats_figs when truth_fine_forces missing/empty ->
    hard-fail instead (C1).
M2. metric-definition shift at ad6c1b6 (M2 valid-zeroing changed k100
    definition): pre/post curves non-comparable -> metric-version tags (A2).
M3. _state 3-vs-4-arg version skew: live ORCD solver is the old 3-arg form
    (runs valid); the newer fork adds `flow` -> tandem hard-crashes (or worse,
    mis-binds) on solver upgrade -> guard in C3.
M4. ORCD campaign code git-untracked, HEAD 34 days stale: provenance stamps
    point at a tree without the code. Deployed files byte-match the worktree
    (runs reproducible from local) -> stamping in E4.
M5. False L007 justification comment in compute_pi_ff_gaussian_rebuild (claims
    production dealiased the fine leg; production dealiases NEITHER leg -- the
    PI_DLZCORR era's whole reason). Code correct, comment is a future bug seed
    -> rewrite with the real justification (Gaussian rolloff band-limits the
    fine leg) in C3.

C3 batch (LOW, one cleanup commit): final_corr = last *sampled* row
(metric_every-1 steps before the true end; A/B finals at step 11800/11968,
data-confirmed); NaN-truthy verdict guards (nan fraction-of-intrinsic ships
looking normal); pl-term identification by name not index; chi batch-axis
guard; Re(t0)=nan metadata fix; dataset U-table index assumes t[0]=0; Cd
fallback U=2.0 hardcoded (use measured U_inf); n_steps==0 / empty-region probe
guards; pres-arm --dump-pi vs pi_rms label mismatch; twin-overlay eps=1e-2
noted in verdict text (1e6x default, conservative horizon, eps sweep brackets).

## Refuted during verification

- "Band never damped" (supervisor error, retracted): none-arm decay proves
  strong damping.
- Band-metric windowing leakage materiality: real mechanism, 1e-19 in
  practice -- corr_band/zb_ratio track genuine content.
- "No comparison artifact": cmp sbatch fixed + rerun (19632701) at 10:18;
  numbers match the independent local rebuild. A/B double-sourced:
  raster corr 0.678 / gmask 0.596, mean dcorr -0.127, dC_D +0.123.

## Not certifiable by audit (by design, goes to Block D)

(a) End-to-end mechanical stepping under injection -> D5 R-arm float-precision
tracking through the solver's own AB2 (spec already written) + 1024^2 none-arm
convergence. (b) corr_band ~ -0.2 bug-or-real -> D4 per-mode linear ODE. (c)
Band equilibrium level -> D1 per-step multiplier prediction vs measured 2e4
(the decisive number in flight).

## Campaign sequencing (Sanaa 2026-08-04)

A1-A5 + B1 (everything downstream reads them) -> C in parallel -> D1-D4
(cheap, stored data) -> D5 (two runs) -> E4 (trio + twin consolidated rerun
under final conventions: bypass, unified metrics, fine early cadence,
band-resolved to Nyquist; stamped, one generation -- the reference package for
the NN campaign).
