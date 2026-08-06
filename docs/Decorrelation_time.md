# Decorrelation time of the noreflection FPC-const system (256^2 / specg dl=1.5)

Status: PRE-REGISTRATION COMMITTED BEFORE MEASUREMENT (2026-08-05, rollout-verification
agent; results section filled in after the runs complete — the git history of this file
is the timestamp evidence). Paper numbers come from this file.

## 1. Definitions (operational — read these before quoting any rate)

**"Filtered" (intrinsic) twin — sigma_intrinsic of the REFERENCE system.**
Two FINE-solver runs at 2048^2 (the member's exact as-run config: lrs BC
`const-outlet-vorticity-lrs`, sigma_max=3200/t, penalty 1.25, nu=6.4443e-4, dt=2.5e-4,
UNMODIFIED solver — it carries its own mean-flow advection through the BC-pinned
state.uh), started from the same stored DNS_FR frame (166, t=45.09, f32 as stored),
one perturbed at the IC. Each state is FILTERED with the certified specg filter
(G1*G2 all-Gaussian, alpha=1.5, delta_les=1.5, NO cutoff, spectral truncation to the
256^2 square, Nyquist zeroed — `SpecGaussFilter` from `refilter_specg.py`, the same
construction that built `DNS_LES_s8_specg_jac32_dl15.npz`; L004 reuse), then
E(t) = rel-L2( G[omega_A], G[omega_B] ) over the COARSE valid population.
sigma_intrinsic = the fitted exponential growth rate of E(t).

**"Coarse" twin — sigma_coarse of the MODEL system.**
Two COARSE 256^2 rollouts of the certified construction
(source = dealias(BC + Brinkman) + J32(qh) − U(t)·ikx·qh; gmask Brinkman
chi := stored G[chi_fine]; jac32 = 3/2-padded divergence-form Jacobian, physical k,
NO dealias on the Jacobian; lrs sponge; same dt=2.5e-4), started from the same stored
filtered-truth frame (omega_bar[166], t=45.09), one perturbed at the IC.
E(t) = rel-L2( omega_c_A, omega_c_B ) over the same valid population (no filtering in
the loop — the coarse states are the compared fields).
sigma_coarse = the fitted exponential growth rate of E(t).

NOTE (defect disclosure): the coarse construction includes the mean-flow advection
term −U(t)·ikx·qh RESTORED on 2026-08-05. The original jac32 source surgery dropped
it (J32 derives velocity from psi alone; the solver's own jacobian_pq carries U via
the BC-pinned state.uh — probe: (Jpq_pinned − Jpq_rot) == −U·ikx·qh to rel 2.7e-15,
and |U-term| ≈ 1.6× |J_rot| on the t=45 state). Gate-e (mean-advection parity,
rel < 1e-12) now certifies the term is present; it passed at 1.4e-16.

## 2. Conventions

- **Perturbation seeding (Sanaa 2026-08-05, binding):** omega_pert = omega +
  eps·rms·N(0,1), full-field white Gaussian noise, rms over the VALID population
  (coarse valid for the coarse ladder; the same recipe evaluated on the fine grid for
  the fine ladder), fixed seed per rung (1000+i, same rung seeds in both flows).
  Applied to the IC ONLY — both twins evolve freely afterward. u, v, psi are
  RE-DERIVED from the perturbed omega through the solver's own puv()
  (state.update_uv()); channels are never perturbed independently.
- **eps ladder:** {1e-8, 1e-4, 1e-2, 1e-1}.
- **Population (L001):** valid mask = chi_obs_bar < 0.5 AND chi_sponge_bar < 1e-2 AND
  x >= xc − 1.5·D, geometry (xc=12.550, D=1.248) derived from the chi field itself;
  34521/65536 px. Fine-grid rms population: same recipe at 2048^2 (sponge ramp rebuilt
  via the production `_per_side_sponge_mask`).
  > **CORRECTION, post-hoc (added 2026-08-05 with the results; L001/L014 — the
  > pre-registered text above is left intact as the timestamp record, but it does NOT
  > describe the runs).** The upstream-cut clause `x >= xc − 1.5·D` was **dropped**
  > before the ladders ran, by the production noreflection ruling (Sanaa 2026-08-05):
  > the as-run population for BOTH ladders is `chi_obs_bar <= 0.5 AND
  > chi_sponge_bar <= 1e-2`, **no upstream cut**, taken from
  > `refilter_specg.build_valid_mask` (the production builder — L004/L011 reuse, not a
  > re-implementation), **58433/65536 px** at 256^2. Recorded in
  > `NR_decorr_coarse/meta.json` and `NR_twin_fine/meta.json` (`convention.population`)
  > and in `VERIFICATION.md`. Every number in §4 is on that population. The earlier
  > coarse ladder (job 19736690) was discarded for exactly this population correction,
  > not for physics (§2b).
- **E(t):** rel-L2 over valid px; corr recorded alongside.
- **Slope extraction (Sanaa instruction 2):** fit log E(t) vs t by least squares ONLY
  over the clean exponential window — after transient adjustment (first ~0.1–0.5 t)
  and before saturation (E ~ O(1); operationally E < 0.5 upper bound, fit window
  recorded PER RUNG in the table). The four rungs must give CONSISTENT slopes — that
  consistency is the certification that a Lyapunov rate was measured, not a transient.
  Rungs that saturate before a clean window exists (expected: eps=1e-1) are EXCLUDED
  from the rate estimate, never averaged in. (L016: windows labeled honestly.)
- **Horizon:** 15 t-units from t0=45.09. dt=2.5e-4 both systems. Metric cadence:
  coarse every 100 steps (0.025 t), fine every 200 steps (0.05 t).
- **Provenance:** local commit 0554394 (+ this file's later commits); deployed-file
  sha256 first-12: nr_common 855c77963ca0 (pre zip-seek patch; patched version hashed
  in each run's meta.json), nr_decorr_coarse 03cf990997dd, nr_twin_fine 643194cca880.
  Certification evidence: `FPC-const/NR_cert/cert_orders123.json` (orders 1–3 PASS,
  gates a–e), run meta.json files carry per-run hashes (L017).

## 2b. Ladder provenance vs the U-advection fix (Sanaa direct question, 2026-08-05)

**ALL adopted coarse-ladder rungs ran AFTER the U-advection fix.** Statement and
evidence:

- The fix (`source = … + J32(qh) − U(t)·ikx·qh`) is part of `nr_common.py` from its
  FIRST commit — **0554394** (2026-08-05 19:47 EDT). The construction with the
  dropped term exists only in the pre-session `nr_none_baseline.py` (ORCD job
  19735390), which is retained solely as the defect A/B control and feeds NO ladder
  number.
- The adopted ladder is ORCD job **19736940** (submitted 20:02 EDT, after the fix
  commit). Runtime evidence, captured in its slurm log line 1 and in
  `NR_decorr_coarse/meta.json`:
  `source = dealias(BC+Brinkman) + J32(unmasked) - U(t)*ikx*qh (mean-adv RESTORED)`;
  meta `convention.solver` = "gmask Brinkman + jac32 + RESTORED -U(t)*ikx*qh
  (supersedes job 19735390 which lacked U-advection)". Deployed `nr_common.py`
  sha256 first-12 `6c6e74a18a38` — byte-identical on ORCD (re-hashed 2026-08-05)
  and equal to the hash recorded in the run's meta.json.
- Gate-e (mean-advection parity, rel < 1e-12) **passed at 1.4e-16** in
  `NR_cert/cert_orders123.json` on the same construction, re-run minutes before
  the ladder submission. The earlier same-evening ladder (job 19736690, also
  post-fix) was discarded for the population correction only, not for physics.
- All five states in one process share the single `CoarseRollout` construction —
  no per-rung code path exists, so no rung can differ in vintage.

## 3. PRE-REGISTERED PREDICTION (written before measurement — Sanaa instruction 4)

With the new filter the reference truth carries more small-scale content than the old
(dl=2.0, cutoff) product, so:

1. **sigma_intrinsic is expected HIGHER than the old-system 0.55/t** — a
   faster-decorrelating truth (more small scales, shorter eddy times in-band).
2. **sigma_coarse may DROP relative to the old-system 1.19/t** — the jac32 no-dealias
   convention removes the dealias-cliff excess chaoticity (and the coarse model now
   carries the correct mean advection).
3. **If the two rates CONVERGE, that is the manifold-gap-closing story showing up in
   the chaos rates themselves** — to be flagged prominently if observed; a paper-grade
   result on its own.

Old-system reference numbers (for the one-line comparison): sigma ~ 0.55/t intrinsic,
~ 1.19/t coarse-model (measured on the OLD 512^2 system, tandem_twin, 2026-08-03/04).

## 4. Results (2026-08-05 — both ladders complete, full 15 t-units)

### 4.0 Run provenance

| ladder | system | job | grid | product / IC | status |
|---|---|---|---|---|---|
| coarse (model) | 256^2 jac32 + restored −U(t)·ik_x·q̂, gmask Brinkman, lrs sponge | **ORCD 19736940** (post-U-fix, §2b) | 256^2 | IC = stored `omega_bar[166]`, t=45.090 | 60000 steps, complete |
| filtered (intrinsic) | UNMODIFIED fine solver, 2048^2, five states in lockstep | **mseas 1840779** `nr_twin_fine`, exit_status 0, end 21:27:56 EDT | 2048^2 → G → 256^2 | IC = fine `DNS_FR` frame 166, t=45.090 | 60000 steps, complete |

- Filter (both the product and this analysis, L004 reuse): `SpecGaussFilter` from
  `refilter_specg.py`, **alpha=1.5, delta_les=1.5, scale 8, NO cutoff**, G1*G2
  all-Gaussian, spectral truncation to the 256^2 square, Nyquist zeroed
  (sigma1=1.8408e-2, sigma2=1.4726e-1) — the same construction that built
  `DNS_LES_s8_specg_jac32_dl15.npz`. E(t) is `rel-L2(G[omega_A], G[omega_B])`,
  computed **inside the run** by that production filter, not re-derived here.
- Deployed-file sha256 (first 12, from each run's `meta.json`, L017):
  `nr_common.py` **6c6e74a18a38** (both ladders, byte-identical across hosts),
  `nr_decorr_coarse.py` 91c68d38251f, `nr_twin_fine.py` b10da6143612,
  `refilter_specg.py` 01d235151e8c, `jacobian32.py` 784c59e8084e.
- **Cross-host artifact check (L008):** the analyzed local copies are sha256-identical
  to the mseas products — `progress.csv` `e72b464c24e9…`, `meta.json` `ebc913c3d99b…`
  (hashed independently on mseas and on the analysis station). Analysis and all
  figures ran **locally**, never on mseas (data-production host).
- IC registration: `G[fine frame 166] == omega_bar[166]` to maxabs 8.51e-7 (f32 storage
  floor); neighbour frames 164/165/167/168 are 17–21 — no times-axis offset.
- Perturbation: IC-only, `omega + eps·rms(valid)·N(0,1)`, seeds 1000+i (same rung
  seeds in both flows), u/v/psi re-derived through the solver's own `update_uv`.
  Realized rel: coarse 9.99e-9 / 9.98e-5 / 1.000e-2 / 1.004e-1; fine 1.000e-8 /
  1.000e-4 / 1.000e-2 / 1.000e-1. **Note the filter attenuates the white-noise IC
  16.2×**, so the filtered rungs start at E0 = 6.14e-10 / 6.20e-6 / 6.19e-4 / 6.19e-3.

### 4.1 Fit discipline actually applied — two DOCUMENTED DEPARTURES from §2

Code: `ml_closure/nr_decorr_analysis.py` (v2 discipline; docstring carries the same
evidence). Window = { t−t0 ≥ **T_TRANSIENT = 2.5**, E ≤ **E_SAT = 0.1** }, span ≥ 1.5 t
and ≥ 8 points, else the rung is **EXCLUDED** (never averaged in). Per-rung window
recorded, as pre-registered. **Every D1/D2/ratio number quoted below is emitted by that
script** into `consistency.json` under `evidence` (regenerate: `python
ml_closure/nr_decorr_analysis.py`) — the justifications here are checkable, not narrated
(L014).

- **D1. Transient cut 0.5 → 2.5.** Evidence, measured: *both ladders DECAY before they
  grow.* min(E/E0) = **0.708 at t−t0 = 0.92** (coarse — white noise on the coarse grid
  is damped before the growing mode emerges), **0.950 at 0.55** (filtered — the field
  re-equilibrates after the filter's 16× attenuation of the white IC), and **0.139 at
  0.55** on the unfiltered fine field (grid-scale noise dissipated outright). E does not
  clear E0 for good until t−t0 = 1.62 / 0.75 / 1.90 respectively, and the local slope
  only reaches its plateau by t−t0 ≈ 2. A 0.5 cut sits inside the decay.
- **D2. Saturation bound E < 0.5 → E ≤ 0.1.** Evidence: a **direct E_SAT sensitivity
  test** — refit each rung over [2.5, t(E_SAT)] while sweeping E_SAT. The rung that
  actually spends time near the bound (eps=1e-2) is *stable below 0.1 and degrades
  monotonically above it*:

  | rung | E_SAT= 0.02 | 0.05 | **0.10** | 0.20 | 0.30 | 0.50 |
  |---|---|---|---|---|---|---|
  | filtered eps=1e-2 | 0.571 | 0.607 | **0.550** | 0.415 | 0.348 | 0.341 |
  | coarse eps=1e-2 | – * | – * | **0.769** | 0.601 | 0.597 | 0.579 |

  (* rejected by the ≥1.5 t span guard — that rung crosses 0.02/0.05 too soon after the
  transient cut for a usable window.) The
  pre-registered 0.5 bound would have biased the filtered 1e-2 rung low by **−38%**.
  Corroboration: rel-L2 here saturates at **1.51 (filtered) / 1.82 (coarse)**, so E=0.5
  is already ~1/3 of the saturation value — provably inside the bend, not in the
  exponential regime. E ≤ 0.1 keeps every fitted point below 7% of saturation.
  *(This is why the first-pass fits, which used E ≤ 0.3, read the 1e-2 rungs as 0.398 /
  0.542 — saturation bias, not a rung disagreement.)*
- **D3. Method (new, not a departure): rungs are ALSO compared on ONE COMMON window.**
  The local rate d(lnE)/dt is strongly **time-varying** — it oscillates between ≈0.2 and
  ≈1.1 over the horizon (shedding-cycle modulation) — so a fitted slope is a *window
  average*, and slopes fitted on *different* windows are not comparable. The
  pre-registered cross-rung consistency test is therefore evaluated **both** per-rung
  (own maximal clean window) **and** on the common window **[2.5, 11.5]** shared by both
  flows and all rungs. The headline claim is required to survive both framings.
  *(This supersedes the first-pass fits, which used per-rung windows with different
  start times and read out a spurious 0.571-vs-0.640 rung disagreement that was pure
  window-choice artifact.)*

### THE TABLE: flow × eps → slope, doubling time, time-to-O(1), fit window, excluded?

Population (all rows, L001): coarse valid mask, `chi_obs_bar ≤ 0.5 & chi_sponge_bar ≤
1e-2`, **no upstream cut**, 58433/65536 px — see the §2 correction. Windows in t−t0.

| flow | eps | own fit window [t−t0] | sigma [1/t] | R² | t_double [t] | time-to-O(1) from E0 [t] | npts | sigma on common [2.5, 11.5] | excluded? |
|---|---|---|---|---|---|---|---|---|---|
| filtered(fine) | 1e-8 | [2.50, 15.00] | **0.561 ± 0.007** | 0.958 | 1.24 | 37.8 (extrap.) | 251 | 0.484 | no |
| filtered(fine) | 1e-4 | [2.50, 14.05] | **0.613 ± 0.005** | 0.987 | 1.13 | 19.6 (extrap.) | 232 | 0.579 | no |
| filtered(fine) | 1e-2 | [2.50, 7.35] | **0.550 ± 0.008** | 0.979 | 1.26 | 13.4 | 98 | 0.377 | no |
| filtered(fine) | 1e-1 | none (E > 0.1 by t−t0 = 2.80) | – | – | – | – | 0 | 0.288 | **YES — EXCLUDED** |
| coarse(model) | 1e-8 | [2.50, 15.00] | **0.714 ± 0.003** | 0.993 | 0.97 | 25.8 (extrap.) | 501 | 0.659 | no |
| coarse(model) | 1e-4 | [2.50, 11.55] | **0.633 ± 0.004** | 0.989 | 1.10 | 14.6 | 363 | 0.632 | no |
| coarse(model) | 1e-2 | [2.50, 5.17] | **0.769 ± 0.020** | 0.936 | 0.90 | 6.0 | 108 | 0.468 | no |
| coarse(model) | 1e-1 | none (E > 0.1 at t−t0 = 0.00) | – | – | – | – | 0 | 0.235 | **YES — EXCLUDED** |
| *fine-unfiltered (control)* | 1e-8 | [2.50, 15.00] | *0.627 ± 0.009* | 0.955 | 1.11 | 29.4 (extrap.) | 251 | 0.540 | no |
| *fine-unfiltered (control)* | 1e-4 | [2.50, 12.75] | *0.630 ± 0.005* | 0.989 | 1.10 | 14.6 (extrap.) | 206 | 0.606 | no |
| *fine-unfiltered (control)* | 1e-2 | [2.50, 5.55] | *0.597 ± 0.014* | 0.968 | 1.16 | 7.7 | 62 | 0.302 | no |
| *fine-unfiltered (control)* | 1e-1 | none (E > 0.1 at t−t0 = 0.00) | – | – | – | – | 0 | 0.197 | **YES — EXCLUDED** |

t_double = ln2/sigma. time-to-O(1) = ln(1/E0)/sigma, from the **realized** E0 (post-filter
for the filtered rows); "(extrap.)" marks rows whose 15-t horizon ends before E reaches
0.5 — the number is an extrapolation of the fitted rate, **not** an observed saturation
time (L016). ± is the least-squares standard error of the slope only; it is *much*
smaller than the real uncertainty, which is the rung-to-rung and window-to-window
scatter quoted in §4.2. Stderr is not a claim of accuracy.

**eps = 1e-1 is EXCLUDED in both flows**, by the mechanical rule, not by hand: its
realized E0 already sits at (coarse) or crosses within 2.8 t (filtered) the linear-regime
bound, so no clean window exists. This is exactly the outcome §2 anticipated.

### 4.2 The two rates

Headline = unweighted mean over the **adopted (non-excluded) rungs**, own windows:

| quantity | system measured | sigma [1/t] | rung range | half-spread | t_double |
|---|---|---|---|---|---|
| **sigma_intrinsic** | filtered fine twin pair = the **REFERENCE** system | **0.575** | [0.550, 0.613] | ±0.032 (±5.5%) | **1.21 t** |
| **sigma_coarse** | two jac32-256 coarse rollouts = the **MODEL** system | **0.705** | [0.633, 0.769] | ±0.068 (±9.6%) | **0.98 t** |
| *control (L003)* | *same fine twins, UNFILTERED 2048^2 field* | *0.618* | *[0.597, 0.630]* | *±0.016 (±2.7%)* | *1.12 t* |

Common-window [2.5, 11.5] framing (all rungs, one window): sigma_intrinsic **0.531**,
sigma_coarse **0.645**, control 0.573. The absolute rates shift by ~8% between framings
— that is the honest window uncertainty from the flow's non-stationarity — but the
**ratio does not**: **1.23** (own windows) vs **1.22** (common window).

**Certification that this is a Lyapunov rate and not a transient:** three independent eps
rungs spanning **six decades** of initial amplitude agree to ±5.5% (filtered), ±9.6%
(coarse), ±2.7% (control), and each fit has R² = 0.94–0.99 over spans of 1.5–12.5 t. A
rate that reproduces across six decades of amplitude on windows of different length and
placement is not a transient.

**What the rung-ratio test does and does not show (stated precisely, because the naive
version of it fails here).** E(1e-4)/E(1e-8) does **not** sit tightly at its nominal
1.0e4: it wanders over −38%/+39% (coarse) and −68%/+44% (filtered) across the horizon.
That wander is **not** nonlinearity — it is perturbation-**direction** sampling. Each
rung uses a different seed, so each starts on a different random direction and aligns
onto the leading Lyapunov vector on its own schedule, and the ratio breathes with the
shedding cycle. The quantity that *does* test rate agreement is the **secular trend** of
that ratio, d/dt log[E(1e-4)/E(1e-8)] = sigma(1e-4) − sigma(1e-8), measured on the
common window: **−0.026/t (coarse), +0.095/t (filtered)** — i.e. the two rungs' growth
rates differ by ≤0.10/t against rates of ~0.6–0.7/t. So the ratio test certifies **rate**
agreement (which is the claim), not amplitude proportionality (which direction sampling
forbids at this sample size). Running more seeds per eps is the way to shrink this, and
was not done — one seed per rung, as pre-registered.

### 4.3 Consistency check before the verdict (L003)

| # | check | result |
|---|---|---|
| 1 | Rungs within each ladder | agree to ±5.5% / ±9.6% / ±2.7% over 6 decades of eps — no rung is an outlier beyond seed scatter |
| 2 | Two independent fit framings | ratio 1.23 (own window) vs 1.22 (common window) — the headline is framing-independent |
| 3 | Physical ordering | sigma_intrinsic 0.575 (filtered) < control 0.618 (same twins, unfiltered) < sigma_coarse 0.705. Expected: G attenuates the fastest-growing small scales, so the filtered projection of the same difference field grows *slowest*; the coarse model, lacking the SGS drain, is the *most* chaotic. **The control brackets the two headline rates from between — it is measured on the same twin pair as sigma_intrinsic, so this ordering is not a comparison of different experiments.** |
| 4 | Against the R-arm (order 5) | the coarse construction reproduces the filtered-fine one-step map at median rel **1.79e-16** over 500 lockstep steps. Two systems whose one-step maps agree to machine precision must have *close* tangent-space rates: a 15–23% gap is coherent; the old system's 2.16× gap would have been in tension with an R-arm this clean. |
| 5 | Against the order-6 battery | none-arm corr vs filtered truth falls below 0.5 at t−t0 = **2.70** — matches the independently-reported "corr = 0.44 at 2.7" in `VERIFICATION.md`. |
| 6 | Exclusions | eps=1e-1 excluded in **both** flows by the same mechanical rule — not hand-picked |

No contradiction among the numbers. Verdict proceeds.

### 4.4 VERDICT on the §3 pre-registered prediction

| # | prediction (written before measurement) | measured | verdict |
|---|---|---|---|
| 1 | sigma_intrinsic **HIGHER** than the old 0.55/t | **0.575** /t (rungs 0.550–0.613; 0.531 on the common window) | **DIRECTIONALLY CONFIRMED, NOT DECISIVELY.** +4.5% over 0.55 — inside the ±5.5% rung scatter and inside the ±8% window sensitivity. The sign is right in the adopted framing; the common-window framing puts it *below* 0.55. **Honest reading: sigma_intrinsic is unchanged from the old system within measurement uncertainty.** Do not quote this as a confirmed increase. |
| 2 | sigma_coarse **DROPS** from 1.19/t | **0.705** /t (rungs 0.633–0.769; 0.645 common window) | **CONFIRMED, DECISIVELY.** −41%, an order of magnitude outside every uncertainty here. This is the whole of the change. |
| 3 | if the two rates **CONVERGE** → manifold-gap-closing story | ratio **2.16 → 1.23** | **CONFIRMED — see §4.5.** |

### 4.5 ⚑ THE RESULT: the chaos-rate gap between model and reference has closed

**Old system: sigma_coarse / sigma_intrinsic = 1.19 / 0.55 = 2.16×.
New system: 0.705 / 0.575 = 1.23× (1.22× on the common window).**

The model system used to be **more than twice as chaotic as the system it is meant to
represent**; it is now within ~20% of it. And the asymmetry of the change is the point:
**the reference rate did not move (0.55 → 0.575, within uncertainty) while the model
rate collapsed toward it (1.19 → 0.705).** The gap closed by the *model* moving, not by
the *target* moving — which is what "the coarse manifold approaching the filtered-truth
manifold" means, now visible in an invariant of the dynamics (a Lyapunov rate) rather
than in a fitted error metric.

This is a paper-grade result on its own, and it is the dynamical-systems statement of
the same thing the R-arm shows algebraically (order 5: the coarse trajectory lands on
filtered truth at 1.79e-16 per step). Attribution is a **hypothesis, not measured
here**: the construction changed in exactly the ways predicted to remove excess
chaoticity — jac32 in place of the dealias-cliff Jacobian, and the restored
−U(t)·ik_x·q̂ mean advection — but no term-by-term A/B on the rate was run, so which of
the two dominates is open.

**Caveats, stated so the number is not over-read.** (a) One member (FPC-const), one IC
(t=45.09), one 15-t window — this is a *finite-time* rate on a *non-stationary* flow,
not an asymptotic Lyapunov exponent; the local rate ranges 0.2–1.1 inside this very
window. (b) The old-system 0.55/1.19 pair was measured on the **512^2** system with a
different filter (dl=2.0, with cutoff) and a different twin code (`tandem_twin`); it is
a *reference point*, not a controlled A/B. The 2.16 → 1.23 comparison is therefore
strong on its face but is not a single controlled experiment. (c) The 20% residual gap
is comparable to the ±10% window/rung uncertainty on sigma_coarse — the rates are close,
but "identical" is not established.

### 4.6 Key question (Sanaa): is coarse-vs-filtered decorrelation still "extremely fast"?

**Yes — but it is NOT chaos, and that is the useful finding.** From the order-6 battery
(none arm, U restored, vs filtered truth, same valid population):

- rel-L2 is already **0.70 at the first metric sample, t−t0 = 0.27** (metric cadence
  0.27 t — the onset is *unresolved*, so 0.27 t is an upper bound on the time, not a
  measurement of it; L016). It crosses 1.0 at 1.35, and corr falls below 0.5 at 2.70 and
  below 0.1 at 5.67.
- Chaos cannot produce that. At sigma_intrinsic = 0.575/t (t_double = 1.21 t), reaching
  rel 0.70 within 0.27 t requires a starting error of 0.70·exp(−0.575·0.27) = **0.60** —
  i.e. the error was essentially O(1) *immediately*. Fitting an exponential to the
  none-arm curve returns 0.161/t, which is a saturation slope, not a growth rate.

So the none-arm's collapse is the **direct magnitude of the omitted SGS term**, not
intrinsic unpredictability: the closure error enters at O(1) relative to the resolved
field within a fraction of a time unit, and everything after is saturated. **This is
good news for the closure programme** — the barrier being measured is a *modelling* gap
with real headroom, not a chaos floor. The chaos floor, now quantified, is far softer:
t_double ≈ 1.2 t, so an arm that starts at rel 1e-2 has ≈ 8 t of useful skill before
chaos alone takes it to O(1). The gap between 0.27 t (observed, none arm) and ~8 t (the
chaos-limited ceiling for a 1%-accurate arm) is the room a good closure can win.

### 4.7 Figures

In `C:/Users/mouza/Downloads/rollout_diags/NR_rollout_certification/` (conventions:
`PLOT_CONVENTIONS.md`; deviation stated — these are time series, not spectra, so the
ring-index/symlog rules do not apply; eps ladder drawn as a sequential single-hue ramp,
one axis per figure; **every fit window is marked twice**, as a shaded span and as the
fitted exponential drawn over exactly that span with its slope annotated; the
transient cut and E_sat bound are drawn as guides):

- `fig_decorr_filtered.png` — filtered (intrinsic) ladder, all four rungs, eps=1e-1 dashed/EXCLUDED
- `fig_decorr_coarse.png` — coarse (model) ladder, same layout
- `fig_decorr_fine_control.png` — the L003 control: same twins, unfiltered 2048^2 field
- `fig_decorr_combined.png` — **the comparison figure**: both systems + control, rungs 1e-8/1e-4, ratio in the title
- `THE_TABLE.md`, `consistency.json` — machine-readable table and headline/consistency scalars
