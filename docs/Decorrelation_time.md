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

## 4. Results

*(to be filled from `NR_decorr_coarse/decorr.csv` (ORCD job 19736690) and
`NR_twin_fine/progress.csv` (mseas job 1840774) when the runs complete)*

### THE TABLE: flow x eps -> slope, doubling time, time-to-O(1)

| flow | eps | fit window [t] | slope sigma [1/t] | t_double [t] | time-to-O(1) from eps [t] |
|------|-----|----------------|-------------------|--------------|---------------------------|
| filtered(fine) | 1e-8 | TBD | TBD | TBD | TBD |
| filtered(fine) | 1e-4 | TBD | TBD | TBD | TBD |
| filtered(fine) | 1e-2 | TBD | TBD | TBD | TBD |
| filtered(fine) | 1e-1 | TBD | TBD | TBD | TBD |
| coarse(model)  | 1e-8 | TBD | TBD | TBD | TBD |
| coarse(model)  | 1e-4 | TBD | TBD | TBD | TBD |
| coarse(model)  | 1e-2 | TBD | TBD | TBD | TBD |
| coarse(model)  | 1e-1 | TBD | TBD | TBD | TBD |

t_double = ln 2 / sigma. time-to-O(1) = ln(1/E0_realized) / sigma (extrapolated where
the horizon ends before saturation; labeled).

### One-line comparison to the old system

TBD.

### Key question (Sanaa): is coarse-vs-filtered decorrelation still "extremely fast"?

TBD — from the superseded-baseline battery (run0 vs filtered truth corr(t)) plus the
two chaos rates above.
