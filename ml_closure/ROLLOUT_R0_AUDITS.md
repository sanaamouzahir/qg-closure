# ORDER R — R0 audits + deviation flags (2026-07-29)

## Audit 1: dealias vs the forcing pathway (R0 dealias rule)

Finding, both solver generations (cluster 0.2.1-era tree AND upstream 0.2.3
fork): `Operator.source(state)` returns
`derivative.dealias(sum(all explicit patches))` — boundary conditions,
forcing, Brinkman penalty, and the advective Jacobian are summed FIRST and
the 2/3-rule mask (`alias_mask`, k_cut = sqrt(2)*(2/3)*k_max, applied
IN-PLACE) zeroes the sum. Any forcing registered through the solver's
`fc_library` therefore inherits the dealias.

Resolution (implemented): the closure forcing is added by WRAPPING
`operator.source` in the runner —
`wrapped(state) = orig_source(state) + closure(state)` — so the closure term
is (a) OUTSIDE the dealiased sum (bypass achieved; advection keeps its
standard dealiasing untouched) and (b) INSIDE the function whose output the
AB2 `_Cache` consumes, so it receives exactly the 1.5/−0.5 explicit
extrapolation, per R0 time placement. `dealias_bypass: true` recorded in
every run manifest. The band limiting of the NN forcing is our own
ylp75 + A2-iso + H3-lowk gain chain, precomputed once on the solver's rfft
grid and applied as one mask product after one FFT.

## Audit 2: the Ḟ = 0 standing assumption

Grep targets: the Ḟ=0 assumption is documented and used in the TEMPORAL
(δR) closure lane — the N-derivative chain rule (N̈, N⃛ target construction,
`build_training_data_mmap` / `closure_operators` lineage) drops Ḟ because
the analytic FRC forcing is static. Consumers found:
- `training/` derivative-target pipeline (chain-rule assembly) — NOT on the
  spatial rollout path (ORDER R scope: spatial only).
- The solver itself makes NO static-forcing assumption: every explicit patch
  (bc, forcing, penalty) is re-evaluated per step with `state.t`
  (`unscaled_cosine` has explicit `C*t`, `F*t` time terms), and the AB2
  cache re-extrapolates each step. A time-varying closure forcing is
  structurally identical to the existing time-varying bc/inflow patches.
- `solve_forcing` returns a per-step lambda — nothing precomputes or caches
  the forcing across steps.
Verdict: no Ḟ=0 consumer on the rollout path. The closure forcing rides the
explicit AB2 group as a time-varying source, which the integrator already
supports for the inflow bc.

## Deviations flagged (ORDER R preamble: flagged, not silently improvised)

- D1 — forcing registered by source-wrapper, NOT as a new `fc_library` type:
  the library pathway cannot bypass the dealias without editing the SHARED
  cluster solver tree (`Operator.source` dealiases the patch sum). The
  wrapper achieves the exact R0 semantics with zero solver-tree edits and
  full manifest provenance. The fork's `closure` branch remains the eventual
  home for a first-class forcing type (port queue).
- D2 — the forcing field is ZEROED outside the valid mask (body interior +
  sponge strips + upstream reflection band) before the FFT, in BOTH nn and
  true modes: the CNN is unconstrained there (loss-masked at training), and
  the sponge's damping must not fight an untrained injection. Recorded as
  `valid_masked: true`. PRECISION of the invariant (proof-check F4): the
  masking precedes the spectral gain chain, and a band-limited field cannot
  have compact support — the delivered forcing has small smooth tails
  inside the masked regions (spectral multiply = spatial convolution).
  Unavoidable (masking AFTER the chain would reintroduce the high-k content
  the chain removes); the sponge damps the tails. The invariant is
  "masked-then-band-limited", not "identically zero in the body".
  SWEEP-2 PRECISION (Sanaa Q "is the closure 0 where we masked?"): the
  answer is ARM-DEPENDENT. TRUE arm: exactly zero in the masked region
  (hard mask, no gain chain — rfft round-trip preserves the zeros). NN arm:
  masked-then-band-limited; the narrowest spectral edge (lowk ramp, width
  ~6 modes) sets the real-space tail scale ~ N/(pi*6) ~ 14 grid cells ~ 1
  body diameter at few-%-of-peak amplitude, damped by sponge/Brinkman.
  Additional true-arm note: its hard mask edge is UNDEALIASED (D1 bypass) —
  a discontinuity at the valid boundary injects some high-k each step;
  small in practice because the stored Pi is near-zero at the body/sponge
  boundary, but on record for reading the R2 ceiling.

## Sweep-2 target-provenance findings (2026-07-30)
- SIGN VERDICT: '+Pi' on the coarse RHS is CORRECT — derived from code:
  stored Pi = filter(J_fine) - J(omega_bar) with the SAME jacobian_pq the
  solver integrates; filtered fine PDE => closure = +Pi. Units chain exact
  (builder writes raw solver units; D^2/U^2 at crop; U^2/D^2 at rollout).
- FLAG FOR SANAA (target-definition, RED tier — not autonomous): the
  builder's coarse leg J(omega_bar) is NOT dealiased, but the solver's
  runtime source IS. True-injection effective RHS = filter(J_fine) -
  [J_coarse]_{|k|>2/3 kNyq}: the top-third band of the coarse Jacobian is
  injected every step as spurious grid-scale forcing in the TRUE arm
  (partially attenuated in the NN arm by iso, k>=0.85kN only). Does not
  affect sign/stability; means the R2 ceiling does not track fDNS exactly
  at grid scale. Candidate resolutions: (i) regenerate targets with a
  dealiased coarse leg (RED — Sanaa ruling), (ii) inject true-Pi inside the
  dealias for the true arm only (solver-consistent, deviates from D1),
  (iii) accept + document for R2 (acceptance criterion is robust to it).
- jonly scope on record: the target corrects the JACOBIAN commutator only
  (deliberate 2026-07-13 ruling); penalty/bc commutators are not closed —
  the R2 ceiling is a Jacobian-closure ceiling.
- D3 — true_closure applies NO extra gain chain: the stored targets already
  carry the build variant's filter (gaussian_jonly_ylp75). The NN chain
  exists to band-limit the NETWORK's output to its demonstrated-skill range;
  the truth needs no such limiter.
- D4 — coarse-run dt is the member config's dt (stable a fortiori at 256^2);
  any retuning is a Sanaa decision (`--dt` exists but is flagged).
- D5 — Cd/St/Lr/Cpb analogs are extracted by the EXISTING force-extraction
  tooling applied identically to fDNS and to each arm's saved fields —
  wired in the submit chain rather than reimplemented (one extraction code,
  per R4).
- D6 — arm k0 asymmetry (review note): the nn arm's H2 gate may kill the
  k=0 mode of the FORCING while the true arm keeps its stored mean (no
  chain, D3). If the member's H2a gate says the truth mean is negligible
  (<1e-3 x wake rms — the only case k0 is killed), the asymmetry is below
  measurement; recorded here so the ceiling comparison is read knowingly.

## Review fixes applied (closure-reviewer on a6139d8)
- HIGH: in-loop trajectory error + correlation now masked to r.valid (same
  support as rollout_metrics — body/sponge/upstream excluded); the R2
  verdict and post-hoc analysis read the same number.
- M2: lap input channel now the training-parity centered 5-point FD stencil
  (periodic roll), not the spectral laplacian (grid-scale divergence = OOD
  input where |lap| is largest). Blend applied to lap per crop() parity;
  psi deliberately NOT blended (crop() does not blend psi — the review's
  psi claim was checked and rejected).
- M5: hard guard — rollout refuses configs with integrator.split_bc=true
  (shared AB cache would corrupt the closure's 1.5/-0.5 extrapolation).
- M3: submit script path resolution fixed (script-relative, no dead ||).
- Note 9: metrics jobs hold on their OWN IC's arms only.
- Note 11: solver-vs-dataset domain length asserted at startup.
- NaN dump relabeled: blowing_state.npy (current, non-finite) +
  last_matched_frame.npy (may predate blow-up).

## R6 pre-flight checklist state (2026-07-29)

- [x] H1/H2/H3 haze order implemented (eval + online chain; gates printed)
- [x] A2 isotropic taper implemented (removed-truth-energy printed per member;
      the <<1 CONFIRMATION lands with the first post-redeploy eval)
- [~] A3 net-transfer numbers on the val split — code complete (raw vs
      filtered, per member); NUMBERS pending cluster recovery
- [~] sigma_loc region-seam check — transects wired into the first v3r eval
      (mandatory); blend machinery deferred until a seam is seen (per order)
- [~] error-tails + event-gate verdicts — jobs exist; READBACK pending
      cluster recovery (B5 reading rule will be applied)
- [x] dealias-vs-forcing code answer documented (this file)
- [x] Ḟ=0 assumption audit documented (this file)

R2 (truth injection) fires on cluster recovery AFTER the v3r retrain lands;
R3 only after the R2 verdict — the submit script enforces the phasing
(NN arms locked behind R3=1).

## ORDER F (2026-07-28) — force extraction, implemented 2026-07-29

- F1 in `force_extraction.py`: F = (rho/eta) INT chi(u-u_s) dA + rho d/dt
  INT chi u dA; eta = pde.penalty * dt of the PRODUCING run (matches
  obstacle.py's `eta = op.params.penalty * op.dt` exactly; for rollout arms
  the arm manifest's actual dt wins). chi = the stored filtered obstacle
  weight — the identical body definition on fDNS and arms, ONE code path.
  Term 2 is computed (centered FD of the stored integral); `--term2-check`
  reports term2/term1 on FPC-ou; both terms stored separately always.
- Rollout arms log INT chi*u dA, INT chi*v dA PER STEP (progress.csv
  int_chi_u/int_chi_v — two masked sums, negligible cost); fDNS uses the
  stored u,v frames. Extraction assembled post-hoc by the same module.
- F2: C = 2F/(rho U(t)^2 D), instantaneous U(t) (linear interp, == Pi*
  convention); dimensional F(t) always stored alongside.
- F3: C_L-at-f_s / C_D-at-2f_s certificate (periodogram peaks, PASS/FAIL +
  spectra png); submit chain fires the fDNS extraction on every submit —
  the certificate exists before any cross-arm read.
- F4: 2x consecutive 40-cycle windows (stated in cycles), Cd mean + Cl'
  rms, St from the C_L peak; >3% window disagreement -> LENGTHEN warning
  (Lehmkuhl); too-short records warned UNQUALIFIED. Modulated members:
  forces.csv time series is the deliverable, every scalar labeled.
- F5: impulse form implemented behind --impulse-check; v1 carries NO
  Noca boundary-flux corrections (stated on output) — indicative only.
- RECONCILIATION FLAG: the historical Cd/Cl series (scalars.npz read by
  upstream_effect_on_forces.py) came from cluster-side solve-time code not
  in the local tree. On recovery: diff it against force_extraction.py and
  converge to one implementation.
- LAP-CHANNEL CONSISTENCY (order appendix): rollout lap = the 5-point FD
  stencil with the ckpt's recorded lap_scale/log1p (applied in
  features_in) — never spectral. One-off FD-vs-spectral correlation check
  runs at forcing init on one frame; result recorded in the run manifest
  (lap_fd_vs_spectral_check) so the choice is on record as deliberate.
