# ONE CONVENTION — binding for every result, plot, table and log

Adopted 2026-08-06 (Sanaa). Mixed conventions inside a single results
folder cost us a wrong reconciliation and a void diagnostic; this file
ends that. **Anything shown to Sanaa uses these and only these.** A
deviation is a defect, not a style choice, and must be stated in the
artifact itself.

---

## 1. Wavenumber — PHYSICAL, always

```
k_phys = 2*pi*k_idx / L          L = 25.132741  (= 8*pi, FPC / cape / sub)
```

- Every axis label, band edge, table column and log line uses `k_phys`.
- **Never** report a bare mode index as "k". Ring index may appear only as
  a *secondary* column explicitly named `k_index`, never alone.
- Band edges are quoted in `k_phys`. (The legacy `band_table.csv` bands
  `0-10 / 10-25 / 25-50 / 50-85 / 85-128` are RING INDEX — legacy, do not
  copy that scheme into anything new.)
- L019: any spectral quantity meeting a physical constant uses `k_phys`.
  At `L = 8*pi` the index/physical confusion is a factor `(L/2pi)^2 = 16`
  in anything quadratic — large enough to flip a verdict.

## 1a. SPECTRA AXES USE MODE INDEX k (Sanaa override 2026-08-07)

Spectra and shell plots are drawn against the **mode index k**, not
k_phys. Sanaa: physical wavenumber "looks a bit odd" on these axes. The
axis is labelled `k` and the caption/sidecar records `k_phys = 2*pi*k/L`,
L = 25.132741, so the conversion is never lost.

**This overrides section 1 for PLOT AXES ONLY.** Section 1 still binds
wherever a spectral quantity MEETS A PHYSICAL CONSTANT -- band edges in a
table, a dealias ring compared to a viscosity, any quadratic in k. That is
where the factor (L/2pi)^2 = 16 bites, and that risk is unchanged.

## 1b. MATH-ONLY CANVASES (Sanaa ruling 2026-08-07)

Figures carry **no English prose on the canvas** -- no descriptive titles,
no explanatory notes, no population sentence. Permitted on-canvas text:
mathematical symbols and units, station values (`x/D = 1.06`), and SHORT
arm tokens (`fDNS`, `SMAG`, `LES-M1`).

Everything else -- population and its pixel count, provenance, horizon,
frame count, caveats -- moves to the companion sidecar and the manifest.
This overrides the section 2 requirement that the population be named ON
the artifact: the requirement is now satisfied by the sidecar, which must
carry it for EVERY figure. An unrecorded population is still a defect; an
unlabelled canvas is not.

## 2. Population — TWO MASKS, NAMED, NEVER IMPLICIT

Amended 2026-08-07 (Sanaa ruling, after the convention sweep). This
section previously wrote ONE formula and called it "the training mask".
Two different populations are in circulation and that name fits only one
of them; conflating them is how a whole category of "contamination"
survived on pixels the model never saw.

```
RIG mask       m_rig = 1{ chi_obs <= 0.5  and  chi_sponge <= 1e-2 }
               = refilter_specg.build_valid_mask / metrics.rig_valid_mask
               FPC-const: 58,433 px

TRAINING mask  m_train = dataset_piff.RunData.valid = (~strip) & (sdf >= 0)
               = m_rig MINUS the manifest sponge strips and, where the
                 conf sets upstream_mask_x_lo_D, the whole upstream cut
               FPC-const: 34,136 px  (strictly inside m_rig)
```

For FPC-const the difference is 24,297 px, of which **23,912 are upstream
of x/D = -1.5** — the training mask contains *no* pixels there at all
(its column range is x/D ∈ [-1.48, +9.53] against the rig's
[-9.19, +9.61]).

**Which applies where:**

| what is being scored | population |
|---|---|
| **MODEL vs TRUTH** — any metric of a closure's *quality*: correlation, relative error, amplitude ratio, spectra, transfers, Π comparisons, the whole a-priori battery | **`m_train`** |
| **ARM STATE vs TRUTH STATE** — the arm's *solution*: rollout field r.m.s., column profiles, mean statistics, forces | `m_rig` (defensible — the solver solves everywhere) |

Rationale for the first row (Sanaa): *"NN only ever sees training-valid
masked inputs and is only assessed on training-valid-mask target
regions."* Scoring the model outside `m_train` is scoring extrapolation,
and where the closure is identically zero by construction it is not
scoring the model at all.

**Every artifact NAMES its mask and its pixel count.** `m_rig` is not the
default; there is no default. An unnamed population is a defect.

- Applies to truth, prediction, numerators **and** denominators alike, and
  to injected closure fields as much as to losses (L001).
- **Spectra: valid-zero BEFORE the transform**, the same windowing on both
  sides so the comparison is like-for-like. Windowing convolves the
  spectrum, so band content is that of the *windowed* field — stated, not
  assumed (L013).
- Full-frame transforms are **banned** in model-vs-truth diagnostics. The
  model's Pi is zeroed inside the obstacle by construction while truth is
  large there, and the sharp edge dumps that mismatch into the high-k
  shells, where it reads as model error. This is not hypothetical: it
  produced `nr_jspec` v1's err/Pi = 22.6 at `k_phys` 44, which the
  identity `eps^2 = 1 + amp^2 - 2*amp*coh` proves impossible against a
  measured amplitude ratio of ~0.8.

## 3. Non-dimensionalisation

```
Pi*    = Pi_FF * D^2 / U(t)^2          omega* = omega * D / U(t)
u*     = u / U(t) + 1                  psi*   = psi / (U(t) * D)
```

`U(t)` from the member's inlet table; `D` from the coarse `chi_obs`.
`sigma_loc` is fitted on non-dimensional targets, so inverting it returns
non-dimensional — never re-scale a second time (L002).

Note the `+1` in `u*`: the rig's moment maps (`s_u`, `s_u2`, `s_v`, `s_v2`,
`s_uv`) are **rotational, mean-free**, and `U(t)` is carried separately in
`U_series`. A mean-velocity profile plotted as `u*` is therefore dominated
by the constant free stream and will look like agreement even when the
rotational field is 2x wrong. Wake-core statistics must be reported
alongside it — never `<u>/U` alone (2026-08-07: this hid a 1.3-2.1x u_rms
error and a sign-flipped `<u'v'>`).

## 3a. Vorticity colour scale — FIXED, TWO SCALES BY HORIZON

Sanaa ruling 2026-08-07 (final). Every FPC vorticity panel uses a FIXED
symmetric scale on `omega*`, centred at 0, `seismic`:

```
LONG-TERM panels (full rollout, last frame)   vmin = -3,   vmax = +3
SHORT-TERM panels (3 T_shed)                  vmin = -1.5, vmax = +1.5
```

Both centred at zero. The short horizon gets the tighter scale because the
field has not yet developed its extremes there; the long horizon needs the
wider one. A panel states which scale it uses and its saturating fraction.
**Free scaling is banned for vorticity.** Measured on the DNS frame:
range `-189.9 .. +206.8` while the 99th percentile of `|omega*|` is
`1.67`, so a full-range map places 99% of pixels inside 1% of the colour
bar and the field renders as empty white. The extremes are the Brinkman
penalization sheet at the body — not flow — so they must never set the
scale. At `[-3, 3]` about 0.7% of pixels saturate (DNS 0.68%, fDNS 0.76%
at t = 103.95; 0.78%/0.89% at 3 T_shed); panels state the saturating
fraction rather than hiding the clip. Other geometries need their own
ruled limit — cape has D = 2.6471 so omega* scales differently; 3 must
NOT be assumed to transfer to cape or sub. Pick theirs by the same
criterion (~1% saturation on the valid population), state the number and
how it was chosen, and have it ratified.

## 3b. Field plots — at 3 T_shed

Every instantaneous field panel (DNS, fDNS, any arm) is plotted at
**t - t_start = 3.0 T_shed**, or the saved frame nearest it, and the panel
states the frame's actual time. Sanaa's ruling 2026-08-07. Rollout field
saves must therefore place a frame near 3 T_shed. Colour for vorticity is
the fixed scale of section 3a (NOT full-range `TwoSlopeNorm` — that is
what emptied the panels); `origin='lower'`; masked pixels blank, never
zero.

## 4. Filter

Deployed `specg` chain, `dl = 1.5`, all-Gaussian, **radial**, no sharp
cutoff; coarsening by spectral truncation to the coarse square, not
avg-pool. `G[...]` always denotes this operator.

## 5. Jacobian

- `j32` = 3/2-padded product, **always unmasked** (the ruled `jac32`
  convention), including as `Pi_jac`'s coarse leg.
- Fine-side quantities are dealiased ON THE FINE GRID, then filtered once,
  and **never** re-dealiased — the filter already band-limits (L007).
- `NR_DEALIAS_JAC` masks `j32`'s output inside `_base_source` only. It must
  stay OFF whenever `Pi_jac` is injected, or the cancellation leaves
  `-[J32 - dealias(J32)]`, an unbalanced negative high-k source.

## 6. Error metrics

```
eps(k) = || arm - truth ||_shell / || truth ||_shell     (complex difference)
amp(k) = || arm ||_shell / || truth ||_shell
eps^2  = 1 + amp^2 - 2*amp*coh          <- record amp separately; this
                                           identity recovers coherence AND
                                           is a free consistency check
```

Never report a ratio of independently-summed band energies as an "error":
a fully decorrelated field with the right spectrum scores ~1.0 on it.
Signed quantities (`Pi`, `T_Z`, `T_E`, `epsZ`) are compared as
sign-coherent lobes, never as a ratio whose denominator crosses zero
(L005).

## 7. Reference rates

`sigma_coarse = 0.705/t`, `sigma_intrinsic = 0.575/t` (`docs/PAPER_NUMBERS.md`).
Drawn as reference lines, never as fits.

## 8. Field panels are drawn at 3 T_shed

Adopted 2026-08-07 (Sanaa: "the DNS/fDNS plots actually look good at 3T.
Whenever we plot these fields, let's plot them at 3T").

```
t_panel = t0 + 3 * T_shed        t0 = start of the averaging window
```

- Applies to **every** panel showing a 2D field — vorticity, velocity,
  `Pi`, error maps — in every geometry.
- **Never "the last stored frame".** That is a different physical time in
  every run (19 T_shed for the 20-period FPC rollout, 10 for the cape
  one), so two members' field panels are not comparable and the later
  ones show a fully decorrelated arm as if that were the model's steady
  behaviour.
- The frame is chosen from the frames the run actually stored, nearest to
  `t_panel`; the panel states the time it was drawn at.
- Implementation: `pp_style.FIELD_SNAPSHOT_PERIODS`, consumed by
  `pp_rarm._field_frame`. One constant, one selector.

## 9. Model-side `Pi` must be the closure that was injected

A recorder that writes the scheme residual `p_n` on the model side stores
a different physical object under the model's name (L010). Before any
`Pi`-derived model curve is drawn, the loader compares
`rms(Pi_model)` against `rms(Pi_reference)`; a ratio above 100 fails the
gate and every figure whose model curve is a `Pi` field is **withheld**,
not captioned. The reference side is unaffected.
(`pp_rarm._arm_pi_integrity`, `pp_apriori._require_arm_pi`.)

## 10. NOTHING STORED IS EVER INJECTED DURING A ROLLOUT

Sanaa ruling 2026-08-07, binding, no exceptions.

**Every term added to the coarse state during a rollout is COMPUTED AT
TIME t from the live truth and coarse states.** The sub-grid term, the
Brinkman term, the sponge/BC term, any commutator, the NN closure — all of
it. A stored `Pi` array read from disk and interpolated between saved
frames is **NOT ADMISSIBLE** as an injected quantity.

```
Pi_jac(t) = Jbar(t) - j32(qbar(t))          <- computed, every step
Pi        = (1-w) * r.pi[j] + w * r.pi[j+1] <- BANNED as injection
```

Why: a stored array is sampled at the save cadence, so injecting it adds
interpolation error at a timescale unrelated to the solver's; and it
silently decouples the injected term from the state it is supposed to be
closing, which makes the arm untraceable to any equation. `sgsonly`,
`commut` and `sgs_brink` are correct by construction (they recompute);
`ClosureForcing.true_closure` reads `r.pi[j]` and is therefore an A-PRIORI
diagnostic path only, never a rollout arm.

Stored fields remain fine for the things they are: the truth REFERENCE a
metric compares against, targets, and post-hoc diagnostics. The rule is
about injection.

## 11. Axis scaling — spectra log-log, transfers linear

Sanaa ruling 2026-08-07.

- **Spectra** (`E(k)`, `Z(k)`, and any positive-definite spectral density)
  are plotted **log-log**. Always.
- **Transfers** (`T_Z`, `T_E`, `Pi` spectra, `epsZ`, anything that changes
  sign) are **NOT** log-log — they carry negatives, and a log axis either
  drops the backscatter lobe silently or forces an arbitrary clip. Use a
  linear y-axis, or symlog with the linear threshold stated on the panel.
- Never plot a signed quantity on a log axis and never take `|.|` of a
  signed transfer to make it fit one; the sign IS the physics (L005).

## 12. No small-over-small ratios

Sanaa ruling 2026-08-07. A ratio whose denominator is near zero is not a
measurement.

- Before forming any ratio, report the DENOMINATOR's absolute magnitude
  next to it. A ratio is only quotable where the denominator is a
  meaningful fraction of the field's own scale.
- Free-stream and upstream regions have truth `omega*` rms ~3e-4 against a
  wake ~1.3. Ratios there reached 1.4e7 and meant nothing: 0.28% of the
  variance divided by near-zero. Report the ABSOLUTE excess there, not a
  ratio.
- Guard in code: where a ratio is unavoidable, mask or flag entries whose
  denominator falls below a STATED floor, and put the floor on the figure.
  Never let a near-zero denominator manufacture a headline number.

## 13. Means are subtracted before fluctuation statistics

Sanaa ruling 2026-08-07, after a `<u'v'>` sign flip and a 2x `u_rms` error
went unnoticed behind a free-stream offset.

```
u_rms   = sqrt(<u^2> - <u>^2)          NEVER sqrt(<u^2>)
<u'v'>  = <u v> - <u><v>               NEVER <u v>
```

- Every fluctuation statistic is a CENTRAL moment. The rig stores raw
  accumulators (`s_u`, `s_u2`, `s_uv`, ...); divide by `n_stats` first,
  then centre.
- The moment maps are ROTATIONAL (mean-free) with `U(t)` carried separately
  in `U_series`; `<u>/U = <u_rot>/U + 1`. Report wake-core values beside
  any full-column mean, per section 3.
- Correlations are computed on the CENTRED fields unless the quantity is
  intrinsically zero-mean (vorticity on a periodic domain is; velocity is
  not). State which, per quantity.

## 14. Force coefficients — per-arm body treatment, common windows

Sanaa rulings 2026-08-10, after the LES-CNN "drag" read 83x under the
penalisation formula and LES/DNS read 5.8x-16.6x at the first sample.

- Each arm's C_D/C_L is computed from the body treatment THAT ARM RUNS:
  `DNS` = its own fine Brinkman; `LES`/`SMAG` = coarse penalisation on
  their own damped states; `LES-CNN` (`sgs_brink`) = the TOTAL APPLIED
  body force (coarse patch + injected commutator = the filtered fine
  force; comparable to DNS because the filter preserves k=0, verified to
  2.5e-9). The penalisation integral on the unpenalised sgs_brink state
  is a force that arm never feels and stays stored only under its
  `UNPHYSICAL_` key.
- Never form any ratio against the filtered truth's body integral. The
  reference for force ratios is `DNS` or the coarse Hou-Li arm.
- Normalisation is the INSTANTANEOUS `U(t)` on every leg, through the one
  shared `force_extraction.coefficients` path.
- TRACES are drawn over each leg's full record (raw probes, no
  averaging). STATISTICS are computed on the COMMON window across legs.
  Excluded by rule, not luck: the restart-IC frame (dropped BEFORE any
  differencing) and every sample within 1 T_shed of a penalised restart,
  plus the data-driven settlement trim. All window rules live in ONE
  module, `ml_closure/nr_force_window.py`.
- Both views are delivered: full-record (F1/F2) and post-settlement (F3).
- Every quoted ratio travels with its block-jackknife error (2-9% at
  current record lengths; 10%+ on telS-A). Ratios are not meaningful past
  the second digit; differences inside the error are not results.

## 15. Field-panel boundary handling (Sanaa approval 2026-08-10)

- The BODY is zeroed on display inside `chi_obs > 0.5` on EVERY panel
  including the fDNS truth (the filter smears wake vorticity into the
  body; displaying it invites misreading). Display-only; `m_rig` already
  excludes the body, so no metric moves.
- SPONGE regions are zeroed on display, including any undamped rows
  between an interior damping band and the domain edge (cape/submarine
  rows 251-255 -- the band spans 211-250 there and the taper reaches
  0.0002 in the outermost row, so the strip is never absorbed).
- Where a wall-mounted body meets the periodic y-seam, the panel is
  CROPPED (cape: draw rows [2, 250]) rather than punched: the seam is cut
  at the frame edge so the body sits on the panel floor. chi-derived, so
  new members inherit it; applied to ALL legs identically; recorded in
  provenance. Approved on the cape set 2026-08-10; every future field
  plot follows the same handling.
- All of the above is DISPLAY ONLY. Populations and metrics are never
  touched by a display mask, and the record states what was blanked and
  by which inequality.

## 16. Delivery layout

Every case ships a `favorite_plots/` directory in the `Fpc_cst` layout --
`priori/` + `posteriori/`, each with `field_plots/` and `mean_stats/`,
filenames matching the reference set. Produced BY the delivery path
(`make_final_rollout`), not by a hand pass, so new members (including OOD
cases) come out in the layout with no further instruction. A case missing
a source figure leaves the slot absent -- never a substitute from another
member. Vorticity ranges are each member's own CONVENTIONS 3a pick,
logged per copy, unless Sanaa rules a specific value (telS-A: 1.5).
