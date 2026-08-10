# Brinkman penalisation, startup transients, and sponge behaviour

**Status:** working record, 2026-08-10. Every number below was measured on the
campaign's own products; nothing is estimated or carried over from an earlier
convention. Where a number was later found wrong, both values are shown and the
reason for the change is stated.

---

## 1. How the body force is computed, per arm

The four legs do **not** share a force definition, and they must not — each is
computed with the Brinkman treatment that arm actually runs. Using one formula
for all of them is what produced the 83x discrepancy described in §1.3.

| leg | grid | body force computed as |
|---|---|---|
| `DNS` | fine 2048² | its own fine Brinkman penalisation on the fine state |
| `LES` (Hou-Li) | coarse 256² | coarse Brinkman penalisation on its own damped state |
| `SMAG` (Hou-Li) | coarse 256² | coarse Brinkman penalisation on its own damped state |
| `LES-CNN` (`sgs_brink`) | coarse 256² | **total applied body force** = coarse Brinkman patch **+ injected commutator** |

All four are normalised by the **instantaneous** U(t), `C = 2F/(ρ U(t)² D)`,
through a single shared function imported by both extractors. This was verified
rather than assumed: on the constant-U members the C_D ratio equals the raw force
ratio equals the raw integral ratio **to every printed digit** (FPC-const
136.38 / 136.38 / 136.38; cape 42.81; submarine 2068.05). A leg normalising by a
fixed reference U could not produce that identity.

### 1.1 Why `LES-CNN` uses the total applied force

The `sgs_brink` arm is **not penalised the way LES and SMAG are**. It has the
Brinkman commutator injected as its closure, so its body velocity is *not*
driven toward zero — it tracks the filtered truth. Applying the penalisation
formula `∫χ̄ū/η` to that unpenalised state measures a force the arm never
experiences: it comes out **83.1x** the penalised arms and equal to the filtered
truth's body integral. The rig stores that column under the name
`UNPHYSICAL_I_u_coarse_chi`, and it is retained only as the recorded evidence
for why it is not used.

### 1.2 Why the result is comparable to DNS

The total applied force is, by construction, the filtered fine Brinkman force.
It is comparable to the DNS force because **the filter preserves the k=0 mode**,
so `∫G[f] dx = ∫f dx`. This was checked numerically on the campaign's own
products rather than taken from the argument:

| member | ∫χ̄ / ∫χ_fine |
|---|---|
| FPC-const | 0.999999997550 |
| FPCape-const | 1.000000001488 |
| FPSub-sail_3900 | 1.000000000464 |

Equal to 2.5e-9, the float32 storage floor. **No offset to state.**

### 1.3 The mistake this section exists to prevent

Ratios of 128x / 217x / 15.6x / 697x were reported at one point as evidence of a
normalisation bug. They were neither LES nor SMAG: they were the **filtered
truth's** body integral over DNS. Two of them were also formed against a stored
`length` that is not those bodies' D, and are superseded (corrected set
127x / 41.5x / 2165x). The rule that prevents a recurrence: **never form a ratio
against the filtered truth's body integral** — the reference is DNS or the
coarse Hou-Li arm.

---

## 2. The startup transient: a smeared IC being advected out

Every arm restarts from the **filtered truth**. The filtered truth carries
*more* vorticity inside the body mask than outside it, because the specg filter
kernel at scale 8 with `dl = 1.5` is wider than the body boundary:

| member | in-body / exterior rms, fDNS | LES-CNN | LES / SMAG |
|---|---|---|---|
| FPC-const | 3.729 | 3.734 | 0.016–0.106 |
| FPC-telS-A | 1.778 | 1.781 | " |
| FPSub-sail_3900 | 1.266 | 1.352 | " |
| FPCape-const | 1.074 | 1.498 | " |

`LES-CNN` reproduces the filtered truth inside the body to about **two parts in
a thousand** on FPC-const and telS-A. `LES` and `SMAG` at 0.016–0.106 are the
ones departing from truth — they over-damp the body, because they apply raw
coarse Brinkman with no commutator. This is expected behaviour, not a defect.

A penalised arm therefore starts with un-damped velocity inside the obstacle,
and its Brinkman integral starts high and falls as the body clears.

### 2.1 It is advective, not penalty relaxation

| member | LES/DNS at first surviving sample | settled |
|---|---|---|
| FPC-const | 5.8x | 1.59 |
| FPC-telS-A | 3.4x | 1.28 |
| FPCape-const | 2.1x | 1.29 |
| FPSub-sail_3900 | 15.1x | 1.46 |
| FPCape-const_short | 3.4x | 1.64 |
| FPSub-sail_6000 | 16.6x | 1.61 |

The decay takes **400–60,000 η**, i.e. **0.03–0.75 T̄_shed** — orders of
magnitude slower than η ≈ 1e-4. That timescale is the flow **advecting** the
smeared-in velocity out of the obstacle, not the penalty damping it. An earlier
explanation calling it penalty relaxation was wrong and is corrected here.

`DNS` shows no equivalent: it has an impulsive-start spike at its own t=0 (up to
1.1e5x settled, gone within 40–160 η) which sits **5–19 periods before any
statistics window** and contributes zero samples.

### 2.2 What remains after settlement is physical

The steady **26–64%** excess that survives the transient is the **smeared χ̄
edge** — the coarse body's effective boundary is wider and softer than the sharp
fine one, which over-predicts drag. That is the expected sign for an
under-resolved body.

### 2.3 Exclusion rules now in force

Both are stated explicitly rather than left as accidents:

1. **No statistic includes a sample within 1 T̄_shed of a penalised restart.**
2. **The first stored frame of each coarse arm is the restart IC** — bit-identical
   between LES and SMAG, with a body integral **72–123x the record median** — and
   is excluded **before** the dI/dt difference. Excluding it afterwards leaves the
   second sample poisoned.

The window rule had been written **twice, in two files, and the two copies
disagreed**, producing ratios wrong by up to 2.9% (cape 1.042, submarine 1.052).
It now lives in one module imported by every consumer.

---

## 3. Measured drag

Means on the common statistics window; traces themselves are drawn over each
leg's full record.

| member | DNS | LES-CNN | LES | SMAG | CNN/DNS |
|---|---|---|---|---|---|
| FPC-const | 1.678 | 1.698 | 2.676 | 2.539 | **1.012** |
| FPCape-const | 7.973 | 8.419 | 10.301 | 10.065 | **1.056** |
| FPSub-sail_3900 | 0.262 | 0.284 | 0.382 | 0.358 | **1.084** |
| FPC-telS-A | 1.884 | 1.792 | 2.413 | 2.376 | **0.952** |
| FPCape-const_short | 3.412 | — | 5.599 | 5.494 | — |
| FPSub-sail_6000 | 0.228 | — | 0.366 | 0.338 | — |

`LES/DNS` spans **1.28–1.62**, `SMAG/DNS` **1.26–1.59**.

**The headline, stated at the precision the data supports:** LES-CNN recovers the
DNS drag to within about 10%, where LES and SMAG over-predict by 26–64%.

**Sampling error — this bounds what may be claimed.** A one-period block
jackknife puts the error on these ratios at **2.3–6.2%**, and **10% on telS-A**.
The ratios are not meaningful past the second digit, and the ~5% spread in
CNN/DNS across members (1.012 to 1.084) sits **inside** that error. Members may
not be ranked against one another on these numbers.

The two OOD members carry three legs. Their LES-CNN curve is the total applied
body force from the lockstep run, and those runs are still integrating; nothing
was substituted.

**Caveat travelling with the LES-CNN leg:** it sits on DNS for the first several
shedding periods and then separates. That is the Lyapunov clock of the rig's
re-integrated fine twin — means, rms and ratios are sound, while the
instantaneous curve becomes a different realisation after a few periods.

---

## 4. Sponge behaviour, and the LES-CNN wall defect

### 4.1 The sponge is not an edge sponge on every side

Measured on all four members: **left and right are fully covered** — zero
fraction of the edge column falls below the 1e-2 threshold. **Top and bottom are
an interior band**, not an edge sponge:

| member | damping band | undamped above it |
|---|---|---|
| FPC-const, FPC-telS-A | rows 244–255 | none |
| FPCape-const, FPSub-sail_3900 | rows 211–250 | **rows 251–255** |

On the cape and submarine the five rows above the band are never damped. On the
cape DNS the sponge additionally **tapers to zero at the domain edge itself** —
`chi_sponge` peaks at 0.918 but reads **0.0002 in the outermost row** — so a thin
layer of vorticity at the wall is never absorbed and accumulates. That is the
stranded fragment visible above the sponge gap in the submarine profiles, and
the fluid at the top of the cape panels.

### 4.2 `sgs_brink` deliberately withholds the BC/sponge commutator

This is the most consequential finding in this document.

The `LES-CNN` token **is** the `sgs_brink` arm, and that arm **contains no
network**. It injects `Π_jac + commut_brink` only and **deliberately withholds**
`commut_bc`. Its own code comment states the intent: *"the BC/sponge commutator
is deliberately WITHHELD (this arm exists to decide which of the two makes the
slab)"*. `commut` injects the whole commutator.

**It is therefore an ablation arm, and it is what every LES-CNN result rides on.**

The withheld term is small in norm and lethal in structure:

- `|commut_bc| ≈ 0.27` against `|p_nonjac| ≈ 960` — **0.03% of the norm**
- but **single-signed** and **boundary-supported**
- integrated over 554,634 steps it becomes a **+4.5 mean wall sheet**

The split itself is exact where checked: the residual is pointwise max-abs,
2.77e-16 to 4.18e-16, with no drift (first-10 mean 3.01e-16 against last-10
3.04e-16). **Caveat:** `BRINK_VERIFY` covers steps 0–199 of 554,634 —
**0.036% of the run**. Exact where checked, unchecked over the remainder.

### 4.3 What it does to the cape

Accumulated over all frames, wall row, columns 70–235:

| leg | mean ω* |
|---|---|
| **LES-CNN** | **+4.48** |
| fDNS | +0.58 |
| LES | −0.07 |
| SMAG | −0.09 |

Rows 1–3 fall back to 1.07–1.20x truth, so it is a one-to-three-cell sheet
pinned to the wall. The diagnostic detail: **the truth's wall sheet decays
downstream** (+2.72 → +0.06 by x/D ≈ 4) while **the arm's does not**
(+6.57 → +3.76 at the outflow). A persistent, single-signed, non-decaying wall
sheet is not a flow feature. Its structure is a smooth vorticity **dipole**
(sign-flip fraction 0.00, mean sign +1 then −1), not grid ringing — the LES/SMAG
haze around it *is* ringing, at 0.68–0.69.

**Population affected:** cape rows 0–1 hold **397 m_rig pixels (0.83%)**; rows
251–255, the periodic image beneath the wall, hold a further **1,125 px**, also
inside `m_rig`. Combined **3.17% of the scored population**.

Two figures reported earlier are **superseded** and the corrections are recorded
here rather than quietly replaced:

- The image-row pair quoted as arm **+7.61** against fDNS **+1.95** could not be
  reproduced under any stated operator. The measured values, with operator and
  population stated, are **mean ω\* +2.32 (arm) against +0.68 (fDNS)**, rms
  **5.75 against 2.84**, over rows 251–255.
- The wall rows were reported as holding **0 `m_train` pixels**. That is wrong:
  **335 px are inside `m_train`**. The claim that this region lies entirely
  outside the training mask does not hold, and any argument resting on it — the
  upstream reflection band's masking rationale did rest on a genuine 0, this one
  did not — must be re-read accordingly.
- A table giving "rows 1–3 at 1.07–1.20×" had silently mixed an rms into a
  mean-valued column. Both statistics are now stated separately.

### 4.3.1 Mechanism

The cause is the **periodic y-seam**, and it is exact rather than inferred: by
the rig's machine-closed decomposition the only term separating `sgs_brink` from
the wall-exact `commut` arm is the withheld BC/sponge commutator, so the sheet
**is** that term integrated.

The coarse sponge patch is **identically zero on the seam rows**, but the
**filtered fine** patch is not — the Gaussian wraps across the seam, the same
wrap that makes coarse χ read 0.514 at row 0. Acting on the single-signed ground
sheet, that difference is a steady 0.03%-norm **sink that only the truth's budget
contains**. With v ≈ 0 at the wall and the filter absent from the arm, nothing
replaces it, so the arm integrates the imbalance to a saturating offset: +1.78
over the first window, then flat at +2.4 to +4.2 across 554,634 steps.

The slab is one contiguous, smooth, single-signed (+) structure — sign-flip
fraction 0.00, with 92.8% of excess pixels positive — spanning ground rows 0–1
behind the cape plus their periodic image at rows 251–255.

| accumulated mean ω*, cols 70–235 | LES-CNN | fDNS | LES | SMAG |
|---|---|---|---|---|
| row 0 | +4.48 | +0.58 | −0.07 | −0.09 |
| row 0, x/D 6–6.85 (outflow) | +3.41 | +0.01 | −0.65 | −0.90 |
| image rows 251–255 (mean / rms) | +2.32 / 5.75 | +0.68 / 2.84 | +0.44 / 2.07 | +0.43 / 1.90 |

### 4.3.2 Display treatment, and the source fix

Zeroing is replaced by a display-only **y-window crop**: cape panels draw rows
[2, 250] only, so the seam is cut at the frame edge instead of leaving a punched
hole, and the cape sits on the panel floor. Applied identically to fDNS, LES,
SMAG and LES-CNN, derived from χ so the OOD cape inherits it automatically, with
no metric or population touched.

**At source**, adding `commut_bc` costs about one fine patch evaluation plus one
filter per step — but doing so **reconstitutes the `commut` arm exactly** (the
other two withheld terms, `mean_adv` and `jac_order`, are equal and opposite at
norms 14.208 and 14.208 and cancel). `NR_COMMUT_11P` already ran 11 T̄_shed
wall-exact, so a re-run would duplicate existing work. A trained closure cannot
fix this as targeted today: Π_FF contains no `commut_bc` term, and the image rows
hold no training pixels for it to have learned from.

**Metric effect** (k = 1–32, `m_rig` minus those two bands):

| cape LES-CNN | 3 T̄_shed | 11 T̄_shed |
|---|---|---|
| ε | 1.074 → 1.070 | **1.447 → 1.362 (−5.9%)** |
| a | 0.916 → 0.898 | **1.222 → 1.114 (−8.8%)** |
| ρ | 0.306 → 0.297 | 0.154 → 0.159 |

LES and SMAG move **under 0.6%** on both horizons. **The cape's long-horizon
LES-CNN numbers contain this; the 3 T̄_shed ones are immaterial.** Ruling: the
delivered numbers stand and the field plots are treated cosmetically — this
section is the record of what those numbers carry.

### 4.4 Why only the cape

Looked for on every member, not assumed. No body touches row 0 or row 255 on
FPC-const, FPC-telS-A or FPSub-sail_3900; at those rows the arm carries 6e-4 to
2e-2 ω* against a field rms near 3. The submarine **does** show the same
signature at rows 254–255 (arm rms 0.021 against truth 0.0011, **19x**) — same
mechanism, but 300x below the field, immaterial.

That is corroboration rather than an exception: **the omission acts wherever the
BC patch acts, and bites only where the boundary carries real flow** — which is
the wall-mounted cape.

### 4.5 The body itself is attached

For completeness, since "flow under the cape" invites the question: χ > 0.5
reaches row 0 for columns 39–63, so the body is attached to the wall with no gap
to leak through. Three foot cells (columns 38, 64, 65) sit at χ = 0.484, 0.496,
0.442 — just below the 0.5 blanking threshold — and are drawn rather than
blanked, producing a one-cell notch at each foot. At the body centre
χ[row 0] = 0.514, blanked by a margin of 0.014.

The LES-CNN bundle carries no `chi_obs` key, so its mask could not initially be
verified from the bundle — a provenance gap. It was resolved by other means: the
bundle's own `valid` (48,027 px) and `m_train` (39,199 px) arrays are
**bit-identical** to the shared coarse map. **The arm ran the same obstacle.**

---

## 5. Convention sweep: are all quantities computed the same way?

Audit of the code that computes C_d/C_l, correlations, mean statistics and
profiles, checking (a) that a quantity defined once is used everywhere and
(b) that any two fields being compared are compared **at the same time t**.

### 5.1 Metrics are single-source — good

`corr_rel`, `energy_from_enstrophy` and `spectral_identity_residual` each have
exactly **one** definition, in `ml_closure/metrics.py`, imported by every
consumer. Profile construction likewise lives once, in
`analysis/final_rollout/fr_core.py` (`profile_window`) and `fr_sets.py`
(`profiles`, `profiles_by_station`).

### 5.2 Amplitude: derived or measured, and the distinction is guarded

`amplitude_from(rho, eps, a_direct=None)` uses the **measured** `a_direct` when
supplied and otherwise **inverts** the identity `ε² = 1 + a² − 2aρ`. The two
paths are cross-checked against real cells in
`analysis/paper_plots/tests_metric_identity.py`. The function refuses to invert
where the identity cannot identify `a` and demands `a_direct` instead, which is
the correct behaviour — the inversion degenerates as ρ → 0, the same regime in
which cells are **not rankable by norm at all** (below ρ ≈ 0.2 the minimum ε = 1
is attained by predicting nothing).

**This one is sound.** A quantity is not sometimes derived and sometimes
measured without the difference being recorded.

### 5.3 The real gap: a tolerance-guarded frame selector nobody calls

`metrics.nearest_frame(t_available, t_want, *, tol, where='')` exists precisely
to stop silent time mismatches — it returns `(index, t_actual, delta)` and
**raises** when the nearest stored frame is further from the requested time than
`tol`.

**It has one caller** (`ml_closure/nr_nn_figs.py:495`). Every other temporal
selection re-implements `np.argmin(np.abs(t - t_want))` with **no tolerance
check**, so a frame further away than intended is selected silently:

`audit_truth_leg.py:117,180` · `d4_band_ode.py:96` ·
`diag_truth_ringing_isolation.py:80` · `newcase_preflight.py:219` ·
`newcase_reflection_probe.py:134` · `pp_rarm.py:960`

**This is the mechanism behind the two-fDNS-curve episode.** Two rigs requesting
the same instant rounded to *adjacent* stored frames whenever the request
straddled a frame boundary — FPC-const's product is spaced 0.27 while the others
are spaced 0.45 — and nothing complained. Eight comparisons across four members
were predicted exactly by that rule, with no exceptions.

### 5.4 What is NOT a problem, checked rather than assumed

Most `argmin(np.abs(...))` in the delivery path is **spatial**, not temporal —
selecting the nearest station column in `x/D` or `y/D` (`fr_core.py:896,1180`,
`fr_dns.py:216,286`, `fr_sets.py:173,225`, `pp_c2c4.py:216`, `pp_data.py:668`).
That is legitimate and is not a time-alignment risk.

The delivery path does record its temporal pairing: `pp_abcd.py:290` writes
`truth_pairing_offset` into the record, so the offset between an arm's frame and
the truth frame it was paired with is auditable after the fact.

### 5.5 Conventions verified during this campaign

| convention | status |
|---|---|
| C_d, C_l normalised by instantaneous U(t) on every leg | verified — U cancels exactly in the ratio identity |
| one force-coefficient function imported by both extractors | verified |
| window rule single-source | **fixed** — had been duplicated in two files that disagreed, producing ratios wrong by up to 2.9% |
| truth selected by name, not by case ordering | **fixed** — `cases[0]` had made a truth panel's identity depend on build order |
| `truth_leg` verified by content hash | **fixed** — the loader had defaulted a missing label to the value it was meant to verify, passing vacuously on two bundles |
| every arm integrates from the same IC at the same t_start | verified — 45.09 / 45.00 / 45.00 / 44.55, same dt, same n_steps |
| statistics windows shared across legs | **fixed** — the lockstep leg records from `t_start + 1 T̄_shed`, so its mean had spanned a shorter interval |

### 5.6 Recommended, not yet done

Route every **temporal** selection through `metrics.nearest_frame` with an
explicit tolerance. It is a small change and it converts a class of silent error
into a loud one. The delivered figures are not currently believed to be affected
— their pairing offsets are recorded — but the diagnostics that feed decisions
are.

---

## 6. Open items

1. **The `sgs_brink` ablation.** LES-CNN denotes an arm that deliberately omits
   the BC/sponge commutator. `NR_COMMUT_11P` exists on ORCD and reproduces the
   cape wall rows exactly, so a wall-correct reference is available if wanted.
2. **Verification coverage.** The split is confirmed exact over 0.036% of the
   run. A cheap periodic re-check would close that.
3. **Sponge taper.** The damping tapering to zero at the domain edge, and the
   top/bottom band leaving rows 251–255 undamped on cape and submarine, are
   solver-side and unrelated to any closure.
