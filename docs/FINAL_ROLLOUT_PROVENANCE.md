# FINAL ROLLOUT DELIVERABLE — provenance record

Companion to `C:\Users\mouza\Downloads\Final_rollout_constant_results\`.

That folder is **PNG only**: no sidecar, no `.md`, no `.csv`, no `.pdf`,
and no English on any canvas (CONVENTIONS 1b, narrowed by Sanaa's ruling
of 2026-08-07 — the record is still mandatory, only its location moved,
and this file is that location).  Everything a caption used to carry —
population and pixel count, run directory, host, frame count, averaging
window, saturating fraction, caveats — lives here.

Built by `analysis/final_rollout/make_final_rollout.py`
(`fr_core.py` / `fr_sets.py` / `fr_dns.py` / `fr_fields.py`).  The
machine-readable record of each build is the JSON the driver prints; the
per-member copies are `analysis/final_rollout/rec_<member>.json`.

CURRENT state, after the **2026-08-08 COMPLETION round (section I, the
last section of this file)**: **865 PNGs, zero non-PNG files**,
283 / 291 / 291 on FPC / FPCape / FPSub, with an IDENTICAL 32-file set 06
on all three.  The COUNT is unchanged from the 2026-08-07 DNS-FORCE round;
what section I changed is the CONTENT — FPC's sets 01–05 were rebuilt (the
H round was interrupted mid-rebuild) and set 06 was re-rendered on all
three geometries because it had been delivered before the H4 palette
reached its engine.  Read sections H and I together: H is the ruling, I is
the round that got it onto every canvas.

(It was 844 after the EXTRACTION round.)  Earlier state, retained for the history below:
**844 PNGs, zero non-PNG files**, verified by the driver's own
delivery walk on each of the three builds and independently by a
filesystem sweep of the whole tree (`find … ! -name '*.png'` → 0).
Per geometry: FPC 276, FPCape 284, FPSub 284.  The growth over the 589 of
the revision round is the full-frame profile twins (section E1) and the
two new battery figures `C2_probe_timeseries.png` and `C4_forces.png`.

```
         01_SMAG  02_LES  03_fDNS_vs_DNS  04_LES-CNN  05_COMBINED  fieldplots  total
FPC          23      22         12            22          22           90       191
FPCape       25      24         12            24          24           90       199
FPSub        25      24         12            24          24           90       199
```

(was 205 before this round: 15/14/6/14/14 on FPC and 17/16/6/16/16 on the
other two.  The growth is the second profile layout, the extra short-horizon
ranges, and the `fieldplots` tree.)

---

# THE 2026-08-07 REVISION ROUND

Sanaa's revisions, in the order she gave them.  Everything below this
heading is new; everything after it is the record as it stood, amended in
place where a revision touched it.

## R1 — mean profiles: a SECOND layout, both shipping

`profile_<q>.png` is unchanged: all stations on one axes.  Alongside it
`profile_<q>_by_station.png` puts **one subplot per `x/D` station with all
compared arms drawn together inside it** — the comparison at a fixed cut,
where the first layout reads the streamwise development.

The two figures are the same numbers.  `fr_sets.profiles_by_station` calls
`Case.profile` identically to `fr_sets.profiles`, and in set 03
`fr_dns.build` computes each curve ONCE and draws it into both figures, so
a disagreement between the two layouts would be a defect and not a
finding.  Colour encodes the ARM in the per-station layout (the station is
the panel and needs no further encoding) and the STATION in the
all-stations layout (a sequential ramp — the stations are ordered).

## R2 — no literal "rms" on any canvas

The operator is written out instead of named.  Every string was checked
against its producer (L014 — a label asserting something the code does not
do is a defect even where the code is right):

| was | is | what the code does |
|---|---|---|
| `rms_y(ω*)` | `[⟨ω*²⟩_{y,t}]^{1/2}` | `Case.col_rms_omega`: `⟨ω²⟩` accumulated over the stat frames ÷ `n_stats` (time average), averaged over the VALID cells of the column (y average), then the square root.  Both averages sit under one radical because both are inside it in the code. |
| `rms_y(ω*) − rms_y(ω*_fDNS)` | `[⟨ω*²⟩_{y,t}]^{1/2} − [⟨ω*_fDNS²⟩_{y,t}]^{1/2}` | difference of the two column quantities, arm − fDNS |
| `u_rms/U`, `v_rms/U` | `[⟨u′²⟩]^{1/2}/U`, `[⟨v′²⟩]^{1/2}/U` | `sqrt(⟨u²⟩ − ⟨u⟩²)/U` — CENTRAL, CONVENTIONS 13 |
| `⟨u_rot⟩/U` | `⟨u⟩/U − 1` | `Case.profile` returns `mu/U` for the rotational panel and `mu/U + 1` for the total one; the two labels differ by exactly 1 and now say so |

Verified by RENDERING and READING the canvas, not by grepping the source:
`FPC/05_COMBINED/colrms_omega.png` and
`FPC/03_fDNS_vs_DNS/profile_u_rms_by_station.png` were opened and read.
No literal `rms` survives anywhere.

## R3 — the 3 T_shed field panels also at ±2 and ±3

`vlim_short` gains 2.0 and 3.0 on all three geometries, so the short
horizon now ships at `range1.5`, `range2`, `range3` (plus the
member-specific wide limit on cape and the submarine).  The range is in
the FILENAME, as before, because the canvas may carry no English.

## R4 — OBSTACLE BLANKING, and why the halo was there

**The masks were never wrong.  Do not change them.**

Measured on `FPC-const`: `~m_rig` is 7,103 px, of which **6,976 are the
sponge frame** and exactly **127 are the body** — and 127 is precisely
`chi_obs > 0.5`.  Zero pixels of the `~m_rig` exclusion lie within 8 cells
of the body's bounding box.  There is no annulus of extra blanked pixels
at the body, on any of the three geometries.

The white ring was a RENDERING artifact.  The panel wrote `np.nan` inside
the mask and drew with `imshow(interpolation='gaussian')`, and Gaussian
interpolation **blends NaN outward**: every masked region grew a soft
collar of undefined pixels, and the traced contour sat inside it.  That
collar was the ring.

Fix, exactly as Sanaa specified — and it is the right fix for the real
cause, because 0 interpolates and NaN cannot:

- a field panel sets `ω*` to **0** inside the coarse Brinkman obstacle
  (`chi_obs > 0.5`) and blanks **nothing else**.  On `seismic` centred at
  0 that is the neutral colour, so the body reads blank against a seamless
  background.  The sponge frame and the upstream cut are now DRAWN.
- the outline is traced from the same `chi_obs` at its 0.5 contour — a
  circle for the cylinder because `chi_obs` is one, a traced contour for
  cape and the submarine because theirs are not.  No shape is ever
  assumed.
- `interpolation='gaussian'` is KEPT.  With no NaN in the array there is
  nothing for it to spread, and the rendering was re-read to confirm the
  ring is gone (`FPC/05_COMBINED/fields_3Tshed_range1.5.png`, cropped to
  the body at 3×).  `'nearest'` was not needed and is not used.

One side effect, measured and worth knowing: the ±190 extremes CONVENTIONS
3a warns about are pixels INSIDE `chi_obs > 0.5`.  With the body zeroed,
the largest `|ω*|` on an FPC canvas falls to **12.4 – 14.0**, which is why
the `free` panels in `fieldplots/` are legible rather than empty.

### THE DISPLAY MASK AND THE METRIC POPULATION ARE DIFFERENT OBJECTS, DELIBERATELY

Sanaa, 2026-08-07: *"agree with u this is just a plotting thing and not at
all a metrics change thing."*

**CONVENTIONS 2 is untouched.**  `m_train` scores model-vs-truth;
`m_rig` scores arm-state-vs-truth-state.  Every metric in this deliverable
is computed on the RAW field over its ruled mask — never on the display
array.  `fr_core.display()` exists only to build a picture, and
`fr_core.field_panel` deliberately measures its saturating fraction on the
raw field over `m_rig` rather than on the drawn array, so that the
reported fraction cannot drift with a display rule.

This note is load-bearing.  Without it the next reader "fixes" the metrics
to match the pictures and every number in the campaign moves.

**Evidence that nothing moved (L003):** the new `rec_FPC-const.json` was
compared scalar-by-scalar against the delivered pre-revision record for
every key present in both — saturating fractions, r.m.s. ratios, banded
`Z` ratios, `ε`/`a`/`ρ`, the transfer numbers, every profile wake-core
value.  **Every scalar is bit-identical.**  (It has to be: the old code
NaN-ed outside `m_rig` and then selected `[case.valid]`, which returns the
same pixels the new code takes from the raw field.)  The single check is
`analysis/final_rollout` + the comparison script; the result is
`IDENTICAL — no scalar moved`.

**No figure in this deliverable derives a number from the blanked field.**
That was checked function by function: `fields`/`fields_row` take their
r.m.s. ratio from the raw field over `case.valid`; `col_rms`, `spectra`,
`profiles`, `error_spectra` never see the display array at all;
`transfer` uses `m_train`.  The only quantity that ever touched the drawn
array was the saturating fraction, and it is now taken from `m_rig`
explicitly.

### A footnote on the two `D`s in circulation for FPC

They are the same body measured two ways, not a discrepancy:
`D = 1.24841` is the **half-height** diameter (`chi_obs > 0.5`, 127 px) and
`D = 1.25637` is the **area-equivalent** (`∫χ dA`), which matches the
nominal `L/20 = 1.256637` to four digits.  CONVENTIONS 3 rules the
half-height value and that is what every figure uses.  Separately, the
filter genuinely does blur the body: the coarse `chi` SUPPORT (`chi > 0.01`)
is `D = 1.6468`, 31% wider in diameter and 1.72× in area than the sharp
body — a real halo, but not the one the valid mask removes and not the one
that was on the canvas.

## R5 — CAPE: the top of the domain is zeroed.  What was found, and where the cut lands

**Finding.**  Cape's valid mask has a fully-blank sponge band at rows
**211 – 250** (`y/D` 7.295 … 8.742).  Above it, rows **251 – 255**
(`y/D` **8.779 … 8.927**, `y` 24.64 … 25.03, the last five of 256 rows)
are valid again and carry a ribbon of intense vorticity, cut off from the
rest of the flow by the band.  It is not flow.  The cape body occupies
rows 0 – 40 and row 255 is periodically adjacent to row 0, so the ribbon
is the **periodic image of the Brinkman penalization sheet at the body's
base** — exactly the quantity CONVENTIONS 3a says must never reach a
panel.

**How the extent was determined — measured, not chosen.**  The cut is the
set of valid rows that the topmost fully-blank band separates from the
main valid block; that is a structural definition, read off `m_rig`, with
no free number in it.  Whether such a strip is spurious is then MEASURED
on the member's own stored `fDNS`, as the ratio of the strip's r.m.s.
`|ω*|` to the sponge band's:

| member | strip rows | strip `y/D` | strip r.m.s. `ω*` (fDNS 3 T_s / final) | sponge-band r.m.s. | ratio | whole-`m_rig` r.m.s. | cut? |
|---|---|---|---|---|---|---|---|
| FPC-const | — | — | — | — | — | — | no strip: the blank band reaches row 255 |
| **FPCape-const** | **251 – 255** | **8.779 … 8.927** | **2.633 / 2.588** | 0.0027 / 0.0045 | **963 / 579** | 3.318 / 2.878 | **YES** |
| FPSub-sail_3900 | 251 – 255 | 3.073 … 3.173 | 0.0011 / 0.0010 | 0.0012 / 0.0011 | **0.9 / 0.9** | 2.421 / 2.400 | no |

The gate is `WRAP_MIN_EXCESS = 50` and it sits in a two-decade gap between
the only two members that have a strip at all, so it is not a tuned knob.
Cape's strip carries as much r.m.s. vorticity as the entire valid domain
does (2.63 against 3.32) in five rows, reaching `|ω*| = 22.3` on the
stored fDNS and **54.9** on the `LES-CNN` arm at its final horizon — off
every ruled scale.  The submarine's strip sits at the ambient far-field
level (`0.001` against a domain 2.4) and is left alone; FPC has no strip.

**Scope of the cut: FIELD PANELS ONLY.**  It is applied in
`fr_core.display`, alongside the obstacle blanking, and therefore obeys
the same separation as R4 — no metric, table, spectrum or profile in this
deliverable changes.  Cape's `m_rig` is still 48,027 px and every number
in its record is computed on it.  The decision is taken once per member on
the fDNS (arm-independent), so every panel of a member is consistent.

## R6 — the `fieldplots/` chooser tree

New, inside each geometry folder, built by `fr_fields.py`:

```
fieldplots/
  SMAG/        T3/  Tend/
  LES_nomodel/ T3/  Tend/
  LES_CNN/     T3/  Tend/
  Combined/    T3/  Tend/
```

`T3` is the ruled 3 T_shed panel (CONVENTIONS 3b/8).  `Tend` is **that
arm's own final stored horizon**, which is not the same physical time for
every arm of a geometry, so the integer `T_s` is written into every
filename: `omega_T3_range3.png`, `omega_T20_free.png`, …

Nine colour scalings per leaf, one PNG each, the range in the filename:
`free` = symmetric `±max|ω*|` **of the canvas** (i.e. after the obstacle
zeroing, and the measured value is in the per-member JSON), then the fixed
symmetric `±1.5, 2, 3, 5, 7, 10, 20, 30`.

CONVENTIONS 3a bans free scaling for vorticity in the deliverable proper
and **that ban stands**; `free` is here because Sanaa asked to see it
beside the fixed ones while choosing, and its measured maximum is
recorded, so an empty panel would be a datum rather than an accident.  In
practice the obstacle zeroing makes it usable — FPC's free maxima are
12.08 – 14.03 rather than ~190.

`Combined/` draws `fDNS` and then the arms sharing the horizon side by
side, and ships **two versions of every scaling**: `shared` (one colour
bar for the row — at `free`, one limit taken over all panels) and `own`
(a colour bar per panel — at `free`, each panel on its own full range).

## R7 — error spectra: the mathematics on the y axis

Each panel now states the expression it computes, with `m` the population
indicator and the difference taken **arm − fDNS** in the label exactly as
in `fr_core.eps_amp_rho` (that orientation is used everywhere):

```
ε(k) = [ Σ_{|k|} |F{ m (ω* − ω*_fDNS) }|²  /  Σ_{|k|} |F{ m ω*_fDNS }|² ]^{1/2}
a(k) = [ Σ_{|k|} |F{ m ω* }|²             /  Σ_{|k|} |F{ m ω*_fDNS }|² ]^{1/2}
ρ(k) = (1 + a² − ε²) / 2a
T_Z(k) = Σ_{|k|} Re conj(F{ m ω }) F{ m Π }
```

`ρ` is written as the identity because that is how it is obtained —
recovered from CONVENTIONS 6 rather than measured a second way, so the
identity stays a free consistency check instead of becoming an independent
claim.  `F` is `rfft2(·, norm='forward')`; the field is valid-zeroed
BEFORE the transform, the same windowing on both sides (CONVENTIONS 2,
L013).  The population is `m_rig` for `ε`/`a`/`ρ` (arm state vs truth
state) and `m_train` for `T_Z` (model vs truth) — unchanged by anything in
this round.

Verified by rendering and reading
`FPC/05_COMBINED/error_spectra_3Tshed.png`.

---

## Tokens

The complete on-canvas vocabulary; nothing else appears anywhere.

| token | what it is |
|---|---|
| `fDNS` | the stored filtered-DNS product, `DNS_LES_s8_specg_jac32_dl15.npz` |
| `DNS` | the unfiltered fine 2048² record, `DNS.npy` |
| `LES` | coarse solver, no closure, with the grid-scale (Hou-Li) filter |
| `SMAG` | Smagorinsky `C_s = 0.15`, with the grid-scale filter |
| `LES-CNN` | the `sgs_brink` arm — exact sub-grid term + exact Brinkman commutator, recomputed each step from the live fine twin; **contains no network**.  Sanaa's naming ruling of 2026-08-07, used knowingly so it lines up with her other LES-CNN models.  No collision with the real network arm (`04_nn_houli`), which is not in this deliverable. |

**`sgs_brink` IS AN ABLATION ARM — its injection is INCOMPLETE, by
construction** (2026-08-10).  It injects `Pi_jac + commut_brink` and
**deliberately withholds the BC/sponge commutator**, in its own words
(`nr_perfect_run.py`, `SGS_MODE == 'sgs_brink'`): *"the BC/sponge
commutator is deliberately WITHHELD (this arm exists to decide which of
the two makes the slab)"*.  The mean-advection and jacobian-order terms
cancel (both 14.208), so that one term is the whole omission.  `commut`
injects the full commutator and is the only complete arm; on the same rig
it reproduces the cape's wall row exactly (arm − truth = 0.000 at all
277,317 wall-probe samples over the full 69.3 time units).

The withheld term is **0.03% of the norm** (`|commut_bc|` ≈ 0.27 against
`|p_nonjac_open|` ≈ 960) — but it is **single-signed and boundary-
supported**, which is how 554,634 steps of it integrate into a **+4.5
vorticity sheet on the wall row** of **FPCape-const**, the one member
whose Brinkman body is mounted on the domain edge (fDNS carries +0.58
there; LES −0.07, SMAG −0.09).  The affected bands — the wall band and its
periodic image beneath the wall — are **3.17% of `m_rig`** and **remain
inside the scored population**, so the delivered cape numbers contain the
defect and stand as delivered.  Recorded fact, not a correction: LES-CNN
amplitude at 11 T_shed is 1.222 on `m_rig` as delivered, 1.114 with the
two bands removed.

On the cape **field plots only**, the band is zeroed on every leg alike
(`fr_core._wall_rows`, `WALL_DISPLAY_MASK`).  That is **cosmetic
containment, not a fix**: it changes no computed quantity, no population
and no metric, and it touches no other figure family.  The band is derived
from the member's own χ map, so the OOD counterpart `FPCape-const_short`
(mseas 1851165, `NR_SGSBRINK_33P`), which runs the same arm and will carry
the same sheet, is blanked automatically with no further edit.

**No Strouhal number is printed anywhere.**  The flow is 2D and
Brinkman-penalized and Brinkman adds error above Re ~ 1000, so an St on a
canvas would read as a claim the geometry does not support.

Times are non-dimensional and integer on the canvas (`t/T_s = 3`, never
`3.000`, never a raw `t`).  The real time of every drawn frame is in the
per-member JSON.

## Geometry — D from `chi_obs`, never from the manifest

Every `D`, `x_c`, `y_c` is derived from that member's own coarse
`chi_obs` by the rig formula (`ml_closure/nr_common.valid_mask_from_chi`)
and asserted at configure time against the registry in `fr_core.GEOM`.

| member | key | D | x_c | y_c | T_shed | t_start |
|---|---|---|---|---|---|---|
| FPC-const | FPC | 1.24840878 | 12.550137 | 12.550137 | 2.9724019 | 45.09 |
| FPCape-const | FPCape | 2.64711621 | 5.024966 | 1.402988 | 6.3026576 | 45.0 |
| FPSub-sail_3900 | FPSub | 3.91973871 | 7.436112 | 12.598207 | 9.3327112 | 45.0 |

**Cape's `DATASET_MANIFEST.md` says `D = 1.0` and `1.256637`.**  Against
the correct 2.6471 a manifest read is a 7.01× error on anything quadratic
in `D` (any `Π*`) and a 2.1× error on `ω*`.  The manifest is never read.

## Populations

| member | `m_rig` | `m_train` |
|---|---|---|
| FPC-const | 58,433 px | 34,136 px |
| FPCape-const | 48,027 px | 39,199 px |
| FPSub-sail_3900 | 47,346 px | 43,028 px |

Per CONVENTIONS 2 as amended: **arm state vs truth state** (column r.m.s.,
profiles, spectra, field panels, ε/a/ρ of the solutions) is scored on
`m_rig`; **model vs truth** (the `T_Z` transfer figures) on `m_train`.
Spectra are valid-zeroed *before* the transform, the same windowing on
both sides.

These are the POPULATIONS OF THE NUMBERS.  Since 2026-08-07 a field panel
BLANKS a different (much smaller) set than it SCORES — see R4 — and the
two are deliberately distinct objects.  Nothing in the table above changed
when the display rule did.

## Sets 01 / 02 / 04 / 05 — the rollout arms

| member | token | host | run directory | n_stats | averaging window |
|---|---|---|---|---|---|
| FPC-const | SMAG | mseas | `<DNS root>/FPC-const/NR_ref_smag_cs0.15_houli_20p` | 48 | 45.09 – 103.84 |
| FPC-const | LES | mseas | `<DNS root>/FPC-const/NR_ref_none_houli` | 48 | 45.09 – 103.84 |
| FPC-const | LES-CNN | ORCD | `<ORCD data>/FPC-const/NR_SGSBRINK_20P` | 55 | 46.34 – 104.54 |
| FPCape-const | SMAG | mseas | `<DNS root>/FPCape-const/NR_ref_smag_cs0.15_houli_11p` | 111 | 45.0 – 113.75 |
| FPCape-const | LES | mseas | `<DNS root>/FPCape-const/NR_ref_none_houli_t45` | 111 | 45.0 – 113.75 |
| FPCape-const | LES-CNN | ORCD | `<ORCD data>/FPCape-const/NR_SGSBRINK_11P` | 118 | 45.62 – 114.33 |
| FPSub-sail_3900 | SMAG | mseas | `<DNS root>/FPSub-sail_3900/NR_ref_smag_cs0.15_houli_8p` | 120 | 45.0 – 119.38 |
| FPSub-sail_3900 | LES | mseas | `<DNS root>/FPSub-sail_3900/NR_ref_none_houli_t45_8p` | 120 | 45.0 – 119.38 |
| FPSub-sail_3900 | LES-CNN | ORCD | `<ORCD data>/FPSub-sail_3900/NR_SGSBRINK_8P` | 120 | 45.62 – 115.62 |

`<DNS root>` and `<ORCD data>` are the two paths in `PATHS.md`.  The
no-filter runs (`NR_ref_smag_cs0.15_20p`, `NR_ref_none`) exist and are
**never drawn**: `fr_core` has no token for them, so a canvas cannot name
one.

The mseas reference arms and the ORCD lockstep arm do **not** share a
frame set (48 frames over 45.09–103.84 against 55 over 46.34–104.54 on
FPC), and their two truth averages differ by up to 14.5% in the wake
column r.m.s.  Every distinct truth average is therefore drawn, in the
one `fDNS` ink, rather than one being drawn and called the truth for all
three.  Field rows admit an arm within `HORIZON_TOL_TS = 0.50 T_s` of the
reference panel — both satisfy the integer claim the canvas makes — and
each panel's exact time is in the JSON.

Field colour ranges are stated in the FILENAME because the canvas may
carry no English.  Short horizon `[-1.5, 1.5]`, **and since R3 also
`[-2,2]` and `[-3,3]`**; long horizon at `[-2,2] / [-3,3] / [-5,5]` on FPC
and at the member-specific set on cape and the submarine (CONVENTIONS 3a
forbids assuming FPC's limit transfers: measured p99 `|ω*|` is 2.13 on FPC
against 12.62 on cape and 13.02 on the submarine).  Saturating fractions
are in the JSON, measured on `m_rig` over the RAW field.

## Set 03 — `fDNS` against the unfiltered `DNS`

Six profile figures per geometry: `profile_u_mean_total`, `profile_u_rms`,
`profile_v_rms`, `profile_uu`, `profile_vv`, `profile_uv`.

**Data source: the column accumulators, not fields.**  The fine leg is
station-column moments of `DNS.npy` channels 2,3 accumulated on the
cluster (`analysis/paper_plots/dns_fdns_staging/accum_fine.py`); the
coarse leg is full-field moments of the shipped `ubar`, `vbar`
(`accum_coarse.py`).  Combined locally by `combine.py` into
`C:\Users\mouza\Downloads\Plots_mean_statistics\mean_statistics_source*.npz`
and drawn by `fr_dns.py`.  The accumulator is an efficiency choice, not a
limit — the raw `DNS.npy` is on mseas for all three members (57 / 34 / 34
GB) — but this set is profile statistics, so no field or spectrum was
needed and none was computed.

Cluster jobs (all `rc = 0`):

| leg | member | SGE job | frames | window |
|---|---|---|---|---|
| fine | FPC-const | (3 chunks, pre-2026-08-07) | 166 – 444 (278) | 45.09 – 119.88 |
| fine | FPCape-const | 1844633 `acc_cape` | 99 – 254 (155) | 45.0 – 114.30 |
| fine | FPSub-sail_3900 | 1844634 `acc_sub` | 99 – 265 (166) | 45.0 – 119.25 |
| coarse | FPC-const | (pre-2026-08-07) | 166 – 444 (278) | 45.09 – 119.88 |
| coarse | FPCape-const | 1844663 `acc_c_cape` | 99 – 254 (155) | 45.0 – 114.30 |
| coarse | FPSub-sail_3900 | 1844664 `acc_c_sub` | 99 – 265 (166) | 45.0 – 119.25 |

### Stations are PER-MEMBER, and must be

Drawn on every canvas: the citable Parnaudeau / KPC24 triple
**x/D = 1.06, 1.54, 2.02**, common to all three geometries.  Staged
around it:

| member | staged x/D | fine columns | valid x/D extent |
|---|---|---|---|
| FPC-const | −5, 1.06, 1.54, 2.02, 3, 5, 8 | 514, 1130, 1179, 1228, 1327, 1531, 1836 | −9.15 … 9.65 |
| FPCape-const | −1, 1.06, 1.54, 2.02, 3, 4.5, 6 | 193, 638, 741, 845, 1056, 1380, 1703 | −1.47 … 6.84 |
| FPSub-sail_3900 | −1, 1.06, 1.54, 2.02, 2.5, 3, 3.5 | 286, 944, 1097, 1251, 1404, 1564, 1723 | −1.61 … 4.00 |

**This is not an inconsistency to fix.**  FPC's `x/D = 8` is `x = 26.2` on
cape against `L = 25.13`: that column lies outside the domain and would
**wrap through the periodic seam and silently sample the INLET**.  On the
submarine even `x/D = 5` is past the outlet sponge.  Reusing FPC's
absolute column indices would be worse still — they encode FPC's `x_c`
and `D` and mean nothing on a body of a different size in a different
place.  `accum_fine.py` refuses any station outside the member's own
valid extent with a 0.30 `D` margin, and every chunk carries `MEMBER`,
`STATIONS_XD` and `VALID_XD_EXTENT`, which `combine.py` and `fr_dns.py`
assert on load, so chunks of two geometries can never be summed or
plotted together.

### Conventions and the checks that back them

- **Velocity convention, measured not assumed.**  `DNS.npy`'s `u` is
  ROTATIONAL (measured domain mean −1.28e−17 / −1.57e−16 / −8.62e−18 for
  FPC / cape / sub) while the shipped `ubar` is TOTAL (domain mean exactly
  `U = 2.0`).  `combine.py` converts the fine leg exactly
  (`<u_tot> = <u_rot> + U`, `<u_tot²> = <u_rot²> + 2U<u_rot> + U²`,
  `<u_tot v> = <u_rot v> + U<v>`) and then asserts both legs sit at the
  same free stream: `fine_u_mean_after` = 2.0 against `coarse_u_mean` =
  2.0 to 11–12 digits on all three.  No `+1` is applied in `fr_dns`.
  A scalar `U` is legitimate only on constant-inflow members; `combine.py`
  refuses (rather than shifting every profile) if the inlet table varies
  by more than 0.1% over the record.
- **Channel identity, recomputed per chunk.**  Channel 2 of `DNS.npy`
  against the spectral inversion of channel 0: max residual 1.78e−15
  (FPC), 3.55e−15 (cape), 1.78e−15 (sub).
- **Moments are CENTRAL** (CONVENTIONS 13): the staging divides by
  `n_stats`, `fr_dns` then forms `<x²> − <x>²` and `<xy> − <x><y>`.  No
  raw second moment reaches a canvas.
- **Frame registration, MEASURED** (new 2026-08-07).  `DNS.npy` carries
  one more frame than the filtered product on every member (445 vs 444 on
  FPC, 267 vs 266 on cape and the submarine), so "frame *i* is frame *i*"
  was a claim, not an identity, and only the frame COUNT had ever been
  asserted.  `accum_coarse.py` now box-averages the fine `ω` of frame
  `i0` onto the coarse mesh and correlates it against the stored
  `omega_bar` at offsets −1 / 0 / +1, raw and Laplacian-weighted; the two
  arrays come from genuinely different producers, so this is an
  independent check, not `f(x) == f(x)` (L008).  Result — the peak is at
  offset **0** on both members and both weightings, decisively:

  ```
  FPCape-const  raw 0.241 / 0.881 / 0.323     lap 0.151 / 0.479 / 0.148
  FPSub-sail_3900 raw 0.403 / 0.858 / 0.402   lap 0.264 / 0.464 / 0.217
  ```

  i.e. the extra `DNS.npy` frame is TRAILING, which also retroactively
  confirms the FPC set's assumption.  The FPC chunks predate this check
  and record `NOT MEASURED BY THIS STAGING RUN` rather than reprinting a
  number nobody ran (L014).
- **Population** (CONVENTIONS 2, arm-state row): `m_rig` on the coarse
  leg.  The fine leg was accumulated without a mask, so the two are
  matched PHYSICALLY — a fine sample is drawn solid only where the coarse
  cell it falls in is valid, and faint elsewhere.  This is per-cell, not
  a min/max interval, and it has to be: the submarine's station columns
  carry a sponge band at **y/D 2.07 … 3.05** with valid flow on both
  sides of it, inside the plotted window, and an interval taken from the
  column's extremes would have drawn the DNS leg straight through it.
  Cape's equivalent band is y/D 7.30 … 8.74 and FPC's is 9.14 … 10.00,
  both outside the `[-4, 4]` window — which is why FPC's six PNGs are
  byte-identical before and after this change (md5 verified).
- **Cell conventions.**  The rig places coarse cell *i* at `i·dx`
  (`nr_common.valid_mask_from_chi`, `fr_core.XD/YD`), and that is the axis
  every drawn curve uses.  The staging reports its valid extent at the
  CELL CENTRE, `(i+0.5)·dx` — half a coarse cell, i.e. 0.039 `D` on FPC,
  0.019 on cape, 0.013 on the submarine.  Reporting only: no drawn curve
  uses the staged extent, and the cross-check in `fr_dns` is made in the
  staging's own convention so that it compares two measurements rather
  than two conventions.

### Consistency check (L003)

Wake-core (`|y − y_c|/D < 0.5`) values at the drawn triple, `fDNS` against
`DNS`:

| member | `<u>/U` @ 1.06 / 1.54 / 2.02 | `<u'u'>/U²` @ 1.06 / 1.54 / 2.02 |
|---|---|---|
| FPC-const | 0.386 / 0.591 / 0.684 vs 0.391 / 0.596 / 0.675 | 0.458 / 0.235 / 0.214 vs 0.512 / 0.250 / 0.230 |
| FPCape-const | −0.061 / −0.022 / −0.032 vs −0.075 / −0.029 / −0.041 | 1.169 / 1.003 / 0.562 vs 1.228 / 1.056 / 0.600 |
| FPSub-sail_3900 | 0.819 / 0.715 / 0.792 vs 0.818 / 0.715 / 0.793 | 0.052 / 0.046 / 0.062 vs 0.060 / 0.052 / 0.069 |

Means agree to 1–2%; `fDNS` variance is **below** `DNS` at every station
on every geometry (4–11%), which is the sign the filter must produce.
The independent diagnostic is the free-stream check `combine.py` prints:
`<u>/U` agrees to four digits on FPC and to 0.5% on the submarine.  On
cape the printed free-stream band disagreed by ~6%, and that was traced
before any figure was accepted: the coarse average excludes the sponge
rows in that band while the fine band mean did not — a POPULATION
mismatch in a printed diagnostic, not a physics discrepancy, and it
touches no figure (the figures mask per cell).  Over a matched interval
(y/D 3–5) the two legs agree to 0.1% on cape.

### Regression evidence for the 2026-08-07 generalisation

`accum_fine.py`, `accum_coarse.py`, `combine.py` and `fr_dns.py` were
generalised **in place** (L009 — one implementation, not a copy per
geometry).  Rebuilding FPC's `03_fDNS_vs_DNS` from the original chunk
files through the whole rewritten chain reproduces all six delivered PNGs
**byte-identically** (md5).

## Known gaps

None **within this deliverable**.  All five sets plus `fieldplots` exist
for all three geometries, and every revision of 2026-08-07 is applied to
all three.

**Not in this deliverable, and not producible from its inputs:** the paper
evaluation battery `A1–A8 / B1–B11 / C1–C5 / D1–D2`
(`analysis/paper_plots/make_paper_plots.py`, output
`Plots_for_paper*`).  That suite loads a rollout RUN DIRECTORY —
`pp_data.load_case` requires `stats.npz` per arm and `pi_timeseries.npz`
for the Π figures — and this folder's inputs are the reduced bundles in
`Rollout_final_version_vs_fDNS\_pull\`, which carry accumulators, two
field frames and shell spectra per arm and no per-step time series at all.
No such run directory exists on the local station (`find … stats.npz` →
none; there is no `Plots_for_paper*` and no `rollout_new_results`).  The
run directories are on mseas (`<DNS root>/<MEMBER>/NR_*`) and ORCD
(`<ORCD data>/<MEMBER>/NR_*`) per `PATHS.md`.  Producing the battery is a
data pull plus three suite runs, not a re-render, and it is recorded here
as an open item rather than substituted for.

---

# SET 06 — THE A/B/C/D STATISTICS BATTERY (added 2026-08-07)

`Final_rollout_constant_results/{FPC,FPCape,FPSub}/06_ABCD_battery/`,
**23 PNGs per geometry, 69 in all** (tree total 658 PNGs, zero non-PNG,
verified by `find … ! -name '*.png'` → 0).

Built by `analysis/paper_plots/make_paper_plots.py --abcd <member>` for
B/C/D and `--apriori-bundle` for A1–A6, merged with
`merge_apriori_into_set.py`.  The sidecars (`_manifest.csv`,
`README_POPULATIONS.md`, `NOTATION.md`, `SOURCE_RECORD*.json`) stay in
`analysis/paper_plots/abcd_stage/render/<member>/` — her folder is PNG
only, so the record lives there and here.

## What is in it

| code | figure |
|---|---|
| A1–A6 | a-priori: closure-term profiles, dissipation/backscatter, shear-layer sign, correlation table, 1:1 scatter, transfer spectra `T_Z`/`T_E` + lobe table |
| B1–B7, B9, B11 | master statistics table, mean `<u>/U`, velocity fluctuation, Reynolds stress (each in BOTH layouts), 1:1 scatter of time means, `l1` error maps, `E(k)`/`Z(k)`, instantaneous vorticity, band/stability report |
| C1, C3, C5 | normalised `L2(t)`, `rho(t)` full-band/anomaly/banded, expectation register |
| D1, D2 | cost table, generalisation matrix |

## Where the numbers come from, and why not straight from the run dirs

`pp_data.load_case` wants one directory per arm carrying `stats.npz`.
**Two of the three arms have no such file and the third's is not
admissible**, so `analysis/paper_plots/pp_abcd.py` assembles the Case:

- **SMAG, LES** ran on mseas with the FIELD-DUMP recorder
  (`nr_ref_run.py`): `fields.npz` + `progress.csv`, no accumulator file.
- **LES-CNN** ran on ORCD in lockstep with a re-integrated fine twin; its
  `stats.npz` truth accumulators were summed against THAT TWIN
  (corr(twin, DNS) 0.9994 at 3 `T_shed`, 0.089 at 8, −0.050 at 20), so
  its truth leg is a statement about the rig, not about reproducing
  filtered DNS.

Both were solved once already, by the producers that built sets 01–05, and
this battery **reuses their output** (L004): the fDNS-scored bundles in
`Rollout_final_version_vs_fDNS/_pull/` — `pull_final7_mseas.py` for the
dump arms, `pull_fdns_final7.py` for the lockstep arm.  They are the same
files `fr_core.py` reads, so set 06 and sets 01–05 rest on byte-identical
accumulators.

Pulled fresh for this battery (2026-08-07): `progress.csv` + `meta.json`
for the six mseas arms, `meta.json` + `forces.csv` + `progress.csv` for
the three ORCD lockstep arms, and the submarine's a-priori bundle (relayed
ORCD → mseas `/gdata` → local; never `mseas-data2:/home`).  Staged in
`analysis/paper_plots/abcd_stage/pull/`.

**Per-arm tracking series, and which is admissible.**  SMAG and LES use
their own `progress.csv`: that recorder scores every row against the
STORED product frame, so it is already fDNS-scored.  LES-CNN's
`progress.csv` is TWIN-scored and is **not used**; its curve comes from
`rows_json` inside the bundle (`fdns_rig_*` columns — the same
`metrics.metric_row` definitions, re-paired against the stored product).
The banded columns do not exist on that path and are not invented, so C3
draws the band panels for the arms that have them and omits the one that
does not.

## The truth leg: one average is drawn, and the others are measured

A `Case` has ONE truth.  SMAG and LES share theirs EXACTLY (same mseas
frame set — `truth_agree = 0.0` at load).  The lockstep arm's truth is a
different fDNS average over a nearby window; that difference is SAMPLING,
quoted rather than hidden:

| member | drawn truth (ref arm `smag`) | frames per arm | lockstep truth vs drawn `‖ΔZ‖/‖Z‖` | rms ratio |
|---|---|---|---|---|
| FPC-const | 48 frames, 45.09–103.84, 19.77 `T_s` | 48 / 48 / 55 | 0.0387 | 1.0112 |
| FPCape-const | 111 frames, 45.0–113.75, 10.91 `T_s` | 111 / 111 / 118 | 0.0099 | 1.0038 |
| FPSub-sail_3900 | 120 frames, 45.0–119.38, 7.97 `T_s` | 120 / 120 / 120 | 0.0167 | 1.0015 |

## THE DIVISOR — the defect that mattered, and why the first check missed it

Every `*_s_*` accumulator in these bundles is a **SUM over `n_stats`
frames**, not a time mean (the convention `fr_core.Case.moments` divides
by).  `pp_data.Case` expects means; the division happens once, in
`pp_abcd`.

It was missed on the first pass, and the check meant to catch it *could
not*: a Parseval identity between two accumulators **from the same file**
scales identically on both sides and holds exactly whether they are sums
or means (measured 0.0 relative, either way).  What exposed it was a
number with an EXTERNAL scale to fail against — `<u>/U` in the wake core
came out at −31 where a velocity must be O(1), i.e. exactly `n_stats` = 48
too large.  **An identity internal to one file is not a normalisation
check** (L003).

## Consistency checks (L003)

- **Wake core against set 03**, computed through a completely different
  pipeline (`mean_statistics_source*.npz`, 278/155/166 DNS-staging frames
  against this battery's 48/111/120 rollout dump frames):

  | member | `<u>/U` @ 1.06 / 1.54 / 2.02, set 06 | set 03 |
  |---|---|---|
  | FPC-const | 0.336 / 0.564 / 0.675 | 0.386 / 0.591 / 0.684 |
  | FPCape-const | −0.049 / −0.018 / −0.028 | −0.061 / −0.022 / −0.032 |
  | FPSub-sail_3900 | 0.819 / 0.716 / 0.791 | 0.819 / 0.715 / 0.792 |

  The submarine agrees to three digits; FPC and cape to a few percent,
  which is the sampling difference between the two frame sets.
- **Parseval** in the bundles' own convention (`rfft2` `norm='forward'`,
  Hermitian doubling): `Σ_k Z(k) = <(ω m)²>_{N²}` holds to 2e−16, 3e−16,
  2e−16.
- **`Z = k_phys² E`** breaks (below 0.9) at index 21 / 7 / 12; every
  spectral panel shades that band and the legend names the condition.
- **Geometry** is DERIVED from each member's own coarse `chi_obs` by the
  rig's own formula (`nr_common.valid_mask_from_chi`:
  `D = 2√(|χ>0.5| dx²/π)`, `x_c = <x>_body`) and asserted against the
  registry to 1e−3.  Measured `D` = 1.24840878 / 2.64711621 / 3.91973871.
  `DATASET_MANIFEST.md` is never read (cape's says 1.0 and 1.256637 — a
  7.01× error on any `Π*`).
- **Cape's wrap strip** is re-derived structurally here and re-measured on
  cape's own fDNS: rows 251–255, strip/band r.m.s. 2.6331 / 0.0027 =
  **963** against a gate of 50; the submarine's equivalent scores 0.89 and
  is left alone; FPC has none.  Identical to R5 above.
- **A-priori integrity gate, still armed**: median amplitude ratio 1.0033
  / 1.0001 / 0.9971 against a gate of 100.  Rollout-sourced versions of
  A1–A6 score 4450 and 4877 and are withheld — which is why these figures
  come from the a-priori bundles and never from a rollout.  The bundle
  declares its provenance with its evidence
  (`nr_apriori_bundle.predict_frame` stores `model.predict_physical(...)`
  on held-out truth frames and the producer computes no scheme residual at
  all); the MAGNITUDE leg of the gate is untouched and still binds.

## Populations (CONVENTIONS 2, unchanged)

`m_rig` — 58,433 / 48,027 / 47,346 px — for everything in this battery: it
scores ARM STATE against TRUTH STATE.  `m_train` (34,136 / 39,199 /
43,028 px) travels with the Case for the model-vs-truth figures.  Spectra
are valid-zeroed before the transform, the same window on both legs.  The
DISPLAY rule for field panels is a different object on purpose (see R4).

## Conventions applied to this battery

- **Tokens**: `fDNS`, `DNS`, `LES`, `SMAG`, `LES-CNN`, nothing else.
  `pp_style.LABELS` was retargeted, so the whole suite now speaks the same
  five tokens the delivered sets do.
- **No shedding-frequency number anywhere**: the two `St` columns are gone
  from B1, the register row is gone from C5, and C4's periodogram panel —
  which existed only to carry it — is gone with it.
- **Spectra on the MODE INDEX `k`**, log-log (CONVENTIONS 1a).  Section 1
  still binds where a spectral quantity meets a physical constant: A6's
  lobe table is still quoted in `k_phys` and its header says so.
- **Signed quantities linear/symlog**, never log, never `|·|`.
- **Profiles in BOTH layouts**: `B2/B3/B4_*_profiles` (one subplot per
  `x/D`, all arms inside) and `B2/B3/B4_*_all_stations` (all stations on
  one axes, one panel per arm).  Both call the same quantity function, so
  a disagreement between them would be a defect and not a finding.
- **Field panels**: 0 inside `chi_obs > 0.5`, cape's wrap strip zeroed,
  nothing else blanked, outline traced from the same `chi_obs`,
  `interpolation='gaussian'` kept.  Times integer, `t/T_s = 3`.
- **No literal `rms`** on a canvas: `[⟨ū′²⟩]^{1/2}`, `[⟨ω̄*′²⟩]^{1/2}`,
  `[⟨C_L′²⟩]^{1/2}`.
- **Shaded areas are named in the legend** (`∉ m_rig`, `|y−y_c|/D < 0.5`,
  `Z(k) < 0.9 k_phys² E(k)`), never in prose.

## Code defects found and fixed while building this

1. **`pp_style._strip_canvas_prose` was deleting every axis label and every
   tick number in the suite.**  It walked `fig.findobj(Text)` and hid
   anything whose `.axes` was `None`; matplotlib does not set `.axes` on an
   Axis's own artists (`xaxis.label`, `yaxis.label`, tick labels) while it
   does on `ax.title`, so the sweep took all of them — and
   `savefig.bbox='tight'` then cropped the empty margins away, leaving no
   trace on the canvas.  Section 1b removes PROSE and explicitly keeps
   "mathematical symbols and units".  Only figure-level free text is
   touched now, by list.  **Found by rendering and reading a canvas.**
2. **C3 crashed** on a set mixing two tracking recorders: the band set was
   chosen from `arms[0]` and then indexed for every arm.  Bands are now
   drawn where at least one arm has them, per arm.
3. **C4 crashed** on a run with no reference force; it now declares the
   gap instead.
4. **A6's lobe table** would have printed mode indices under a `k_phys`
   header after the axis change — caught and reverted for the table only.
5. **C1** drew the member name on a single-member render; a member name is
   an identifier, not notation (`FPSub-sail_3900` tripped the G6 gate,
   correctly).  It is no longer drawn where there is one member.

## Gaps in this battery — what is missing, not a substitute

| figure | what is missing | what would supply it |
|---|---|---|
| **B8** a-posteriori SGS-term consistency | the realised `<ω Π>` and `<−ψ Π>` over the run.  The fDNS-scored bundles carry the arm's `s_TZ` only; the truth-side `s_PiZ`/`s_PiE` exist solely in the lockstep `stats.npz`, where they are twin-paired. | re-extracting the Π co-spectra against the stored product, as `pull_fdns_final7.py` already does for the state channels |
| **B10** grid-resolution study | the same battery at a second coarse resolution.  Every arm here is 256², filter scale 8. | one rerun of any arm at another coarse `N` |
| **C2** single-probe time series | probe series against the stored fDNS.  `probes.npz` exists on the lockstep arm but its truth leg is the twin; the mseas arms recorded no probes. | probe extraction from the stored product at the product cadence, or a probe recorder on the reference arms |
| **C4** `C_D(t)`, `C_L(t)` | a Brinkman force record on the STORED fine trajectory (only the twin's exists), and any force record at all for SMAG and LES. | a force recorder on the reference trajectory and on the two mseas arms |

Nothing is substituted for these and no stand-in figure is drawn.  Gap
CARDS are not written into her folder: a gap card is English prose and the
folder is math-only PNG, so the gap is recorded here instead — a
deliberate reading of the two rules, flagged for ratification.

**Superseded on 2026-08-07 by the extraction round below.**  C2 is CLOSED;
C4 is closed on the truth side and is now a MEASURED impossibility on the
arm side; B8 is reclassified as buildable-but-not-built; B10 stands.

**A7 / A8** (noise robustness, overfitting check) are outside the
requested set and were not rendered.

---

# THE 2026-08-07 EXTRACTION ROUND (C2 / C4) AND SANAA'S THREE CONDITIONS

Tree after this round: **844 PNGs, zero non-PNG** (`find … ! -name '*.png'`
→ 0), 276 / 284 / 284 on FPC / FPCape / FPSub.

## E0 — an incident that must not repeat

The first rebuild attempt ran TWO build loops against the same delivery
folder at once (a timed-out foreground run whose python child survived,
plus the background one).  Each `rmtree`s the set directories it is about
to write, so the second loop deleted `FPC/02_LES`, `03`, `04`, `05` out
from under the first, which then died with `FileNotFoundError` on a save
INSIDE a directory it had just created.  On Windows `rmtree` only *marks*
a directory for deletion, so `makedirs(exist_ok=True)` reports success on
a pending-delete directory and the next `open()` raises `ENOENT` — which
is why the failure read as a permissions oddity rather than a collision.

Two guards, both in code: `make_final_rollout._reset` now WAITS until the
directory entry is really gone before anything is written, and
`fr_core.save` recreates and retries.  The sets were rebuilt clean and the
delivery walk passes.  **No delivered figure is missing.**

## E1 — (a) the `y = 0` gap: what it is, and the full-frame twins

**Sanaa's hypothesis was right.**  The gap is the body.  Measured on
`FPSub-sail_3900` at `x/D = 1.06`: rows **124–132** (`y/D` −0.108 … 0.092)
have `chi_obs = 1.000` — the hull, which on the submarine still occupies
that column.  The second break, rows 211–250 (`y/D` 2.07 … 3.05), is the
sponge.  FPC's stations cross neither, which is why her three example
files show it only on the submarine.

`m_rig` is now ASSERTED at configure time to be exactly
`(chi_obs <= 0.5) & (chi_sponge <= 1e-2)` — the two arrays come from
different producers (`mask_populations_*.npz` from the rig,
`chi_obs_coarse.npz` from the product), so this can fail (L008).  It
holds on all three.  **Therefore the delivered profiles were ALREADY the
"only Brinkman and sponge excluded" population**; there was nothing hidden
behind the gap.

What ships in addition, exactly as asked, is the FULL-FRAME twin: the
curve drawn through every row, with the two non-flow segments SHADED and
named instead of deleted.

```
profile_<q>.png                                  m_rig      (delivered, unchanged)
profile_<q>_by_station.png                       m_rig      (delivered, unchanged)
profile_<q>_pop_fullframe.png                    full frame (new)
profile_<q>_by_station_pop_fullframe.png         full frame (new)
```

The population is in the FILENAME because the canvas may carry no English.
Both come from ONE `Case.profile` call with a `pop` argument — same
expression, same divisor, same numbers; `pop` chooses only which rows are
shown.  **No metric uses `full`**: the wake-core statistics recorded in
`rec_*.json` are taken from the `m_rig` call even on the full-frame
figure, so a picture can never move a number.

## E2 — (b) every shaded region is a legend entry

Four shaded regions exist in sets 01–05 and each now goes through one
helper in `fr_core`, so an unnamed span is impossible by construction:

| region | legend entry | where |
|---|---|---|
| wake core | `|y-y_c|/D < 1/2` | every profile figure, both layouts |
| coarse Brinkman body | `chi_obs > 1/2` | full-frame profiles |
| sponge | `chi_sp > 10^-2` | full-frame profiles |
| unrankable shells | `rho(k) < 0.2` | error-spectra `rho` panel |

(all four are drawn as mathtext, no prose).  Set 06 already named its
three (`∉ m_rig`, `|y−y_c|/D < 0.5`, `Z(k) < 0.9 k_phys² E(k)`) and is
unchanged.

A run outside the drawn `[-4, 4]` window is skipped ENTRY AND ALL: FPC's
sponge is at `y/D` 9.14 … 10.0, and the first render carried a `chi_sp`
swatch against a canvas where it appears nowhere.  Found by rendering and
reading, not by grepping.

## E3 — (c) the `m` is gone, and `rho` is written in `a(k)`

```
eps(k) = [ SUM_{|k|} |F{ omega* - omega*_fDNS }|^2
         / SUM_{|k|} |F{ omega*_fDNS }|^2 ]^{1/2}
a(k)   = [ SUM_{|k|} |F{ omega* }|^2
         / SUM_{|k|} |F{ omega*_fDNS }|^2 ]^{1/2}
rho(k) = ( 1 + a(k)^2 - eps(k)^2 ) / 2 a(k)
T_Z(k) = SUM_{|k|} Re conj(F{omega}) F{Pi}
```

Only the LABEL moved.  The operation is untouched: the field is still
valid-zeroed BEFORE the transform with the same windowing on both legs
(CONVENTIONS 2, L013), and the population is still `m_rig` for
`eps`/`a`/`rho` and `m_train` for `T_Z`.  Verified by rendering and
reading `FPC/05_COMBINED/error_spectra_3Tshed.png`.

---

## E4 — THE EXTRACTION: forces and probes FROM THE STORED FIELDS

Payload `ml_closure/extract_forces_probes.py`, job
`ml_closure/fp_extract_job.sh`, SGE jobs **1845207 / 1845208 / 1845209**
(all `rc = 0`), stamped with local commit `1f081a9` and the sha256 of
every deployed file (L017).  Output
`reports/fp_extract/forces_probes_<member>.{npz,json}`, staged locally in
`analysis/paper_plots/fp_stage/`.  Drawn by `analysis/paper_plots/pp_c2c4.py`.

**L009 — one implementation.**  `force_series`, `coefficients`,
`body_integrals`, `f3_sanity` and `spectrum_peak` are IMPORTED from
`ml_closure/force_extraction.py` (ORDER F), the module that already rules
this metric.  Nothing re-derives a force.  Geometry comes from
`nr_common.valid_mask_from_chi`, which itself asserts against
`refilter_specg.build_valid_mask`.  **L011** — `eta = penalty × dt` with
`penalty` from the member's own `config.yaml` and `dt` from the ARM's own
`meta.json`; the probe cells from the lockstep rig's own `meta.json` probe
table.  No physical constant is written into the script.

**Definition, stated in full.**

```
I_u(t) = SUM chi * u_total * dA          I_v(t) = SUM chi * v * dA
F      = I/eta + dI/dt                   (Kolomenskiy & Schneider 2009;
                                          term 2 COMPUTED, not assumed)
C_D    = 2 F_x / (rho U(t)^2 D)          C_L = 2 F_y / (rho U(t)^2 D)
rho = 1;  U(t) INSTANTANEOUS from the member's inlet table
D   = the CONVENTIONS 3 half-height diameter from the coarse chi_obs
```

Measured term2/term1 (median magnitude): **8.3e−5 / 4.0e−5 / 8.4e−6** on
FPC / cape / sub — the unsteady term is negligible and is KEPT in the
series anyway, with the check reported rather than the term dropped.

**Population, and why it is neither named mask.**  A force is an integral
OVER THE BODY.  `m_rig` and `m_train` both exclude the body by
construction, so neither can be the population of a body integral: the
population is the full frame with the `chi_obs_bar` weight, i.e. every
cell where the penalization acts, and that is recorded on every output.
Probes are single cells and every one is ASSERTED inside `m_rig` at
extraction time (CONVENTIONS 2, arm state vs truth state).

### C2 — CLOSED, and validated against an independent record

Probe `u`, `v` sampled from the stored product (truth) and from every
arm's own stored field record at the SAME cells.  The lockstep arm's
`probes.npz` contributes its `arm_*` channels only; its `truth_*` channels
are TWIN-paired and are deliberately not carried into the file at all.

**Validation (L008 — two genuinely different producers).**  The fine
solver wrote its own in-loop probe record in `<MEMBER>/scalars.npz` at
`dt × 10`.  Against the fDNS-extracted probes on the FPC centreline:

| probe | corr(u) | corr(v) | mean fDNS / DNS | r.m.s. fDNS / DNS |
|---|---|---|---|---|
| x/D = 1 | 0.9939 | 0.9947 | 0.6117 / 0.5796 | 1.2282 / 1.3526 |
| x/D = 2 | 0.9948 | 0.9931 | 1.3048 / 1.3139 | 0.8368 / 0.8780 |
| x/D = 3 | 0.9977 | 0.9966 | 1.5350 / 1.5443 | 0.8662 / 0.8947 |

Correlation 0.993–0.998, means to 1–5%, and the fDNS r.m.s. sits **2–9%
BELOW** the DNS r.m.s. at every probe — the sign the filter must produce,
and the same sign set 03 finds in the profile variances.

`C2_probe_timeseries.png` per geometry: three probes × (`u/U`, `v/U`),
four legs, six `T_s` of record.  **A leg is drawn as a LINE only where its
stored cadence resolves the shedding** (≥ 8 samples per `T_shed`) and as
the MARKERS it actually is otherwise, so a canvas can never imply a trace
it does not have.  Cadences: fDNS 11.0 / 14.0 / 20.7 samples per `T_shed`;
LES-CNN 312.9 / 548.1 / 761.9; SMAG and LES 10.1 (cape) and 14.9 (sub) —
but only **2.4 on FPC**, which is why FPC's two mseas arms are markers.
The probe `u` here is TOTAL (`u_rot + U_inf`), so it is drawn as `u/U`
with NO `+1`; CONVENTIONS 3's `+1` belongs to the rotational moment maps
and must not be applied twice.

Result worth reading: at FPC `x/D = 1` the probe `u` fluctuation r.m.s. is
0.871 (fDNS) against 0.240 (SMAG) and 0.424 (LES) — 3.6× and 2.1× low —
while LES-CNN reaches 0.677.

### C4 — the truth side is closed; the ARM side is a MEASURED impossibility

**This one failed its own proof-check twice and both failures were run to
ground before anything was drawn (L003).**

**Failure 1 — the coarse-chi force is not a drag.**  The first extraction
built `C_D` for all four legs from `INT chi_obs_bar * u * dA` on the 256²
grid.  Against the fine solver's own solve-time record it came out
**128× / 15.6× / 697×** too large.  It reconciles exactly, and the
reconciliation is the physics: the filter does not commute with the
product, so

```
INT chi_bar u_bar dA   !=   INT G[chi u] dA  =  INT chi u dA
```

Inside the blurred body the FILTERED velocity is **6.79% / 2.08% / 2.46%**
of `U`, while the fine velocity there is the tiny penetration the
penalization leaves.  The independent lockstep column gives the same
number from the other side: `I_u_fine / I_u_coarse_chi` = 0.00784 / 0.0221
/ 0.000456, and

```
(1/0.00784) x (eta_f/eta_c = 1.0000) x (length/D = 1.0066) = 128.4
                                              vs measured   128.0
```

with 17.1 vs 15.6 on cape and 703 vs 697 on the submarine.  Two
independent checks, agreeing to 0.3–10%.

**And the arms do not even share that quantity with the filtered truth.**
They are actively penalized against `chi_bar`, so their body integral is
**33× SMALLER** than the filtered truth's, while the lockstep `sgs_brink`
arm — which injects the exact Brinkman commutator — reproduces it to
0.04%:

| member | fDNS `<I_u>` | SMAG | LES | LES-CNN |
|---|---|---|---|---|
| FPC-const | 1.684e−1 | 5.031e−3 | 5.156e−3 | 1.683e−1 |
| FPCape-const | 2.275e−1 | 9.335e−3 | 9.463e−3 | −2.171e+0 |
| FPSub-sail_3900 | 5.892e−1 | 4.988e−3 | 5.012e−3 | 6.028e−1 |

So the coarse body integral is a diagnostic OF THE BRINKMAN CLOSURE —
three arms, three different objects, one name.  Serving it as `C_D` would
be exactly the L010 booby trap the lockstep rig avoids with its
`UNPHYSICAL_` prefix.  **No arm `C_D` is drawn and none can be produced
from stored fields, or from a rerun: the coarse state does not carry the
sub-filter body information the force is made of.**

**Failure 2 — the 2:1 shedding certificate.**  ORDER F's F3 test
(`argmax P(C_D)` at twice `argmax P(C_L)`) FAILS on all three members
(ratios 0.93 / 1.00 / 0.11).  The failure is the TEST's, not the
extraction's: this wake is 2D at `Re ~ 3900` and chaotic, and only **9.6%**
of the drag fluctuation power sits in the `2 f_s` band against **44.5%**
at `f_s` and below, so a global argmax lands on slow wake modulation.  The
robust form passes decisively on FPC-const (the circular cylinder, the
member F3 is specified for):

```
f(C_L^2) / f(C_L)  = 1.938      <- the lift ENVELOPE is at 2 f_s
corr(C_D, C_L^2)   = 0.609, maximised at lag 0.05 t.u. = 1% of a period
```

i.e. the drag IS driven by the lift magnitude, at twice the lift
frequency.  It is also visible by eye on `C4_forces.png`.  No shedding
number is printed on any canvas.

**A finding that belongs in the record.**  The MEASURED shedding period on
FPC-const is **4.69 time units, 1.577× the `T_shed = D/(0.21 U)` = 2.9724
that every axis in this deliverable is drawn in.**  `T_shed` is a defined
non-dimensionalisation, not a claim about the flow, so nothing moves — but
"20 `T_shed`" is 12.7 real shedding cycles, and a reader will assume
otherwise.

**A defect found in a stored record (L002/L010).**  `<MEMBER>/scalars.npz`
carries `Cd_inst`/`Cl_inst` normalised by a stored `length` of 1.256637
(FPC), **1.0** (cape) and 1.2566 (submarine).  The last two are not those
bodies' `D` at all (2.6471 and 3.9197), so the stored COEFFICIENT is 2.65×
and 3.12× too large there — cape's is the `DATASET_MANIFEST` `D = 1.0`
error propagated into the fine run's own scalar recorder.  The
dimensional `Fx`/`Fy` are unaffected and are all this deliverable reads;
`C_D` is rebuilt from them with the ruled `D`.

`C4_forces.png` therefore carries ONE leg — the reference force record of
the fine trajectory the product is the filter of, token `DNS`:

| member | `D` used | `<C_D>` | `[<C_D'^2>]^{1/2}` | `<C_L>` | `[<C_L'^2>]^{1/2}` | samples per `T_shed` |
|---|---|---|---|---|---|---|
| FPC-const | 1.24841 | 1.698 | 0.355 | −0.021 | 1.384 | 1189 |
| FPCape-const | 2.64712 | 8.130 | 2.257 | 0.320 | 2.259 | 5042 |
| FPSub-sail_3900 | 3.91974 | 0.270 | 0.088 | 0.702 | 0.746 | 7466 |

`<C_L> ~ 0` on the cylinder (symmetric) and non-zero on the two lifting
bodies, as they must be.

## E5 — WHICH GAPS SURVIVE

| figure | 2026-08-07 status |
|---|---|
| **C2** | **CLOSED.**  Four legs, one definition, every comparison against the stored fDNS; validated at corr 0.993–0.998 against the fine solver's own probe record. |
| **C4** | **Truth side CLOSED** (physical `C_D`, `C_L` at 1189–7466 samples per `T_shed`, rebuilt from the dimensional force with the ruled `D`).  **Arm side is not a gap but an impossibility**, measured: 128×/15.6×/697× filter-commutator error in the body integral and a further 33× split between the arms.  A comparable arm drag needs a DIFFERENT definition — the wake-momentum-deficit drag, which IS computable from the accumulators every arm already ships, on `m_rig`, for all four legs.  Not built; recorded as the route. |
| **B8** | **Reclassified: buildable, not built.**  The truth-side `Pi` co-spectra do not need the twin — the stored product carries `pi_ff.npy` beside `omega_bar`, so `<omega Pi>` and `<-psi Pi>` against the STORED product are one pass of the same job pattern as E4.  It is a data pass, not a rerun. |
| **B10** | **STANDS.**  Every arm here is 256², filter scale 8; a second coarse resolution is a new run and nothing substitutes for it. |

---

# THE 2026-08-07 DNS-FORCE ROUND, THE SHEDDING RECONCILIATION, B8, AND SANAA'S FIGURE REVISIONS

Everything in this section is new work of 2026-08-07 that came after the
EXTRACTION round above.  Where it contradicts a number stated earlier, it
says so explicitly and gives the reason; nothing earlier is silently
overwritten.

## F1 — C4: the force integrals ON THE DNS, and BOTH plots kept

Sanaa's order: *"compute the force integrals on the DNS itself — the
unfiltered fine field — not on the filtered product ... And KEEP BOTH
PLOTS."*

**Payload** `ml_closure/extract_forces_dns.py`, job
`ml_closure/fdns_force_job.sh`, SGE **1845281 / 1845282 / 1845283**, all
`rc = 0`, ~2 minutes each, stamped in `ml_closure/DEPLOY_STAMP_dnsforce.txt`
with the sha256 of every deployed file (L017; the payloads are uncommitted
local files, so the hash IS the anchor and it is byte-identical to the
local copies).  Output `reports/fp_extract/forces_dns_<MEMBER>.{npz,json}`,
staged locally in `analysis/paper_plots/fp_stage/`.  Drawn by
`analysis/paper_plots/pp_c2c4.c4`.

**L009 — one implementation.** `force_series`, `coefficients`,
`body_integrals` and `spectrum_peak` are IMPORTED from
`ml_closure/force_extraction.py`, exactly as `extract_forces_probes.py`
imports them.  Nothing re-derives a force.

**L011 — where the FINE `chi_obs` comes from, and how it was verified.**
`<MEMBER>/DNS_FR.npz['chi_obs']`, shape `(1, 2048, 2048)`, the smoothed
obstacle weight the DNS run itself stored — which is the array the
solver's own force recorder integrates (`scalars.npz` meta: *"Fx =
sum(chi*u)*dx*dy/eta on the SMOOTHED chi as applied"*).  The coarse
`chi_obs_bar` is not usable on the fine grid and is never read for this
integral.  `eta = qg.pde.penalty x qg.time.dt` is read from the member's
own `config.yaml` and ASSERTED equal to the `eta` the fine run recorded in
`scalars.npz` meta — two producers, so the assert can fail (L008).  It
holds: `1.25 x 2.5e-4 = 3.125e-4` (FPC), `1.025 x 1.25e-4 = 1.28125e-4`
(cape and the submarine).  No physical constant is written into the script.

**Channel identity and the velocity convention, MEASURED per run**, in the
same convention `dns_fdns_staging/accum_fine.py` uses: `|u - curl psi|_max`
= 1.78e-15 / 3.55e-15 / 1.78e-15, and the domain mean of `u` is
-2.2e-19 / -5.7e-17 / -1.3e-18, i.e. ROTATIONAL, so the integral uses
`u_total = u_rot + U(t)`.  A hard assert refuses to run otherwise.

**Cost.** The integral is evaluated over the bounding box of
`chi_fine > 0` after asserting `chi_fine` is exactly zero outside it, so
the restriction is an arithmetic identity, not a population choice.  That
turns a 30 GB read into a few hundred kB per frame.

### Definition and normalisation, stated

```
I_u(t) = SUM chi_fine * u_total * dA_fine        dA_fine = (L/2048)^2
F      = I/eta_fine + dI/dt                      (term 2 COMPUTED)
C_D    = 2 F_x / (rho U(t)^2 D)   C_L = 2 F_y / (rho U(t)^2 D)   rho = 1
D      = the CONVENTIONS 3 half-height diameter from the COARSE chi_obs
U(t)   = instantaneous, from the member's own inlet table
```

`D` is deliberately the ruled COARSE-chi diameter on **both** legs, so the
ratio between them is the filter-commutator effect alone.  The fine chi's
own diameter is measured and reported beside it — `D_fine/D_ruled` =
1.00491 / 0.99677 / 0.99561, under 0.5% on all three, so the choice moves
nothing.  Measured `term2/term1` (median magnitude): 1.9e-4 / 3.2e-5 /
1.0e-4 — negligible, KEPT in the series anyway with the check reported.

`scalars.npz`'s `Cd_inst`/`Cl_inst` are **never read** (see PATHS.md
defect D1).

### Validation — the number this leg had to earn (L008/L003)

Recomputed `F` from `DNS.npy` against the fine solver's own **in-loop**
force recorder, a genuinely different producer (live state, not stored
fields), on the developed window:

| member | corr(F_x) | corr(F_y) | mean ratio F_x | rel L2 F_x | rel L2 F_y | mean C_D field vs in-loop |
|---|---|---|---|---|---|---|
| FPC-const | 0.9999997 | 0.9999998 | 1.0000011 | 1.52e-4 | 5.71e-4 | 1.6976 vs 1.6974 |
| FPCape-const | 1.0000000 | 1.0000000 | 1.0000009 | 3.61e-5 | 1.04e-4 | 8.0805 vs 8.1305 |
| FPSub-sail_3900 | 1.0000000 | 1.0000000 | 0.9999999 | 5.53e-5 | 1.60e-4 | 0.2710 vs 0.2696 |

The probe extraction validated at corr 0.993-0.998; this clears that bar by
three orders of magnitude in `1 - corr`.

**Frame registration was MEASURED, not assumed.** `DNS.npy` carries one
more frame than the `times` array, so "frame *i* is time *t_i*" is a claim.
Correlation against the in-loop record at frame offsets -1 / 0 / +1:

```
FPC-const        0.742 / 1.0000 / 0.743
FPCape-const     0.759 / 1.0000 / 0.760
FPSub-sail_3900  0.110 / 1.0000 / 0.109
```

Offset **0** on all three, decisively — the extra frame is TRAILING, which
independently confirms what `accum_coarse.py`'s box-average correlation
found for set 03.

### What ships

Per geometry, in `06_ABCD_battery/`:

| file | leg | field it came from |
|---|---|---|
| `C4_forces_DNS.png` | `DNS` | the UNFILTERED fine 2048^2 `DNS.npy`, FINE chi, fine `eta` |
| `C4_forces_fDNS.png` | `fDNS` | the FILTERED product 256^2, `chi_obs_bar`, coarse `eta` |
| `C4_forces.png` | both, side by side | independent y scales — mandatory, not cosmetic |

Independent scales are required because the two differ by two to three
orders of magnitude; a shared axis would render one of them flat.

| member | `DNS` mean C_D | `DNS` [<C_D'^2>]^{1/2} | `DNS` mean C_L | `DNS` [<C_L'^2>]^{1/2} | samples per `T_shed` |
|---|---|---|---|---|---|
| FPC-const | 1.6976 | 0.3551 | -0.0211 | 1.3823 | 11.0 |
| FPCape-const | 8.0805 | 2.3002 | 0.3063 | 2.2467 | 14.0 |
| FPSub-sail_3900 | 0.2710 | 0.0874 | 0.7111 | 0.7270 | 20.7 |

`mean C_L` is ~0 on the cylinder (symmetric) and non-zero on the two
lifting bodies, as they must be.  The `DNS` leg is drawn at the FIELD-SAVE
cadence because that is the array Sanaa named; the in-loop record at
1189-7466 samples per `T_shed` agrees with it at rel-L2 1e-4 and is the
certificate above, not a second curve.

### A CORRECTION to the E4 record — the overstatement factors (L003)

E4 reported the coarse-chi/fine overstatement as **128x / 15.6x / 697x**.
Measured now on DIMENSIONAL force with the ruled `D` on both legs, it is

```
127.1x (FPC)     41.5x (cape)     2165x (submarine)
```

The cape and submarine figures in E4 were formed against the stored
`Cd_inst`, which is normalised by a `length` that is **not** those bodies'
`D`.  The reconciliation is exact: `41.5 / 2.647 = 15.7` and
`2165 / 3.119 = 694`, where 2.647 and 3.119 are `D / length` for cape and
the submarine.  FPC's 128 was right only because its own `length/D` is
1.0066.  **The three numbers above supersede E4's** (L002 — the fitted
constant defines the units of whatever inverts it).  Nothing that shipped
used the wrong pair for anything but prose.

## F2 — THE SHEDDING-PERIOD CONTRADICTION, RESOLVED (L003)

Two of our own numbers disagreed by 16% — 4.034 against 4.69 — which is a
STOP, not a finding.  Both are correct; **they measure two different
trajectories**, and neither the window nor the estimator explains the gap.

**The estimator, stated.** `force_extraction.spectrum_peak`: mean removed,
Hanning window, periodogram, argmax over bins 1..N/2.  Reported below with
the frequency resolution `df = 1/span`, the half-power band of the peak,
the spectral first moment over `[f/2, 2f]`, and the peak-to-mean power.

**Signal family A — the RECORDED DNS trajectory** (the one the stored
product is the filter of), window 45.0-119.99, span 75.0 t.u.,
`df = 0.01333`:

| signal | producer | argmax `T` | half-power band | peak/mean power |
|---|---|---|---|---|
| in-loop `C_L` (`scalars.npz`) | the fine solver, in loop | **4.687** | 4.41 - 5.36 | 3223 |
| in-loop `F_y` (dimensional) | same | 4.687 | 4.41 - 5.36 | 3223 |
| in-loop probe `v`, 5 wake cells | same | 4.687 - 5.000 | 4.41 - 5.36/5.77 | 1730 - 3188 |
| **stored fDNS probe `v`, x/D = 1, 2, 3, 5** | **the filtered product** | **4.691 (all four)** | 4.42 - 5.36 | 22 - 30 |
| fDNS coarse-chi `C_L` | the filtered product | 5.004 | 4.42 - 5.36 | 31 |

**Signal family B — the LOCKSTEP RIG's trajectory** (`NR_SGSBRINK_20P`: a
fine twin re-integrated from `fine_ic_t45p09.npz`, and the coarse arm
slaved to it), window 48.07-104.52, span 56.5 t.u., `df = 0.0177`:

| signal | argmax `T` | half-power band | peak/mean power |
|---|---|---|---|
| twin `I_v_fine` | **4.034** | 3.53 - 4.34 | 238 |
| arm `UNPHYSICAL_I_v_coarse_chi` | 4.034 | 3.53 - 4.34 | 252 |
| arm probe `v`, x/D = 1 and 3 | 4.038 | 3.33 - 4.35 | 390 - 618 |

**The two families do not overlap even at half power** (4.41-5.36 against
3.53-4.35), and each is internally consistent across signals produced by
different code on different grids.

**Window control — this is what settles it.** The same DNS in-loop `C_L`,
same estimator, restricted to the lockstep's own window 46.34-104.54,
gives **4.850** (half-power 4.48 - 5.29).  So the difference is neither
the window nor the estimator: it is the SIGNAL.  Family B is the twin,
which separates from the recorded DNS on the Lyapunov clock (measured
elsewhere in this file: corr 0.9994 at 3 `T_shed`, 0.089 at 8, -0.050 at
20), and over 19 shedding periods it is a different realisation whose
dominant wake frequency need not — and here does not — coincide.

**Estimator spread on one signal**, so the uncertainty is not attributed
to the wrong thing.  On the DNS in-loop `C_L`: argmax 4.687, spectral first
moment 4.399, autocorrelation first peak 4.985, Welch (8 segments, 50%
overlap) 4.687, zero-crossing count 3.488.  The zero-crossing figure is
biased low and is discarded WITH THE REASON: small-amplitude wiggles
recross zero, so the count over-counts periods; it is reported here rather
than dropped silently.  The peak is genuinely broad — the neighbouring
bins sit at 0.97 and 0.29 of the argmax — which is why an argmax, a first
moment and a zero-crossing count all differ and all are defensible.

### WHAT STANDS, with its estimator, window and uncertainty

```
FPC-const, RECORDED DNS trajectory
  T_s = 4.69 t.u.
  estimator : argmax of the Hanning-windowed periodogram
  signal    : scalars.npz Cl_inst (in-loop), 30,000 samples
  window    : t in [45.0, 119.9975], span 75.0 t.u., df = 0.01333
  uncertainty:  +-1 frequency bin -> [4.41, 5.00]
                half-power band   -> [4.41, 5.36]
                estimator spread  -> 4.40 (first moment) .. 4.99 (ACF)
  independent confirmation: the stored fDNS product's probe v gives 4.691
                at x/D = 1, 2, 3 and 5 -- a different producer at 1/100 the
                cadence, agreeing to 0.1%
  ratio to the DEFINED T_shed = D/(0.21 U) = 2.9724 : 1.58

FPC-const, LOCKSTEP RIG trajectory (twin + slaved coarse arm)
  T_s = 4.03 t.u.
  same estimator; window t in [48.07, 104.52], span 56.5 t.u., df = 0.0177
  uncertainty: +-1 bin -> [3.75, 4.36]; half-power -> [3.53, 4.34]
```

**Consequence for the paper sentence.** "20 `T_shed`" = 59.45 t.u. is
**12.7** real shedding cycles of the recorded DNS (range 11.1 - 13.5 across
the half-power band) — *not* 14.8.  The 4.034 would give 14.7 and is the
twin's, so it must not be used for a statement about the record.  `T_shed`
itself is a defined non-dimensionalisation and nothing on any axis moves.

**No shedding number is printed on any canvas** — the ban stands and was
re-checked on the rebuilt set.

## F3 — B8: CLOSED

`ml_closure/extract_pi_cospectra.py`, same three jobs, `rc = 0`.  One data
pass over the stored product: it carries `pi_ff` beside `omega_bar`, so the
truth side needs no twin and no rerun.

Per frame, `psi_bar` by spectral inversion of `omega_bar` on PHYSICAL `k`
(L019), then, on the population `m_train` (MODEL vs TRUTH, CONVENTIONS 2
row 1), valid-zeroed BEFORE the transform with the same window on both
legs (L013):

```
[<Pi*^2>]^{1/2}      <omega* Pi*>      -<psi* Pi*>
T_Z(k) = SUM_{|k|} Re conj(F{m omega}) F{m Pi}
T_E(k) = SUM_{|k|} Re conj(F{m (-psi)}) F{m Pi}
```

Non-dimensionalisation applied ONCE (L002); the dimensional scalars are
stored separately under their own names so no consumer can scale twice.
`m_rig` is recomputed from the product's own `chi` fields and ASSERTED
against the shipped mask array (L008) — zero disagreeing pixels on all
three — and `m_train` is asserted to be a subset of `m_rig`.  `m_train` is
uploaded to the cluster because it cannot be rebuilt there (it needs the
dataset SDF, which lives on ORCD only).

**Consistency check with an external scale (L003):** the k-sum of the
dimensional `T_Z` against the valid-zeroed spatial mean over `N^2` —
Parseval, independent of the shell binning — holds at 5.6e-15 / 1.7e-15 /
0.0 for `T_Z` and 1.6e-16 / 1.8e-16 / 1.0e-15 for `T_E`.

Two files per geometry: `B8_sgs_transfer_budget_consistency.png` (the three
budget scalars against `t/T_s`) and `B8_pi_cospectra.png` (`T_Z(k)`,
`T_E(k)`, time-averaged over the window).  Signed quantities on LINEAR y
(CONVENTIONS 11), mode index `k` (CONVENTIONS 1a).  `T_Z` is positive at
low `k` and negative above `k ~ 35` on FPC — a large-scale source and a
grid-scale drain, the shape an SGS closure must have.

**The ARM side of B8 is still absent and is not substituted**: SMAG and LES
recorded no realised closure terms, and the lockstep arm's are twin-paired.
This figure is the truth leg, labelled `fDNS`, and says so.

## F4 — "WHY DOES IT LOOK LIKE WE HAVE TWO CURVES FOR fDNS?"

**Checked, not assumed, and checked by rendering and reading. It is NOT a
twin. No twin fDNS is drawn anywhere in this deliverable.**

Two different things were found, in two different figures:

**(a) In `06_ABCD_battery/B2_*` there is ONE black `fDNS` curve.** The
apparent second one is the `LES-CNN` curve, which nearly coincides with it
— `LES-CNN` here is the `sgs_brink` arm (exact sub-grid term + exact
Brinkman commutator), so near-coincidence is what it is *for*.  Confirmed
by cropping the delivered PNG to 3x at the upstream shoulder and reading
it: one black line with markers, one coloured line.

**(b) In `05_COMBINED/profile_*` there ARE genuinely two black `fDNS`
curves, and both are the TRUE STORED PRODUCT.** They are two different
TIME AVERAGES of it:

| leg | frames | window | source |
|---|---|---|---|
| SMAG and LES (mseas) | 48 | 45.09 - 103.84 | identical to each other — measured `max|delta| = 0.0` |
| LES-CNN (ORCD lockstep) | 55 arm frames -> **53 unique product frames** | 46.34 - 104.54 | the stored product, paired frame by frame |

Measured difference at `x/D = 1.06` in `<u>/U`: `max|delta| = 0.0522`, 4.7%
of the profile range, and at the wake minimum 0.2149 against 0.2634.

**Proof that the second one is the stored product and not the twin** — the
bundle carries the pairing evidence, which a twin-accumulated leg could not
have: `truth_leg = 'fDNS'`, `product = DNS_LES_s8_specg_jac32_dl15.npz`,
`product_sha256 = a2e74ac8...`, `product_frame_dt = 0.27`, a per-frame
`pairing_offset` array with `|offset|max = 0.1315` against a tolerance of
0.1350 (half the product cadence), `n_truth_unique = 53` with
`n_dup_pairs = 2` — i.e. two arm frames landed on the same product frame.
`fr_core.Case` additionally ASSERTS `truth_leg == 'fDNS'` at load.

**This is the documented behaviour**, recorded earlier in this file: *"Every
distinct truth average is therefore drawn, in the one `fDNS` ink, rather
than one being drawn and called the truth for all three."*  The arms do not
share a frame set and their truth averages differ by up to 14.5% in the
wake column r.m.s., so drawing one and calling it the truth for all three
would be the worse error.  Set 06 takes the other choice — ONE truth, the
reference arm's, with the lockstep truth's deviation quoted
(`||dZ||/||Z||` = 0.0387 / 0.0099 / 0.0167) — which is why B2 shows one
curve and `05_COMBINED` shows two.

**Nothing was changed on this account** — sets 01-05 are approved and
locked, and the second curve is a real, correctly-labelled measurement, not
a defect.  Flagged here so the next reader does not "fix" it.

**One caveat that IS worth acting on:** `truth_leg` is ABSENT from the two
mseas dump bundles, so `fr_core.Case`'s assert defaults to `'fDNS'` and
passes vacuously on them (L008/L010 shape).  Their truth is genuinely the
stored product — `nr_ref_run.py` scores every row against the stored
product frame — but the guard does not prove it for those two.  Adding
`truth_leg` at pull time would make the assert real for all three.  Not
done here: it needs a re-pull, and sets 01-05 are locked.

## F5 — SANAA'S FIGURE REVISIONS, as executed

Everything not listed was left alone.

| item | what was done |
|---|---|
| **A5** | figure title is her verbatim string `A priori model evaluation`; the `m: LES-CNN` panel label is gone (with one model the panel needs no identifier; with several it gets the bare token). The English title knowingly overrides CONVENTIONS 1b for that one string and the code says so. |
| **A6** | the lobe TABLES are off the canvas entirely; the figure is two stacked spectra panels. The lobe bookkeeping is still COMPUTED — it is the L005 guard that stops a signed transfer being read as a ratio — and now lives in the sidecar caption, in `k_phys` (CONVENTIONS 1). |
| **B2** | `B2_..._all_stations.png` restructured from one-panel-per-MODEL to **one panel per `x/D`, every arm inside**, matching the field-plot sets; it now shares `_profile_row` with `B2_..._profiles.png` (L009) and differs only in carrying one row and no wake-core box. The `not-in m_rig` band and its legend entry are removed from BOTH B2 figures. **The POPULATION is unchanged** — the curves still break where the column leaves `m_rig`; only the grey band is gone. Every other profile figure keeps it. |
| **correlation time series** | new `C3_correlation_timeseries.png`: full-band `rho(t)` for SMAG, LES and LES-CNN on ONE axes. The `measured 1/e crossing, <arm> = ... T_shed` rules and legend entries are removed from C1, C3 and this figure. The PINNED reference rates stay (CONVENTIONS 7: reference lines, never fits, and not a measurement of ours). The `e^-1` level is kept and is now NAMED in the legend, so no unexplained rule sits on the canvas. |
| **C1** | one axes, all three models, identified by colour AND dash from the one style source. y label is the expression written out: `eps(t) = ||om_m - om_fDNS||_2 / ||om_fDNS||_2`. The per-band decomposition is off this figure (C3 carries it) and the caption says so. |
| **B11** | legend moved OUT of the axes to below the panel (`bbox_to_anchor` in the axes' own coordinates, so it travels with the panel); y label is `z_b = Z(b)/Z_fDNS` with the prose removed — the enstrophy/amplitude fact moved to the corridor legend entry and the caption. |
| **B11, second PNG** | new `B11_band_enstrophy_ratio_by_band.png`: the `z_b` content only, ONE SUBPLOT PER BAND, y label `z_b = Z(b)/Z_fDNS`, title `z_b(t), b = {k_phys in [k_min, k_max]}` with that band's own RESOLVED edges substituted (the literals in the column names are not the edges). Same corridor and the same CONVENTIONS 12 denominator floor as B11; nothing recomputed (L009). An arm with no `zb` column gets no legend entry — a swatch against a canvas it appears nowhere on is the E2 defect. |
| **B5** | new `B5_scatter_time_averaged_fields_LES-CNN.png`: the same 1:1 scatter for one arm, with the QUANTITY on both axes — hatted on the ordinate for the model, `fDNS`-subscripted on the abscissa for the truth. Same getters, same population, same one-time non-dimensionalisation as B5. Matching is on the TOKEN a reader sees, via `pp_style.label_for`, not the internal arm key. |

## F6 — PARAMETERISATION FOR THE OOD MEMBERS

Nothing was hardcoded that would need editing to add `FPCape-const_short`,
`FPSub-sail_6000` or `FPC-telS-A`.  The driver already takes `--member` and
`--out`; `fr_core.GEOM` / `fr_core.D_EXPECTED` and `pp_c2c4.KEY` are the
two per-member registries and each is a single dict entry.  The new
payloads take `--member` and `--out` only and read L, N, `penalty`, `dt`,
`chi`, `D`, `U(t)` and the frame times from the member's own artifacts, so
they run on a new member unchanged.  The output root is a CLI argument
(`pp_c2c4 --root`), so
`C:\Users\mouza\Downloads\Final_rollout_constant_results_OOD_cases\` needs
no code change.

## F7 — STORED-ARTIFACT DEFECTS RECORDED IN `PATHS.md`

Both are now written beside the product descriptions in `PATHS.md`, under
**STORED-ARTIFACT DEFECTS**, where a consumer will trip over them:

* **D1** — `<MEMBER>/scalars.npz`'s `Cd_inst`/`Cl_inst` normalise by a
  stored `length` that is not the body's `D` (1.0 on cape against 2.6471,
  1.2566 on the submarine against 3.9197), so the stored coefficient is
  2.65x and 3.12x too large.  The dimensional `Fx`/`Fy` are unaffected.
  This defect is also what corrupted E4's cape and submarine
  overstatement factors (see F1).
* **D2** — the failed members' raw `DNS.npy` / `DNS_FR.npz` still hold NaN
  frames past the last clean one while their refiltered products are
  truncated.  Measured first non-finite `DNS.npy` frame: FPC-ramp 190
  (t 85.95), FPCape-ou 200 (t 90.45), FPCape-ramp 135 (t 61.20),
  FPCape-tel 112 (t 50.85), against product frame counts 190 / 200 / 135 /
  112.  `DNS_FR.npz['times']` is the full 266 entries on every member and
  does not stop at the clean end either, so a count taken from it is not a
  clean-frame count.  Anything globbing raw frames ingests NaN silently
  (L018).  The three constant-inflow members this deliverable uses are
  clean end to end, verified frame by frame by the same pass.

## F8 — A DEFECT INTRODUCED AND CAUGHT IN THIS ROUND (rendering, not grepping)

Worth recording because it would have shipped silently and because the
build command that causes it looks correct.

`make_paper_plots.py --apriori-bundle ...` runs the WHOLE SUITE, not just
A1-A6: on the a-priori bundle it also produces B2 (both layouts), B6, B7,
B9, C1 and D2, from a Case that carries only `fDNS` and `LES-CNN`.
`merge_apriori_into_set.py` then copies EVERY file from the staged
directory into the target, so those six overwrote the rollout versions and
the delivered B2 and C1 lost `SMAG` and `LES` entirely.

**Found by rendering the delivered B2 and reading it** — the arms were
missing and the y-range had shrunk to match.  A grep of the source would
have found nothing wrong: both producers are correct in isolation.

Fix, and it matches this file's own description of the intent ("A1-A6 come
from `--apriori-bundle` and are merged"): the a-priori render is now
invoked with `--only A1,A2,A3,A4,A5,A6`, and the stale non-A files were
deleted from `abcd_stage/render_ap/`.  The merge now reports **12 files
copied, 6 manifest rows** instead of 26 and 32.

Delivery is now a tool rather than a habit:
`analysis/paper_plots/deliver_set06.py` syncs the render tree into her
PNG-only folder, removes stale delivered PNGs (it removed
`B5_scatter_time_averaged_fields_nn.png`, the arm-key filename replaced by
the token one), runs `pp_c2c4` AFTERWARDS, and then ASSERTS that the
delivered `B8_sgs_transfer_budget_consistency.png` is NOT byte-identical to
the render tree's GAP CARD of the same name.  Two producers write that
filename; a silent reversal of their order would put a gap card back into
an approved folder with nothing saying so, and the assert is what stops it.

---

# G — THE TWIN AUDIT, AND THE `t = t_start` ANCHOR (2026-08-07)

Two verification tasks from Sanaa, both answered by MEASUREMENT.  Result
first: **no delivered figure, table or number in
`Final_rollout_constant_results\` is scored against the twin.**  Every
truth leg is the stored `DNS_LES_s8_specg_jac32_dl15.npz` product, and
that is now proven numerically rather than asserted.

## G1 — THE TWIN AUDIT

### G1a — the numerical proof (SGE **1845411**, `rc = 0`)

`ml_closure/audit_truth_leg.py` re-accumulates `truth_s_om`,
`truth_s_om2` and `truth_s_Zk` **directly from the stored product**, over
exactly the frames each delivered bundle says its truth leg used, and
compares against the bundle's own values.  The comparison is not a mean:
it is the total, the sum of squares, and **24 fixed pixels drawn from a
seeded RNG** — a mean can agree between two realisations of the same
statistics, 24 pixels cannot.

L008: the two sides are genuinely different producers.  The bundles were
written on another host by another script from the arms' own stored
snapshot fields; this recomputation reads only the shipped product.  The
check CAN fail, and would, on a twin-summed accumulator.

| member | arm | bundle kind | frames | rel(Σ) | rel(Σ²) | max rel over the 24 pixels | verdict |
|---|---|---|---|---|---|---|---|
| FPC-const | SMAG | dumps | 48 | 1.5e−16 | 1.5e−16 | **0.0** | product |
| FPC-const | LES | dumps | 48 | 1.5e−16 | 1.5e−16 | **0.0** | product |
| FPC-const | **LES-CNN** | **lockstep** | 55 | 2.5e−16 | 2.2e−16 | **0.0** | **product** |
| FPCape-const | SMAG | dumps | 111 | 2.6e−16 | 0.0 | **0.0** | product |
| FPCape-const | LES | dumps | 111 | 2.6e−16 | 0.0 | **0.0** | product |
| FPCape-const | **LES-CNN** | **lockstep** | 118 | 1.2e−16 | 0.0 | **0.0** | **product** |
| FPSub-sail_3900 | SMAG | dumps | 120 | 0.0 | 0.0 | **0.0** | product |
| FPSub-sail_3900 | LES | dumps | 120 | 0.0 | 0.0 | **0.0** | product |
| FPSub-sail_3900 | **LES-CNN** | **lockstep** | 120 | 1.9e−16 | 0.0 | **0.0** | **product** |

The 24-pixel probes are **bit-identical** on all nine.  The lockstep
bundles' `truth_times` land on the product's own frame grid with
`max |t_truth − product grid| = 0.0` on all three, i.e. every truth frame
IS a product frame, not an interpolation.

**This closes the `truth_leg` hole.**  FPC's two mseas bundles carry no
`truth_leg` key at all, so `fr_core.Case`'s assert defaulted to `'fDNS'`
and passed vacuously on them (cape's and the submarine's do carry it).
The hole is now closed by measurement instead of by an assert that cannot
fail: those two bundles' truth accumulators reproduce the product exactly.

### G1b — the premise, corrected

The concern was that the lockstep arms' accumulators "were summed against
the re-integrated twin and cannot be re-paired after the fact".  **That is
true of `stats.npz` on ORCD, and the delivered bundles do not use it.**
`ml_closure/pull_fdns_final7.py` re-extracts from the arm's stored
SNAPSHOT FIELDS, pairing each arm frame to the nearest stored product
frame (tolerance = half the product spacing; the job FAILS rather than
pairing across a gap), and accumulates

```
wt  = OM[j[i]]                    <- the stored product's omega_bar   -> truth_s_*
wtw = S[p + '_omega_truth']       <- the TWIN
```

`wtw` is read ONLY to compute the `twinVfdns_*` diagnostic rows.  It never
enters an accumulator.  The panel fields follow the same rule:
`short_truth`/`long_truth` = `OM[j[i]]`, `short_Pi_truth`/`long_Pi_truth`
= the product's `pi_ff`, and the twin is stored under the explicitly
twin-named keys `short_twin`/`long_twin`.

**Repo-wide grep for any consumer of a twin-tagged key inside
`analysis/`: exactly one hit**, `pp_abcd.py:384`
`st['UNPHYSICAL_twin_fine_forces'] = ff` — a WRITE, under the `UNPHYSICAL_`
prefix, and **nothing reads it**.  `short_twin`, `long_twin`,
`_omega_truth`, `twin_rig_*`, `twinVfdns_*` and `TWIN_*` have **zero
readers** anywhere in `analysis/`.

### G1c — figure by figure

| figure / quantity | truth leg | how it was established |
|---|---|---|
| **Sets 01/02/04/05** (`fr_sets`): field panels, `eps/a/rho`, column r.m.s., profiles, `E(k)`/`Z(k)` | stored product | `fr_core.Case.field/profile/spectrum/col_rms_omega` read `*_truth` / `truth_s_*` from the three bundles — all nine verified in G1a. `fr_core.Case` also asserts `truth_leg == 'fDNS'` where the key exists. |
| Set 05 `transfer` (`T_Z`) | stored product `pi_ff` | `case.pi(horizon,'truth')` -> `*_Pi_truth` = `PIF[j[i]]` (code, G1b) |
| **Set 03** `fDNS` vs `DNS` profiles | stored product (coarse leg) + `DNS.npy` (fine leg) | no rollout and no twin is involved at all; frame registration measured at offset 0 |
| **A1–A6** | stored product, held-out frames | the a-priori bundles carry `product: specg_jac32_dl15`, frame times on the product's own grid (102.06, 102.33, … = multiples of 0.27; 102.15 … of 0.45) and **no twin key of any kind**; they are an offline evaluation, not a rollout |
| **B1–B7, B9, B11** | stored product | built from `case.truth` / `arm.stats['truth_s_*']` — the G1a-verified accumulators |
| **B8** | stored product `pi_ff` | `extract_pi_cospectra.py` reads the member's product only |
| **C1, C3, C3(banded)** — SMAG, LES | stored product | `nr_ref_run.py` scores every row as `metric_row(om_arm, C.om_bar[idx], …)`, i.e. against the stored product frame; the run also records `meta['product']` |
| **C1, C3, C3(banded)** — LES-CNN | stored product | its own `progress.csv` is TWIN-scored and is **not read**. `pp_abcd._progress_from_rows` maps ONLY `fdns_rig_*` -> `{corr, rel, corr_anom, rel_anom, amp}`. Verified by loading all three cases: the `nn` arm's prog carries exactly `{amp, corr, corr_anom, rel, rel_anom, t, truth_pairing_offset, metric_version}` and no `twin_*` column. |
| **C1/C3 twin overlay curves** | — | `pp_timeresolved.TWINS = ('twin','twin_coarse')`; measured `_twins(case) == []` on all three members, so no twin curve is drawn |
| **C2** probes | stored product | `extract_forces_probes.py` samples the product's `ubar`/`vbar`; the lockstep `probes.npz` contributes its `arm_*` channels only and its `truth_*` channels are deliberately not carried into the file |
| **C4** | `DNS.npy` (fine) and the stored product | the `DNS` leg is the fine trajectory's own field/recorder; the `fDNS` leg is the product. `forces_probes_*.npz` does store `TWIN_t`/`TWIN_Iu_fine` — **not read by `pp_c2c4`** (grep: zero consumers) |
| **C5, D1, D2** | — | registers and cost/protocol tables; no truth leg |

**FINDING: none.  Nothing in the delivered folder is twin-scored.**

The twin remains in the record where it belongs — as the `twinVfdns_*`
diagnostic rows and the `UNPHYSICAL_`/`*_twin` keys inside the bundles —
and none of it reaches a canvas.

## G2 — THE `t = t_start` ANCHOR

### G2a — rho does NOT start at 1 because no row exists at `t_start`

Measured, per member and arm:

| member | product frame `dt` | metric-row `dt` | first metric row | offset from `t_start` | rho at that first row |
|---|---|---|---|---|---|
| FPC-const (`t_start` 45.09) | 0.27 | **0.27** | 45.36 | **+0.27** | LES 0.7693, SMAG 0.7940 |
| FPCape-const (`t_start` 45.0) | 0.45 | **0.45** | 45.45 | **+0.45** | LES 0.7545, SMAG 0.7669 |
| FPSub-sail_3900 (`t_start` 45.0) | 0.45 | **0.45** | 45.45 | **+0.45** | LES 0.5479, SMAG 0.5752 |

**The metric cadence IS the product frame cadence**, and that is why it
differs between members: the rig scores each row against a STORED product
frame, so it can only produce a row where a product frame exists.  FPC's
product is saved every 0.27, cape's and the submarine's every 0.45.  The
first row is therefore exactly one product frame after the start, and by
then rho has genuinely fallen.  **The fall is real, not a rendering bug**
— consistent with an O(1) omitted sub-grid term rather than with chaos,
which on this flow needs ~0.5 `T_shed` to do that much.

### G2b — rho = 1 at `t_start`: PROVEN, and what kind of statement it is

`nr_ref_run.py` refuses a `t_start` that is not a stored product frame
(*"the IC IS a stored frame"*) and then builds the coarse IC as
`om0 = C.om_bar[i0]` — the product frame itself.  **So arm and truth are
the same array at `t_start` and rho = 1, eps = 0 are IDENTITIES, not
measurements.**  Saying otherwise would be dressing up `f(x) == f(x)`.

What IS measurable, and was measured, is the path between that identity
and the recorder — state construction, the spectral round trip, the f32
field dump — any of which could break it.  The first stored field of each
arm's `fields.npz`, at `t = t_start`, against the product frame at the
same time, on `m_rig`:

| member | product frame | corr | relative L2 | max abs difference | truth r.m.s. |
|---|---|---|---|---|---|
| FPC-const | index 166, t = 45.09 | **1.000000000000** | 1.15e−17 | 8.9e−16 | 0.9599 |
| FPCape-const | index 99, t = 45.00 | **1.000000000000** | 1.12e−17 | 1.8e−15 | 2.4962 |
| FPSub-sail_3900 | index 99, t = 45.00 | **1.000000000000** | 1.92e−18 | 4.4e−16 | 1.2433 |

**No IC inconsistency.**  The identity survives the recorder to machine
precision on all three.

**One gap, stated rather than glossed.**  This is measured for the two
mseas arms (SMAG, LES), whose first dump IS at `t_start`.  The ORCD
lockstep arm (`LES-CNN`) stores its first snapshot at `t_start + 1 T_shed`
(48.06 on FPC), so it has no IC frame to compare, and its IC source
`fine_ic_t45p09.npz` exists on ORCD only — it is not on mseas (checked).
Its coarse IC is the same fine state at `t_start` through the same
`specg` filter chain that built the product, so the identity holds by the
same construction, **but it was NOT separately measured** and is not
claimed to have been.

### G2c — what was drawn

> **SUPERSEDED IN PART on 2026-08-07 by section H1 below.** The marker is
> unchanged and still identifies the point; the curves are now JOINED to
> it, at Sanaa's instruction, and the axis they are joined on was wrong
> when this section was written (H2). Read H1 and H2 with this.

`pp_timeresolved._anchor` puts the identity on the canvas as a **distinct
open marker at `x = 0`**, named in the legend by its VALUE — no prose, per
the math-only convention:

* `C3_correlation_timeseries.png` (the one-axes rho) — open star at
  `(0, 1)`, legend `$\rho(t_0) = 1$`
* `C3_correlation_timeseries_banded.png` — the same star on the full-band
  panel AND on every band panel (identical fields at `t_start` means every
  band-passed field is identical there too, so the anchor is 1 in every
  band), plus `$\rho(t_0) - \rho_{\rm anom}(t_0) = 0$` on the anomaly panel
* `C1_normalised_L2_error_timeseries.png` — `eps = 0` cannot sit on a log
  axis, so the marker is a down-triangle on the axis FLOOR at `x = 0` and
  the legend carries the value, `$\epsilon(t_0) = 0$`

One marker serves every arm because every arm starts from the same field.
The decorrelation is now readable from its true origin: on FPC-const the
no-closure arms fall 1 -> 0.77 within 0.09 `T_shed` and to ~0 by 2, while
`LES-CNN` holds above 0.87 for about 7 `T_shed`.

## G3 — SANAA'S ARM COLOUR RULING (2026-08-07), AND WHERE IT LIVES

Her ruling, verbatim, applied to EVERY figure in EVERY set:

| token | colour | line | why it is distinguishable without colour |
|---|---|---|---|
| `fDNS` | **bold black** `#000000` | solid, `lw = 3.0` | the only heavy line on any canvas; it is the reference |
| `SMAG` | **purple** `#7b3fa0` | solid, `lw = 1.7` | profile figures carry its `+` marker |
| `LES` | **red** `#d62728` | **dashed**, `lw = 1.7` | the only dashed model arm; open-circle marker on profiles |
| `LES-CNN` | **green** `#1a9850` | solid, `lw = 1.7` | — |
| `DNS` | steel blue `#1f6fb2` | dashed, `lw = 2.0` | chosen here (see below) |

**`DNS`'s treatment is a choice and this is the reason.**  It is not in her
list because it never shares a canvas with the three model arms -- it
appears only beside `fDNS`, in set 03 and on the DNS-side force panels.
Blue is the one hue none of the four uses, so it cannot be confused with
any of them; and against `fDNS`'s bold black SOLID line a thinner DASHED
blue one differs in hue, weight AND dash, so the pair stays readable in
greyscale and under any colour deficiency.

**ONE DEFINITION: `analysis/paper_plots/arm_palette.py`.**  This campaign
has two figure engines -- `analysis/final_rollout` (sets 01-05) and
`analysis/paper_plots` (the A/B/C/D battery) -- and each used to carry its
own colour literals.  A ruling applied to one and not the other is exactly
how two figures of the same run come to disagree, so both now IMPORT the
same module and neither keeps an arm colour literal (L009).  It serves the
mapping under BOTH vocabularies, the reader's token (`fDNS`, `SMAG`, ...)
and the battery's internal arm key (`truth`, `smag`, `none`, `nn`, `dns`),
so a consumer cannot half-apply it.

The ruling covers LINE STYLE and WEIGHT as well as hue -- "LES dashed red"
is a dash ruling and "fDNS bold" is a weight ruling -- so `style_for`,
`PROFILE_STYLE` and `fr_core.LS/LW` all take theirs from the same place.
Two consequences worth stating:

* `fDNS` used to be black **dashed** on spectral and time-series panels
  (the old PLOT_CONVENTIONS rule).  It is now bold black SOLID everywhere.
* The profile figures keep the protocol's marker SHAPES (filled circle /
  open circle / plus) and take only their INK from the ruling.

**The one honest caveat.**  The superseded palette was a checker-validated
categorical triple (`#2471a3 / #0f9b8e / #c0392b`, worst adjacent dE 12.9
deutan).  Under the new ruling `SMAG` and `LES-CNN` are both SOLID and are
separated by hue alone -- purple against green is the weakest pair of this
set under deuteranopia.  That is her explicit ruling and it is followed;
it is recorded in `arm_palette`'s docstring and here so the limitation is
known rather than discovered.  Every other pair carries a second cue
(weight for `fDNS`, dash for `LES`, marker shape on profiles).

> **THIS CAVEAT IS CLOSED, and the hex values above are SUPERSEDED, by
> section H4 below** (2026-08-07, Sanaa: *"you can pick colours that are
> easy to see and inclusive"*).  The assignment is the same -- black,
> purple, red-dashed, green, blue-dashed -- on Okabe-Ito hues, and the
> weakest pair is now measured rather than conceded.  The marker shapes
> named in the last sentence are gone (H3), which is exactly why the dash
> cue in H4 was added.  H4 is the live record; this section is kept for
> the history and for `DNS`'s rationale, which is unchanged.

**Verified by RENDERING AND READING**, not by trusting the constant -- a
style constant that never reaches the canvas has happened twice in this
campaign.  One figure from each set was opened and read after the rebuild
(see the report accompanying this round).

---

# H — THE 2026-08-07 PROOF-CHECK ROUND: THE `t_0` JOIN, LINES-ONLY, AND A CVD-SAFE PALETTE

Three instructions from Sanaa, applied together, plus one DEFECT that the
first of them exposed and that had to be fixed before it could be carried
out at all.  Read H2 first if you only read one: it moved curves.

**State after this round: 865 PNGs, zero non-PNG, 283 / 291 / 291 on FPC /
FPCape / FPSub — the file SET is byte-for-byte the same list as before it
(`find … ! -name '*.png'` → 0; a name-by-name diff against the pre-round
tree → IDENTICAL FILE SET).  438 of the 865 were regenerated and 427 are
byte-identical to their previous versions.**  The 427 are the `fieldplots/`
tree (270 — vorticity panels carry no arm ink) plus the tables, error maps,
truth-only spectra and the two `_all_stations` layouts that colour by
station rather than by arm.  Everything that draws an arm changed, which is
the expected footprint of a palette applied at its single source.

Rebuilt with `analysis/final_rollout/_build_all.sh` (sets 01–05, three
members, all `rc = 0`) and then `make_paper_plots --abcd` +
`--apriori-bundle --only A1..A6` + `merge_apriori_into_set` +
`deliver_set06.py` (set 06, three members; the delivery tool's own
assertions pass: 32 PNG each, zero non-PNG, B8 is the truth-side figure).

## H1 — the `t_0` anchor is now JOINED to the curves

Sanaa: *"else it looks like we started from different fields.  We are
starting from fDNS at time t0, and therefore we should at least connect the
curves to that to clearly show we are starting at rho = 1."*

Each arm's line now BEGINS at `(t_start, 1)` — at `(t_start, 0)` on the
anomaly panel, at the bottom of the axis on `C1`'s log ordinate — and runs
to that arm's first scored point.  The anchor MARKER is unchanged (large,
white-filled, heavy dark edge, no arm's ink, named in the legend by its
value), so the point stays identifiable; it is simply no longer orphaned.

Applied to `C3_correlation_timeseries_banded` (full-band panel, EVERY band
panel, and the anomaly panel where the anchor is
`rho - rho_anom = 0`), `C3_correlation_timeseries`, and
`C1_normalised_L2_error_timeseries`.

### This is an IDENTITY, not fabricated data — and that is why it may be drawn

Recorded here so that no later reader "corrects" it as invented:

* `rho(t_start) = 1` and `eps(t_start) = 0` are EXACT.  `nr_ref_run.py`
  refuses a `t_start` that is not a stored product frame and then builds the
  coarse IC **as** that frame (`om0 = C.om_bar[i0]`), so the arm state and
  the truth state are THE SAME ARRAY there.
* The path from that identity to the recorder — state construction, the
  spectral round trip, the f32 field dump — is the part that could break,
  and it was MEASURED (G2b, SGE **1845411**): corr **1.000000000000**,
  relative L2 1.15e-17 / 1.12e-17 / 1.92e-18, max abs difference
  <= 1.8e-15 on FPC / cape / sub.
* So the curve genuinely passes through the anchor.  The drawn segment
  interpolates between two known points exactly as every other segment of
  the curve does.

**What the segment does not carry is SAMPLES, and there is one reason for
that:** the rig can score a metric row only where a stored product frame
exists, so **the metric cadence IS the product frame cadence** — 0.27 on
FPC-const, 0.45 on cape and the submarine — and the first scored row is one
product frame after the start.  For `SMAG` and `LES` the join therefore
spans exactly one product frame (0.0908 `T_shed` on FPC, 0.0714 on cape,
0.0482 on the submarine).  `LES-CNN` reports on its own snapshot clock and
its first row is further out (0.4205 / 0.0992 / 0.0670 `T_shed`), so its
join is the longest segment on the canvas — a property of its recorder,
not of its solution, and the reason the exact offsets are tabulated in H2.

**The one gap, stated rather than glossed** (unchanged from G2b): the
identity was MEASURED for `SMAG` and `LES`, whose first stored field is at
`t_start`.  The ORCD lockstep arm (`LES-CNN`) stores its first snapshot a
period later and its IC file `fine_ic_t45p09.npz` exists on ORCD only, so
the identity holds there **by the same construction but was not separately
measured**, and nothing here claims otherwise.

The note travels with the figures: one string, `pp_timeresolved._JOIN_NOTE`,
is written into the caption of all three (L009 — three figures cannot state
one fact three ways).

## H2 — THE DEFECT H1 EXPOSED: `x = 0` WAS NOT `t_start`, AND THE ARMS WERE ON DIFFERENT CLOCKS

Found while placing the join, because the join could not be drawn correctly
without settling what `x = 0` means.  **This moved curves; it is not
cosmetic.**

`pp_style.tau` — the ONE tau converter (H2 of the canvas rules) — computed
`(t - t[0]) / T_shed`, i.e. it normalised **every series to its own first
sample**.  Two consequences, both measured on all three members:

| member | `t_start` | first metric row | that row's TRUE `tau` | where it was DRAWN |
|---|---|---|---|---|
| FPC-const | 45.09 | SMAG/LES 45.36 | **0.0908** | 0.0 |
| FPC-const | 45.09 | **LES-CNN 46.34** | **0.4205** | 0.0 |
| FPCape-const | 45.0 | SMAG/LES 45.45 | 0.0714 | 0.0 |
| FPCape-const | 45.0 | LES-CNN 45.625 | 0.0992 | 0.0 |
| FPSub-sail_3900 | 45.0 | SMAG/LES 45.45 | 0.0482 | 0.0 |
| FPSub-sail_3900 | 45.0 | LES-CNN 45.625 | 0.0670 | 0.0 |

1. **The `rho(t_0) = 1` marker sat at the abscissa of a sample worth 0.77.**
   Drawn at `x = 0`, it was drawn on top of the first scored row rather than
   one product frame before it.  That is precisely what made the figure read
   as three arms starting from three different states — Sanaa's complaint
   was the visible symptom of this.
2. **Arms with different frame sets shared an axes on different clocks.**
   On FPC-const the lockstep arm was shifted LEFT by 0.42 `T_shed` against
   the two reference arms it is compared with.

**Three independent checks say `t_start` is the intended origin**, which is
what makes this a defect and not a convention: the axis label has always
read `(t - t_0)/T_shed`, and `t_0` means `t_start` everywhere else in this
campaign (CONVENTIONS 3b, `fr_core`); the anchor's own legend entry claims
`rho(t_0) = 1` AT that abscissa; and `pp_c2c4` — the producer of the
DELIVERED `C2` and `C4` — independently computes `(t - G['t_start'])/T_s`.
Two implementations of one axis disagreed by one product frame (**L009**),
and this was the wrong one.  The doc's own sentence in G2c, *"the no-closure
arms fall 1 -> 0.77 within 0.09 `T_shed`"*, was not readable on the canvas
it described: the fall occupied zero horizontal distance (**L003** — two of
our own numbers contradicting each other is a stop, not a finding).

**Fix:** `pp_style._tau_origin` takes the run's recorded `t_start`, and
falls back to the series' first sample only when a case records none or
records one AFTER the series begins — announcing the substitution on stdout
rather than making it silently (**L010**).  `pp_rarm.load_member_tracks` now
carries `t_start` with each overlaid member so the multi-member `C1` obeys
the same rule.

**Figures this moved** (all of set 06; the shift is the offsets in the table
above): `C1`, `C3`, `C3_..._banded`, `C5` (its correlation-threshold
crossings move by the same amount), `B11`, `B11_..._by_band`.  Sets 01–05
never used `pp_style.tau` and are unaffected by H2.  `C2` and `C4` were
already correct and did not move.

## H3 — NO MARKERS ON ARM CURVES

Sanaa, looking at `B3_rms_velocity_profiles`: *"I don't want cross or
circles ... everything just a line no dots, it looks weird.  Just the
colours change and that's it."*

The protocol 3.0 symbol convention ([KPC24] / [PC21] / [SM23]: filled circle
for truth, open circle for no-model, plus for Smagorinsky) is **no longer
drawn on any arm curve**.  The decision lives in `arm_palette` — the single
module both figure engines import — as `marker='none'` in the spec, so it
cannot drift back per figure (**L009**).  `pp_style.PROFILE_STYLE` is now
that spec plus two z-orders and nothing else, which means a `profile=True`
curve and a `profile=False` curve of the same arm are now the same line.
The marker-stride heuristic (`pp_posteriori._marker_stride`) is deleted
rather than left behind as a branch that can no longer fire (**L014**).

**Where markers actually were:** only in `analysis/paper_plots`, i.e. set
06.  Sets 01–05 have drawn plain lines all along — verified by opening
`FPC/05_COMBINED/profile_u_rms_by_station.png` and
`FPC/03_fDNS_vs_DNS/profile_u_rms_by_station.png` before touching anything.

**Three marks are NOT arm data series and deliberately stay:**

| mark | where | why it stays |
|---|---|---|
| `rho(t_0) = 1` / `eps(t_0) = 0` anchor | C1, C3, C3a | a single annotated point identifying an identity; Sanaa asked for it (H1) |
| open circles on unrankable shells | sets 01–05 error spectra | the ruled `rho(k) < 0.2` not-rankable marking, an annotation of the shell |
| 1:1 scatters | B5, B5m, B6 | genuine point clouds |

**One that stays and should be RATIFIED rather than assumed** — flagged, not
absorbed: `C2_probe_timeseries` draws an arm as MARKERS instead of a line
when that arm's probe record has fewer than `LINE_MIN_SAMPLES_PER_TS`
samples per shedding period.  On FPC-const that fires for `SMAG` and `LES`,
measured at **2.38 samples per `T_shed`** against `fDNS`'s 11.0 and
`LES-CNN`'s 312.9; on cape and the submarine every leg is a line (10.1–20.7
and 548–762).  Drawing a line through 2.38 samples per period would assert a
resolution the record does not have, so it was left alone — but it is a
circle on a canvas, which is what Sanaa asked to be rid of, and she should
rule on it.

## H4 — THE PALETTE: OKABE-ITO, VERIFIED BY SIMULATION

Sanaa: *"you can pick colours that are easy to see and inclusive."*  Her
ASSIGNMENT is unchanged and still recognisable; only the hues move onto the
Okabe-Ito colour-blind-safe set.

| token | hex | line | was |
|---|---|---|---|
| `fDNS` | **`#000000`** black | solid, `lw = 3.0` | unchanged |
| `SMAG` | **`#CC79A7`** reddish purple | **dash-dot**, `lw = 1.7` | `#7b3fa0`, solid |
| `LES` | **`#D55E00`** vermillion | dashed, `lw = 1.7` | `#d62728` |
| `LES-CNN` | **`#009E73`** bluish green | solid, `lw = 1.7` | `#1a9850` |
| `DNS` | **`#0072B2`** blue | dashed, `lw = 2.0` | `#1f6fb2` |

`analysis/paper_plots/arm_palette.py` remains the ONE definition; both
engines import it and neither keeps an arm colour or dash literal (L009).

### The verification — measured, then LOOKED AT

Tool: `colorspacious` 1.1.2 — Machado/Oliveira/Fernandes (2009) CVD
simulation at severity 100 (full dichromacy) and CAM02-UCS `deltaE`.  A
library, not a local re-implementation of either step (**L011**).

Worst-pair `deltaE` over all five arms:

| vision | this palette | the hand-picked set it replaces |
|---|---|---|
| normal | **31.7** | 28.6 |
| deuteranomaly | **14.8** | **4.6** |
| protanomaly | **14.0** | 12.4 |
| tritanomaly | **11.7** | 10.9 |

Restricted to pairs that actually SHARE A CANVAS — `DNS` appears only beside
`fDNS`, in set 03 and the DNS-side force panels — the worst case is
**`SMAG` vs `LES-CNN` at deuteranomaly, `deltaE` 14.8**, of which
`dJ' = 7.1` is LIGHTNESS and therefore survives greyscale.  That clears the
**12.9** of the checker-validated categorical triple this campaign used
before the hand ruling, and is **3.2x** better than the set it replaces.
`SMAG` vs `LES` bottoms out at 16.0 (tritanomaly); every pair involving
`fDNS` stays above 52 under every simulation.  The two sub-15 pairs that are
NOT in that list — `SMAG`/`DNS` 14.0 protan, `LES-CNN`/`DNS` 11.7 tritan —
never appear together on a canvas, and must be re-checked if a future figure
ever puts `DNS` beside the model arms.

### The dash-dot on `SMAG` was earned by the image, not by the number

The numbers above pass.  The PICTURE did not, quite: `FPC/05_COMBINED/
profile_u_rms_by_station.png` was rendered with the new hues and pushed
through the same simulator AS AN IMAGE, and under deuteranopia `SMAG` and
`LES-CNN` read as two greys separated by lightness alone — legible, but not
comfortable, and comfort is the whole point of the instruction.  With the
protocol markers gone (H3) they were the only all-solid pair on a shared
canvas, so `SMAG` took a **dash-dot**.  Every arm now carries a cue besides
hue:

```
fDNS      the only HEAVY line (lw 3)
SMAG      DASH-DOT
LES       DASHED
LES-CNN   the only thin SOLID
DNS       DASHED (never on a canvas with the model arms)
```

This is the one place the palette goes beyond Sanaa's words: she opened up
the COLOURS, and a dash is not a colour.  It is recorded here for that
reason.  Reverting it is one character in `arm_palette._SPEC`.

**One figure cannot use the dash cue, and it is named rather than left to
be discovered.**  `profile_<q>.png` — the all-stations layout of sets 01–05
— spends the LINESTYLE on the STATION (`fr_sets.profiles`, `SLS[si]`) and
the colour on the arm, so all four arms at one station share a dash.  On
that one figure `SMAG` against `LES-CNN` is back to the 14.8 / `dJ' = 7.1`
case: rendered and read under deuteranopia, they are two greys of clearly
different lightness — legible, and the weakest panel in the deliverable.
It carries twelve overlapping curves by design and the per-station layout
(`profile_<q>_by_station.png`, where the dash cue IS available) is the one
built for reading a comparison at a fixed cut.  Changing that encoding
would be a redesign of an approved figure, so it was not done; it is
flagged for ratification instead.

**Verified by RENDERING AND READING, not by trusting the constants** — a
style constant that never reaches the canvas has happened twice in this
campaign, and this round found a third (H2) by the same method.

---

# I — THE 2026-08-08 COMPLETION ROUND: FPC REBUILT, AND SET 06 CAUGHT STALE

The H round (above) was interrupted mid-rebuild of FPC.  This round finished
it, and found that H's own palette had reached only ONE of the two figure
engines.  Final state: **865 PNGs, zero non-PNG, 283 / 291 / 291** on
FPC / FPCape / FPSub — the delivery walk and an independent filesystem sweep
(`find … ! -name '*.png'` → 0, `-size 0` → 0) both pass.

## I1 — what was actually incomplete, measured not assumed

FPC's `02_LES`, `03_fDNS_vs_DNS`, `04_LES-CNN` and `05_COMBINED` had been
emptied by the driver's `_reset` and were being refilled when the session
ended; `01_SMAG`, `06` and `fieldplots` were intact.  The build loop
(`analysis/final_rollout/_build_all.sh`) was **still alive as an orphan
process** and was allowed to finish rather than be restarted — E0 forbids a
second loop against the same folder, and starting a fresh one would have
reproduced exactly the incident E0 describes.  It rebuilt sets 01–05 for ALL
THREE geometries (`rc = 0` each), which is what the loop is for: cape's and
the submarine's 01–05 predated the palette too.

## I2 — THE REAL DEFECT: SET 06 WAS STALE, AND ONLY THE PICTURE SHOWED IT

Sets 01–05 (`analysis/final_rollout`) and set 06 (`analysis/paper_plots`)
are two engines.  H4's Okabe-Ito palette reached `arm_palette.py`, which
`fr_core` imports — so sets 01–05 were correct.  But `pp_timeresolved.py`
still carried its own colour literals and was only routed through
`arm_palette` at **00:22–00:23 on 2026-08-08**, whereas set 06 had been
DELIVERED at **22:50–22:59 on 2026-08-07**.

**Found by opening the delivered `FPC/06_ABCD_battery/C3_correlation_timeseries.png`
and reading it**: it showed `SMAG` as SOLID PURPLE (`#7b3fa0`), the
superseded G3 hue, against a spec that says `#CC79A7` DASH-DOT.  A grep
would have found nothing — `arm_palette.py` was already correct; the figure
simply predated the module that consumes it.  This is the third time in
this campaign a style constant failed to reach a canvas, and the third time
RENDERING caught it (F8, H2, now I2).

Consistency check (L003): the two observations agree.  `FPC/05_COMBINED/profile_u_rms_by_station.png`,
built at 00:22 by the OTHER engine, already carried the new palette; the
same-day set 06 did not.  That pair fixes the cause as the engine boundary
and not the palette file.

Scope, taken from mtimes rather than guessed: exactly three modules changed
after set 06 was rendered — `pp_style.py`, `pp_timeresolved.py`,
`arm_palette.py`.  `pp_style` is imported by every figure in the battery, so
the whole of set 06 was re-rendered for all three geometries, not just
C1/C3.

## I3 — the rebuild, and the F8 guard held

`analysis/paper_plots/_rebuild_set06.sh` (new; writes ONLY into
`abcd_stage/`, never into her folder) runs per member:

```
make_paper_plots.py --abcd <M>             --out abcd_stage/render/<M>
make_paper_plots.py --apriori-bundle <B> --member <M> \
                    --only A1,A2,A3,A4,A5,A6   --out abcd_stage/render_ap/<M>
merge_apriori_into_set.py --staged … --target …
```

`--only` is load-bearing (F8): without it the a-priori pass runs the whole
suite and the merge overwrites the rollout B2/B6/B7/B9/C1/D2 with two-arm
versions.  Bundles: `Downloads/training_new_results/apriori_bundles/apriori_{FPC-const,FPCape-const}.npz`
and `abcd_stage/pull/apriori_FPSub-sail_3900.npz`.

`rc = 1` on the `--abcd` and merge steps is the **H6 banned-vocabulary gate
firing on SIDECARS** (`_manifest.csv`, `README_POPULATIONS.md` contain the
words "arm"/"exact"), not on any canvas.  Those files stay in `abcd_stage/`
and never enter the PNG-only folder.  Delivery is `deliver_set06.py`, run
only after the 01–05 loop had finished, and its B8 order-assert passed on
all three (`B8 is the truth-side figure`, not the gap card).

## I4 — A CONCURRENCY INCIDENT, AND THE PROVENANCE CHECK THAT CLOSED IT

A queued command from the interrupted session **re-executed itself** under
the resumed `claude.exe`: a bare `for m in …; do make_paper_plots --abcd $m;
done` loop with **no merge step**.  Killing it caused the harness to RETRY
it, so it was allowed to run to completion instead of being fought.

Why that mattered: the `--abcd` pass also writes
`A4_apriori_correlation_table.png`, and the ROLLOUT-sourced A figures are
the ones the a-priori integrity gate withholds (median amplitude ratio 4450
/ 4877 against a gate of 100).  A silent `A4` swap would have put a
withheld-provenance figure into an approved folder.

**Closed by measurement, not by reasoning about which process won**: every
`A*.png` in `abcd_stage/render/<M>` was md5-compared against
`abcd_stage/render_ap/<M>` — the a-priori render — and all 18 (6 figures × 3
members) are **byte-identical**, i.e. the delivered A set is the a-priori
one.  Had the rollout pass won, the bytes would differ; the check can fail
(L008).

## I5 — the three changes, verified BY RENDERING AND READING

| change | verified on | result |
|---|---|---|
| **1. `t_0` join** | `06/C3_correlation_timeseries` | curves begin at `(t_0, 1)` and run to the first scored point; the open-star anchor is retained and named `rho(t_0) = 1` |
| | `06/C3_correlation_timeseries_banded` | join present on the full-band panel, on **EVERY** band panel, and on the anomaly panel where the anchor is `rho − rho_anom = 0` |
| | `06/C1_normalised_L2_error_timeseries` | join runs to the axis FLOOR at `x = 0` under the down-triangle `eps(t_0) = 0` (an exact 0 cannot sit on a log ordinate) |
| **2. lines only** | `06/B3_rms_velocity_profiles` (Sanaa's example) | no crosses, no circles — plain lines |
| | `06/B3_rms_velocity_all_stations` | second layout, no markers; colour encodes the STATION there by design (R1) |
| | `05_COMBINED/profile_u_rms_by_station`, `03/profile_u_rms_by_station` | sets 01–05 were already marker-free (H3) and remain so |
| **3. palette** | one figure per set, all read | `01` error spectra, `02` colrms, `03` DNS-vs-fDNS profiles, `04` field panel, `05` profiles, `06` C1/C3/B3 |

The anchor marker, the `rho(k) < 0.2` not-rankable open circles on the error
spectra, and the B5 scatters keep their marks — they are annotations and
point clouds, not arm data series (H3).

## I6 — CVD: RE-MEASURED HERE, NOT INHERITED

`analysis/paper_plots/check_palette_cvd.py` (new) imports the hexes FROM
`arm_palette` (L009 — it cannot certify a palette the figures do not use)
and measures separation with `colorspacious` 1.1.2, Machado/Oliveira/Fernandes
(2009) at severity 100 with CAM02-UCS `deltaE` (L011 — a library, not a
re-implementation).  It reproduces H4's numbers exactly:

```
vision          worst pair (ANY)          deltaE    shares a canvas?
normal          SMAG / LES                  31.7    yes
deuteranopia    SMAG / LES-CNN              14.8    yes
protanopia      SMAG / DNS                  14.0    no  -- never co-drawn
tritanopia      LES-CNN / DNS               11.7    no  -- never co-drawn

restricted to pairs that SHARE A CANVAS (the binding set):
  deuteranopia  SMAG / LES-CNN  14.8  (dJ' 7.1 = lightness, survives greyscale)
  tritanopia    SMAG / LES      16.0
  protanopia    LES / LES-CNN   20.0
```

FINAL HEX VALUES, one mapping across the whole tree:

```
fDNS     #000000  solid     lw 3.0   <- the only heavy line
SMAG     #CC79A7  DASH-DOT  lw 1.7
LES      #D55E00  DASHED    lw 1.7
LES-CNN  #009E73  solid     lw 1.7   <- the only thin solid
DNS      #0072B2  DASHED    lw 2.0   (never on a canvas with the model arms)
```

Every shared-canvas pair carries a cue BESIDES hue — checked mechanically,
not by eye, and printed by the script.

**And then looked at** (`cvd_simulate_image.py`, new): the RENDERED
`FPC/05_COMBINED/profile_u_rms_by_station.png` — four legs on one canvas —
was pushed through the same simulator AS AN IMAGE and read under all three
deficiencies.  All four separate in every one; the closest pairs are
`SMAG`/`LES-CNN` under deuteranopia and `SMAG`/`LES` under tritanopia, and in
both the DASH carries what the hue no longer does.  This is the check that
earned the dash-dot in H4, repeated against the delivered figure.

**No canvas carries all FIVE legs**, and none should: `DNS` appears only
beside `fDNS` (set 03, DNS-side force panels).  The two sub-15 pairs both
involve `DNS` and neither can be seen together; that is a property of the
figures, and it is re-stated here because it is the reason the unrestricted
worst pair is not the binding one.

## I7 — FLAGGED FOR RATIFICATION, NOT SILENTLY CHANGED

**English prose survives in one legend, on `C1` and on `C3`'s full-band
panel**: the two pinned reference-rate rules are labelled

```
pinned 1/sigma_i (reference system) = 0.59 T_shed
pinned 1/sigma_c (model system)     = 0.48 T_shed
```

`pinned`, `reference system` and `model system` are English, which
CONVENTIONS 1b forbids on a canvas.  It is **pre-existing** — verified by
opening the superseded 22:52 delivery, which carries the identical strings —
and it survives because `pp_style._strip_canvas_prose` removes only
FIGURE-level text (suptitle, `fig.text`) and deliberately leaves legends
alone, which is where the permitted math and arm tokens live.

It was NOT changed here, for one reason: Sanaa ruled on these exact two rules
on 2026-08-07 while looking at this legend (she removed the MEASURED 1/e
crossings and kept the PINNED ones), so rewording them now would edit a
figure she has reviewed.  The values themselves are correct and cohere with
CONVENTIONS 7: `1/0.575 = 1.739 t = 0.59 T_shed` and
`1/0.705 = 1.418 t = 0.48 T_shed` at `T_shed = 2.9724` (L003).

The fix, if she wants it, is two strings in `pp_style.py` (~line 852) —
`r'$1/\sigma_i$'` and `r'$1/\sigma_c$'`, the subscripts already carrying
intrinsic-vs-coarse unambiguously — plus a re-render of set 06.

A wider scan (`label=` strings across both engines) found the same class
elsewhere in the battery: `train` / `validation (held-out frames)` on the
A-figures, `band mean` and `amplitude within [0.8, 1.25]` on B11, and
`faint: reference band enstrophy below the …` / `no denominator floor
applied`.  All are legend text, all pre-existing, none touched.  Listed here
so the decision is made once, deliberately, rather than discovered figure by
figure.

## I8 — the new tools

| file | what it is |
|---|---|
| `analysis/paper_plots/check_palette_cvd.py` | palette separation, measured from `arm_palette`'s own hexes; prints the binding worst pair and asserts every shared-canvas pair has a non-hue cue |
| `analysis/paper_plots/cvd_simulate_image.py` | pushes a RENDERED png through the CVD simulator so the picture can be read, not just the inks |
| `analysis/paper_plots/_rebuild_set06.sh` | the set-06 re-render, with the F8 `--only` guard and a docstring recording why set 06 was stale |

Nothing was committed or pushed.  The live mseas DNS jobs (1845293, 1845305)
were not touched.

---

# J — THE 2026-08-09 OOD ROUND: `FPC-telS-A`, THE TELEGRAPH-INFLOW MEMBER

First member of `C:\Users\mouza\Downloads\Final_rollout_constant_results_OOD_cases\`.
**291 PNGs, zero non-PNG, zero zero-byte**, in the same seven folders as the
constant sets:

```
01_SMAG  02_LES  03_fDNS_vs_DNS  04_LES-CNN  05_COMBINED  06_ABCD_battery  fieldplots
   37      36          24            36           36            32            90
```

That is the FPCape / FPSub count exactly (FPC-const has two fewer per arm
set because its colour ladders carry three ranges, not four).  Built by the
SAME two engines as the constant sets — `analysis/final_rollout/make_final_rollout.py`
for 01–05 and `fieldplots`, `make_paper_plots --abcd` + `--apriori-bundle
--only A1..A6` + `merge_apriori_into_set` + `deliver_set06.py` for set 06 —
with `--out` pointing at the OOD root.  **No parallel pipeline was written.**

## J1 — THE ONE THING THAT IS GENUINELY DIFFERENT: U(t) IS NOT A CONSTANT

`FPC-telS-A`'s inlet is a TELEGRAPH.  Over the averaging window
`t in [44.55, 119.7]` it takes exactly two values,

```
U = 1.1282051282  and  U = 2.8717948718      ratio 2.5455
mean 2.4655,  84 switch samples,  ~5 switch EVENTS in the window
```

CONVENTIONS 3 non-dimensionalises with the INSTANTANEOUS `U(t)`.  On a
constant member, dividing a time-averaged DIMENSIONAL accumulator by the one
`U` is the same arithmetic and nothing turns on the distinction.  Here it is
a different quantity: `<omega D/U(t)>` is not `<omega> D/<U>`, and the gap is
up to a factor 2.55 per frame.

**Every accumulator in this deliverable is therefore accumulated a second
time on the per-frame non-dimensional field**, under the same names with a
`_star` suffix:

```
<leg>_s_om_star  += omega_j / U_j        (and om2, u, u2, v, v2, uv)
<leg>_s_Zk_star  += shellsum |F{ (omega_j/U_j) m }|^2
arm_s_Pi_star    += Pi_j / U_j^2         arm_s_TZ_star += T_Z,j / U_j^3
```

Four rules, each deliberate:

* **Divide by `U` ONLY, never by `D`.**  The `D` factors of CONVENTIONS 3
  stay downstream where they already were, so a consumer changes its `U`
  to 1 and nothing else.  Folding `D` in would differ by a power of `D`
  per quantity — the L002 double-conversion trap.
* **Each leg on ITS OWN clock.**  The arm frame at `t_arm` uses `U(t_arm)`,
  the paired product frame at `t_prod` uses `U(t_prod)`.  MEASURED: on
  **2 of the 125 pairs** the pairing offset (<= half a product frame,
  0.2250 t.u.) straddles a telegraph switch and the two `U` differ by
  1.744.  One shared `U` would leave one leg mis-scaled by 2.5455 — a pure
  artifact — while each leg on its own clock is each correct, and what
  remains is the 0.2250 t.u. pairing offset the bundle already records per
  frame.  Recorded as `n_U_leg_split` = 2, `U_leg_split_frames`.
* **`U` from ONE source, cross-checked against two others.**  The member's
  own `U_of_t.npz`, asserted equal (< 1e-12) to the product's `U_snap` at
  the product frames AND to the arm run's own per-dump `U_inf`.  Three
  producers, two asserts that can fail (L008); both hold.
* **The DIMENSIONAL accumulators are still written and unchanged**, so no
  existing consumer and no delivered constant figure moves.

Where U IS constant the two are the same number and that is ASSERTED, not
assumed — `pull_final7_mseas_geom._star_identity_check` and
`combine.py`'s `star_vs_scalar_check` compare the star accumulator against
the dimensional one rescaled by the single `U` and require agreement to
1e-12.  The legacy path is therefore a PROVEN SPECIAL CASE of the general
one, not a second implementation.

**Consumers.**  `fr_core.Case` sets `self.U_den = 1` and keeps
`self.D_num = G['D']` when the bundle carries `*_star`, and hard-FAILS if
`U(t)` varies and it does not.  `pp_abcd` loads the `_star` maps and sets
`meta['U_mean'] = 1.0` exactly, carrying the real inlet speed beside it as
`U_inlet_mean`; it refuses a Case whose arms disagree on the path.
`dns_fdns_staging/combine.py` chooses the path from the MEASURED spread of
`U` over the window (>= 1e-3 -> star) and writes `U = 1.0` into the staged
npz, so `fr_dns` divides by 1 and never twice.  Field PANELS are snapshots
and are stored dimensional on every bundle, so they are scaled by `D/U` at
THAT FRAME's own time (`Case.field_U`, `short_U_arm`/`short_U_truth`) —
never by the window mean.

**Regression evidence.**  Re-running `combine.py` on FPC-const's original
chunks through the rewritten chain reproduces every pre-existing array in
`mean_statistics_source.npz` BIT-IDENTICALLY (only the `checks` JSON string
gains the new bookkeeping fields).  `fr_core.field_U` falls back to the
series mean where a bundle predates the key, which on a constant member IS
the frame value.

## J2 — THE TIME BASE, VERIFIED (and the shedding period, MEASURED)

**`T_shed` is 2.815435513740509, and it is NOT FPC-const's 2.9724019.**

Both of this member's rigs write it into their own `meta.json` with the
same definition string: *the MEAN of `D/(0.21 U(t))` over
`[t_start, product record end]`* (`nr_common.mean_shed_period`, one
definition, both hosts).  Re-derived here from the member's own inlet table
and its own coarse `chi_obs`:

```
recomputed  2.815434274      (ml_closure/shed_period_probe.py, SGE 1847156)
in the rigs 2.815435514      difference -1.24e-6, i.e. 4.4e-7 relative
```

The residual is the window-endpoint discretisation of the 0.000125-spaced
inlet table.  For contrast, the two WRONG ways to form it:

```
D/(0.21 <U>)      = 2.411170     (mean of U, not mean of D/(0.21 U))
D/(0.21 * 2)      = 2.972402     FPC-const's value -- U_nominal, not U(t)
```

**The physical shedding period is a MEASUREMENT and it was made** (F2's
discipline: the defined `T_shed` is a non-dimensionalisation, and on
FPC-const the measured period is 1.58x it).  Estimator: mean removed,
Hanning window, periodogram, argmax over bins 1..N/2, on the fine solver's
own IN-LOOP record `scalars.npz` (60,121 samples, window 44.55–119.70,
span 75.15, `df` = 0.01331).

| signal | `T` argmax | half-power band | peak/mean power | what it is |
|---|---|---|---|---|
| **`F_y`** dimensional lift | **2.890** | 2.68 – 3.42 | **2794** | **the wake shedding** |
| `C_l_inst` | 18.788 | 2.89 – 37.58 | 1907 | the TELEGRAPH, injected by the `1/U(t)^2` normalisation |
| `F_x` dimensional drag | 37.576 | 25.05 – 75.15 | 327 | the TELEGRAPH |
| `C_d_inst` | 9.394 | 1.53 – 75.15 | 12 | broad; not a shedding measurement |
| **`U(t)` inlet itself** | **37.575** | 25.05 – 75.15 | **96129** | the forcing, for comparison |

Read the table as one object.  `F_x`'s peak and `C_l_inst`'s are the
INLET's peak (37.575) and its first subharmonic; the inlet's own spectrum
is on the same window and estimator precisely so that a forcing peak
cannot be reported as a wake peak.  The clean wake signal is the
DIMENSIONAL `F_y`, whose peak is sharp (peak/mean 2794, half-power band
0.74 wide) at

```
T_measured / T_shed_defined = 2.890 / 2.8154 = 1.027
```

so on THIS member the drawn axis is within 3% of the real shedding period,
where on FPC-const the same comparison is 1.58.  That reconciles the one
number that looked wrong: `extract_forces_probes` reported
`dns_shed_period_over_T_shed_formula` = 6.633 (i.e. 18.68 t.u.) from the
FIELD-cadence `C_L`, which is 6.26 samples per `T_shed` — that is the
telegraph at 18.79, aliased, not shedding, and the two agree.  **No
shedding number is printed on any canvas.**

The a-priori bundle's window is a special case worth stating: `t in
[102.15, 119.70]` sits ENTIRELY in the high telegraph state (`U` constant
2.8718 from t = 82.35 onward, measured by the staging), so A1–A6's scalar-U
non-dimensionalisation is exact there and no star path is needed.  Its
`T_shed`, however, would have come out as `D/(0.21 x 2.8718)` = 2.0701;
`pp_apbundle._T_shed` now takes the RULED value from `fr_core.GEOM` when
the member is registered, so the whole folder carries ONE time base.

## J3 — GEOMETRY, POPULATIONS, AND THE COLOUR LIMITS (MEASURED, NOT INHERITED)

Same body as FPC-const — it is the same geometry file — and derived, as
always, from the member's own coarse `chi_obs` by the rig's formula and
asserted at configure time:

```
D = 1.24840877940353    x_c = y_c = 12.550136990903122    body 127 px
m_rig   58,433 px       m_train   34,136 px  (subset asserted)
```

`m_train` is `dataset_piff.RunData.valid` taken from the PRODUCTION loader
(`ClosureForcing` on `runs_piff/nr_fpc_v4/best.pt` — the checkpoint whose
conf lists this member), never re-derived.  Its column range is
`x/D in [-1.481, 9.528]`; the 24,297 px difference from `m_rig` is 23,912
px upstream of `x/D = -1.5`, the same structure as FPC-const.
No wrap strip: the topmost fully-blank sponge band reaches row 255, so
there are no valid rows above it (`fr_core._wrap_strip` -> `strip: null`),
exactly as on FPC-const.

**The vorticity limits are MEASURED for this member.**  CONVENTIONS 3a
forbids assuming FPC-const's transfer, and here it demonstrably does not:
`omega* = omega D/U(t)`, and the ruled 3 `T_shed` frame (t = 52.9963) falls
in a LOW telegraph state, `U = 1.1282`, so the same vorticity reads 2.5455x
larger there than it would at `U = 2`.  Measured on the member's own stored
fDNS over `m_rig`, the fraction of the population with `|omega*|` above:

```
limit        1.5      2.0      3.0      5.0      8.0
3 T_shed   1.438%   1.256%   1.032%   0.758%   0.513%      p99 = 3.150
26 T_shed  1.157%   1.034%   0.828%   0.582%   0.339%      p99 = 2.159
```

3a's ~1% criterion therefore picks **3.0 at the short horizon and 2.0 at
the long one**, against FPC-const's 1.5 / 3.0.  Both ladders ship as
`1.5 / 2 / 3 / 5` so the ~1% member of each is present and the
cross-geometry anchor (3.0) is drawn at both horizons; the range is in the
FILENAME and Sanaa picks from it, as on the constant members.  The
`fieldplots/` tree additionally ships `free` and the fixed
`1.5/2/3/5/7/10/20/30` ladder per leaf, unchanged.

## J4 — THE THREE ARMS

`t_start = 44.550000000000004` (this member's own developed-flow floor),
26 shedding periods, `t_end = 117.751375`, `dt = 1.25e-4`, 585,611 steps,
product `DNS_LES_s8_specg_jac32_dl15.npz`, sha256 `5438fae12ed9…`.

| token | host | run directory | n_stats | window | note |
|---|---|---|---|---|---|
| `SMAG` | mseas | `<DNS root>/FPC-telS-A/NR_ref_smag_cs0.15_houli_26p` | 125 | 44.550 – 117.675 | field dumps, gate PASS |
| `LES` | mseas | `<DNS root>/FPC-telS-A/NR_ref_none_houli_26p` | 125 | 44.550 – 117.675 | field dumps, gate PASS |
| `LES-CNN` | ORCD | `<ORCD data>/FPC-telS-A/NR_SGSBRINK_26P` | 125 | 45.175 – 117.751 | Slurm 19894193, `sgs_brink` + live fine twin, 585611/585611 steps |

`LES-CNN` is the `sgs_brink` arm — exact sub-grid term + exact Brinkman
commutator, recomputed each step from the live fine twin; **it contains no
network**.  Sanaa's naming ruling of 2026-08-07, used knowingly.

Reduction: `ml_closure/pull_final7_mseas_geom.py` (SGE **1847147**) for the
two dump arms, `ml_closure/pull_fdns_final7.py` (Slurm **19987036**) for the
lockstep arm.  Both are the SAME files the constant members use, extended
in place with a member-registry entry and the star accumulators (L009) —
not forked.  Bundles are `telS_01_smagorinsky_houli`,
`telS_05_coarse_houli`, `telS_07_subgrid_plus_brinkman` in
`Rollout_final_version_vs_fDNS\_pull\`, and every transfer was
sha256-verified end to end against the cluster copy.

Pairing: max |offset| **0.2250** t.u. = 0.0799 `T_shed` = exactly half the
product frame spacing (0.45), on all three arms.  The lockstep arm has
**7 duplicate pairs** (125 arm frames onto 118 unique product frames), the
same weight distortion the constant members carry and record.

As on the constant members the mseas arms and the ORCD arm do NOT share a
frame set (44.550–117.675 against 45.175–117.751), so sets 01–05 draw every
distinct truth average in the one `fDNS` ink and set 06 draws the reference
arm's with the deviation quoted.

## J5 — THE TRUTH LEG IS THE STORED PRODUCT: PROVEN (SGE 1847153)

`ml_closure/audit_truth_leg.py` re-accumulated `truth_s_om`, `truth_s_om2`
and `truth_s_Zk` DIRECTLY FROM THE PRODUCT over exactly the frames each
bundle names, and compared against the bundle's own values — the total, the
sum of squares, and **24 fixed pixels from a seeded RNG**.  A mean can agree
between two realisations of the same statistics; 24 pixels cannot.  The two
sides are genuinely different producers (the bundles were written on two
other hosts by two other scripts from the arms' own stored fields; this
recomputation reads only the shipped product), so the check CAN fail.

```
SMAG     dumps      n=125   the truth leg IS the stored product over these frames
LES      dumps      n=125   the truth leg IS the stored product over these frames
LES-CNN  lockstep   n=125   the truth leg IS the stored product over these frames
```

Arm IC against the product frame at `t_start`, on `m_rig`:
`corr = 1.000000000000`, relative L2 **1.682e-17**, for both mseas arms.
The first metric row is one product frame later (`t + 0.450`), which is why
`rho` is not 1 at the first SCORED point — the metric cadence IS the product
frame cadence.  The lockstep arm stores its first snapshot 0.222 `T_shed`
after `t_start` and its IC file lives on ORCD only, so its identity holds by
the same construction but was NOT separately measured, exactly as on the
constant members.

The bundles carry two twin-named keys (`short_twin`, `long_twin`) and
nothing in `analysis/` reads them.

## J6 — THE NUMBERS

**Population is `m_rig` (58,433 px) throughout this section — ARM STATE vs
TRUTH STATE, CONVENTIONS 2 row 2.**  Every `eps` travels with its amplitude
ratio `a`, and `rho` is recovered from `eps^2 = 1 + a^2 - 2 a rho`; the
identity residual is <= 1.6e-15 on every cell and every tracking row, which
is the free consistency check, not an independent claim.

**Instantaneous fields, `omega*` on `m_rig`:**

| horizon | arm | `rho` | `a` | `eps` | rankable? |
|---|---|---|---|---|---|
| 3 `T_shed` (t = 52.9963) | `SMAG` | **-0.133** | 0.831 | 1.383 | **NO** — `rho < 0.2` |
| | `LES` | **-0.009** | 1.218 | 1.583 | **NO** |
| | `LES-CNN` | **0.923** | 1.003 | 0.394 | yes |
| 26 `T_shed` (t = 117.675 / 117.751) | `SMAG` | 0.017 | 0.710 | 1.217 | **NO** |
| | `LES` | 0.063 | 0.898 | 1.301 | **NO** |
| | `LES-CNN` | 0.018 | 0.887 | 1.325 | **NO** |

**Tracking series, medians over the whole window** (SMAG/LES from their own
`progress.csv`, which scores every row against the stored product frame;
LES-CNN from the bundle's `rows_json` `fdns_rig_*` columns — its own
`progress.csv` is TWIN-scored and is not read):

| arm | n rows | median `rho` | median `a` | median `eps` | `rho` at 3 `T_shed` |
|---|---|---|---|---|---|
| `SMAG` | 162 | -0.003 | 0.838 | 1.308 | -0.131 |
| `LES` | 162 | 0.023 | 1.087 | 1.433 | -0.012 |
| `LES-CNN` | 125 | 0.204 | 1.003 | 1.286 | 0.923 |

The two tables are independent code paths and they agree at 3 `T_shed` to
0.003 (SMAG), 0.003 (LES) and exactly (LES-CNN) — the small differences are
the arm dump time (52.9963) against the nearest product row.

**What this does and does not say.**  Both reference arms are DECORRELATED
by 3 `T_shed` (`rho` at or below zero), and at `rho < ~0.2` the error norm
is not a ranking: at `rho = 0` the minimum `eps` is 1 and is attained by
predicting nothing, so `eps` there measures how much energy an arm removed.
`SMAG`'s `a = 0.83` against `LES`'s `a = 1.22` at 3 `T_shed` is the damped
-vs-over-energetic split, not a skill ordering.  `LES-CNN` is the only arm
that is rankable at the short horizon, and by 26 `T_shed` it too has
decorrelated — which is what an exact-sub-grid arm riding a chaotic wake
over 26 periods must do, and is the same behaviour the constant members
show.  **No arm is ranked at the long horizon.**

**Time-averaged column statistics** (accumulated moment maps, 125 frames —
never a single snapshot; `05_COMBINED/colrms_omega.png`).  In the wake
(`x/D > 0`) the arm/fDNS column-r.m.s. ratio is ~1.0–1.25 for `LES-CNN`,
0.5–0.9 for `SMAG` (damped) and 0.6–1.6 for `LES`.  Upstream the ratio is
NOT quotable (CONVENTIONS 12: truth is 2e-4 there) and the ABSOLUTE excess
is reported instead — `LES-CNN` carries `~1e-2` where truth is `~2e-4`,
`SMAG` and `LES` `~5e-4` to `1e-3`.  On this member the exact-closure arm is
the WORST upstream, the reverse of the wake ordering; the ratio panel
applies the ruled denominator floor and simply does not begin until
`x/D ~ -0.5`.

## J7 — SET 03, `fDNS` vs `DNS`

Staged on the fine 2048^2 record over frames **[98, 266)**, `t` 44.55 –
119.70, **168 frames**, on FPC's own station set `x/D = -5, 1.06, 1.54,
2.02, 3, 5, 8` (this member IS FPC's geometry, so the set transfers and the
staging's own extent assert passes: valid `x/D in [-9.149, 9.646]`).

| leg | SGE job | frames | rc |
|---|---|---|---|
| fine, chunk a | **1847137** | 98 – 182 | 0 |
| fine, chunk b | **1847138** | 182 – 266 | 0 |
| coarse | **1847139** | 98 – 266 | 0 |

* **Frame registration MEASURED, not assumed.**  `DNS.npy` carries 267
  frames against the product's 266.  Box-averaging the fine `omega` of
  frame `i0` onto the coarse mesh and correlating against the stored
  `omega_bar` at offsets -1 / 0 / +1: **0.377 / 0.850 / 0.221** raw and
  0.164 / **0.420** / 0.243 Laplacian-weighted — offset **0** on both
  weightings.  The extra frame is TRAILING, as on every other member.
* **Finiteness gated per frame** (L018 / PATHS.md defect D2).  `accum_fine`
  now aborts naming the frame index rather than accumulating a NaN;
  independently, `extract_forces_dns` walked all 266 frames and reports
  `truncated_by_nonfinite: false`.  **This member's raw record is clean end
  to end.**
* **Velocity convention measured per chunk:** fine `u` domain mean
  -7.33e-18 (ROTATIONAL); channel 2 against the spectral inversion of
  channel 0, max residual 1.78e-15.
* **Both legs land on one free stream.**  On the star path the conversion
  is the same formula with `U -> 1`, and the printed check gives
  `fine_u_mean_after` = **1.0** against `coarse_u_mean` =
  **0.9999999999956** — 12 digits.  Per station, `<u>/U` in the free-stream
  band agrees between `DNS` and `fDNS` to 0.02–0.08%.
* Six quantities x two layouts x two populations = 24 PNGs, as on the
  constant members.

## J8 — SET 06, AND THE THREE EXTRACTIONS

Battery built exactly as `_rebuild_set06.sh` does it, with `--only
A1..A6` on the a-priori pass (the F8 guard: without it the merge overwrites
the rollout B2/B6/B7/B9/C1/D2 with two-arm versions).  `rc = 1` on the
`--abcd` and merge steps is the H6 banned-vocabulary gate firing on the
SIDECARS (`_manifest.csv`, `README_POPULATIONS.md` contain "arm"/"exact"),
not on any canvas; those files stay in `abcd_stage/` and never enter the
PNG-only folder.  `deliver_set06.py` reports **32 png, zero non-PNG, B8 is
the truth-side figure**.

**I4's provenance check repeated:** all six `A*.png` in
`abcd_stage/render/FPC-telS-A` are md5-IDENTICAL to `render_ap/FPC-telS-A`,
i.e. the delivered A set is the A-PRIORI one and not the rollout-sourced
one the integrity gate withholds.

**A1–A6** come from `apriori_FPC-telS-A.npz`, built on ORCD (Slurm
**19986510**) by `nr_apriori_bundle.py` from
`runs_piff/nr_fpc_v4/best.pt` over the member's **40 held-out val frames**
(`t` 102.15 – 119.70), `rho_all = 0.9733`.  **Read that provenance
carefully: `FPC-telS-A` is one of `nr_fpc_v4`'s own conf runs
(`FPC-{const,sine,ramp,ou,telS-A}`), so these frames are held out IN TIME,
not a held-out MEMBER.**  A1–A6 are therefore not an out-of-distribution
statement about the network and must not be read as one.  (The `LES-CNN`
arm of sets 01–05 contains no network at all, so nothing else in this
folder depends on the point.)

**C2 / C4 / B8** from three cluster extractions, all `rc = 0`:

| job | SGE | output |
|---|---|---|
| `extract_forces_probes` | **1847150** | `forces_probes_FPC-telS-A.{npz,json}` |
| `extract_forces_dns` + `extract_pi_cospectra` | **1847149** | `forces_dns_…`, `pi_cospectra_…` |
| `make_probe_arm` (new payload) | **1847151** | `probe_arm_FPC-telS-A.npz` |

All three payloads gained a `--t-shed` argument in this round and were
given the RULED 2.815435513740509.  Their default is `D/(0.21 U(t_0))`,
which on a modulated member is NOT the ruled value — it would have put a
second time base (2.0701, from `U(0) = 2` … 2.9724) into the same folder.

* **C4 `DNS` leg** — body integral of the UNFILTERED fine 2048^2 field
  against the FINE `chi` from `DNS_FR.npz`, `eta = 1.25 x 1.25e-4 =
  1.5625e-4` read from the member's own config and ASSERTED equal to the
  `eta` the fine run recorded.  Validated against the fine solver's own
  in-loop recorder — a different producer, from the live state:
  **corr(F_x) = corr(F_y) = 1.0000**, registration offset **0**,
  `<C_D>` 1.8620 (field) against 1.8725 (in-loop).  `term2/term1` = 8.1e-5,
  kept in the series anyway.  `<C_D>` = 1.862, `[<C_D'^2>]^{1/2}` = 0.868,
  `<C_L>` = 0.033, `[<C_L'^2>]^{1/2}` = 1.622.
* **C4 `fDNS` leg** — the coarse-chi body integral, drawn on its own axes
  under `2F_x/(rho U^2 D)` and NEVER called `C_D`.  It overstates the fine
  force by **217.3x** here (127.1x on FPC-const), which is the
  filter-commutator effect the campaign has already measured and
  reconciled; no ARM force is drawn and none can be.
* **C2** — three probes x (`u/U`, `v/U`), four legs, six `T_shed`.
  Cadences: `LES-CNN` 225 samples per `T_shed`, `fDNS` **6.26**, `SMAG` and
  `LES` **4.50**.  Only `LES-CNN` clears the `>= 8` line-drawing floor, so
  on this member the OTHER THREE LEGS — including `fDNS` — are drawn as the
  MARKERS they are.  See J9.
* **B8** — truth-side realised budget from the product's own `pi_ff` on
  `m_train` (34,136 px), valid-zeroed before the transform, same window on
  both legs.  Parseval against the valid-zeroed spatial mean: **0.0** for
  both `T_Z` and `T_E`.  `T_Z(k)` is positive at low `k` and negative above
  `k ~ 35` — a large-scale source and a grid-scale drain, the shape an SGS
  closure must have.  `[<Pi*^2>]^{1/2}` = 0.697 over the window.

## J9 — FLAGGED, NOT SILENTLY CHANGED

1. **`C2` draws three legs as markers, and one of them is `fDNS`.**  The
   H3 ruling ("no crosses or circles on an arm curve") is implemented with
   the `LINE_MIN_SAMPLES_PER_TS = 8` exception: a leg whose stored cadence
   does not resolve the shedding is drawn as the samples it has rather than
   as a line that would assert a resolution the record lacks.  On
   FPC-const that fired for two legs; here it fires for THREE, `fDNS`
   among them (6.26 samples per `T_shed` against the floor of 8).  H3
   already flagged this exception for ratification; it is more visible on
   this member and the ruling is still Sanaa's to make.  Nothing else in
   the folder carries a marker except the `rho(t_0)` anchor and the
   `rho(k) < 0.2` not-rankable circles, both annotations.
2. **The I7 English survives** in the same two legend strings on `C1` /
   `C3` (`pinned 1/sigma_i (reference system)` …) and on the A-figures
   (`train`, `validation (held-out frames)`), unchanged, for the same
   reason: Sanaa ruled on those exact legends on 2026-08-07.
3. **`B10` still stands as a gap** (single coarse resolution), and the ARM
   side of `B8` is still absent and not substituted.
4. **A1–A6 are held out in TIME, not by member** — see J8.  Recorded here
   so nobody reads them as an OOD generalisation result.
5. **The `fieldplots/` `free` panels** are exempt from 3a's ban on free
   scaling for the same reason as on the constant members (Sanaa asked to
   see them beside the fixed ones while choosing) and their measured
   maxima are in the build record.

## J10 — WHAT WAS TOUCHED

Generalised IN PLACE, never forked (L009): `ml_closure/pull_final7_mseas_geom.py`,
`ml_closure/pull_fdns_final7.py`, `ml_closure/pull_fdns_masks.py`,
`ml_closure/extract_forces_{probes,dns}.py`, `ml_closure/extract_pi_cospectra.py`
(+ their two job scripts), `analysis/paper_plots/dns_fdns_staging/{accum_fine,accum_coarse,combine}.py`,
`analysis/final_rollout/{fr_core,fr_sets,fr_dns,make_final_rollout}.py`,
`analysis/paper_plots/{pp_abcd,pp_apbundle,pp_c2c4,deliver_set06}.py`.
New: `ml_closure/{pull_geom_job.sh,make_probe_arm.py,shed_period_probe.py}`,
`analysis/final_rollout/{add_member_chi.py,make_audit_expect.py}`.
Nothing was committed or pushed.

# K — THE 2026-08-10 ROUND: THE `1.5` RULING AND THE FEATURE UNDER THE CYLINDER

## K1 — `FPC-telS-A` IS PINNED TO |omega*| <= 1.5 AT BOTH HORIZONS

Sanaa's ruling, and it OVERRIDES the ~1% pick J3 measured (3.0 short,
2.0 long). It is a TIGHTER scale, so it saturates more and shows MORE, not
less: on the member's own stored fDNS over `m_rig` the saturating fraction
is **1.438%** at 3 T_s and **1.157%** at 26 T_s, both within half a point
of 3a's criterion. The arms saturate 1.15% (LES-CNN, 26 T_s) to 3.26%
(SMAG, 3 T_s). 1.5 is also FPC-const's ruled short-horizon limit, so the
telegraph member's panels are now directly comparable with the constant
member's.

`GEOM['FPC-telS-A']` now carries `vlim_short = vlim_long = (1.5,)`, so
every panel of sets 01/02/04/05 is drawn at that one limit and the
favourites' `VLIM` entry is `('1.5', '1.5')`. The 1.5/2/3/5 ladder is NOT
deleted — it still ships in `fieldplots/`, which exists to be chosen from.
**The other three members keep their own measured ranges** (FPC 3/1.5,
cape 12/14, sub 12/13); 1.5 is not propagated to them.

## K2 — THE FEATURE UNDER THE CYLINDER: LOCATED, MEASURED, NOT MASKED

Sanaa reported "a light reflection UNDER the cylinder, in the LES-CNN
panel", distinct from the upstream COLUMN band of the 2026-08-10 reflection
mask. It was located before anything was masked.

**Where.** Two patches in the drawn 26 T_s frame:

| patch | rows | cols | (x-x_c)/D | (y-y_c)/D | physical (x, y) | px |
|---|---|---|---|---|---|---|
| A | 83-92 | 127-130 | -0.07..+0.17 | -3.53..-2.82 | 12.55, 8.55 | 40 |
| B | 89-96 | 138-141 | +0.80..+1.04 | -3.05..-2.50 | 13.67, 9.06 | 32 |

i.e. directly beneath the cylinder and just downstream-and-below, ~3 D
under the body centre. Patch A straddles the body's own grid column
(the body spans cols 122-134).

**How big.** Peak `|omega*|` in the drawn frame, A / B:

```
LES-CNN 0.121 / 0.106      LES  0.029 / 0.034
SMAG    0.027 / 0.024      fDNS 0.006 / 0.002
```

0.121 is **5.0%** of that frame's wake-core r.m.s. (2.403 over rows
110-146, cols 140-240) and **0.65%** of its max `|omega*|` (18.74).

**Whose property is it.** A single frame is a PHASE, so the ranking is
taken from the 125-frame accumulated `*_star` maps, where it reverses:

```
time-r.m.s. |omega*|, arm / fDNS      patch A          patch B
LES-CNN                            0.0194 / 0.0024  0.0191 / 0.0018
LES                                0.0180 / 0.0024  0.0407 / 0.0018
SMAG                               0.0084 / 0.0024  0.0139 / 0.0018
```

So it is present in **all three coarse arms** at the same order and is
**absent from the stored fDNS** (8-23x smaller). It is a property of the
coarse solution — not of the lockstep arm, and not of the data. It READS
as LES-CNN-only because that panel is otherwise clean: pixels with
`|omega*| > 0.05` below `(y-y_c)/D = -1.5` at 26 T_s number **130** for
LES-CNN against **1,402** for LES and **585** for SMAG.

**What it is not.** The LES/SMAG haze filling the same region IS grid-scale
ringing — adjacent-cell sign-flip fraction 0.68-0.69 down the columns, a
checkerboard. The patches are NOT: sign-flip fraction **0.00 in both
directions**, mean sign +1 (A) and -1 (B) — two smooth single-signed lobes
of opposite sign, a weak vorticity DIPOLE. It is intermittent, not
stationary: patch r.m.s. 0.073 in the drawn frame against 0.019
accumulated. It is also NOT a boundary artifact: this member's
`chi_sponge` is the two-sided one (cols 0-10 and 251-255) plus the top
band (rows 244-255), it is <= 2e-5 along the bottom rows, and the patches
sit 7 D from the bottom edge. **The cape's taper-to-zero mechanism does
not apply here.** What generates the dipole is not established; the body's
grid column runs through patch A and a faint smooth thread on that column
(~0.003 in the arm, 0.001-0.004 in **fDNS itself**) runs the full domain
height, so an origin at the Brinkman body is plausible and is not claimed.

**Nothing was zeroed.** Both patches lie **entirely inside `m_rig` and
entirely inside `m_train`** (40 + 32 px). The upstream band was safe to
blank precisely because it holds 0 `m_train` px; blanking here would hide a
measured defect of the arm on the very population CONVENTIONS 2 scores the
model on, and would blank in one panel a feature that stays drawn, larger,
in LES and SMAG. `fr_core.SUBBODY_DISPLAY_MASK` exists and is `False`; the
patches, the measurements and the reason are in every build record under
`subbody_feature`.

## K3 — WHAT ELSE THE TIGHTER SCALE SHOWED

1. The LES and SMAG grid-scale Brinkman ringing now fills the near field on
   both horizons. It was always there; 1.5 makes it plain. Not masked.
2. `fDNS` itself carries a faint smooth thread on the body's grid column at
   `|omega*|` 0.001-0.004, constant with distance over the whole domain
   height. Below the visible threshold even at 1.5. Not masked.

## K4 — THE OTHER THREE MEMBERS, REDELIVERED

Same display law, verified rather than assumed:

* **body** `chi_obs > 1/2` zeroed on EVERY panel including `fDNS` — 127 px
  (FPC, telS-A), 571 (cape), 1,252 (sub);
* **sponge** `chi_sponge > 10^-2` zeroed — 6,976 px (FPC, telS-A), 16,938
  (cape, sub);
* **the detached strip** above the interior damping band — cape and sub
  have the band at rows 211-250 and the undamped rows 251-255 above it:
  **1,125 px, inside `m_rig`, 0 px inside `m_train`**, zeroed on display.
  FPC and telS-A have no strip (their band runs 244-255, to the edge).

Both `body` and `sponge` are **0 px inside `m_rig` by construction**
(`m_rig == (~body) & (~sponge)`, asserted at configure), so zeroing them
cannot move any metric. Confirmed empirically: the FPC-const build record
before and after the rebuild agrees on **1,681 of 1,681 numeric fields**,
and FPC-telS-A on 1,555 of 1,555 (only `png_count` changed, 279 -> 255,
from dropping the surplus colour ranges).

Profile windows now come from `fr_core.profile_window` on both figure
engines — cape `(-0.53, +4.00)`, sub `(-3.21, +3.17)`, FPC and telS-A
`(-4, +4)`. The delivered `posteriori/mean_stats` rows were stale copies
from 2026-08-08 that still carried the symmetric axis; the cape's is the
one that showed it, a whole empty half-panel below `y/D = -0.53`.

---

# L — THE 2026-08-10 CAPE WALL-BAND TREATMENT CHANGE (crop, not zero)

## L1 — what changed and why

Sanaa: with the wall band punched to zero the cape field plots "look weird
as if they were detached".  The zero slab between the cape's foot and the
frame's bottom edge, and the zeroed periodic-image ribbon at the top, were
cosmetic containment that made the panel look broken.

The treatment is now a **display-only y-window crop**: on a wall-mounted
member every field panel draws rows `[2, 250]` only — bottom cut above the
wall band (rows 0–1), top cut below the detached periodic-image strip
(rows 251–255).  The periodic seam is cut at the frame edge instead of
being punched inside the canvas, so the cape meets the panel floor and no
hole exists anywhere.  Implemented as `fr_core.DRAW_ROWS`, consumed by
`fr_core.field_panel`; the rule is derived from the member's own chi maps
(`_wall_rows` + `_strip_rows`), so `FPCape-const_short` (mseas 1851165,
same sgs_brink arm, still integrating) inherits it with no edit.

- Applied to fDNS, LES, SMAG and LES-CNN IDENTICALLY — no leg is
  advantaged by a display choice.
- DISPLAY ONLY.  No computed quantity, no population, no metric changed:
  every cape rho / eps / amplitude is still scored on `m_rig`, which still
  CONTAINS rows 0–1 and 251–255 (3.17% of m_rig).  The delivered numbers
  therefore still contain the sgs_brink defect; the sensitivity is in the
  `wall_band_display_mask` record (11 T_shed, shells 1–32: eps 1.447 →
  1.362, amp 1.222 → 1.114 with both bands removed; 3 T_shed immaterial).
- The saturating fraction stays measured on the RAW field over `m_rig`.
- The known arm offset stays recorded: accumulated mean omega* at row 0,
  cols 70–235: LES-CNN +4.48 vs fDNS +0.58 (LES −0.07, SMAG −0.09).

## L2 — what was rebuilt

`FPCape-const` sets 01 / 02 / 04 / 05 / fieldplots (partial build; 03 and
06_ABCD_battery untouched on disk), `favorite_plots` re-copied (12 + 2
field rows, nothing missing).  279 PNGs in the rebuilt sets; record in
`analysis/final_rollout/rec_FPCape-const.json`.  FPC / FPSub / telS-A are
NOT wall-mounted (`chi_obs[0,:] > 1/2` nowhere), `DRAW_ROWS` stays `None`
there, and they were not rebuilt — their panels are byte-identical to the
K-round delivery.

The mechanism attribution and the full quantitative account of the wall
sheet are in `docs/REPORT_SECTION_cape_wall_sheet_2026-08-10.md`.

# M-round — FPCape-const_short (OOD fat/short cape), 2026-08-11

First delivery of the OOD cape member, the day its LES-CNN (sgs_brink)
arm landed (mseas SGE 1851165, capeLESCNN; qacct exit 0 / failed 0).

## M0 — completion verification (L025/L018)

- `NR_SGSBRINK_33P/meta.json`: `complete = true`, steps_done 1,672,621,
  t_reached 219.427625 = t_start 10.35 + 33 x T_shed 6.3356849 exactly.
- On-cluster poller `/tmp/watch2.log`: `nonfinite=0` on every pass
  through the final one; the extract job re-checked `nonfinite_arrays`
  = [] on all four Cd/Cl legs.
- The L025 gate (`arm_inventory.require_complete`) ran inside both pulls.

## M1 — pulls (mseas jobs 1852401 / 1852403)

capeS_01 / capeS_05 reference bundles (`pull_final7_mseas_geom`, n=342,
D_chi 2.6610, short 3.000 T, long 32.948 T), capeS_07 lockstep bundle
(`pull_fdns_final7` with the QG_NR_DATA override, n=342 paired frames,
max pairing offset 0.225 t.u. = 0.0355 T, 7 duplicate pairs recorded),
4-leg Cd/Cl stage (`nr_force_extract`), forces/probes stage
(`extract_forces_probes` + `make_probe_arm`).  `add_member_chi` verified
the chi maps reproduce the bundle's stored valid mask (48,021 px) and
left the 8 pre-existing keys byte-identical.

## M2 — the m_train absence (ORCD outage), and how it is handled

`m_train` for this member is `dataset_piff.RunData.valid` under the
`nr_cape_v4` checkpoint, which exists ONLY on ORCD; the mseas->ORCD
control socket was down all evening (the relay cron mailed "socket
DOWN"), and direct ORCD connections are forbidden (fail2ban, L023).
`pull_fdns_masks` therefore took its documented ABSENT branch: the mask
file carries `m_rig` only plus `m_train_why_absent`.  Consumers now
honour that case instead of crashing (fr_core.configure, pp_abcd._masks:
M_TRAIN = None); every m_train-population figure is WITHHELD with the
gap recorded, never drawn on a substitute population:
- `transfer_TZ_*` (fr_sets), B8 truth-side budget/co-spectra
  (`extract_pi_cospectra` not run -- its ruled population is m_train),
  A5 a-priori scatter (needs the ORCD a-priori bundle anyway).
TO RE-RUN once ORCD returns: `pull_fdns_masks.py FPCape-const_short` on
ORCD (or with the ckpt relayed), re-pull the mask file, then rebuild the
withheld figures; nothing else moves.

## M3 — what shipped

- `Final_rollout_constant_results_OOD_cases/FPCape-const_short/`:
  sets 01/02/04/05 + fieldplots (223 PNG) + `06_ABCD_battery` (25 PNG:
  21 battery renders, same 21/32 coverage as the delivered IND cape,
  plus C2/C4 from pp_c2c4) + `favorite_plots` (11 of 12 slots; only
  `priori/A_priori_Pipred_vsPi.png` absent, ORCD-blocked).  Gap: 03
  (no fine column staging exists for this member).
- Geometry all chi-derived at configure: xc 5.0190, yc 0.9329,
  D 2.6610; wall band rows 0-1, drawn window rows [2,250] (CONVENTIONS
  15 y-crop, all legs alike), strip rows 251-255; CONVENTIONS 3a ~1%
  vlim pick MEASURED on the member's own stored fDNS = 10 at both
  horizons (sets also carry 1.5/2/3/14 (short) and 3/12/18/30 (long)).
- `Final_rollout_constant_results_OOD_cases/CdCl_traces/`: F1-F4 both
  views, all six members, LES-CNN leg = TOTAL applied body force (L027).
  FPCape-const_short common window [16.748, 219.412] (31.99 T_shed):
  Cd_mean/DNS = LES 1.623 +- 0.023, SMAG 1.590 +- 0.023, LES-CNN
  1.016 +- 0.019 (1-T_shed block jackknife); Cl_mean DNS 1.153 /
  LES-CNN 1.276 / LES 3.351 / SMAG 3.253.  The settled view coincides
  with the full-view stats window on this member (restart wash-out is
  inside the 1-T_shed allowance).  V2 shedding-ratio check reads
  f_Cd/f_Cl = 1 (FAIL) exactly as on the IND cape -- a property of the
  wall-mounted geometry, not of this run.
- `ieee_oceans26/FpCape/OOD_case_Re3900_shorter_and_fatter_cape/`:
  Sanaa's reference layout mirrored (12 PNG; `priori/` absent pending
  ORCD).

## M4 — completion: the M2 re-run, same day (ORCD relay restored)

The relay came back the same evening; the M2 re-run list was executed
verbatim on ORCD (Slurm 20247095, `mit_normal` CPU, the `apb.sbatch`
pattern) and the withheld figures rebuilt through the same delivery code
paths.  Every cross-host hop was md5-verified end to end.

- **Masks**: `pull_fdns_masks.py FPCape-const_short` on ORCD against
  `runs_piff/nr_cape_v4/best.pt` (the member's data was already staged at
  `~/qg-data/.../FPCape-const_short` by `relay_capeshort_to_orcd.sh`, plus
  manifest and SDF).  `m_train` = 40,833 of `m_rig` 48,021 px
  (difference 7,188, upstream_diff 0, train x/D in [-0.853, 6.563]);
  D/xc/yc byte-consistent with the M1 values.  The `_pull` mask file was
  replaced; the delivery-day `m_rig`-only copy is kept beside it as
  `.bak_mrigonly`.
- **A-priori bundle**: `nr_apriori_bundle.py` gained the documented
  `--run-dir` OOD case — the FAMILY checkpoint evaluated on a member
  outside its conf runs, the same construction `pull_fdns_masks` /
  the deployed `ClosureForcing` arm already use, recorded in the bundle
  as `ood_run_dir_override` (CONVENTIONS 2 row 1).  40 held-out val
  frames, t = [102.15, 119.70] — the conf's global val window on this
  member's record, the window `relay_capeshort_to_orcd.sh` verified
  coverage for, and the same window as the IND cape bundle.  rho_all
  0.9342, corr_median 0.9254, amplitude_ratio_median 0.913, rel_median
  0.379 with the identity closing to 1e-4 (L003).  Staged local at
  `training_new_results/apriori_bundles/` (the `_rebuild_set06.sh`
  AP_DIR).
- **B8 stage**: `extract_pi_cospectra.py` on ORCD (data, new masks and
  code co-located), all 489 stored frames, ruled population m_train
  40,833 px, `--t-shed 6.3356849003810565` (the run's own meta value,
  L009), Parseval T_Z 4.4e-16 / T_E 9.5e-16.
- **Figures rebuilt** (engines, never by hand): A1/A2/A3/A5/A6 rendered
  from the bundle (`--only` F8 guard) and merged; `deliver_set06` →
  `06_ABCD_battery` now **32 PNG, IND-cape parity**, B8 truth-side
  order-assert passed.  `make_final_rollout --only 01_SMAG 04_LES-CNN`:
  `01_SMAG/transfer_TZ_3Tshed.png` DRAWN (m_train population, net
  -0.370); the 04_LES-CNN transfer stays WITHHELD by the CONVENTIONS 9
  rms gate — `pi_rms_ratio` 355.9 against the gate of 100, the same
  verdict as the IND cape (393.4): the sgs_brink recorder stores the
  scheme residual under the model's name, a property of the arm, not of
  the population and not of this member.  `favorite_plots` **12/12**
  (`priori/A_priori_Pipred_vsPi.png` present); delivered tree 263 PNG,
  PNG-only check passed.
- **ieee mirror**: `priori/` added (13 PNG; the FpC OOD reference layout
  carries one); the 12 pre-existing mirror files are byte-identical to
  the rebuilt favourites.
- `rec_FPCape-const_short.json` carries the merged record
  (`m_round_completion` stamp; sets 01/04, populations, geometry,
  favourites replaced from the completion build).
- Remaining gap, deliberate: set 03 (no fine 2048² column staging exists
  for this member — permanent, recorded, not chased).

# N-round — FPSub-sail_6000 (OOD submarine-no-sail, Re_D 6000), 2026-08-12

Delivery of the second OOD member, the day its LES-CNN (sgs_brink) arm
left the mseas queue (SGE 1850877 sub6LESCNN + 1850878 sub6LESCNN_fin,
both qacct exit 0 / failed 0).  One round: unlike the cape, ORCD's relay
was up all along, so the M2/M4 withheld-then-completed split never
happened — every m_train figure shipped on delivery day.

## N0 — completion verification (L025/L018/L016)

- `NR_SGSBRINK_32P/meta.json`: `complete = true`, steps_done 2,389,174,
  t_reached 304.49675 = t_start 5.85 + 32 × T_shed 9.332711219385121
  exactly; err_rel (twin) median 0.0115 / max 0.0275.
- Nonfinite scan: 0 across snapshots/probes/joint_hist/band_error npz and
  forces/progress/brink_split csv.  `stats.npz` carries exactly 2 NaN —
  `arm_identity_residual[0]` and `truth_identity_residual[0]`, the same
  benign first-sample pair the DELIVERED cape run carries (compared
  directly against `NR_SGSBRINK_33P/stats.npz`: identical signature).
- Member-level `NAN_STATUS.txt`: clean (the two structural
  `U_cyl`/`Re_cyl` scalars, never finite on any member, noted as such by
  the scanner itself).

## N1 — the Re-metadata fix (staged 184ddd9, fired this round)

`fix_re_sail6000.sh` had hard-refused while 1850877 was alive; its guard
passed and it ran on mseas, then the same fix via the relay on the ORCD
copy.  Both verified closed: Re 3900 → **6000.176961** in
`U_of_t.npz['Re']` (2,480,001 entries) and the product's `Re_snap`
(688 frames); `t`, `U` and every non-Re_snap key byte-identical to the
`*.pre_re_fix` backups; D_implied == charter 1.2566370614 to 1e-9 on
both hosts.  `DATASET_MANIFEST.md` regenerated on both hosts
(`nr_make_manifest.py --scale 8 --variant specg_jac32_dl15 --force`,
geometry checks 2/2 PASS; ORCD's stale nr_make_manifest.py synced to the
repo vintage first).  Closing audit `check_re_consistency.py`: 17
members, **0 inconsistent families** (sail_6000 now 6000.18, sail
502.655 from the earlier fix, all D_implied 1.256637–1.256638).
Consequence for the model inputs: this member's zeta went 0 → 1.2354,
i.e. the a-priori bundle below is the FIRST sub6 evaluation with the
OOD conditioning actually visible to the network.

## N2 — pulls (mseas SGE 1852870/1852871/1852872, ORCD Slurm 20290089)

The capeS job-script pattern verbatim with sub6 constants.  sub6_01/05
reference bundles (n=485, D_chi 3.9197, short 3.000 T, long 31.944 T,
velocity total measured), sub6_07 lockstep bundle (n=485 paired frames,
max offset 0.225 t.u. = 0.0241 T, 6 duplicate pairs, truth_leg='fDNS'
labeled), 4-leg Cd/Cl stage, forces/probes + probe_arm stage; ORCD:
masks (m_rig 47,346 / m_train 43,028 under nr_sub_v4, upstream_diff
669), a-priori bundle, pi co-spectra (Parseval T_Z 1.8e-16, T_E
3.6e-15).  Two defects found and fixed in flight: (a)
`pull_fdns_final7.py` crashed on the capeS m_rig-only mask file left in
OUT by the cape delivery — the loader now honours the producer's
documented absent branch (skip, never default, L026); (b) ORCD's
`closure_forcing` chain needed `geom_channels.py`, deployed.  cdcl
reproduction gates PASS (accumulator vs original fields, max rel 1.9e-4
< 1e-3 calibrated gate, both arms).

## N3 — what shipped

- `Final_rollout_constant_results_OOD_cases/FPSub-sail_6000/`: sets
  01/02/04/05 (129 PNG) + fieldplots (90) + 06_ABCD_battery (**32 PNG,
  IND parity**, B8 truth-side, C2/C4 from pp_c2c4) + favorite_plots
  (**12/12**).  **263 PNG total, zero non-PNG** — the same count as the
  completed cape-short delivery.  Gap: set 03 (no fine column staging —
  permanent, recorded).
- Geometry: same body as sail_3900 (D 3.9197387121417395, xc 7.4361,
  yc 12.5982, chi-asserted); no wall band, no wrap-strip cut (the
  detached-strip measurement scored 0.9 vs the gate of 50, as on
  sail_3900).  CONVENTIONS 3a ~1% vlim MEASURED on the member's own
  stored fDNS: long 12 (1.17%), short 13 (0.99%) — the sail_3900 pair,
  recovered independently by the criterion, not inherited.
- **Cd/Cl (L027/L028)**, common settled window [15.245, 304.475] =
  30.99 T_shed, 1-T_shed block jackknife SE:
  `Cd_mean/DNS` = LES **1.609 ± 0.015**, SMAG **1.479 ± 0.018**,
  LES-CNN **0.991 ± 0.009**;  Cl_mean DNS 0.690 / LES-CNN 0.695 /
  SMAG 1.019 / LES −0.016.  The LES-CNN drag is the TOTAL applied body
  force; nonfinite_arrays = [].
- **A-priori (family ckpt nr_sub_v4, `--run-dir` OOD construction, 40
  held-out val frames, population m_train)**: rho_all **0.9532**
  (regions 0.9534/0.9589/0.9440), corr_median 0.9594,
  amplitude_ratio_median 0.9532, rel_median 0.2826.  Stronger than the
  fat cape's 0.9342/0.9254 — the body is in-distribution, only Re moved.
- `CdCl_traces/` F1–F4 rebuilt both views, all six members; the cape F1
  reproduced byte-identically (md5) by the rebuild — deterministic
  engine, nothing else moved.
- ieee mirrors (13 PNG each, the FpCape OOD layout incl. `priori/` and
  `posteriori/drag_lift/` = the F1 trace): BOTH
  `ieee_oceans26/FpSub/OOD_case_Re6000_submarine_no_sail/` (as ordered)
  AND `ieee_oceans26/FpSubmarine/OOD_case_cstRe6000/` (Sanaa's own
  pre-created empty skeleton, the layout-consistent location).
  DUPLICATE PENDING HER RULING — one of the two should be deleted.
- `rec_FPSub-sail_6000.json` carries the full record
  (`delivery_completion` stamp).

## N4 — the local staging incident (this round's E0-class event)

`Rollout_final_version_vs_fDNS\_pull\` (316 MB) and
`training_new_results\` — the delivery engines' input trees — were
deleted to the Recycle Bin on 2026-08-11 ~22:07, after the cape
delivery.  They were NOT restored (a Recycle-Bin restore was outside
this agent's permissions and is Sanaa's call); the sub6 delivery
re-pulled its own inputs fresh from the clusters into the canonical
paths.  `chi_obs_coarse.npz` was rebuilt MINIMAL (sub6 keys only, from
the sub6 bundle, with add_member_chi's own L008 cross-checks — rebuilt
mask == stored rig mask == m_rig, all 47,346 px).  CONSEQUENCE: a
REBUILD of any OTHER member's sets now requires restoring the recycled
folder (it still sits in the bin) or re-pulling that member; the
delivered PNGs themselves are all intact.

# O-round — FPSq-chirp (OOD square prism, sine(P1->P2) swept inlet), 2026-08-12

Delivery of the third OOD member — the first that is OOD on BOTH axes at
once: a NEW GEOMETRY (axis-aligned square prism, side = the charter
cylinder D, domain centre) under a NEW MODULATION (swept sine, Re(t)
2200..5600, U(t) 1.1282..2.8718).  Delivered the day its ORCD lockstep
twin left the queue.

## O0 — completion verification (L025/L018/L016)

- ORCD lockstep twin, Slurm **20289456** (`NR_SGSBRINK_25P`): sacct
  COMPLETED 0:0, elapsed 4:37:32, end 2026-08-12T15:38:05.  `meta.json`:
  `complete = true`, steps_done **742,559** (= the stage estimate
  exactly), t_reached 116.669875 = t_start 23.85 + 742,559 x 1.25e-4;
  horizon 25 T̄_shed.  T̄_shed = **3.712797236995479** (MEAN of
  D/(0.21 U(t)) over [23.85, 119.7], nr_common.mean_shed_period) is
  byte-identical in the twin's and both reference arms' meta — all three
  arms share the G5 developed-flow window (LOCKSTEP_STAGE_OK.json).
- Twin tracking err_rel (arm vs live fine twin, max-norm at stats
  cadence): median **0.01772**, max 0.10714 (the max is a transient dip;
  the progress-record rho never drops below 0.9882).
- Nonfinite scan (scan_nans.py deployed to ORCD, sha-verified): **0**
  across snapshots/probes/joint_hist/band_error npz and
  forces/progress/brink_split csv.  `stats.npz` carries exactly the two
  benign first-sample NaN (`arm_identity_residual[0]` /
  `truth_identity_residual[0]`) that the DELIVERED cape and sub6 runs
  carry — the same signature, nothing new.
- Coarse arms (mseas SGE 1852813 oodLES → `NR_ref_none_houli_25p`,
  1852814 oodSMAG → `NR_ref_smag_cs0.15_houli_25p`): exit 0, 742,559
  steps, 156 dumps each, DENSE forces (every 500 steps = 59.4
  samples/T̄_shed), stamp gate PASS.

## O1 — a concurrency handshake, not an incident

Minutes after the twin completed, the PAPER session (oodC_profiles
figure) registered the member in `pull_fdns_final7.py` and ran the
lockstep pull on ORCD (Slurm 20308318, its own gate `pull_sq07_verify`:
nonfinite 0, n_stats 156, 25.0 periods, pairing offset 0.225 = tol,
product sha == stage stamp).  Its tag is `sq07_subgrid_plus_brinkman`,
i.e. member prefix **`sq`** (no underscore).  This delivery ADOPTED that
namespace (`sq01`/`sq05`/`sq07`, `prefix='sq'` in every registry) and
REUSED the verified bundle rather than duplicating the pull — one bundle
namespace, no second copy under a second name.

## O2 — pulls (mseas SGE 1853140/1853146/1853147, ORCD Slurm 20308976)

The sub6 job-script pattern with sq constants; every cross-host hop
sha256-verified; ORCD reachable ONLY via the mseas relay socket.
- sq01/sq05 reference bundles: n=156 dumps, `*_star` accumulators ACTIVE
  (U ratio 2.5451 inside the window; arm-clock vs truth-clock U differ on
  135/156 frames, max |dU| 0.183 — each leg normalised on its own clock,
  the telS-A convention).
- sq07 lockstep bundle: reused from O1 (n=156 paired frames, max offset
  0.225 t.u. = 0.061 T̄).
- Force stages: DNS leg validated against the fine solver's own in-loop
  recorder (corr(Fx)=corr(Fy)=1.0000 at offset 0, <C_D> 1.9855 field vs
  1.9828 in-loop); cdcl reproduction gates PASS on both coarse arms
  (accumulator vs the SAME run's stored fields — the two FPSq arms wrote
  dense forces and field dumps in one run, so the fields-free gate is the
  non-vacuous one; max rel 1.29e-4 / 5.56e-5 vs the 1e-3 calibrated
  gate).
- ORCD leg: masks (m_rig **58,395** / m_train **34,098** px,
  upstream_diff 23,424, train x/D in [-1.311, 8.348]), a-priori bundle,
  pi co-spectra (Parseval T_Z 1.94e-16 / T_E 1.02e-15), probe_arm.

## O3 — the two sq-specific rulings, both recorded in the artifacts

- **Drag reference length = the SIDE.**  `C_D = 2F/(rho U(t)^2 D)` with
  D = **1.256637061435918**, the manifest-certified `mask.side` (the
  charter cylinder D) — the frontal length of a square is its side, not
  the chi circle-equivalent (1.4229738718645, which REMAINS the
  CONVENTIONS-3 starring/station/T̄_shed scale everywhere else).  Applied
  via the new `--ref-D/--ref-D-source` on ALL THREE force extractors
  alike (L009), recorded with provenance in every output json; default
  (no flag) is byte-identical to the old behaviour for every delivered
  member.  Leg-to-leg Cd ratios are unaffected by construction.
- **Family checkpoint = nr_fpc_v4** for m_train and the a-priori bundle:
  the square prism occupies the FPC slot (domain centre, charter-D
  scale, same modulation coordinate zeta).  This is the family rule's
  EXTRAPOLATION to a new geometry — no conf lists this member —
  **FLAGGED FOR SANAA'S RATIFICATION** in `pull_fdns_masks.py` and the
  delivery record.
- (Set-06 corollary) the 3a omega* colour family `FPSq` was registered in
  `ml_closure/metrics.py`: short 3.0 / long 2.0, MEASURED per-horizon on
  the member's own stored fDNS over m_rig (fr_core ladder; the FPC 2:1
  rescale is NOT used — long < short is real on a chirp member because
  the ruled long frame falls at a high-U phase), status provisional.

## O4 — what shipped

- `Final_rollout_constant_results_OOD_cases/FPSq-chirp/`: sets
  01/02/04/05 (125 PNG) + fieldplots (90) + `06_ABCD_battery` (**32 PNG,
  IND parity**, B8 truth-side, C2/C4 from pp_c2c4, B9 on the new 3a
  family) + `favorite_plots` (**12/12**).  **259 PNG total, zero
  non-PNG.**  Gap: set 03 (no fine column staging — permanent, recorded).
  01_SMAG `transfer_TZ_3Tshed` DRAWN (m_train, net -0.407); the
  04_LES-CNN transfer WITHHELD by the CONVENTIONS 9 rms gate
  (pi_rms_ratio 145.8 vs 100) — the same verdict as cape/sub, a property
  of the sgs_brink recorder, not of the member.
- Geometry (all chi-derived at configure): xc = yc = 12.566370614359172
  (= domain centre, err 0 at the printed digits), D 1.4229738718645,
  body 165 coarse px; no wall band, no wrap strip.  CONVENTIONS 3a ~1%
  vlim MEASURED on the member's own stored fDNS: short pick 3
  (0.867% saturating), long pick 2 (sets also carry the +/-3 anchor).
- `CdCl_traces/` F1-F4 rebuilt BOTH views, all SEVEN members.
- **Cd/Cl (L027/L028)**, common settled window [27.625, 116.663] =
  23.98 T̄_shed, 1-T̄ block jackknife SE:  `Cd_mean/DNS` =
  **LES-CNN 1.018 +/- 0.108**, LES 1.759 +/- 0.110, SMAG 1.567 +/- 0.117.
  Leg means: DNS 1.904, LES-CNN 1.938, SMAG 2.985, LES 3.349;  Cl_mean
  DNS -0.026 / LES-CNN -0.070 / LES -0.047 / SMAG -0.151.  The jackknife
  SEs are ~11% — the chirp sweeps U^2 by a factor 6.5 inside every
  block, so block-to-block variance is intrinsically larger than on the
  constant-inflow members (2.3-6.2%); the ratios are not meaningful past
  the FIRST decimal here.
- **A-priori (nr_fpc_v4, --run-dir OOD, 40 held-out val frames
  t=[102.15, 119.70], population m_train 34,098 px)**: rho_all
  **0.9153** (regions 0.9143/0.9438/0.9696), corr_median 0.9046,
  amplitude_ratio_median 0.9896, rel_median 0.4454, per-frame corr in
  [0.826, 0.934].  Both OOD axes at once and the family model still
  correlates at 0.92 — below sub6's 0.9532 (body in-distribution) and
  the fat cape's 0.9342 (family geometry), exactly the ordering the
  protocol predicts.
- **rho(t) — two different quantities, kept apart (L003).**  Against the
  STORED fDNS product (the drawn corr(omega) figure; LES-CNN from the
  re-paired bundle rows, its own progress.csv being twin-scored and
  deliberately unused): LES-CNN holds rho 0.6-0.9 out to ~3 T̄ —
  rho(3 T̄) = **0.575**, sustained e^-1 crossing ~2.4 T̄ (one chirp-phase
  dip at 0.67 T̄ recovers) — then sits in the chaotic band (median 0.077
  beyond 6 T̄), the Lyapunov-limited behaviour every member shows
  (corr(twin, DNS) itself is 0.9994 at 3 T̄ and 0.089 at 8).  The
  baselines cross e^-1 by **0.85 T̄** and sit at 0.112 (LES) / 0.211
  (SMAG) at 3 T̄.  SEPARATELY, arm-vs-LIVE-TWIN tracking (the machinery
  statement) stays rho >= 0.9882, rel median 1.56%, over all 25 T̄.
  An earlier draft of this section quoted the twin-tracking curve as
  truth-decorrelation; the delivered corr(omega) panel exposed the
  contradiction and it was reconciled before anything shipped.
- ieee mirror `ieee_oceans26/FpSq/OOD_case_square_chirp/` (13 PNG, the
  FpSub OOD layout: favourites + `priori/` + `posteriori/drag_lift/` =
  the F1 trace).
- `rec_FPSq-chirp.json` carries the full record (`delivery_completion`
  stamp incl. every job id and gate number above).

---

## 2026-08-12 -- GLOBAL PLOT-CONVENTION REVISION (Sanaa, applied in one pass)

Engine commit `4d230ca` (branch `exp/sgs-closure`); regeneration records
`analysis/final_rollout/rec_regen_<member>.json` per member.  What changed
on every regenerated canvas -- the NUMBERS did not move, only the drawing:

1. **0-centred colour on every field panel.**  Root cause of the pale-pink
   backgrounds: matplotlib's stock 256-entry `seismic` LUT has NO exact
   white bin -- a symmetric [-v, +v] norm lands 0 on the red side, RGB
   (255,253,253).  Every signed-field imshow in both engines now uses a
   257-level LUT (centre bin measured (255,255,255)).
2. **Relabeling** (reader-facing only; internal tokens/keys unchanged):
   `LES` -> `LES-NM`, `SMAG` -> `LES-SMAG, C_s=0.15`.  C_s is read from
   each member's OWN smag run meta (`meta_json.smagorinsky.C_s`, verified
   0.15 on all seven members) and served by `arm_palette.display` -- the
   L009 single source both engines and the CdCl module consult.
3. **No star / no superscript-R on any variable label.**  omega*, Pi*,
   u*, tau^R_ij are drawn plain (omega, Pi, u, tau_ij); complex-conjugation
   stars in the transfer labels became overlines.  The quantities are
   unchanged (still CONVENTIONS 3 non-dimensional); scale bars state the
   expression (omega D/U) instead of decorating the symbol.
4. **rho boxes.**  A-posteriori 1:1 scatters (B5m) and the a-priori
   Pi-vs-Pi scatter (A5): rho moved out of the title into a small box
   inside the axes, top-left.
5. **Mean profiles: the m_rig population is OFF the picture.**  Full-frame
   curves, no grey `not-in-m_rig` band, no body/sponge exclusion shading,
   no `*_pop_fullframe` duplicates.  METRICS UNCHANGED: every recorded
   core statistic is still computed on m_rig (fr_sets keeps the explicit
   m_rig calls; CONVENTIONS 2 populations untouched).

Regenerated in place: the three constant members' `05_COMBINED` +
`06_ABCD_battery` + `favorite_plots` (scope: favourites; their 01/02/
fieldplots sets deliberately left at the old conventions), the three OOD
members' full trees, `CdCl_traces` (both views), and the `ieee_oceans26`
mirrors (constant baselines + the three OOD cases; the telegraph case is
out of scope and untouched).  Inputs were recovered from the Windows
recycle bin (the recycled `_pull` + apriori bundles; chi/mask/bundle files
merged back, byte-identical provenance) -- no cluster recompute.  The ORCD
relay socket was down all session (cm-orcd deleted on mseas); nothing was
written to any cluster.

---

## 2026-08-12 -- ROUND 4: Re(t) FIELD TITLES + BELOW-AXES LEGENDS (Sanaa)

Scope: the `favorite_plots` section of EVERY delivery tree (FPC / FPCape /
FPSub constants; FPC-telS-A / FPCape-const_short / FPSub-sail_6000 /
FPSq-chirp OOD) plus the `ieee_oceans26` mirror cases that carry the same
favourites.  Regeneration records: `analysis/final_rollout/
rec_regen4_<member>.json`.  The NUMBERS did not move -- only titles and
legend placement.

1. **Re(t) title on every delivered field figure.**  One template in the
   engine (`fr_core.re_title`, consumed by `fr_sets.fields` /
   `fields_row`), member values injected -- never per-figure edits.
   Line 1: `Re(t) = U(t) h / nu` with the computed value(s); line 2: the
   member's own U(t) law, h and nu.
   * h = the FRONTAL HEIGHT Sanaa ruled per member (measured from stored
     chi): cylinder 1.26, square 1.26, cape 4.03, cape-short 2.75,
     submarine 1.77 (both Re variants).  NOT the area-equivalent D that
     rules stations/starring -- the two coexist deliberately.
   * nu = 6.4443e-4 (modulation charter S2), shared.  FPSub-sail_6000's
     RUN holds U = 2.00 and reaches Re 6000 by scaling nu; the title
     states Sanaa's ruled equivalent at the shared nu, U = 3.08
     (= 2 x 6000/3900) -- identical Re (~8,460).
     **CORRECTED 2026-08-12 (round 4b, same day):** the U = 3.08
     title-equivalent violated L016 -- it stated a U that never ran.
     Per the member's own `DNS_FR_params.yaml` (mseas, read-only):
     FPSub-sail_6000 ran **U = 2.00 with nu = 4.1887e-4**
     (= 6.4443e-4 x 3900/6000); every other member ran the shared nu.
     `fr_core` now carries per-member nu (`NU_RUN`, default `NU_TITLE`)
     and sub-6000's U law is 2.00.  Its title reads
     `Re(t) = U(t) h/nu ~ 8,450` / `U(t)=2.00, h=1.77,
     nu=4.19e-4`.  NOTE the canvas Re moved 8,460 -> 8,450: 8,460 was
     the artifact of the ROUNDED 3.08 at shared nu (3.08 x 1.77 /
     6.4443e-4 = 8459.6); the run's own numbers give 2.00 x 1.77 /
     4.1887e-4 = 8451.3, and the template's nearest-10 rounding prints
     8,450, coherent with the line-2 values a reader would check.
     Regeneration: same surgical path as round 4 (`--only 05_COMBINED`
     into the OOD delivery root; favourites rebuilt by `_finish`),
     record `rec_regen5_FPSub-sail_6000.json` -- every non-title number
     verified identical to `rec_regen4_...json` (walked, rel_tol
     1e-12).  Both ieee mirrors refreshed (`FpSub/
     OOD_case_Re6000_submarine_no_sail` AND the pending-ruling
     duplicate `FpSubmarine/OOD_case_cstRe6000`); drag_lift extras
     untouched.  All other members' titles byte-identical to round 4.
   * U(t) laws read from `training/modulation.py` (L002): const 2.00;
     FPSq-chirp swept sine U = 2.00 + 0.87 sin(2 pi f0 tau (1 + tau/H)),
     tau = t - 30, H = 90, f0 = 1/14.96 (sweep f0 -> 3 f0; the compact
     phase uses 0.5(f1 - f0) = f0 exactly), U-range verified against the
     bundle's own U_series; FPC-telS-A telegraph U in {1.13, 2.87},
     dwell ~ Exp(11.97).
   * Computed values on the canvases (rounded to 10): FPC 3,910;
     FPCape 12,510; FPSub-3900 5,490; cape-short 8,530; sub-6000 8,460;
     FPSq-chirp [2,210, 5,610]; telS-A {2,210, 5,610}.  rho = 1 is not
     printed (Sanaa's own worked example omits it; rho also names the
     correlation on neighbouring canvases).
2. **Below-axes legends on every delivered mean plot.**  In-axes legends
   hid curves; every curve figure in the favourites now carries ONE
   horizontal legend UNDER the axes and no per-axes legend:
   `fr_sets.spectra` / `col_rms` / `error_spectra` (the rho(k) < 0.2
   shade keeps its named swatch in the bottom legend), battery `fig_B4`,
   `fig_B7` (arm entries + identity shade + band stripe folded into the
   one bottom legend), `fig_C3a`.  B2/B3 (via `_profile_row`) already
   complied and are unchanged in code; their delivered copies were
   refreshed with the rest.
3. **Battery re-render was SURGICAL** (`--only B4,B7,C3A` into
   `abcd_stage/render_r4/`, then copied over the render tree + delivery).
   Reason: `training_new_results/apriori_bundles` no longer exists on
   disk, so a full `--abcd` re-render would silently rebuild the
   region-dependent figures on the FALLBACK region map instead of the
   production one (`region_matches_default_bounds: False` on FPC-const).
   None of B4/B7/C3a consumes the region map, so the three re-rendered
   figures are unaffected; every other battery figure is byte-untouched.
4. Mirrors refreshed: `ieee_oceans26` FpC baseline + telegraph, FpCape
   baseline + short-fat cape, FpSub Re6000, FpSq chirp (12 favourites
   each; drag_lift / decorrelation extras untouched).  FPSub-sail_3900
   has no mirror case directory -- nothing to refresh.  The telegraph
   member is IN scope this round (Sanaa: all delivery trees), unlike the
   2026-08-12 convention pass above.

## 2026-08-13 -- ROUND 6: FIELD/ERROR COLOURMAP SPLIT, seismic -> bwr (Sanaa)

**Sanaa's ruling.** Signed FLOW/FIELD quantities render in `bwr`; `seismic`
is RESERVED for ERROR/DIFFERENCE maps (prediction-minus-truth, residuals,
anything whose value IS an error).  This refines the old blanket rule
(CLAUDE.md rule 10, "cmap='seismic' for signed fields"), which is updated
in place; `analysis/CLAUDE.md` follows.

**The measured reason (L014), not an aesthetic one.**  matplotlib's
`seismic` is NOT mirror-symmetric at its extremes: deep-blue end
`(0,0,76)` against deep-red end `(128,0,0)`, a **52/255** gap at
saturation (128 - 76; a rendered ramp that does not sample the final bin
reads 51/255).  So on a vorticity panel the negative lobe of a shed vortex
reads DARKER than its equal-magnitude positive twin -- a sign asymmetry
the reader will interpret as physics.  `bwr` is exactly mirrored,
`(0,0,255)` / `(255,0,0)`; measured mirror mismatch **0/255** over all 128
+/- bin pairs.  Error maps keep seismic: there the asymmetry is harmless
(the eye reads magnitude), and the darker blue end usefully separates an
error map from a field map at a glance.

**Two named constants, never one flipped constant.**
`pp_style.CMAP_FIELD = plt.get_cmap('bwr', 257)` and
`pp_style.CMAP_ERROR = plt.get_cmap('seismic', 257)`.  `fr_core`
re-exports both so the two figure engines cannot drift (L009).  The old
shared name `CMAP_SIGNED` is GONE -- a name that says only "this quantity
has a sign" cannot carry the field/error distinction, and leaving it would
have let a future caller pick the wrong map by default.

**257 levels is preserved and load-bearing.**  A 256-entry LUT has no
centre bin, so a 0-centred norm renders 0 as `(255,253,253)` pale pink.
At 257 levels bin 128 is exactly the midpoint: measured `cmap(0.5) =
(255,255,255)` for both maps.  `pp_style.assert_field_lut()` runs AT
IMPORT and fails the module if a field LUT ever loses its exact-white
centre bin or its mirror symmetry -- the machine check the second-occurrence
rule requires, not a prose note.

**Call sites, classified before changing (field -> bwr, error -> seismic):**

| site | quantity | verdict |
|---|---|---|
| `pp_style.show_field(signed=True)` (only caller: `show_vorticity`) | omega* | FIELD -> `CMAP_FIELD` |
| `fr_core.field_panel` imshow (the single imshow in that engine) | omega*, truth and arms | FIELD -> `CMAP_FIELD` |
| `pp_overview_geometry._field_panel` | omega* DNS overviews | FIELD -> bwr 257 |
| `pp_style.show_field(signed=False)` -> `CMAP_MAG='magma'` (`pp_posteriori` B6 l1-error maps) | \|error\| magnitude | LEFT -- sequential, not diverging; a magnitude has no sign to mirror |
| `pp_posteriori` D2 protocol matrix, `cmap='coolwarm'` | categorical protocol grid | LEFT -- not a field, not an error |
| `pp_sgs_ieee_figs` sdf row of `mask_sdf_channels` (`SEISMIC0`) | signed DISTANCE | LEFT on seismic -- an sdf is not a flow field |
| `pp_sgs_ieee_figs` black-on-white mask panels | chi indicator | LEFT -- `gray_r`, unsigned |

No error/difference map in either engine was on `CMAP_SIGNED`, so nothing
had to be moved ONTO seismic; `CMAP_ERROR` exists so the next difference
map has a correct default to reach for.

**Preserved through the swap, verified:** symmetric 0-centred limits; the
`_whitecore` widening (case_setup) -- measured 1 bin below centre, the
centre, 1 bin above, i.e. exactly BALANCED on both signs; the anti-alias
prefilter, collar smoothing, white body interiors, per-panel p99
normalization, every label.  No text or annotation was added to any canvas.

**Regeneration (same surgical path as rounds 4/5).**  Records
`analysis/final_rollout/rec_regen7_<member>.json`:

```
# constants (default out root)
python make_final_rollout.py --member <M> --only 05_COMBINED \
    > rec_regen7_<M>.json 2> err_regen7_<M>.txt
# OOD members
python make_final_rollout.py --member <M> --only 05_COMBINED \
    --out C:\Users\mouza\Downloads\Final_rollout_constant_results_OOD_cases \
    > rec_regen7_<M>.json 2> err_regen7_<M>.txt
```

All 7 trees: exit 0, empty stderr, `favorite_plots.n = 12`, `missing = []`,
`png_count` unchanged (259 / 267 / 267 / 243 / 215 / 211 / 215).  The
battery was NOT re-rendered -- no battery figure carries an imshow of a
field (B6 is magma, D2 coolwarm), so the 7 battery-sourced favourite slots
and A5 are byte-identical to round 5.  A5 remains the round-4 file:
`training_new_results/apriori_bundles` is still absent, so the a-priori
figures are NOT regenerable and were not attempted.

**L003 numeric-invariance check:** 4,914 numeric leaves walked regen7 vs
regen6, **zero** differing at rel_tol 1e-12.  The change is cosmetic; no
number moved.

**Pixel verification on the delivered PNGs** (14 field favourites, before
vs after):
* exact-white pixel count **bit-identical** in all 14 files -- the
  0-is-white centre survived the swap exactly;
* `bwr`-locus pixel fraction 72-78% -> 97%+ (residue is gaussian
  interpolation and the antialiased black body outline);
* seismic-only dark-blue tail (`r=g=0, 0<B<255`) 54,973 px -> 148 px on
  FPC 3Tshed -- the asymmetric dark end is gone;
* end-to-end through `imshow -> savefig -> re-read the PNG bytes` on the
  exact `CMAP_FIELD` object the engine passes: zero pixel `(255,255,255)`,
  mirror worst **0/255**; the same probe on `CMAP_ERROR` reads 51/255,
  which is the asymmetry being avoided.

**Mirrors:** all 8 `ieee_oceans26` case dirs refreshed -- exactly **2 files
copied per case** (the two `posteriori/field_plots/fields_*Tshed.png`), 10
per case already byte-identical, `drag_lift` and
`fDNS_decorrelation_rate*` extras preserved; totals 14/13 PNG per case
unchanged.

**KNOWN INCONSISTENCY, deliberately out of scope.**  `--only 05_COMBINED`
rebuilds the 05_COMBINED field rows and the favourites.  The per-arm
`01_SMAG` / `02_LES` / `04_LES-CNN` field panels and each tree's 90-PNG
`fieldplots/` chooser also go through `fr_core.field_panel` and are STILL
ON SEISMIC on disk -- they were deliberately left at the older conventions
in the 2026-08-12 pass and were not in this round's scope.  They will
re-render as bwr the moment anyone rebuilds those sets; the fix is
`--only 01_SMAG 02_LES 04_LES-CNN 05_COMBINED fieldplots` per member.

## 2026-08-13 -- ROUND 7: THE COLOURMAP SWEEP COMPLETED ACROSS EVERY SET

Round 6 converted the favourites and `05_COMBINED` only, which left the
delivery trees HALF CONVERTED: the per-arm `01_SMAG` / `02_LES` /
`04_LES-CNN` field panels and the 90-PNG `fieldplots` chooser were still
rendering seismic on disk and would have flipped silently the next time
anyone rebuilt them.  This round rebuilds all five field-bearing sets on
all seven trees.  Records `rec_regen8_<member>.json`.

```
python make_final_rollout.py --member <M> \
    --only 01_SMAG 02_LES 04_LES-CNN 05_COMBINED fieldplots \
    [--out ...Final_rollout_constant_results_OOD_cases] \
    > rec_regen8_<M>.json 2> err_regen8_<M>.txt
```

`03_fDNS_vs_DNS` is deliberately NOT in the list: `fr_dns.py` contains no
`imshow`, no `field_panel` and no `cmap` -- that set draws no colour-mapped
raster, so no colourmap of any kind reaches it.

All 7: **exit 0, stderr 0 bytes, `favorite_plots.n = 12`, `missing = []`**.

**PNG COUNTS MOVED, AND THIS IS A CLEANUP, NOT A LOSS.**  Four trees lost
exactly 36 PNGs each -- FPC 259 -> 223, FPCape 267 -> 231, FPSub 267 ->
231, FPC-telS-A 243 -> 207 -- while the three newest OOD members
(FPCape-const_short 215, FPSq-chirp 211, FPSub-sail_6000 215) were
unchanged.  The 36 are the `profile_*_pop_fullframe.png` duplicates, 12 in
each of `01_SMAG` / `02_LES` / `04_LES-CNN`: leftovers of the SUPERSEDED
two-population profile convention, where the m_rig-banded plot took the
plain name and the full-frame plot took a `_pop_fullframe` suffix.  Since
Sanaa's 2026-08-12 ruling profiles are full-frame ONLY, so the current
code emits one set under the plain names and never writes the suffixed
file.  Those stale copies survived every earlier round because rounds 4-6
never rebuilt `01/02/04`.  The three newest members NEVER had them --
they were first built after the ruling -- which is the internal
consistency check that this is a stale-file cleanup and not a dropped
deliverable.  All seven trees now carry the same 12 profile PNGs per arm
set under the same names.

**Byte-level accounting, 1,533 delivered PNG across both roots:**

| set | total | changed | unchanged |
|---|---|---|---|
| `01_SMAG` | 154 | 151 | 3 |
| `02_LES` | 147 | 147 | 0 |
| `04_LES-CNN` | 147 | 147 | 0 |
| `05_COMBINED` | 147 | 0 | 147 |
| `favorite_plots` | 84 | 0 | 84 |
| `fieldplots` | 630 | 630 | 0 |
| other (`03_fDNS_vs_DNS`, not rebuilt) | 224 | 0 | 224 |
| **total** | **1,533** | **1,075** | **458** |

`05_COMBINED` and `favorite_plots` re-rendering BYTE-IDENTICAL is a double
result: it confirms rounds 6/7 already had them correct, and it proves the
renderer is deterministic, which is what makes the 1,075 changed files
attributable.  The 3 unchanged files in `01_SMAG` are
`transfer_TZ_3Tshed.png` on the three newest members -- a curve plot that
was already current.

**A SECOND STALENESS WAS FOUND AND FIXED.**  The per-arm sets changed far
more than their field panels: `02_LES` and `04_LES-CNN` are 147/147
changed, and `01_SMAG` 151/154, although only ~6-9 PNGs per set are field
panels.  Cause: `01/02/04` had not been re-rendered since BEFORE round 4,
so they were also carrying pre-round-4 in-axes legends, missing Re(t)
titles, and the pre-2026-08-12 m_rig-banded profile population.  Rounds
4-6 refreshed only the favourites and never these sets.  They are now
current on every convention, not just colour.

**bwr verification, one field PNG probed from every set of every member
(42 probes):** bwr-locus fraction **94.7% - 98.0%** with a seismic-tail
residue of 35-731 px (gaussian interpolation plus the antialiased black
body outline).  Pre-conversion the same measure read 72-78% with ~54,000
tail px.  No set on any member is still on seismic.

**L003 numeric-invariance walk, regen8 vs regen7:** 4,914 numeric leaves
compared, **4 differ -- all four are `/png_count`** on the four trees that
shed the 36 stale profile duplicates (223/231/231/207 against
259/267/267/243).  Not one physics, metric, window, population or
geometry leaf moved.  The change is cosmetic exactly as claimed.

**Mirrors:** `ieee_oceans26` needed **0 file copies** -- all 96 mirrored
favourites were already byte-identical, because the favourites were
converted in round 6 and re-rendered identically here.  `drag_lift` and
`fDNS_decorrelation_rate*` extras untouched; 14/13 PNG per case unchanged.

**Sample:** `fig_revisions_20260812\tree_samples\r8_FPC_01SMAG_fields_
3Tshed_{BEFORE_seismic,AFTER_bwr}.png` is a COLOURMAP-ONLY A/B -- the same
figure rendered twice from current code with `fr_core.CMAP_FIELD` pointed
at `CMAP_ERROR` for the "before", into a throwaway tree.  It is
deliberately not the archived pre-round-8 file, which would have shown the
legend/title/profile staleness above at the same time.  Measured on the
pair: bwr-locus 69.4% -> 97.1%, seismic tail 24,330 -> 55 px, and the
pure-white pixel count IDENTICAL at 2,660,890 -- the exact-white centre is
untouched and only the saturation ends moved.

**Still out of scope:** A5 a-priori (`training_new_results/apriori_bundles`
absent from disk) -- not regenerable, not attempted, still the round-4 file.
