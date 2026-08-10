# The spurious flow at the boundary beneath the cape (LES-CNN / `sgs_brink`)

*2026-08-10. Data: staged cape bundles (`cape_07_subgrid_plus_brinkman`,
`cape_05_coarse_houli`, `cape_01_smagorinsky_houli`), accumulated moment maps
(118 stat frames for LES-CNN, 111 for LES/SMAG), never a single frame.
Population is named per table. Non-dimensionalisation per CONVENTIONS 3,
`omega* = omega D/U`, D = 2.6471. Reminder of record: the `LES-CNN` token is
the `sgs_brink` arm — it contains no network; it injects `Pi_jac +
commut_brink` recomputed live each step and deliberately withholds the
BC/sponge commutator (`nr_perfect_run.py`, `SGS_MODE == 'sgs_brink'`).*

## 1. Where the flow is and what it looks like

The excess is a smooth, single-signed (+) vorticity sheet occupying the two
row bands the periodic seam owns on this member — the ground rows 0-1 beneath
and behind the cape, plus their periodic image rows 251-255 above the sponge
band — one contiguous slab wrapped across the y-seam. It is not grid
ringing: adjacent-cell sign-flip fraction along row 0 is 0.00 (a checkerboard
reads ~0.7), and 92.8% of the rows-0-1 excess pixels are positive.

**T1 — accumulated mean `omega*` by row, cols 70-235 (the flow columns;
absorbers at cols 0-10 / 236-255 excluded), all stat frames:**

| row | LES-CNN | fDNS | LES | SMAG |
|---|---|---|---|---|
| 0 | **+4.48** | +0.58 | -0.07 | -0.09 |
| 1 | +1.39 | +0.69 | -0.14 | -0.17 |
| 2 | +0.95 | +0.67 | -0.22 | -0.21 |
| 3 | +0.44 | +0.61 | -0.27 | -0.21 |

Row-0 r.m.s. (`[<omega*^2>]^{1/2}`, same columns): LES-CNN 6.50 vs fDNS 4.23.
Rows 1-3 r.m.s. ratio to fDNS: 1.09 — the sheet is rows 0-1 only.
(Operator note, correcting an earlier mixed-convention reading: "rows 1-3 at
1.07-1.20x truth" is the r.m.s. ratio; the MEAN at rows 1-2 is 1.4-2.0x. Both
are stated here so the two never get conflated again.)

**T2 — downstream structure: row-0 mean `omega*` in `x/D` bins from the body
centre.** The truth's wall sheet is generated at the cape's foot and decays
downstream; the arm's does not decay:

| x/D bin | 1-2 | 2-3 | 3-4 | 4-5 | 5-6 | 6-6.85 |
|---|---|---|---|---|---|---|
| LES-CNN | +4.26 | +5.24 | +4.46 | +4.06 | +4.02 | +3.41 |
| fDNS | +0.97 | +0.97 | +0.22 | -0.02 | +0.14 | +0.01 |
| LES | +0.21 | +0.14 | -0.08 | -0.17 | -0.27 | -0.65 |
| SMAG | +0.19 | +0.16 | -0.05 | -0.18 | -0.21 | -0.90 |

**T3 — the periodic image beneath the wall, rows 251-255 (1,125 `m_rig` px):**

| | LES-CNN | fDNS | LES | SMAG |
|---|---|---|---|---|
| mean `omega*` | +2.32 | +0.68 | +0.44 | +0.43 |
| r.m.s. `omega*` | 5.75 | 2.84 | 2.07 | 1.90 |

The fDNS's own nonzero image (+0.68) is the Gaussian filter wrapping the
physical ground sheet across the seam — the same wrap that makes the coarse
`chi_obs` over the body columns read 0.514 / 0.881 / 0.990 / 1.000 at rows
0-3 while the fine body is fully formed at the ground. Together with rows
0-1 (397 px) the slab is 3.17% of `m_rig`.

## 2. The mechanism

**Attribution is exact, not inferred.** The rig's own verified decomposition
(`p_nonjac_open = commut_brink + commut_bc + mean_adv + jac_order`, closed at
rel 2.9e-16 over 200 steps) says the only term separating `sgs_brink` from
the full-commutator `commut` arm is `commut_bc` (the mean-advection and
Jacobian-order terms cancel, both 14.208). `commut` reproduces the wall rows
exactly (arm - truth = 0.000 at all 277,317 probe samples over 69.3 t.u.);
`sgs_brink` carries the sheet. The sheet IS the withheld `commut_bc`,
integrated.

**Why a 0.03%-norm term makes a +4.5 sheet.** `commut_bc = G[BC_f(fine)] -
BC_c(coarse)`, the BC/sponge patch being a compact relaxation
`-ramp*omega/eta` (band rows 211-250 plus the x-absorber columns) and the
inlet mean-flow term. Its coarse leg is identically zero on the seam rows
over the flow columns (`chi_sponge <= 1e-2` there); its filtered fine leg is
not — the filter spreads the fine patch across the band edge and across the
periodic seam, exactly as it demonstrably spreads `chi_obs` (T3 note). Acting
on the single-signed ground sheet, the difference is a small, steady,
single-signed SINK confined to the seam slab: |commut_bc| ~ 0.27 against
|p_nonjac| ~ 960 — 0.03% of the norm. The truth's wall budget contains that
sink; the `sgs_brink` arm's does not, and nothing replaces it: at the wall
v ~ 0, so there is no cross-seam flushing, and the run is filter-off
(`NR_HOULI = 0`). The imbalance integrates until the arm's remaining sinks
(viscosity, mixing) balance it: the wall-probe bias establishes within the
first T_shed and then holds flat (+1.78 in window 0, then +2.4..+4.2 across
all 11 windows, against -0.02..-0.10 at the interior probes) — a saturating
boundary offset over the 554,634-step integration, not a growing residual.
Order check: an offset of `omega* ~ 4` established over ~1 T_shed implies a
local rate ~0.5/t.u., the same order as the withheld 0.27 concentrated on
the slab.

**Why only a wall-mounted body.** The patch has fixed support; the
commutator `G[patch(omega)] - patch(G[omega])` vanishes to round-off where
the field near that support is featureless. Only cape puts real flow (the
ground sheet, mean +2.7 at its foot) on the boundary the patch acts on.
FPC, telS-A and the submarine carry free stream there: same mechanism,
nothing to act on — the submarine shows the trace at rows 254-255 at 19x
truth but ~300x below its field scale, immaterial.

## 3. Treatment in the delivered figures (display-only)

The previous containment punched the band to zero inside the panel — a white
slab under the cape that read as the body being detached. Replaced
2026-08-10 by a **y-window crop**: every cape field panel now draws rows
[2, 250] only, so the wall band and the periodic image are outside the
frame, cut at the panel edge — no hole, cape on the panel floor. Applied to
fDNS, LES, SMAG and LES-CNN identically; derived from the member's own chi
maps (the OOD cape, same arm, inherits it automatically); recorded in
FINAL_ROLLOUT_PROVENANCE.md section L and `rec_FPCape-const.json`
(`wall_band_display_mask.kind = display-only y-WINDOW CROP`). No computed
quantity, population or metric changed; the saturating fraction stays
measured on the raw field over `m_rig`.

**T4 — what the still-included slab does to the delivered cape metrics
(recorded, not applied):**

| metric (shells 1-32, m_rig) | delivered | slab rows removed | shift |
|---|---|---|---|
| eps, 3 T_shed | 1.074 | 1.070 | -0.4% |
| amp, 3 T_shed | 0.916 | 0.898 | -2.0% |
| eps, 11 T_shed | 1.447 | 1.362 | -5.9% |
| amp, 11 T_shed | 1.222 | 1.114 | -8.8% |

LES and SMAG move <0.6% under the same removal — the sensitivity is the
arm's defect, not the population.

Rebuilt deliverable: `Final_rollout_constant_results/FPCape/` sets
01/02/04/05 + fieldplots + `favorite_plots/` (Fpc_cst layout: priori/,
posteriori/{field_plots, mean_stats}), 12 named figures + the 3 and
11 T_shed field rows, nothing missing.

## 4. Can it be fixed at source?

Yes — and it effectively already is. Adding the withheld term to the
injection (`inj = Pi_jac + commut_brink + commut_bc`) costs one extra fine
patch evaluation and one filter transform per step (both already computed in
the rig's verify path; marginal against the fine twin step), but since
mean-advection and Jacobian-order cancel on cape, that arm IS the `commut`
arm — which has already been run 11 T_shed on this rig and holds the wall
rows to machine precision. So the choices are: (a) present cape's `commut`
run wherever a wall-correct analytic-closure leg is wanted — zero new
compute; (b) re-integrate `sgs_brink + commut_bc` — a full 554,634-step
lockstep rollout that would duplicate `commut` by construction; or (c) for a
real network closure, the BC/sponge commutator must be part of the learning
target near the wall: the current Pi_FF target is the sub-grid Jacobian term
and simply does not contain `commut_bc`, and `m_train` holds only 335 px in
rows 0-1 (and 0 px in the image rows 251-255, which are therefore
uncorrectable by any trained closure by construction). Nothing was re-run now:
jobs 1850877 (submarine) and 1851165 (OOD cape, same `sgs_brink` arm — it
will carry the same sheet and the same display rule) are integrating,
untouched.

*Consistency check (L003): T1 row-0 values reproduce the campaign's prior
measurement (+4.48/+0.58/-0.07/-0.09) exactly from an independent re-read of
the bundles; r.m.s. 6.50/4.23 likewise. One prior pair could not be
reproduced under any stated operator (image rows "+7.61 / +1.95"); T3 above
supersedes it with the operator and population stated.*
