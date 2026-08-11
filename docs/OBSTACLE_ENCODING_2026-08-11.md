# Obstacle, distance, Brinkman & sponge encoding — code survey (2026-08-11)

Purpose: the mechanics needed to judge whether ONE closure model can serve all
three geometries (FPC cylinder, FPCape cape, FPSub submarine-sail) with the
obstacle entering only through mask/distance fields. Compiled from a full code
sweep (file:line refs below); assessment at the end.

## 1. How obstacles are defined

**Cylinder (FPC).** Analytic, every solver step, on the FINE grid:
chi = 1 where sqrt((x-x_c)^2+(y-y_c)^2) < r, soft boundary chi = 0.5 in a
~1e-3 band, then 3x3 binomial smoothing (/16).
`solver_patches/src/qg/_input/sources/mask.py:40-66`,
`solver_patches/src/qg/solver/opt/operator/obstacle.py:7-27`.
Scenario values: r = pi/5 => D = 2r = 1.2566, center (0.25 Lx, 0.5 Ly),
domain 8pi x 8pi, cell-centered linspace grid (not staggered).

**Cape (FPCape).** Parametric wall-mounted shape: length scale x_scale = 1.0
(the canonical D), tip height y_scale = 4.0 above y = 0, x_c = 0.2 Lx,
compact x-support 2.0 (`flow_past_cape.yaml:43-50`). No live mask in the
deployed solver-patch tree: coarse chi comes from the stored filtered-fine
`chi_obs_bar` produced at dataset build.
Caveat (`make_dataset_manifest.py:336-346`): cape manifests normalize zeta via
the CYLINDER Re table (D_cyl = 1.2566), so Re_cape = table_Re / 1.2566.

**Submarine (FPSub-sail).** Full DARPA SUBOFF AFF-2 silhouette
(`solver_patches_sub/suboff2d_sail.py:63-129`): piecewise analytic hull
(elliptic bow / parallel midbody / 6th-order afterbody / parabolic cap,
L/D = 8.575 in model feet) + rectangular sail planform (chord x in
[3.033, 4.241] ft, top edge 1.508 ft off-axis). Configured: x_nose = 0.1 Lx,
y_center = 0.5 Ly, hull_height = D = 1.2566 (chosen to match the cylinder D),
soft-boundary tolerance 1e-3. Mask built analytically at fine resolution
during the run (`suboff2d_sail.py:121-125`).

**Coarse chi, all geometries** = filtered fine chi through the exact LES
filter (Gaussian + sharp cutoff + avg-pool), never rebuilt analytically on
the coarse grid. Validated: stored chi_obs_bar vs G[chi_fine] recompute
max diff < 1e-6 (`proto_sdf_masks.py:115-172`).

## 2. How distance is encoded

One mechanism: **signed distance from the chi > 0.5 contour** via Euclidean
distance transform (`dataset_piff.py:84-92`) — negative inside, positive
outside, physical units (dx, dy applied), cached per run+variant. Then
clipped and normalized: sdf* = clip(sdf, +/- clipD)/clipD with
clipD = 2.0 D by default => sdf* in [-1, 1].

Where it enters the model:
- **Channel 4 of the CNN input** [omega*, u*, v*, sdf*] (`model_piff.py:30`)
  — the obstacle reaches the network ONLY through this channel.
- Wall gate (if enabled): grad/lap feature planes multiplied by
  exp(-max(sdf,0)/D) BEFORE scaling (`dataset_piff.py:222-269`; replicated at
  inference `closure_forcing.py:463-465`).
- Region-0 sigma_loc binning coordinate: clip(sdf, 0, clipD)/clipD
  (`dataset_piff.py:286-326`); regions 1/2 bin by streamwise x instead.
- Multitask split (if enabled): near/far task boundary at sdf = 1.25 D.
- No x/y coordinates are ever fed to any model; locality is only the CNN
  receptive field.

## 3. Brinkman & sponge

**Penalty form** (`obstacle.py:53-70`): curl of a velocity deficit,
-grad x (chi (u - u_body) / eta), eta = penalty_factor * dt, assembled in
spectral space and entering the vorticity RHS through Operator.source(),
which applies the coarse dealias to the summed sources (L007 pattern).
Penalty factors: cylinder 1.25*dt (bluff), cape 1.025*dt (streamlined);
sub expected cape-like.

**Per-arm force/penalty structure:**
- DNS: fine chi/eta Brinkman on its own state.
- Coarse arms (Hou-Li, SMAG): their own coarse penalisation on their own
  damped states.
- sgs_brink (LES-CNN token, lockstep): injects the Brinkman commutator
  G[brink_fine] - dealias_c(brink_coarse) plus Pi_jac, and DELIBERATELY
  withholds the BC/sponge commutator (`nr_perfect_run.py` ~1500-1512) — the
  documented cause of the cape wall sheet.

**Sponge:** ramped damping strips (outlet x-strip, top/bottom y-strips;
widths per scenario: 0.025 cylinder, 0.1 cape), strength = factor*dt, stored
as chi_sponge_bar in datasets, measured support detected at > 0.05.
Known y-seam asymmetry for wall-mounted bodies: the coarse sponge patch is
identically zero on the periodic y-seam rows while the filtered fine patch
is not (the Gaussian wraps the seam; the same wrap makes coarse chi read
0.514 at row 0). This is baked into stored chi_sponge_bar — uncorrected,
only excluded via the valid mask (chi_sponge <= 1e-2) in losses/metrics.
Full mechanism + display treatment: docs/BRINKMAN_AND_SPONGE_2026-08-10.md §4
and CONVENTIONS §15.

## 4. Shared vs per-geometry in the ML pipeline

Already geometry-agnostic: the CNN architecture (same FiLM CNN, RF 13,
periodic padding), the GP/ensemble heads, the nondimensionalization
(omega* = omega D/U, u* = u/U, pi* = pi D^2/U^2 — same formulas, per-run D
and per-frame U), the loss masking logic, and the zeta FiLM coordinate.

Baked per-geometry (the silent-breakage list for a joint training):

1. **D is inconsistent** — cape D = 1.0 vs 1.2566 elsewhere, and D sets the
   scale of sdf*, the wall gate, region bounds, wake windows, and omega*.
   Same physical distance => different sdf* per geometry.
2. **zeta is cylinder-convention** — the Re table normalizes with D_cyl, so
   zeta means slightly different physics on the cape. (The 2026-08-11
   Re_snap fixes make the FPSub labels honest; the convention itself is
   still cylinder-anchored.)
3. **Region/wake windows assume a centered wake** — shared region_x_bounds
   ([-1.5, 1.5, 6.0] D) and |y - y_c| < 3D wake window put the formation
   zone at different physical stations per geometry and clip one side of
   wall-mounted wakes. Config, not learned.
4. **y-seam sponge corruption is geometry-specific** — wall-mounted members
   carry it, the cylinder does not: two different "penalty climates" under
   identical sdf values unless corrected at dataset build.
5. Per-run artifacts (sigma_loc tables, filter-variant files, manifests,
   upstream-reflection cuts) are loaded per member — compatible across
   geometries only if the conventions above are unified first.

Note on staleness: the survey read the scale-4 piff track for the GP head
(17-20 dims) and "no submarine model" — the CURRENT track is the 8-scale
noreflection one (36-dim heads; sub CNN nr_sub_v4 exists). The encoding
mechanics are identical on both tracks.

## Assessment (one model, mask-encoded)

Feasible without any architecture change — the obstacle already enters only
through sdf* — but a naive joint training would be corrupted by items 1-4
above. The required work is a data-convention pass, not a model redesign:

- unify/pre-normalize D handling (and consider D or D/L as an explicit
  conditioner alongside zeta);
- one honest zeta definition across geometries;
- geometry-relative region and wake definitions;
- correct (or explicitly mask) the y-seam sponge rows at dataset build.

Natural first experiment: leave-one-geometry-out training (e.g. train
cylinder + cape, evaluate submarine) — which doubles as the strongest OOD
test case for the anchored-ensemble UQ now training on ORCD.
