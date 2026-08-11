"""
Geometry-derived CNN input channels — ONE builder for training AND inference
(Sanaa one-model-for-all-geometries design, 2026-08-11; survey
docs/OBSTACLE_ENCODING_2026-08-11.md).

Five static planes per run, all full-frame (population, L001: same full-frame,
cell-centered convention as the run's sdf/sdf_star; the loss mask — not these
inputs — excludes body/sponge/upstream pixels, per spec S1.5 "inputs are never
zeroed"):

  0 nhat_x, 1 nhat_y — wall-normal unit vector grad(sdf)/|grad(sdf)| from the
      UNCLIPPED physical-units sdf (the clipped sdf* is flat beyond clipD, so
      differentiating it through learned filters yields zero gradients there
      — the stated reason these channels are explicit). Set to 0 where
      |grad sdf| is degenerate (medial axis / deep-inside skeleton), via the
      compute_normal_vectors finite-guard pattern (solver_patches
      obstacle.py:32-48) written with np.isfinite (L016: never truthiness on
      possibly-nan floats).
  2 kappa channel — boundary curvature kappa = div(nhat), nondimensionalized
      kappa* = kappa*D, clipped to +/- kappa_clip and normalized by the clip
      (the sdf_star convention: clip then divide by the clip), so the channel
      is in [-1, 1]. kappa diverges on the medial axis (skeleton) of the
      distance function — the clip is the documented regularization. The clip
      value comes from the CONF (model.geom_kappa_clip), never hardcoded here.
      Sign: sdf increases outward => nhat points away from the body => convex
      walls have kappa* > 0 (cylinder wall: kappa* = D/r = +2; verified in
      tests_geom_channels.py, measured 2.02 on the synthetic disk).
  3 chi_obs_bar — the smeared coarse obstacle mask, fed RAW in [0, 1]: it IS
      the Brinkman penalty weight (obstacle.py:53-70 damps chi*(u - u_body)),
      so its value is a units contract (L002) — no renormalization. It also
      carries sub-filter shape (curvature-dependent deviation from the erfc
      wall profile) that the sdf cannot reconstruct.
  4 sponge-distance — sdf_sp* = clip(d(x, Omega_sp), 0, clipD)/clipD in
      [0, 1], Omega_sp = {chi_sponge_bar > 0.05} (the measured-support
      threshold of make_dataset_manifest.py:214 — same convention, one
      number). Same clip constant clipD = sdf_clip_D * D as the body sdf*.
      Encodes "wall-mounted": the cape's body touches the damped boundary, so
      it reads small values near its base where cylinder/sub read ~1.
      BY DESIGN the y-seam rows' anomalous chi_sponge_bar values (the coarse/
      filtered sponge-support mismatch at the periodic seam, survey §3) flow
      into this channel: the y-seam penalty climate becomes VISIBLE to the
      model instead of a mystery it must absorb.

Numerics: gradients are np.gradient central differences with one-sided domain
edges — deliberately NON-periodic, matching the non-periodic
scipy.distance_transform_edt that built the sdf (a periodic difference at the
seam would differentiate across the EDT's non-periodic branch cut). Compute
float64, cache/serve float32 on disk (the sanctioned spatial-track precision).

Accuracy character, MEASURED on the synthetic analytic disk
(tests_geom_channels.py, 2026-08-11 — L014 fact + verification):
  - nhat: matches the radial normal to the EDT lattice-quantization envelope
    (vector-error median 3.1e-2 ~ 1.8 deg, max 0.19, over 0.3D < sdf < 1.2D).
  - kappa: quantitatively valid in the WALL BAND (measured median 1.74 at
    0 < sdf <= 1.5 dx vs the analytic D/(r+s) band value 1.85; ideal wall
    value D/r = 2). Away from the wall the EDT's scalloped level sets (arcs
    around discrete boundary pixels) bias the estimator above the smooth
    offset law (annulus medians up to ~1.45x D/(r+s) at s = 0.5 D) with
    pointwise lattice noise ~ +-0.7 (~6% of the +-12 clip range). The
    channel is therefore a NEAR-WALL shape descriptor; its mid-field values
    are shape-indicative, not quantitative curvature.

Caching: per run+variant .npz next to the existing SDF cache, with the
build parameters stored and VALIDATED on load — a conf change (kappa_clip,
sdf_clip_D) rebuilds instead of serving stale planes.

Import discipline: this module is imported by BOTH dataset_piff.py (training)
and closure_forcing.py (inference) — parity by code reuse (L004), never two
implementations.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt

# Measured-support threshold for the sponge zones — the SAME number
# make_dataset_manifest.py:214 uses to report the filtered sponge support
# (verified by reading that file, 2026-08-11; L014: fact + how verified).
SPONGE_SUPPORT_THRESH = 0.05

# |grad sdf| below this is treated as degenerate (nhat = 0). A true distance
# function has |grad| = 1 a.e.; central differences straddling a medial-axis
# ridge cancel toward 0. Verified on the synthetic disk (tests_geom_channels):
# interior gmag drops to ~0 at the center/skeleton, wall band stays ~1.0, and
# no wall-band pixel is masked at 0.5.
GRAD_DEGENERATE_MIN = 0.5

GEOM_CHANNEL_NAMES = ('nhat_x', 'nhat_y', 'kappa_star_over_clip',
                      'chi_obs_bar', 'sponge_dist_star')


def normals_and_curvature(sdf, dx, dy, D, kappa_clip):
    """(nhat_x, nhat_y, kappa_channel) from the UNCLIPPED physical-units sdf.

    kappa_channel = clip(div(nhat)*D, +/-kappa_clip)/kappa_clip in [-1, 1].
    Returns float64 (Ny, Nx) each; caller casts to storage dtype.
    """
    sdf = np.asarray(sdf, dtype=np.float64)
    kappa_clip = float(kappa_clip)
    if not (np.isfinite(kappa_clip) and kappa_clip > 0.0):
        raise ValueError(f"geom_kappa_clip={kappa_clip}: need a finite "
                         f"positive clip (stated in the conf)")
    # np.gradient axis order: axis 0 = y, axis 1 = x (spacing dy then dx)
    gy, gx = np.gradient(sdf, dy, dx)
    gmag = np.sqrt(gx * gx + gy * gy)
    with np.errstate(divide='ignore', invalid='ignore'):
        nx = gx / gmag
        ny = gy / gmag
    # finite-guard pattern of solver_patches obstacle.py compute_normal_vectors
    # (lines 32-48), with explicit isfinite (L016) + the degenerate-slope mask
    bad = (~np.isfinite(nx)) | (~np.isfinite(ny)) \
        | (gmag < GRAD_DEGENERATE_MIN)
    nx = np.where(bad, 0.0, nx)
    ny = np.where(bad, 0.0, ny)
    # curvature of the level sets: kappa = div(nhat). Diverges on the medial
    # axis; the guarded zeros above add O(1/dx) jumps exactly there — both
    # land in the clip, which is the documented regularization.
    dny_dy, _ = np.gradient(ny, dy, dx)
    _, dnx_dx = np.gradient(nx, dy, dx)
    kappa_star = (dnx_dx + dny_dy) * float(D)
    kch = np.clip(kappa_star, -kappa_clip, kappa_clip) / kappa_clip
    return nx, ny, kch


def sponge_distance(chi_sponge, dx, dy, D, sdf_clip_D,
                    thresh=SPONGE_SUPPORT_THRESH):
    """Distance-to-boundary-treatment channel: clip(d(x, Omega_sp), 0,
    clipD)/clipD in [0, 1], Omega_sp = {chi_sponge_bar > thresh}, clipD =
    sdf_clip_D * D (the SAME c as the body sdf* clip). float64 out.

    Hard-fails on an empty sponge support (L026: a guard never defaults to
    pass) — every member of this ensemble has sponge strips; an empty support
    means the wrong chi_sponge_bar was passed, and fabricating "far from
    sponge everywhere" would silently misrepresent the penalty climate.
    """
    sp = np.asarray(chi_sponge, dtype=np.float64) > float(thresh)
    if not sp.any():
        raise ValueError("sponge support empty at threshold "
                         f"{thresh} — wrong chi_sponge_bar?")
    clipD = float(sdf_clip_D) * float(D)
    d = distance_transform_edt(~sp, sampling=(float(dy), float(dx)))
    return np.clip(d, 0.0, clipD) / clipD


def build_geom_channels(sdf, chi_obs, chi_sponge, dx, dy, D,
                        sdf_clip_D, kappa_clip):
    """The five planes, order GEOM_CHANNEL_NAMES, float32 (5, Ny, Nx)."""
    nx, ny, kch = normals_and_curvature(sdf, dx, dy, D, kappa_clip)
    chi = np.asarray(chi_obs, dtype=np.float64)   # raw [0,1], L002 (no rescale)
    dsp = sponge_distance(chi_sponge, dx, dy, D, sdf_clip_D)
    return np.stack([nx, ny, kch, chi, dsp]).astype(np.float32)


def load_or_build_cached(cache_path, sdf, chi_obs, chi_sponge, dx, dy, D,
                         sdf_clip_D, kappa_clip):
    """Per-run+variant cache next to the SDF cache. The build parameters are
    stored in the .npz and validated on load; any mismatch (conf changed the
    kappa clip / sdf clip) rebuilds and rewrites — stale planes are never
    served. float32 on disk."""
    params = np.array([float(D), float(sdf_clip_D), float(kappa_clip),
                       float(SPONGE_SUPPORT_THRESH),
                       float(GRAD_DEGENERATE_MIN)], dtype=np.float64)
    if cache_path.exists():
        z = np.load(cache_path)
        if ('geom' in z.files and 'params' in z.files
                and z['geom'].shape == (5,) + np.asarray(sdf).shape
                and np.array_equal(z['params'], params)):
            return z['geom']
        print(f"[geom] {cache_path.name}: stale (shape/params changed) — "
              f"rebuilding", flush=True)
    geom = build_geom_channels(sdf, chi_obs, chi_sponge, dx, dy, D,
                               sdf_clip_D, kappa_clip)
    np.savez(cache_path, geom=geom, params=params,
             channel_names=np.array(GEOM_CHANNEL_NAMES))
    return geom
