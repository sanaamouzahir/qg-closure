"""
Input-space window summaries s(omega_bar) for the OOD density gate
(UQ replacement METHOD 3, Sanaa program 2026-08-11).

Every feature is computable from the COARSE STATE + static geometry +
manifest schedules alone -- deployable on a rollout, where no truth Pi
exists. This is the point of the method: the signal must not route
through frozen CNN features (the Stage-0 null) nor through quantities a
rollout cannot provide. An OPTIONAL truth-transfer pair (with_pi) exists
for a-priori studies only; fit and score must agree on it (recorded in
the gate artifact, enforced at score time).

POPULATIONS (L001) -- stated once here, referenced by every consumer:
* pixel statistics: the training valid mask (RunData.valid = ~strip &
  sdf>=0 -- obstacle interior, sponge and the upstream cut excluded),
  intersected with the sdf split for the conditional moments.
* spectra: full-frame FFT of the VALID-ZEROED normalized vorticity
  (invalid pixels set to 0). Windowing convention (L013): valid-zeroing
  before the FFT convolves the spectrum with the mask kernel; the band
  quantities here are broad-band (slope over a decade, band fractions),
  the SAME convention is used at fit and at score, and the density model
  sees only differences ACROSS windows -- the fixed mask's leakage is
  common mode. Stated, not assumed immaterial for any other use.
* schedule features (zeta, zeta_dot, U): frame scalars from the manifest
  tables, the same objects training conditioned on.

Feature vector (names returned alongside; index-k units where noted):
  slope_closure    log-log slope of the ring enstrophy spectrum Z(k_idx)
                   over the closure band k_idx in [k_boxcut+1, min(N//3,80)]
                   (above the v4 target box cut, below the dealias band)
  logZ_total       log10 total enstrophy of the valid-zeroed field
  frac_closure     band enstrophy fraction, closure band / total
  frac_lowk        band enstrophy fraction, |k_idx| < k_boxcut box / total
  om_{mean,std,skew,kurt}_{near,far}
                   vorticity* moments conditional on sdf: near = valid &
                   sdf <= eval_split_D * D, far = valid & sdf > that
                   (the track's near/far convention)
  u_std, v_std     normalized velocity std over valid
  zeta, zeta_dot   the conditioning pair (Re(t) summary)
  U                inflow speed at the frame
  [Zpos, Zneg]     OPTIONAL (with_pi): one-sided transfer intensities
                   <max(om* Pi*, 0)> and <max(-om* Pi*, 0)> over valid --
                   a-priori only.
"""

import numpy as np

from dataset_piff import _f


def feature_names(with_pi=False):
    names = ['slope_closure', 'logZ_total', 'frac_closure', 'frac_lowk']
    for reg in ('near', 'far'):
        names += [f'om_{m}_{reg}' for m in ('mean', 'std', 'skew', 'kurt')]
    names += ['u_std', 'v_std', 'zeta', 'zeta_dot', 'U']
    if with_pi:
        names += ['Zpos', 'Zneg']
    return names


def _moments(a):
    """mean, std, skew, excess kurtosis (f64; population moments)."""
    a = a.astype(np.float64)
    mu = a.mean()
    d = a - mu
    v = (d * d).mean()
    s = np.sqrt(v)
    if s <= 0:
        return float(mu), 0.0, 0.0, 0.0
    return (float(mu), float(s), float((d ** 3).mean() / s ** 3),
            float((d ** 4).mean() / v ** 2 - 3.0))


def _spectral_feats(r, om, valid, conf):
    """The 4 FULL-FRAME spectral summaries [slope_closure, logZ_total,
    frac_closure, frac_lowk] on the valid-zeroed field. ONE implementation
    (L004): frame_summary and the region-resolved frame_summary_region both
    call this -- the spectral state is a whole-flow quantity and cannot be
    computed per region without a windowing convention that would convolve
    each region's spectrum with a region-mask kernel far narrower than the
    domain (L013)."""
    dc = conf['data']
    omz = np.where(valid, om, 0.0)
    F = np.abs(np.fft.rfft2(omz)) ** 2  # population: valid-zeroed full frame (L001/L013, module docstring)
    ky = np.fft.fftfreq(r.Ny) * r.Ny
    kx = np.fft.rfftfreq(r.Nx) * r.Nx
    km = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    w2 = np.ones_like(F)
    w2[:, 1:] = 2.0                                   # rfft hermitian weight
    if r.Nx % 2 == 0:
        w2[:, -1] = 1.0
    kint = np.rint(km).astype(np.int64)
    nk = int(kint.max()) + 1
    Z = np.bincount(kint.ravel(), weights=(F * w2).ravel(), minlength=nk)
    boxcut = float(dc.get('target_lowk_boxcut', 0) or 0) or 5.0
    k_lo = int(boxcut) + 1
    k_hi = int(min(min(r.Ny, r.Nx) // 3, 80))
    if k_hi <= k_lo + 3:
        raise ValueError(f'{r.name}: closure band [{k_lo},{k_hi}] too '
                         f'narrow on this grid')
    ks = np.arange(k_lo, k_hi + 1)
    Zb = Z[k_lo:k_hi + 1]
    good = Zb > 0
    if good.sum() < 4:
        raise ValueError(f'{r.name}: empty closure-band spectrum')
    slope = float(np.polyfit(np.log(ks[good]), np.log(Zb[good]), 1)[0])
    z_tot = float(Z.sum())
    frac_closure = float(Zb.sum() / max(z_tot, 1e-300))
    frac_lowk = float(Z[:int(boxcut)].sum() / max(z_tot, 1e-300))
    return [slope, float(np.log10(max(z_tot, 1e-300))),
            frac_closure, frac_lowk]


def frame_summary(r, fi, conf, with_pi=False):
    """One frame's feature vector (np.float64, len(feature_names)).
    r = dataset_piff.RunData; fi = frame index. Populations per module
    docstring."""
    dc = conf['data']
    U = _f(r.U_snap[fi])
    om = r.omega[fi].astype(np.float64) * (r.D / U)      # omega*
    u = r.u[fi].astype(np.float64) / U
    v = r.v[fi].astype(np.float64) / U
    valid = r.valid

    # ---- spectra on the valid-zeroed field (convention above) ----------- #
    feats = list(_spectral_feats(r, om, valid, conf))

    # ---- sdf-conditional vorticity moments ------------------------------ #
    split = _f(dc.get('eval_split_D', 1.25)) * r.D
    near = valid & (r.sdf <= split)
    far = valid & (r.sdf > split)
    for m in (near, far):
        if not m.any():
            raise ValueError(f'{r.name}: empty sdf-conditional population')
        feats += list(_moments(om[m]))
    feats += [float(u[valid].std()), float(v[valid].std()),
              float(r.zeta_snap[fi]), float(r.zeta_dot_snap[fi]), float(U)]

    if with_pi:
        pi = r.pi[fi].astype(np.float64) * (r.D * r.D / (U * U))
        t = om[valid] * pi[valid]
        feats += [float(np.maximum(t, 0.0).mean()),
                  float(np.maximum(-t, 0.0).mean())]
    return np.asarray(feats, dtype=np.float64)


def window_summaries(r, frames, conf, window_frames=1, with_pi=False,
                     summary_fn=None):
    """Aggregate per-frame vectors into windows of `window_frames`
    consecutive frames (median over the window -- robust to a single
    odd frame). Returns (X (n_win, d), win_meta list of dicts).

    summary_fn(r, fi, conf) -> flat per-frame vector; default = the gate's
    frame_summary. The REGION-resolved context block passes
    frame_summary_region here so the chunking/median machinery is ONE
    implementation (L004), never a second copy."""
    if summary_fn is None:
        def summary_fn(rr, fi, cc):
            return frame_summary(rr, fi, cc, with_pi)
    frames = list(frames)
    rows, meta = [], []
    for i0 in range(0, len(frames), window_frames):
        chunk = frames[i0:i0 + window_frames]
        V = np.stack([summary_fn(r, int(fi), conf) for fi in chunk])
        rows.append(np.median(V, axis=0))
        meta.append({'member': r.name, 'frames': [int(f) for f in chunk],
                     't_lo': float(r.times[chunk[0]]),
                     't_hi': float(r.times[chunk[-1]])})
    return np.stack(rows), meta


# ---------------------------------------------------------------------- #
#  REGION-RESOLVED summaries (Sanaa next-gen residual GP, 2026-08-17)    #
# ---------------------------------------------------------------------- #

N_REGIONS = 3          # body / formation / rest -- the sigma_loc partition


def region_feature_names():
    """Axis names of ONE region row of the region-resolved context block:

        [4 GLOBAL spectral | 6 REGIONAL moment/std summaries]

    Decision (a) of the region-resolved design: the spectral summaries
    (slope_closure, logZ_total, frac_closure, frac_lowk) stay GLOBAL --
    full-frame FFT quantities; computing them per region needs a windowing
    convention that convolves each region's spectrum with a mask kernel far
    narrower than the domain (L013), and the spectral state is genuinely a
    whole-flow property. They repeat identically in all three region rows
    of a window.

    The om_{mean,std,skew,kurt}_{near,far} pairs of the gate COLLAPSE to
    om_{mean,std,skew,kurt} of the pixel's own region: the near/far sdf
    split was a crude 2-region version of exactly this partition. u_std,
    v_std likewise become per-region."""
    return list(feature_names(with_pi=False)[:4]) + \
        [f'om_{m}' for m in ('mean', 'std', 'skew', 'kurt')] + \
        ['u_std', 'v_std']


def frame_summary_region(r, fi, conf):
    """Region-resolved per-frame summary, FLAT layout (np.float64, 22):

        [spec(4) | region0 block(6) | region1 block(6) | region2 block(6)]

    spec = _spectral_feats on the valid-zeroed FULL frame (global -- same
    code path as the gate's frame_summary, L004). Region block k =
    [om_mean, om_std, om_skew, om_kurt, u_std, v_std] over THAT REGION'S
    fluid pixels only: valid & (r.region == k), the sigma_loc partition
    plane. An empty region population is a hard error (L016)."""
    if getattr(r, 'region', None) is None:
        raise ValueError(f'{r.name}: no region plane -- region-resolved '
                         f'summaries need the sigma_loc partition '
                         f'(model.use_region_sigma/use_region_input)')
    U = _f(r.U_snap[fi])
    om = r.omega[fi].astype(np.float64) * (r.D / U)      # omega*
    u = r.u[fi].astype(np.float64) / U
    v = r.v[fi].astype(np.float64) / U
    valid = r.valid
    feats = list(_spectral_feats(r, om, valid, conf))
    for k in range(N_REGIONS):
        m = valid & (np.asarray(r.region) == k)
        if not m.any():
            raise ValueError(f'{r.name}: region {k} has no valid pixels -- '
                             f'its summary row is not computable')
        feats += list(_moments(om[m]))
        feats += [float(u[m].std()), float(v[m].std())]
    return np.asarray(feats, dtype=np.float64)
