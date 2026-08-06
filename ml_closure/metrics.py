"""metrics.py -- THE tandem metric definitions, single source (L009).

Every consumer (tandem arms, twin, mask A/B, verdict, stats) imports these;
no private copies (the twin's un-zeroed `_lp` divergence, introduced by the
same commit that fixed the arms, is the incident behind this module).

METRIC_VERSION history:
  1  pre-ad6c1b6: k100 low-pass on un-zeroed fields (sponge leakage).
  2  ad6c1b6: arms valid-zeroed before FFT; twin missed (non-comparable).
  3  this module: one definition everywhere; anomaly (mean-centered)
     companions; radial band suite to Nyquist; fine early cadence helper;
     end-of-run row (a value labeled final is evaluated at the final state,
     L016).
  4  E(k) RULING (2026-08-05, this module): the sharp-window velocity
     energy spectrum is retired as a physical observable above k ~ 50;
     E_from_Z and an apodized companion are added, plus a mandatory
     identity-residual channel and the physical k axis. See
     "THE E(k) RULING" below. s_Z / s_E themselves are UNCHANGED
     bit-for-bit, so v3 and v4 sharp-window curves remain comparable;
     what is new is (a) additional channels, (b) the rule that no E(k)
     figure ships without its residual.

THE E(k) RULING (order 1, Sanaa 2026-08-05) -- why E(k) and Z(k) did not
satisfy Z = k_phys^2 E, and what replaces the broken estimator.

Symptom (reported by the paper-plot suite): Parseval closes on Z to 1.8e-16,
but Z(k)/(k_phys^2 E(k)) = 1 only below k ~ 30, falling to ~0.01 by k = 255.

Diagnosis, by controlled experiment (scratchpad diag_Ek.py / diag_Ek2.py,
2026-08-05; synthetic divergence-free field, N=512, L=8*pi, the production
valid-mask geometry, the identical accumulator code):
  * UNMASKED: Z/(k_phys^2 E) = 1 to within 5e-4 for every k in 20..255.
    The accumulator ARITHMETIC IS CORRECT -- fft2 convention, shell
    binning, u/v/omega definitions and normalization all verify. The
    "E construction unverified" flag is hereby cleared.
    (Residual at k < 5 is shell width, not error: a unit-width ring at
    k = 1 has <k^2>/k^2 = 1.44. Never read the identity below k ~ 5.)
  * SHARP-MASKED, same field: the identity breaks exactly as observed.
    Attribution against the true spectra (masked / area-fraction x true):
        k        20     50     80    120    200    255
        Z      1.15   0.88   0.98   1.08   0.99   1.01     <- clean
        E      1.15   1.48   2.49   4.02   9.18  17.11     <- inflated
    So Z is window-robust and E is NOT. The break is entirely E's.
  * Mechanism: masking does not commute with differentiation,
        d_x(v m) - d_y(u m) = omega m + (v d_x m - u d_y m),
    and the edge term is line-supported, hence broadband with power
    ~ k^-2. It contaminates both accumulators equally in absolute terms,
    but Z is compared against k^2 E, so the RELATIVE contamination of E is
    k^2 larger -- which is why the residual falls like 1/k^2.
  * Physics of why it is E and not Z: velocity is a NONLOCAL (Biot-Savart)
    function of omega and decays only as 1/r away from the wake, so the
    sharp window cuts it at a large amplitude; omega is compact and is
    already ~0 at the mask edge, so its window jump is small. The paper's
    E(k) tail above k ~ 50 was measuring the mask boundary, not the flow.

Ruling (what consumers must do):
  1. Z(k) from omega is the PRIMARY spectral observable. Window
     contamination measured at 0.88-1.17 with no trend to Nyquist.
  2. E_from_Z(k) = Z(k) / k_phys^2 is the DEFAULT reported energy
     spectrum. It is identity-consistent by construction and inherits
     only Z's (small, trendless) window error. This is also what
     refilter_specg/render_plots_specg already do for T_E.
  3. E_apod(k), from a Hann-tapered window, is the INDEPENDENT check.
     Measured in the same control: with a taper of 8 cells (= 0.3 D at
     512^2) the identity is restored to r = 0.81 / 0.98 / 0.97 / 1.00 at
     k = 50 / 120 / 200 / 255 and E_apod is within 1-6% of the true
     spectrum. The E_from_Z vs E_apod gap is the honest error bar on E.
  4. The raw sharp-window s_E is RETAINED (byte-unchanged) but is a
     diagnostic channel only. Any figure plotting it must plot the
     residual r(k) = Z/(k_phys^2 E) beside it and mark the wavenumber
     where r leaves [0.8, 1.25]. spectral_identity_residual() computes it;
     no E(k) figure ships without it.
  5. Physical k always (L019): k_phys = 2*pi*k_idx/L. At L = 8*pi the
     index/physical confusion is a factor 16 in k^2 -- large enough on its
     own to fake an identity break.

L009 note: this change is ADDITIVE to the stored keys. s_Z/s_E arithmetic
is untouched, so no existing overlay is invalidated and none needs
regenerating; but any figure that plots E(k) must move to E_from_Z (rule 2)
and that figure IS regenerated. Producers to keep in sync when this
definition changes: ml_closure/tandem_true_closure.py (s_Z/s_E),
ml_closure/nr_perfect_run.py (s_Zk/s_Ek), ml_closure/nr_decorr_coarse.py
(Zk_arm/Zk_tru), ml_closure/rollout_piff.py (Ek/Zk -- NOTE it bins with
floor() not rint() and divides by INDEX k^2, an L019 defect flagged
2026-08-05, not fixed here), analysis/paper_plots/pp_data.py (consumer).

Windowing convention (L013, stated not assumed): every spectral companion
zeros the field outside the valid mask BEFORE the global fft2. The sharp
window's spectral tail is broadband; its materiality was measured against
the none-arm control (band enstrophy ratio decays to 2.8e-19, 2026-08-04)
and is immaterial at these amplitudes. Band metrics therefore measure the
band content OF THE VALID-WINDOWED FIELD. Population: the valid mask, for
numerators, denominators, and band contents alike (L001).

Radial-k glossary (convention doc): axis Nyquist = N/2 (256 at N=512);
radial corner max = N/2*sqrt(2) (362.04); solver dealias cut k_dealias
~ 240.4 RADIAL (2/3 of the corner). All BAND_EDGES below are radial |k|.
The top band's lower edge snaps to the solver's actual k_dealias so it is
exactly the closure-injected, nonlinearly-inert band.
"""
import numpy as np
import torch

METRIC_VERSION = 4

# Identity-residual acceptance band. Outside this, E(k) from the velocity
# transform is not a physical observable (see THE E(k) RULING).
IDENTITY_BAND = (0.80, 1.25)
# Default apodization width in cylinder diameters. 0.3 D = 7.7 cells at
# 512^2 with D = 2*pi/5 on L = 8*pi, i.e. the 8-cell taper measured in the
# 2026-08-05 control. Expressed in D (not cells) so that the B10
# grid-resolution comparison tapers the SAME physical region at every N.
TAPER_D = 0.3

# (key, lo, hi); hi=None -> to the radial corner; lo=None -> low-pass
BAND_SPECS = (('k25', None, 25.0),
              ('k50', None, 50.0),
              ('k100', None, 100.0),
              ('k100_240', 100.0, 'DEALIAS'),
              ('k240_nyq', 'DEALIAS', None))


def kmag_full(n, device):
    """Radial |k| on the full fft2 grid (n, n), integer wavenumbers."""
    ky = torch.fft.fftfreq(n, device=device) * n
    return torch.sqrt(ky[:, None] ** 2 + ky[None, :] ** 2)


def band_masks(n, device, k_dealias):
    """key -> bool (n, n) mask per BAND_SPECS; 'DEALIAS' edges use the
    solver's actual radial dealias cut (so k240_nyq == the injected band
    exactly, byte-consistent with the old corr_band/zb_ratio columns)."""
    km = kmag_full(n, device)

    def edge(e):
        return float(k_dealias) if e == 'DEALIAS' else e

    out = {}
    for key, lo, hi in BAND_SPECS:
        lo_v, hi_v = (None if lo is None else edge(lo),
                      None if hi is None else edge(hi))
        m = torch.ones_like(km, dtype=torch.bool)
        if lo_v is not None:
            m &= km > lo_v
        if hi_v is not None:
            m &= km <= hi_v
        out[key] = m
    return out


def corr_rel(a2d, b2d, valid, centered=False):
    """Uncentered cosine + rel-L2 on the valid population; centered=True
    subtracts each field's valid-population mean first (anomaly metric --
    kills the persistent-structure knee, A3). b is the truth side (rel
    denominator)."""
    a = a2d[valid].double()
    b = b2d[valid].double()
    if centered:
        a = a - a.mean()
        b = b - b.mean()
    corr = float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))
    rel = float((a - b).norm() / b.norm().clamp_min(1e-30))
    return corr, rel


def windowed_bandpass(f2d, valid, mask):
    """Zero outside valid support, then band-pass on the full fft2 grid
    (the stated L013 windowing convention)."""
    f2d = torch.where(valid, f2d, torch.zeros_like(f2d))
    return torch.fft.ifft2(torch.fft.fft2(f2d) * mask).real


def metric_row(a2d, b2d, valid, masks):
    """The full per-sample metric row. a = evolving/perturbed field,
    b = truth/reference field (rel denominators). Keys:
      corr, rel                    uncentered, raw fields
      corr_anom, rel_anom          mean-centered companions
      corr_<band>, rel_<band>      per radial band (valid-windowed)
      zb_<band>                    band enstrophy ratio a/b
      corr_k100, rel_k100          preserved legacy names (== k100 band)
      corr_band, zb_ratio          preserved legacy names (== k240_nyq)
      metric_version
    """
    row = {}
    row['corr'], row['rel'] = corr_rel(a2d, b2d, valid)
    row['corr_anom'], row['rel_anom'] = corr_rel(a2d, b2d, valid,
                                                 centered=True)
    a_tot2 = a2d[valid].double().pow(2).sum().clamp_min(1e-30)
    for key, m in masks.items():
        ab = windowed_bandpass(a2d, valid, m)
        bb = windowed_bandpass(b2d, valid, m)
        c, r = corr_rel(ab, bb, valid)
        row[f'corr_{key}'] = c
        row[f'rel_{key}'] = r
        ab2 = ab[valid].double().pow(2).sum()
        row[f'zb_{key}'] = float(
            ab2 / bb[valid].double().pow(2).sum().clamp_min(1e-30))
        # bandfrac: ABSOLUTE band share of the a-field's power -- the
        # L005 guard for zb. The 2026-08-04 probe showed zb ~ 2e4 was a
        # floor-over-floor ratio (state band at drive equilibrium ~1e-9
        # of total vs the truth's G-tail floor); bandfrac states the
        # numerator's physical size so an empty band can never read as
        # "2e4x accumulation" again.
        row[f'bandfrac_{key}'] = float(ab2 / a_tot2)
    # legacy column names so existing readers keep working (same numbers,
    # unified definition; corr_k100/rel_k100 already emitted by the k100
    # band key)
    row['corr_band'] = row['corr_k240_nyq']
    row['zb_ratio'] = row['zb_k240_nyq']
    row['metric_version'] = METRIC_VERSION
    return row


def k_dealias_of(derivative, n, device, ctype=torch.complex128):
    """Radial dealias cut extracted from the SOLVER'S OWN mask (never a
    hardcoded 2/3 rule): max |k| surviving derivative.dealias on a ones
    field in the rfft2 half-spectrum layout (n, n//2+1)."""
    ones = torch.ones((1, n, n // 2 + 1), dtype=ctype, device=device)
    kept = derivative.dealias(ones)[0].abs() > 0.5
    ky = torch.fft.fftfreq(n, device=device) * n
    kx = torch.fft.rfftfreq(n, device=device) * n
    km = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    return float(km[kept].max())


# ====================================================================== #
# Spectral single source (L009) -- shells, physical k, apodization, and
# the mandatory E/Z identity residual. See THE E(k) RULING at the top.
# ====================================================================== #

def shell_index_fft2(n, device):
    """Full-plane fft2 radial shell map, the tandem convention: rounded
    integer |k| index, corner modes CLAMPED into the last shell
    (nsh-1 = n//2). Returns (flat shell index, nsh, shell_count).

    The clamp means shell nsh-1 is a corner dump, not a ring: every
    consumer drops it (Case.shell does `[:-1]`). Kept for byte-continuity
    with every stored s_Z/s_E to date."""
    ky = torch.fft.fftfreq(n, device=device) * n
    sh = torch.round(torch.sqrt(ky[:, None] ** 2 + ky[None, :] ** 2)).long()
    nsh = n // 2 + 1
    sh = torch.clamp(sh, max=nsh - 1).flatten()
    cnt = torch.bincount(sh, minlength=nsh)[:nsh].cpu().numpy()
    return sh, nsh, cnt


def k_phys_shell(nsh, L_dom):
    """Physical wavenumber of each shell: k_phys = 2*pi*k_idx/L (L019).
    Store this with every spectrum; the index axis alone is a factor
    (L/2pi)^2 = 16 error in k^2 at L = 8*pi."""
    return 2.0 * np.pi * np.arange(nsh) / float(L_dom)


def _erode4(m):
    """4-neighbour binary erosion; outside the array counts as invalid."""
    p = np.zeros((m.shape[0] + 2, m.shape[1] + 2), dtype=bool)
    p[1:-1, 1:-1] = m
    return (p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1]
            & p[1:-1, :-2] & p[1:-1, 2:])


def taper_window(valid, width_cells):
    """Hann ramp rising from 0 at the valid-region boundary to 1 at
    `width_cells` cells inside it -- the apodized companion population.

    Implemented with repeated erosion rather than an exact EDT: scipy is
    not a dependency of this repo and the ramp only needs a monotone
    distance proxy. Cost is O(width * N^2), computed ONCE per run.

    Returns float64 (Ny, Nx) in [0, 1], supported inside `valid`.
    Normalization for any Parseval-style use is mean(w^2), returned by
    the caller as `taper_w2` -- NOT the area fraction."""
    valid = np.asarray(valid, dtype=bool)
    w = int(max(1, round(width_cells)))
    cur, d = valid.copy(), np.zeros(valid.shape, dtype=np.float64)
    for _ in range(w):
        cur = _erode4(cur)
        d += cur
    r = np.clip(d / float(w), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * r))


def taper_width_cells(D, dx, taper_D=TAPER_D):
    """Apodization width in CELLS from the physical width taper_D * D.
    Resolution-independent by construction, so B10's cross-grid overlays
    taper the same physical annulus at every N."""
    return max(2.0, float(taper_D) * float(D) / float(dx))


def energy_from_enstrophy(s_Z, k_phys):
    """E(k) := Z(k)/k_phys^2 -- the DEFAULT reported energy spectrum
    (ruling item 2). Exact for a periodic incompressible field, and it
    inherits only Z's window error (measured 0.88-1.17, trendless), not
    E's (measured up to 17x at Nyquist). k=0 is set to 0, not inf."""
    s_Z = np.asarray(s_Z, dtype=np.float64)
    k = np.asarray(k_phys, dtype=np.float64)
    out = np.zeros_like(s_Z)
    nz = k > 0
    out[nz] = s_Z[nz] / k[nz] ** 2
    return out


def spectral_identity_residual(s_Z, s_E, k_phys):
    """r(k) = Z(k) / (k_phys^2 E(k)); == 1 for a periodic incompressible
    field. MANDATORY companion to any velocity-derived E(k) figure
    (ruling item 4). Returns (r, k_break): r is the raw residual per
    shell, k_break is where the identity is lost FOR GOOD.

    k_break is the start of the TERMINAL excursion -- one past the
    highest k whose octave-median residual is still inside
    IDENTITY_BAND -- not the first excursion. Measured reason
    (2026-08-05 control): every finite window, sharp or tapered, has a
    benign low-k bias (r ~ 0.73-0.86 around k = 12-30) because the
    window removes area at scales comparable to its own; a
    first-excursion rule reports k ~ 12 for BOTH channels and so cannot
    distinguish them. The terminal rule gives sharp k ~ 25 vs apodized
    = Nyquist, which is the actual difference (sharp collapses
    monotonically 0.60 -> 0.06 over k = 50 -> 255; apodized recovers
    0.81 -> 1.00 over the same range).

    The octave median (r over [k, 2k]) makes it robust to a single noisy
    shell. k < 5 is excluded by design: a unit-width ring at k = 1 has
    <k^2>/k^2 = 1.44, so the identity is shell-width-limited there even
    for a perfect field.

    L016: non-finite entries (empty shells) never set k_break -- they
    are dropped from the median rather than read as an excursion."""
    s_Z = np.asarray(s_Z, dtype=np.float64)
    s_E = np.asarray(s_E, dtype=np.float64)
    k = np.asarray(k_phys, dtype=np.float64)
    r = np.full(s_Z.shape, np.nan)
    ok = (k > 0) & np.isfinite(s_E) & (s_E > 0) & np.isfinite(s_Z)
    r[ok] = s_Z[ok] / (k[ok] ** 2 * s_E[ok])
    lo, hi = IDENTITY_BAND
    nsh = len(r)
    last_ok = 4
    for k in range(5, nsh):
        seg = r[k:min(2 * k, nsh) or k + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size == 0:
            continue
        m = float(np.median(seg))
        if lo <= m <= hi:
            last_ok = k
    return r, int(min(last_ok + 1, nsh))


def spectra_meta(n, L_dom, D, dx, taper_D=TAPER_D, k_dealias=None):
    """The self-describing block every spectral output must carry, so a
    consumer never re-derives an axis or a convention (the 5-convention
    divergence audited 2026-08-05). Plain types, npz/JSON safe."""
    nsh = n // 2 + 1
    return dict(
        metric_version=METRIC_VERSION,
        k_idx=np.arange(nsh),
        k_phys_shell=k_phys_shell(nsh, L_dom),
        L_dom=float(L_dom),
        n_grid=int(n),
        taper_D=float(taper_D),
        taper_cells=float(taper_width_cells(D, dx, taper_D)),
        k_dealias=(float(k_dealias) if k_dealias is not None else np.nan),
        shell_convention=('fft2 full plane, rounded integer |k| index, '
                          'corner modes clamped into shell n//2 (drop the '
                          'last shell before plotting)'),
        windowing=('sharp channel: field zeroed outside the valid mask '
                   'before fft2 (L013). apodized channel: multiplied by a '
                   'Hann ramp of taper_D*D rising from the valid boundary. '
                   'Population is the valid mask in both (L001).'),
        e_ruling=('E_from_Z = s_Z/k_phys^2 is the reported energy '
                  'spectrum; s_E (sharp velocity transform) is a '
                  'diagnostic channel only and must be shown with '
                  'spectral_identity_residual -- see metrics.py '
                  'THE E(k) RULING, evidence 2026-08-05.'))


def metric_due(it, metric_every, fine_every=10, fine_until=1000):
    """A4 cadence: every `fine_every` steps for the first `fine_until`
    steps (resolve the cliffs, don't render them), then `metric_every`.
    A finer user-requested metric_every is never coarsened."""
    if it < fine_until:
        return it % min(fine_every, metric_every) == 0
    return it % metric_every == 0
