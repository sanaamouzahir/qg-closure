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
import torch

METRIC_VERSION = 3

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


def metric_due(it, metric_every, fine_every=10, fine_until=1000):
    """A4 cadence: every `fine_every` steps for the first `fine_until`
    steps (resolve the cliffs, don't render them), then `metric_every`.
    A finer user-requested metric_every is never coarsened."""
    if it < fine_until:
        return it % min(fine_every, metric_every) == 0
    return it % metric_every == 0
