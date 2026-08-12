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

try:                                    # torch is not installed everywhere
    import torch                        # the CONVENTION PRIMITIVES section
except ImportError:                     # at the bottom is numpy-only, and
    torch = None                        # the plot suite imports only that.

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


def _need_torch(fn):
    if torch is None:
        raise ImportError(
            f'metrics.{fn} needs torch; this interpreter has none. The '
            f'CONVENTION PRIMITIVES section at the bottom of this module '
            f'is numpy-only and is what the plot suite imports.')


def kmag_full(n, device):
    """Radial |k| on the full fft2 grid (n, n), integer wavenumbers."""
    _need_torch('kmag_full')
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


def k_dealias_of(derivative, n, device, ctype=None):
    """Radial dealias cut extracted from the SOLVER'S OWN mask (never a
    hardcoded 2/3 rule): max |k| surviving derivative.dealias on a ones
    field in the rfft2 half-spectrum layout (n, n//2+1)."""
    # ctype defaults INSIDE the body, not in the signature: a torch
    # expression in a default argument evaluates at IMPORT and breaks the
    # numpy-only contract of the CONVENTION PRIMITIVES section below.
    _need_torch('k_dealias_of')
    ctype = torch.complex128 if ctype is None else ctype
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


# ====================================================================== #
#                        CONVENTION PRIMITIVES                            #
# ====================================================================== #
# numpy-only, no torch, so the plot suite (analysis/paper_plots) and the
# scratchpad renderers import the SAME implementation the rig uses.
#
# Added 2026-08-07 after the convention sweep (docs/CONVENTION_SWEEP_
# 2026-08-07.md).  Every one of these exists because the corresponding
# mistake SHIPPED A WRONG NUMBER to Sanaa in the preceding 24 h:
#
#   population   full-frame moments reported as valid-masked
#   means        u_rms from sqrt(<u^2>); <u'v'> sign-flipped (no <u><v>)
#   ratios       1.4e7 quoted from a free-stream near-zero denominator
#   time base    a single shedding phase quoted as a time average (257x
#                against a true 1.84x); t0_stats read where t_start meant
#   wavenumber   band edges taken from a column NAME instead of the run's
#                own dealias cut
#
# The functions are written so the WRONG form is not expressible: `mask`,
# `n_stats`, `floor` and `tol` are keyword-only with NO DEFAULT, so a
# caller that has not thought about the population, the divisor, the floor
# or the pairing tolerance gets a TypeError instead of a plausible number.
# That is the machine check; the prose above is only its provenance.

# CONVENTIONS section 2 -- the chi/sponge mask, one definition.
#
# ***TWO POPULATIONS ARE IN CIRCULATION AND CONVENTIONS.md CALLS BOTH "the
# training valid mask". FLAGGED FOR SANAA 2026-08-07, NOT RESOLVED HERE.***
#
#   RIG mask       m = 1{chi_obs <= 0.5 and chi_sponge <= 1e-2}
#                  = refilter_specg.build_valid_mask; this is the formula
#                    CONVENTIONS section 2 writes down, and it is what the
#                    rollout rigs use for metrics and spectra.
#   TRAINING mask  dataset_piff.RunData.valid = (~strip) & (sdf >= 0)
#                  = the rig mask MINUS the manifest sponge strips and,
#                    where the conf sets upstream_mask_x_lo_D, minus the
#                    whole upstream cut. Strictly smaller, and it is the
#                    population the LOSS was computed on.
#
# nr_nn_run.py prints both side by side every run precisely because they
# differ. Calling the rig mask "the training valid mask" is the naming
# collision L001 exists to stop, so this module names it for what it is
# and the training mask keeps its own name.
CHI_OBS_MAX = 0.5
CHI_SPONGE_MAX = 1e-2
POPULATION_STATEMENT = ('rig valid mask m = 1{chi_obs <= 0.5 and '
                        'chi_sponge <= 1e-2}, applied identically to every '
                        'leg and valid-zeroed BEFORE any transform '
                        '(CONVENTIONS section 2, L001/L013). NOTE this is '
                        'the chi/sponge mask; the TRAINING population '
                        '(dataset_piff.RunData.valid) additionally removes '
                        'the manifest sponge strips and any upstream cut '
                        'and is strictly smaller.')

# Sanaa ruling 2026-08-07 (CONVENTIONS section 2, amended): the choice
# between the two masks is decided by WHAT IS BEING SCORED, not by what
# the loader happened to hand over.
ASSESSMENT_KINDS = {
    'model': ('training', 'a metric of the CLOSURE\'s quality (correlation, '
              'relative error, amplitude ratio, spectra, transfers, Pi '
              'comparisons, the a-priori battery) -- the model is only '
              'assessed on the pixels it was supervised on'),
    'state': ('rig', 'a comparison of the ARM\'s SOLUTION against the '
              'truth state (rollout field rms, column profiles, mean '
              'statistics, forces) -- the solver solves everywhere'),
}


def population_for(kind):
    """('training'|'rig', why) for an assessment kind.

    `kind` is 'model' or 'state'. There is NO default: CONVENTIONS
    section 2 was amended precisely because one implicit population
    covered both cases, and an upstream 'contamination' category survived
    on 23,912 pixels the model never saw."""
    if kind not in ASSESSMENT_KINDS:
        raise KeyError(
            f'population_for: kind must be one of {sorted(ASSESSMENT_KINDS)}. '
            f'MODEL-vs-truth scoring uses the TRAINING mask; ARM-STATE-vs-'
            f'truth-state comparison uses the RIG mask (CONVENTIONS s2).')
    return ASSESSMENT_KINDS[kind]


def select_population(kind, *, rig, training, where=''):
    """The mask CONVENTIONS section 2 assigns to this kind of assessment,
    plus the statement the artifact must carry.

    Returns (mask, label). Both masks are required arguments so a caller
    physically cannot pick one by accident, and passing training=None for
    a model assessment raises rather than silently falling back to the
    rig mask (that fallback IS the defect)."""
    want, why = population_for(kind)
    m = training if want == 'training' else rig
    if m is None:
        raise ValueError(
            f'[CONVENTIONS s2] {where or kind}: this is a {kind} assessment, '
            f'which must use the {want.upper()} mask ({why}), and that mask '
            f'was not supplied. Refusing to substitute the other one.')
    m = np.asarray(m, dtype=bool)
    return m, (f'{want} mask, {int(m.sum())} px ({why})')


def rig_valid_mask(chi_obs, chi_sponge, obs_max=CHI_OBS_MAX,
                   sponge_max=CHI_SPONGE_MAX):
    """The chi/sponge valid mask (CONVENTIONS section 2's formula).

    NOT the training population -- see the block comment above. Use
    dataset_piff.RunData.valid wherever the comparison has to be on the
    pixels the loss saw.

    Both fields are the COARSE ones the run stored; passing a fine-grid
    chi against a coarse chi_sponge raises rather than broadcasting."""
    a = np.asarray(chi_obs, dtype=np.float64)
    b = np.asarray(chi_sponge, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f'valid_mask: chi_obs {a.shape} vs chi_sponge '
                         f'{b.shape} -- these are different grids')
    return (a <= obs_max) & (b <= sponge_max)


def assert_same_population(mask_a, mask_b, where=''):
    """L001: the SAME population on both legs of any comparison.

    The 2026-08-06/07 defects were not missing masks, they were masks
    applied to ONE leg -- which no per-leg check can catch.  Call this
    wherever a numerator and a denominator, or a model and a truth, come
    from different code paths."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(
            f'[L001] {where or "comparison"}: population shapes differ '
            f'({a.shape} vs {b.shape}) -- the two legs are not the same '
            f'pixels.')
    if not np.array_equal(a, b):
        n = int((a ^ b).sum())
        raise ValueError(
            f'[L001] {where or "comparison"}: the two legs use DIFFERENT '
            f'populations ({n} pixels differ; {int(a.sum())} vs '
            f'{int(b.sum())} valid). {POPULATION_STATEMENT}')
    return a


def apply_population(field, *, mask):
    """Valid-ZEROED copy of `field` (m^2 = m), the form every transform in
    this project consumes.  `mask` is keyword-only and has no default: a
    transform without a stated population is the L001 defect itself."""
    if mask is None:
        raise ValueError('[L001] apply_population: mask=None. Pass the '
                         'valid mask, or an explicit ones_like with a '
                         'stated reason.')
    f = np.asarray(field, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    if m.shape != f.shape:
        raise ValueError(f'[L001] apply_population: field {f.shape} vs '
                         f'mask {m.shape}')
    return np.where(m, f, 0.0)


def shell_index_np(ny, nx):
    """Full-plane fft2 radial shell map in numpy, byte-identical in
    convention to shell_index_fft2 (rounded integer |k|, corner modes
    clamped into the last shell).  Returns (shell, nsh)."""
    ky = np.fft.fftfreq(ny) * ny
    kx = np.fft.fftfreq(nx) * nx
    sh = np.rint(np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)).astype(np.int64)
    nsh = min(ny, nx) // 2 + 1
    return np.minimum(sh, nsh - 1), nsh


def masked_spectrum(field, *, mask, shell=None, nsh=None, norm=None):
    """THE valid-zeroed shell spectrum (L001/L013), one implementation.

    population: `mask`, keyword-only, NO DEFAULT -- a full-frame transform
    in a model-vs-truth diagnostic is banned (CONVENTIONS section 2), and
    the ban is enforced by the signature rather than by remembering it.
    The field is zeroed outside the mask BEFORE the transform, so the
    reported band content is that of the WINDOWED field (stated, L013).
    Use the SAME `mask` on both legs (assert_same_population).

    NORMALISATION -- THIS PROJECT HAS TWO AND THEY DIFFER BY (Ny*Nx)^2
    (= 4.3e9 at N = 256).  The claim originally written here, that this is
    byte-compatible with "every stored s_Z/s_E", was FALSE and is
    corrected (L014):

      norm=None      full-plane fft2, UNNORMALISED.  Matches the TANDEM
                     accumulators (tandem_true_closure.stats_step) and
                     hence Case.shell / pp_data.
      norm='forward' full-plane fft2 with 1/(Ny*Nx).  Matches the ring
                     sums of the nr rigs (nr_perfect_run, nr_nn_run,
                     nr_apriori_bundle, nr_pi_spectrum), which build the
                     same quantity from an rfft2(norm='forward') with
                     Hermitian kx>0 doubling -- identical totals, computed
                     on the half plane.

    Never overlay absolute levels from the two families; ratios are safe
    because both legs of a ratio use one convention."""
    f = apply_population(field, mask=mask)
    if shell is None or nsh is None:
        shell, nsh = shell_index_np(*f.shape)
    if norm not in (None, 'forward'):
        raise ValueError("masked_spectrum: norm must be None (tandem, "
                         "unnormalised) or 'forward' (nr rigs)")
    p2 = np.abs(np.fft.fft2(f, norm=norm)) ** 2
    return np.bincount(np.asarray(shell).ravel(), weights=p2.ravel(),
                       minlength=nsh)[:nsh]


# ---------------------------------------------------------------------- #
# CONVENTIONS section 13 -- means are subtracted before fluctuations
# ---------------------------------------------------------------------- #
# The rigs differ in what they store and the difference is a factor
# n_stats.  `n_stats` is therefore keyword-only with NO DEFAULT:
#   raw SUM accumulators (nr_ref_run / nr_nn_run / nr_perfect_run) -> the
#   frame count;  already-averaged maps (tandem_true_closure) -> 1.
# Order is fixed here once: DIVIDE FIRST, THEN CENTRE.  Centring a sum and
# dividing afterwards is off by n_stats in the mean-square term.

def mean_map(s_x, *, n_stats):
    """<x> from the raw accumulator."""
    return np.asarray(s_x, dtype=np.float64) / float(n_stats)


def variance_map(s_x, s_x2, *, n_stats, clip=True):
    """<x'^2> = <x^2> - <x>^2 (CONVENTIONS section 13).  NEVER <x^2>."""
    mx = mean_map(s_x, n_stats=n_stats)
    mxx = mean_map(s_x2, n_stats=n_stats)
    v = mxx - mx ** 2
    return np.maximum(v, 0.0) if clip else v


def rms_map(s_x, s_x2, *, n_stats):
    """x_rms = sqrt(<x^2> - <x>^2).  NEVER sqrt(<x^2>): that is the
    2026-08-07 defect, worth 1.3-2.1x on u_rms behind a free stream."""
    return np.sqrt(variance_map(s_x, s_x2, n_stats=n_stats))


def covariance_map(s_xy, s_x, s_y, *, n_stats):
    """<x'y'> = <xy> - <x><y> (CONVENTIONS section 13).  NEVER <xy>:
    omitting <x><y> flipped the SIGN of <u'v'> on 2026-08-07."""
    return (mean_map(s_xy, n_stats=n_stats)
            - mean_map(s_x, n_stats=n_stats) * mean_map(s_y, n_stats=n_stats))


def reynolds_stresses(s_u, s_u2, s_v, s_v2, s_uv, *, n_stats, mask=None,
                      rotational, U=None, where=''):
    """The full central-moment bundle from the stored accumulators.

    Returns {'u_mean','v_mean','uu','vv','uv','u_rms','v_rms','n_stats',
    'u_star'}.  When `mask` is given the variance maps are CHECKED
    non-negative on that population: a wrong divisor (the (a) trap) makes
    them negative there, so this is a real divisor test, not a formality.

    `rotational` is keyword-only with NO DEFAULT and says whether the
    stored maps are mean-free (the nr rigs) or total (the tandem
    accumulator).  It exists because CONVENTIONS section 3 was written
    after a mean-velocity profile plotted as u* looked like agreement
    while the ROTATIONAL field was 2x wrong: on a rotational rig
    <u>/U = <u_rot>/U + 1, and the +1 dominates.  `u_star` is built here,
    once, with the +1 applied only where it belongs; asking for it
    without `U` raises rather than silently returning the rotational
    ratio.

    NOTE the cross moment: <u'v'> is invariant to adding a constant to u,
    so total-x-total and rotational-x-rotational both give the right
    answer -- but ONE OF EACH does not (it leaves -U<v>).  That mismatch
    shipped from tandem_true_closure and is the reason this function
    takes the convention as an argument instead of inferring it."""
    out = {
        'u_mean': mean_map(s_u, n_stats=n_stats),
        'v_mean': mean_map(s_v, n_stats=n_stats),
        'uu': variance_map(s_u, s_u2, n_stats=n_stats, clip=False),
        'vv': variance_map(s_v, s_v2, n_stats=n_stats, clip=False),
        'uv': covariance_map(s_uv, s_u, s_v, n_stats=n_stats),
        'n_stats': int(n_stats),
    }
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        bad = int((out['uu'][m] < 0).sum() + (out['vv'][m] < 0).sum())
        if bad:
            raise ValueError(
                f'[CONVENTIONS s13] {where or "reynolds_stresses"}: {bad} '
                f'negative central variances on the population with '
                f'n_stats={n_stats} -- the divisor is wrong, or the maps '
                f'are already means (pass n_stats=1).')
    out['u_rms'] = np.sqrt(np.maximum(out['uu'], 0.0))
    out['v_rms'] = np.sqrt(np.maximum(out['vv'], 0.0))
    out['rotational'] = bool(rotational)
    if U is not None:
        Uf = float(U)
        if not np.isfinite(Uf) or Uf == 0:
            raise ValueError(f'[CONVENTIONS s3] {where or "reynolds_stresses"}'
                             f': U = {U!r} is not a usable reference speed')
        out['u_star'] = out['u_mean'] / abs(Uf) + (1.0 if rotational else 0.0)
        out['U'] = abs(Uf)
    return out


def u_star(u_mean, *, U, rotational):
    """u* = u/U (+1 where the stored map is ROTATIONAL), CONVENTIONS s3.

    Both keywords are mandatory. Getting `rotational` wrong offsets every
    velocity profile by a whole free stream, and the offset is invisible
    because the profile still looks like a wake."""
    Uf = abs(float(U))
    if not np.isfinite(Uf) or Uf == 0:
        raise ValueError(f'[CONVENTIONS s3] u_star: U = {U!r}')
    return (np.asarray(u_mean, dtype=np.float64) / Uf
            + (1.0 if rotational else 0.0))


# ---------------------------------------------------------------------- #
# CONVENTIONS section 6 -- the free consistency check
# ---------------------------------------------------------------------- #
def eps_amp_coh_residual(rel, zb, corr):
    """|eps^2 - (1 + amp^2 - 2 amp coh)|, which is 0 by construction.

    CONVENTIONS section 6 asks that amp be recorded separately BECAUSE
    this identity then recovers coherence and is a free consistency
    check.  metric_row already emits all three per band (rel = eps,
    zb = amp^2, corr = coh) and nothing in the repo ever took the check.
    A non-zero residual means the three were computed on different
    populations or different band-passes -- which is exactly how the
    `err/Pi = 22.6` figure got out (an eps of 22.6 against a measured
    amplitude ratio of ~0.8 is arithmetically impossible)."""
    rel = np.asarray(rel, dtype=np.float64)
    amp2 = np.maximum(np.asarray(zb, dtype=np.float64), 0.0)
    coh = np.asarray(corr, dtype=np.float64)
    return np.abs(rel ** 2 - (1.0 + amp2 - 2.0 * np.sqrt(amp2) * coh))


def assert_eps_identity(rel, zb, corr, *, tol=1e-6, where=''):
    """Raise when the section-6 identity fails -- i.e. when eps, amp and
    coh did not come from one population and one band-pass."""
    r = float(np.nanmax(eps_amp_coh_residual(rel, zb, corr)))
    if np.isfinite(r) and r > float(tol):
        raise ValueError(
            f'[CONVENTIONS s6] {where or "band metrics"}: '
            f'eps^2 = 1 + amp^2 - 2 amp coh fails by {r:.3e} (tol {tol:g}). '
            f'The three were not computed on the same population or the '
            f'same band-pass -- reconcile before reporting either.')
    return r


def centred(field, *, mask):
    """field - <field> over the stated population.

    CONVENTIONS section 13: correlations are computed on CENTRED fields
    unless the quantity is intrinsically zero-mean.  Vorticity on a
    periodic domain is; velocity is NOT; a TIME-MEAN vorticity map is NOT
    either (the mean shear layer is a real structure), so centre it and
    say so rather than assuming the periodic argument carries over."""
    f = np.asarray(field, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    return f - float(f[m].mean())


# ---------------------------------------------------------------------- #
# CONVENTIONS section 12 -- no small-over-small ratios
# ---------------------------------------------------------------------- #
def scale_floor(field, *, mask, frac=0.01):
    """A denominator floor derived from the FIELD'S OWN scale: `frac` of
    its rms over the stated population.  Returned so it can be printed on
    the figure, which section 12 requires ("put the floor on the figure").
    """
    f = np.asarray(field, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    v = f[m]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.inf
    return float(frac) * float(np.sqrt(np.mean(v ** 2)))


def safe_ratio(num, den, *, floor, floor_label=''):
    """num/den with entries below a STATED denominator floor MASKED.

    CONVENTIONS section 12.  `floor` is keyword-only with no default: a
    ratio whose denominator magnitude was never considered is exactly the
    1.4e7 free-stream headline this project already shipped once.

    Returns (masked_array, info) where info carries the floor, how many
    entries it removed, and the denominator's own magnitude -- section 12
    asks that the denominator be REPORTED next to the ratio, so the
    caller is handed it whether it wants it or not."""
    n = np.asarray(num, dtype=np.float64)
    d = np.asarray(den, dtype=np.float64)
    f = float(floor)
    if not np.isfinite(f) or f <= 0:
        raise ValueError('[CONVENTIONS s12] safe_ratio: floor must be a '
                         'finite positive magnitude; got %r' % (floor,))
    below = ~(np.abs(d) >= f)                 # NaN-safe: NaN -> masked
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(below, np.nan, n / np.where(below, 1.0, d))
    info = {'floor': f,
            'floor_label': floor_label or f'|denominator| >= {f:.3e}',
            'n_below_floor': int(below.sum()),
            'n_total': int(d.size),
            'frac_below_floor': float(below.mean()) if d.size else np.nan,
            'den_absmax': float(np.nanmax(np.abs(d))) if d.size else np.nan,
            'den_rms': (float(np.sqrt(np.nanmean(d ** 2)))
                        if d.size else np.nan)}
    return np.ma.masked_array(r, mask=below | ~np.isfinite(r)), info


def absolute_excess(a, b):
    """The section-12 replacement for a ratio where the denominator is
    small: report a - b, in the field's own units, not a/b."""
    return np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)


# ---------------------------------------------------------------------- #
# TIME BASE -- fields are compared only at the same physical time
# ---------------------------------------------------------------------- #
def assert_time_pairing(t_a, t_b, *, tol, where=''):
    """Refuse to compare two frames drawn at different physical times.

    `tol` is keyword-only with no default and is meant to be a FRACTION OF
    A SHEDDING PERIOD expressed in time units (e.g. 0.02 * T_shed): the
    2026-08-07 disagreement came from pairing frames whose times differed
    because `t0_stats` was read where `t_start` was meant, and nothing in
    the code stated how close was close enough."""
    ta, tb = float(t_a), float(t_b)
    if not (np.isfinite(ta) and np.isfinite(tb)):
        raise ValueError(f'[time base] {where or "pairing"}: non-finite '
                         f'times ({ta}, {tb})')
    d = abs(ta - tb)
    if d > float(tol):
        raise ValueError(
            f'[time base] {where or "pairing"}: frames are {d:.6g} apart in '
            f'physical time (tolerance {float(tol):.6g}). Fields are only '
            f'ever compared at the SAME physical time; check t_start vs '
            f't0_stats before widening this.')
    return d


def nearest_frame(t_available, t_want, *, tol, where=''):
    """(index, t_actual, delta) of the stored frame nearest `t_want`.

    THE selector for CONVENTIONS section 8 field panels (t0 + 3 T_shed)
    and for any arm/truth pairing.  It never returns "the last stored
    frame": if nothing lies within `tol` it raises, because a panel drawn
    at whatever time happened to be saved is not comparable between two
    runs (that is the defect section 8 exists to stop)."""
    t = np.asarray(t_available, dtype=np.float64)
    if t.size == 0:
        raise ValueError(f'[time base] {where or "nearest_frame"}: no '
                         f'stored frames')
    j = int(np.nanargmin(np.abs(t - float(t_want))))
    d = float(abs(t[j] - float(t_want)))
    if d > float(tol):
        raise ValueError(
            f'[time base] {where or "nearest_frame"}: nearest stored frame '
            f'to t = {float(t_want):.6g} is t = {float(t[j]):.6g} '
            f'({d:.6g} away, tolerance {float(tol):.6g}). Refusing to '
            f'substitute a different physical time.')
    return j, float(t[j]), d


def assert_time_averaged(n_stats, *, where='', minimum=2):
    """A SPATIAL DIAGNOSTIC comes from accumulated moment maps, never from
    one snapshot (CONVENTIONS section 4 of the sweep; shedding phase swung
    one ratio from 1.84x to 257x).  Field PANELS are exempt -- they are
    single-frame by design and are selected by nearest_frame()."""
    n = int(n_stats)
    if n < int(minimum):
        raise ValueError(
            f'[time averaging] {where or "diagnostic"}: n_stats = {n}. A '
            f'spatial diagnostic is computed from the accumulated moment '
            f'maps (s_*/n_stats), not from a single snapshot; a single '
            f'shedding phase is not a time average.')
    return n


# ---------------------------------------------------------------------- #
# CONVENTIONS section 1 -- band edges come from the run, never from a name
# ---------------------------------------------------------------------- #
def band_edges_index(key, k_dealias, n_grid=None):
    """(lo, hi) RADIAL INDEX edges of a band key, from BAND_SPECS and the
    run's OWN dealias cut.

    The defect this closes: reading '10-25' out of a column NAME (or out
    of the legacy band_table's 0-10/10-25/... ring-index scheme) and
    quoting it as if it were this run's band.  The name is a label; the
    edges are a property of the run.  `k_dealias` is required for any key
    whose spec names 'DEALIAS'."""
    for k, lo, hi in BAND_SPECS:
        if k != key:
            continue

        def _e(e):
            if e == 'DEALIAS':
                if k_dealias is None or not np.isfinite(float(k_dealias)):
                    raise ValueError(
                        f'[CONVENTIONS s1] band {key!r} has a DEALIAS edge '
                        f'and this run did not record k_dealias -- refusing '
                        f'to guess it from the band name.')
                return float(k_dealias)
            return None if e is None else float(e)

        lo_v, hi_v = _e(lo), _e(hi)
        if hi_v is None and n_grid is not None:
            hi_v = float(n_grid) / 2.0 * np.sqrt(2.0)     # radial corner
        return lo_v, hi_v
    raise KeyError(f'[CONVENTIONS s1] unknown band key {key!r}; bands are '
                   f'{[b[0] for b in BAND_SPECS]} and their edges come from '
                   f'BAND_SPECS + the run k_dealias, never from the name.')


def band_edges_phys(key, k_dealias, L_dom, n_grid=None):
    """The same edges in PHYSICAL wavenumber (CONVENTIONS section 1): band
    edges are quoted in k_phys = 2*pi*k_index/L, never as bare indices."""
    lo, hi = band_edges_index(key, k_dealias, n_grid=n_grid)
    f = 2.0 * np.pi / float(L_dom)
    return (None if lo is None else lo * f,
            None if hi is None else hi * f)


def assert_physical_k(k, L_dom, where='', tol=1e-6):
    """Catch a bare mode index passed where k_phys was meant (L019).

    A ring-index axis on an L = 8*pi domain runs to ~128 while k_phys runs
    to ~32; anything whose maximum is an exact integer multiple of the
    grid spacing 1.0 rather than of 2*pi/L is almost certainly the index.
    Heuristic by nature, so it WARNS via return value rather than raising:
    returns '' when the axis looks physical, else a message."""
    k = np.asarray(k, dtype=np.float64)
    if k.size < 2:
        return ''
    d = np.diff(k)
    d = d[np.isfinite(d) & (d > 0)]
    if d.size == 0:
        return ''
    step = float(np.median(d))
    want = 2.0 * np.pi / float(L_dom)
    if abs(step - 1.0) < tol and abs(want - 1.0) > tol:
        return (f'[L019] {where or "axis"}: k spacing is 1.0 (mode index) '
                f'but k_phys spacing on L = {L_dom:.6g} is {want:.6g}. At '
                f'L = 8*pi this is a factor {(1.0 / want) ** 2:.0f} in '
                f'anything quadratic.')
    return ''


# ---------------------------------------------------------------------- #
# CONVENTIONS section 3 / 3a -- non-dimensionalisation and the fixed
# vorticity colour scale
# ---------------------------------------------------------------------- #
# D comes from the member's own coarse chi_obs.  These are the MEASURED
# values (PATHS.md "Timing constants"), recorded here so a script that
# cannot open the mask still cannot reach for the nominal L/20 = 1.256637.
D_FROM_CHI = {'FPC': 1.24840877940353,
              'FPCape': 2.6471,
              'FPSub-sail_3900': 3.9197,
              'FPSub_3900': 3.8439,
              # New-geometry / new-Re members (Sanaa approved 2026-08-07).
              # FPSub-sail_6000 is the SAME body as the 3900 member -- only
              # nu changes -- so it shares its measured D exactly.
              'FPSub-sail_6000': 3.9197,
              # FPCape-const_short is the area-preserving short/fat cape;
              # D measured on its own coarse chi from the preflight run
              # (PREFLIGHT_newcases/FPCape-const_short), NOT inherited.
              'FPCape-const_short': 2.6609876581600522}
D_NOMINAL_BANNED = 1.256637061435918      # L/20; NOT the obstacle diameter


def D_of_member(member):
    """The coarse-chi D for a member name (CONVENTIONS section 3).

    Raises rather than falling back on the nominal L/20: the two differ by
    0.65% on FPC, which is 1.3% in Pi* -- small, silent, and enough to
    make two figures disagree for no visible reason.

    LONGEST KEY WINS (fix 2026-08-07, Sanaa approved).  The previous
    hand-ordered tuple put 'FPCape' before 'FPC' but had no slot for a
    per-member key, so 'FPCape-const_short' silently matched the FAMILY
    'FPCape' and got 2.6471 instead of its own 2.6610 -- a wrong D served
    under a correct-looking lookup (L010).  Sorting the keys by descending
    length makes any member-specific key beat its family by construction,
    so adding a member can no longer be defeated by the ordering."""
    m = str(member or '')
    for fam in sorted(D_FROM_CHI, key=len, reverse=True):
        if m.startswith(fam):
            return D_FROM_CHI[fam]
    raise KeyError(
        f'[CONVENTIONS s3] no coarse-chi D recorded for member {member!r}. '
        f'Read D from the run\'s own chi_obs; do NOT use the nominal '
        f'L/20 = {D_NOMINAL_BANNED:.6f}.')


# CONVENTIONS section 3a (Sanaa ruling 2026-08-07, final): vorticity
# panels use a FIXED symmetric omega* scale, centred at 0, seismic.
#
# FPC's pair is RULED by Sanaa and is not derived or overridden here.
# Cape and sub are PROVISIONAL, derived 2026-08-07 by the section's own
# criterion (~1% saturation on the valid population) on the members' own
# frames, with the FPC 2:1 long:short ratio carried over. They are
# labelled PROVISIONAL-PENDING-RATIFICATION on every panel and sidecar.
#
# Derivation, measured on the filtered-DNS omega* at the valid population:
#
#   member  frame           p99(|omega*|)  LONG   sat@LONG   SHORT  sat@SHORT
#   FPC     t=103.95 long        2.13      3.0*    <1%        1.5*    1.32%
#   FPCape  t=112.95 long       11.19     11.0     1.02%      5.5     2.66%
#   FPSub   t= 72.90 SHORT(!)   12.94     12.0     n/a        6.0     2.15%
#   (* = Sanaa-ruled, not derived; FPC's ruled 3.0 sits above its own p99,
#    i.e. it is the conservative choice, which is why the derivation is
#    only used where no ruling exists.)
#
# CAVEAT ON FPSub: no long-horizon frame was available locally, so its
# LONG was taken from the SHORT frame's p99. It is the weakest of the
# three and must be re-derived when a long-horizon sub frame exists.
#
# Cape and sub have much heavier tails than FPC (p99 of 11-13 against
# 2.1), so ~1% saturation simply is not reachable at FPC-like limits --
# which is exactly why section 3a forbids transferring 3.
OMEGA_STAR_VLIM = {'long': 3.0, 'short': 1.5}          # FPC, ruled
OMEGA_STAR_VLIM_BY_FAMILY = {
    'FPC':    {'long': 3.0,  'short': 1.5,  'status': 'ruled'},
    'FPCape': {'long': 11.0, 'short': 5.5,  'status': 'provisional'},
    'FPSub':  {'long': 12.0, 'short': 6.0,  'status': 'provisional'},
    # FPSq (square prism, swept-sine inlet): MEASURED on the member's own
    # stored fDNS over m_rig by the section 3a ~1% criterion at each
    # horizon separately (fr_core._vlim_3a_measure, 2026-08-12 pull:
    # short pick 3.0, long pick 2.0) -- NOT the FPC 2:1 rescale, hence
    # the per-family note override below.  long < short is real on this
    # member: the ruled long frame falls at a HIGH-U chirp phase while
    # the 3 T_shed frame falls low, and omega* carries 1/U.
    'FPSq':   {'long': 2.0,  'short': 3.0,  'status': 'provisional',
               'note': ('derived per-horizon by the section 3a ~1% '
                        'saturation criterion on this member\'s own stored '
                        'fDNS over m_rig (fr_core measurement, 2026-08-12); '
                        'the FPC 2:1 long:short rescale is NOT used')},
}
OMEGA_STAR_HORIZON_NOTE = ('long = full rollout / last frame; short = the '
                           '3 T_shed panels (CONVENTIONS section 3a)')
PROVISIONAL_TAG = 'PROVISIONAL-PENDING-RATIFICATION'


def _omega_family(member):
    m = str(member or '')
    for fam in ('FPCape', 'FPSub', 'FPSq', 'FPC'):   # FPCape/FPSq before FPC
        if m.startswith(fam):
            return fam
    raise KeyError(
        f'[CONVENTIONS s3a] no omega* colour limit for member {member!r}. '
        f'Derive one by the section criterion (~1% saturation on the valid '
        f'population), state it, and add it to OMEGA_STAR_VLIM_BY_FAMILY.')


def omega_star_vlim(horizon, member='FPC'):
    """(vmin, vmax) for an omega* panel.  Free scaling is BANNED for
    vorticity (section 3a): the Brinkman sheet reaches |omega*| ~ 200
    while p99(|omega*|) is 1.67 on FPC, so a full-range map renders the
    field empty white.

    FPC returns Sanaa's ruled pair. Cape and sub return the PROVISIONAL
    derived pair rather than raising, so their panels can be drawn --
    omega_star_vlim_note() carries the label the panel must show."""
    if horizon not in ('long', 'short'):
        raise KeyError(f'omega_star_vlim: horizon must be long|short '
                       f'({OMEGA_STAR_HORIZON_NOTE})')
    v = OMEGA_STAR_VLIM_BY_FAMILY[_omega_family(member)][horizon]
    return -v, v


def omega_star_vlim_note(horizon, member='FPC'):
    """The string a panel and its sidecar MUST carry for this scale.

    Section 3a: "A panel states which scale it uses and its saturating
    fraction", and a provisional limit additionally states that it is
    provisional and how it was picked."""
    fam = _omega_family(member)
    rec = OMEGA_STAR_VLIM_BY_FAMILY[fam]
    v = rec[horizon]
    if rec['status'] == 'ruled':
        return (f'omega* fixed {horizon}-horizon scale [-{v:g}, {v:g}] '
                f'(CONVENTIONS section 3a, ruled)')
    if 'note' in rec:
        return (f'omega* fixed {horizon}-horizon scale [-{v:g}, {v:g}] '
                f'-- {PROVISIONAL_TAG}: {rec["note"]}')
    return (f'omega* fixed {horizon}-horizon scale [-{v:g}, {v:g}] '
            f'-- {PROVISIONAL_TAG}: derived for {fam} by the section 3a '
            f'criterion (~1% saturation of |omega*| on the valid '
            f'population, i.e. the 99th percentile), long:short held at '
            f'the ruled FPC 2:1')


def omega_star_vlim_is_provisional(member='FPC'):
    return OMEGA_STAR_VLIM_BY_FAMILY[_omega_family(member)]['status'] != 'ruled'


def saturating_fraction(field, vlim, *, mask):
    """Fraction of the stated population that the colour scale CLIPS.

    Section 3a requires a panel to state this rather than hide the clip.
    population: `mask`, keyword-only, no default -- the saturating
    fraction of a full frame is not the number the panel is showing."""
    f = np.asarray(field, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    v = f[m]
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    lo, hi = (min(vlim), max(vlim))
    return float(((v < lo) | (v > hi)).mean())
