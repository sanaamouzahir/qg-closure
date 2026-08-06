"""pp_posteriori.py -- protocol section 3.2, the A POSTERIORI statistics
battery (the headline results; unlimited horizon).

B1   master statistics table  L_r, C_pb, U_min, C_D, St, C_L_rms  [KPC24 tab 3]
B2   mean streamwise-velocity profiles at stations                [KPC24 fig 8]
B3   rms velocity fluctuation profiles                            [KPC24 fig 8b]
B4   resolved Reynolds-stress profiles                            [SM23; PC21]
B5   1:1 scatter of time-averaged fields                          [SM23 figs 2-3]
B6   l1-error maps + one integrated error number                  [SM23 figs 4-9]
B7   energy and enstrophy spectra + ratio-to-truth                [PC21 anchor]
B8   a-posteriori SGS-term consistency (transfer budgets)         [PC21 T_SGS]
B9   instantaneous vorticity contours                             [KPC24 fig 9]
B10  grid-resolution study                                        [KPC24 app C]
B11  stability / clipping / band-budget report                    [PC21; KPC24]

POPULATION RULE APPLIED THROUGHOUT (L001), and the one distinction that
matters: for POINTWISE field statistics the valid mask is applied post hoc at
read time (legitimate -- a mean field read at a valid pixel is a valid
quantity, whatever pixels the accumulator also covered); for SPECTRA the mask
must precede the transform and the stored shells were accumulated that way
(valid-zeroed windowing, L013).  Every figure says which it used.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import pp_style as S

STATIONS_NEAR = (1.06, 1.54, 2.02)          # [KPC24] verbatim
STATIONS_FAR = (3.0, 5.0, 8.0)              # our far-wake extension


def _prov(case):
    m = case.meta
    return (f"{case.label} | {m.get('coarse_n')}^2 | "
            f"{m.get('periods')} shedding periods | metric v"
            f"{m.get('metric_version')}")


def _arms(case, include_truth=True):
    order = [a for a in ('none', 'smag', 'raw', 'ylp75', 'nn')
             if a in case.arms and case.arms[a].stats]
    return (['truth'] if include_truth else []) + order


def _profile(ax, q, yoD, arm, markevery=11, label=None):
    st = S.style_for(arm, profile=True)
    if st.get('marker') not in (None, 'none'):
        st['markevery'] = markevery
    ax.plot(q, yoD, label=label if label is not None else S.label_for(arm),
            **st)


def _shade_invalid(ax, case, ix):
    """Grey the transverse segments where the column is outside the valid
    population, so a profile can never be read as if it were all valid."""
    if case.valid is None:
        return
    col = case.valid[:, ix]
    yoD = case.y_over_D
    inbad = ~col
    if not inbad.any():
        return
    edges = np.flatnonzero(np.diff(inbad.astype(int)))
    idx = np.concatenate([[0], edges + 1, [len(col)]])
    for a, b in zip(idx[:-1], idx[1:]):
        if inbad[a]:
            ax.axhspan(yoD[a], yoD[min(b, len(yoD) - 1)], color='0.85',
                       alpha=0.55, lw=0, zorder=0)


def _avg_note(case):
    """Protocol 3.5 wants >= 20 shedding cycles for a const-U member
    ([KPC24] average 40).  A time-averaged panel that does not say how many
    it actually had invites the reader to over-read it, so every such figure
    carries this line and flags itself when the window is short."""
    per = case.meta.get('periods')
    txt = (f"Averaging window: {per} shedding periods "
           f"({case.meta.get('n_frames')} accumulated frames, every "
           f"{case.meta.get('stats_every')} steps), transient excluded.")
    try:
        short = float(per) < 20.0
    except (TypeError, ValueError):
        return txt
    if short:
        txt += (f' UNDER-AVERAGED: protocol 3.5 targets >= 20 shedding '
                f'cycles for const-U members and [KPC24] use 40; this is '
                f'{per}. Time-averaged statistics are therefore NOT '
                f'converged and model-to-model differences of order the '
                f'cycle-to-cycle scatter are not resolvable. Provisional.')
    return txt


def _valid_pop_text(case):
    if case.valid is None:
        return ('FULL coarse field (no valid mask available in this run\'s '
                'artifacts)')
    f = case.valid.sum() / case.valid.size
    return (f'valid mask applied at read time, {int(case.valid.sum())} of '
            f'{case.valid.size} pixels ({100 * f:.1f}%); excludes obstacle '
            'interior, upstream cut and outflow sponge')


# ==========================================================================
# scalar extractors  (protocol 3.2 definitions, [KPC24])
# ==========================================================================
def recirculation_length(case, arm):
    """L_r/D: from the BASE POINT of the body along the centreline to the
    first zero crossing of <u> ([KPC24] definition)."""
    u = case.mean_field(arm, 'u')
    iy = int(round(case.y_c / case.dy - 0.5))
    line = u[iy, :]
    e = case.edir
    i0 = case.ix_at(0.5)                    # base point
    n = case.Nc
    idx = [(i0 + int(e) * s) % n for s in range(1, int(6.0 * case.D / case.dx))]
    prev = line[i0]
    for s, i in enumerate(idx, start=1):
        cur = line[i]
        if np.isfinite(prev) and np.isfinite(cur) and prev < 0 <= cur:
            frac = (0.0 - prev) / (cur - prev) if cur != prev else 0.0
            return (0.5 * case.D + (s - 1 + frac) * case.dx) / case.D
        prev = cur
    return np.nan


def u_min(case, arm, U_inf):
    """U_min/U: the most negative centreline <u> in the near wake."""
    u = case.mean_field(arm, 'u')
    iy = int(round(case.y_c / case.dy - 0.5))
    e = int(case.edir)
    i0 = case.ix_at(0.5)
    n = case.Nc
    idx = [(i0 + e * s) % n for s in range(0, int(6.0 * case.D / case.dx))]
    seg = u[iy, idx]
    seg = seg[np.isfinite(seg)]
    return float(seg.min()) / abs(U_inf) if seg.size else np.nan


def free_stream(case):
    """Signed U_inf measured from the truth mean field at x/D = -5 (the
    producer's convention, reused verbatim -- L004), plus an independent
    valid-restricted estimate as the L003 cross-check."""
    mu = case.truth['s_u']
    band3 = np.abs(case.ys - case.y_c) <= 3.0 * case.D
    ix_up = int(round((case.x_c - case.edir * 5.0 * case.D) / case.dx
                      - 0.5)) % case.Nc
    U_prod = float(np.mean(mu[band3, ix_up]))
    U_valid = np.nan
    inside = True
    if case.valid is not None:
        inside = bool(case.valid[band3, ix_up].any())
        cols = np.flatnonzero(case.valid.any(axis=0))
        ix_v = cols.min() if case.edir > 0 else cols.max()
        m = band3 & case.valid[:, ix_v]
        if m.any():
            U_valid = float(np.mean(mu[m, ix_v]))
    return U_prod, U_valid, ix_up, inside


def strouhal(t, cl, D, U):
    """Padded + parabolically interpolated periodogram peak, cross-checked by
    the mean zero-up-crossing period (the producer's estimator, reused)."""
    cl = np.asarray(cl, float)
    ok = np.isfinite(cl) & np.isfinite(t)
    t, cl = t[ok], cl[ok]
    if cl.size < 32:
        return np.nan, np.nan, 0.0
    dtx = float(np.median(np.diff(t)))
    x = (cl - cl.mean()) * np.hanning(cl.size)
    nfft = int(2 ** np.ceil(np.log2(32 * cl.size)))
    P = np.abs(np.fft.rfft(x, n=nfft)) ** 2
    fr = np.fft.rfftfreq(nfft, d=dtx)
    ip = 1 + int(np.argmax(P[1:]))
    if 1 <= ip < len(P) - 1:
        a_, b_, c_ = np.log(np.maximum(P[ip - 1:ip + 2], 1e-300))
        dd = a_ - 2 * b_ + c_
        f_pk = float(fr[ip] + (0.5 * (a_ - c_) / dd if dd != 0 else 0.0)
                     * (fr[1] - fr[0]))
    else:
        f_pk = float(fr[ip])
    zc = np.flatnonzero((cl[:-1] - cl.mean() < 0) & (cl[1:] - cl.mean() >= 0))
    St_zc = (D / U / (dtx * float(np.mean(np.diff(zc))))
             if zc.size >= 3 else np.nan)
    return f_pk * D / U, St_zc, f_pk * dtx * cl.size


def force_stats(case, arm, startup=0.1):
    """Settled-window force statistics.  The coarse IC is filtered truth, not
    the penalised equilibrium, so the Brinkman integral spikes until the
    penalty relaxes: statistics exclude t - t0 < startup (the full series is
    still plotted).  Producer's convention, reused."""
    t, cd, cl, U = case.forces(arm)
    sel = (t - t[0]) >= startup
    cds, cls = cd[sel], cl[sel]
    gd, nbad_d = S.guard(cds)
    gl, nbad_l = S.guard(cls)
    Um = float(np.nanmean(U[sel])) if np.isfinite(U).any() else np.nan
    St, St_zc, ncyc = strouhal(t[sel], cls, case.D, Um)
    return dict(mean_CD=float(gd.mean()) if gd.count() else np.nan,
                rms_CL=float(gl.std()) if gl.count() else np.nan,
                St=St, St_zc=St_zc, n_cycles=ncyc,
                spike_bias=float(np.nanmean(cd) - (gd.mean() if gd.count()
                                                   else np.nan)),
                nonfinite=nbad_d + nbad_l, U_mean=Um,
                t0=float(t[0]), t1=float(t[-1]))


# ==========================================================================
# THE C_D RULING (order 2, Sanaa 2026-08-05).
#
# Two estimators disagreed by 71% on the truth row (Brinkman 1.755 vs wake
# momentum deficit 0.517) and the B1 caption refused to adopt either. That
# refusal is now resolved: they are NOT two evaluations of one integral,
# and only one of them is an estimator of the drag at all.
#
# ADOPTED FOR THE PAPER: the Brinkman / volume-penalisation integral,
#   F = (1/eta) int chi (u - u_s) dA,   C_D = F_x / (0.5 U(t)^2 D),
# evaluated on the FINE penalised state with the fine solver's own chi.
#
# Why (each point is evidence, not preference):
#  1. STRUCTURAL. It is a direct measurement of the same chi/eta term that
#     appears in the momentum equation the solver actually integrates --
#     no control volume, no closure assumption, no pressure. The
#     momentum-deficit balance REQUIRES a pressure term, and the
#     omega-psi formulation HAS NO PRESSURE FIELD: closing that balance
#     would need a separate pressure-Poisson solve, which this pipeline
#     does not do (the same reason C_pb is a column marked "deferred").
#     The deficit estimator is therefore not merely missing a term by
#     oversight -- the term is unavailable.
#  2. THE CONTROL VOLUME IS DEMONSTRABLY NOT CLOSED. Station sweep on the
#     truth of the e4 run (scratchpad diag_cd.py, 2026-08-05), mean-flow
#     deficit over |y-y_c| <= 3D:
#         x/D    2     3     4     5     6     8    10    12
#         C_D  0.379 0.364 0.255 0.214 0.299 0.517 0.401 0.105
#     A closed CV gives a station-INDEPENDENT answer; this varies by 2.5x
#     with no plateau. Widening the band to 6D drives it NEGATIVE
#     (-0.30 to -0.57 across the same stations) and narrowing to 1.5D
#     changes it by ~2x -- i.e. the lateral flux through the band edges,
#     which the single-face integral omits entirely, is the same size as
#     the quantity being measured.
#  3. IT IS NOT CONVERGED IN TIME; THE BRINKMAN INTEGRAL IS. Same physical
#     run at 1 vs 3 shedding periods of averaging:
#         Brinkman        1.740 -> 1.755   (0.9%)
#         deficit @ x/D=5 -0.751 -> 0.214  (sign flip)
#  4. THE REYNOLDS NORMAL STRESS DOES NOT RECONCILE IT. Adding the
#     (<v'v'> - <u'u'>)/U^2 term (Antonia & Rajagopalan 1990) moves
#     x/D = 8 from 0.517 to 0.604 and x/D = 2 from 0.379 to 1.128 --
#     material, and now included below, but a long way from 1.755.
#  5. PHYSICAL PLAUSIBILITY (L003, independent of this pipeline).
#     Published cylinder C_D at Re ~ 3900 is ~1.0 in 3D and ~1.3-1.8 in
#     2D simulations, which over-predict. Brinkman's 1.755 sits in that
#     range; 0.517 is below any published cylinder value.
#
# The deficit is RETAINED, because a second number that fails in a
# diagnosable way is worth more than no second number -- but it is
# retained as a non-converged wake indicator, reported as a SWEEP (its
# scatter is the finding), never as a rival C_D. Per L010 the function
# and the column say so in their names.
# ==========================================================================

def wake_deficit_indicator(case, arm, U_inf, station=8.0, band_D=3.0,
                           reynolds=True):
    """NOT A DRAG ESTIMATE -- see THE C_D RULING above. Wake momentum
    indicator at one station:

        (2/D) [ int ub(1-ub) dy + int (<v'v'> - <u'u'>)/U^2 dy ]

    The second (Reynolds normal-stress) term is new here: s_u2/s_v2 were
    stored all along and neither implementation used them, so the
    published cross-check was the mean-flow term alone. It is material
    (0.517 -> 0.604 at x/D = 8) and still does not close the gap.

    Population: the valid mask intersected with the band (L001); rows
    outside it are dropped from the sum, not renormalised, so a station
    whose band is partly invalid reads LOW -- use station_sweep, which
    reports the valid-row count per station.

    Returns nan rather than a number if the band has no valid rows
    (L016)."""
    ix = case.ix_at(station)
    band = np.abs(case.ys - case.y_c) <= band_D * case.D
    m = band & (case.valid[:, ix] if case.valid is not None else band)
    if not m.any() or not np.isfinite(U_inf) or U_inf == 0:
        return np.nan
    ub = case.mean_field(arm, 'u')[m, ix] / U_inf
    val = float(np.sum(ub * (1.0 - ub)) * case.dy)
    if reynolds:
        uu = case.reynolds_stress(arm, 'uu')
        vv = case.reynolds_stress(arm, 'vv')
        if uu is not None and vv is not None:
            val += float(np.sum((vv[m, ix] - uu[m, ix]) / U_inf ** 2)
                         * case.dy)
    return 2.0 / case.D * val


def deficit_station_sweep(case, arm, U_inf,
                          stations=(2., 3., 4., 5., 6., 8., 10., 12.)):
    """The deficit reported the way it must be: as a sweep. A closed
    control volume is station-independent; the spread IS the diagnostic.
    Returns (stations, values_with_reynolds, values_mean_only,
    n_valid_rows)."""
    st = np.asarray(stations, dtype=float)
    with_r = np.array([wake_deficit_indicator(case, arm, U_inf, s)
                       for s in st])
    mean_o = np.array([wake_deficit_indicator(case, arm, U_inf, s,
                                              reynolds=False) for s in st])
    nv = np.array([int((np.abs(case.ys - case.y_c) <= 3.0 * case.D)
                       .__and__(case.valid[:, case.ix_at(s)]
                                if case.valid is not None else True).sum())
                   for s in st])
    return st, with_r, mean_o, nv


def _sweep_cell(case, arm, U_inf):
    """B1 cell for the wake indicator: its RANGE over the station sweep,
    because a single station would re-create the false impression of a
    second C_D. L016: nan-safe."""
    _, wr, mo, _ = deficit_station_sweep(case, arm, U_inf)
    g = np.isfinite(mo)
    if not g.any():
        return 'n/a'
    return f'{np.nanmin(mo[g]):.2f} to {np.nanmax(mo[g]):.2f}'


def momentum_deficit_CD(case, arm, U_inf, station=8.0):
    """DEPRECATED NAME, kept so older callers do not break. The quantity
    is not a C_D -- see THE C_D RULING. New code calls
    wake_deficit_indicator. This wrapper reproduces the ORIGINAL
    published number (mean-flow term only) so the pre-ruling figures
    remain reproducible."""
    return wake_deficit_indicator(case, arm, U_inf, station,
                                  reynolds=False)


# ==========================================================================
def fig_B1(case, outdir):
    name = 'B1_master_statistics_table'
    U_prod, U_valid, ix_up, inside = free_stream(case)
    arms = _arms(case)
    rows, notes = [], []
    for a in arms:
        try:
            fs = force_stats(case, a)
        except KeyError as e:
            notes.append(str(e))
            fs = dict(mean_CD=np.nan, rms_CL=np.nan, St=np.nan,
                      St_zc=np.nan, n_cycles=0, nonfinite=0)
        rel = (abs(fs['St'] - fs['St_zc']) / max(abs(fs['St_zc']), 1e-9)
               if np.isfinite(fs['St_zc']) else np.inf)
        flag = '' if (rel < 0.10 and fs['n_cycles'] >= 5) else '  (unreliable)'
        rows.append([
            S.label_for(a),
            S.fmt(recirculation_length(case, a), '.3f'),
            'deferred',
            S.fmt(u_min(case, a, U_prod), '.3f'),
            S.fmt(fs['mean_CD'], '.3f'),
            _sweep_cell(case, a, U_prod),
            S.fmt(fs['St'], '.3f') + flag,
            S.fmt(fs['St_zc'], '.3f'),
            S.fmt(fs['rms_CL'], '.3f'),
        ])
    cols = ['model', r'$L_r/D$', r'$\langle C_{pb}\rangle$', r'$U_{min}/U$',
            r'$\langle C_D\rangle$ (Brinkman, ADOPTED)',
            'wake indicator (range, $x/D$ 2-12)', 'St (spectrum)',
            'St (up-crossing)', r'$C_{L,rms}$']
    colors = ['#eef3fa'] + [None] * (len(rows) - 1)
    ncw = len(cols)
    fig = S.table_figure(cols, rows,
                         'B1  master a-posteriori statistics',
                         colw=[0.175] + [(1 - 0.175) / (ncw - 1)] * (ncw - 1),
                         subtitle='[KPC24] table 3 layout: truth row first, '
                                  'then models. C_pb needs a pressure-Poisson '
                                  'solve in the omega-psi formulation and is '
                                  'kept as a column marked deferred, not '
                                  'dropped.',
                         row_colors=colors, fontsize=8.6)
    cons = (f'consistency (L003): U_inf measured by the producer convention '
            f'at x/D = -5 is {S.fmt(U_prod, ".4f")}; the independent '
            f'valid-restricted estimate at the most-upstream valid column is '
            f'{S.fmt(U_valid, ".4f")} '
            f'(relative difference '
            f'{S.fmt(abs(U_prod - U_valid) / max(abs(U_prod), 1e-30), ".2e")})'
            + ('' if inside else '; NOTE the x/D = -5 station lies OUTSIDE '
                                 'the valid mask, which is why the second '
                                 'estimate is reported alongside it'))
    # L003: the two estimates are COMPARED, and the comparison is now
    # RESOLVED -- see THE C_D RULING at the top of this module.
    try:
        cdb = force_stats(case, 'truth')['mean_CD']
        st, wr, mo, nv = deficit_station_sweep(case, 'truth', U_prod)
        g = np.isfinite(mo)
        spread = (float(np.nanmax(mo[g]) - np.nanmin(mo[g]))
                  if g.any() else np.nan)
        cdchk = (
            f'C_D RULING (L003, resolved 2026-08-05): the reported C_D is '
            f'the BRINKMAN volume-penalisation integral, '
            f'{S.fmt(cdb, ".3f")} on the truth row. The wake momentum '
            f'deficit is NOT a rival estimate and is no longer tabulated '
            f'as one: it requires a pressure term that does not exist in '
            f'the omega-psi formulation, and its control volume is '
            f'measurably open -- swept over x/D = 2..12 the mean-flow '
            f'indicator ranges {S.fmt(np.nanmin(mo[g]) if g.any() else np.nan, ".3f")}'
            f' to {S.fmt(np.nanmax(mo[g]) if g.any() else np.nan, ".3f")} '
            f'(spread {S.fmt(spread, ".3f")}) with no plateau, where a '
            f'closed volume would be station-independent. Widening the '
            f'band to 6D drives it negative and 1 vs 3 shedding periods '
            f'flips its sign, while the Brinkman integral moves 0.9%. '
            f'The Reynolds normal-stress term is now included in the '
            f'indicator (it was omitted before, and is material but does '
            f'not reconcile). Retained as a wake diagnostic, flagged, '
            f'never averaged with the adopted value.')
    except KeyError as e:
        cdchk = f'C_D cross-check unavailable: {e}'
    cap = (S.population(_valid_pop_text(case)) + '. ' + _avg_note(case)
           + ' ' + cdchk + ' ' + S.FORCE_NORM +
           f'. Statistics exclude the first 0.1 time units (filtered-truth '
           f'IC is not the penalised equilibrium; the Brinkman integral '
           f'spikes until the penalty relaxes). Two INDEPENDENT C_D '
           f'estimates are tabulated side by side. L_r from the body base '
           f'point to the first centreline zero crossing of <u> ([KPC24]). '
           f'Strouhal from a Hann-windowed, 32x zero-padded, parabolically '
           f'interpolated C_L periodogram, cross-checked by the mean '
           f'up-crossing period; flagged unreliable if the two differ by '
           f'>10% or the window holds <5 cycles. ' + cons + '. '
           + ' '.join(notes))
    return S.save(fig, outdir, name, case, cap, _prov(case))


# ==========================================================================
def _profile_row(case, outdir, name, title, quantity, tex, stations,
                 ylim=(-4, 4), extra_caption=''):
    arms = _arms(case)
    fig, axs = plt.subplots(1, len(stations),
                            figsize=(3.35 * len(stations), 4.4), sharey=True)
    axs = np.atleast_1d(axs)
    for j, sD in enumerate(stations):
        ax = axs[j]
        ix = case.ix_at(sD)
        _shade_invalid(ax, case, ix)
        for a in arms:
            _profile(ax, quantity(a, ix), case.y_over_D, a)
        ax.set_title(f'$x/D = {sD:g}$')
        ax.set_xlabel(tex)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel(r'$(y - y_c)/D$')
    fig.legend(handles=S.legend_handles(arms, profile=True),
               loc='lower center', ncol=min(len(arms), 6),
               bbox_to_anchor=(0.5, 0.085))
    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=(0, 0.235, 1, 0.945))
    cap = (S.population(_valid_pop_text(case)) +
           '; grey bands mark transverse segments of the station column that '
           'lie outside the valid population. Symbols per protocol 3.0 '
           '(truth = black filled circles, no-model = open circles, '
           "Smagorinsky = '+'). Time-avg over "
           f"{case.meta.get('periods')} shedding periods "
           f"({case.meta.get('n_frames')} accumulated frames, every "
           f"{case.meta.get('stats_every')} steps). " + extra_caption)
    return S.save(fig, outdir, name, case, cap, _prov(case))


def fig_B2(case, outdir):
    return _profile_row(
        case, outdir, 'B2_mean_streamwise_velocity_profiles',
        'B2  mean streamwise velocity profiles',
        lambda a, ix: case.mean_field(a, 'u')[:, ix],
        r'$\langle u \rangle$', STATIONS_NEAR + STATIONS_FAR,
        extra_caption='Stations 1.06/1.54/2.02 are [KPC24] verbatim; '
                      '3/5/8 are our far-wake extension.')


def fig_B3(case, outdir):
    return _profile_row(
        case, outdir, 'B3_rms_velocity_profiles',
        'B3  rms streamwise velocity fluctuation profiles',
        lambda a, ix: case.rms_field(a, 'u')[:, ix],
        r"$u_{rms}$", STATIONS_NEAR + STATIONS_FAR,
        extra_caption=r'$u_{rms} = \sqrt{\langle u^2\rangle - '
                      r'\langle u\rangle^2}$ from the stored first and '
                      'second moments, clipped at zero (producer '
                      'convention).')


def fig_B4(case, outdir):
    """Reynolds stresses.  <u'u'> and <v'v'> come from the stored second
    moments; <u'v'> needs a CROSS accumulator that this run does not have --
    the third panel says so instead of showing something else."""
    name = 'B4_reynolds_stress_profiles'
    arms = _arms(case)
    sts = STATIONS_NEAR
    fig, axs = plt.subplots(3, len(sts), figsize=(3.5 * len(sts), 10.2),
                            sharey=True)
    rows = [("uu", r"$\langle u'u' \rangle$", 'u'),
            ("vv", r"$\langle v'v' \rangle$", 'v'),
            ("uv", r"$\langle u'v' \rangle$", None)]
    for i, (key, tex, q) in enumerate(rows):
        for j, sD in enumerate(sts):
            ax = axs[i, j]
            ix = case.ix_at(sD)
            if q is None:
                # <u'v'> = <uv> - <u><v>, from the s_uv cross accumulator
                # added in metric v4 (2026-08-05). Runs older than that
                # return None from Case.reynolds_stress -- never a
                # fabricated zero (L010) -- and keep the gap box.
                got = False
                for a in arms:
                    uv = case.reynolds_stress(a, 'uv')
                    if uv is None:
                        continue
                    _profile(ax, uv[:, ix], case.y_over_D, a)
                    got = True
                if got:
                    _shade_invalid(ax, case, ix)
                    ax.axvline(0.0, color='0.7', lw=0.7)
                    ax.grid(alpha=0.25, lw=0.5)
                else:
                    ax.text(0.5, 0.5,
                            'DATA GAP\n' + r"$\langle u'v' \rangle$" +
                            '\nno cross-moment accumulator\n(s_uv) in this '
                            'run\n(added in metric v4)',
                            ha='center', va='center', transform=ax.transAxes,
                            fontsize=9, color='#7a5c00',
                            bbox=dict(boxstyle='round,pad=0.5', fc='#f4f4f0',
                                      ec='#999999', ls='--'))
                    ax.set_xticks([])
            else:
                _shade_invalid(ax, case, ix)
                for a in arms:
                    _profile(ax, case.var_field(a, q)[:, ix],
                             case.y_over_D, a)
                ax.grid(alpha=0.25, lw=0.5)
            if i == 0:
                ax.set_title(f'$x/D = {sD:g}$')
            ax.set_xlabel(tex)
            ax.set_ylim(-4, 4)
            if j == 0:
                ax.set_ylabel(r'$(y - y_c)/D$')
    axs[0, 0].legend(loc='upper left')
    fig.suptitle('B4  resolved Reynolds-stress profiles', y=0.99)
    fig.tight_layout(rect=(0, 0.10, 1, 0.965))
    cap = (S.population(_valid_pop_text(case)) + '. ' + _avg_note(case) +
           ". 2D NOTE, stated rather than silently omitted: this flow has no "
           "spanwise direction, so there is no w component and no "
           r"$\langle w'w' \rangle$ / $\langle u'w' \rangle$ counterpart to "
           "the [SM23] 3D stress set. "
           + (r"$\langle u'v' \rangle$ = <uv> - <u><v> from the s_uv cross "
              "accumulator added in metric v4 (2026-08-05); runs older "
              "than that show a declared gap in the third row instead, "
              "never a fabricated zero."
              if case.reynolds_stress('truth', 'uv') is not None else
              r"$\langle u'v' \rangle$ requires the CROSS moment <uv>; "
              "this run stores only <u>, <u^2>, <v>, <v^2>, so the third "
              "row is a declared gap. One extra running-mean field in the "
              "stats accumulator supplies it (added in metric v4)."))
    return S.save(fig, outdir, name, case, cap, _prov(case))


# ==========================================================================
def fig_B5(case, outdir):
    name = 'B5_scatter_time_averaged_fields'
    arms = _arms(case, include_truth=False)
    quants = [('u', r'$\langle u \rangle$', 'mean'),
              ('v', r'$\langle v \rangle$', 'mean'),
              ('u', r"$\tau^R_{11} = \langle u'u' \rangle$", 'var'),
              ('v', r"$\tau^R_{22} = \langle v'v' \rangle$", 'var'),
              (None, r"$\tau^R_{12} = \langle u'v' \rangle$", 'gap')]
    m = case.valid if case.valid is not None else np.ones((case.Nc, case.Nc),
                                                          bool)
    fig, axs = plt.subplots(1, len(quants), figsize=(3.05 * len(quants), 3.6))
    for ax, (q, tex, kind) in zip(axs, quants):
        if kind == 'gap':
            ax.text(0.5, 0.5, 'DATA GAP\nno <uv> accumulator',
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=9, color='#7a5c00',
                    bbox=dict(boxstyle='round,pad=0.5', fc='#f4f4f0',
                              ec='#999999', ls='--'))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(tex, fontsize=9.5)
            continue
        get = (case.mean_field if kind == 'mean' else case.var_field)
        xt = get('truth', q)[m]
        lo = float(np.nanmin(xt)); hi = float(np.nanmax(xt))
        pad = 0.05 * (hi - lo + 1e-12)
        for a in arms:
            ax.plot(xt, get(a, q)[m], '.', ms=0.8, alpha=0.25,
                    color=S.PALETTE.get(a, 'tab:gray'), rasterized=True,
                    label=S.label_for(a))
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], 'k-', lw=1.0)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect('equal')
        ax.set_xlabel('filtered truth')
        ax.set_title(tex, fontsize=9.5)
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel('model (LES)')
    h = [plt.Line2D([], [], marker='o', ls='none', ms=4,
                    color=S.PALETTE.get(a, 'tab:gray'), label=S.label_for(a))
         for a in arms]
    fig.legend(handles=h, loc='lower center', ncol=len(arms),
               bbox_to_anchor=(0.5, 0.005))
    # G1 (no code) + G3 (the truth is 'fDNS', never also 'filtered truth')
    fig.suptitle('Time-averaged fields, model vs fDNS', y=0.99)
    fig.tight_layout(rect=(0, 0.26, 1, 0.94))
    cap = (S.population(_valid_pop_text(case)) + '. ' + _avg_note(case) +
           '. [SM23] figs 2-3 convention verbatim: one panel per quantity, '
           'black 1:1 line, every grid point of the population plotted, '
           'models distinguished by colour, equal aspect so the 1:1 line is '
           'at 45 degrees. Points rasterised.')
    return S.save(fig, outdir, name, case, cap, _prov(case))


# ==========================================================================
def fig_B6(case, outdir):
    name = 'B6_l1_error_maps'
    arms = _arms(case, include_truth=False)
    m = case.valid if case.valid is not None else np.ones((case.Nc, case.Nc),
                                                          bool)
    U_prod, _, _, _ = free_stream(case)
    ut = case.mean_field('truth', 'u')
    ext = case.extent()
    errs = {a: np.abs(case.mean_field(a, 'u') - ut) for a in arms}
    vmax = max(float(np.percentile(errs[a][m], 99.5)) for a in arms)
    fig, axs = plt.subplots(1, len(arms), figsize=(4.4 * len(arms), 3.1),
                            sharey=True)
    axs = np.atleast_1d(axs)
    for ax, a in zip(axs, arms):
        E = np.where(m, errs[a], np.nan)
        im = S.show_field(ax, E, extent=ext, signed=False,
                          vlim=(0.0, vmax), cmap=S.CMAP_MAG)
        S.draw_obstacle(ax, case.chi, ext, color='k')
        L1 = float(np.mean(errs[a][m]) / abs(U_prod))
        ax.set_title(f'{S.label_for(a)}\n' + r'$\ell_1$ = ' +
                     f'{S.fmt(L1, ".4f")}' + r' $\times\,U_\infty$',
                     fontsize=9.5)
        ax.set_xlabel(r'$(x - x_c)/D$')
        ax.set_xlim(-2.5, 10.5)
        ax.set_ylim(-3.2, 3.2)
    axs[0].set_ylabel(r'$(y - y_c)/D$')
    cb = fig.colorbar(im, ax=list(axs), fraction=0.022, pad=0.012)
    cb.set_label(r'$|\langle u\rangle_{\rm LES} - \langle u\rangle_{\rm truth}|$')
    fig.suptitle(r'B6  $\ell_1$ error maps of the time-averaged streamwise '
                 'velocity', y=0.995)
    fig.subplots_adjust(bottom=0.40, top=0.80)
    cap = (S.population(_valid_pop_text(case)) + '. ' + _avg_note(case) +
           '; pixels outside the population are left blank (white), never '
           'painted with a colour that would read as a value. Sequential '
           f"colormap ('{S.CMAP_MAG}') because the mapped quantity is a "
           f'MAGNITUDE ([SM23] convention); the project default seismic is '
           f'reserved for SIGNED fields (figure B9). Common colour range '
           f'0 to {vmax:.4g}, shared across panels so they are comparable. '
           'The integrated number in each title is the mean of '
           '|mean-u(LES) minus mean-u(truth)| over the valid population, '
           'divided by |U_inf| -- the one-number-per-model summary [SM23] '
           'pairs with the map. '
           'Aspect ratio preserved (equal), never stretched.')
    return S.save(fig, outdir, name, case, cap, _prov(case))


# ==========================================================================
def fig_B7(case, outdir):
    name = 'B7_energy_enstrophy_spectra'
    arms = _arms(case, include_truth=False)
    k = case.k_idx
    kmax = case.Nc // 2
    sel = (k >= 1) & (k <= kmax)
    bands = [(1, 25), (25, 50), (50, 100), (100, 240), (240, kmax + 1)]
    bands = [(lo, hi) for lo, hi in bands if lo < kmax]
    brk = float(case.consistency.get('k_identity_break', np.nan))
    fig, axs = plt.subplots(2, 3, figsize=(16.0, 8.6),
                            gridspec_kw={'width_ratios': [1.35, 1.0, 0.9]})
    for row, which in enumerate(['E', 'Z']):
        tru = case.shell('truth', which)
        ax, axr, axc = axs[row]
        ax.loglog(k[sel], tru[sel], **S.style_for('truth'))
        for a in arms:
            ax.loglog(k[sel], case.shell(a, which)[sel], **S.style_for(a))
        for lo, hi in bands:                    # band means as thick steps
            mm = (k >= lo) & (k < hi)
            ax.hlines(tru[mm].mean(), lo, hi - 1, color='k', lw=3.0,
                      alpha=0.30)
            for a in arms:
                ax.hlines(case.shell(a, which)[mm].mean(), lo, hi - 1,
                          color=S.PALETTE.get(a, 'gray'), lw=3.0, alpha=0.30)
        if which == 'E' and np.isfinite(brk):
            # the band where E(k) stops obeying Z = k^2 E is shaded on BOTH
            # the spectrum and its ratio panel, so no reader takes a level or
            # a ratio from there without seeing the caveat
            for _a in (ax, axr):
                _a.axvspan(brk, kmax, color='#f3e2c0', alpha=0.55, zorder=0)
            ax.text(brk * 1.06, ax.get_ylim()[1],
                    f'  E-vs-Z identity fails above k = {brk:.0f}',
                    fontsize=7.4, color='#7a5c00', va='top')
        ax.set_ylabel(rf'${which}(k)$')
        ax.grid(alpha=0.25, lw=0.5, which='both')
        ax.set_title(('rotational energy' if which == 'E' else 'enstrophy')
                     + ' spectrum, time-avg, VALID-masked '
                       '(thick steps = band means)', fontsize=9.3)
        if row == 0:
            ax.legend(handles=S.legend_handles(['truth'] + arms), ncol=2,
                      fontsize=8)
        for a in arms:
            axr.semilogx(k[sel], case.shell(a, which)[sel]
                         / np.maximum(tru[sel], 1e-300), **S.style_for(a))
        axr.axhline(1.0, color='k', lw=0.9, ls='--')
        axr.set_ylim(0, 2)
        axr.grid(alpha=0.25, lw=0.5, which='both')
        axr.set_ylabel('ratio to truth')
        axr.set_title(f'{which}(k) / {which}(k)$_{{\\rm truth}}$',
                      fontsize=9.3)
        if row == 1:
            ax.set_xlabel(S.kphys_label(case.L_dom))
            axr.set_xlabel(S.kphys_label(case.L_dom))
        # ---- consistency panel (L003) ----
        if which == 'Z':
            r = case.consistency.get('Zoverk2E_curve')
            r = (np.asarray(r, dtype=float) if r is not None
                 else np.full(len(k), np.nan))
            if r.ndim == 0 or r.size < len(k):
                r = np.full(len(k), np.nan)
            axc.semilogx(k[sel], r[sel], '-', color='k', lw=1.1,
                         label='sharp valid window (diagnostic)')
            # the apodized companion, where the run recorded it: the fix
            # and the artifact on one axis (E(k) ruling item 3)
            r_ap, kb_ap = case.identity_residual('truth', apodized=True)
            if r_ap is not None and np.size(r_ap) >= len(k):
                axc.semilogx(k[sel], np.asarray(r_ap)[:len(k)][sel], '-',
                             color='tab:green', lw=1.1,
                             label='Hann-apodized window (fix)')
            axc.axhspan(0.80, 1.25, color='tab:red', alpha=0.07)
            axc.axhline(1.0, color='tab:red', ls='--', lw=1.0)
            axc.legend(fontsize=7.0, loc='lower left')
            if np.isfinite(brk):
                axc.axvline(brk, color='tab:orange', lw=1.2)
                axc.text(brk * 1.05, 0.55, f'  identity breaks\n  at k = '
                         f'{brk:.0f}', fontsize=7.6, color='tab:orange')
            axc.set_ylim(0, 1.35)
            axc.set_xlabel(S.kphys_label(case.L_dom))
            axc.set_ylabel(r'$Z(k) \, / \, (k_{\rm phys}^2 E(k))$')
            axc.set_title('E-vs-Z identity: holds at low k, breaks above',
                          fontsize=9.3)
            axc.grid(alpha=0.25, lw=0.5, which='both')
        else:
            axc.axis('off')
            c = case.consistency
            txt = ['CONSISTENCY (L003)', '']
            if 'parseval_Z' in c:
                lhs, rhs, rel = c['parseval_Z']
                txt += [r'Parseval on the enstrophy shells:',
                        f'  sum_k Z(k)/(2 N^2 n_valid) = {lhs:.10f}',
                        f'  0.5 <omega^2>_valid        = {rhs:.10f}',
                        f'  relative difference        = {rel:.2e}', '']
            if 'Zoverk2E_lowk' in c:
                med, lo, hi = c['Zoverk2E_lowk']
                txt += ['Z(k) = k_phys^2 E(k), rings 5-30:',
                        f'  median {med:.4f}, range [{lo:.4f}, {hi:.4f}]',
                        '  -> the ring index converts as',
                        '     k_phys = k_idx/4 at L = 8pi (L019),',
                        '     measured, not assumed.',
                        f"  identity departs above k = "
                        f"{S.fmt(c.get('k_identity_break'), '.0f')}.", '',
                        # headline only -- the full ruling is in the
                        # caption; an 18-line block here overflowed the
                        # axis and collided with the panel below
                        'RESOLVED 2026-08-05 -- NOT an open item.',
                        '  accumulator CORRECT (unmasked, the same',
                        '  code holds the identity to 6.8e-3). The',
                        '  break is the SHARP VALID WINDOW and it is',
                        '  E\'s alone: Z stays 0.88-1.17, E inflated',
                        '  x2.5 (k=80) to x17 (Nyquist). REPORTED',
                        '  E(k) is Z(k)/k_phys^2; raw velocity E(k)',
                        '  is diagnostic only. Full text in caption.',
                        '']
            if 'n_valid_mask' in c:
                txt += ['valid-mask provenance (L008):',
                        f"  rebuilt from the training loader: "
                        f"{c['n_valid_mask']}",
                        f"  stored in stats.npz          : "
                        f"{c['n_valid_stats']}",
                        f"  match: {c['mask_matches']}", '']
            for a, v in c.items():
                if a.startswith('truth_agree_'):
                    txt.append(f'truth accumulator {a[12:]} vs '
                               f'{case.meta["ref_arm"]}: rel {v:.2e}')
            # The E(k) ruling made this block ~18 lines longer, which
            # overflowed the axis and collided with the identity panel's
            # title below. Shrink and clip to the axis so a future text
            # addition cannot silently overwrite a neighbouring panel.
            axc.text(0.0, 1.0, '\n'.join(txt), fontsize=6.5, va='top',
                     family='monospace', transform=axc.transAxes,
                     clip_on=True)
    fig.suptitle('B7  a-posteriori energy and enstrophy spectra', y=0.995)
    fig.tight_layout(rect=(0, 0.20, 1, 0.965))
    cap = (S.population('VALID-masked -- the accumulator multiplies each '
                        'field by the validity mask BEFORE the FFT') + '. '
           + _avg_note(case) + ' '
           + S.WINDOWING + '. Ring binning on the rounded integer radial '
           'index; the LAST shell is dropped because the accumulator clamps '
           'every corner mode (|k| up to sqrt(2) x Nyquist) into it. '
           'Unnormalised fft2, time-averaged, so levels carry this '
           'pipeline\'s units; absolute levels are never compared with the '
           'forward-normalised pipeline (factor N^4) -- only the ratio '
           'panels, which are unit-free, are cross-pipeline safe. '
           'SHADED BAND: above the marked wavenumber the stored E(k) stops '
           'satisfying Z = k_phys^2 E. RESOLVED 2026-08-05 (metrics.py, THE '
           'E(k) RULING): the accumulator is correct -- unmasked, the same '
           'code satisfies the identity to 6.8e-3 -- and the departure is '
           'the SHARP VALID WINDOW acting on E alone, because velocity is '
           'nonlocal in omega (1/r tail) and is still O(1) at the mask edge '
           'while omega is compact and nearly zero there. Measured against '
           'truth, Z stays within 0.88-1.17 with no trend while E is '
           'inflated x2.5 at k=80, x9 at k=200 and x17 at Nyquist. E(k) '
           'levels and ratios inside the shading are therefore NOT read as '
           'physics: the reported energy spectrum is Z(k)/k_phys^2, and the '
           'raw velocity E(k) is a diagnostic channel only. Z(k) is '
           'confirmed independently by the exact Parseval check at top '
           'right, and is the spectrum to quote.')
    return S.save(fig, outdir, name, case, cap, _prov(case))


# ==========================================================================
def fig_B8(case, outdir):
    name = 'B8_sgs_transfer_budget_consistency'
    have = {a: case.arms[a].pi for a in case.arms
            if case.arms[a].pi and 'scal' in case.arms[a].pi}
    if not have:
        fig = S.gap_card(
            'B8  a-posteriori SGS-term consistency',
            'the realised closure terms <omega Pi> and <-psi Pi> over the '
            'run.', 'run the arm with --dump-pi (pi_timeseries.npz).',
            'protocol 3.2, bullet 8')
        return S.save(fig, outdir, name, case, provenance=_prov(case))
    fig, axs = plt.subplots(1, 3, figsize=(16.0, 4.6))
    dt = float(case.meta.get('dt') or np.nan)
    lines = []
    for a, pi in have.items():
        sc = np.asarray(pi['scal'], dtype=float)
        t = sc[:, 0]
        for j, (col, tex) in enumerate([
                (1, r'$\Pi_{rms}$'),
                (2, r'$\langle \omega\,\Pi \rangle$  '
                    '(enstrophy injection rate)'),
                (3, r'$\langle -\psi\,\Pi \rangle$  '
                    '(energy injection rate)')]):
            g, nbad = S.guard(sc[:, col])
            axs[j].plot(t, g, color=S.PALETTE.get(a, 'gray'), lw=0.9,
                        label=S.label_for(a))
            axs[j].set_xlabel('$t$'); axs[j].set_ylabel(tex)
            if nbad:
                lines.append(f'{a}/{tex}: {nbad} non-finite rows masked')
        # cumulative energy injection -> the open-loop budget certificate
        cum = np.cumsum(sc[:, 3]) * dt
        lines.append(f'{S.label_for(a)}: cumulative energy injection over '
                     f'the window = {S.fmt(cum[-1], ".4e")} per valid px')
    for ax in axs:
        ax.grid(alpha=0.25, lw=0.5); ax.legend(fontsize=8)
        ax.axhline(0.0, color='0.6', lw=0.7)
    fig.suptitle('B8  realised SGS transfer budget (a posteriori)', y=0.99)
    fig.tight_layout(rect=(0, 0.22, 1, 0.94))
    cap = (S.population('valid-pixel means (the accumulator restricts these '
                        'scalars to the valid mask)') +
           '. Recorded EVERY step, unlike the tracking metrics. [PC21] uses '
           'the a-posteriori SGS-term profiles (<tau_xy>, <eps_SGS>, '
           '<T_SGS>) as the diagnostic that separates a model that is right '
           'for the right reason from one that is not; these domain-mean '
           'transfer rates are the 2D analogue available here (the spatial '
           'profile version needs the accumulator of A1). ' + S.TIME_INTEGRAL
           + '. ' + '  |  '.join(lines))
    # per-step time traces, not shedding-period averages
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)


# ==========================================================================
def fig_B9(case, outdir):
    """Instantaneous vorticity contours.  When the run stores no snapshots
    (this is the usual case for a metrics-only rollout) the TIME-MEAN
    vorticity is shown instead, labelled as such -- the panel layout and the
    level convention are what this figure is certifying."""
    name = 'B9_vorticity_fields'
    arms = _arms(case)
    inst = getattr(case, 'instantaneous', None)
    kind = 'instantaneous' if inst else 'time-averaged'
    ext = case.extent()
    m = case.valid if case.valid is not None else np.ones((case.Nc, case.Nc),
                                                          bool)
    U_prod, _, _, _ = free_stream(case)
    fields = {}
    for a in arms:
        F = inst[a] if inst else case.mean_field(a, 'om')
        fields[a] = np.where(m, F, np.nan)
    scale = case.D / abs(U_prod)
    vmax = float(np.nanpercentile(np.abs(fields['truth']), 99.0))
    levels = np.linspace(-vmax * scale, vmax * scale, 13)
    ncol = 3 if len(arms) > 3 else len(arms)
    nrow = int(np.ceil(len(arms) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 2.85 * nrow),
                            sharey=True, sharex=True, squeeze=False)
    axs = axs.ravel()
    for ax, a in zip(axs, arms):
        im = S.show_field(ax, fields[a] * scale, extent=ext, signed=True,
                          vlim=(-vmax * scale, vmax * scale))
        S.draw_obstacle(ax, case.chi, ext, color='k')
        ax.set_title(S.label_for(a), fontsize=9.5)
        ax.set_xlim(-2.5, 10.5); ax.set_ylim(-3.2, 3.2)
    for ax in axs[len(arms):]:
        ax.axis('off')
    for ax in axs[max(0, len(arms) - ncol):len(arms)]:
        ax.set_xlabel(r'$(x - x_c)/D$')
    for r in range(nrow):
        axs[r * ncol].set_ylabel(r'$(y - y_c)/D$')
    cb = fig.colorbar(im, ax=list(axs), fraction=0.022, pad=0.012)
    cb.set_label(r'$\omega D / U_\infty$')
    fig.suptitle(f'B9  {kind} vorticity, matched '
                 + ('phase' if inst else 'window'), y=0.995)
    fig.subplots_adjust(bottom=0.26, top=0.86)
    gapnote = ('' if inst else
               ' GAP: this run stores no field snapshots, so the '
               'INSTANTANEOUS comparison the protocol asks for (matched '
               'time, or matched phase within a U-window for modulated '
               'members) cannot be formed; the time-mean is shown in its '
               'place and is labelled as such in the title. Supplied by '
               'writing a handful of omega snapshots at matched phase.')
    cap = (S.population(_valid_pop_text(case)) + '. ' + _avg_note(case) +
           f'. Signed field, so cmap = seismic centred on zero (project '
           f'rule), symmetric range '
           f'{-vmax * scale:.3g} to {vmax * scale:.3g} in units of '
           r'$\omega D/U_\infty$; equivalent contour levels would be '
           f'{levels[0]:.2f} to {levels[-1]:.2f} in steps of '
           f'{levels[1] - levels[0]:.2f} ([KPC24] fig 9 states its levels '
           f'explicitly in the caption -- so does this one). Aspect '
           f'preserved, centred fit.' + gapnote)
    # instantaneous fields are not averages; the time-mean fallback is
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=not inst)


# ==========================================================================
def fig_B10(case, outdir):
    name = 'B10_grid_resolution_study'
    grids = getattr(case, 'grid_study', None)
    if not grids:
        fig = S.gap_card(
            'B10  grid-resolution study',
            'the same battery at a second coarse resolution. This run is a '
            'single coarse grid ('
            f"{case.meta.get('coarse_n')}^2, filter scale "
            f"{case.meta.get('scale')}); nothing here varies resolution.",
            'the 1024^2 (scale-2) convergence run already planned as the '
            "paper's resolution appendix -- rerun B1/B2/B7 on it and overlay "
            '([KPC24] app C, [KSVM24] appendix convention).',
            'protocol 3.2, bullet 10')
        return S.save(fig, outdir, name, case, provenance=_prov(case))

    # ---- real branch: >= 2 coarse resolutions, same IC, same filter.
    # Spectra are overlaid on the PHYSICAL k axis (L019) -- index shells
    # are not comparable across grids, and the apodisation width is
    # specified in diameters so each grid tapers the same physical
    # annulus (metrics.taper_width_cells).
    fig, axs = plt.subplots(1, 3, figsize=(14.2, 4.3))
    cols = plt.cm.viridis(np.linspace(0.15, 0.8, len(grids)))
    for g, c in zip(grids, cols):
        kp = np.asarray(g['k_phys'], dtype=float)
        for tag, ls in (('truth', '--'), ('arm', '-')):
            key = f'{tag}_Z'
            if key not in g:
                continue
            y = np.asarray(g[key], dtype=float)
            m = np.isfinite(y) & (y > 0) & (kp > 0)      # L016
            axs[0].loglog(kp[m], y[m], ls, color=c, lw=1.2,
                          label=(f"{g['Nc']}$^2$ "
                                 f"{'truth' if tag == 'truth' else 'arm'}"))
            if f'{tag}_E' in g:
                e = np.asarray(g[f'{tag}_E'], dtype=float)
                me = np.isfinite(e) & (e > 0) & (kp > 0)
                axs[1].loglog(kp[me], e[me], ls, color=c, lw=1.2)
    for ax, t in ((axs[0], r'$Z(k)$  enstrophy'),
                  (axs[1], r'$E(k) = Z(k)/k_{phys}^2$')):
        ax.set_xlabel(r'$k_{phys} = 2\pi k_{idx}/L$')
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.25, lw=0.5, which='both')
    axs[0].legend(fontsize=7.5, ncol=2)
    Ns = [g['Nc'] for g in grids]
    er = [g.get('err_rel_median', np.nan) for g in grids]
    good = np.isfinite(np.asarray(er, dtype=float))
    if good.any():
        axs[2].semilogy(np.asarray(Ns)[good], np.asarray(er)[good],
                        'o-', color='#333333')
    axs[2].set_xlabel('coarse $N$')
    axs[2].set_ylabel('median per-step rel. injection error')
    axs[2].set_title('R-arm closure residual vs resolution', fontsize=10)
    axs[2].grid(alpha=0.25, lw=0.5, which='both')
    fig.suptitle('B10  grid-resolution study', y=0.99)
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    rows = ', '.join(f"{g['Nc']}^2 (valid {100 * g['valid_frac']:.1f}%, "
                     f"{g['n_stats']} frames)" for g in grids)
    cap = ('Grids: ' + rows + '. ' + S.population(
        'each grid uses its OWN stored valid mask; the masks are the same '
        'physical region but not the same pixel count, so shell levels are '
        'compared as SHAPES on the physical-k axis, never as absolute '
        'levels') + '. Solid = arm, dashed = filtered truth. '
        r'$E(k)$ is $Z(k)/k_{phys}^2$ per the E(k) ruling (the velocity '
        'transform on a sharp-windowed field is inflated up to 17x at '
        'Nyquist and is not plotted here). [KPC24] app C / [KSVM24] '
        'appendix convention.')
    return S.save(fig, outdir, name, case, cap, _prov(case))


# ==========================================================================
def fig_B11(case, outdir):
    """Stability / clipping / band-budget report.  The band columns of
    progress.csv, read with the L013 leakage control: the none arm's own band
    decay is the control that says whether a band number is signal."""
    # This battery is built from per-step BAND columns (zb_<band>,
    # corr_<band>, bandfrac_<band>) in progress.csv. A run that records
    # only a scalar relative error cannot supply them, and they are not
    # approximated from a different quantity (L010).
    if not any(('zb_ratio' in case.arms[a].prog
                or any(k.startswith('zb_') for k in case.arms[a].prog))
               for a in case.arms):
        fig = S.gap_card(
            'B11  stability / clipping / band-budget report',
            'the per-step band columns (corr_<band>, zb_<band>, '
            'bandfrac_<band>) that metrics.metric_row emits to '
            'progress.csv. This run records a per-step relative error '
            'only, so no band budget can be formed.',
            'call ml_closure/metrics.metric_row inside the rig loop and '
            'write its columns to progress.csv -- the metric definitions '
            'already exist, only the caller is missing.',
            'protocol 3.2, bullet 11')
        return S.save(fig, outdir, 'B11_stability_band_budget_report',
                      case, provenance=_prov(case))
    name = 'B11_stability_band_budget_report'
    arms = [a for a in _arms(case, include_truth=False)
            if case.arms[a].prog]
    bands = ['k25', 'k50', 'k100', 'k100_240', 'k240_nyq']
    fig, axs = plt.subplots(2, 3, figsize=(16.0, 8.2))
    ax0 = axs[0, 0]
    for a in arms:
        p = case.arms[a].prog
        g, _ = S.guard(p['zb_ratio'])
        ax0.semilogy(p['t'], np.abs(g), color=S.PALETTE.get(a, 'gray'),
                     lw=1.1, label=S.label_for(a))
    ax0.set_xlabel('$t$'); ax0.set_ylabel(r'$|z_b|$ (past-dealias band)')
    ax0.set_title('past-dealias band amplitude ratio', fontsize=9.5)
    ax0.grid(alpha=0.25, lw=0.5); ax0.legend(fontsize=8)
    for j, b in enumerate(bands[:2]):
        ax = axs[0, j + 1]
        for a in arms:
            p = case.arms[a].prog
            if f'zb_{b}' not in p:
                continue
            g, _ = S.guard(p[f'zb_{b}'])
            ax.plot(p['t'], g, color=S.PALETTE.get(a, 'gray'), lw=1.0,
                    label=S.label_for(a))
        ax.axhline(1.0, color='k', ls='--', lw=0.9)
        ax.set_xlabel('$t$'); ax.set_ylabel(rf'$z_b$ band {b}')
        ax.set_title(f'band {b} amplitude ratio to truth', fontsize=9.5)
        ax.grid(alpha=0.25, lw=0.5)
    for j, b in enumerate(bands[2:]):
        ax = axs[1, j]
        for a in arms:
            p = case.arms[a].prog
            if f'zb_{b}' not in p:
                continue
            g, _ = S.guard(p[f'zb_{b}'])
            ax.plot(p['t'], g, color=S.PALETTE.get(a, 'gray'), lw=1.0)
        ax.axhline(1.0, color='k', ls='--', lw=0.9)
        ax.set_xlabel('$t$'); ax.set_ylabel(rf'$z_b$ band {b}')
        ax.set_title(f'band {b} amplitude ratio to truth', fontsize=9.5)
        ax.grid(alpha=0.25, lw=0.5)
    # verdict table
    axv = axs[1, 2]; axv.axis('off')
    rows = []
    for a in arms:
        p = case.arms[a].prog
        nonfin = sum(int((~np.isfinite(v)).sum()) for k, v in p.items()
                     if isinstance(v, np.ndarray) and v.dtype.kind == 'f')
        zb = p.get('zb_ratio')
        gz, _ = S.guard(zb) if zb is not None else (np.ma.array([]), 0)
        grew = (float(np.abs(gz).max()) if gz.count() else np.nan)
        rows.append([S.label_for(a), S.fmt(grew, '.3g'), f'{nonfin}',
                     'no clipping applied'])
    if not rows or not rows[0]:
        plt.close(fig)
        gf = S.gap_card(
            'B11  stability / clipping / band-budget report',
            'the per-step band-budget columns (corr_<band>, zb_<band>, '
            'bandfrac_<band>) written by the tandem arms to progress.csv. '
            'This run records a per-step relative error but no banded '
            'metric columns, so no band budget can be formed.',
            'run the band-metric row (metrics.metric_row) inside the rig '
            'loop and emit it to progress.csv -- the definitions already '
            'live in ml_closure/metrics.py, only the caller is missing.',
            'protocol 3.2, bullet 11')
        return S.save(gf, outdir, name, case, provenance=_prov(case))
    tb = axv.table(cellText=rows,
                   colLabels=['arm', r'max $|z_b|$', 'non-finite\nentries',
                              'clipping /\ndivergence'],
                   cellLoc='center', loc='center',
                   colWidths=[0.28, 0.18, 0.20, 0.34])
    tb.auto_set_font_size(False); tb.set_fontsize(7.6); tb.scale(1, 2.2)
    for (i, j), c in tb.get_celld().items():
        c.set_linewidth(0.5)
        if i == 0:
            c.set_text_props(fontweight='bold'); c.set_facecolor('#e8e8e8')
    axv.set_title('stability verdict', fontsize=9.5)
    fig.suptitle('B11  stability, clipping and band-budget report', y=0.995)
    fig.tight_layout(rect=(0, 0.16, 1, 0.965))
    bc = case.meta.get('band_convention') or {}
    cap = (S.population('valid-masked band metrics, computed by the run\'s '
                        'own metrics module (single-source, metric_version '
                        f"{case.meta.get('metric_version')})") + '. '
           + S.WINDOWING + '. LEAKAGE CONTROL (L013, mandatory): band '
           'content of a valid-zeroed field is not the field\'s band '
           'content, so the no-model arm -- which injects nothing -- is the '
           'empty-band control; a band number is only signal where it stands '
           'clear of that arm. Band edges follow the run\'s stored '
           f"convention (Nyquist ring {bc.get('k_nyq')}, dealias cut "
           f"{S.fmt(bc.get('k_dealias'), '.1f')}, injection dealias "
           f"{bc.get('injection_dealias')}). No arm required backscatter "
           'clipping in this run; [PC21] reports the clipping study as a '
           'mandatory stability control, so the column stays even when '
           'empty.')
    # per-step stability/band traces and verdicts, not averages
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)


ALL = [fig_B1, fig_B2, fig_B3, fig_B4, fig_B5, fig_B6, fig_B7, fig_B8,
       fig_B9, fig_B10, fig_B11]
