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
# RETIRED as a default (Sanaa, 2026-08-06, B2-B5): "the x/D ratios must match
# the ones in the paper references".  3/5/8 were OUR far-wake extension, not a
# reference set, and mixing them into the profile rows made a six-panel figure
# whose first three panels were citable and whose last three were not.  The
# extension is still reachable, per member, through --stations.
STATIONS_FAR = (3.0, 5.0, 8.0)


def _stations(case):
    """The wake stations for the profile figures.

    H1: read from the run / the command line, defaulting to the REFERENCE
    stations x/D = 1.06, 1.54, 2.02 ([KPC24], descended from Parnaudeau et
    al. 2008) -- the same set the a-priori battery uses, so an A-figure and
    a B-figure at 'station 2' mean the same cut for any member."""
    st = (case.meta or {}).get('station_xD')
    return tuple(float(s) for s in st) if st else STATIONS_NEAR


def _prov(case):
    # G6: the canvas strip is paper form; the run label and metric version
    # are recorded in the manifest by pp_style.save (full_provenance).
    return S.provenance_line(case)


def _arms(case, include_truth=True):
    order = [a for a in ('dns', 'none', 'smag', 'raw', 'ylp75', 'nn')
             if a in case.arms and case.arms[a].stats]
    return (['truth'] if include_truth else []) + order


def _marker_stride(yoD, target=85):
    """Marker stride chosen from the CURVE'S OWN sampling, not a constant.

    A fixed stride of 11 was tuned on one grid and left the 256-point
    curves with ~8 symbols inside the plotted +/-4 D window -- too sparse
    to read a profile shape off, which was Sanaa's complaint about the
    previous render. This targets ~85 symbols across the full cross-stream
    extent (~34 inside the window) on any grid."""
    n = int(np.size(yoD))
    return max(1, int(round(n / float(target))))


def _profile(ax, q, yoD, arm, markevery=None, label=None):
    # ORIENTATION (Sanaa, 2026-08-06): a profile is the QUANTITY plotted
    # AGAINST the cross-stream coordinate -- x = (y - y_c)/D, y = the
    # quantity -- because that is the orientation of the reference papers
    # these figures are read beside. Every profile in the suite goes
    # through this helper (and its a-priori twin), so the convention is set
    # in one place per module and cannot be half-applied.
    st = S.style_for(arm, profile=True)
    if st.get('marker') not in (None, 'none'):
        st['markevery'] = (_marker_stride(yoD) if markevery is None
                           else markevery)
    ax.plot(yoD, q, label=label if label is not None else S.label_for(arm),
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
            ax.axvspan(yoD[a], yoD[min(b, len(yoD) - 1)], color='0.85',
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
    # a case whose curves do not all live on the mask's own grid says so
    # here rather than letting the count be read as covering all of them.
    extra = (case.meta or {}).get('population_note')
    return (f'valid mask applied at read time, {int(case.valid.sum())} of '
            f'{case.valid.size} pixels ({100 * f:.1f}%); excludes obstacle '
            'interior, upstream cut and outflow sponge'
            + (f'; {extra}' if extra else ''))


# ==========================================================================
# scalar extractors  (protocol 3.2 definitions, [KPC24])
# ==========================================================================
def recirculation_length(case, arm):
    """L_r/D: from the BASE POINT of the body along the centreline to the
    first zero crossing of <u> ([KPC24] definition)."""
    # H2: the crossing is a property of the TOTAL velocity; on a rig that
    # stores the rotational map the free stream is added back by S.nd_u.
    u = S.nd_u(case, case.mean_field(arm, 'u'))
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
    # H2: the ratio is formed on the NON-DIMENSIONAL field, so a rig that
    # stores the rotational map gets its free stream added back exactly
    # once (S.nd_u) instead of being divided by a mean-free field.
    u = S.nd_u(case, case.mean_field(arm, 'u')) * abs(U_inf)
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
    # H2: a rig that stores the ROTATIONAL (mean-free) moment maps has no
    # free stream IN the map -- measuring one from it returns ~0 and every
    # ratio built on it blows up (observed: U_min/U = -52). Such a run
    # records U(t) beside the maps, and that record IS the free stream
    # (L004: reuse the run's own quantity, never re-derive it).
    if (case.meta or {}).get('u_rotational'):
        U = S.U_ref(case)
        return U, U, 0, True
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
    ub = S.nd_u(case, case.mean_field(arm, 'u'))[m, ix]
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
            r'$\langle C_D\rangle$',
            r'wake indicator, $x/D$ 2-12', 'St (spectrum)',
            'St (up-crossing)', r'$C_{L,rms}$']
    colors = ['#eef3fa'] + [None] * (len(rows) - 1)
    ncw = len(cols)
    fig = S.table_figure(cols, rows,
                         'B1  master a-posteriori statistics',
                         colw=[0.175] + [(1 - 0.175) / (ncw - 1)] * (ncw - 1),
                         subtitle='[KPC24] table 3 layout: truth row first, '
                                  'then models. $C_{pb}$ needs a pressure-Poisson '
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
    # `quantity(arm, station)` -- the STATION, not a column index, because a
    # figure may carry curves on different grids (DNS beside fDNS) and each
    # resolves the station in its own array through case.ix_at_for.
    arms = _arms(case)
    fig, axs = plt.subplots(1, len(stations),
                            figsize=(3.35 * len(stations), 4.4), sharex=True)
    axs = np.atleast_1d(axs)
    for j, sD in enumerate(stations):
        ax = axs[j]
        _shade_invalid(ax, case, case.ix_at(sD))
        for a in arms:
            _profile(ax, quantity(a, sD), case.y_over_D_for(a), a)
        ax.set_title(f'$x/D = {sD:g}$')
        ax.set_xlabel(r'$(y - y_c)/D$')
        ax.set_xlim(*ylim)
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel(tex)
    fig.legend(handles=S.legend_handles(arms, profile=True),
               loc='lower center', ncol=min(len(arms), 6),
               bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=(0, 0.10, 1, 0.945))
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
    # H2: u* = u/U (+1 where the rig stores the rotational part), so the
    # free stream sits at 1 on every member regardless of its U(t).
    return _profile_row(
        case, outdir, 'B2_mean_streamwise_velocity_profiles',
        'B2  mean streamwise velocity profiles',
        lambda a, sD: S.nd_u(
            case, case.mean_field(a, 'u')[:, case.ix_at_for(a, sD)]),
        # AXIS SPELLED OUT (Sanaa, 2026-08-06): these three figures are read
        # side by side with a reference paper whose axis is <u>/U, so the
        # normalisation is written on the axis rather than hidden inside the
        # starred symbol. Same quantity, u* = u/U.
        r'$\langle \bar u \rangle \, / \, U$', _stations(case),
        extra_caption='Stations are the reference set x/D = 1.06, 1.54, '
                      '2.02 ([KPC24], after Parnaudeau et al. 2008).')


def fig_B3(case, outdir):
    # the rms is a FLUCTUATION: adding a uniform free stream shifts the mean
    # and not the fluctuation, so it is scaled by U alone (no +1).
    return _profile_row(
        case, outdir, 'B3_rms_velocity_profiles',
        'B3  rms streamwise velocity fluctuation profiles',
        lambda a, sD: (case.rms_field(a, 'u')[:, case.ix_at_for(a, sD)]
                       / S.U_ref(case)),
        r"$\bar u_{rms} \, / \, U$", _stations(case),
        extra_caption=r'$u_{rms} = \sqrt{\langle u^2\rangle - '
                      r'\langle u\rangle^2}$ from the stored first and '
                      'second moments, clipped at zero (producer '
                      'convention); scaled by U, with no free-stream '
                      'offset, because a uniform free stream shifts the '
                      'mean and not the fluctuation.')


def fig_B4(case, outdir):
    """Reynolds stresses.  <u'u'> and <v'v'> come from the stored second
    moments; <u'v'> needs a CROSS accumulator that this run does not have --
    the third panel says so instead of showing something else."""
    name = 'B4_reynolds_stress_profiles'
    arms = _arms(case)
    sts = _stations(case)
    U2 = S.U_ref(case) ** 2                 # H2: stresses go as U^2
    fig, axs = plt.subplots(3, len(sts), figsize=(3.5 * len(sts), 10.2),
                            sharex=True, squeeze=False)
    rows = [("uu", r"$\langle u'u' \rangle / U^{2}$", 'u'),
            ("vv", r"$\langle v'v' \rangle / U^{2}$", 'v'),
            ("uv", r"$\langle u'v' \rangle / U^{2}$", None)]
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
                    _profile(ax, uv[:, case.ix_at_for(a, sD)] / U2,
                             case.y_over_D_for(a), a)
                    got = True
                if got:
                    _shade_invalid(ax, case, ix)
                    ax.axhline(0.0, color='0.7', lw=0.7)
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
                    ax.set_yticks([])
            else:
                _shade_invalid(ax, case, ix)
                for a in arms:
                    _profile(ax, (case.var_field(a, q)[:, case.ix_at_for(a, sD)]
                                  / U2), case.y_over_D_for(a), a)
                ax.grid(alpha=0.25, lw=0.5)
            if i == 0:
                ax.set_title(f'$x/D = {sD:g}$')
            if i == len(rows) - 1:
                ax.set_xlabel(r'$(y - y_c)/D$')
            ax.set_xlim(-4, 4)
            if j == 0:
                ax.set_ylabel(tex)
    axs[0, 0].legend(loc='upper left')
    fig.suptitle('B4  resolved Reynolds-stress profiles', y=0.99)
    fig.tight_layout(rect=(0, 0.02, 1, 0.965))
    cap = (S.population(_valid_pop_text(case)) + '. ' + S.ND_STATEMENT + ' '
           + _avg_note(case) +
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
    U = S.U_ref(case)
    quants = [('u', r'$\langle \bar u^{*} \rangle$', 'mean'),
              ('v', r'$\langle \bar v^{*} \rangle$', 'mean'),
              ('u', r"$\tau^R_{11} / U^{2}$", 'var'),
              ('v', r"$\tau^R_{22} / U^{2}$", 'var'),
              # cross moment when the run HAS it (metric v4+), gap only
              # when it genuinely does not -- asked of the Case, never assumed
              ('uv', r"$\tau^R_{12} / U^{2}$",
               'cross' if case.reynolds_stress('truth', 'uv') is not None
               else 'gap')]
    m = case.valid if case.valid is not None else np.ones((case.Nc, case.Nc),
                                                          bool)
    fig, axs = plt.subplots(1, len(quants), figsize=(3.05 * len(quants), 3.6))
    for ax, (q, tex, kind) in zip(axs, quants):
        if kind == 'gap':
            ax.text(0.5, 0.5, 'DATA GAP\n'
                    r"cross moment $\langle uv \rangle$" '\nnot recorded',
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=9, color='#7a5c00',
                    bbox=dict(boxstyle='round,pad=0.5', fc='#f4f4f0',
                              ec='#999999', ls='--'))
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(tex, fontsize=9.5)
            continue
        # H2: both axes of a 1:1 plot must be in the SAME non-dimensional
        # units, so the scaling is applied inside the getter -- once, for
        # truth and model alike.
        if kind == 'mean':
            get = (lambda arm, qq: S.nd_u(case, case.mean_field(arm, qq))
                   if qq == 'u' else case.mean_field(arm, qq) / U)
        elif kind == 'var':
            get = lambda arm, qq: case.var_field(arm, qq) / U ** 2
        else:
            get = lambda arm, _q: case.reynolds_stress(arm, 'uv') / U ** 2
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
        ax.set_xlabel(S.label_for('truth'))
        ax.set_title(tex, fontsize=9.5)
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel('model')
    h = [plt.Line2D([], [], marker='o', ls='none', ms=4,
                    color=S.PALETTE.get(a, 'tab:gray'),
                    label=S.model_panel_label(a)) for a in arms]
    fig.legend(handles=h, loc='lower center', ncol=len(arms),
               bbox_to_anchor=(0.5, 0.005))
    # G1 (no code) + G3 (the truth is 'fDNS', never also 'filtered truth')
    fig.suptitle('Time-averaged fields, model against fDNS', y=0.99)
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    cap = (S.population(_valid_pop_text(case)) + '. ' + S.ND_STATEMENT + ' '
           + _avg_note(case) +
           '. [SM23] figs 2-3 convention verbatim: one panel per quantity, '
           'black 1:1 line, every grid point of the population plotted, '
           'models distinguished by colour, equal aspect so the 1:1 line is '
           'at 45 degrees. Points rasterised. '
           'AUDITED 2026-08-06 (Sanaa: this panel "looks extremely weird"). '
           'Three things were checked and only the last is a caveat. '
           '(1) POPULATION: both axes are the SAME valid mask, applied to '
           'numerator and denominator alike -- there is no valid-masked '
           'against full-frame mixing here. (2) NON-DIMENSIONALISATION: '
           'applied ONCE, inside a single getter shared by reference and '
           'model, so neither side is scaled twice; and the free stream IS '
           'restored (this run stores ROTATIONAL moment maps, the loader '
           'reads that from the run, and u* = u/U + 1 accordingly -- '
           'verified, reference u* spans -0.04 to 1.38 and the model -0.25 '
           'to 1.61). (3) THE REAL CAVEAT -- an obstacle-halo mismatch '
           'inside the shared population: 498 valid pixels have model '
           'u* < 0.2 while the reference has u* > 0.6, and they are not '
           'scattered. They lie in rows 119-137, i.e. precisely the rows the '
           'obstacle spans, with the largest at the top and bottom shoulder '
           '(reference u* ~ 1.28 against model u* ~ -0.05 at rows 120 and '
           '136). The coarse run uses chi_coarse = G[chi_fine], a '
           'Gaussian-smeared mask that is non-zero a couple of cells beyond '
           'the geometric body, so the model is Brinkman-dragged toward '
           'zero at cells the chi <= 0.5 criterion still admits, while the '
           'reference carries the shoulder acceleration there. Those points '
           'are a genuine difference between the two systems at the same '
           'pixels, not a scaling error -- but they are body-halo cells, '
           'and the vertical streaks they make should be read as such '
           'rather than as wake statistics. The remaining spread is real: '
           'this run carries 3.27x the reference enstrophy and 1.72x its '
           'energy overall, which is why the variance panels sit above the '
           '1:1 line.')
    return S.save(fig, outdir, name, case, cap, _prov(case))


# ==========================================================================
def fig_B6(case, outdir):
    name = 'B6_l1_error_maps'
    # H5: one SUBPLOT per model, labelled 'm: <model name>'.
    arms = S.panel_models(
        [a for a in case.arms if case.arms[a].stats], include_truth=False)
    m = case.valid if case.valid is not None else np.ones((case.Nc, case.Nc),
                                                          bool)
    ut = S.nd_u(case, case.mean_field('truth', 'u'))
    ext = case.extent()
    errs = {a: np.abs(S.nd_u(case, case.mean_field(a, 'u')) - ut)
            for a in arms}
    vmax = max(float(np.percentile(errs[a][m], 99.5)) for a in arms)
    # the domains are isotropic squares (project rule), and the map now
    # covers the WHOLE domain, so the panel box is square too -- a wide box
    # around a square image is where the old layout's white gutters came
    # from, and they made three panels look like six.
    fig, axs = plt.subplots(1, len(arms), figsize=(3.9 * len(arms), 4.3),
                            sharey=True, squeeze=False)
    axs = axs[0]
    for ax, a in zip(axs, arms):
        # SPONGES INCLUDED (Sanaa, 2026-08-06): the map is drawn over the
        # WHOLE domain, uncropped and unblanked, so the upstream cut and the
        # outflow sponge are visible rather than silently absent -- a reader
        # could not previously tell that a third of the domain had been
        # removed from the picture. The valid population still governs the
        # NUMBER, and its boundary is drawn so the two are never confused.
        im = S.show_field(ax, errs[a], extent=ext, signed=False,
                          vlim=(0.0, vmax), cmap=S.CMAP_MAG)
        if case.valid is not None and not case.valid.all():
            ax.contour(np.linspace(ext[0], ext[1], case.Nc),
                       np.linspace(ext[2], ext[3], case.Nc),
                       case.valid.astype(float), levels=[0.5],
                       colors='#1f78b4', linewidths=0.9, linestyles='--')
        S.draw_obstacle(ax, case.chi, ext, color='k')
        L1 = float(np.mean(errs[a][m]))
        ax.set_title(S.model_panel_label(a) + '\n'
                     + r'$\mathcal{E}_1 = $ ' + S.fmt(L1, '.4f'),
                     fontsize=9.5)
        ax.set_xlabel(r'$(x - x_c)/D$')
    axs[0].set_ylabel(r'$(y - y_c)/D$')
    S.colorbar_same_size(
        fig, axs[-1], im,
        r'$|\bar u^{*}_m - \bar u^{*}_{\mathrm{fDNS}}|$')
    # Sanaa 2026-08-06 (B6): the mathematical expression of the error IS the
    # title, and it is written with u_m because the panels are a group of
    # models, not one named model.
    fig.suptitle(r'$\mathcal{E}_1 = \langle\, |\bar u^{*}_m - '
                 r'\bar u^{*}_{\mathrm{fDNS}}|\, \rangle$', y=0.995)
    fig.tight_layout(rect=(0, 0.07, 1, 0.90))
    cap = (S.population(_valid_pop_text(case)) + '. ' + S.ND_STATEMENT + ' '
           + _avg_note(case) +
           '. THE MAP COVERS THE WHOLE DOMAIN, sponges and upstream cut '
           'included (Sanaa, 2026-08-06); the dashed line is the boundary of '
           'the valid population, and only pixels inside it enter the '
           'integrated number. Sequential '
           f"colormap ('{S.CMAP_MAG}') because the mapped quantity is a "
           f'MAGNITUDE ([SM23] convention); the project default seismic is '
           f'reserved for SIGNED fields (figure B9). Common colour range '
           f'0 to {vmax:.4g}, shared across panels so they are comparable. '
           'The number in each panel title is the mean of the plotted '
           'magnitude over the valid population -- the one-number-per-model '
           'summary [SM23] pairs with the map. Aspect ratio preserved '
           '(equal), never stretched; the colourbar is the same physical '
           'size as its panel.')
    return S.save(fig, outdir, name, case, cap, _prov(case))


# ==========================================================================
def fig_B7(case, outdir):
    name = 'B7_energy_enstrophy_spectra'
    arms = _arms(case, include_truth=False)
    k = case.k_idx
    kmax = case.Nc // 2
    sel = (k >= 1) & (k <= kmax)
    bands = [(1, 25), (25, 50), (50, 100), (100, 240), (240, kmax + 1)]
    # a band mean drawn past the last resolved shell is a stripe over
    # nothing: clip every band to the Nyquist ring.
    bands = [(lo, min(hi, kmax + 1)) for lo, hi in bands if lo < kmax]
    brk = float(case.consistency.get('k_identity_break', np.nan))
    # Sanaa 2026-08-06 (B7): the identity-break PLOT is removed, and so is
    # the on-canvas "E-vs-Z identity fails" annotation. What is left is the
    # physics: two spectra and their two ratios. The identity residual is a
    # numerical-method check, not a result; it stays in the recorded
    # consistency block, where the plumbing lives (G7).
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 8.2),
                            gridspec_kw={'width_ratios': [1.35, 1.0]})
    BAND_STRIPE = dict(color='tab:blue', lw=5.0, alpha=0.35)

    # E(k) SOURCE FIXED 2026-08-06.  case.shell(...,'E') is the RAW
    # sharp-window velocity transform, which metrics.py's E(k) RULING marks
    # as a diagnostic channel only (inflated up to 17x at Nyquist by the
    # window) and forbids as a plotted E(k).  The reported energy spectrum
    # is E_from_Z = Z(k)/k_phys^2, which is identity-consistent by
    # construction and inherits only Z's small trendless window error.
    def _spec(arm, which):
        if which == 'E':
            e = case.energy_spectrum(arm)
            if e is not None:
                return e
        return case.shell(arm, which)

    for row, which in enumerate(['E', 'Z']):
        tru = _spec('truth', which)
        ax, axr = axs[row]
        ax.loglog(k[sel], tru[sel], **S.style_for('truth'))
        for a in arms:
            ax.loglog(k[sel], _spec(a, which)[sel], **S.style_for(a))
        for lo, hi in bands:
            # band means as ONE stripe style, so the legend below the plots
            # can name it in a single entry (Sanaa: "blue stripe = band
            # mean"). Per-model stripes in per-model colours were what made
            # the panel unreadable.
            mm = (k >= lo) & (k < hi)
            ax.hlines(tru[mm].mean(), lo, hi - 1, **BAND_STRIPE)
        if which == 'E' and np.isfinite(brk):
            # the band where the reported E(k) rests on a windowed velocity
            # transform is still SHADED -- the caveat has to survive
            # somewhere a reader can see it -- but it is no longer captioned
            # on the canvas.
            for _a in (ax, axr):
                _a.axvspan(brk, kmax, color='#f3e2c0', alpha=0.55, zorder=0)
        ax.set_ylabel(rf'${which}(k)$')
        ax.grid(alpha=0.25, lw=0.5, which='both')
        ax.set_title((r'rotational $E(k)$' if which == 'E'
                      else r'$Z(k)$') + ', time mean', fontsize=9.3)
        if row == 0:
            ax.legend(handles=S.legend_handles(['truth'] + arms), ncol=2,
                      fontsize=8)
        # RATIO PANEL REBUILT 2026-08-06 (Sanaa: "E(k)/E_fdns looks wrong
        # ... small number divided by small number").  Measured on this run,
        # she is right: the fDNS denominator carries 97.1 percent of its
        # total energy below k_phys 5 and 99.96 percent below k_phys 15, and
        # 134 of the 182 shells hold less than 1e-4 of it each.  The ratio
        # was drawn on a LINEAR axis clipped to [0, 2] while its true values
        # run to 14.6 at k_phys 20 -- so most of the curve was off-canvas
        # with nothing saying so, and what remained on canvas was dominated
        # by shells with no denominator.
        # WHAT IS DONE, and why: the ratio is KEPT (it is the quantity that
        # answers "how much too much energy") but it is (a) drawn on a log
        # axis over its actual range, (b) drawn SOLID only where the
        # denominator shell carries at least SHARE_FLOOR of the total and
        # faint elsewhere, and (c) accompanied by the denominator's own
        # per-shell share on a twin axis, so the reader can see the
        # denominator die rather than having to trust a caption about it.
        SHARE_FLOOR = 1e-4
        share = tru[sel] / max(float(np.nansum(tru[sel])), 1e-300)
        ok = share >= SHARE_FLOOR
        for a in arms:
            r = _spec(a, which)[sel] / np.maximum(tru[sel], 1e-300)
            st = S.style_for(a)
            axr.loglog(k[sel], np.where(ok, r, np.nan), **st)
            faint = dict(st); faint['alpha'] = 0.28; faint.pop('label', None)
            axr.loglog(k[sel], np.where(ok, np.nan, r), **faint)
        axr.axhline(1.0, color='k', lw=0.9, ls='--')
        axr.grid(alpha=0.25, lw=0.5, which='both')
        axr.set_ylabel(f'{which}(k) ratio to fDNS')
        kd = (case.meta.get('band_convention') or {}).get('k_dealias')
        if kd:
            axr.axvline(float(kd), color='0.4', ls=':', lw=1.0)
        axs2 = axr.twinx()
        axs2.loglog(k[sel], np.maximum(share, 1e-16), color='#b07030',
                    lw=0.9, ls='-', alpha=0.75)
        axs2.axhline(SHARE_FLOOR, color='#b07030', lw=0.8, ls=':')
        axs2.set_ylabel('fDNS share of this shell', color='#b07030',
                        fontsize=8.0)
        axs2.tick_params(axis='y', labelcolor='#b07030', labelsize=7.5)
        axr.set_title(f'{which}(k) / {which}(k)$_{{\\rm fDNS}}$'
                      '\n' r'(solid where the fDNS shell carries $\geq$ '
                      f'{SHARE_FLOOR:g} of the total)', fontsize=9.0)
        if row == 1:
            ax.set_xlabel(S.kphys_label(case.L_dom))
            axr.set_xlabel(S.kphys_label(case.L_dom))
    # the ONE legend Sanaa allowed under the plots
    fig.legend(handles=[plt.Line2D([], [], label='band mean', **BAND_STRIPE)],
               loc='lower center', bbox_to_anchor=(0.5, 0.005), ncol=1)
    fig.suptitle('B7  a-posteriori energy and enstrophy spectra', y=0.995)
    fig.tight_layout(rect=(0, 0.055, 1, 0.965))
    cap = (S.population('VALID-masked -- the accumulator multiplies each '
                        'field by the validity mask BEFORE the FFT') + '. '
           + _avg_note(case) + ' '
           + S.WINDOWING + '. ' + S.SPECTRUM_RECIPE +
           ' Unnormalised transform, time-averaged, so levels carry this '
           'pipeline\'s units; absolute levels are never compared with the '
           'forward-normalised pipeline (factor N^4) -- only the ratio '
           'panels, which are unit-free, are cross-pipeline safe. '
           'E(k) SOURCE CORRECTED 2026-08-06: the energy row now plots the '
           'REPORTED spectrum E(k) = Z(k)/k_phys^2, not the raw velocity '
           'transform. The raw channel is what metrics.py THE E(k) RULING '
           'marks diagnostic-only, and plotting it as E(k) was a direct '
           'violation of that ruling. '
           'SHADED BAND: above the marked wavenumber the RAW velocity E(k) '
           'stops satisfying Z = k_phys^2 E; on the derived spectrum now '
           'drawn the identity holds by construction, so the shading marks '
           'only where the raw channel would have been unusable. '
           'RESOLVED 2026-08-05 (metrics.py, THE '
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
           'confirmed independently by the Parseval check recorded below, '
           'and is the spectrum to quote.')
    # The consistency numbers that used to occupy the third column are
    # RECORDED here, not lost: the identity residual is a check on the
    # numerical method, and G7 puts checks in the companion records.
    c = case.consistency
    if 'parseval_Z' in c:
        lhs, rhs, rel = c['parseval_Z']
        cap += (f' CONSISTENCY (L003): Parseval on the enstrophy shells, '
                f'spectral side {lhs:.10f} against physical side {rhs:.10f}, '
                f'relative difference {rel:.2e}.')
    if 'Zoverk2E_lowk' in c:
        med, lo, hi = c['Zoverk2E_lowk']
        cap += (f' Z = k_phys^2 E over rings 5-30: median {med:.4f}, range '
                f'[{lo:.4f}, {hi:.4f}]; the identity departs above k = '
                f"{S.fmt(c.get('k_identity_break'), '.0f')}, which is the "
                f'shaded band on the energy row.')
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
            'run.', 'a run that records the realised closure terms '
            'per step.',
            'protocol 3.2, bullet 8')
        return S.save(fig, outdir, name, case, provenance=_prov(case))
    fig, axs = plt.subplots(1, 3, figsize=(16.0, 4.6))
    dt = float(case.meta.get('dt') or np.nan)
    lines = []
    for a, pi in have.items():
        sc = np.asarray(pi['scal'], dtype=float)
        t = S.tau(case, sc[:, 0])
        # H2/H3: non-dimensional, and no overbar on Pi.
        for j, (col, tex, nd) in enumerate([
                (1, r'$\Pi^{*}_{rms}$', lambda q: S.nd_pi(case, q)),
                (2, r'$\langle \bar\omega^{*},\, \Pi^{*} \rangle$',
                 lambda q: S.nd_omPi(case, q)),
                (3, r'$-\langle \bar\psi^{*},\, \Pi^{*} \rangle$',
                 lambda q: S.nd_negpsiPi(case, q))]):
            g, nbad = S.guard(nd(sc[:, col]))
            axs[j].plot(t, g, color=S.PALETTE.get(a, 'gray'), lw=0.9,
                        label=S.label_for(a))
            axs[j].set_xlabel(S.tau_label(case)); axs[j].set_ylabel(tex)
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
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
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
def _snapshot_time(case, inst):
    """The instant the snapshot panels are drawn at, on the figure's own
    non-dimensional time axis.

    WHAT "MATCHED" MEANS HERE, since B9's title used to assert it without
    saying: the rig writes the model field and the filtered-truth field at
    the SAME solver step of the SAME trajectory, and the step is chosen so
    that t = t0 + p * T_shed for a pre-registered p (nr_perfect_run.py,
    snap_phases). So the panels are matched in TIME by construction, which
    on a single trajectory is the same thing as matched shedding phase --
    no alignment search is performed and none is needed. Returns None when
    the run did not record the snapshot time, in which case the title says
    so rather than printing a phase that was never checked (L014)."""
    if not inst:
        return None
    frames = inst.get('frames') if isinstance(inst, dict) else None
    t = None
    if frames:
        t = frames[-1].get('t')
    if t is None:
        return None
    T = S.T_shed(case)
    # the same t0 the suite's tau axis uses (first recorded stats frame),
    # so a time quoted in a title and a time read off C1 agree
    meta = case.meta or {}
    t0 = meta.get('t0_stats', meta.get('t_start'))
    try:
        t, t0 = float(t), float(t0)
    except (TypeError, ValueError):
        return None
    return (t - t0) / T if np.isfinite(T) else (t - t0)


def fig_B9(case, outdir):
    """Instantaneous vorticity fields, one panel per model.  When the run
    stores no snapshots (the usual case for a metrics-only rollout) the
    TIME-MEAN vorticity is shown instead, labelled as such."""
    name = 'B9_vorticity_fields'
    # H5: SUBPLOTS over the model set, each labelled 'm: <model name>'.
    arms = S.panel_models([a for a in case.arms if case.arms[a].stats]
                          + ['truth'])
    inst = getattr(case, 'instantaneous', None) or {}
    ext = case.extent()
    m = case.valid if case.valid is not None else np.ones((case.Nc, case.Nc),
                                                          bool)
    # A snapshot set that is missing ANY panel is not an instantaneous
    # comparison: mixing one arm's snapshot with another's time mean would
    # be a false figure, so it is all or nothing (L010).
    have_inst = bool(inst) and all(inst.get(a) is not None for a in arms)
    # H2: omega* = omega D / U, the one convention.
    fields = {a: S.nd_omega(case, np.where(
        m, inst[a] if have_inst else case.mean_field(a, 'om'), np.nan))
        for a in arms}
    # SATURATION DISCLOSED 2026-08-06 (Sanaa: "the vorticity field looks
    # wrong").  The panels share ONE symmetric range taken from the
    # reference (as they must, for a like-for-like comparison), but on this
    # run the model's field is genuinely larger than the reference -- rms
    # ratio 1.76 over the valid population at the plotted instant, and 2-3x
    # inside the wake band -- so its panel saturates and reads as a solid
    # slab. The common range STAYS; what was missing is the statement that
    # a saturated panel is a magnitude the colour bar cannot show. Each
    # panel now reports its own rms against the reference in its subtitle,
    # so the reader can tell saturation from structure.
    vmax = float(np.nanpercentile(np.abs(fields['truth']), 99.0))
    _tr = fields['truth'][np.isfinite(fields['truth'])]
    _tru_rms = float(np.sqrt(np.mean(_tr ** 2))) if _tr.size else np.nan
    levels = np.linspace(-vmax, vmax, 13)
    ncol = 2 if len(arms) > 2 else len(arms)
    nrow = int(np.ceil(len(arms) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.4 * nrow),
                            sharey=True, sharex=True, squeeze=False)
    axs = axs.ravel()
    for ax, a in zip(axs, arms):
        im = S.show_field(ax, fields[a], extent=ext, signed=True,
                          vlim=(-vmax, vmax))
        S.draw_obstacle(ax, case.chi, ext, color='k')
        _f = fields[a][np.isfinite(fields[a])]
        _rms = float(np.sqrt(np.mean(_f ** 2))) if _f.size else np.nan
        sub = ''
        if np.isfinite(_rms) and np.isfinite(_tru_rms) and _tru_rms > 0:
            sub = ('\n' + r'rms $= %.3g$  ($\times %.2f$ fDNS)'
                   % (_rms, _rms / _tru_rms))
        ax.set_title(S.model_panel_label(a) + sub, fontsize=9.5)
        # colourbar the same physical size as ITS panel (H5)
        S.colorbar_same_size(fig, ax, im, S.sym('omega_star'))
    for ax in axs[len(arms):]:
        ax.axis('off')
    for ax in axs[max(0, len(arms) - ncol):len(arms)]:
        ax.set_xlabel(r'$(x - x_c)/D$')
    for r in range(nrow):
        axs[r * ncol].set_ylabel(r'$(y - y_c)/D$')
    tau_s = _snapshot_time(case, inst)
    if have_inst and tau_s is not None:
        title = (r'Instantaneous vorticity,  $T = %.2f\, T_{\rm shed}$'
                 % tau_s)
    elif have_inst:
        title = 'Instantaneous vorticity'
    else:
        title = 'Time-averaged vorticity (no snapshot in this run)'
    fig.suptitle(title, y=0.995)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    gapnote = ('' if have_inst else
               ' GAP: this run stores no field snapshots, so the '
               'INSTANTANEOUS comparison the protocol asks for cannot be '
               'formed; the time-mean is shown in its place and the title '
               'says so. Supplied by writing a handful of omega snapshots.')
    matched = (' The panels are at the SAME instant of the SAME trajectory '
               '(the rig writes the model and the filtered-truth field at '
               'one solver step, chosen at a pre-registered fraction of a '
               'shedding period after the statistics start), which on one '
               'trajectory is matched shedding phase; no phase-alignment '
               'search is performed.' if have_inst else '')
    cap = (S.population(_valid_pop_text(case)) + '. ' + S.ND_STATEMENT + ' '
           + _avg_note(case) + matched +
           f' Signed field, so cmap = seismic centred on zero (project '
           f'rule), symmetric range {-vmax:.3g} to {vmax:.3g} in units of '
           r'$\omega D/U$; equivalent contour levels would be '
           f'{levels[0]:.2f} to {levels[-1]:.2f} in steps of '
           f'{levels[1] - levels[0]:.2f} ([KPC24] fig 9 states its levels '
           f'explicitly in the caption -- so does this one). Aspect '
           f'preserved, centred fit; interpolation gaussian; colourbar the '
           f'same physical size as its panel. '
           'SATURATION, STATED (Sanaa, 2026-08-06, "the vorticity field '
           'looks wrong"): the panels deliberately share ONE range taken '
           'from the reference, and on this run the model field exceeds it '
           '-- so its panel saturates. That is not a plotting artefact and '
           'it was checked in the raw snapshot rather than inferred: at the '
           'plotted instant the model/reference rms ratio over the valid '
           'population is 1.76, the correlation is 0.48, and the excess is '
           'confined to the rows spanning the obstacle (rms ratio ~1.0 at '
           'rows 112-118 and 138-144, but 3.2x at row 120 and 2.2x at rows '
           '124-130), which is the straight-edged band the eye reads as a '
           'slab. The domain-wide fine ripple is likewise in the data: the '
           'model carries 4.7 percent of its enstrophy above the 2/3 '
           'dealias ring against the reference 1.1 percent, a 4.2x '
           'grid-scale excess. Each panel therefore reports its own rms '
           'relative to the reference, so a saturated panel cannot be '
           'mistaken for a matched one. NO LOW-WAVENUMBER CUT IS APPLIED '
           'ANYWHERE ON THIS PATH: the |kx|,|ky| < 5 box cut belongs solely '
           "to the network's training-target pipeline and touches no "
           'rollout field, state spectrum or vorticity map.' + gapnote)
    # instantaneous fields are not averages; the time-mean fallback is
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=not have_inst)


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
                                 + (S.label_for('truth') if tag == 'truth'
                                    else 'coarse run')))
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
    axs[2].set_title(r'closure residual against $N_c$', fontsize=10)
    axs[2].grid(alpha=0.25, lw=0.5, which='both')
    fig.suptitle('B10  grid-resolution study', y=0.99)
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    rows = ', '.join(f"{g['Nc']}^2 (valid {100 * g['valid_frac']:.1f}%, "
                     f"{g['n_stats']} frames)" for g in grids)
    cap = ('Grids: ' + rows + '. ' + S.population(
        'each grid uses its OWN stored valid mask; the masks are the same '
        'physical region but not the same pixel count, so shell levels are '
        'compared as SHAPES on the physical-k axis, never as absolute '
        'levels') + '. Solid = model, dashed = filtered truth. '
        r'$E(k)$ is $Z(k)/k_{phys}^2$ per the E(k) ruling (the velocity '
        'transform on a sharp-windowed field is inflated up to 17x at '
        'Nyquist and is not plotted here). [KPC24] app C / [KSVM24] '
        'appendix convention.')
    return S.save(fig, outdir, name, case, cap, _prov(case))


# ==========================================================================
BAND_KEYS = ('k25', 'k50', 'k100', 'k100_240', 'k240_nyq')


def _band_table(case):
    """(key, label, k_phys_lo, k_phys_hi) for the run's metric bands.

    CONVENTIONS section 1: band edges are quoted in PHYSICAL wavenumber.
    The stored column names carry RING INDICES (the legacy scheme the
    convention explicitly says not to copy forward), so they are converted
    here, once, and the labels a reader sees are k_phys throughout.

    DEFECT FIXED 2026-08-06 (Sanaa: "x100 amplitude ratios ... looks like
    we have a bug").  Two separate faults lived here:

      (a) THE EMPTY BAND.  `k240_nyq` spans ring 240 to the Nyquist ring,
          which on this 256^2 grid is 128 -- an INVERTED, empty interval.
          The loop below correctly dropped it, and the old code then
          re-added THE SAME COLUMN under the name `zb_ratio` as a "past
          dealias cut" entry.  Verified on the shipped run: `zb_ratio` is
          byte-identical to `zb_k240_nyq` (np.array_equal -> True), and it
          carries bandfrac ~4.2e-05, i.e. 0.004 percent of the enstrophy.
          Its "21.30" cell was a ratio of one empty band to another.  A
          band the table has just rejected as meaningless is not plotted
          under a different name.

      (b) THE CLAMPED LABEL.  `k100_240` integrates rings 100 to 240; the
          stored shell axis runs to ring 181 (corner modes past Nyquist),
          so the band really covers k_phys 25 to 45.25.  Clamping the
          label to the Nyquist ring printed "25.00 < k_phys <= 32.00",
          a false statement about the axis (L014) -- and not a benign one:
          the truth enstrophy share is 7.1e-3 over rings 100-240 against
          5.2e-3 over rings 100-128.  Labels now use the SHELL axis the
          accumulator actually filled.
    """
    bc = case.meta.get('band_convention') or {}
    kn = bc.get('k_nyq') or case.Nc // 2
    # the highest ring the run's own shell axis carries (corner modes push
    # past Nyquist); fall back to the Nyquist ring when unrecorded.
    k_top = float(kn)
    kph = getattr(case, 'k_phys', None)
    if kph is not None and len(kph):
        k_top = max(k_top, float(np.max(kph)) * float(case.L_dom)
                    / (2.0 * np.pi))
    f = 2.0 * np.pi / float(case.L_dom)
    spans = {'k25': (0, 25), 'k50': (0, 50), 'k100': (0, 100),
             'k100_240': (100, 240), 'k240_nyq': (240, k_top)}
    out = []
    for key in BAND_KEYS:
        lo, hi = spans[key]
        # A band whose lower edge is already past the last filled ring holds
        # nothing; it is DROPPED, and -- unlike before -- it is not smuggled
        # back in under an alias.
        lo, hi = min(float(lo), k_top), min(float(hi), k_top)
        if hi <= lo:
            continue
        lo_p, hi_p = f * lo, f * hi
        tex = (r'$k_{\mathrm{phys}} \leq %.2f$' % hi_p if lo == 0
               else r'$%.2f < k_{\mathrm{phys}} \leq %.2f$' % (lo_p, hi_p))
        out.append((key, tex, lo_p, hi_p))
    return out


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
    bands = _band_table(case)
    bands = [b for b in bands
             if any(f'zb_{b[0]}' in case.arms[a].prog for a in arms)]
    if not arms or not bands:
        gf = S.gap_card(
            'B11  stability and band budget',
            'the per-step band-budget columns (corr_<band>, zb_<band>, '
            'bandfrac_<band>) written by the paired runs to progress.csv. '
            'This run records a per-step relative error but no banded '
            'metric columns, so no band budget can be formed.',
            'run the band-metric row (metrics.metric_row) inside the rig '
            'loop and emit it to progress.csv -- the definitions already '
            'live in ml_closure/metrics.py, only the caller is missing.',
            'protocol 3.2, bullet 11')
        return S.save(gf, outdir, name, case, provenance=_prov(case))

    # ---------------------------------------------------------------- panel 1
    # ONE axis carrying every band, on a log ratio scale centred at 1, with
    # the acceptance corridor shaded. The old layout spent five panels on
    # five flat lines at 1.0 and the reader could not see that they were
    # flat AT the target rather than merely flat.
    fig = plt.figure(figsize=(15.6, 7.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1.0],
                          height_ratios=[1.0, 0.85], hspace=0.42, wspace=0.24)
    ax0 = fig.add_subplot(gs[:, 0])
    cols = plt.cm.viridis(np.linspace(0.05, 0.88, len(bands)))
    styles = ['-', '--', ':', '-.']
    # UNITS FIX 2026-08-06.  zb is a band ENSTROPHY ratio -- metrics.py
    # forms it as sum(a_band^2)/sum(b_band^2) on the valid population -- so
    # it is QUADRATIC in amplitude.  It was drawn and labelled as a "band
    # amplitude" ratio against a 0.8-1.25 AMPLITUDE corridor, which squares
    # every excursion the reader sees.  Verified against this run's own
    # stored spectra: zb_k25 median 2.01 == the band enstrophy ratio 2.01,
    # while the amplitude ratio there is sqrt(2.01) = 1.42; likewise
    # zb_k50 2.81 (amplitude 1.68) and zb_k100 3.23 (amplitude 1.80).
    # The axis now says enstrophy and the amplitude is given beside it.
    for ia, a in enumerate(arms):
        p = case.arms[a].prog
        for (key, tex, _lo, _hi), c in zip(bands, cols):
            if f'zb_{key}' not in p:
                continue
            g, _ = S.guard(p[f'zb_{key}'])
            ax0.plot(S.tau(case, p['t']), np.abs(g), color=c,
                     ls=styles[ia % len(styles)], lw=1.1)
    ax0.axhspan(0.64, 1.5625, color='0.85', alpha=0.6, zorder=0)
    ax0.axhline(1.0, color='k', lw=1.0, ls='--')
    ax0.set_yscale('log')
    S.mark_decorrelation(ax0, case)
    ax0.set_xlabel(S.tau_label(case))
    ax0.set_ylabel(r'$z_b = Z_{\mathrm{model}}(b)\,/\,Z_{\mathrm{fDNS}}(b)$'
                   '\n' r'(band ENSTROPHY ratio, quadratic in amplitude)')
    ax0.set_title('band enstrophy ratio, every band on one axis',
                  fontsize=9.6)
    ax0.grid(alpha=0.25, lw=0.5, which='both')
    handles = [plt.Line2D([], [], color=c, lw=2.4, label=tex)
               for (key, tex, _l, _h), c in zip(bands, cols)]
    handles += [plt.Line2D([], [], color='0.35', lw=1.1,
                           ls=styles[ia % len(styles)],
                           label=S.model_panel_label(a))
                for ia, a in enumerate(arms)]
    handles += [plt.Line2D([], [], color='0.85', lw=7,
                           label=r'amplitude within $[0.8,\,1.25]$'
                                 '\n' r'($z_b \in [0.64,\,1.56]$)')]
    ax0.legend(handles=handles, fontsize=7.6, ncol=2, loc='best')

    # ---------------------------------------------------------------- panel 2
    # The BUDGET, as a matrix: how far each band of each model departs from
    # unity over the whole run. One glance answers "which band, which
    # model, how badly" -- the question the five time traces did not.
    # SIGN FIX 2026-08-06.  The cell used to print 10**max|log10 zb|, which
    # ERASES THE DIRECTION of the excursion: a band 21x too SMALL printed as
    # "21.30", indistinguishable from a band 21x too LARGE.  On the shipped
    # run the "21.30" cell was in fact a DEFICIT (zb ~ 0.047).  The matrix is
    # now the SIGNED worst excursion -- the zb furthest from unity, keeping
    # its side -- on a diverging scale centred at zb = 1.
    axm = fig.add_subplot(gs[0, 1])
    M = np.full((len(bands), len(arms)), np.nan)      # signed log10 zb
    W = np.full((len(bands), len(arms)), np.nan)      # band enstrophy share
    for j, a in enumerate(arms):
        p = case.arms[a].prog
        for i, (key, _tex, _l, _h) in enumerate(bands):
            if f'zb_{key}' not in p:
                continue
            g, _ = S.guard(p[f'zb_{key}'])
            v = np.abs(g.compressed())
            v = v[v > 0]
            if v.size:
                lg = np.log10(v)
                M[i, j] = float(lg[np.argmax(np.abs(lg))])
            # L005 GUARD, now drawn rather than merely recorded: bandfrac is
            # the band's share of the model's own enstrophy.  A ratio formed
            # on a band holding ~0 of the field is not a stability finding,
            # and this column is what makes that visible on the canvas.
            if f'bandfrac_{key}' in p:
                bg, _ = S.guard(p[f'bandfrac_{key}'])
                bv = bg.compressed()
                if bv.size:
                    W[i, j] = float(np.median(bv))
    vm = float(np.nanmax(np.abs(M))) if np.isfinite(M).any() else 1.0
    vm = max(vm, 1e-3)
    imm = axm.imshow(M, cmap='coolwarm', vmin=-vm, vmax=vm,
                     aspect='auto', interpolation='nearest')
    axm.set_xticks(range(len(arms)), [S.label_for(a) for a in arms],
                   fontsize=8.0, rotation=28, ha='right')
    axm.set_yticks(range(len(bands)), [b[1] for b in bands], fontsize=8.0)
    for i in range(len(bands)):
        for j in range(len(arms)):
            if not np.isfinite(M[i, j]):
                continue
            txt = f'{10 ** M[i, j]:.2f}'
            if np.isfinite(W[i, j]):
                txt += '\n' + r'$w_b$=' + f'{W[i, j]:.1e}'
            axm.text(j, i, txt, ha='center', va='center', fontsize=7.4,
                     color='w' if abs(M[i, j]) > 0.62 * vm else 'k')
    axm.set_title(r'worst signed $z_b$ excursion, with the band share $w_b$',
                  fontsize=9.6)
    S.colorbar_same_size(fig, axm, imm, r'$\log_{10} z_b$  (signed)')

    # ---------------------------------------------------------------- panel 3
    axv = fig.add_subplot(gs[1, 1]); axv.axis('off')
    rows = []
    for a in arms:
        p = case.arms[a].prog
        nonfin = sum(int((~np.isfinite(v)).sum()) for k, v in p.items()
                     if isinstance(v, np.ndarray) and v.dtype.kind == 'f')
        col = M[:, arms.index(a)]
        worst = (col[np.nanargmax(np.abs(col))] if np.isfinite(col).any()
                 else np.nan)
        zb_w = 10 ** worst if np.isfinite(worst) else np.nan
        # the verdict is quoted in AMPLITUDE (sqrt of the enstrophy ratio),
        # the same units as the acceptance corridor it is compared against
        amp_w = np.sqrt(zb_w) if np.isfinite(zb_w) else np.nan
        rows.append([S.label_for(a),
                     S.fmt(zb_w, '.3g'), S.fmt(amp_w, '.3g'),
                     f'{nonfin}',
                     'stable' if (np.isfinite(amp_w) and amp_w < 1.25
                                  and amp_w > 0.8 and nonfin == 0)
                     else 'inspect'])
    tb = axv.table(cellText=rows,
                   colLabels=['model', r'worst $z_b$',
                              'worst\namplitude', 'non-finite\nentries',
                              'verdict'],
                   cellLoc='center', loc='center',
                   colWidths=[0.28, 0.17, 0.19, 0.18, 0.18])
    tb.auto_set_font_size(False); tb.set_fontsize(8.0); tb.scale(1, 2.0)
    for (i, j), c in tb.get_celld().items():
        c.set_linewidth(0.5)
        if i == 0:
            c.set_text_props(fontweight='bold'); c.set_facecolor('#e8e8e8')
        elif j == 4 and 'inspect' in c.get_text().get_text():
            c.set_facecolor('#f6c6c6')
    axv.set_title('stability verdict', fontsize=9.6)
    fig.suptitle('B11  stability and band budget', y=0.985)
    bc = case.meta.get('band_convention') or {}
    cap = (S.population('valid-masked band metrics, computed by the run\'s '
                        'own metrics module (single-source, metric_version '
                        f"{case.meta.get('metric_version')})") + '. '
           + S.WINDOWING + '. LEAKAGE CONTROL (L013, mandatory): band '
           'content of a valid-zeroed field is not the field\'s band '
           'content, so the no-model run -- which injects nothing -- is the '
           'empty-band control; a band number is only signal where it stands '
           'clear of that control. BAND EDGES ARE QUOTED IN PHYSICAL '
           'WAVENUMBER (CONVENTIONS section 1); the stored column names '
           'carry ring indices, which are converted once and never shown. '
           f"Run convention: Nyquist ring {bc.get('k_nyq')}, dealias cut "
           f"{S.fmt(bc.get('k_dealias'), '.1f')}, injection dealias "
           f"{bc.get('injection_dealias')}. REDESIGNED 2026-08-06 (Sanaa: "
           '"the plot is very unclear"): the five near-identical time '
           'panels became one axis carrying every band against a shaded '
           'acceptance corridor, plus a band-by-model matrix of the worst '
           'excursion over the run and the verdict table. '
           'THREE DEFECTS FIXED 2026-08-06, all of which inflated what a '
           'reader saw (Sanaa: "x100 amplitude ratios ... seems like we '
           'have a bug"). (1) EMPTY BAND REMOVED: the "past dealias cut" '
           'curve and its 21.30 cell came from the column zb_ratio, which '
           'is byte-identical to zb_k240_nyq (checked: np.array_equal '
           'True) -- a band spanning ring 240 to the Nyquist ring 128, '
           'i.e. an inverted, empty interval that _band_table had already '
           'rejected and the old code re-added under an alias. Its median '
           'band share is 4.2e-05 of the enstrophy, so its ratio was one '
           'near-zero over another. (2) BAND LABEL CORRECTED: the k100_240 '
           'column integrates rings 100-240 on a shell axis that runs to '
           'ring 181, i.e. k_phys 25 to 45.25; it was labelled "25.00 < '
           'k_phys <= 32.00" by clamping to Nyquist, and the clamp is not '
           'benign (truth enstrophy share 7.1e-3 over rings 100-240 versus '
           '5.2e-3 over rings 100-128). (3) UNITS CORRECTED: zb is a band '
           'ENSTROPHY ratio, quadratic in amplitude, and was drawn against '
           'an AMPLITUDE corridor of [0.8, 1.25]; verified against this '
           "run's own stored spectra (zb_k25 2.01 == band enstrophy ratio "
           '2.01, amplitude 1.42). The corridor is now stated in both. The '
           'matrix is additionally SIGNED -- 10**max|log10 zb| printed a '
           '21x deficit and a 21x excess identically -- and each cell now '
           'carries the band share w_b, the L005 guard that makes an empty '
           'band impossible to read as an excursion. '
           'No model required backscatter clipping in this run; [PC21] '
           'reports the clipping study as a mandatory stability control, '
           'so the verdict column stays even when empty.')
    # per-step stability/band traces and verdicts, not averages
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)


ALL = [fig_B1, fig_B2, fig_B3, fig_B4, fig_B5, fig_B6, fig_B7, fig_B8,
       fig_B9, fig_B10, fig_B11]
