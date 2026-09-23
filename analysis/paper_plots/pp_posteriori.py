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

POPULATION -- NAMED PER FAMILY, NEVER IMPLICIT (CONVENTIONS section 2, as
amended 2026-08-07).  CORRECTED 2026-08-07 (convention sweep): this docstring
used to say the population rule was "applied throughout", which was FALSE for
recirculation_length(), u_min() and free_stream() -- none of them touches
case.valid.  Section 2 now names TWO masks and assigns them by WHAT IS BEING
SCORED, so each family says which one it is on:

  * MODEL-vs-TRUTH quantities -- B5 scatter, B6 error maps and their
    integrated number, B7 spectra and ratio panels, B9 fields, B11 band
    metrics -- are computed on `case.valid`, the validity mask the run
    itself shipped and the loader read (the paired-arm loader takes the
    production training-mask export, dataset_piff.RunData; the R-arm
    loader takes the mask stored in the run's stats.npz).  This module
    never re-derives either mask, and _valid_pop_text() records the count
    that was actually used, plus the accumulator's own n_valid when the
    two differ.  A run that ships no mask leaves case.valid None and the
    population degrades to the FULL coarse frame -- stated on the figure,
    never silent.
  * SPECTRA additionally need the mask BEFORE the transform.  The stored
    shells were accumulated valid-zeroed, so B7/B10 inherit that windowing
    rather than re-applying it (L013).
  * ARM-STATE-vs-TRUTH-STATE scalars -- recirculation_length(), u_min(),
    free_stream(), and the force/Strouhal columns of B1 -- apply NO array
    mask at all.  They are read from the stored moment maps and force
    tables, which the rig accumulates over the whole coarse frame
    (meta['population_stored']), and section 2 assigns this family the RIG
    population precisely because the solver solves everywhere.  The Case
    carries no rig-mask ARRAY, so these reads are unmasked and the rig
    population is the accumulator's own, recorded as meta['n_valid'].
    That is the defensible population for them; what was missing was the
    NAME, which is now stated here and in the B1 caption.
  * PROFILE rows (B2-B4) are drawn over the full station column and GREY
    OUT (_shade_invalid) the transverse segments outside case.valid, so a
    profile can never be read as though all of it were inside the
    population.
"""
from __future__ import annotations

import textwrap

import numpy as np
import matplotlib.pyplot as plt

import pp_style as S

# The profile window is defined ONCE, in the rollout core, and imported
# here rather than restated: this battery kept a hardcoded symmetric
# (-4, 4) while fr_sets had already been narrowed to each member's own
# fluid extent, so the same member's profiles read as truncated in
# `favorite_plots/posteriori/mean_stats` and complete in `05_COMBINED`.
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                                  '..', 'final_rollout'))
from fr_core import profile_window as _profile_window   # noqa: E402


def _ywin(case, ylim=None):
    """The cross-stream window for THIS member, or an explicit override."""
    if ylim is not None:
        return ylim
    return _profile_window(case.y_over_D)

# numpy 2 renamed trapz -> trapezoid; both names must keep working, and the
# suite's time integrals are trapezoids on the metric's own time grid
# (pp_style.TIME_INTEGRAL), never mean-of-rows and never cumsum*dt.
_TRAPZ = getattr(np, 'trapezoid', None) or np.trapz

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


def _profile(ax, q, yoD, arm, label=None):
    # ORIENTATION (Sanaa, 2026-08-06): a profile is the QUANTITY plotted
    # AGAINST the cross-stream coordinate -- x = (y - y_c)/D, y = the
    # quantity -- because that is the orientation of the reference papers
    # these figures are read beside. Every profile in the suite goes
    # through this helper (and its a-priori twin), so the convention is set
    # in one place per module and cannot be half-applied.
    # LINES ONLY (Sanaa, 2026-08-07): the arm styles carry marker='none'
    # from `arm_palette`, so there is no symbol stride to choose any more.
    # The marker-stride heuristic that used to live here is gone with the
    # symbols rather than left behind as a path that cannot fire.
    st = S.style_for(arm, profile=True)
    ax.plot(yoD, q, label=label if label is not None else S.label_for(arm),
            **st)


def _shade_invalid(ax, case, ix):
    """Grey the transverse segments where the column is outside the valid
    population, so a profile can never be read as if it were all valid.

    SANAA 2026-08-12: the m_rig population band comes OFF every mean-profile
    plot, entirely -- no grey band and no legend entry.  This function is
    now a NO-OP by ruling (kept as the one switch so the band cannot come
    back on one figure and not another; the metric populations of
    CONVENTIONS 2 are untouched -- only the drawn band is gone)."""
    return False
    if case.valid is None:
        return False
    col = case.valid[:, ix]
    yoD = case.y_over_D
    inbad = ~col
    if not inbad.any():
        return False
    edges = np.flatnonzero(np.diff(inbad.astype(int)))
    idx = np.concatenate([[0], edges + 1, [len(col)]])
    c, al = S.SHADE_INVALID
    for a, b in zip(idx[:-1], idx[1:]):
        if inbad[a]:
            ax.axvspan(yoD[a], yoD[min(b, len(yoD) - 1)], color=c,
                       alpha=al, lw=0, zorder=0)
    return True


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
    """The population string for a MODEL-vs-TRUTH figure, NAMED (section 2).

    CONVENTIONS section 2 names two masks and this module does not re-derive
    either: it reports the one the run shipped, its pixel count, and -- when
    the accumulator's own n_valid disagrees with it -- both counts, so the
    two populations can never be conflated behind one unnamed number.
    """
    if case.valid is None:
        return ('FULL coarse field (this run shipped no validity mask, so no '
                'masked population exists to name)')
    f = case.valid.sum() / case.valid.size
    # a case whose curves do not all live on the mask's own grid says so
    # here rather than letting the count be read as covering all of them.
    extra = (case.meta or {}).get('population_note')
    txt = (f"the run's own stored validity mask, applied at read time, "
           f'{int(case.valid.sum())} of {case.valid.size} pixels '
           f'({100 * f:.1f}%); excludes obstacle interior, upstream cut and '
           'outflow sponge')
    nvs = (case.consistency or {}).get('n_valid_stats')
    if nvs is not None and int(nvs) != int(case.valid.sum()):
        txt += (f'. NOTE this is NOT the population the accumulator itself '
                f'used: that one holds {int(nvs)} pixels. CONVENTIONS '
                f'section 2 carries two masks and they differ on this run, '
                f'so the figure states which of the two every number is on')
    return txt + (f'; {extra}' if extra else '')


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
            # DOUBLE-COUNT FIXED 2026-08-07 (convention sweep, F1). This
            # used to return (0.5*D + (s-1+frac)*dx)/D. But i0 = ix_at(0.5)
            # IS the base point, and the loop measures s from i0, so
            # (s-1+frac)*dx is ALREADY the base-to-crossing distance; the
            # 0.5*D re-measured it from the body CENTRE. Every L_r/D cell
            # in the B1 table was inflated by exactly +0.5. [KPC24] and
            # this function's own docstring both define L_r from the base
            # point. Verified against the loop indexing: at iteration s the
            # crossing lies between columns i0+e*(s-1) and i0+e*s.
            return ((s - 1 + frac) * case.dx) / case.D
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
    """Signed U_inf, plus -- WHERE ONE EXISTS -- an independent
    valid-restricted estimate as the L003 cross-check.

    Population (CONVENTIONS section 2, ARM-STATE row): unmasked reads of the
    stored truth moment map, i.e. the rig population the accumulator itself
    covered.  Named here rather than left implicit; see the module docstring.

    The second return value is NaN when this rig admits no second estimate --
    see the rotational branch below.
    """
    # H2: a rig that stores the ROTATIONAL (mean-free) moment maps has no
    # free stream IN the map -- measuring one from it returns ~0 and every
    # ratio built on it blows up (observed: U_min/U = -52). Such a run
    # records U(t) beside the maps, and that record IS the free stream
    # (L004: reuse the run's own quantity, never re-derive it).
    if (case.meta or {}).get('u_rotational'):
        U = S.U_ref(case)
        # FIXED 2026-08-07 (convention sweep). This branch used to return
        # (U, U, 0, True): the "independent estimate" was the SAME number,
        # so B1's caption printed "relative difference 0.00e+00" and read as
        # a passed cross-check where in fact NO cross-check had been done.
        # A rotational rig stores no free stream in its maps, so no second
        # estimate can be measured from them; NaN says exactly that and the
        # caption reports the absence instead of a fabricated agreement.
        # Nothing is invented to fill the slot (L010/L014).
        return U, np.nan, 0, True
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
        # THE SHEDDING-FREQUENCY COLUMNS ARE GONE (Sanaa, 2026-08-07,
        # standing ban).  The flow is 2D and Brinkman-penalised, and
        # Brinkman adds error above Re ~ 1000, so a shedding-frequency
        # number on a canvas would read as a claim the geometry does not
        # support.  It is not printed here and not derivable from anything
        # this table shows.
        rows.append([
            S.label_for(a),
            S.fmt(recirculation_length(case, a), '.3f'),
            'deferred',
            S.fmt(u_min(case, a, U_prod), '.3f'),
            S.fmt(fs['mean_CD'], '.3f'),
            _sweep_cell(case, a, U_prod),
            S.fmt(fs['rms_CL'], '.3f'),
        ])
    cols = ['model', r'$L_r/D_{\chi}$', r'$\langle C_{pb}\rangle$', r'$U_{min}/U$',
            r'$\langle C_D\rangle$',
            r'wake indicator, $x/D_{\chi}$ 2-12',
            r'$[\langle C_L^{\prime 2}\rangle]^{1/2}$']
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
    # FIXED 2026-08-07 (convention sweep): on a rotational rig free_stream()
    # used to return the same number twice and this line printed "relative
    # difference 0.00e+00", i.e. a cross-check that had never been performed.
    # There is now one branch per case and the no-cross-check case says so.
    if np.isfinite(U_valid):
        cons = (f'consistency (L003): U_inf measured by the producer '
                f'convention at x/D = -5 is {S.fmt(U_prod, ".4f")}; the '
                f'independent valid-restricted estimate at the most-upstream '
                f'valid column is {S.fmt(U_valid, ".4f")} (relative '
                f'difference '
                f'{S.fmt(abs(U_prod - U_valid) / max(abs(U_prod), 1e-30), ".2e")})'
                + ('' if inside else '; NOTE the x/D = -5 station lies '
                                     'OUTSIDE the valid mask, which is why '
                                     'the second estimate is reported '
                                     'alongside it'))
    else:
        cons = (f'consistency (L003): U_inf is {S.fmt(U_prod, ".4f")}, the '
                f"run's own recorded inlet speed. NO INDEPENDENT ESTIMATE IS "
                f'AVAILABLE ON THIS RIG and none is reported: the stored '
                f'velocity moment maps are ROTATIONAL (mean-free), so a '
                f'free stream measured from them is zero to round-off and '
                f'would not be a second measurement of anything. The '
                f'cross-check this line used to print was the same number '
                f'compared against itself')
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
           f'spikes until the penalty relaxes). ONE C_D is tabulated, the '
           f'Brinkman integral; the wake column beside it is an indicator, '
           f'not a second estimate (the sentence that called them "two '
           f'independent C_D estimates" contradicted the ruling stated in '
           f'this same caption and is removed, 2026-08-07). L_r from the '
           f'body base '
           f'point to the first centreline zero crossing of <u> ([KPC24]). '
           f'Strouhal from a Hann-windowed, 32x zero-padded, parabolically '
           f'interpolated C_L periodogram, cross-checked by the mean '
           f'up-crossing period; flagged unreliable if the two differ by '
           f'>10% or the window holds <5 cycles. '
           f'POPULATION OF THIS TABLE, NAMED (CONVENTIONS section 2, '
           f'amended; stated 2026-08-07, previously implicit): L_r/D, '
           f'U_min/U, C_D, St and C_L,rms are ARM-STATE-vs-TRUTH-STATE '
           f'quantities and carry NO array mask -- they are read from the '
           f'stored moment maps and force table, whose population is the '
           f'RIG one the accumulator covered '
           f"({case.meta.get('population_stored') or 'as recorded by the run'}"
           f", n_valid {S.fmt(case.meta.get('n_valid'), '.0f')}"
           f'), which is the population section 2 assigns that family because '
           f'the solver solves everywhere. Only the wake indicator column is '
           f'restricted to the mask quoted above. ' + cons + '. '
           + ' '.join(notes))
    return S.save(fig, outdir, name, case, cap, _prov(case))


# ==========================================================================
# THE 2D-vs-3D NOTE. Put on the figure because its absence is what sent
# this campaign into a "something looks fishy" investigation once already
# (Sanaa, comparing our wake against Kim, Park & Choi, JFM 984:A6, 2024).
# The reference data is 3D (1025x501x128, spanwise periodic); ours is 2D.
# With no vortex stretching there is no forward enstrophy cascade, so
# vortices stay coherent and the fluctuation intensity is over-predicted by
# roughly a factor 2. That is dimensionality, not a defect, and a reader
# who cannot see it stated will re-derive the whole question.
TWO_D_RMS_NOTE = (
    'This is a 2D simulation. Its peak fluctuation level near the body is '
    'about twice that of 3D reference data at the same Reynolds number '
    '(here 0.78 at x/D = 1.06 against roughly 0.35-0.45 in 3D); with no '
    'vortex stretching there is no forward enstrophy cascade, vortices stay '
    'coherent and the fluctuation intensity is over-predicted. Expected '
    'consequence of dimensionality, not a defect.')
TWO_D_RMS_CANVAS = (r'2D: peak $\approx 0.78$ at '
                    r'$x/D_{\chi} = 1.06$ vs '
                    r'$\approx 0.35$-$0.45$ in 3D at this Reynolds number '
                    r'(no vortex stretching); dimensionality, not a defect')


def wake_core_values(case, quantity, sD, half_width=0.5):
    """{arm: mean of `quantity` over the WAKE CORE |y - y_c|/D < half_width}.

    CONVENTIONS section 3, in as many words: "A mean-velocity profile
    plotted as u* is dominated by the constant free stream and will look
    like agreement even when the rotational field is 2x wrong. Wake-core
    statistics must be reported alongside it -- never <u>/U alone."
    This is that statistic, computed on each curve's OWN grid so the DNS
    and fDNS legs cover the same physical interval rather than the same
    index range, and restricted to the valid population where the case
    carries one."""
    out = {}
    for a in _arms(case):
        y = np.asarray(case.y_over_D_for(a), dtype=float)
        q = np.asarray(quantity(a, sD), dtype=float)
        sel = np.abs(y) < float(half_width)
        if a == 'truth' and case.valid is not None:
            sel = sel & case.valid[:, case.ix_at(sD)]
        v = q[sel]
        v = v[np.isfinite(v)]
        out[a] = float(v.mean()) if v.size else np.nan
    return out


def _profile_row(case, outdir, name, title, quantity, tex, stations,
                 ylim=None, extra_caption='', rows=None,
                 annotate_core=False, note_2d=False, shade_invalid=True):
    # `quantity(arm, station)` -- the STATION, not a column index, because a
    # figure may carry curves on different grids (DNS beside fDNS) and each
    # resolves the station in its own array through case.ix_at_for.
    #
    # `rows` = [(quantity, tex, row_note), ...] draws several stacked rows
    # of the SAME stations. B2 uses it to show the mean velocity BOTH ways
    # -- as plotted, and with the free stream removed -- which section 3
    # requires and which a single row cannot do.
    arms = _arms(case)
    rows = rows or [(quantity, tex, '')]
    # SHADED AREAS GO IN THE LEGEND (Sanaa 2026-08-07): a band the reader
    # cannot name is an unexplained mark on a canvas that carries no prose.
    shaded = {}
    nrow, ncol = len(rows), len(stations)
    fig, axs = plt.subplots(nrow, ncol,
                            figsize=(3.35 * ncol, 4.4 * nrow),
                            sharex=True, squeeze=False)
    core_lines = []
    for i, (qf, qtex, note) in enumerate(rows):
        for j, sD in enumerate(stations):
            ax = axs[i][j]
            # `shade_invalid=False` -- Sanaa 2026-08-07, B2 only: the
            # m_rig band comes OFF the mean profiles.  The POPULATION IS
            # UNCHANGED (CONVENTIONS 2): the curves still break where the
            # column leaves m_rig, only the grey band and its legend entry
            # are gone.  Every other profile figure keeps both.
            if shade_invalid and _shade_invalid(ax, case, case.ix_at(sD)):
                shaded['invalid'] = True
            for a in arms:
                _profile(ax, qf(a, sD), case.y_over_D_for(a), a)
            if i == 0:
                ax.set_title(f'$x/D_{{\\chi}} = {sD:g}$')
            if i == nrow - 1:
                ax.set_xlabel(S.SYMBOLS['yD'][0])
            ax.set_xlim(*_ywin(case, ylim))
            ax.grid(alpha=0.25, lw=0.5)
            if annotate_core:
                wc = wake_core_values(case, qf, sD)
                _c, _al = S.SHADE_CORE
                ax.axvspan(-0.5, 0.5, color=_c, alpha=_al, zorder=0, lw=0)
                shaded['core'] = True
                txt = '\n'.join(
                    f'{S.label_for(a)}: {S.num(wc[a])}' for a in arms)
                # THE DISCRIMINATING NUMBER. Removing the free stream is a
                # RIGID SHIFT: it moves both curves by the same 1, so it
                # changes the axis units and nothing about the shapes, and
                # on its own it cannot reveal a wrong rotational field. The
                # curve-to-curve DIFFERENCE in the wake core is what does,
                # so it is computed here and put beside the values rather
                # than left for a reader to subtract by eye.
                dtxt = ''
                if len(arms) == 2:
                    a0, a1 = arms[0], arms[1]
                    d = wc[a0] - wc[a1]
                    ref = abs(wc[a1])
                    rel = (f', +{S.num(100 * d / ref)}%'
                           if np.isfinite(ref) and ref > 1e-12 and d >= 0
                           else f', {S.num(100 * d / ref)}%'
                           if np.isfinite(ref) and ref > 1e-12 else '')
                    dtxt = (f'\n$\\Delta$ ({S.label_for(a0)}$-$'
                            f'{S.label_for(a1)}): {S.num(d)}{rel}')
                ax.text(0.02, 0.03, S.CORE_LAB + '\n' + txt + dtxt,
                        transform=ax.transAxes, fontsize=S.FS_ANNOT - 0.8,
                        va='bottom', ha='left',
                        bbox=dict(boxstyle='round,pad=0.25', fc='white',
                                  ec='0.7', alpha=0.85))
                core_lines.append(
                    f'{qtex} x/D={sD:g} core ' +
                    ', '.join(f'{S.label_for(a)} {S.fmt(wc[a], ".4f")}'
                              for a in arms)
                    + (f' [diff {S.fmt(wc[arms[0]] - wc[arms[1]], "+.4f")}]'
                       if len(arms) == 2 else ''))
        axs[i][0].set_ylabel(qtex)
        if note:
            S.subtitle(fig, note)
    axs = axs[0]
    if core_lines:
        extra_caption = (extra_caption + ' WAKE-CORE MEANS (section 3, '
                         'reported because a full-column mean of u/U is '
                         'dominated by the free stream): '
                         + '; '.join(core_lines) + '.')
    # The bottom margin has to hold, in this order and without touching:
    # the legend, the 2D note where there is one, and the population strip
    # that save() draws at y = 0.004. Each extra line buys itself room
    # rather than being dropped on top of the one below it.
    nrow_h = 4.4 * nrow
    leg_y = 0.020 if not note_2d else 0.014 * (4.4 / nrow_h) * nrow
    bot = 0.10 + (0.055 if note_2d else 0.0) * (4.4 / nrow_h)
    _sh = []
    if shaded.get('invalid'):
        _sh.append(S.shade_handle(S.SHADE_INVALID, r'$\notin m_{\rm rig}$'))
    if shaded.get('core'):
        _sh.append(S.shade_handle(S.SHADE_CORE, S.CORE_LAB))
    fig.legend(handles=S.legend_handles(arms, profile=True) + _sh,
               loc='lower center', ncol=min(len(arms) + len(_sh), 6),
               bbox_to_anchor=(0.5, leg_y))
    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=(0, bot, 1, 0.945))
    if note_2d:
        # ON THE CANVAS, not only in the record: without it a reader
        # compares this against 3D reference data and concludes the run is
        # wrong, which has already happened once.
        fig.text(0.5, bot - 0.035 * (4.4 / nrow_h), TWO_D_RMS_CANVAS,
                 ha='center', va='bottom',
                 fontsize=S.FS_ANNOT - 0.4, color='0.25')
    cap = (S.population(_valid_pop_text(case)) +
           '; grey bands mark transverse segments of the station column that '
           'lie outside the valid population. Symbols per protocol 3.0 '
           '(fDNS = black filled circles, LES = open circles, '
           "SMAG = '+'). The fDNS curve carries a symbol at EVERY "
           'coarse cell of the station column, not a sampled subset: it is '
           'a computed field, not a probe-limited measurement, and drawing '
           'it sparsely framed it as the latter (2026-08-07). Time-avg over '
           f"{case.meta.get('periods')} shedding periods "
           f"({case.meta.get('n_frames')} accumulated frames, every "
           f"{case.meta.get('stats_every')} steps). " + extra_caption)
    return S.save(fig, outdir, name, case, cap, _prov(case))


def fig_B2(case, outdir):
    # H2: u* = u/U (+1 where the rig stores the rotational part), so the
    # free stream sits at 1 on every member regardless of its U(t).
    #
    # TWO ROWS + WAKE CORE, 2026-08-07 (convention sweep). CONVENTIONS
    # section 3 forbids reporting <u>/U alone: "a mean-velocity profile
    # plotted as u* is dominated by the constant free stream and will look
    # like agreement even when the rotational field is 2x wrong. Wake-core
    # statistics must be reported alongside it." This figure previously
    # showed only the top row, where a curve sits near 1 almost everywhere
    # and the deficit is a small dip -- exactly the presentation that hid a
    # 1.3-2.1x u_rms error and a sign-flipped <u'v'> on 2026-08-07.
    #   row 1  <u>/U            as plotted, comparable with [KPC24]
    #   row 2  <u>/U - 1        free stream removed; this is the ROTATIONAL
    #                           part, where any model or filter difference
    #                           actually lives, at full vertical scale
    # and every panel is annotated with the wake-core mean per curve.
    def _tot(a, sD):
        return S.nd_u(case, case.mean_field(a, 'u')[:, case.ix_at_for(a, sD)])

    def _rot(a, sD):
        return _tot(a, sD) - 1.0

    return _profile_row(
        case, outdir, 'B2_mean_streamwise_velocity_profiles',
        'B2  mean streamwise velocity profiles',
        _tot,
        # AXIS SPELLED OUT (Sanaa, 2026-08-06): these three figures are read
        # side by side with a reference paper whose axis is <u>/U, so the
        # normalisation is written on the axis rather than hidden inside the
        # starred symbol. Same quantity, u* = u/U.
        r'$\langle \bar u \rangle \, / \, U$', _stations(case),
        rows=[(_tot, r'$\langle \bar u \rangle \, / \, U$', ''),
              (_rot, r'$\langle \bar u \rangle / U - 1$',
               'row 2 removes the free stream, so the vertical axis reads '
               'in rotational units rather than mean-flow units')],
        annotate_core=True,
        shade_invalid=False,
        extra_caption='Stations are the reference set x/D = 1.06, 1.54, '
                      '2.02 ([KPC24], after Parnaudeau et al. 2008). '
                      'Row 1 is the quantity as the reference paper plots '
                      'it; row 2 is the same quantity with the free stream '
                      'removed, required by CONVENTIONS section 3 because a '
                      'free-stream-dominated profile can look like '
                      'agreement while the rotational field is badly '
                      'wrong. BE CLEAR ABOUT WHAT ROW 2 DOES AND DOES NOT '
                      'SHOW: subtracting the free stream is a RIGID SHIFT '
                      'of both curves by the same 1, so it changes the axis '
                      'units and nothing about the shapes, and it cannot on '
                      'its own expose a wrong rotational field. What can is '
                      'the curve-to-curve difference in the wake core, '
                      'which is printed in each panel and listed below. '
                      'The shaded strip is the wake core those means are '
                      'taken over.')


def fig_B3(case, outdir):
    # the rms is a FLUCTUATION: adding a uniform free stream shifts the mean
    # and not the fluctuation, so it is scaled by U alone (no +1).
    return _profile_row(
        case, outdir, 'B3_rms_velocity_profiles',
        'B3  rms streamwise velocity fluctuation profiles',
        lambda a, sD: (case.rms_field(a, 'u')[:, case.ix_at_for(a, sD)]
                       / S.U_ref(case)),
        r"$[\langle \bar u^{\prime 2}\rangle]^{1/2} \, / \, U$",
        _stations(case),
        note_2d=True,
        extra_caption=r'$u_{rms} = \sqrt{\langle u^2\rangle - '
                      r'\langle u\rangle^2}$ from the stored first and '
                      'second moments, clipped at zero (producer '
                      'convention); scaled by U, with no free-stream '
                      'offset, because a uniform free stream shifts the '
                      'mean and not the fluctuation. '
                      + TWO_D_RMS_NOTE)


def _energetic_window(case, profiles, thresh=0.10, margin=0.05):
    """The cross-stream window that carries the SIGNAL, measured.

    SANAA 2026-08-14: "wherever you have a plot that has zeroes in a big
    region, just plot the region with only the energetic part", and the crop
    is to come from the DATA, not from the eye.

    THE CRITERION.  For every profile that will be drawn, take the smallest
    closed interval containing every ordinate at or above `thresh` of THAT
    profile's own peak |value|; the drawn window is the UNION of those
    intervals, widened by `margin` of its own width so each curve is still
    seen reaching zero rather than being cut at its shoulder.  Per-profile
    normalisation is what makes the union safe: an arm whose stress is
    small overall still contributes its full support, so no arm is cropped
    out by another arm's amplitude.

    It can only ever NARROW the window -- the result is intersected with
    `_ywin`, the member's own comparison window -- and it falls back to
    `_ywin` unchanged if nothing finite is drawn.
    """
    w = _ywin(case)
    lo, hi = [], []
    for y, v in profiles:
        y = np.asarray(y, float)
        v = np.asarray(v, float)
        m = np.isfinite(v) & np.isfinite(y) & (y >= w[0]) & (y <= w[1])
        if not m.any():
            continue
        yy, vv = y[m], np.abs(v[m])
        pk = float(vv.max())
        if not np.isfinite(pk) or pk <= 0:
            continue
        k = vv >= thresh * pk
        if not k.any():
            continue
        lo.append(float(yy[k].min()))
        hi.append(float(yy[k].max()))
    if not lo:
        return w, dict(window=list(w), rule='no finite profile; _ywin kept')
    a, b = min(lo), max(hi)
    pad = margin * (b - a)
    a, b = max(w[0], a - pad), min(w[1], b + pad)
    return (a, b), dict(
        window=[a, b], full_window=list(w),
        rule=('union over every drawn profile of the support above %g of '
              'that profile\'s own peak |value|, widened by %g of the '
              'union width, intersected with the member comparison window'
              % (thresh, margin)),
        fraction_of_full_window_kept=float((b - a) / (w[1] - w[0])))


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
    # ROW LABELS: they must name the quantity the ARITHMETIC below produces,
    # and on a modulated member that is not the same expression as on a
    # constant-inflow one (L014 -- a label asserting something the code does
    # not do is a defect).
    #
    # `case.meta['nondim_star']` is the branch, and it is set by the loader
    # (pp_abcd.load_abcd) rather than inferred here.  On the STAR path the
    # bundle's accumulators are already per-frame non-dimensional -- each
    # frame divided by its OWN U(t) before accumulation -- and the loader
    # then sets U_mean = 1.0 exactly, so the `/ U2` below divides by one and
    # the drawn quantity is the time variance of ubar/U(t).  On a chirped or
    # telegraph inlet that is NOT <(ubar - <ubar>)^2>/U^2: measured on this
    # member's truth leg at the three plotted stations the two differ by a
    # median factor 1.47 / 1.55 / 1.64 (reaching 2.04), and for the cross
    # moment they disagree in SIGN on 6-13 of 87 wake rows.  Only the LABEL
    # branches -- no value, no divisor and no U2 changes.
    #
    # The velocities carry the OVERBAR on both branches: these are the
    # FILTERED coarse fields (pp_style.SYMBOLS['u_star'] renders them so).
    #
    # STAR BRANCH LABELS (Sanaa 2026-08-14: "in the reynolds stress in the
    # y labels put u', v' instead").  The rows now carry the COMPACT primed
    # form, and the prime is defined so that it is EXACTLY what the code
    # computes: on this path the accumulated variable is w = ubar/U(t), so
    # with wprime = w - <w>_t the drawn quantities are <u'u'>_t, <v'v'>_t,
    # <u'v'>_t verbatim.  What must NOT come back is the divisor: the old
    # pre-star label said "/U^2", and <(ubar-<ubar>_t)^2>/U^2 is a
    # DIFFERENT quantity from this one (median factor 1.47-1.64 apart on
    # this member's truth leg, up to 2.04, with sign disagreement on the
    # cross moment for 6-13 of 87 wake rows).  So the primes are compact,
    # the denominator stays off, and the CAPTION carries the definition --
    # the sentence is spelled out in `cap` below and is mandatory.
    #
    # The constant-inflow branch keeps its explicit central-moment form and
    # its /U^2: there the two expressions coincide, and the members that
    # render on that branch were not part of this instruction.
    if case.meta.get('nondim_star'):
        rows = [("uu", r"$\langle \bar u' \bar u' \rangle_{t}$", 'u'),
                ("vv", r"$\langle \bar v' \bar v' \rangle_{t}$", 'v'),
                ("uv", r"$\langle \bar u' \bar v' \rangle_{t}$", None)]
    else:
        _u, _v = r'\bar u', r'\bar v'
        _den = r' \, / \, U^{2}'
        # LINE BREAKS ONLY (2026-09-23, slide-scale type): at FS_B4_YLABEL
        # a one-line central-moment label is longer than its row, so each
        # label is set on two lines.  Same symbols, same expression; only
        # the break moves (the precedent is the training-diagram variants).
        rows = [("uu",
                 r"$\langle (%s-\langle %s \rangle_{t})^{2} \rangle_{t}$"
                 "\n" r"$%s$"
                 % (_u, _u, _den), 'u'),
                ("vv",
                 r"$\langle (%s-\langle %s \rangle_{t})^{2} \rangle_{t}$"
                 "\n" r"$%s$"
                 % (_v, _v, _den), 'v'),
                ("uv",
                 r"$\langle (%s-\langle %s \rangle_{t})$"
                 "\n" r"$(%s-\langle %s \rangle_{t}) \rangle_{t}$"
                 "\n" r"$%s$"
                 % (_u, _u, _v, _v, _den), None)]
    # THE DRAWN WINDOW, measured off the same arrays the panels draw.
    _pr = []
    for a in arms:
        for sD in sts:
            for q in ('u', 'v'):
                _pr.append((case.y_over_D_for(a),
                            case.var_field(a, q)[:, case.ix_at_for(a, sD)]
                            / U2))
            _uv = case.reynolds_stress(a, 'uv')
            if _uv is not None:
                _pr.append((case.y_over_D_for(a),
                            _uv[:, case.ix_at_for(a, sD)] / U2))
    ywin, ywin_rec = _energetic_window(case, _pr)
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
            # SLIDE-SCALE TYPE (advisor, deck slides 20-24, 2026-09-23):
            # sizes from pp_style.FS_B4_* -- see the note there.
            ax.tick_params(labelsize=S.FS_B4_TICK)
            if i == 0:
                ax.set_title(f'$x/D_{{\\chi}} = {sD:g}$',
                             fontsize=S.FS_B4_TITLE)
            if i == len(rows) - 1:
                ax.set_xlabel(S.SYMBOLS['yD'][0], fontsize=S.FS_B4_AXLABEL)
            # At slide-scale ticks the save-time locator's 1.5-steps on a
            # wide window (FPSq-chirp, -3..3) printed '-3.0-1.50.01.5' run
            # together.  Round steps only, fixed here (a FixedLocator is
            # left alone by pp_style._tidy_ticks), limits restored after.
            from matplotlib.ticker import MaxNLocator as _MNL
            _xt = _MNL(nbins=4, steps=[1, 2, 5, 10]).tick_values(*ywin)
            ax.set_xticks([v for v in _xt if ywin[0] <= v <= ywin[1]])
            # shortest form ('-0.5', '0', '2'): at this size the padded
            # '-0.50 0.0' pair ran together on the narrow sub windows
            from matplotlib.ticker import FuncFormatter as _FF
            ax.xaxis.set_major_formatter(
                _FF(lambda v, _p: ('%g' % (v + 0.0)).replace('-', '−')))
            ax.set_xlim(*ywin)
            if j == 0:
                ax.set_ylabel(tex, fontsize=S.FS_B4_YLABEL)
    # SANAA 2026-08-12: the m_rig band (and its legend swatch) is off every
    # mean-profile plot -- see _shade_invalid.
    # SANAA 2026-08-12 (round 4): no in-axes legend on any delivered mean
    # plot -- the upper-left box sat on the curves.  One horizontal legend
    # UNDER the axes, same handles as every other profile figure.
    # NO 'a posteriori' ON THE CANVAS (Sanaa 2026-08-14, second ruling,
    # verbatim: "remoce the posteriori, only the legend in the overleaf
    # should say that not the plot itself, same with all the other plots").
    # It was a legend TITLE here for a few hours on 08-14 and is gone; the
    # LaTeX caption is where the figure says what kind of test it is, and
    # that caption must now carry the words itself.  The legend -- the ARM
    # NAMES -- is unchanged.
    fig.legend(handles=S.legend_handles(arms, profile=True),
               loc='lower center', ncol=min(len(arms), S.B4_LEGEND_NCOL),
               bbox_to_anchor=(0.5, 0.004), fontsize=S.FS_B4_LEGEND)
    fig.suptitle('B4  resolved Reynolds-stress profiles', y=0.99)
    # The FS_B4_* sizes above would be overwritten by the suite's central
    # size ladder at save() (pp_style._enforce_size_ladder); B4 is ruled
    # onto its own slide-scale sizes, so it takes the documented exemption
    # (same mechanism as res_sub6000_correlation, Sanaa 2026-08-16).
    fig._pp_size_ladder_exempt = True
    fig.tight_layout(rect=(0, 0.125, 1, 0.965), w_pad=1.6)
    cap = (S.population(_valid_pop_text(case)) + '. ' + S.ND_STATEMENT + ' '
           + ('NON-DIMENSIONALISATION ON THIS MEMBER: the inlet is '
              'MODULATED, so the moments are normalised by the '
              'INSTANTANEOUS U(t) -- each frame divided by its own U(t) '
              'before accumulation -- and the drawn quantity is the time '
              'variance of ubar/U(t), NOT <(ubar-<ubar>_t)^2>/U^2. U_mean '
              'is exactly 1 on this path, so nothing is divided by U^2 and '
              'no label may say it is. ROW LABELS: the compact primed form '
              '<u\'u\'>_t, <v\'v\'>_t, <u\'v\'>_t (Sanaa 2026-08-14), with '
              'the PRIME defined as the fluctuation of the U(t)-NORMALISED '
              'filtered velocity. THE LATEX CAPTION MUST CARRY THAT '
              'DEFINITION, because the canvas cannot: "Primes denote '
              'fluctuations of the U(t)-normalised filtered velocity, '
              'ubar\' = ubar/U(t) - <ubar/U(t)>_t and likewise for vbar\'; '
              'each frame is divided by its own instantaneous inlet speed '
              'before accumulation, so the plotted moments are already '
              'dimensionless and are not divided by U^2." '
              if case.meta.get('nondim_star') else '')
           + 'DRAWN WINDOW: ' + str(ywin_rec.get('rule'))
           + ' -> [%s, %s] of [%s, %s]. '
             % tuple(S.num(v) for v in (list(ywin_rec['window'])
                                        + list(ywin_rec.get('full_window',
                                                            ywin))))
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
    quants = [('u', r'$\langle \bar u \rangle$', 'mean'),
              ('v', r'$\langle \bar v \rangle$', 'mean'),
              ('u', r"$\tau_{11} / U^{2}$", 'var'),
              ('v', r"$\tau_{22} / U^{2}$", 'var'),
              # cross moment when the run HAS it (metric v4+), gap only
              # when it genuinely does not -- asked of the Case, never assumed
              ('uv', r"$\tau_{12} / U^{2}$",
               'cross' if case.reynolds_stress('truth', 'uv') is not None
               else 'gap')]
    m = case.valid if case.valid is not None else np.ones((case.Nc, case.Nc),
                                                          bool)
    # measured spans of the u* panel, filled in the loop below and quoted in
    # the caption -- COMPUTED from this case, never a literal (2026-08-07).
    u_range = {}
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
        ym = {a: get(a, q)[m] for a in arms}
        # LIMITS FIXED 2026-08-07 (convention sweep). lo/hi used to come
        # from the REFERENCE curve alone, so any model point outside the
        # reference range was drawn off-canvas with nothing saying so -- on
        # the shipped run the u* panel's model tail sat outside the
        # reference range at both ends and simply vanished. The range now
        # spans EVERY drawn curve, so the panel can no longer hide the
        # points that carry the disagreement. Consequence: the u* panels
        # are wider than in the figures shipped before this date.
        allv = [xt] + [ym[a] for a in arms]
        finite = [v[np.isfinite(v)] for v in allv]
        finite = [v for v in finite if v.size]
        if not finite:
            ax.set_title(tex, fontsize=9.5)
            continue
        lo = float(min(float(v.min()) for v in finite))
        hi = float(max(float(v.max()) for v in finite))
        pad = 0.05 * (hi - lo + 1e-12)
        if kind == 'mean' and q == 'u':
            u_range = {'fDNS': (float(np.nanmin(xt)), float(np.nanmax(xt)))}
            u_range.update({S.label_for(a): (float(np.nanmin(ym[a])),
                                             float(np.nanmax(ym[a])))
                            for a in arms})
        for a in arms:
            ax.plot(xt, ym[a], '.', ms=0.8, alpha=0.25,
                    color=S.PALETTE.get(a, 'tab:gray'), rasterized=True,
                    label=S.label_for(a))
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], 'k-', lw=1.0)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect('equal')
        ax.set_xlabel(S.label_for('truth'))
        ax.set_title(tex, fontsize=9.5)
        ax.grid(alpha=0.25, lw=0.5)
    # CONVENTIONS 1b: the ordinate is named by the ARM TOKENS the panel
    # actually carries, not by the English word for them.
    axs[0].set_ylabel(' / '.join(S.label_for(a) for a in arms))
    h = [plt.Line2D([], [], marker='o', ls='none', ms=4,
                    color=S.PALETTE.get(a, 'tab:gray'),
                    label=S.model_panel_label(a)) for a in arms]
    fig.legend(handles=h, loc='lower center', ncol=len(arms),
               bbox_to_anchor=(0.5, 0.005))
    # G1 (no code) + G3 (the truth is 'fDNS', never also 'filtered truth')
    fig.suptitle('Time-averaged fields, model against fDNS', y=0.99)
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    # ---- the caption's numbers, MEASURED ON THIS CASE ---------------------
    # LITERALS REPLACED 2026-08-07 (convention sweep). The spans, the halo
    # pixel count and the enstrophy/energy ratios below used to be typed in
    # as numbers measured once, on one run, on 2026-08-06; on any other
    # member they were simply false (L014). They are computed here, from
    # this case, or the sentence that needed them is dropped.
    spans = '; '.join(f'{k} {v[0]:.2f} to {v[1]:.2f}'
                      for k, v in u_range.items())
    ut_star = S.nd_u(case, case.mean_field('truth', 'u'))
    halo = []
    for a in arms:
        um_star = S.nd_u(case, case.mean_field(a, 'u'))
        sel = m & (um_star < 0.2) & (ut_star > 0.6)
        n_h = int(sel.sum())
        if not n_h:
            halo.append(f'{S.label_for(a)}: none')
            continue
        rr = np.flatnonzero(sel.any(axis=1))
        halo.append(f'{S.label_for(a)}: {n_h} pixels, rows '
                    f'{int(rr.min())}-{int(rr.max())}')
    budget = []
    for a in arms:
        zt, za = case.shell('truth', 'Z'), case.shell(a, 'Z')
        if zt is None or za is None:
            continue
        et, ea = case.energy_spectrum('truth'), case.energy_spectrum(a)
        rz = float(np.nansum(za)) / max(float(np.nansum(zt)), 1e-300)
        bit = f'{S.label_for(a)}: {rz:.2f}x the reference enstrophy'
        if et is not None and ea is not None:
            re_ = float(np.nansum(ea)) / max(float(np.nansum(et)), 1e-300)
            bit += f' and {re_:.2f}x its energy'
        budget.append(bit)
    cap = (S.population(_valid_pop_text(case)) + '. ' + S.ND_STATEMENT + ' '
           + _avg_note(case) +
           '. [SM23] figs 2-3 convention verbatim: one panel per quantity, '
           'black 1:1 line, every grid point of the population plotted, '
           'models distinguished by colour, equal aspect so the 1:1 line is '
           'at 45 degrees. Points rasterised. '
           'AXIS LIMITS FIXED 2026-08-07: they are computed over EVERY drawn '
           'curve, not over the reference alone, so a model point outside '
           'the reference range can no longer fall off the canvas '
           'unannounced. '
           'AUDITED 2026-08-06 (Sanaa: this panel "looks extremely weird"). '
           'Three things were checked and only the last is a caveat. '
           '(1) POPULATION: both axes are the SAME mask, named above and '
           'applied to numerator and denominator alike -- there is no '
           'masked-against-full-frame mixing here. (2) '
           'NON-DIMENSIONALISATION: applied ONCE, inside a single getter '
           'shared by reference and model, so neither side is scaled twice, '
           'and the free stream is restored where the run declares its maps '
           'rotational (u* = u/U + 1). Measured spans of the u* panel on '
           'THIS case: ' + (spans or 'not available') + '. (3) THE CAVEAT -- '
           'an obstacle-halo mismatch inside the shared population, counted '
           'on this case as the pixels where the model has u* < 0.2 while '
           'the reference has u* > 0.6 -- ' + ('; '.join(halo) or 'none') +
           '. Where such pixels exist they are not scattered: they fall in '
           'the rows the obstacle spans. The coarse run uses '
           'chi_coarse = G[chi_fine], a Gaussian-smeared mask that is '
           'non-zero a couple of cells beyond the geometric body, so the '
           'model is Brinkman-dragged toward zero at cells the chi <= 0.5 '
           'criterion still admits, while the reference carries the shoulder '
           'acceleration there. Those points are a genuine difference '
           'between the two systems at the same pixels, not a scaling error '
           '-- but they are body-halo cells and the vertical streaks they '
           'make should be read as such rather than as wake statistics. '
           + ('Total spectral budget over the run, measured here: '
              + '; '.join(budget) + ' -- which is why the variance panels '
              'sit off the 1:1 line.' if budget else
              'The run stores no enstrophy shells, so no overall spectral '
              'budget is quoted beside the variance panels.'))
    return S.save(fig, outdir, name, case, cap, _prov(case))


# ==========================================================================
def fig_B5m(case, outdir, want='LES-CNN'):
    """B5, SINGLE-MODEL variant -- Sanaa 2026-08-07.

    The same 1:1 scatter as `fig_B5`, for ONE arm, with the axis labels
    carrying the QUANTITY on both sides: hatted on y (the model), fDNS-
    subscripted on x (the truth).  So a reader never has to look at a
    legend to know which axis is which, and never has to infer WHAT is
    being correlated.

    Everything else is `fig_B5`'s: same getters, same population, same
    non-dimensionalisation applied ONCE inside the shared getter, same
    limits-over-every-drawn-curve rule.  No new metric is defined here
    (L009).
    """
    # match on the TOKEN a reader sees, not the internal arm key ('nn'):
    # the request names LES-CNN and the mapping key -> token lives in one
    # place (pp_style.label_for), so this is the only correct comparison.
    arms = [a for a in _arms(case, include_truth=False)
            if S.label_for(a) == want or a == want]
    if not arms:
        return None
    a = arms[0]
    # the FILENAME carries the TOKEN a reader sees ('LES-CNN'), not the
    # internal arm key ('nn') -- the file is part of the deliverable and
    # speaks its vocabulary.
    name = ('B5_scatter_time_averaged_fields_%s'
            % str(S.label_for(a)).replace('/', '_').replace(' ', ''))
    U = S.U_ref(case)
    # (getter, kind, y-tex = the MODEL, x-tex = the TRUTH).  Sanaa asked for
    # the quantity on BOTH axes, hatted on y and fDNS-subscripted on x.  The
    # hat and the subscript go on the SYMBOL, not around the whole
    # expression: a hat spanning `tau/U^2` and a subscript hanging off `U^2`
    # both read as decorating the NORMALISER instead of the quantity.
    _sc = ('cross' if case.reynolds_stress('truth', 'uv') is not None
           else 'gap')
    quants = [
        ('u', 'mean', r'$\langle \widehat{\bar u} \rangle$',
         r'$\langle \bar u \rangle_{\mathrm{fDNS}}$'),
        ('v', 'mean', r'$\langle \widehat{\bar v} \rangle$',
         r'$\langle \bar v \rangle_{\mathrm{fDNS}}$'),
        ('u', 'var', r'$\widehat{\tau_{11}} / U^{2}$',
         r'$\tau_{11,\,\mathrm{fDNS}} / U^{2}$'),
        ('v', 'var', r'$\widehat{\tau_{22}} / U^{2}$',
         r'$\tau_{22,\,\mathrm{fDNS}} / U^{2}$'),
        ('uv', _sc, r'$\widehat{\tau_{12}} / U^{2}$',
         r'$\tau_{12,\,\mathrm{fDNS}} / U^{2}$')]
    m = case.valid if case.valid is not None else np.ones((case.Nc, case.Nc),
                                                          bool)
    fig, axs = plt.subplots(1, len(quants), figsize=(3.25 * len(quants), 3.8))
    drawn = []
    for ax, (q, kind, ytex, xtex) in zip(axs, quants):
        if kind == 'gap':
            ax.text(0.5, 0.5, 'DATA GAP\n'
                    r"cross moment $\langle uv \rangle$" '\nnot recorded',
                    ha='center', va='center', transform=ax.transAxes,
                    fontsize=9, color='#7a5c00',
                    bbox=dict(boxstyle='round,pad=0.5', fc='#f4f4f0',
                              ec='#999999', ls='--'))
            ax.set_xticks([]); ax.set_yticks([])
            continue
        if kind == 'mean':
            get = (lambda arm, qq: S.nd_u(case, case.mean_field(arm, qq))
                   if qq == 'u' else case.mean_field(arm, qq) / U)
        elif kind == 'var':
            get = lambda arm, qq: case.var_field(arm, qq) / U ** 2
        else:
            get = lambda arm, _q: case.reynolds_stress(arm, 'uv') / U ** 2
        xt = get('truth', q)[m]
        yv = get(a, q)[m]
        allv = [v[np.isfinite(v)] for v in (xt, yv)]
        allv = [v for v in allv if v.size]
        if not allv:
            continue
        lo = float(min(float(v.min()) for v in allv))
        hi = float(max(float(v.max()) for v in allv))
        pad = 0.05 * (hi - lo + 1e-12)
        ax.plot(xt, yv, '.', ms=0.8, alpha=0.25,
                color=S.PALETTE.get(a, 'tab:gray'), rasterized=True)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], 'k-', lw=1.0)
        ax.set_xlim(lo - pad, hi + pad); ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect('equal')
        # THE QUANTITY ON BOTH AXES: hat = the model, fDNS = the truth.
        ax.set_ylabel(ytex, fontsize=10.5)
        ax.set_xlabel(xtex, fontsize=10.5)
        ax.grid(alpha=0.25, lw=0.5)
        r = np.corrcoef(xt[np.isfinite(xt) & np.isfinite(yv)],
                        yv[np.isfinite(xt) & np.isfinite(yv)])[0, 1]
        # SANAA 2026-08-12: rho comes OFF the title and INTO a small box
        # inside the axes, top-left.  Same number, same population.
        ax.text(0.04, 0.96, r'$\rho$ = ' + S.num(float(r)),
                transform=ax.transAxes, va='top', ha='left', fontsize=8.5,
                bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='0.6',
                          lw=0.6, alpha=0.9), zorder=5)
        drawn.append('%s rho %s' % (ytex, S.fmt(float(r), '.4f')))
    fig.suptitle(S.label_for(a) + r'  against  fDNS', y=0.99)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    cap = (S.population(_valid_pop_text(case)) + '. ' + S.ND_STATEMENT + ' '
           + _avg_note(case) + '. SINGLE-MODEL VARIANT of B5 (Sanaa '
           '2026-08-07): one arm, and the axis labels carry the quantity '
           'itself -- hatted on the ordinate for the model, '
           'fDNS-subscripted on the abscissa for the truth. Same getters, '
           'same population and the same one-time non-dimensionalisation '
           'as B5, so the panels are the B5 panels restricted to one arm. '
           'Per-panel correlation over the population: '
           + '; '.join(drawn) + '.')
    return S.save(fig, outdir, name, case, cap, _prov(case))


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
                     + r'$\mathcal{E}_1 = $ ' + S.num(L1),
                     fontsize=9.5)
        ax.set_xlabel(r'$(x - x_c)/D_{\chi}$')
    axs[0].set_ylabel(S.SYMBOLS['yD'][0])
    S.colorbar_same_size(
        fig, axs[-1], im,
        r'$|\bar u_m - \bar u_{\mathrm{fDNS}}|$')
    # Sanaa 2026-08-06 (B6): the mathematical expression of the error IS the
    # title, and it is written with u_m because the panels are a group of
    # models, not one named model.
    fig.suptitle(r'$\mathcal{E}_1 = \langle\, |\bar u_m - '
                 r'\bar u_{\mathrm{fDNS}}|\, \rangle$', y=0.995)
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
def _stripe_bands(case, kmax):
    """Ring-index stripes for B7's band means, from the RUN'S OWN edges.

    LITERALS REMOVED 2026-08-07 (convention sweep). The stripes used to be
    written as `[(1,25), (25,50), (50,100), (100,240), (240,kmax+1)]`. The
    `240` there is the de-aliasing cut typed in as a number, and it is the
    same defect _band_table() already documents at length for B11:

      * `240` is 512^2-era history. This run's cut is whatever
        `meta['band_convention']['k_dealias']` records, resolved by the rig
        from the solver's own radial mask.
      * on a 256^2 run kmax = 128, so the last stripe `(240, kmax+1)` was
        an EMPTY slice that drew nothing at all, silently -- and the stripe
        below it, `(100, 240)`, was clipped to (100, 129) and so claimed
        the whole band above the real cut as if it were one band.

    The edges now come from `metrics.band_edges_index` with 'DEALIAS'
    resolved from the run, are clipped to the run's cut and to kmax, and a
    band that ends up empty is DROPPED rather than drawn over nothing. A
    run that records no k_dealias gets NO stripes and a printed reason --
    the edge is never guessed.

    Returns (bands, k_dealias_ring, why) where `why` is '' when the overlay
    was drawn and the reason it was not otherwise.
    """
    M = S.require_metrics('B7 band stripes')
    kd = (case.meta.get('band_convention') or {}).get('k_dealias')
    try:
        kd = float(kd)
    except (TypeError, ValueError):
        kd = np.nan
    if not np.isfinite(kd):
        why = ('band-mean stripes omitted: this run records no '
               "band_convention['k_dealias'], and two of the metric bands "
               'have a DEALIAS edge. CONVENTIONS section 1 forbids taking '
               'that edge from a column name, so no stripe is drawn rather '
               'than one drawn at a guessed cut.')
        print(f'[pp_posteriori] B7: {why}')
        return [], np.nan, why
    # every edge the run's own bands define, resolved once; the partition
    # they induce is what the stripes show. The low edge is 1, not 0: the
    # drawn population starts at ring 1 (sel), so a stripe reaching ring 0
    # would average a shell the panel does not show.
    edges = {1.0, float(min(kd, kmax)), float(kmax)}
    for key, _lo, _hi in _band_specs():
        lo, hi = M.band_edges_index(key, kd, n_grid=case.Nc)
        for e in (lo, hi):
            if e is None or not np.isfinite(float(e)):
                continue
            e = float(e)
            if 1.0 <= e <= kmax:
                edges.add(e)
    e = sorted(edges)
    bands = [(a, b) for a, b in zip(e[:-1], e[1:]) if b > a]
    return bands, kd, ''


def _band_caption(bands, kd_ring, band_why, case):
    """What the band stripes are, in physical k, from the run's own edges."""
    if band_why:
        return ' BAND-MEAN STRIPES: ' + band_why
    f = 2.0 * np.pi / float(case.L_dom)
    txt = ', '.join(f'{f * lo:.2f}-{f * hi:.2f}' for lo, hi in bands)
    return (' BAND-MEAN STRIPES, EDGES FROM THIS RUN (fixed 2026-08-07): the '
            'stripe edges used to be the literals 25 / 50 / 100 / 240 / '
            'Nyquist in ring index. The 240 was the de-aliasing cut typed in '
            'as a number and it is 512^2-era history, so on this grid the '
            'top stripe was an empty slice that drew nothing and the one '
            'below it silently claimed the whole band above the real cut. '
            'The edges now come from the metric band specification with the '
            "DEALIAS edge resolved from this run's own recorded cut (ring "
            f'{kd_ring:.2f} = k_phys {f * kd_ring:.2f}), clipped to the '
            'Nyquist ring, with any band that ends up empty dropped rather '
            f'than drawn over nothing. Stripes shown, in k_phys: {txt}.')


def fig_B7(case, outdir):
    name = 'B7_energy_enstrophy_spectra'
    arms = _arms(case, include_truth=False)
    # ABSCISSA = PHYSICAL WAVENUMBER (CONVENTIONS section 1, fixed
    # 2026-08-07).  Selection and band edges stay in ring index because
    # that is what the shell axis is indexed by; only what is DRAWN and
    # LABELLED is converted, once, here.
    k_i = case.k_idx
    # CONVENTIONS 1a (Sanaa override 2026-08-07): a SPECTRUM is drawn
    # against the MODE INDEX.  `f_kp` is the index -> abscissa factor every
    # ring mark on this figure passes through, so it moves the marks with
    # the curves and there is exactly one place to change.  Section 1 still
    # rules k_phys wherever a spectral quantity meets a physical constant --
    # the band table below is unaffected.
    kx = case.k_idx
    f_kp = 1.0
    kmax = case.Nc // 2
    sel = (k_i >= 1) & (k_i <= kmax)
    bands, kd_ring, band_why = _stripe_bands(case, kmax)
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

    shade_entries = []
    for row, which in enumerate(['E', 'Z']):
        tru = _spec('truth', which)
        ax, axr = axs[row]
        ax.loglog(kx[sel], tru[sel], **S.style_for('truth'))
        for a in arms:
            ax.loglog(kx[sel], _spec(a, which)[sel], **S.style_for(a))
        for lo, hi in bands:
            # band means as ONE stripe style, so the legend below the plots
            # can name it in a single entry (Sanaa: "blue stripe = band
            # mean"). Per-model stripes in per-model colours were what made
            # the panel unreadable.
            # edges are the run's own (see _stripe_bands) and are floats, so
            # the stripe is drawn between the edges themselves; a band that
            # selects no shell is SKIPPED rather than drawn as a NaN rule.
            mm = sel & (k_i >= lo) & (k_i < hi)
            if not mm.any():
                continue
            ax.hlines(float(np.nanmean(tru[mm])), f_kp * lo, f_kp * hi,
                      **BAND_STRIPE)
        if which == 'E' and np.isfinite(brk):
            # the band where the reported E(k) rests on a windowed velocity
            # transform is still SHADED -- the caveat has to survive
            # somewhere a reader can see it -- but it is no longer captioned
            # on the canvas.
            _c, _al = S.SHADE_IDENTITY
            for _a in (ax, axr):
                _a.axvspan(f_kp * brk, f_kp * kmax, color=_c, alpha=_al,
                           zorder=0)
            shade_entries.append(S.shade_handle(
                S.SHADE_IDENTITY,
                r'$Z(k) < 0.9\,k_{\rm phys}^{2} E(k)$'))
        ax.set_ylabel(rf'${which}(k)$')
        ax.grid(alpha=0.25, lw=0.5, which='both')
        ax.set_title((r'$E(k)$' if which == 'E'
                      else r'$Z(k)$'), fontsize=9.3)
        # SANAA 2026-08-12 (round 4): the in-axes legend that sat in the
        # E(k) panel is gone -- every entry (arms, shaded band, stripe)
        # moves into the ONE horizontal legend under the axes below.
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
            axr.loglog(kx[sel], np.where(ok, r, np.nan), **st)
            faint = dict(st); faint['alpha'] = 0.28; faint.pop('label', None)
            axr.loglog(kx[sel], np.where(ok, np.nan, r), **faint)
        axr.axhline(1.0, color='k', lw=0.9, ls='--')
        axr.grid(alpha=0.25, lw=0.5, which='both')
        axr.set_ylabel(rf'${which}(k)\,/\,{which}_{{\rm fDNS}}(k)$')
        kd = (case.meta.get('band_convention') or {}).get('k_dealias')
        if kd:
            axr.axvline(f_kp * float(kd), color='0.4', ls=':', lw=1.0)
        axs2 = axr.twinx()
        axs2.loglog(kx[sel], np.maximum(share, 1e-16), color='#b07030',
                    lw=0.9, ls='-', alpha=0.75)
        axs2.axhline(SHARE_FLOOR, color='#b07030', lw=0.8, ls=':')
        axs2.set_ylabel(rf'${which}_{{\rm fDNS}}(k)\,/\,'
                        rf'\sum_{{k}} {which}_{{\rm fDNS}}(k)$',
                        color='#b07030', fontsize=8.0)
        axs2.tick_params(axis='y', labelcolor='#b07030', labelsize=7.5)
        # The faint/solid rule is a POPULATION statement; CONVENTIONS 1b
        # keeps prose off the canvas, so the threshold is written as
        # mathematics and its reason lives in the sidecar.
        axr.set_title(rf'${which}(k)\,/\,{which}_{{\rm fDNS}}(k)$'
                      '\n'
                      rf'(solid: ${which}_{{\rm fDNS}}(k)\,/\,'
                      rf'\sum_k {which}_{{\rm fDNS}} \geq '
                      rf'{SHARE_FLOOR:g}$)', fontsize=9.0)
        if row == 1:
            ax.set_xlabel(S.kaxis_label(case.L_dom))
            axr.set_xlabel(S.kaxis_label(case.L_dom))
    # the ONE legend under the plots (Sanaa; round 4 2026-08-12 folded the
    # arm entries and the shaded-band entry into it too -- no in-axes
    # legend anywhere on a delivered mean plot).  The stripe entry is
    # still drawn only when a stripe exists: a legend entry for an absent
    # artist is a claim about a curve that is not there.
    handles = S.legend_handles(['truth'] + arms) + shade_entries
    if bands:
        # CONVENTIONS 1b: the stripe is named by its DEFINING OPERATION in
        # math, not in prose -- it is the truth spectrum's mean over the
        # shells between the run's own band edges.  ('band mean' in English
        # survived here until 2026-08-11; figure legends are not stripped
        # by _strip_canvas_prose, so the string reached the delivered B7.)
        handles.append(plt.Line2D(
            [], [], label=r'$\langle\,\cdot\,\rangle_{k_1\leq k<k_2}$',
            **BAND_STRIPE))
    fig.legend(handles=handles, loc='lower center',
               bbox_to_anchor=(0.5, 0.005), ncol=min(len(handles), 6),
               fontsize=9)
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
           + _band_caption(bands, kd_ring, band_why, case) +
           ' RESOLVED 2026-08-05 (metrics.py, THE '
           'E(k) RULING; the numbers in this paragraph are that ruling\'s '
           'CONTROL measurements, pinned there, not measurements of the run '
           'in front of you -- this run\'s own identity numbers are the '
           'consistency block at the end of this caption): the accumulator '
           'is correct -- unmasked, the same '
           'code satisfies the identity to 6.8e-3 -- and the departure is '
           'the SHARP VALID WINDOW acting on E alone, because velocity is '
           'nonlocal in omega (1/r tail) and is still O(1) at the mask edge '
           'while omega is compact and nearly zero there. In that control, '
           'Z stays within 0.88-1.17 with no trend while E is '
           'inflated x2.5 at k_phys 20, x9 at k_phys 50 and x17 at '
           'Nyquist. E(k) '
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
        _f = 2.0 * np.pi / float(case.L_dom)
        _brk = c.get('k_identity_break')
        _brk = (None if _brk is None or not np.isfinite(float(_brk))
                else _f * float(_brk))
        cap += (f' Z = k_phys^2 E over k_phys {_f * 5:.2f}-{_f * 30:.2f}: '
                f'median {med:.4f}, range '
                f'[{lo:.4f}, {hi:.4f}]; the identity departs above k_phys = '
                f"{S.fmt(_brk, '.2f')}, which is the "
                f'shaded band on the energy row.')
    return S.save(fig, outdir, name, case, cap, _prov(case))


# ==========================================================================
def _pi_gate_status(case):
    """What CONVENTIONS section 9's gate actually said about THIS run.

    The gate withholds a figure whose model curve is a Pi field when the
    run's stored model-side closure fails the integrity check. A run that
    records no such check is NOT gated, and saying "this figure passed the
    gate" there would be a claim about a check that never ran (L014).
    """
    ig = (getattr(case, 'apriori', None) or {}).get('arm_pi_integrity')
    if not ig:
        return ('CONVENTIONS section 9: this run records no model-side Pi '
                'integrity check, so the gate had nothing to evaluate and '
                'this figure is NOT certified by it -- the curves are drawn '
                'on the run\'s word that what it stored is what it '
                'injected.')
    if ig.get('ok', True):
        return ('CONVENTIONS section 9: the run\'s model-side Pi passed the '
                'integrity gate ('
                + str(ig.get('empirical_check') or 'provenance check')
                + '), so what is drawn is the closure the run recorded as '
                'injected.')
    return ('CONVENTIONS section 9: the gate FAILED on this run, which is '
            'why this figure is withheld rather than captioned.')


def fig_B8(case, outdir):
    name = 'B8_sgs_transfer_budget_consistency'
    # CONVENTIONS section 9 GATE ADDED 2026-08-07 (convention sweep). Every
    # curve on this figure is derived from the MODEL-SIDE Pi, so it is
    # exactly the class of figure section 9 covers: if the recorder wrote
    # the scheme residual p_n under the model's name, these are traces of a
    # different physical object. The gate lives in pp_apriori (one
    # implementation, L009) and WITHHOLDS the figure rather than captioning
    # it. It is imported here, locally, so B8 does not pay for it at module
    # import and a suite without pp_apriori still renders the rest.
    try:
        from pp_apriori import _require_arm_pi
    except ImportError:
        _require_arm_pi = None
    if _require_arm_pi is not None:
        _require_arm_pi(case, 'B8  a-posteriori SGS-term consistency',
                        'protocol 3.2, bullet 8')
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
    lines = []
    for a, pi in have.items():
        sc = np.asarray(pi['scal'], dtype=float)
        t = S.tau(case, sc[:, 0])
        # H2/H3: non-dimensional, and no overbar on Pi.
        for j, (col, tex, nd) in enumerate([
                (1, r'$[\langle \Pi^{2}\rangle]^{1/2}$',
                 lambda q: S.nd_pi(case, q)),
                (2, r'$\langle \bar\omega,\, \Pi \rangle$',
                 lambda q: S.nd_omPi(case, q)),
                (3, r'$-\langle \bar\psi,\, \Pi \rangle$',
                 lambda q: S.nd_negpsiPi(case, q))]):
            g, nbad = S.guard(nd(sc[:, col]))
            axs[j].plot(t, g, color=S.PALETTE.get(a, 'gray'), lw=0.9,
                        label=S.label_for(a))
            axs[j].set_xlabel(S.tau_label(case)); axs[j].set_ylabel(tex)
            if nbad:
                lines.append(f'{a}/{tex}: {nbad} non-finite rows masked')
        # cumulative energy injection -> the open-loop budget certificate.
        # TIME INTEGRAL FIXED 2026-08-07 (convention sweep). This used to be
        # cumsum(series) * dt with the SOLVER's dt, while the caption
        # appended S.TIME_INTEGRAL, which promises "trapezoid on the actual
        # metric time grid". Those are different numbers whenever the rows
        # are not one solver step apart -- the rows carry their own times in
        # column 0 and the recorded cadence is not the step -- so the
        # certificate did not integrate the series it was drawn from. It is
        # now a trapezoid on sc[:, 0], the series' own sample times.
        # Consequence: this number changes by the ratio of the recording
        # cadence to dt against every B8 shipped before this date.
        g_e, nbad_e = S.guard(sc[:, 3])
        t_e = np.asarray(sc[:, 0], dtype=float)
        okm = (~np.ma.getmaskarray(g_e)) & np.isfinite(t_e)
        cum = (float(_TRAPZ(np.asarray(g_e)[okm], x=t_e[okm]))
               if int(okm.sum()) >= 2 else np.nan)
        lines.append(f'{S.label_for(a)}: cumulative energy injection over '
                     f'the window = {S.fmt(cum, ".4e")} per valid px '
                     f'(trapezoid on the {int(okm.sum())} finite recorded '
                     f'sample times'
                     + (f', {nbad_e} non-finite rows dropped)' if nbad_e
                        else ')'))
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
           + '. ' + S.PI_CONVENTION_NOTE +
           ' EVERY CURVE HERE IS A MODEL-SIDE Pi QUANTITY, so that note '
           'governs this figure directly: read the SHAPE of each trace and '
           'the SIGN structure of each lobe, and do not read the levels '
           'against the reference convention. ' + _pi_gate_status(case)
           + ' ' + '  |  '.join(lines))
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


def _omega_amplitude(case, arm, mask):
    """(value, tex, what) -- the amplitude number a B9 panel reports.

    CONVENTIONS section 13: a fluctuation statistic is a CENTRAL moment,
    and the previous number here was not one -- it was sqrt of the spatial
    mean of the plotted field squared, printed as "rms". Where the run
    stores both the first and second vorticity moment the CENTRAL form is
    used, through the shared helper (metrics.rms_map), and the uncentred
    fallback is labelled for what it is instead of borrowing the name.

    The stored moment maps are already time MEANS -- both loaders divide
    the accumulators by the frame count when they build the Case -- so the
    divisor passed to rms_map is 1, not the frame count.
    """
    M = S.require_metrics('B9 vorticity amplitude')
    mk = np.asarray(mask, dtype=bool)
    try:
        s1 = case.mean_field(arm, 'om')
        s2 = case.mean_field(arm, 'om2')
    except (KeyError, IndexError):
        return np.nan, '', ''
    r = S.nd_omega(case, M.rms_map(s1, s2, n_stats=1))
    v = r[mk]
    v = v[np.isfinite(v)]
    if not v.size:
        return np.nan, '', ''
    return (float(np.sqrt(np.mean(v ** 2))),
            r'$[\langle \bar\omega^{\prime 2} \rangle]^{1/2}$',
            'central: sqrt(<w^2> - <w>^2) from the stored first and second '
            'moments, then root-mean-squared over the population')


def _omega_second_moment(field, mask):
    """sqrt(<w*^2>) of the DRAWN map -- an UNCENTRED second moment, named
    as one (CONVENTIONS section 13)."""
    v = np.asarray(field, dtype=float)[np.asarray(mask, dtype=bool)]
    v = v[np.isfinite(v)]
    if not v.size:
        return np.nan
    return float(np.sqrt(np.mean(v ** 2)))


def fig_B9(case, outdir):
    """Instantaneous vorticity fields, one panel per model.  When the run
    stores no snapshots (the usual case for a metrics-only rollout) the
    TIME-MEAN vorticity is shown instead, labelled as such."""
    name = 'B9_vorticity_fields'
    M = S.require_metrics('B9 vorticity fields')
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
    tau_s = _snapshot_time(case, inst)
    # COLOUR SCALE FIXED 2026-08-07 (convention sweep). The panels used to
    # take vmax = nanpercentile(|omega*|, 99) off the reference field, i.e.
    # a scale chosen from the data -- exactly the free scaling CONVENTIONS
    # section 3a BANS for vorticity, and it made two members' panels
    # incomparable and hid how much of each panel was clipped. The scale is
    # now the section's fixed pair, by HORIZON: the short pair for the
    # 3 T_shed panel, the long pair otherwise. Consequence: panels shipped
    # before this date used a different (per-run) range and their apparent
    # contrast is not comparable with these.
    horizon = ('short' if (have_inst and tau_s is not None
                           and np.isfinite(tau_s)
                           and abs(float(tau_s) - S.FIELD_SNAPSHOT_PERIODS)
                           <= 0.5)
               else 'long')
    member = S.member_of(case)
    try:
        vlim = S.vorticity_norm(horizon, member)
        note = S.vorticity_note(horizon, member)
        provisional = M.omega_star_vlim_is_provisional(member)
    except KeyError:
        # Section 3a: a member with no ruled limit needs one picked by the
        # section's own criterion and RATIFIED. Deriving one here would be
        # the per-panel free scaling the section bans, so the figure is not
        # drawn and says why.
        fig = S.gap_card(
            'B9  instantaneous vorticity fields',
            f'a fixed omega* colour limit for member '
            f'{member or "(not recorded by this run)"}. CONVENTIONS section '
            f'3a bans free scaling for vorticity and forbids transferring '
            f"another geometry's limit, so no panel can be drawn.",
            'a limit picked by the section 3a criterion (about 1 percent '
            'saturation of |omega*| on the stated population), stated with '
            'how it was chosen, ratified, and added to the shared table in '
            'ml_closure/metrics.py -- after which this figure renders '
            'unchanged.',
            'protocol 3.2, bullet 9')
        return S.save(fig, outdir, name, case, provenance=_prov(case))
    levels = np.linspace(vlim[0], vlim[1], 13)
    # the reference amplitude every panel is compared against
    _tru_amp, _amp_tex, _amp_what = _omega_amplitude(case, 'truth', m)
    if not np.isfinite(_tru_amp):
        _tru_amp = _omega_second_moment(fields['truth'], m)
        _amp_tex = r'$[\langle \bar\omega^{2} \rangle]^{1/2}$'
        _amp_what = ('UNCENTRED second moment of the drawn map: this run '
                     'does not store the second vorticity moment, so no '
                     'central fluctuation amplitude can be formed and the '
                     'number is not called an r.m.s.')
        _central = False
    else:
        _central = True
    ncol = 2 if len(arms) > 2 else len(arms)
    nrow = int(np.ceil(len(arms) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 4.4 * nrow),
                            sharey=True, sharex=True, squeeze=False)
    axs = axs.ravel()
    sat_by_arm = {}
    for ax, a in zip(axs, arms):
        im, sat, panel_note = S.show_vorticity(
            ax, fields[a], horizon, mask=m, extent=ext, member=member,
            # the ruled display rule: 0 inside chi_obs > 0.5, the
            # member's periodic-image strip zeroed, nothing else blanked
            chi=case.chi, wrap_rows=getattr(case, 'wrap_rows', None),
            # CONVENTIONS 15: sponge + detached strip zeroed where the
            # Case carries the maps (stats.npz stores none today, so this
            # is a no-op until a bundle ships them; the delivered field
            # plots come from fr_core.display, which has the full set)
            chi_sponge=getattr(case, 'chi_sponge', None),
            strip_rows=getattr(case, 'strip_rows', None))
        sat_by_arm[a] = sat
        S.draw_obstacle(ax, case.chi, ext, color='k')
        if _central:
            _amp = _omega_amplitude(case, a, m)[0]
        else:
            _amp = _omega_second_moment(fields[a], m)
        sub = ''
        if np.isfinite(_amp) and np.isfinite(_tru_amp) and _tru_amp > 0:
            sub = ('\n' + _amp_tex + r' $= %s$  ($\times %s$ fDNS)'
                   % (S.num(_amp), S.num(_amp / _tru_amp)))
        # section 3a: the panel states WHICH scale it uses and its
        # saturating fraction. The first clause of the shared note carries
        # the scale and the horizon; the provisional flag and the clipped
        # fraction are appended.
        # CONVENTIONS 1b: the panel states its scale and its saturating
        # fraction AS MATHEMATICS.  Section 3a's requirement is that both
        # numbers be visible, not that they be described in English; the
        # prose form of the note (which scale, which section ruled it, and
        # on what population the fraction was measured) is recorded in the
        # sidecar through `caption_text`.
        scale_line = (r'$\bar\omega \in [%g,\, %g]$' % tuple(vlim))
        if provisional:
            scale_line += r'$^{\dagger}$'
        if np.isfinite(sat):
            scale_line += r',  $f_{\rm sat} = %.2f\%%$' % (100 * sat)
        if tau_s is not None and np.isfinite(tau_s):
            # ADVISOR 2026-09-23 (deck slides 14-19): the value is (t - t0)/T_shed
            # (_snapshot_time: t0 = t0_stats/t_start, the SAME origin as the C3
            # correlation axis via pp_style._tau_origin; verified per member
            # 2026-09-23, snap tau 2.94-3.01, registry t_start/T_shed match), so
            # the title now says so instead of the bare t/T_shed.
            scale_line += r',  $(t - t_0)/T_{\mathrm{shed}} = %d$' % int(round(float(tau_s)))
        ax.set_title(S.model_panel_label(a) + sub + '\n' + scale_line,
                     fontsize=9.5)
        # colourbar the same physical size as ITS panel (H5)
        S.colorbar_same_size(fig, ax, im, S.sym('omega_star'))
    for ax in axs[len(arms):]:
        ax.axis('off')
    for ax in axs[max(0, len(arms) - ncol):len(arms)]:
        ax.set_xlabel(r'$(x - x_c)/D_{\chi}$')
    for r in range(nrow):
        axs[r * ncol].set_ylabel(S.SYMBOLS['yD'][0])
    if have_inst and tau_s is not None:
        title = (r'Instantaneous vorticity,  $T = %.2f\, T_{\mathrm{shed}}$'
                 % tau_s)
    elif have_inst:
        title = 'Instantaneous vorticity'
    else:
        title = 'Time-averaged vorticity (no snapshot in this run)'
    fig.suptitle(title, y=0.995)
    # SLIDE-SCALE TYPE (deck-wide 12 pt-at-placed-size bar, 2026-09-23):
    # see pp_style.FS_B9_*.  Exempt from the save-time ladder, which would
    # otherwise put everything back to 8.8-10.5 pt.
    fig._pp_size_ladder_exempt = True
    for _ax in fig.axes:
        _ax.tick_params(labelsize=S.FS_B9_TICK)
        _ax.xaxis.label.set_fontsize(S.FS_B9_AXLABEL)
        _ax.yaxis.label.set_fontsize(S.FS_B9_AXLABEL)
        if _ax.get_title():
            _ax.title.set_fontsize(S.FS_B9_TITLE)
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
    # HIGH-k EXCESS, MEASURED ON THIS CASE (2026-08-07). The caption used to
    # assert "4.7 percent against 1.1 percent, a 4.2x grid-scale excess" as
    # a literal from one run; it is computed here from this run's own shells
    # and its own recorded dealias ring, or the sentence is dropped.
    kd_ring = (case.meta.get('band_convention') or {}).get('k_dealias')
    tail = []
    try:
        kd_ring = float(kd_ring)
    except (TypeError, ValueError):
        kd_ring = np.nan
    zt = case.shell('truth', 'Z')
    if np.isfinite(kd_ring) and zt is not None:
        hi = case.k_idx > kd_ring
        for a in arms:
            za = case.shell(a, 'Z')
            if za is None:
                continue
            fr = float(np.nansum(za[hi])) / max(float(np.nansum(za)), 1e-300)
            tail.append(f'{S.label_for(a)} {100 * fr:.2f}%')
    sat_txt = '; '.join(f'{S.label_for(a)} {100 * sat_by_arm[a]:.2f}%'
                        for a in arms if np.isfinite(sat_by_arm.get(a, np.nan)))
    amp_note = (' The number under each panel title is ' + _amp_what + '.'
                if _amp_what else '')
    cap = (S.population(_valid_pop_text(case)) + '. ' + S.ND_STATEMENT + ' '
           + _avg_note(case) + matched +
           f' Signed field, so cmap = seismic centred on zero (project '
           f'rule). COLOUR SCALE (CONVENTIONS section 3a, applied here from '
           f'2026-08-07): the FIXED symmetric {horizon}-horizon scale '
           f'{vlim[0]:.3g} to {vlim[1]:.3g} in units of '
           + r'$\omega D/U$' +
           f', identical on every panel -- "{note}". Free scaling is banned '
           f'for vorticity, and what this figure used to do (vmax = the 99th '
           f'percentile of the reference field) was exactly that: a scale '
           f'read off the data, different on every run, with no statement of '
           f'how much of each panel it clipped. Equivalent contour levels '
           f'would be {levels[0]:.2f} to {levels[-1]:.2f} in steps of '
           f'{levels[1] - levels[0]:.2f} ([KPC24] fig 9 states its levels '
           f'explicitly in the caption -- so does this one). Aspect '
           f'preserved, centred fit; interpolation gaussian; colourbar the '
           f'same physical size as its panel. '
           'SATURATION, STATED per panel and repeated here rather than '
           'hidden: '
           + (sat_txt or 'not computable on this population') +
           ' of the stated population falls outside the colour range.'
           + amp_note +
           ' AMPLITUDE NUMBERS ARE CENTRAL MOMENTS from 2026-08-07 wherever '
           'the run stores the second moment: the previous subtitle printed '
           'sqrt of the mean squared field and called it an r.m.s., which is '
           'an UNCENTRED second moment (CONVENTIONS section 13). The '
           'correlation figure this caption used to quote is DELETED rather '
           'than restated: it was never computed anywhere in this module, '
           "and the suite's correlation convention (centred vs uncentred per "
           'section 13) belongs to the shared metric module, not to a '
           'duplicate written inside a plotting script. '
           + ('GRID-SCALE CONTENT, measured on this run: share of each '
              'field\'s own enstrophy above the recorded dealias ring '
              f'{kd_ring:.2f} -- ' + '; '.join(tail) + '. '
              if tail else
              'No grid-scale share is quoted: this run records no dealias '
              'ring, or no enstrophy shells, so the comparison cannot be '
              'made here. ') +
           'NO LOW-WAVENUMBER CUT IS APPLIED '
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
                  (axs[1], r'$E(k) = Z(k)/k_{\mathrm{phys}}^{2}$')):
        ax.set_xlabel(S.kaxis_label())
        ax.set_title(t, fontsize=10)
        ax.grid(alpha=0.25, lw=0.5, which='both')
    axs[0].legend(fontsize=7.5, ncol=2)
    Ns = [g['Nc'] for g in grids]
    er = [g.get('err_rel_median', np.nan) for g in grids]
    good = np.isfinite(np.asarray(er, dtype=float))
    if good.any():
        axs[2].semilogy(np.asarray(Ns)[good], np.asarray(er)[good],
                        'o-', color='#333333')
    axs[2].set_xlabel(S.SYMBOLS['Nc'][0])
    axs[2].set_ylabel(r'median $\varepsilon_{\rm inj}$')
    axs[2].set_title(r'$\varepsilon_{\rm inj}(N_c)$', fontsize=10)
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
# Retained for readers that only need the column-name order. The EDGES are
# never taken from these strings -- see _band_specs()/_band_table().
BAND_KEYS = ('k25', 'k50', 'k100', 'k100_240', 'k240_nyq')


def _band_table(case):
    """(key, label, k_phys_lo, k_phys_hi) for the run's metric bands.

    CONVENTIONS section 1: band edges are quoted in PHYSICAL wavenumber.
    The stored column names carry RING INDICES (the legacy scheme the
    convention explicitly says not to copy forward), so they are converted
    here, once, and the labels a reader sees are k_phys throughout.

    LABELS NOW COME FROM THE PRODUCER (2026-08-07).  The band edges are
    NOT a property of the column NAME.  `metrics.BAND_SPECS` defines them
    as (None, 25), (None, 50), (None, 100), (100, 'DEALIAS'),
    ('DEALIAS', corner), and 'DEALIAS' is resolved AT RUN TIME from the
    solver's own radial dealias mask (`metrics.k_dealias_of`, stored by
    the rig as `k_dealias_idx`).  The literals `240` and `nyq` in the
    column names are 512^2-era history and were never the edges.

    WHAT THE HARD-CODED LITERALS COST, measured on the shipped 20-period
    FPC-const run (k_dealias_idx = 119.708, i.e. k_phys 29.93):

      * `k100_240` really integrates rings 100 -> 119.71, k_phys
        25.00 -> 29.93.  Reading `240` off the name and clamping it to the
        shell axis printed "25.00 < k_phys <= 45.00" -- an upper edge 51
        percent too high, over a spectrum falling ~3 decades across the
        interval it invented.
      * `k240_nyq` really integrates rings 119.71 -> 181, k_phys
        29.93 -> 45.25.  Reading `240` off the name made the interval
        (240, 181) -- inverted -- so the loop DROPPED it as empty.  It is
        not empty: on that run its band enstrophy ratio is 0.071 (median)
        against 29.5 for the band below it, i.e. the one band where the
        model is UNDER-energised was the one band the figures omitted,
        while the band shown in its place read 53.9 at worst.  That single
        substitution is the whole "orders of magnitude" disagreement
        against the post-hoc per-band tables.

    Edges are therefore taken from metrics.BAND_SPECS with 'DEALIAS'
    resolved by the run's own `band_convention['k_dealias']` (L009 single
    source, L011 read-the-artifact, L019 physical k).  A run that did not
    record its dealias cut yields no top bands rather than guessed ones.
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
    kd = bc.get('k_dealias')
    kd = None if kd is None else float(kd)
    f = 2.0 * np.pi / float(case.L_dom)

    def edge(e):
        """Resolve one BAND_SPECS edge to a ring index, or None."""
        if e is None:
            return None
        if e == 'DEALIAS':
            return kd
        return float(e)

    out = []
    for key, lo, hi in _band_specs():
        lo_v = 0.0 if lo is None else edge(lo)
        hi_v = k_top if hi is None else edge(hi)
        if lo_v is None or hi_v is None:
            continue                     # unresolved edge -> never guessed
        lo_v, hi_v = min(lo_v, k_top), min(hi_v, k_top)
        if hi_v <= lo_v:
            continue
        lo_p, hi_p = f * lo_v, f * hi_v
        tex = (r'$k_{\mathrm{phys}} \leq %.2f$' % hi_p if lo_v == 0
               else r'$%.2f < k_{\mathrm{phys}} \leq %.2f$' % (lo_p, hi_p))
        out.append((key, tex, lo_p, hi_p))
    return out


def _band_specs():
    """metrics.BAND_SPECS, from the producer module (L009).

    Falls back to a literal copy ONLY if ml_closure is not importable, and
    the copy is the same tuple, 'DEALIAS' sentinels included -- never
    numeric edges baked in here.
    """
    try:
        import sys as _s
        from pathlib import Path as _P
        _ml = str(_P(__file__).resolve().parents[2] / 'ml_closure')
        if _ml not in _s.path:
            _s.path.insert(0, _ml)
        import metrics as _M
        return list(_M.BAND_SPECS)
    except Exception:
        return [('k25', None, 25.0), ('k50', None, 50.0),
                ('k100', None, 100.0), ('k100_240', 100.0, 'DEALIAS'),
                ('k240_nyq', 'DEALIAS', None)]


def _band_denominator(case, bands):
    """(den_per_band, floor, why) -- the MAGNITUDE of the zb denominator.

    CONVENTIONS section 12: a ratio is only quotable where its denominator
    is a meaningful fraction of the field's own scale, the floor must be
    STATED, and the denominator must be reported next to the ratio. B11
    drew zb with no denominator guard at all.

    WHAT THIS CAN AND CANNOT DO, stated because it constrains the guard.
    progress.csv stores the RATIO zb and the NUMERATOR's own share
    (bandfrac); it does not store the denominator, so no per-step
    denominator exists to gate on. The magnitude used here is therefore the
    run's own time-mean truth enstrophy summed over the same band, which is
    a DIFFERENT reduction from the per-step band-passed, valid-re-restricted
    norm zb is formed with (the caption already states that the two differ).
    It is used only as an order-of-magnitude gate on whether a band has a
    denominator at all -- never as a value, and never to rescale zb.

    The floor is 1 percent of the r.m.s. band denominator, via the shared
    helper, so the figure can print it.
    """
    MET = S.require_metrics('B11 denominator guard')
    zt = case.shell('truth', 'Z')
    if zt is None or not bands:
        return None, np.nan, ('this run stores no reference enstrophy '
                              'shells, so the denominator magnitude cannot '
                              'be formed and no floor is applied')
    k_i = case.k_idx
    f = 2.0 * np.pi / float(case.L_dom)
    den = []
    for _key, _tex, lo_p, hi_p in bands:
        lo_i, hi_i = lo_p / f, hi_p / f
        mm = (k_i >= 0) if lo_i <= 0 else (k_i > lo_i)
        mm = mm & (k_i <= hi_i)
        den.append(float(np.nansum(zt[mm])) if mm.any() else np.nan)
    den = np.asarray(den, dtype=float)
    ok = np.isfinite(den)
    if not ok.any():
        return None, np.nan, ('no band of this run resolves onto the stored '
                              'shell axis, so no denominator magnitude exists')
    return den, MET.scale_floor(den, mask=ok, frac=0.01), ''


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
    # DENOMINATOR GUARD ADDED 2026-08-07 (CONVENTIONS section 12). zb was
    # drawn with no guard on its denominator at all, so a band holding
    # essentially no reference enstrophy could post a headline excursion.
    # `den_below` marks the bands whose denominator falls under the stated
    # floor; their traces are drawn FAINT and their matrix cells are
    # flagged, and the floor itself is printed on the figure.
    den_band, den_floor, den_why = _band_denominator(case, bands)
    den_below = (np.zeros(len(bands), bool) if den_band is None
                 or not np.isfinite(den_floor)
                 else ~(np.abs(den_band) >= den_floor))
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
        for ib, ((key, tex, _lo, _hi), c) in enumerate(zip(bands, cols)):
            if f'zb_{key}' not in p:
                continue
            g, _ = S.guard(p[f'zb_{key}'])
            ax0.plot(S.tau(case, p['t']), np.abs(g), color=c,
                     ls=styles[ia % len(styles)], lw=1.1,
                     alpha=0.22 if den_below[ib] else 1.0)
    ax0.axhspan(0.64, 1.5625, color='0.85', alpha=0.6, zorder=0)
    ax0.axhline(1.0, color='k', lw=1.0, ls='--')
    ax0.set_yscale('log')
    S.mark_decorrelation(ax0, case)
    ax0.set_xlabel(S.tau_label(case))
    # SANAA 2026-08-07: the symbol only.  "(band ENSTROPHY ratio, quadratic
    # in amplitude)" comes off the axis -- it is prose on a canvas that
    # carries none, and the fact it states now lives in the caption and in
    # the corridor legend entry, which prints both the amplitude window and
    # its square.
    ax0.set_ylabel(r'$z_b = Z(b)\,/\,Z_{\mathrm{fDNS}}$')
    ax0.set_title(r'$z_b(t)$',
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
    # section 12 asks that the floor be ON THE FIGURE, not only in a record
    if np.isfinite(den_floor):
        handles += [plt.Line2D(
            [], [], color='0.35', lw=1.1, alpha=0.22,
            label='faint: reference band enstrophy below the\n'
                  r'stated floor $%s$ (ratio not quotable)'
                  % S.num(den_floor))]
    else:
        handles += [plt.Line2D([], [], color='none', lw=0,
                               label='no denominator floor applied\n'
                                     '(see the recorded caption)')]
    # SANAA 2026-08-07: "she likes it, but the label covers the plot."  The
    # key is OUT OF THE AXES entirely and sits under the panel -- `loc` was
    # the wrong tool (every in-axes position collides with some curve on
    # some member).  Anchored in ax0's own coordinates so it travels with
    # the panel rather than with the figure.
    ax0.legend(handles=handles, fontsize=7.6, ncol=2, loc='upper center',
               bbox_to_anchor=(0.5, -0.13), framealpha=0.95,
               borderaxespad=0.0)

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
            # WHAT bandfrac IS, corrected 2026-08-07. This comment used to
            # call it "the L005 guard", which credited it with guarding the
            # ratio. It does not: bandfrac = (band power of the MODEL
            # field) / (total power of the MODEL field), so it bounds the
            # NUMERATOR only -- it says whether the model put anything in
            # this band, and a numerator of zero over a denominator of zero
            # still reads as an excursion. The DENOMINATOR guard is
            # separate and is the section-12 floor computed above
            # (_band_denominator). Both are shown: w_b in the cell, the
            # denominator floor as the faint/flagged marking.
            if f'bandfrac_{key}' in p:
                bg, _ = S.guard(p[f'bandfrac_{key}'])
                bv = bg.compressed()
                if bv.size:
                    W[i, j] = float(np.median(bv))
    # CONVENTIONS section 12, applied through the shared helper. The worst
    # excursion is passed BACK THROUGH safe_ratio against its own
    # denominator: progress.csv stores only the ratio, so the numerator is
    # reconstructed as zb * den and the call returns zb UNCHANGED wherever
    # the denominator clears the stated floor and MASKED where it does not.
    # It is not a recomputation of zb -- the mask is the entire point, and
    # the info block carries the denominator magnitude section 12 asks be
    # reported next to the ratio.
    MET = S.require_metrics('B11 band budget')
    zb_worst = np.where(np.isfinite(M), 10.0 ** M, np.nan)
    den_info = {}
    if den_band is not None and np.isfinite(den_floor):
        den2 = np.repeat(np.asarray(den_band, float)[:, None],
                         len(arms), axis=1)
        zb_guarded, den_info = MET.safe_ratio(
            zb_worst * den2, den2, floor=den_floor,
            floor_label=(f'reference band enstrophy >= {den_floor:.3e} '
                         f'(1% of the r.m.s. band denominator of this run)'))
        masked_cell = np.ma.getmaskarray(zb_guarded) & np.isfinite(zb_worst)
    else:
        masked_cell = np.zeros_like(zb_worst, dtype=bool)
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
            txt = S.num(10 ** M[i, j])
            if np.isfinite(W[i, j]):
                txt += '\n' + r'$w_b$=$' + S.num(W[i, j]) + '$'
            if masked_cell[i, j]:
                txt += '\nbelow floor'
            axm.text(j, i, txt, ha='center', va='center', fontsize=7.4,
                     color='w' if abs(M[i, j]) > 0.62 * vm else 'k')
    axm.set_title(r'$\max_t\,(z_b - 1)$,  $w_b$',
                  fontsize=9.6)
    S.colorbar_same_size(fig, axm, imm, r'$\log_{10} z_b$  (signed)')

    # ---------------------------------------------------------------- panel 3
    axv = fig.add_subplot(gs[1, 1]); axv.axis('off')
    rows = []
    for a in arms:
        p = case.arms[a].prog
        nonfin = sum(int((~np.isfinite(v)).sum()) for k, v in p.items()
                     if isinstance(v, np.ndarray) and v.dtype.kind == 'f')
        # the verdict is taken over the QUOTABLE bands only: a band whose
        # denominator is under the section-12 floor cannot decide a
        # stability verdict (2026-08-07).
        col = np.where(masked_cell[:, arms.index(a)], np.nan,
                       M[:, arms.index(a)])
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
    axv.set_title('', fontsize=9.6)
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
           f"Run convention: Nyquist k_phys "
           f"{S.fmt(S.kphys(bc.get('k_nyq'), case.L_dom) if bc.get('k_nyq') else None, '.2f')}"
           f", dealias cut k_phys "
           f"{S.fmt(S.kphys(bc.get('k_dealias'), case.L_dom) if bc.get('k_dealias') else None, '.2f')}"
           f" (ring {S.fmt(bc.get('k_dealias'), '.2f')}). "
           'REDESIGNED 2026-08-06 (Sanaa: '
           '"the plot is very unclear"): the five near-identical time '
           'panels became one axis carrying every band against a shaded '
           'acceptance corridor, plus a band-by-model matrix of the worst '
           'excursion over the run and the verdict table. '
           'BAND EDGES RE-DERIVED 2026-08-07, and this supersedes the two '
           'band claims made on 2026-08-06, which were themselves wrong '
           '(L014). The edges of the two top bands are NOT the literals in '
           'their column names: the metric band specification defines them '
           'as (100, DEALIAS] and (DEALIAS, corner], and DEALIAS is resolved '
           "at run time from the solver's own radial mask -- this run's cut "
           'is the one quoted above. Reading the literal off the column name '
           'put the upper edge of one band well above the real cut and '
           'inverted the interval of the band above it, so that band was '
           'silently dropped as empty when it was not. The band labels on '
           'this figure are the RESOLVED edges and every resolved band is '
           'drawn; the per-band numbers are those of the run in front of '
           'you, and the measured values quoted in this caption before '
           '2026-08-07 -- which came from one particular run -- are removed '
           'rather than restated. '
           'UNITS (2026-08-06, stands): zb is a band '
           'ENSTROPHY ratio, quadratic in amplitude, and was drawn against '
           'an AMPLITUDE corridor of [0.8, 1.25]. The corridor is now stated '
           'in both. The '
           'matrix is additionally SIGNED -- 10**max|log10 zb| printed a '
           'deficit and an excess of the same size identically -- and each '
           'cell carries the band share w_b. '
           'DENOMINATOR GUARD (CONVENTIONS section 12, added 2026-08-07): zb '
           'was previously drawn with NO guard on its denominator, so a band '
           'holding essentially no reference enstrophy could post a headline '
           'excursion; w_b does not close that, because w_b is the share of '
           "the MODEL's own power in the band and therefore bounds the "
           'NUMERATOR only. '
           + (f'The stated floor is {den_floor:.3e}, one percent of the '
              f"r.m.s. band denominator of this run's own time-mean "
              f'reference enstrophy shells; '
              f"{den_info.get('n_below_floor', 0)} of "
              f"{den_info.get('n_total', 0)} band/model entries fall under "
              f'it and are drawn faint and flagged, and they do not decide '
              f'the verdict column. The denominator magnitudes themselves '
              f"span up to {den_info.get('den_absmax', np.nan):.3e} "
              f"(r.m.s. {den_info.get('den_rms', np.nan):.3e}). "
              if np.isfinite(den_floor) else
              f'NO FLOOR COULD BE APPLIED on this run: {den_why}. The zb '
              f'traces are therefore ungated and any band whose reference '
              f'content is near zero must be read as unquotable. ') +
           'The denominator magnitude used for the gate is the time-mean '
           'reference enstrophy summed over the same band, because '
           'progress.csv stores the ratio and the numerator share but not '
           'the denominator; it is an order-of-magnitude gate on whether a '
           'band has a denominator at all, never a value and never a '
           'rescaling of zb. '
           'BAND-METRIC CONVENTION, stated because it differs from the '
           'shell spectra on B7 and from any post-hoc Parseval band table: '
           'metrics.metric_row band-passes the valid-zeroed field and then '
           'RE-RESTRICTS the norms to valid pixels, so zb = '
           '||m P_b(m f_model)||^2 / ||m P_b(m f_fDNS)||^2, not a sum of '
           'shell energies -- which is also why the shell-sum denominator '
           'above is a magnitude gate and not the same number. '
           'No model required backscatter clipping in this run; [PC21] '
           'reports the clipping study as a mandatory stability control, '
           'so the verdict column stays even when empty.')
    # per-step stability/band traces and verdicts, not averages
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)


def fig_B11b(case, outdir):
    """B11, second PNG -- the `z_b` content ALONE, ONE SUBPLOT PER BAND.

    Sanaa 2026-08-07.  B11's first panel stacks every band on one axes,
    which answers "which band is worst" but not "what does this band do".
    This figure answers the second: one panel per band, every arm inside
    it, the band's OWN resolved edges in the title.

    Edges are in `k_phys` (CONVENTIONS section 1: a band edge is a
    spectral quantity meeting a physical constant, so it is never quoted
    as a ring index) and come from `_band_table`, the same resolver B11
    uses -- the literals in the column names are NOT the edges.
    Denominator guard, corridor and units are B11's, unchanged.
    """
    name = 'B11_band_enstrophy_ratio_by_band'
    arms = [a for a in _arms(case, include_truth=False)
            if case.arms[a].prog]
    bands = [b for b in _band_table(case)
             if any(f'zb_{b[0]}' in case.arms[a].prog for a in arms)]
    # AN ARM WITH NO zb COLUMN GETS NO LEGEND ENTRY.  A swatch against a
    # canvas the arm appears nowhere on is the E2 defect (found once by
    # rendering and reading, not by grepping) -- LES-CNN's tracking series
    # comes from a re-paired recorder that carries no band columns.
    arms = [a for a in arms
            if any(f'zb_{b[0]}' in case.arms[a].prog for b in bands)]
    if not arms or not bands:
        return None
    den_band, den_floor, _why = _band_denominator(case, bands)
    den_below = (np.zeros(len(bands), bool) if den_band is None
                 or not np.isfinite(den_floor)
                 else ~(np.abs(den_band) >= den_floor))
    ncol = min(len(bands), 3)
    nrow = int(np.ceil(len(bands) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(5.3 * ncol, 3.9 * nrow),
                            squeeze=False, sharex=True)
    flat = axs.ravel()
    lines = []
    for ib, ((key, _tex, lo, hi), ax) in enumerate(zip(bands, flat)):
        ax.axhspan(0.64, 1.5625, color='0.85', alpha=0.6, zorder=0)
        ax.axhline(1.0, color='k', lw=1.0, ls='--')
        for a in arms:
            p = case.arms[a].prog
            if f'zb_{key}' not in p:
                continue
            g, _ = S.guard(p[f'zb_{key}'])
            ax.plot(S.tau(case, p['t']), np.abs(g), **S.style_for(a))
        ax.set_yscale('log')
        ax.set_ylabel(r'$z_b = Z(b)\,/\,Z_{\mathrm{fDNS}}$')
        # her title, with the band's own limits substituted
        ax.set_title(r'$z_b(t)$,   $b=\{k_{\mathrm{phys}} \in '
                     r'[%.2f,\, %.2f]\}$' % (lo, hi)
                     + ('' if not den_below[ib] else '\n'
                        r'$Z_{\mathrm{fDNS}}(b) < %.2e$' % den_floor),
                     fontsize=9.6)
        ax.grid(alpha=0.25, lw=0.5, which='both')
        if den_below[ib]:
            # CONVENTIONS 12: a band whose denominator is under the stated
            # floor is FLAGGED on the canvas, never quietly ranked.
            for ln in ax.get_lines()[2:]:
                ln.set_alpha(0.25)
        lines.append('%s: k_phys [%.3f, %.3f]%s' %
                     (key, lo, hi, ' (denominator below floor)'
                      if den_below[ib] else ''))
    for ax in flat[len(bands):]:
        ax.remove()
    for ax in flat[max(0, len(bands) - ncol):len(bands)]:
        ax.set_xlabel(S.tau_label(case))
    h = S.legend_handles(arms) + [
        plt.Line2D([], [], color='0.85', lw=7,
                   label=r'amplitude within $[0.8,\,1.25]$'
                         '\n' r'($z_b \in [0.64,\,1.56]$)')]
    fig.legend(handles=h, loc='lower center', ncol=min(len(h), 5),
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(r'$z_b(t)$, one panel per band', y=0.985)
    fig.tight_layout(rect=(0, 0.09, 1, 0.945))
    cap = (S.population('the band metric restricts its norms to the valid '
                        'pixels after band-passing the valid-zeroed field, '
                        'so numerator and denominator share one population')
           + '. SECOND B11 PNG (Sanaa 2026-08-07): the z_b content only, '
             'one panel per band instead of all bands on one axes. Same '
             'columns, same corridor and the same CONVENTIONS section 12 '
             'denominator floor as B11 -- nothing is recomputed here '
             '(L009). zb is a band ENSTROPHY ratio, quadratic in '
             'amplitude, which is why the corridor is stated in both. '
             'Resolved band edges: ' + '; '.join(lines) + '.')
    return S.save(fig, outdir, name, case, cap, _prov(case))


ALL = [fig_B1, fig_B2, fig_B3, fig_B4, fig_B5, fig_B5m, fig_B6, fig_B7,
       fig_B8, fig_B9, fig_B10, fig_B11, fig_B11b]


# --------------------------------------------------------------------------
# SECOND PROFILE LAYOUT -- all stations on one axes (Sanaa, standing rule)
# --------------------------------------------------------------------------
STATION_CMAP = 'viridis'


def _profile_all_stations(case, outdir, name, title, quantity, tex,
                          stations, extra_caption='', ylim=None):
    """One panel per ARM; inside each panel, every station on one axes.

    The companion to `_profile_row`.  Same `quantity(arm, x/D)` callable,
    so the two layouts are the same numbers by construction.
    """
    arms = _arms(case)
    ncol = min(len(arms), 4)
    nrow = int(np.ceil(len(arms) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.9 * ncol, 4.2 * nrow),
                            sharex=True, sharey=True, squeeze=False)
    flat = axs.ravel()
    cmap = plt.get_cmap(STATION_CMAP)
    cols = [cmap(v) for v in np.linspace(0.08, 0.86, len(stations))]
    shaded = False
    for ax, a in zip(flat, arms):
        for sD, c in zip(stations, cols):
            y = np.asarray(quantity(a, sD), dtype=float)
            ax.plot(case.y_over_D_for(a), y, color=c, lw=1.3,
                    label=f'$x/D_{{\\chi}} = {sD:g}$')
        if _shade_invalid(ax, case, case.ix_at(stations[0])):
            shaded = True
        ax.set_title(S.model_panel_label(a), fontsize=9.6)
        ax.set_xlim(*_ywin(case, ylim))
        ax.grid(alpha=0.25, lw=0.5)
    for ax in flat[len(arms):]:
        ax.axis('off')
    for ax in flat[max(0, len(arms) - ncol):len(arms)]:
        ax.set_xlabel(S.SYMBOLS['yD'][0])
    for r in range(nrow):
        flat[r * ncol].set_ylabel(tex)
    h = [plt.Line2D([], [], color=c, lw=1.3,
                     label=f'$x/D_{{\\chi}} = {sD:g}$')
         for sD, c in zip(stations, cols)]
    if shaded:
        h.append(S.shade_handle(S.SHADE_INVALID, r'$\notin m_{\rm rig}$'))
    fig.legend(handles=h, loc='lower center', ncol=min(len(h), 8),
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(title, y=0.98)
    fig.tight_layout(rect=(0, 0.10, 1, 0.945))
    cap = (S.population(_valid_pop_text(case)) + '. ' + S.ND_STATEMENT + ' '
           + _avg_note(case) + '. SECOND LAYOUT: the same numbers as the '
           'per-station figure of the same quantity, drawn with every '
           'station on one axes so the streamwise development of each arm '
           'is readable; colour encodes the STATION here and the ARM there. '
           'The shaded band, where present, is the part of the station '
           'column outside the rig valid population and is named in the '
           'legend. ' + extra_caption)
    return S.save(fig, outdir, name, case, cap, _prov(case))


def fig_B2s(case, outdir):
    """B2, second layout -- RESTRUCTURED 2026-08-07 (Sanaa).

    It used to be ONE PANEL PER MODEL with the three stations inside.  She
    asked for one plot per `x/D` instead, "matching the layout used in the
    field-plot sets", so it is now one panel per STATION with every arm
    drawn inside it -- the same layout `fr_sets.profiles_by_station` uses
    in sets 01-05.

    It shares its quantity function and its drawing code with
    `fig_B2` (L009 -- one implementation), and differs from it in exactly
    two ways, both deliberate: ONE row (the quantity as plotted, without
    the free-stream-removed twin) and NO wake-core annotation box.  So the
    two B2 files are the clean comparison and the annotated one, not two
    renderings of the same picture.  The m_rig band is off both (see
    `fig_B2`).
    """
    def _tot(a, sD):
        return S.nd_u(case, case.mean_field(a, 'u')[:, case.ix_at_for(a, sD)])

    return _profile_row(
        case, outdir, 'B2_mean_streamwise_velocity_all_stations',
        'B2  mean streamwise velocity, one panel per station',
        _tot, r'$\langle \bar u \rangle \, / \, U$', _stations(case),
        shade_invalid=False,
        extra_caption='SECOND LAYOUT, restructured 2026-08-07: one panel '
                      'per x/D with every arm inside it, replacing the '
                      'one-panel-per-model layout. Same numbers and same '
                      'code path as the per-station figure of B2; this one '
                      'carries a single row and no wake-core annotation.')


def fig_B3s(case, outdir):
    return _profile_all_stations(
        case, outdir, 'B3_rms_velocity_all_stations',
        'B3  streamwise velocity fluctuation, all stations on one axes',
        lambda a, sD: (case.rms_field(a, 'u')[:, case.ix_at_for(a, sD)]
                       / S.U_ref(case)),
        r"$[\langle \bar u^{\prime 2}\rangle]^{1/2} \, / \, U$",
        _stations(case), extra_caption=TWO_D_RMS_NOTE)


def fig_B4s(case, outdir):
    U2 = S.U_ref(case) ** 2
    return _profile_all_stations(
        case, outdir, 'B4_reynolds_stress_all_stations',
        'B4  resolved Reynolds stress, all stations on one axes',
        lambda a, sD: case.var_field(a, 'u')[:, case.ix_at_for(a, sD)] / U2,
        r"$\langle \bar u^{\prime 2} \rangle \, / \, U^2$",
        _stations(case), extra_caption=TWO_D_RMS_NOTE)
