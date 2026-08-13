"""The figures of the final rollout deliverable.

Every canvas here is math-only and every file is a .png.  The numbers each
figure carries are returned to the driver, which writes them into
docs/FINAL_ROLLOUT_PROVENANCE.md -- outside the delivery folder.

Populations (CONVENTIONS 2, as amended 2026-08-07):
  * arm STATE vs truth STATE -- column r.m.s., profiles, spectra, field
    panels, the eps/amp/rho spectra of the solutions -- on `m_rig`.
  * MODEL vs TRUTH -- the injected closure against the true one, i.e. the
    transfer figures -- on `m_train`.
Which one applies is chosen per figure below and recorded, never implied.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import fr_core as C

QUANT = (
    ('u_mean_total', C.U_MEAN_TOT),
    ('u_mean_rot', C.U_MEAN_ROT),
    ('u_rms', C.U_RMS),
    ('uu', C.UU),
    ('vv', C.VV),
    ('uv', C.UV),
)


def _lab(token, xd):
    return '%s   $x/%s = %s$' % (C.DISP(token), C._DCHI, C.NUM(xd))


# ------------------------------------------------------------------ fields
def fields(case, out, horizon, vlim, name):
    """fDNS beside the arm at ONE physical time, both on the same scale.

    The PANEL blanks the coarse Brinkman obstacle only (fr_core.display);
    the METRIC below is unchanged and still runs on the raw field over
    `m_rig` -- CONVENTIONS 2, display and population are separate things.
    """
    t = case.field_t(horizon)
    tru = case.field(horizon, 'truth')
    arm = case.field(horizon, 'arm')
    fig, ax = plt.subplots(1, 2, figsize=(11.0, 5.4))
    s_t, _ = C.field_panel(ax[0], fig, tru, C.TRUTH, t, vlim)
    s_a, _ = C.field_panel(ax[1], fig, arm, case.token, t, vlim)
    # Sanaa 2026-08-12 (round 4): every delivered field figure carries the
    # member's Re(t) title -- one template, values injected (fr_core).
    fig.suptitle(C.re_title(), fontsize=10.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    p = C.save(fig, os.path.join(out, name))
    r = float(np.sqrt(np.mean(arm[case.valid] ** 2))
              / np.sqrt(np.mean(tru[case.valid] ** 2)))
    return dict(png=os.path.basename(p), t=t, T=C.tshed(t), vlim=vlim,
                title=C.re_title(),
                sat_fDNS=s_t, sat_arm=s_a, rms_ratio=r,
                blanked='chi_obs > 0.5 only (display); metric population '
                        'unchanged',
                population='m_rig (%d px)' % int(C.M_RIG.sum()))


def fields_row(cases, out, horizon, vlim, name):
    """fDNS beside SEVERAL arms at one time -- the combined field figure.

    All arms must sit at the same physical time against the same truth
    frame; that is asserted against the stored frames, not assumed,
    because one shared fDNS panel would otherwise be wrong.
    """
    # the drawn fDNS panel is the NAMED reference arm's truth frame, not
    # `cases[0]`'s -- same rule as the curves, so the panel and the profile
    # can never come from different rigs
    ref = C.truth_case(cases)
    t = ref.field_t(horizon)
    tru = ref.field(horizon, 'truth')
    keep, times = [], {}
    for c in cases:
        # NOT a byte-identical time.  The mseas reference arms stored the
        # frame nearest 3 T_s at 53.84 and the ORCD lockstep arm at
        # 54.007 -- 0.056 T_s apart.  Both satisfy the INTEGER claim the
        # canvas makes, so both are drawn and each panel's exact time goes
        # into the provenance document.  A hard equality here silently
        # dropped LES-CNN out of the combined field row.
        if abs(C.tshed(c.field_t(horizon)) - C.tshed(t)) > C.HORIZON_TOL_TS:
            continue
        keep.append(c)
        times[c.token] = c.field_t(horizon)
    n = len(keep) + 1
    fig, ax = plt.subplots(1, n, figsize=(4.9 * n, 5.4))
    sat = {C.TRUTH: C.field_panel(ax[0], fig, tru, C.TRUTH, t, vlim)[0]}
    rms = {}
    for j, c in enumerate(keep, start=1):
        w = c.field(horizon, 'arm')
        ct = c.field(horizon, 'truth')
        sat[c.token] = C.field_panel(ax[j], fig, w, c.token,
                                     c.field_t(horizon), vlim)[0]
        # each arm's ratio is against ITS OWN paired truth frame, never
        # against the one panel drawn on the left
        rms[c.token] = float(np.sqrt(np.mean(w[c.valid] ** 2))
                             / np.sqrt(np.mean(ct[c.valid] ** 2)))
    # Sanaa 2026-08-12 (round 4): every delivered field figure carries the
    # member's Re(t) title -- one template, values injected (fr_core).
    fig.suptitle(C.re_title(), fontsize=11.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    p = C.save(fig, os.path.join(out, name))
    return dict(png=os.path.basename(p), t_truth_panel=t, T=C.tshed(t),
                title=C.re_title(),
                vlim=vlim, arms=[c.token for c in keep],
                panel_times={k: [v, C.tshed(v)] for k, v in times.items()},
                sat=sat, rms_ratio_vs_own_truth=rms,
                blanked='chi_obs > 0.5 only (display)',
                population='m_rig (%d px)' % int(C.M_RIG.sum()))


# ---------------------------------------------------------------- profiles
# SANAA 2026-08-12: the m_rig population COMES OFF the mean-profile plots
# entirely -- the curve is the FULL-frame one and the body/sponge exclusion
# shading (the drawn face of ~m_rig) goes with it.  The delivered filenames
# are unchanged and now carry the full-frame curve; the *_pop_fullframe
# duplicates are no longer produced (they would be byte-identical).  The
# RECORDED core statistics are untouched: they are computed on m_rig
# exactly as before (the explicit pop='m_rig' calls below), so no number
# moves -- only the picture.
def _pop_suffix(pop):
    return ''


def profiles(cases, out, prefix='', pop='full'):
    """One PNG per quantity, ALL THREE stations on it, (y-y_c)/D on x.

    Sanaa's layout, corrected twice: the quantity is on y and the
    cross-stream coordinate on x, and the stations share one axes rather
    than being split into one figure per station.

    Single-arm sets encode the station with a SEQUENTIAL ramp (the
    stations are ordered by x/D, so magnitude, not identity) and the leg
    with the line style.  The combined set encodes the ARM with the
    validated categorical hues and the station with the line style, so
    colour always follows the entity being compared on that canvas.
    """
    stations = C.G['stations']
    SLS = ('-', '--', ':')
    rows = []
    core = np.abs(C.YD) < 0.5
    for q, lab in QUANT:
        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        labelled = set()
        ref = C.truth_case(cases)
        for si, xd in enumerate(stations):
            # ONE fDNS curve, from the NAMED reference arm (Sanaa
            # 2026-08-10).  The arms do not share a frame set, so each
            # bundle carries its own accumulation of the stored fDNS; the
            # previous rule drew every distinct one and put two black
            # curves under one token.  The undrawn window is measured
            # against this one in `C.truth_provenance`, not discarded.
            lb = None
            if (C.TRUTH, xd) not in labelled:
                labelled.add((C.TRUTH, xd))
                lb = _lab(C.TRUTH, xd)
            y, vt = ref.profile('truth', xd, q, pop=pop)
            ax.plot(y, vt, color=C.COL[C.TRUTH], lw=C.LW[C.TRUTH],
                    ls=SLS[si], label=lb)
            for c in cases:
                y, va = c.profile('arm', xd, q, pop=pop)
                # the recorded core statistic is ALWAYS the m_rig one --
                # the drawn full-frame curve is a picture, never a number
                _, vt = c.profile('truth', xd, q)
                _, va_m = c.profile('arm', xd, q)
                ax.plot(y, va, color=C.COL[c.token], lw=1.5, ls=SLS[si],
                        label=_lab(c.token, xd))
                rows.append(dict(quantity=q, xD=xd, token=c.token, n=c.n,
                                 arm_core=float(np.nanmean(va_m[core])),
                                 truth_core=float(np.nanmean(vt[core]))))
        C.shade_wake(ax)
        # Sanaa 2026-08-12: no m_rig band -- the body/sponge exclusion
        # shading is gone with the m_rig population (see the module note).
        ax.set_xlabel(C.YD_LAB)
        ax.set_ylabel(lab)
        ax.set_xlim(*C.PROFILE_XLIM)
        ax.legend(fontsize=8.2, loc='center left', bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        C.save(fig, os.path.join(out, '%sprofile_%s%s.png'
                                 % (prefix, q, _pop_suffix(pop))))
    return rows


def profiles_by_station(cases, out, prefix='', pop='full'):
    """The COMPLEMENTARY layout Sanaa asked for on 2026-08-07: one subplot
    PER STATION, with every compared arm drawn together inside it.

    Both layouts ship.  `profiles` puts all stations on one axes, which
    reads the streamwise development of one arm; this one puts one station
    per axes, which reads the arms against each other at a fixed cut.  The
    two are the same numbers -- `Case.profile` is called identically -- so
    a disagreement between them would be a defect, not a finding.

    Colour here always encodes the ARM, because that is the comparison the
    panel makes; the station is the panel, so it needs no encoding beyond
    its own title.
    """
    stations = C.G['stations']
    rows = []
    core = np.abs(C.YD) < 0.5
    for q, lab in QUANT:
        fig, ax = plt.subplots(1, len(stations), figsize=(4.6 * len(stations),
                                                          4.6), sharey=True)
        ax = np.atleast_1d(ax)
        for si, xd in enumerate(stations):
            b = ax[si]
            # ONE fDNS curve, from the NAMED reference arm -- see `profiles`
            y, vt = C.truth_case(cases).profile('truth', xd, q, pop=pop)
            b.plot(y, vt, color=C.COL[C.TRUTH], lw=C.LW[C.TRUTH],
                   ls='-', label=C.DISP(C.TRUTH))
            for c in cases:
                y, va = c.profile('arm', xd, q, pop=pop)
                _, vt = c.profile('truth', xd, q)
                _, va_m = c.profile('arm', xd, q)
                b.plot(y, va, color=C.COL[c.token], lw=1.6, ls=C.LS[c.token],
                       label=C.DISP(c.token))
                rows.append(dict(quantity=q, xD=xd, token=c.token, n=c.n,
                                 arm_core=float(np.nanmean(va_m[core])),
                                 truth_core=float(np.nanmean(vt[core]))))
            C.shade_wake(b, label=(si == 0))
            # Sanaa 2026-08-12: no m_rig band on mean profiles (module note)
            b.set_title('$x/%s = %s$' % (C._DCHI, C.NUM(xd)),
                        fontsize=11.5)
            b.set_xlabel(C.YD_LAB)
            b.set_xlim(*C.PROFILE_XLIM)
            if si == 0:
                b.set_ylabel(lab)
                b.legend(fontsize=8.6, loc='best')
        fig.tight_layout()
        C.save(fig, os.path.join(
            out, '%sprofile_%s_by_station%s.png'
            % (prefix, q, _pop_suffix(pop))))
    return rows


# ----------------------------------------------------------------- spectra
def spectra(cases, out, name='spectra_EZ.png'):
    """Positive-definite densities: LOG-LOG, on the MODE INDEX k."""
    k = np.arange(len(cases[0].k))
    m = k > 0
    fig, ax = plt.subplots(1, 2, figsize=(11.8, 4.9))
    res = {}
    for j, (what, lab) in enumerate((('E', r'$E(k)$'), ('Z', r'$Z(k)$'))):
        b = ax[j]
        # ONE fDNS curve, from the NAMED reference arm -- see `profiles`
        b.loglog(k[m], C.truth_case(cases).spectrum('truth', what)[m],
                 color=C.COL[C.TRUTH], lw=C.LW[C.TRUTH],
                 label=C.DISP(C.TRUTH))
        for c in cases:
            b.loglog(k[m], c.spectrum('arm', what)[m], color=C.COL[c.token],
                     lw=1.5, ls=C.LS[c.token], label=C.DISP(c.token))
        b.set_xlabel(r'$k$')
        b.set_ylabel(lab)
        b.grid(alpha=0.22, which='both')
    # Sanaa 2026-08-12 (round 4): NO in-axes legend on delivered mean
    # plots (it hides curves).  ONE horizontal legend under the axes.
    toks = [C.TRUTH] + [c.token for c in cases]
    fig.legend(handles=C.legend_handles(toks), loc='lower center',
               ncol=len(toks), fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    p = C.save(fig, os.path.join(out, name))
    # BANDED, never one aggregate.  Each arm against ITS OWN truth average.
    for c in cases:
        zt, za = c.spectrum('truth', 'Z'), c.spectrum('arm', 'Z')
        d = {'Z_total_ratio': float(np.nansum(za[m]) / np.nansum(zt[m])),
             'n_stats': c.n}
        for lo, hi in C.Z_BANDS:
            bb = (k >= lo) & (k < hi)
            d['Z_ratio_k_%d_%d' % (lo, hi)] = float(np.nansum(za[bb])
                                                    / np.nansum(zt[bb]))
        res[c.token] = d
    return dict(png=os.path.basename(p), ratios=res,
                band_note='bands are MODE INDEX k; k_phys = 2*pi*k/L = k/4',
                population='m_rig (%d px), valid-zeroed BEFORE the transform'
                           % int(C.M_RIG.sum()))


# -------------------------------------------------------------- column rms
def col_rms(cases, out, name='colrms_omega.png'):
    """Three stacked panels, ONE y-scale each (never a twin axis).

    The absolute panel IS the denominator CONVENTIONS 12 requires beside
    the ratio, so the ratio panel needs no secondary axis; a second
    y-scale on one axes is the single most misread chart form and is not
    used here.  The ratio is masked below a stated floor -- upstream, both
    quantities are ~3e-4 against a wake ~1.3 and a ratio there is two
    negligible numbers divided.
    """
    # the floor and the drawn truth are now the SAME record, the named
    # reference arm's -- `cases[0]` was ordering-dependent and could differ
    # from the curve actually drawn
    t = C.truth_case(cases).col_rms_omega('truth')
    floor = C.RATIO_FLOOR_FRAC * np.nanmax(t)
    fig, ax = plt.subplots(3, 1, figsize=(8.6, 10.0), sharex=True)

    # ONE fDNS curve, from the NAMED reference arm -- see `profiles`
    ax[0].plot(C.XD, t, color=C.COL[C.TRUTH], lw=C.LW[C.TRUTH],
               label=C.DISP(C.TRUTH))
    lo = np.nanmin(t)
    for c in cases:
        a = c.col_rms_omega('arm')
        lo = min(lo, np.nanmin(a))
        ax[0].plot(C.XD, a, color=C.COL[c.token], lw=1.5, ls=C.LS[c.token],
                   label=C.DISP(c.token))
    ax[0].axhline(floor, color='#999999', lw=0.9, ls=':')
    ax[0].set_yscale('log')
    ax[0].set_ylim(0.5 * lo, 30.0 * np.nanmax(t))
    ax[0].set_ylabel(C.COLRMS)

    ax[1].axhline(0, color='#888888', lw=0.8)
    for c in cases:
        ax[1].plot(C.XD, c.col_rms_omega('arm') - c.col_rms_omega('truth'),
                   color=C.COL[c.token], lw=1.5, ls=C.LS[c.token],
                   label=C.DISP(c.token))
    ax[1].set_ylabel(C.COLRMS_DIFF, fontsize=10.5)

    ok = t >= floor
    ax[2].axhline(1, color='#888888', lw=0.8)
    res = {}
    for c in cases:
        a = c.col_rms_omega('arm')
        to = c.col_rms_omega('truth')
        rr = np.where(to >= floor, a / np.where(to > 0, to, np.nan), np.nan)
        ax[2].plot(C.XD, rr, color=C.COL[c.token], lw=1.5, ls=C.LS[c.token],
                   label=C.DISP(c.token))
        d0 = np.abs(a - to)
        wake = (C.XD >= 1.0) & (C.XD <= 10.0)
        near = wake & (to >= floor)
        res[c.token] = dict(
            peak_ratio=float(np.nanmax(rr[near])) if near.any() else np.nan,
            peak_ratio_xD=(float(C.XD[near][np.nanargmax(rr[near])])
                           if near.any() else np.nan),
            wake_max_abs_excess=float(np.nanmax(d0[wake])),
            wake_max_abs_excess_xD=float(C.XD[wake][np.nanargmax(d0[wake])]),
            arm_peak_col_rms=float(np.nanmax(a)))
    ax[2].set_ylabel(C.COLRMS_RATIO, fontsize=10.5)
    ax[2].set_xlabel(C.XD_LAB)
    for b in ax:
        b.set_xlim(C.XD.min(), C.XD.max())
    # Sanaa 2026-08-12 (round 4): the three per-panel in-axes legends sat
    # on the curves; ONE horizontal legend under the axes instead.  The
    # top panel's entry set (fDNS + arms) covers the lower panels' subset.
    toks = [C.TRUTH] + [c.token for c in cases]
    fig.legend(handles=C.legend_handles(toks), loc='lower center',
               ncol=len(toks), fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    p = C.save(fig, os.path.join(out, name))
    return dict(png=os.path.basename(p), floor=float(floor),
                truth_peak_col_rms=float(np.nanmax(t)), arms=res,
                n_ok_columns=int(ok.sum()),
                population='m_rig (%d px)' % int(C.M_RIG.sum()))


# ------------------------------------------------------------ error curves
def error_spectra(cases, out, horizon, name):
    """eps(k) with its amplitude ratio a(k) and the recovered coherence.

    CONVENTIONS 6: eps is never shown without a, because eps^2 = 1 + a^2
    - 2 a rho means a low eps can be low amplitude rather than skill.  At
    rho = 0 the minimum of eps is exactly 1 and it is attained by
    predicting nothing, so shells below rho ~ 0.2 are MARKED as
    unrankable rather than ranked.
    """
    fig, ax = plt.subplots(1, 3, figsize=(15.0, 4.6))
    k = np.arange(C.NSH)
    m = k > 0
    res = {}
    for c in cases:
        # each arm is scored against ITS OWN paired truth frame, so
        # different save times cost nothing here; the tolerance only
        # keeps a genuinely different horizon off the same canvas.
        if abs(C.tshed(c.field_t(horizon))
               - C.tshed(cases[0].field_t(horizon))) > C.HORIZON_TOL_TS:
            continue
        e, a, r = C.eps_amp_rho(c.field(horizon, 'arm'),
                                c.field(horizon, 'truth'), C.M_RIG)
        bad = m & np.isfinite(r) & (r < C.RHO_UNRANKABLE)
        ax[0].loglog(k[m], e[m], color=C.COL[c.token], lw=1.6,
                     ls=C.LS[c.token], label=C.DISP(c.token))
        ax[0].plot(k[bad], e[bad], 'o', mfc='none', ms=3.2,
                   mec=C.COL[c.token], lw=0)
        ax[1].loglog(k[m], a[m], color=C.COL[c.token], lw=1.6,
                     ls=C.LS[c.token], label=C.DISP(c.token))
        ax[2].semilogx(k[m], r[m], color=C.COL[c.token], lw=1.6,
                       ls=C.LS[c.token], label=C.DISP(c.token))
        lo = m & (k <= 32)
        res[c.token] = dict(
            eps_k1_32=float(np.nanmean(e[lo])),
            amp_k1_32=float(np.nanmean(a[lo])),
            rho_k1_32=float(np.nanmean(r[lo])),
            n_unrankable_shells=int(bad.sum()),
            first_unrankable_k=(int(k[bad][0]) if bad.any() else None),
            t=float(c.field_t(horizon)), T=float(C.tshed(c.field_t(horizon))))
    # THE AXIS STATES THE EXPRESSION THE CODE COMPUTES (Sanaa 2026-08-07).
    # `m` is the population indicator, the difference is taken arm - fDNS
    # in both the label and eps_amp_rho, and rho is written as the identity
    # because that is how it is obtained -- not measured a second way.
    ax[0].axhline(1.0, color='#888888', lw=0.9)
    ax[0].set_ylabel(C.EPS_LAB, fontsize=10.0)
    ax[1].axhline(1.0, color='#888888', lw=0.9)
    ax[1].set_ylabel(C.AMP_LAB, fontsize=10.0)
    ax[2].axhline(0.0, color='#888888', lw=0.9)
    C.shade_unrankable(ax[2])
    ax[2].set_ylim(-1.05, 1.05)
    ax[2].set_ylabel(C.RHO_LAB, fontsize=10.0)
    for b in ax:
        b.set_xlabel(r'$k$')
        b.grid(alpha=0.22, which='both')
    # Sanaa 2026-08-12 (round 4): in-axes legends off; one horizontal
    # legend under the axes.  The rho(k) < 0.2 shade keeps its entry here
    # (a shaded region must stay namable -- fr_core shaded-region rule).
    from matplotlib.patches import Patch
    hs = (C.legend_handles([c.token for c in cases])
          + [Patch(facecolor=C.UNRANK_COL, edgecolor='none', alpha=0.12,
                   label=C.UNRANK_LAB)])
    fig.legend(handles=hs, loc='lower center', ncol=len(hs), fontsize=9.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    p = C.save(fig, os.path.join(out, name))
    return dict(png=os.path.basename(p), t=cases[0].field_t(horizon),
                T=C.tshed(cases[0].field_t(horizon)), arms=res,
                population='m_rig (%d px)' % int(C.M_RIG.sum()))


# -------------------------------------------------------------- transfers
def transfer(case, out, horizon, name):
    """T_Z(k) of the INJECTED closure against the true one, from the
    stored Pi fields at one frame.

    MODEL vs TRUTH, so the population is `m_train` (CONVENTIONS 2).  A
    signed quantity: LINEAR y, never log and never |.|-ed -- the sign is
    the physics.

    CONVENTIONS 9 gate: a recorder that writes the scheme residual on the
    model side stores a different physical object under the model's name,
    so rms(Pi_model) is compared against rms(Pi_reference) first and the
    figure is WITHHELD (no file written) above a ratio of 100.
    """
    pa = case.pi(horizon, 'arm')
    pt = case.pi(horizon, 'truth')
    if pa is None:
        return None
    if C.M_TRAIN is None:
        # the mask producer's documented absent case (fr_core.configure):
        # this figure's population is m_train and no substitute population
        # is admissible, so the figure is WITHHELD and the gap recorded.
        return dict(png=None, withheld=True,
                    why='m_train unavailable: %s'
                        % C.G.get('m_train_absent', 'producer absent case'))
    m = C.M_TRAIN.astype(float)
    ra = float(np.sqrt(np.mean((pa * m) ** 2)))
    gate = None
    if pt is not None:
        rt = float(np.sqrt(np.mean((pt * m) ** 2)))
        gate = ra / rt if rt > 0 else np.inf
        if not np.isfinite(gate) or gate > 100.0:
            return dict(png=None, withheld=True, pi_rms_ratio=gate)
    # back to DIMENSIONAL omega: Pi is dimensional, so the T_Z
    # co-spectrum must not carry a one-sided non-dimensionalisation.
    # The divisor is the SAME one field() multiplied by, taken from
    # the same accessor, so the round trip is exact on a modulated
    # member too (L002).
    w = case.field(horizon, 'arm') / (C.G['D'] / case.field_U(horizon))
    Fw = np.fft.rfft2(w * m, norm='forward')
    tz_a = C.shellsum((np.conj(Fw) * np.fft.rfft2(pa * m,
                                                  norm='forward')).real)
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.axhline(0, color='#888888', lw=0.9)
    if pt is not None:
        wt = case.field(horizon, 'truth') / (C.G['D'] / case.field_U(horizon))
        Ft = np.fft.rfft2(wt * m, norm='forward')
        tz_t = C.shellsum((np.conj(Ft) * np.fft.rfft2(pt * m,
                                                     norm='forward')).real)
        ax.plot(np.arange(C.NSH), tz_t, color=C.COL[C.TRUTH],
                lw=C.LW[C.TRUTH], label=C.DISP(C.TRUTH))
    ax.plot(np.arange(C.NSH), tz_a, color=C.COL[case.token], lw=1.6,
            ls=C.LS[case.token], label=C.DISP(case.token))
    ax.set_xscale('symlog', linthresh=4.0)
    ax.set_xlabel(r'$k$')
    ax.set_ylabel(C.TZ_LAB, fontsize=10.0)
    ax.legend(fontsize=9)
    fig.tight_layout()
    p = C.save(fig, os.path.join(out, name))
    return dict(png=os.path.basename(p), pi_rms_ratio=gate,
                net=float(tz_a.sum()),
                n_negative_shells=int((tz_a < 0).sum()),
                k_of_min=int(np.argmin(tz_a)), min=float(tz_a.min()),
                t=case.field_t(horizon), T=C.tshed(case.field_t(horizon)),
                population='m_train (%d px)' % int(C.M_TRAIN.sum()))
