"""pp_apriori.py -- protocol section 3.1, the A PRIORI battery.

A1  closure-term mean profiles at wake stations      [KPC24 fig 6; PC21]
A2  SGS dissipation SIGN SPLIT, forward + backscatter [KPC24 fig 6; PC21]
    (the TOTAL row was A1 row 2 with a sign flip and was removed on
    2026-08-06 -- see fig_A2's redundancy ruling)
A3  shear-layer SIGN diagnostic                      [KPC24 -- failure predictor]
A4  a-priori correlation-coefficient TABLE           [PC21 -- only paper to tabulate]
A5  predicted-vs-true 1:1 scatter for Pi             [SM23 convention, adapted]
A6  transfer spectra T_Z(k), T_E(k) + lobe ratios    [our extension]
A7  robustness-to-input-noise                        [KPC24 fig 7]
A8  overfitting check (train/val rho and loss)       [PC21]

Every function takes (case, outdir) and returns the written path.  When the
case carries no a-priori bundle (a true-closure rollout stores scalars, not
Pi fields) the function emits a GAP card naming the artifact that would
supply it -- it never fabricates.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import pp_style as S

KPC24_STATIONS = (1.06, 1.54, 2.02)
STATION_CITE = ('stations x/D = 1.06, 1.54, 2.02 adopted verbatim from '
                '[KPC24] (descended from Parnaudeau et al. 2008) for '
                'citability')


def station_cite(sts):
    """L014: the citation is a CLAIM. It is only true when the stations
    actually plotted are the [KPC24] ones -- a run that records its own
    station list gets its own list printed, not a borrowed citation."""
    sts = [float(x) for x in sts]
    if (len(sts) == len(KPC24_STATIONS)
            and all(abs(a - b) < 1e-6 for a, b in zip(sts, KPC24_STATIONS))):
        return STATION_CITE
    return ('stations x/D = ' + ', '.join(f'{x:g}' for x in sts)
            + ' as recorded by this run (NOT the [KPC24] set '
              '1.06/1.54/2.02 -- those are the citable ones and this run '
              'does not use them)')


def _prov(case):
    # G6: the canvas strip is paper form; the run label and metric version
    # are recorded in the manifest by pp_style.save (full_provenance).
    return S.provenance_line(case)


def _profile(ax, q, yoD, arm, label=None):
    # ORIENTATION (Sanaa, 2026-08-06): quantity on y, cross-stream
    # (y - y_c)/D on x, matching the reference papers these are read
    # beside. Set here for the whole a-priori battery, as pp_posteriori
    # sets it for the a-posteriori one.
    # LINES ONLY (Sanaa, 2026-08-07): arm styles carry marker='none' from
    # `arm_palette`, so no symbol stride is chosen here either.
    st = S.style_for(arm, profile=True)
    ax.plot(yoD, q, label=label if label is not None else S.label_for(arm),
            **st)


def _arms(case, include_truth=True):
    """G3: the a-priori battery shows the PAPER arm set only -- fDNS,
    LES (no model), Smagorinsky, LES-GPNN.  Verification arms (raw / ylp75 /
    twins) certify the rig and never appear in a paper figure."""
    return S.paper_arms(case.arms, include_truth=include_truth)


def _bounds(case):
    """Region bounds for the G4 interval labels, in order of trust:
    what the run RECORDED, then what its own region MAP says, then None --
    which makes region_label print 'bounds not recorded' instead of
    asserting the default geometry as if it were this run's (L014)."""
    b = case.meta.get('region_bounds')
    if b is not None and len(b) == 3:
        return [float(v) for v in b]
    return S.region_bounds_from_map(getattr(case, 'region', None),
                                    case.x_over_D)


def _region_cols(case):
    """A4's three bins, in Sanaa's 2026-08-06 wording (body interval, near
    interval, WAKE) -- with the third name earned from the run's own map
    rather than asserted (see pp_style.region_is_wake_only)."""
    b = _bounds(case)
    wake = S.region_is_wake_only(getattr(case, 'region', None),
                                 case.x_over_D, b)
    return S.region_labels(b, wake_only=wake), wake


def _subtitle(fig, text, y=0.955, fontsize=9.0):
    """RETIRED FROM THE CANVAS by H4 (Sanaa, 2026-08-06): "remove the
    'each panel: ...' line under the title and the descriptions under the
    plot".  The text is recorded with the figure instead of drawn; the
    row/column structure it described is written in the LaTeX caption."""
    S.subtitle(fig, text)


def _stations(case, ap):
    """The wake stations, from the run -- never a constant in this file.

    Order of trust: what the CASE was told (--stations), then what the
    a-priori bundle recorded, then the reference-paper set. H1: nothing
    here is member-specific, so any member renders with its own stations."""
    st = (case.meta or {}).get('station_xD') or ap.get('stations')
    return [float(s) for s in (st or KPC24_STATIONS)]


def _source_note(case):
    """What the two curves on a closure figure ARE, for the caption.

    Two sources can fill the 3.1 contract and they are not interchangeable:

      * an A-PRIORI BUNDLE -- the deployed checkpoint applied to HELD-OUT
        TRUTH states, against the target the training loss itself saw. Both
        sides are the same physical object in the same units, so the units
        caveat below does NOT apply and must not be pasted on;
      * a ROLLOUT arm, whose model side is a per-step SOURCE while its
        reference side is the PRODUCT-convention commutator -- a real units
        mismatch that every affected caption has to carry.

    Getting this the wrong way round would either hide a units defect or
    invent one, so the note is chosen from the source, never assumed."""
    ap = getattr(case, 'apriori', None) or {}
    if ap.get('source') != 'apriori_bundle':
        return S.PI_CONVENTION_NOTE
    return ' '.join(x for x in (
        'WHAT IS COMPARED (a priori). ' + str(ap.get('pairing', '')),
        str(ap.get('kcut_note', '')),
        str(ap.get('units_note', '')),
        'CONVENTIONS section 10 (nothing stored is ever injected during a '
        'rollout) is NOT in play here and this figure is not an exception '
        'to it: no rollout takes place, nothing is injected into anything, '
        'and the stored product appears only as the truth REFERENCE the '
        'measurement is made against -- which is the use that rule '
        'explicitly preserves. Do not "correct" this into a violation.',
    ) if x)


def _require_arm_pi(case, title, item):
    """Withhold any figure whose MODEL curve is a closure field, when the
    run's stored model-side closure has failed the loader's integrity gate
    (pp_rarm._arm_pi_integrity).

    A figure is withheld rather than drawn-with-a-caveat: the model curve
    IS the figure here, and a caption cannot unsee a wrong curve. The
    reference (fDNS-diagnosed) side is unaffected and stays available to
    any figure that shows it alone. The gap is recorded in the manifest and
    in the companion record, so the protocol item stays visible (H7).
    """
    ig = (case.apriori or {}).get('arm_pi_integrity')
    if ig and not ig.get('ok', True):
        # Since the 2026-08-07 re-spec the gate has TWO failure modes and
        # they need different remedies; naming the wrong one sends the
        # reader to the wrong fix (L014).
        if ig.get('provenance_ok') is False:
            remedy = ('a run whose recorder stores the closure it actually '
                      'injected on the model side (the field added to the '
                      'coarse source), rather than the scheme residual p_n '
                      '-- i.e. recorder_version nr_perfect_v4_injrec or '
                      'later. Re-running this arm on the current rig is '
                      'enough; nothing else about this figure changes.')
        else:
            remedy = ('an injected closure that passes its own arm-class '
                      'identity check (%s). The recording provenance is '
                      'fine here -- what failed is the physical check, so '
                      'this is a result about the arm, not a bug in the '
                      'recorder.' % (ig.get('empirical_check') or 'n/a'))
        raise S.GapCard(title, ig['why'], remedy, item)


# --------------------------------------------------------------------------
def fig_A1(case, outdir):
    name = 'A1_apriori_closure_term_profiles'
    _require_arm_pi(case, 'A1  a-priori closure-term mean profiles at '
                    'wake stations', 'protocol 3.1, bullet 1')
    if case.apriori is None:
        fig = S.gap_card(
            'A1  a-priori closure-term mean profiles at wake stations',
            'the time-mean fields of the SGS forcing and of its '
            'enstrophy and energy transfer densities. This run keeps the '
            'forcing only as domain-integrated numbers, 24 point probes '
            'and a shell spectrum, so no station profile can be formed.',
            'the same running-mean reduction already applied to the '
            'velocity moments, applied to those three fields; the figure '
            'then renders unchanged.',
            'protocol 3.1, bullet 1')
        return S.save(fig, outdir, name, case,
                      caption_text=STATION_CITE, provenance=_prov(case))

    ap = case.apriori
    sts, yoD = _stations(case, ap), ap['y_over_D']
    # Sanaa 2026-08-06 (A1): one title, three row subtitles, and the rows
    # written as <omega_bar, Pi> and <psi_bar, Pi>. H3: NO overbar on Pi --
    # the time average is carried by the angle brackets. H2: every row is
    # non-dimensionalised by the member's own U and D.
    rows = [('Pi', S.sym('Pi_star'), r'$\Pi$ mean profile',
             lambda q: S.nd_pi(case, q)),
            ('omPi', r'$\langle \bar\omega,\, \Pi \rangle$',
             'A priori enstrophy transfer',
             lambda q: S.nd_omPi(case, q)),
            ('negpsiPi', r'$-\langle \bar\psi,\, \Pi \rangle$',
             'A priori energy transfer',
             lambda q: S.nd_negpsiPi(case, q))]
    # sharey='row', NOT True (2026-08-07). The three rows are three
    # DIFFERENT quantities -- Pi, the enstrophy transfer density and the
    # energy transfer density -- whose magnitudes differ by about an order.
    # One shared axis let the largest row set the scale and flattened the
    # other two onto the zero line, so two thirds of the figure carried no
    # readable information. Sharing WITHIN a row keeps the stations
    # comparable, which is the comparison the figure is for; across rows
    # there was never a comparison to preserve (the units differ).
    fig, axs = plt.subplots(len(rows), len(sts),
                            figsize=(3.9 * len(sts), 3.4 * len(rows)),
                            sharey='row', squeeze=False)
    for i, (key, tex, rowtitle, nd) in enumerate(rows):
        for j, sD in enumerate(sts):
            ax = axs[i, j]
            for a in _arms(case):
                if a not in ap['profiles'] or ap['profiles'][a].get(key) is None:
                    continue
                _profile(ax, nd(ap['profiles'][a][key][j]), yoD, a)
            ax.axhline(0.0, color='0.7', lw=0.7)
            ax.set_xlim(-3, 3)
            ax.set_title(f'$x/D_{{\\chi}} = {sD:g}$', fontsize=9.5)
            if i == len(rows) - 1:
                ax.set_xlabel(S.SYMBOLS['yD'][0])
            if j == 0:
                ax.set_ylabel(tex)
            ax.grid(alpha=0.25, lw=0.5)
        # the row's own subtitle, as a short mathematical banner -- the
        # three Sanaa named, in order, and nothing else.
        axs[i, 0].text(0.0, 1.16, rowtitle, transform=axs[i, 0].transAxes,
                       ha='left', va='bottom', fontsize=10.0, color='0.15')
    axs[0, 0].legend(loc='upper left')
    fig.suptitle(r'A priori $\Pi$ statistics', y=0.995)
    _subtitle(fig, 'columns are wake stations x/D; rows are the mean closure '
                   'profile, the enstrophy transfer and the energy transfer')
    fig.tight_layout(rect=(0, 0.02, 0.99, 0.945))
    cap = (f"{S.population(ap['population'])}. {S.ND_STATEMENT} "
           f"Time-avg over {case.meta.get('periods')} shedding periods. "
           f"{station_cite(sts)}. Symbols per protocol 3.0: fDNS = black "
           f"filled circles, LES = open circles, SMAG = "
           f"'+', closures = coloured lines. {S.TIME_INTEGRAL}.")
    cap = cap + ' ' + _source_note(case)
    return S.save(fig, outdir, name, case, cap, _prov(case))


# --------------------------------------------------------------------------
def fig_A2(case, outdir):
    """SGS dissipation SIGN SPLIT.

    REDUNDANCY RULING (Sanaa asked, 2026-08-06: "not sure how different
    this is from the <Pi, omega_bar> one").  Read off the code, the answer
    is: the TOTAL row was redundant, the SPLIT rows are not.

      * A2's old top row plotted `eps` = -omPi -- literally the NEGATIVE of
        A1's second row, the same accumulator, the same stations, the same
        population.  Two figures, one quantity, one sign.  It is gone.
      * The remaining content is the PIXELWISE sign split of that same
        quantity, taken BEFORE the time average: eps^+ (forward transfer)
        and eps^- (backscatter).  Averaging destroys the split, so neither
        part is recoverable from A1's mean -- a station whose mean is ~0
        can be quiet or can be large forward and large backward transfer
        cancelling, and only this figure tells them apart.  That
        distinction is the [KPC24] a-posteriori failure signature, which
        is the reason the figure exists at all.

    So A2 now shows ONLY what A1 cannot: the two signed parts and the
    backscatter fraction they imply."""
    name = 'A2_apriori_dissipation_backscatter'
    _require_arm_pi(case, 'A2  a-priori dissipation and backscatter',
                    'protocol 3.1, bullet 2')
    if case.apriori is None:
        fig = S.gap_card(
            'A2  SGS dissipation sign split (forward and backscatter)',
            'the pixelwise sign split of the sub-grid dissipation at the '
            'wake stations. This run keeps one domain number per step '
            'and does not record the sign split.',
            'time-mean fields of the positive and negative parts of '
            '-omega*Pi, the split taken pointwise before averaging '
            '([KPC24]).',
            'protocol 3.1, bullet 2')
        return S.save(fig, outdir, name, case, provenance=_prov(case))

    ap = case.apriori
    sts, yoD = _stations(case, ap), ap['y_over_D']
    arms = _arms(case)

    def part(a, which):
        """eps^+ / eps^- at every station, in non-dimensional form.

        eps^+ is reconstructed as eps - eps^- when the run stored only the
        negative part: the split is pointwise and the average is linear, so
        this is an identity, not an approximation. Returns None when the
        run stored neither -- never a zero (L010)."""
        p = ap['profiles'].get(a) or {}
        if which == 'neg':
            q = p.get('eps_neg')
        else:
            q = p.get('eps_pos')
            if q is None and p.get('eps') is not None \
                    and p.get('eps_neg') is not None:
                q = np.asarray(p['eps']) - np.asarray(p['eps_neg'])
        return None if q is None else S.nd_omPi(case, q)

    rows = [('pos', r'$\langle \varepsilon^{+}_{\mathrm{SGS}} \rangle$',
             r'Forward transfer,  $\varepsilon_{\mathrm{SGS}} > 0$'),
            ('neg', r'$\langle \varepsilon^{-}_{\mathrm{SGS}} \rangle$',
             r'Backscatter,  $\varepsilon_{\mathrm{SGS}} < 0$')]
    fig, axs = plt.subplots(2, len(sts), figsize=(3.9 * len(sts), 7.0),
                            sharey=True, squeeze=False)
    # A run that only splits the sign of Pi cannot supply this (the two
    # differ wherever omega changes sign, i.e. across the wake centreline).
    # Such a run declares the gap rather than substituting the Pi split.
    gap = ap.get('eps_neg_gap') if any(part(a, 'neg') is None for a in arms) \
        else None
    for i, (which, tex, rowtitle) in enumerate(rows):
        for j, sD in enumerate(sts):
            ax = axs[i, j]
            drawn = False
            for a in arms:
                q = part(a, which)
                if q is None:
                    continue
                _profile(ax, q[j], yoD, a)
                drawn = True
            if not drawn:
                ax.text(0.5, 0.5, 'DATA GAP\n' + tex + '\nsign split of '
                        r'$-\bar\omega\,\Pi$' + '\nnot accumulated',
                        ha='center', va='center', transform=ax.transAxes,
                        fontsize=8.5, color='#7a5c00',
                        bbox=dict(boxstyle='round,pad=0.5', fc='#f4f4f0',
                                  ec='#999999', ls='--'))
                ax.set_yticks([])
            else:
                ax.axhline(0.0, color='0.7', lw=0.7)
                ax.grid(alpha=0.25, lw=0.5)
            ax.set_xlim(-3, 3)
            ax.set_title(f'$x/D_{{\\chi}} = {sD:g}$', fontsize=9.5)
            if i == len(rows) - 1:
                ax.set_xlabel(S.SYMBOLS['yD'][0])
            if j == 0:
                ax.set_ylabel(tex)
        axs[i, 0].text(0.0, 1.16, rowtitle, transform=axs[i, 0].transAxes,
                       ha='left', va='bottom', fontsize=10.0, color='0.15')
    axs[0, 0].legend(loc='upper left')
    fig.suptitle(r'A priori $\varepsilon_{\mathrm{SGS}}$ sign split', y=0.995)
    _subtitle(fig, 'columns are wake stations x/D; rows are the forward and '
                   'the backscatter part of the same dissipation, split '
                   'pointwise before averaging')
    fig.tight_layout(rect=(0, 0.02, 0.99, 0.945))
    cap = (f"{S.population(ap['population'])}. {S.ND_STATEMENT} "
           "Backscatter uses the [KPC24] splitting "
           r"$\varepsilon^- = \frac{1}{2}(\varepsilon - |\varepsilon|)$ "
           "applied pixelwise BEFORE averaging. THE TOTAL ROW HAS BEEN "
           "REMOVED (Sanaa's redundancy question, 2026-08-06): the total "
           "sub-grid dissipation is -1 x A1's enstrophy-transfer row, the "
           "same accumulator and the same population, so it was the same "
           "panel twice. What survives here is what an average cannot "
           "carry -- a station whose mean transfer is near zero may be "
           "quiet, or may be large forward and large backward transfer "
           "cancelling, and only the split tells them apart. A model with "
           "a spurious backscatter peak in the shear layers is the [KPC24] "
           "a-posteriori failure signature."
           + (' SPLIT UNAVAILABLE ON THIS RUN: ' + gap if gap else ''))
    cap = cap + ' ' + _source_note(case)
    return S.save(fig, outdir, name, case, cap, _prov(case))


# --------------------------------------------------------------------------
def fig_A3(case, outdir):
    """Shear-layer sign diagnostic.  Real-data fallback: the run stores
    region-stratified Pi PROBES, so the reduced variant sign(<Pi>) per region
    with its sign robustness IS computable -- rendered instead of a bare gap,
    clearly labelled as the reduced form."""
    name = 'A3_shear_layer_sign_diagnostic'
    _require_arm_pi(case, 'A3  shear-layer sign diagnostic',
                    'protocol 3.1, bullet 3')
    if case.apriori is not None:
        ap = case.apriori
        # A3 (Sanaa 2026-08-06): the model set is Smagorinsky / LES / fDNS /
        # LES-GPNN. paper_arms restricts that set to what the run HAS, so a
        # verification run still renders instead of showing an empty axis.
        arms = _arms(case)
        sts = _stations(case, ap)
        fig, axs = plt.subplots(1, 2, figsize=(13.0, 5.0),
                               gridspec_kw={'width_ratios': [1.35, 1]})
        ax = axs[0]
        yoD = ap['y_over_D']
        j = 0                       # formation station = the KPC24 diagnostic
        for a in arms:
            _profile(ax, S.nd_omPi(case, ap['profiles'][a]['omPi'][j]), yoD, a)
        ax.axhline(0.0, color='k', lw=0.9)
        ax.set_xlim(-2.2, 2.2)
        # H3: the overbar is on omega, never on Pi.
        ax.set_ylabel(r'$\langle \bar\omega,\, \Pi \rangle$')
        ax.set_xlabel(S.SYMBOLS['yD'][0])
        ax.set_title(r'$x/D_{\chi} = %g$' % sts[j])
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(loc='upper left')
        # sign table over the two shear-layer lobes.  ROWS ARE THE ARMS
        # (Sanaa: fDNS / LES (no model) / Smagorinsky / LES-GPNN), columns
        # the two lobes.
        ax2 = axs[1]
        lobes = [(r'upper lobe' '\n' r'$0.2 < (y-y_c)/D_{\chi} < 1.2$',
                  (yoD > 0.2) & (yoD < 1.2)),
                 (r'lower lobe' '\n' r'$-1.2 < (y-y_c)/D_{\chi} < -0.2$',
                  (yoD > -1.2) & (yoD < -0.2))]
        ax2.axis('off')
        cell = []
        for a in arms:
            row = []
            for lname, m in lobes:
                tsig = np.sign(np.mean(ap['profiles']['truth']['omPi'][j][m]))
                v = float(np.mean(ap['profiles'][a]['omPi'][j][m]))
                # An arm that injects NOTHING has no sign to flip: calling it
                # a FLIP would be a false claim about the model (L016).
                if not np.isfinite(v) or np.sign(v) == 0:
                    verdict = 'no injection'
                elif np.sign(v) == tsig or a == 'truth':
                    verdict = 'OK'
                else:
                    verdict = 'FLIP'
                row.append(f"{S.fmt(v, '+.3f')}  {verdict}")
            cell.append(row)
        tb = ax2.table(cellText=cell, colLabels=[ln for ln, _ in lobes],
                       rowLabels=[S.label_for(a) for a in arms],
                       cellLoc='center', loc='center')
        tb.auto_set_font_size(False); tb.set_fontsize(8.4); tb.scale(1, 2.4)
        for (i, jj), c in tb.get_celld().items():
            c.set_linewidth(0.5)
            if i > 0 and jj >= 0 and 'FLIP' in c.get_text().get_text():
                c.set_facecolor('#f6c6c6')
        fig.suptitle('Shear-layer sign diagnostic', y=0.99)
        _subtitle(fig, 'left: the enstrophy transfer across the wake at one '
                       'station; right: its lobe means, FLIP = sign opposite '
                       'to fDNS')
        fig.tight_layout(rect=(0, 0.02, 1, 0.94))
        cap = (f"{S.population(ap['population'])}. {S.ND_STATEMENT} "
               "Lobes are sign-coherent by construction and pre-registered "
               "(L005: never a ratio across a truth sign change). "
               "[KPC24]'s nFU variants flipped the shear-layer stress sign "
               "a priori and blew the shear layer a posteriori -- this panel "
               "is that predictor.")
        cap = cap + ' ' + _source_note(case)
        return S.save(fig, outdir, name, case, cap, _prov(case))

    # ---- reduced variant from the stored region probes --------------------
    ref = case.meta['ref_arm']
    pi = case.arms[ref].pi
    if not pi:
        fig = S.gap_card('A3  shear-layer sign diagnostic',
                         'no Pi record at all in this run.',
                         'run the arm with --dump-pi.', 'protocol 3.1, bullet 3')
        return S.save(fig, outdir, name, case, provenance=_prov(case))
    pr = np.asarray(pi['probes'], dtype=float)
    reg = np.asarray(pi['probe_region'], dtype=int)
    t = np.asarray(pi['scal'], dtype=float)[:, 0]
    # G4: regions are the run's own streamwise intervals, never nicknames.
    # (The nicknames printed here before were also WRONG for production data:
    # dataset_piff region 0 is the BODY column x/D in [b0, b1), not the
    # formation region, which is id 1.)
    _rl, _wake = _region_cols(case)
    RL = {r: _rl[r] for r in (0, 1, 2)}
    RLT = RL          # table cells render mathtext too, so one form serves
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.0),
                            gridspec_kw={'width_ratios': [1.3, 1]})
    ax = axs[0]
    for rid in sorted(set(reg.tolist())):
        m = reg == rid
        mu = S.nd_pi(case, pr[:, m].mean(axis=1))
        ax.plot(S.tau(case, t), mu, lw=1.0,
                label=f'{RL.get(rid, rid)}' + r'   ($n_p = %d$)' % m.sum())
    ax.axhline(0.0, color='k', lw=0.8)
    ax.set_xlabel(S.tau_label(case))
    ax.set_ylabel(r'$\langle \Pi \rangle_{\mathrm{probes}}$')
    ax.set_title(r'$\langle \Pi \rangle_{\mathrm{probes}}$, '
                 r'by region', fontsize=9.5)
    ax.grid(alpha=0.25, lw=0.5); ax.legend()
    ax2 = axs[1]; ax2.axis('off')
    cell = []
    for rid in sorted(set(reg.tolist())):
        m = reg == rid
        mu = pr[:, m].mean(axis=1)
        gi, nbad = S.guard(mu)
        # PLOT_CONVENTIONS sign robustness: fraction of frames carrying the
        # sign of the time-INTEGRATED (trapezoid) value
        integ = np.trapezoid(gi.filled(0.0), t)
        rob = float(np.mean(np.sign(gi.compressed())
                            == np.sign(integ))) if gi.count() else np.nan
        cell.append([RLT.get(rid, rid), f'{int(m.sum())}',
                     S.fmt(S.nd_pi(case, integ / max(t[-1] - t[0], 1e-30)),
                           '+.4e'),
                     S.fmt(rob, '.3f'),
                     'ill-conditioned' if (np.isfinite(rob)
                                                 and rob < 0.7) else 'ok',
                     f'{nbad}'])
    tb = ax2.table(cellText=cell,
                   colLabels=['region', r'$n_p$',
                              r'$\langle \Pi \rangle_t$',
                              r'$R_{\mathrm{sign}}$',
                              'verdict', r'$n_{\mathrm{nf}}$'],
                   cellLoc='center', loc='center',
                   colWidths=[0.28, 0.09, 0.17, 0.14, 0.20, 0.12])
    tb.auto_set_font_size(False); tb.set_fontsize(7.6); tb.scale(1, 2.4)
    for (i, j), c in tb.get_celld().items():
        c.set_linewidth(0.5)
        if i == 0:
            c.set_text_props(fontweight='bold'); c.set_facecolor('#e8e8e8')
    ax2.set_title(r'$R_{\mathrm{sign}}$ by region '
                  r'($\geq 0.9$: structure,  $0.5$: noise)', fontsize=9.5)
    fig.suptitle('Shear-layer sign diagnostic  -- REDUCED VARIANT '
                 r'(sign of $\Pi$ itself, region probes)', y=0.99,
                 fontsize=11)
    _subtitle(fig, 'this run stores no spatial enstrophy-transfer field, so '
                   'the probe-level sign of the closure itself is shown '
                   'instead')
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    cap = ('REDUCED VARIANT. ' + S.population('valid pixels only -- probes '
           'are drawn from (region & valid)') +
           '. The protocol asks for sign(<omega*Pi>) resolved over the '
           'formation lobes; this run stores no spatial omega*Pi field, so '
           'the computable substitute is the sign of Pi itself at 8 probes '
           'per region. Sign robustness = fraction of frames whose '
           'instantaneous value carries the sign of the trapezoid-integrated '
           'value (PLOT_CONVENTIONS). ' + S.TIME_INTEGRAL + '. '
           'GAP: the omega-weighted form needs a spatial omega*Pi '
           'accumulator.')
    # The left panel is a time TRACE: the averaging statement would be a
    # false claim about this figure (L014). The table's own column header
    # says which of its numbers is a time integral.
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)


# --------------------------------------------------------------------------
def fig_A4(case, outdir):
    name = 'A4_apriori_correlation_table'
    _require_arm_pi(case, 'A4  a-priori correlation table',
                    'protocol 3.1, bullet 4')
    prov = _prov(case)
    if case.apriori is not None:
        ap = case.apriori
        keys = [0, 1, 2, 'all']
        cols, wake = _region_cols(case)
        cols = cols + [S.ALL_REGIONS_LABEL]
        arms = _arms(case, include_truth=False)
        rows = [[S.label_for('truth') + ' (self)'] + ['1.000'] * len(keys)]
        for a in arms:
            rows.append([S.label_for(a)]
                        + [S.fmt(ap['rho'][a][r], '.3f') for r in keys])
        fig = S.table_figure(['model'] + cols, rows,
                             r'A priori correlation $\rho(\Pi, \hat{\Pi})$ '
                             r'per domain region')
        cap = (S.population(ap['population']) + '. Bins are the three Sanaa '
               'named on 2026-08-06: the body interval, the near interval '
               "and the wake, at this run's own recorded bounds. "
               # CLAIM CORRECTED 2026-08-07 (L014). This line used to read
               # "rho computed ... on the time-mean fields". It never was:
               # both loaders correlate POINTWISE INSTANTANEOUS pairs
               # pooled over frames (a fixed-index pixel subsample with a
               # recorded seed). The two are different numbers -- a
               # time-mean correlation cannot see the fluctuating part at
               # all -- and the instantaneous one is what [PC21] tabulates,
               # so the number is right and only its description was wrong.
               'rho is computed on POINTWISE INSTANTANEOUS pairs pooled '
               'over the frames of the window (fixed-index pixel '
               'subsample, seed recorded with the source), NOT on the '
               'time-mean fields. n/a = the model injects an identically '
               'zero field '
               '(correlation undefined, not zero) -- L016: never formatted '
               'as a number.'
               + ('' if wake else ' NOTE: this run\'s third region also '
                  'contains the upstream cut, so it is labelled by its '
                  'mathematical complement rather than called the wake -- '
                  'the name is only used where the map earns it (L014).'))
        cap = cap + ' ' + _source_note(case)
        return S.save(fig, outdir, name, case, cap, prov)

    # ---- true-closure arm: rho is degenerate BY CONSTRUCTION --------------
    ref = case.meta['ref_arm']
    p = case.arms[ref].prog
    rel0 = float(p['rel'][0]) if 'rel' in p else np.nan
    corr0 = float(p['corr'][0]) if 'corr' in p else np.nan
    cols = _region_cols(case)[0] + [S.ALL_REGIONS_LABEL]
    rows = [
        [S.label_for('truth') + ' (self)', '1.000', '1.000', '1.000', '1.000',
         'reference'],
        [S.label_for('none'), '-', '-', '-', '-', 'to be filled'],
        [S.label_for('smag'), '-', '-', '-', '-', 'to be filled'],
        [S.label_for('nn'), '-', '-', '-', '-', 'to be filled'],
    ]
    fig = S.table_figure(
        ['model'] + cols + ['note'],
        rows,
        r'A priori correlation $\rho(\Pi, \hat{\Pi})$ per domain region',
        subtitle=r'[PC21] layout; regions are the intervals of '
                 r'$(x - x_c)/D_{\chi}$ '
                 r'this run itself uses. The model rows are still to be '
                 r'filled.')
    cap = ('The closure this run carries is not tabulated as a model row '
           '(G3: the paper model set is fDNS / LES / '
           'SMAG / LES-CNN); its Pi is the reference field the '
           'correlation is measured AGAINST, so its rho is 1 identically '
           'and is not a measurement. The meaningful number for it is the '
           'closed-loop reproduction at step 0: '
           f'rel = {S.fmt(rel0, ".3e")}, corr = {S.fmt(corr0, ".12f")}. '
           + S.population('valid pixels (metric definition, metrics.py)'))
    cap = cap + ' ' + _source_note(case)
    return S.save(fig, outdir, name, case, cap, prov)


# --------------------------------------------------------------------------
def fig_A5(case, outdir):
    name = 'A5_pi_predicted_vs_true_scatter'
    _require_arm_pi(case, 'A5  predicted-vs-true 1:1 scatter',
                    'protocol 3.1, bullet 5')
    if case.apriori is None:
        ref = case.meta['ref_arm']
        p = case.arms[ref].prog
        rel0 = float(p['rel'][0]) if 'rel' in p else np.nan
        fig = S.gap_card(
            'A5  predicted-vs-true 1:1 scatter for Pi',
            'the pointwise pairs of true and modelled SGS forcing. No '
            'forcing field is stored by this run. For a verification run '
            'the scatter is also degenerate: the injected forcing IS the '
            'true one, so every point would sit on '
            'the 1:1 line -- certified instead by a normalised error of '
            f'{S.fmt(rel0, ".3e")} at the first step.',
            # Sanaa: the phrase "valid pixel" appears nowhere on A5. The
            # population is recorded in the metadata and the manifest.
            'an a-priori evaluation of the network on held-out frames, '
            'writing the pointwise true/modelled forcing pairs; the figure '
            'then renders with the [SM23] convention (black 1:1 line, one '
            'panel per model).',
            'protocol 3.1, bullet 5')
        return S.save(fig, outdir, name, case, provenance=_prov(case))

    ap = case.apriori
    # H5: one SUBPLOT per model, labelled 'm: <model name>'.
    arms = [a for a in S.panel_models(ap['scatter'], include_truth=False)
            if a in ap['scatter']]
    fig, axs = plt.subplots(1, len(arms), figsize=(3.1 * len(arms), 3.5),
                            sharex=True, sharey=True, squeeze=False)
    axs = axs[0]
    # H2: the 1:1 plane is non-dimensional, so the axis limits are too.
    lim = float(np.percentile(np.abs(S.nd_pi(case,
                                             ap['scatter']['truth'][0])), 99.7))
    for ax, a in zip(axs, arms):
        xt, xp = ap['scatter'][a]
        ax.plot(S.nd_pi(case, xt), S.nd_pi(case, xp), '.', ms=1.2, alpha=0.28,
                color=S.PALETTE.get(a, 'tab:gray'), rasterized=True)
        ax.plot([-lim, lim], [-lim, lim], 'k-', lw=1.0)   # SM23: black 1:1
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_aspect('equal')
        r = ap['rho'][a]['all']
        # SANAA 2026-08-07: the `m: <model>` panel label comes OFF A5.  With
        # one model the panel needs no identifier at all; with several the
        # bare token still identifies it (CONVENTIONS 1b: tokens, not
        # sentences).  The figure title is her verbatim string below.
        # SANAA 2026-08-12: rho comes OFF the title and INTO a small box
        # inside the axes, top-left.  Same number, same population.
        if len(arms) > 1:
            ax.set_title(S.label_for(a), fontsize=9)
        ax.text(0.04, 0.96, r'$\rho$ = ' + S.fmt(r, '.3f'),
                transform=ax.transAxes, va='top', ha='left', fontsize=8.5,
                bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='0.6',
                          lw=0.6, alpha=0.9), zorder=5)
        # A5 ruling (2026-08-06): no hat = truth, hat = modelled. Nothing
        # is called "exact" -- the notation already says which is which.
        ax.set_xlabel(r'$\Pi$')
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel(r'$\hat{\Pi}$')
    # SANAA 2026-08-07, VERBATIM.  She asked for this English title on this
    # one figure, knowingly overriding CONVENTIONS 1b for the string; it is
    # reproduced exactly and nothing else on the canvas gains prose.
    fig.suptitle('A priori model evaluation', y=0.99)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    cap = (S.population(ap['population']) + '. ' + S.ND_STATEMENT
           + ' Convention from [SM23] figs '
           '2-3: black 1:1 line, one panel per model, every sampled grid '
           'point plotted (6000-pixel random subsample, drawn once with a '
           'fixed seed). Points are rasterised; axes are equal-aspect so the '
           '1:1 line is at 45 degrees.')
    cap = cap + ' ' + _source_note(case)
    return S.save(fig, outdir, name, case, cap, _prov(case))


# --------------------------------------------------------------------------
def fig_A6(case, outdir):
    """Transfer spectra.  Real-data fallback: the run stores the Pi SHELL
    spectrum, which is |Pi_hat|^2 -- not the cross-spectrum Re<omega* Pi>.
    The available quantity is plotted, the missing one is named."""
    name = 'A6_transfer_spectra_TZ_TE'
    _require_arm_pi(case, 'A6  a-priori transfer statistics',
                    'protocol 3.1, bullet 6')
    prov = _prov(case)
    if case.apriori is not None:
        ap = case.apriori
        k = np.asarray(ap['transfer']['k'])
        # ABSCISSA = PHYSICAL WAVENUMBER (CONVENTIONS section 1, fixed
        # 2026-08-07): `k` stays the ring index for selection and for the
        # lobe bookkeeping; only the drawn axis is converted.
        kx = S.kaxis(k, case.L_dom)      # CONVENTIONS 1a: mode index
        kmax = case.Nc // 2
        sel = (k >= 1) & (k <= kmax)
        arms = _arms(case)
        # SANAA 2026-08-07: THE TABLES COME OFF A6 ENTIRELY.  The lobe
        # bookkeeping is still COMPUTED -- it is the L005 guard that keeps
        # a signed transfer from being read as a ratio -- and it now lives
        # in the sidecar caption instead of on the canvas.  Two stacked
        # spectra panels, nothing else.
        fig, axs = plt.subplots(2, 1, figsize=(9.0, 8.4), squeeze=False)
        lts = []
        lobe_lines = []
        # A6 (Sanaa 2026-08-06): the MATHEMATICAL DEFINITION of each transfer
        # spectrum is the y-label -- not a subtitle, not a title annotation --
        # so the reader never has to look elsewhere for what is plotted.
        # Y-LABEL CORRECTED 2026-08-06.  T_E was labelled
        # "T_E(k) = T_Z(k)/k_phys^2".  That identity is exact for a
        # PERIODIC UNMASKED field, but the accumulator forms T_E from its
        # own psi-weighted cross-spectrum on the VALID-MASKED field, and
        # the mask does not commute with the inverse Laplacian, so the two
        # are not the same array.  Measured on the shipped run: stored T_E
        # over T_Z/k_phys^2 is 0.97 at ring 5, 1.80 at ring 20, 6.85 at
        # ring 25 and opposite in SIGN from ring 40 on. The label now
        # states what is actually accumulated (L014).
        for i, (q, tex, ylab) in enumerate([
                ('T_Z', r'$T_Z(k)$',
                 r'$T_Z(k) = \mathrm{Re}\,\langle \overline{\hat{\bar\omega}}\,'
                 r'\hat\Pi \rangle_{|k|}$'),
                ('T_E', r'$T_E(k)$',
                 r'$T_E(k) = -\,\mathrm{Re}\,\langle \overline{\hat{\bar\psi}}\,'
                 r'\hat\Pi \rangle_{|k|}$')]):
            ax = axs[i, 0]
            tru = ap['transfer']['truth'][q][sel]
            # Linear k, symlog on a STATED linthresh -- the original
            # PLOT_CONVENTIONS rule. (A log-log variant with the sign carried
            # by a marker was tried on 2026-08-05 and RULED OUT by Sanaa:
            # signed transfer spectra stay on signed axes.)
            lts.append(S.symlog(ax, tru))
            for a in arms:
                ax.plot(kx[sel], ap['transfer'][a][q][sel], **S.style_for(a))
            ax.axhline(0.0, color='0.6', lw=0.7)
            ax.set_xlim(0, float(S.kaxis(kmax, case.L_dom)))
            ax.set_ylabel(ylab)
            ax.grid(alpha=0.25, lw=0.5)
            if i == 1:
                ax.set_xlabel(S.kaxis_label(case.L_dom))
            ax.set_title(tex, fontsize=9.5)
            if i == 0:
                ax.legend(handles=S.legend_handles(arms, closure=True),
                          ncol=1, fontsize=8)
            # ---- sign-coherent lobe comparison (L005) ----
            # DEFECT FIXED 2026-08-06.  This table printed a RATIO of lobe
            # SUMS of a signed quantity, and it read -1.40e+05 / 9.59e+04.
            # Those are not model failures, they are a division by a
            # near-cancelling denominator: over rings 1-128 the reference
            # T_Z sums to -7.26e-03 against a total |T_Z| of 5.74e-02, so
            # the net is 12.6 percent of the mass and the lobe sums sit
            # near zero by construction.  CONVENTIONS section 6 bans
            # exactly this ("never as a ratio whose denominator crosses
            # zero", L005) and the old table broke its own stated rule.
            # What replaces it answers the question the ratio was meant to:
            # does the model put transfer of the RIGHT SIGN and the RIGHT
            # SIZE into each lobe.  Sign agreement is reported as a sign,
            # size as the ratio of |sums| (a magnitude, whose denominator
            # is bounded away from zero), and the lobe's own share of the
            # reference is carried beside them.
            lobes = _sign_lobes(k[sel], tru)
            cell = []
            for (lo, hi, sgn, share) in lobes:
                m = (k[sel] >= lo) & (k[sel] <= hi)
                tsum = float(np.sum(tru[m]))
                kp_lo, kp_hi = S.kphys([lo, hi], case.L_dom)
                row = [f'{kp_lo:.2f}-{kp_hi:.2f}',
                       'pos' if sgn > 0 else 'neg',
                       f'{100 * share:.1f}%']
                for a in arms[1:]:
                    asum = float(np.sum(ap['transfer'][a][q][sel][m]))
                    # 'pos'/'neg', never '+'/'-': a bare '-' is the
                    # placeholder this suite uses for a missing value.
                    sg = 'pos' if asum > 0 else ('neg' if asum < 0 else '0')
                    agree = 'same' if (asum * tsum) > 0 else 'OPPOSITE'
                    mag = (abs(asum) / abs(tsum) if abs(tsum) > 0
                           else np.nan)
                    row.append(f'{sg} ({agree}) |.| x '
                               + S.fmt(mag, '.3g'))
                cell.append(row)
            # the lobe bookkeeping goes to the SIDECAR, not the canvas.
            # CONVENTIONS section 1 still binds here: a lobe edge is a
            # spectral quantity meeting a physical constant, so it stays in
            # k_phys even though the drawn axis is the mode index (1a).
            lobe_lines.append(
                q + ' sign-coherent lobes (k_phys), reference sign and '
                'share, then each model: '
                + ' | '.join('[' + ', '.join(r) + ']' for r in cell))
        fig.suptitle('A priori transfer statistics', y=0.99)
        fig.tight_layout(rect=(0, 0.02, 1, 0.945))
        # The population is the SOURCE's, restated verbatim -- writing a
        # generic "valid-masked" here would have this figure claim a
        # population it never checked (L001/L014).
        cap = (S.population(ap['population']) + '. '
               + S.WINDOWING + '. ' + '; '.join(lts) + '. '
               r'$T_Z(k) = \mathrm{Re}\langle\overline{\hat\omega}\hat\Pi\rangle$ '
               'ring-summed and '
               r'$T_E(k) = -\mathrm{Re}\langle\overline{\hat\psi}\hat\Pi\rangle$, '
               'each from its OWN accumulator. '
               'WHAT THE REFERENCE CURVE IS (Sanaa, 2026-08-06: "there is '
               'no transfer in fDNS since there is no closure model" -- '
               'correct, and the curve was mislabelled, not wrong): a '
               'transfer spectrum is a property of a sub-grid forcing '
               'field Pi, and fDNS is a STATE, not a closure. The black '
               'curve is the sub-grid forcing DIAGNOSED a priori from the '
               'filtered DNS -- the run records it as '
               'G[dealias_f(J_fine)] - J32(omega_bar), rotational both '
               'legs -- i.e. the reference Pi a closure is trying to '
               'reproduce. It is relabelled accordingly and is no longer '
               'presented as a model case. For the same reason the '
               'no-closure cases (coarse LES, and fDNS as a state) are '
               'absent from this figure and from every other '
               'closure-specific one: they carry no Pi. They do appear on '
               'every non-closure-specific comparison. '
               'NOTE ON T_E: the identity T_E = T_Z/k_phys^2 holds for a '
               'periodic UNMASKED field, but these accumulators run on the '
               'valid-masked field and the mask does not commute with the '
               'inverse Laplacian; measured here, stored T_E over '
               'T_Z/k_phys^2 is 0.97 at k_phys 1.25, 1.80 at k_phys 5.00, '
               '6.85 at k_phys 6.25 and OPPOSITE IN SIGN from k_phys 10 '
               'on, so the two '
               'are reported separately and neither is derived from the '
               'other (the old y-label asserted the identity: L014). '
               'LOBE COMPARISON: sign agreement plus a MAGNITUDE ratio on '
               'pre-registered sign-coherent lobes carrying >= 5% of '
               '|reference|. The former signed-sum ratio has been removed: '
               'it read -1.40e+05 and 9.59e+04 purely because the '
               'reference T_Z nets to -7.26e-03 against a total |T_Z| of '
               '5.74e-02 (12.6% of the mass), i.e. a denominator that all '
               'but cancels -- precisely the ratio CONVENTIONS section 6 / '
               'L005 forbids, which the old table broke while citing. '
               'THE LOBE TABLES ARE OFF THE CANVAS (Sanaa 2026-08-07) and '
               'are recorded here instead, unchanged: '
               + ' ;; '.join(lobe_lines) + '.')
        cap = cap + ' ' + _source_note(case)
        return S.save(fig, outdir, name, case, cap, prov)

    # ---- real run: the Pi shell spectrum is what exists -------------------
    ref = case.meta['ref_arm']
    pi = case.arms[ref].pi
    if not pi or 'spec_every10' not in pi:
        fig = S.gap_card('A6  transfer spectra T_Z(k), T_E(k)',
                         'no Pi spectral record.', 'run with --dump-pi.',
                         'protocol 3.1, bullet 6')
        return S.save(fig, outdir, name, case, provenance=prov)
    sp = np.asarray(pi['spec_every10'], dtype=float)
    kmax = case.Nc // 2
    k = np.arange(sp.shape[1])
    # time average with the trapezoid rule on the ACTUAL sampled time grid
    t_all = np.asarray(pi['scal'], dtype=float)[:, 0]
    t_s = t_all[::10][:sp.shape[0]]
    g, nbad = S.guard(sp)
    Sbar = np.trapezoid(g.filled(0.0), t_s, axis=0) / max(t_s[-1] - t_s[0],
                                                          1e-30)
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.0),
                            gridspec_kw={'width_ratios': [1.5, 1]})
    ax = axs[0]
    sel = (k >= 1) & (k <= kmax)
    kx = S.kaxis(k, case.L_dom)                 # mode index (sec. 1a)
    ax.loglog(kx[sel], Sbar[sel], color=S.PALETTE[ref], lw=1.3,
              label=r'$S_\Pi(k)$')
    kd = (case.meta.get('band_convention') or {}).get('k_dealias')
    if kd:
        _kdp = float(S.kaxis(float(kd), case.L_dom))
        ax.axvline(_kdp, color='0.4', ls=':', lw=1.0,
                   label=r'$k_{\mathrm{cut}} = %.2f$' % _kdp)
    _knp = float(S.kaxis(case.Nc // 2, case.L_dom))
    ax.axvline(_knp, color='0.7', ls='--', lw=0.9,
               label=r'$k_{\mathrm{Nyq}} = %.2f$' % _knp)
    ax.set_xlabel(S.kaxis_label(case.L_dom))
    ax.set_ylabel(r'$S_\Pi(k) = \sum_{|k|}|\hat\Pi|^2$')
    ax.set_title(r'$S_\Pi(k)$', fontsize=9.5)
    ax.grid(alpha=0.25, lw=0.5, which='both'); ax.legend(fontsize=8)
    ax2 = axs[1]; ax2.axis('off')
    ax2.text(0.02, 0.97, 'WHAT IS MISSING', fontsize=11, fontweight='bold',
             va='top', color='#7a5c00')
    ax2.text(0.02, 0.86, '\n'.join([
        r'The protocol asks for the CROSS spectra',
        r'$\quad T_Z(k) = \mathrm{Re}\,\langle \overline{\hat{\bar\omega}}'
        r'\hat\Pi\rangle_{|k|}, \qquad T_E(k) = T_Z(k)/k^2 .$',
        '',
        r'This run records only the AUTO spectrum '
        r'$S_\Pi(k) = \sum_{|k|} |\hat\Pi|^2$,',
        r'which is non-negative and therefore carries no direction of',
        r'transfer: neither the sign of $T_Z$ nor its lobe decomposition',
        r'can be formed from it. The left panel is the closest available',
        r'quantity, and it is NOT $T_Z$.',
        '',
        r'SUPPLIED BY: the two ring sums '
        r'$\mathrm{Re}\,\langle\overline{\hat{\bar\omega}}\hat\Pi\rangle_{|k|}$'
        r' and',
        r'$-\mathrm{Re}\,\langle\overline{\hat{\bar\psi}}\hat\Pi\rangle_{|k|}$,'
        r' recorded beside $S_\Pi(k)$ -- the same',
        r'transform, two more ring sums, no extra cost.',
        '',
        r'NOTE: $S_\Pi(k)$ here is formed on the FULL coarse field, while',
        r'$E(k)$ and $Z(k)$ elsewhere in this suite are formed on the',
        r'restricted population; the two are on different footings and',
        r'are never divided by one another.',
    ]), fontsize=9.0, va='top')
    fig.suptitle('A priori transfer statistics -- PARTIAL '
                 '(auto spectrum only)', y=0.99)
    _subtitle(fig, 'the signed transfer spectra are not available from this '
                   'run; the auto spectrum is the closest quantity it has')
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    cap = (S.population('FULL coarse field -- spec_every10 is an UNMASKED '
                        'fft2, in contrast to the valid-masked E(k), Z(k) '
                        'of figure B7') + '. ' + S.TIME_INTEGRAL +
           f'. Non-finite entries encountered: {nbad} (zero-filled for the '
           'integral, count reported per L016). Unnormalised fft2, so levels '
           'carry the run pipeline units and are never compared against the '
           "forward-normalised pipeline (PLOT_CONVENTIONS 'UNITS ACROSS "
           "PIPELINES').")
    cap = cap + ' ' + _source_note(case)
    return S.save(fig, outdir, name, case, cap, prov)


def _sign_lobes(k, tru, min_share=0.05):
    """Pre-registered sign-coherent lobe decomposition (L005): contiguous
    runs of constant truth sign, kept when they carry >= min_share of the
    total |truth|."""
    s = np.sign(tru)
    out, tot = [], float(np.sum(np.abs(tru))) or 1.0
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        share = float(np.sum(np.abs(tru[i:j + 1]))) / tot
        if share >= min_share and s[i] != 0:
            out.append((int(k[i]), int(k[j]), float(s[i]), share))
        i = j + 1
    return out


# --------------------------------------------------------------------------
def fig_A7(case, outdir):
    name = 'A7_robustness_to_input_noise'
    if case.apriori is None or 'noise_levels' not in case.apriori:
        fig = S.gap_card(
            'A7  robustness to input noise',
            'the a-priori profiles re-evaluated with Gaussian noise of '
            'level sigma added to the model inputs. Structurally '
            'inapplicable here: this run carries the reference closure '
            'field itself, so there is no learned model to perturb.',
            'the same a-priori evaluation of the network at noise levels '
            'sigma = 0, 0.05, 0.10 of the input rms ([KPC24] fig 7).',
            'protocol 3.1, bullet 7')
        return S.save(fig, outdir, name, case, provenance=_prov(case))

    ap = case.apriori
    sts, yoD = _stations(case, ap), ap['y_over_D']
    levels = ap['noise_levels']
    models = [m for m in S.panel_models(ap['noise'][levels[0]],
                                        include_truth=False)]
    fig, axs = plt.subplots(len(models), len(sts),
                            figsize=(3.6 * len(sts), 3.3 * len(models)),
                            sharex=True)
    axs = np.atleast_2d(axs)
    for i, a in enumerate(models):
        for j, sD in enumerate(sts):
            ax = axs[i, j]
            _profile(ax, S.nd_pi(case, ap['profiles']['truth']['Pi'][j]),
                     yoD, 'truth')
            for li, s in enumerate(levels):
                ax.plot(yoD, S.nd_pi(case, ap['noise'][s][a][j]),
                        color=S.PALETTE.get(a, 'tab:gray'),
                        lw=1.2, alpha=1.0 - 0.28 * li,
                        ls=['-', '--', ':'][li % 3],
                        label=rf'$\sigma$ = {s:g}')
            ax.set_xlim(-3, 3); ax.grid(alpha=0.25, lw=0.5)
            if i == 0:
                ax.set_title(f'$x/D_{{\\chi}} = {sD:g}$')
            if i == len(models) - 1:
                ax.set_xlabel(S.SYMBOLS['yD'][0])
            if j == 0:
                ax.set_ylabel(f'{S.model_panel_label(a)}\n'
                              + S.sym('Pi_star'))
    axs[0, 0].legend(loc='upper left', fontsize=7.5)
    fig.suptitle('A priori robustness to input noise', y=0.995)
    _subtitle(fig, 'columns are wake stations x/D; rows are models; line '
                   'style is the input noise level')
    fig.tight_layout(rect=(0, 0.02, 1, 0.948))
    cap = (S.population(ap['population']) + '. ' + S.ND_STATEMENT
           + ' Noise added to the model '
           'INPUTS as N(0, sigma^2) with sigma expressed as a fraction of '
           'the input rms ([KPC24] fig 7 / eq 4.1 convention). Truth (black '
           'circles) is unperturbed and identical in every panel.')
    return S.save(fig, outdir, name, case, cap, _prov(case))


# --------------------------------------------------------------------------
def fig_A8(case, outdir):
    name = 'A8_overfitting_check'
    if case.apriori is None or 'training' not in (case.apriori or {}):
        fig = S.gap_card(
            'A8  overfitting check (train vs validation)',
            'training/validation rho and loss curves. Structurally '
            'inapplicable to this run: no network was trained here.',
            'the NN training run log (rho and loss per epoch on train and '
            'held-out frames); [PC21] convention.',
            'protocol 3.1, bullet 8')
        return S.save(fig, outdir, name, case, provenance=_prov(case))
    tr = case.apriori['training']
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.2))
    axs[0].plot(tr['epoch'], tr['train_rho'], '-', color='tab:blue',
                label='train')
    axs[0].plot(tr['epoch'], tr['val_rho'], '--', color='tab:red',
                label='validation (held-out frames)')
    axs[0].set_ylabel(r'$\rho(\Pi_{\rm pred}, \Pi_{\rm true})$')
    axs[1].semilogy(tr['epoch'], tr['train_loss'], '-', color='tab:blue',
                    label='train')
    axs[1].semilogy(tr['epoch'], tr['val_loss'], '--', color='tab:red',
                    label='validation')
    axs[1].set_ylabel(r'$\mathcal{L}$')
    jb = int(np.argmin(tr['val_loss']))
    for ax in axs:
        ax.axvline(tr['epoch'][jb], color='0.5', ls=':', lw=1.0)
        ax.set_xlabel(r'$n_{\rm epoch}$')
        ax.grid(alpha=0.25, lw=0.5); ax.legend()
    axs[1].annotate(f'best val at epoch {int(tr["epoch"][jb])}',
                    xy=(tr['epoch'][jb], tr['val_loss'][jb]),
                    xytext=(0.45, 0.72), textcoords='axes fraction',
                    fontsize=8, arrowprops=dict(arrowstyle='->', lw=0.7))
    fig.suptitle('Overfitting check', y=0.99)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    cap = (S.population('training frames vs HELD-OUT validation frames -- '
                        'split by whole windows, never per-sample (repo rule '
                        '7: adjacent anchors leak)') +
           '. [PC21] reports train/test rho curves as the a-priori '
           'overfitting control; the dotted line marks the checkpoint '
           'actually deployed.')
    # x-axis is TRAINING EPOCH: nothing here is a shedding-period average.
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)


ALL = [fig_A1, fig_A2, fig_A3, fig_A4, fig_A5, fig_A6, fig_A7, fig_A8]
