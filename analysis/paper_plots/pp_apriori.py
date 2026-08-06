"""pp_apriori.py -- protocol section 3.1, the A PRIORI battery.

A1  closure-term mean profiles at wake stations      [KPC24 fig 6; PC21]
A2  SGS dissipation + backscatter profiles           [KPC24 fig 6; PC21]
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
    m = case.meta
    return (f"{case.label} | {m.get('coarse_n')}^2 | "
            f"{m.get('periods')} shedding periods | metric v"
            f"{m.get('metric_version')}")


def _profile(ax, q, yoD, arm, markevery=9, label=None):
    st = S.style_for(arm, profile=True)
    if st.get('marker') not in (None, 'none'):
        st['markevery'] = markevery
    ax.plot(q, yoD, label=label if label is not None else S.label_for(arm),
            **st)


def _arms(case, include_truth=True):
    """G3: the a-priori battery shows the PAPER arm set only -- fDNS,
    LES (no model), Smagorinsky, LES-NNGP.  Verification arms (raw / ylp75 /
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


def _subtitle(fig, text, y=0.955, fontsize=9.0):
    """One line under the title saying what the panel grid IS (Sanaa's A1/A2
    ask: the reader must not have to infer the row/column structure)."""
    fig.text(0.5, y, text, ha='center', va='top', fontsize=fontsize,
             color='0.25')


# --------------------------------------------------------------------------
def fig_A1(case, outdir):
    name = 'A1_apriori_closure_term_profiles'
    if case.apriori is None:
        fig = S.gap_card(
            'A1  a-priori closure-term mean profiles at wake stations',
            'time-averaged spatial fields of Pi, omega*Pi and -psi*Pi. The '
            'true-closure rollout stores Pi only as valid-pixel SCALARS '
            '(pi_timeseries.npz: rms, <omega,Pi>, -<psi,Pi>) plus 24 point '
            'probes and a shell spectrum -- no spatial accumulator, so no '
            'station profile can be formed.',
            'add Pi, omega*Pi, -psi*Pi to the stats accumulator (three more '
            '(Ny,Nx) running means, ~6 MB) -- the same reduction already '
            'used for s_u/s_om; then this figure renders unchanged.',
            'protocol 3.1, bullet 1')
        return S.save(fig, outdir, name, case,
                      caption_text=STATION_CITE, provenance=_prov(case))

    ap = case.apriori
    sts, yoD = ap['stations'], ap['y_over_D']
    # (row key, x-axis symbol, what the row IS in words)
    rows = [('Pi', r'$\overline{\Pi}$',
             r'mean SGS forcing  $\overline{\Pi}$'),
            ('omPi', r'$\overline{\omega\,\Pi}$',
             r'enstrophy transfer density  $\overline{\omega\Pi}$'),
            ('negpsiPi', r'$\overline{-\psi\,\Pi}$',
             r'energy transfer density  $\overline{-\psi\Pi}$')]
    fig, axs = plt.subplots(len(rows), len(sts),
                            figsize=(3.9 * len(sts), 3.4 * len(rows)),
                            sharey=True)
    for i, (key, tex, rowname) in enumerate(rows):
        for j, sD in enumerate(sts):
            ax = axs[i, j]
            for a in _arms(case):
                if a not in ap['profiles']:
                    continue
                _profile(ax, ap['profiles'][a][key][j], yoD, a)
            ax.axvline(0.0, color='0.7', lw=0.7)
            ax.set_ylim(-3, 3)
            # EVERY panel is self-describing (Sanaa: the 9-panel grid was
            # unreadable because only the bottom row carried the quantity):
            # column = station, x-axis = the row's quantity, y = cross-stream.
            ax.set_title(f'$x/D = {sD:g}$', fontsize=9.5)
            ax.set_xlabel(tex)
            if j == 0:
                ax.set_ylabel(r'$(y - y_c)/D$')
            ax.grid(alpha=0.25, lw=0.5)
        # row banner on the right-hand edge
        axs[i, -1].text(1.035, 0.5, rowname, transform=axs[i, -1].transAxes,
                        rotation=270, ha='left', va='center', fontsize=9.5,
                        color='0.2')
    axs[0, 0].legend(loc='upper left')
    fig.suptitle(r'A priori $\overline{\Pi}$ mean profile', y=0.995)
    _subtitle(fig, 'each panel: the TIME-MEAN profile of one quantity along '
                   'a cross-stream cut at one wake station    |    columns = '
                   r'station $x/D$    |    rows = quantity (x-axis symbol, '
                   'also named at the right edge)', y=0.963)
    fig.tight_layout(rect=(0, 0.045, 0.975, 0.952))
    cap = (f"{S.population(ap['population'])}. "
           f"Time-avg over {case.meta.get('periods')} shedding periods. "
           f"{station_cite(sts)}. Symbols per protocol 3.0: fDNS = black "
           f"filled circles, LES (no model) = open circles, Smagorinsky = "
           f"'+', closures = coloured lines. {S.TIME_INTEGRAL}.")
    return S.save(fig, outdir, name, case, cap, _prov(case))


# --------------------------------------------------------------------------
def fig_A2(case, outdir):
    name = 'A2_apriori_dissipation_backscatter'
    if case.apriori is None:
        fig = S.gap_card(
            'A2  SGS dissipation and backscatter profiles',
            'eps_SGS(y) and its negative part eps^-_SGS = 0.5(eps - |eps|) '
            'at the wake stations. Needs the same spatial Pi accumulator as '
            'A1; the stored valid-pixel scalar <omega,Pi> is a single number '
            'per step, and the positive/negative split is not recorded.',
            'accumulate eps = -omega*Pi and the clipped negative part as '
            'running mean fields; the splitting convention is [KPC24] eq for '
            'eps^-_SGS, applied pixelwise before averaging.',
            'protocol 3.1, bullet 2')
        return S.save(fig, outdir, name, case, provenance=_prov(case))

    ap = case.apriori
    sts, yoD = ap['stations'], ap['y_over_D']
    rows = [('eps', r'$\overline{\varepsilon}_{\mathrm{SGS}}$',
             r'TOTAL,  $\varepsilon_{\rm SGS} = -\omega\Pi$'),
            ('eps_neg', r'$\overline{\varepsilon}^{\,-}_{\mathrm{SGS}}$',
             r'BACKSCATTER only,  $\varepsilon < 0$')]
    fig, axs = plt.subplots(2, len(sts), figsize=(3.9 * len(sts), 7.0),
                            sharey=True)
    # The backscatter row needs the sign split of eps = -omega*Pi taken
    # PIXELWISE BEFORE averaging; a run that only splits the sign of Pi
    # cannot supply it (the two differ wherever omega changes sign, i.e.
    # across the wake centreline). Such a run declares the gap rather
    # than substituting the Pi split (L010).
    eps_neg_gap = ap.get('eps_neg_gap') if any(
        ap['profiles'][a].get('eps_neg') is None for a in _arms(case)) else None
    for i, (key, tex, rowname) in enumerate(rows):
        axs[i, -1].text(1.035, 0.5, rowname, transform=axs[i, -1].transAxes,
                        rotation=270, ha='left', va='center', fontsize=9.0,
                        color='0.2')
        for j, sD in enumerate(sts):
            ax = axs[i, j]
            if key == 'eps_neg' and eps_neg_gap:
                ax.text(0.5, 0.5, 'DATA GAP\n' + r'$\varepsilon^-_{SGS}$'
                        + '\nsign split of $-\\omega\\Pi$\nnot accumulated',
                        ha='center', va='center', transform=ax.transAxes,
                        fontsize=8.5, color='#7a5c00',
                        bbox=dict(boxstyle='round,pad=0.5', fc='#f4f4f0',
                                  ec='#999999', ls='--'))
                ax.set_xticks([])
                if j == 0:
                    ax.set_ylabel(r'$(y - y_c)/D$')
                continue
            for a in _arms(case):
                q = ap['profiles'][a].get(key)
                if q is None:
                    continue
                _profile(ax, q[j], yoD, a)
            ax.axvline(0.0, color='0.7', lw=0.7)
            ax.set_ylim(-3, 3)
            # Sanaa: the reader could not tell why there are TWO panels per
            # station. Every panel now names its own station AND quantity;
            # the pair is (total dissipation, its backscatter part).
            ax.set_title(f'$x/D = {sD:g}$', fontsize=9.5)
            ax.set_xlabel(tex)
            if j == 0:
                ax.set_ylabel(r'$(y - y_c)/D$')
            ax.grid(alpha=0.25, lw=0.5)
    axs[0, 0].legend(loc='upper left')
    fig.suptitle('A priori SGS dissipation and backscatter', y=0.995)
    _subtitle(fig, r'columns = station $x/D$    |    TWO ROWS PER STATION: '
                   r'top = total $\overline{\varepsilon}_{\rm SGS}$, bottom = '
                   r'its negative (backscatter) part, the same quantity '
                   r'restricted to $\varepsilon < 0$', y=0.960)
    fig.tight_layout(rect=(0, 0.05, 0.975, 0.948))
    cap = (f"{S.population(ap['population'])}. Backscatter uses the "
           r"[KPC24] splitting $\varepsilon^- = \frac{1}{2}"
           r"(\varepsilon - |\varepsilon|)$ applied pixelwise BEFORE "
           "averaging. A model with a spurious backscatter peak in the "
           "shear layers is the [KPC24] a-posteriori failure signature."
           + (' BACKSCATTER ROW UNAVAILABLE ON THIS RUN: ' + eps_neg_gap
              if eps_neg_gap else ''))
    return S.save(fig, outdir, name, case, cap, _prov(case))


# --------------------------------------------------------------------------
def fig_A3(case, outdir):
    """Shear-layer sign diagnostic.  Real-data fallback: the run stores
    region-stratified Pi PROBES, so the reduced variant sign(<Pi>) per region
    with its sign robustness IS computable -- rendered instead of a bare gap,
    clearly labelled as the reduced form."""
    name = 'A3_shear_layer_sign_diagnostic'
    if case.apriori is not None:
        ap = case.apriori
        arms = _arms(case)
        sts = ap['stations']
        fig, axs = plt.subplots(1, 2, figsize=(13.0, 5.0),
                               gridspec_kw={'width_ratios': [1.35, 1]})
        ax = axs[0]
        yoD = ap['y_over_D']
        j = 0                       # formation station = the KPC24 diagnostic
        for a in arms:
            _profile(ax, ap['profiles'][a]['omPi'][j], yoD, a)
        ax.axvline(0.0, color='k', lw=0.9)
        ax.set_ylim(-2.2, 2.2)
        ax.set_xlabel(r'$\overline{\omega\,\Pi}$')
        ax.set_ylabel(r'$(y - y_c)/D$')
        ax.set_title(r'$x/D = %g$' % sts[j])
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(loc='upper left')
        # sign table over the two shear-layer lobes.  ROWS ARE THE ARMS
        # (Sanaa: fDNS / LES (no model) / Smagorinsky / LES-NNGP), columns
        # the two lobes.
        ax2 = axs[1]
        lobes = [(r'upper lobe' '\n' r'$0.2 < (y-y_c)/D < 1.2$',
                  (yoD > 0.2) & (yoD < 1.2)),
                 (r'lower lobe' '\n' r'$-1.2 < (y-y_c)/D < -0.2$',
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
        _subtitle(fig, r'SGS energy ($\overline{-\psi\Pi}$) and enstrophy '
                       r'($\overline{\omega\Pi}$) sign-flip analysis    |    '
                       r'left: $\overline{\omega\Pi}$ across the wake at one '
                       r'station    |    right: its lobe means, FLIP = sign '
                       r'opposite to fDNS', y=0.945)
        fig.tight_layout(rect=(0, 0.055, 1, 0.935))
        cap = (f"{S.population(ap['population'])}. "
               "Lobes are sign-coherent by construction and pre-registered "
               "(L005: never a ratio across a truth sign change). "
               "[KPC24]'s nFU variants flipped the shear-layer stress sign "
               "a priori and blew the shear layer a posteriori -- this panel "
               "is that predictor.")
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
    RL = {r: S.region_label(r, _bounds(case)) for r in (0, 1, 2)}
    RLT = RL          # table cells render mathtext too, so one form serves
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.0),
                            gridspec_kw={'width_ratios': [1.3, 1]})
    ax = axs[0]
    for rid in sorted(set(reg.tolist())):
        m = reg == rid
        mu = pr[:, m].mean(axis=1)
        ax.plot(t, mu, lw=1.0, label=f'{RL.get(rid, rid)}  '
                                     f'({int(m.sum())} probes)')
    ax.axhline(0.0, color='k', lw=0.8)
    ax.set_xlabel('$t$'); ax.set_ylabel(r'probe-mean $\Pi$')
    ax.set_title('region-stratified probe mean of the injected '
                 r'$\Pi$', fontsize=9.5)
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
                     S.fmt(integ / max(t[-1] - t[0], 1e-30), '+.4e'),
                     S.fmt(rob, '.3f'),
                     'ill-cond. (L005)' if (np.isfinite(rob)
                                                  and rob < 0.7) else 'ok',
                     f'{nbad}'])
    tb = ax2.table(cellText=cell,
                   colLabels=['region', 'n\nprobes',
                              r'time-avg $\Pi$' + '\n(trapz)',
                              'sign\nrobustness',
                              'verdict', 'non-finite\nrows'],
                   cellLoc='center', loc='center',
                   colWidths=[0.28, 0.09, 0.17, 0.14, 0.20, 0.12])
    tb.auto_set_font_size(False); tb.set_fontsize(7.6); tb.scale(1, 2.4)
    for (i, j), c in tb.get_celld().items():
        c.set_linewidth(0.5)
        if i == 0:
            c.set_text_props(fontweight='bold'); c.set_facecolor('#e8e8e8')
    ax2.set_title('sign robustness per region (>= 0.9 = structure, '
                  '0.5 = noise)', fontsize=9.5)
    fig.suptitle('Shear-layer sign diagnostic  -- REDUCED VARIANT '
                 r'(sign of $\Pi$ itself, region probes)', y=0.99,
                 fontsize=11)
    _subtitle(fig, r'SGS energy ($-\psi\Pi$) and enstrophy ($\omega\Pi$) '
                   r'sign-flip analysis -- this run stores no spatial '
                   r'$\omega\Pi$ field, so the probe-level sign of $\Pi$ '
                   r'itself is shown instead', y=0.945)
    fig.tight_layout(rect=(0, 0.055, 1, 0.930))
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
    prov = _prov(case)
    if case.apriori is not None:
        ap = case.apriori
        keys = [0, 1, 2, 'all']
        cols = S.region_labels(_bounds(case)) + [S.ALL_REGIONS_LABEL]
        arms = _arms(case, include_truth=False)
        rows = [[S.label_for('truth') + ' (self)'] + ['1.000'] * len(keys)]
        for a in arms:
            rows.append([S.label_for(a)]
                        + [S.fmt(ap['rho'][a][r], '.3f') for r in keys])
        fig = S.table_figure(['model'] + cols, rows,
                             r'A priori correlation $\rho(\Pi, \hat{\Pi})$ '
                             r'per domain region',
                             subtitle=r'regions are the intervals of '
                                      r'$(x - x_c)/D$ this run itself uses; '
                                      r'layout after [PC21]')
        cap = (S.population(ap['population']) + '. rho computed over the '
               'population of each region on the time-mean fields. n/a = the '
               'model injects an identically zero field (correlation '
               'undefined, not zero) -- L016: never formatted as a number.')
        return S.save(fig, outdir, name, case, cap, prov)

    # ---- true-closure arm: rho is degenerate BY CONSTRUCTION --------------
    ref = case.meta['ref_arm']
    p = case.arms[ref].prog
    rel0 = float(p['rel'][0]) if 'rel' in p else np.nan
    corr0 = float(p['corr'][0]) if 'corr' in p else np.nan
    cols = S.region_labels(_bounds(case)) + [S.ALL_REGIONS_LABEL]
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
        subtitle=r'[PC21] layout; regions are the intervals of $(x - x_c)/D$ '
                 r'this run itself uses. This run is the true-closure CEILING '
                 r'arm: it injects the target itself, so it carries no '
                 r'measurable $\rho$ and the model rows are still to be '
                 r'filled.')
    cap = ('The verification arm of this run is NOT tabulated as a model '
           'row (G3: the paper arm set is fDNS / LES (no model) / '
           'Smagorinsky / LES-NNGP). It injects exactly '
           'filter(RHS_fine) - RHS_coarse, i.e. its Pi_pred is the '
           'definition of Pi_true, so its rho would be 1 identically and is '
           'not a measurement. The meaningful certification '
           'number for this arm is the closed-loop reproduction at step 0: '
           f'rel = {S.fmt(rel0, ".3e")}, corr = {S.fmt(corr0, ".12f")} '
           '(progress.csv row 0) -- machine precision, which is what "the '
           'rig reproduced the loop at 4.3e-16" refers to. '
           + S.population('valid pixels (metric definition, metrics.py)'))
    return S.save(fig, outdir, name, case, cap, prov)


# --------------------------------------------------------------------------
def fig_A5(case, outdir):
    name = 'A5_pi_predicted_vs_true_scatter'
    if case.apriori is None:
        ref = case.meta['ref_arm']
        p = case.arms[ref].prog
        rel0 = float(p['rel'][0]) if 'rel' in p else np.nan
        fig = S.gap_card(
            'A5  predicted-vs-true 1:1 scatter for Pi',
            'per-pixel pairs (Pi_true, Pi_pred). No Pi field is stored '
            '(scalars + 24 probes + shell spectrum only). For the '
            'true-closure arm the scatter is also DEGENERATE: Pi_pred is '
            'Pi_true by construction, so every point would sit exactly on '
            f'the 1:1 line -- certified instead by rel = {S.fmt(rel0, ".3e")} '
            'at step 0.',
            # Sanaa: the phrase "valid pixel" appears nowhere on A5. The
            # population is recorded in the metadata and the manifest.
            'an NN a-priori evaluation writing (Pi_true, Pi_pred) pairs for '
            'a set of held-out frames; the figure then renders with the '
            '[SM23] convention (black 1:1 line, one panel per model).',
            'protocol 3.1, bullet 5')
        return S.save(fig, outdir, name, case, provenance=_prov(case))

    ap = case.apriori
    arms = _arms(case, include_truth=False)
    fig, axs = plt.subplots(1, len(arms), figsize=(3.1 * len(arms), 3.5),
                            sharex=True, sharey=True)
    axs = np.atleast_1d(axs)
    lim = np.percentile(np.abs(ap['scatter']['truth'][0]), 99.7)
    for ax, a in zip(axs, arms):
        xt, xp = ap['scatter'][a]
        ax.plot(xt, xp, '.', ms=1.2, alpha=0.28,
                color=S.PALETTE.get(a, 'tab:gray'), rasterized=True)
        ax.plot([-lim, lim], [-lim, lim], 'k-', lw=1.0)   # SM23: black 1:1
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_aspect('equal')
        r = ap['rho'][a]['all']
        ax.set_title(f"{S.label_for(a)}\n" + r'$\rho$ = ' + S.fmt(r, '.3f'),
                     fontsize=9)
        ax.set_xlabel(r'$\Pi$')
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel(r'$\hat{\Pi}$')
    fig.suptitle(r'Predicted vs true SGS forcing, $\hat{\Pi}$ against $\Pi$',
                 y=0.99)
    _subtitle(fig, 'one panel per model; black line is 1:1; '
                   r'$\rho$ is the correlation over the whole domain',
              y=0.915)
    fig.tight_layout(rect=(0, 0.075, 1, 0.895))
    cap = (S.population(ap['population']) + '. Convention from [SM23] figs '
           '2-3: black 1:1 line, one panel per model, every sampled grid '
           'point plotted (6000-pixel random subsample, drawn once with a '
           'fixed seed). Points are rasterised; axes are equal-aspect so the '
           '1:1 line is at 45 degrees.')
    return S.save(fig, outdir, name, case, cap, _prov(case))


# --------------------------------------------------------------------------
def fig_A6(case, outdir):
    """Transfer spectra.  Real-data fallback: the run stores the Pi SHELL
    spectrum, which is |Pi_hat|^2 -- not the cross-spectrum Re<omega* Pi>.
    The available quantity is plotted, the missing one is named."""
    name = 'A6_transfer_spectra_TZ_TE'
    prov = _prov(case)
    if case.apriori is not None:
        ap = case.apriori
        k = np.asarray(ap['transfer']['k'])
        kmax = case.Nc // 2
        sel = (k >= 1) & (k <= kmax)
        arms = _arms(case)
        fig, axs = plt.subplots(2, 2, figsize=(13.0, 8.4),
                                gridspec_kw={'width_ratios': [1.5, 1]})
        lts = []
        for i, (q, tex) in enumerate([('T_Z', r'$T_Z(k)$'),
                                      ('T_E', r'$T_E(k)$')]):
            ax = axs[i, 0]
            tru = ap['transfer']['truth'][q][sel]
            # LOG-LOG (Sanaa 2026-08-05, supersedes the old linear-x/symlog-y
            # rule; PLOT_CONVENTIONS.md updated in the same commit). A log
            # axis has no sign, so |T| is the curve and the SIGN is the
            # marker: filled ^ where T > 0, open v where T < 0. The bands
            # where TRUTH is negative are shaded, so the sign structure of
            # the reference reads at a glance across all arms.
            mev = max(1, int(np.sum(sel) / 28))
            ndrop, flat = 0, []
            for a in arms:
                y = ap['transfer'][a][q][sel]
                nd = S.loglog_signed(ax, k[sel], y, a, marker_every=mev)
                ndrop += nd
                if nd >= int(np.sum(sel)):
                    flat.append(S.label_for(a))
            lobes_t = _sign_lobes(k[sel], tru)
            neg = [(lo, hi) for (lo, hi, sgn, _s) in lobes_t if sgn < 0]
            if len(lobes_t) > 1:
                for lo, hi in neg:
                    ax.axvspan(lo, hi, color='0.85', alpha=0.5, zorder=0)
            elif neg:
                # a single lobe spanning everything would shade the whole
                # panel and say nothing -- state it instead
                ax.text(0.015, 0.03, f'fDNS {tex} < 0 at every ring shown',
                        transform=ax.transAxes, fontsize=8, color='0.35')
            if flat:
                ax.text(0.015, 0.10, ', '.join(flat)
                        + r': $T \equiv 0$, not representable on a log axis',
                        transform=ax.transAxes, fontsize=8, color='0.35')
            lts.append(f'{q}: log-log on |T|, sign as marker; {ndrop} '
                       'points with T = 0 or non-finite are absent from the '
                       'curves (log axis, never silently zero-filled)')
            ax.set_xlim(max(k[sel][0], 1), kmax)
            ax.set_ylabel('$|$' + tex + '$|$')
            ax.grid(alpha=0.25, lw=0.5, which='both')
            if i == 1:
                ax.set_xlabel(S.kphys_label(case.L_dom))
            ax.set_title(('enstrophy' if q == 'T_Z' else 'energy')
                         + ' transfer spectrum', fontsize=9.5)
            if i == 0:
                ax.legend(handles=S.legend_handles(arms)
                          + S.sign_marker_handles(), ncol=2, fontsize=8)
            # ---- sign-coherent lobe ratios (L005) ----
            axr = axs[i, 1]
            axr.axis('off')
            lobes = _sign_lobes(k[sel], tru)
            cell = []
            for (lo, hi, sgn, share) in lobes:
                m = (k[sel] >= lo) & (k[sel] <= hi)
                tsum = float(np.sum(tru[m]))
                # 'pos'/'neg', never '+'/'-': a bare '-' is the placeholder
                # this suite uses for a value that does not exist.
                row = [f'{lo}-{hi}', 'pos' if sgn > 0 else 'neg',
                       f'{100 * share:.1f}%']
                for a in arms[1:]:
                    asum = float(np.sum(ap['transfer'][a][q][sel][m]))
                    row.append(S.fmt(asum / tsum if abs(tsum) > 0 else np.nan,
                                     '.3f'))
                cell.append(row)
            n_arm_c = max(len(arms) - 1, 1)
            colw = [0.10, 0.10, 0.10] + [(1.0 - 0.30) / n_arm_c] * n_arm_c
            tb = axr.table(cellText=cell,
                           colLabels=['ring\nband', 'fDNS\nsign',
                                      'fDNS\nshare']
                                     + [S.label_for(a) for a in arms[1:]],
                           cellLoc='center', loc='center', colWidths=colw)
            tb.auto_set_font_size(False); tb.set_fontsize(7.4)
            tb.scale(1, 2.1)
            for (ii, jj), c in tb.get_celld().items():
                c.set_linewidth(0.5)
                if ii == 0:
                    c.set_text_props(fontweight='bold')
                    c.set_facecolor('#e8e8e8')
            axr.set_title(f'{tex} ratio to fDNS, SIGN-COHERENT lobes only '
                          '(L005)', fontsize=9)
        fig.suptitle('A priori transfer spectra and lobe ratios', y=0.99)
        _subtitle(fig, r'log-log on $|T(k)|$; the SIGN is the marker: filled '
                       r'up-triangle where $T > 0$ (into the ring), open '
                       r'down-triangle where $T < 0$; shaded $k$-bands are '
                       r'where fDNS itself is negative', y=0.955)
        fig.tight_layout(rect=(0, 0.055, 1, 0.945))
        cap = (S.population('valid-masked (m x field before the FFT)') + '. '
               + S.WINDOWING + '. ' + '; '.join(lts) + '. '
               r'$T_Z(k) = \mathrm{Re}\langle\hat\omega^*\hat\Pi\rangle$ '
               'ring-summed; '
               r'$T_E(k) = T_Z(k)/k_{\rm phys}^2 = '
               r'-\mathrm{Re}\langle\hat\psi^*\hat\Pi\rangle$ '
               '(L019: PHYSICAL k in the division, never the ring index). '
               'Ratios are reported only on pre-registered sign-coherent '
               'lobes carrying >= 5% of |truth| (L005: a band-sum ratio '
               'across a truth sign change is uninterpretable).')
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
    ax.loglog(k[sel], Sbar[sel], color=S.PALETTE[ref], lw=1.3,
              label=r'$S_\Pi(k)$, time-avg (trapz)')
    kd = (case.meta.get('band_convention') or {}).get('k_dealias')
    if kd:
        ax.axvline(float(kd), color='0.4', ls=':', lw=1.0,
                   label=f'dealias cut $k$ = {float(kd):.1f}')
    ax.axvline(case.Nc // 2, color='0.7', ls='--', lw=0.9,
               label=f'Nyquist ring {case.Nc // 2}')
    ax.set_xlabel(S.kphys_label(case.L_dom))
    ax.set_ylabel(r'$S_\Pi(k) = \sum_{ring}|\hat\Pi|^2$')
    ax.set_title(r'shell spectrum of the injected $\Pi$', fontsize=9.5)
    ax.grid(alpha=0.25, lw=0.5, which='both'); ax.legend(fontsize=8)
    ax2 = axs[1]; ax2.axis('off')
    ax2.text(0.02, 0.97, 'WHAT IS MISSING', fontsize=11, fontweight='bold',
             va='top', color='#7a5c00')
    ax2.text(0.02, 0.88, '\n'.join([
        r'The protocol asks for the CROSS spectra',
        r'   T_Z(k) = Re< omega* . Pi >   and   T_E(k) = T_Z(k)/k_phys^2 .',
        '',
        'This run records only the AUTO spectrum |Pi_hat|^2 per ring',
        '(pi_timeseries.npz: spec_every10, every 10th step).',
        'An auto spectrum has no sign, so neither the direction of',
        'transfer nor the lobe decomposition (L005) can be formed',
        'from it. The left panel is therefore the closest available',
        'quantity, NOT T_Z.',
        '',
        'SUPPLIED BY: accumulating the two ring-summed cross terms',
        'Re(conj(omega_hat) * Pi_hat) and -Re(conj(psi_hat) * Pi_hat)',
        'next to the existing spec_every10 line -- same FFT, two more',
        'bincounts, no extra transform.',
        '',
        'POPULATION WARNING: spec_every10 is computed on the RAW Pi',
        'field, fft2(p0), with NO valid mask -- unlike s_E / s_Z which',
        'are valid-zeroed. The two spectra in this suite therefore sit',
        'on DIFFERENT populations and must not be divided by each other.',
    ]), fontsize=8.6, va='top', family='monospace')
    fig.suptitle('Transfer spectra -- PARTIAL (auto spectrum only)', y=0.99)
    _subtitle(fig, r'log-log, as every spectrum in this suite; the injected '
                   r'$\Pi$ auto-spectrum is positive by construction, so no '
                   r'sign encoding is needed here', y=0.945)
    fig.tight_layout(rect=(0, 0.055, 1, 0.935))
    cap = (S.population('FULL coarse field -- spec_every10 is an UNMASKED '
                        'fft2, in contrast to the valid-masked E(k), Z(k) '
                        'of figure B7') + '. ' + S.TIME_INTEGRAL +
           f'. Non-finite entries encountered: {nbad} (zero-filled for the '
           'integral, count reported per L016). Unnormalised fft2, so levels '
           'carry the run pipeline units and are never compared against the '
           "forward-normalised pipeline (PLOT_CONVENTIONS 'UNITS ACROSS "
           "PIPELINES').")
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
            'the a-priori profile battery re-evaluated with N(0, sigma^2) '
            'added to the model INPUTS. Structurally inapplicable to this '
            'run: the true-closure arm has no learned model and no inputs '
            'to perturb -- its injection is an exact algebraic identity.',
            'run the NN a-priori evaluation at sigma/|input|_rms = 0, 0.05, '
            '0.10 and re-emit A1; [KPC24] fig 7 + eq 4.1 convention.',
            'protocol 3.1, bullet 7')
        return S.save(fig, outdir, name, case, provenance=_prov(case))

    ap = case.apriori
    sts, yoD = ap['stations'], ap['y_over_D']
    levels = ap['noise_levels']
    models = list(ap['noise'][levels[0]].keys())
    fig, axs = plt.subplots(len(models), len(sts),
                            figsize=(3.6 * len(sts), 3.3 * len(models)),
                            sharey=True)
    axs = np.atleast_2d(axs)
    for i, a in enumerate(models):
        for j, sD in enumerate(sts):
            ax = axs[i, j]
            _profile(ax, ap['profiles']['truth']['Pi'][j], yoD, 'truth')
            for li, s in enumerate(levels):
                ax.plot(ap['noise'][s][a][j], yoD,
                        color=S.PALETTE.get(a, 'tab:gray'),
                        lw=1.2, alpha=1.0 - 0.28 * li,
                        ls=['-', '--', ':'][li % 3],
                        label=rf'$\sigma$ = {s:g}')
            ax.set_ylim(-3, 3); ax.grid(alpha=0.25, lw=0.5)
            if i == 0:
                ax.set_title(f'$x/D = {sD:g}$')
            if i == len(models) - 1:
                ax.set_xlabel(r'$\overline{\Pi}$')
            if j == 0:
                ax.set_ylabel(f'{S.label_for(a)}\n' + r'$(y - y_c)/D$')
    axs[0, 0].legend(loc='upper left', fontsize=7.5)
    fig.suptitle('A priori robustness to input noise', y=0.995)
    _subtitle(fig, r'each panel: $\overline{\Pi}$ across the wake at one '
                   r'station    |    columns = station $x/D$    |    rows = '
                   r'model (named at the left)    |    line style = input '
                   r'noise level $\sigma$', y=0.960)
    fig.tight_layout(rect=(0, 0.05, 1, 0.948))
    cap = (S.population(ap['population']) + '. Noise added to the model '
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
            'inapplicable to a true-closure rollout: nothing was trained.',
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
    axs[1].set_ylabel('loss')
    jb = int(np.argmin(tr['val_loss']))
    for ax in axs:
        ax.axvline(tr['epoch'][jb], color='0.5', ls=':', lw=1.0)
        ax.set_xlabel('epoch'); ax.grid(alpha=0.25, lw=0.5); ax.legend()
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
