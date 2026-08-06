"""pp_timeresolved.py -- protocol section 3.3, the A POSTERIORI
pointwise/time-resolved battery (bounded horizon; our twin-normalised
framing).

C1  normalised L2(t) error vs truth, twin overlaid   [KSVM24 + our twin]
C2  single-probe time series                         [KSVM24]
C3  corr(t) full-band, band-resolved, anomaly        [ours -- verification]
C4  C_D(t), C_L(t) traces and the C_L spectrum       [appendix/diagnostic]
C5  pre-registered expectation register              [ours]

FRAMING RULE the protocol is explicit about: no reference paper reports
corr(t), so these are presented as VERIFICATION / predictability diagnostics,
not as model-quality scores.  The twin is what makes them readable: it is the
same solver started from an O(1e-8) perturbation, so it measures how much of
the divergence is intrinsic to the flow rather than caused by the closure.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

import pp_style as S
import pp_posteriori as PO

TWINS = ('twin', 'twin_coarse')


def _prov(case):
    # G6: the canvas strip is paper form; the run label and metric version
    # are recorded in the manifest by pp_style.save (full_provenance).
    return S.provenance_line(case)


def _tracked(case):
    return [a for a in ('none', 'smag', 'raw', 'ylp75', 'nn')
            if a in case.arms and case.arms[a].prog]


def _twins(case):
    return [a for a in TWINS if a in case.arms and case.arms[a].prog]


def _tau(case, t):
    T = float(case.meta.get('T_shed') or np.nan)
    t0 = float(np.asarray(t)[0])
    return (np.asarray(t) - t0) / T if np.isfinite(T) else np.asarray(t) - t0


def _steps_note(case, arm):
    p = case.arms[arm].prog
    st = p.get('step')
    n = case.meta.get('n_steps')
    if st is None or n is None:
        return 'at last sampled row'
    return S.at_step_label(st[-1], n)


# ==========================================================================
def fig_C1(case, outdir):
    name = 'C1_normalised_L2_error_timeseries'
    arms = _tracked(case)
    tw = _twins(case)
    fig, axs = plt.subplots(1, 3, figsize=(17.5, 4.8),
                            gridspec_kw={'width_ratios': [1.2, 1.2, 1]})
    ax = axs[0]
    for a in arms:
        p = case.arms[a].prog
        g, _ = S.guard(p['rel'])
        ax.semilogy(_tau(case, p['t']), g, **S.style_for(a))
    for w in tw:
        p = case.arms[w].prog
        g, _ = S.guard(p['rel'])
        ax.semilogy(_tau(case, p['t']), g, color=S.PALETTE[w], lw=1.1,
                    ls=':', label=S.label_for(w))
    ax.set_xlabel(r'$(t - t_0) \, / \, T_{\rm shed}$')
    ax.set_ylabel(r'normalised $L_2$ error vs filtered truth')
    ax.grid(alpha=0.25, lw=0.5, which='both')
    ax.legend(handles=S.legend_handles(arms)
              + [plt.Line2D([], [], color=S.PALETTE[w], ls=':', lw=1.1,
                            label=S.label_for(w)) for w in tw],
              fontsize=8, ncol=2)
    ax.set_title(r'$\mathcal{E}_2(t)$, every model, against the '
                 r'intrinsic-predictability '
                 'yardstick', fontsize=9.5)
    # training extent marker (KSVM24 convention) when a trained arm exists
    ext = case.meta.get('training_extent_tau')
    if ext:
        ax.axvspan(0, float(ext), color='0.9', zorder=0)
        ax.text(float(ext), ax.get_ylim()[1], ' training horizon',
                va='top', fontsize=8, color='0.35')
    # ---- band-resolved L2 for the reference arm (the honest headline) ----
    axb = axs[1]
    ref = case.meta['ref_arm'] if case.meta['ref_arm'] in arms else arms[0]
    p = case.arms[ref].prog
    bands = [('k25', r'$k \leq 25$'), ('k100', r'$k \leq 100$'),
             ('k100_240', r'$100 < k \leq 240$'),
             ('k240_nyq', r'$240 < k \leq k_{\rm Nyq}$')]
    cols = ['tab:blue', 'tab:green', 'tab:orange', 'tab:red']
    shares = {}
    for (b, tex), col in zip(bands, cols):
        if f'rel_{b}' not in p:
            continue
        g, _ = S.guard(p[f'rel_{b}'])
        fr = float(np.nanmedian(p.get(f'bandfrac_{b}', np.array([np.nan]))))
        shares[b] = fr
        axb.semilogy(_tau(case, p['t']), g, color=col, lw=1.2,
                     label=f'{tex}  ({S.fmt(100 * fr, ".1f")}% of $Z$)')
    gfull, _ = S.guard(p['rel'])
    axb.semilogy(_tau(case, p['t']), gfull, color='k', lw=1.6,
                 label='full band')
    axb.axhline(1.0, color='0.5', ls=':', lw=0.9)
    axb.set_xlabel(r'$(t - t_0) \, / \, T_{\rm shed}$')
    axb.set_ylabel(r'normalised $L_2$ error')
    axb.set_title(f'band-resolved, {S.label_for(ref)}: the full-band number '
                  'is set by\nbands carrying almost no enstrophy',
                  fontsize=9.2)
    axb.grid(alpha=0.25, lw=0.5, which='both')
    axb.legend(fontsize=7.6)
    ax2 = axs[2]
    if tw:
        pt = case.arms[tw[0]].prog
        gt, _ = S.guard(pt['rel'])
        for a in arms:
            p = case.arms[a].prog
            g, _ = S.guard(p['rel'])
            twin_i = np.interp(p['t'], pt['t'], gt.filled(np.nan))
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(np.isfinite(twin_i) & (twin_i > 0),
                                 g.filled(np.nan) / twin_i, np.nan)
            ax2.semilogy(_tau(case, p['t']), ratio, **S.style_for(a))
        ax2.axhline(1.0, color='k', ls='--', lw=0.9)
        ax2.set_ylabel(r'$L_2^{\rm arm} \, / \, L_2^{\rm twin}$')
        ax2.set_xlabel(r'$(t - t_0) \, / \, T_{\rm shed}$')
        ax2.set_title('normalised by the intrinsic pair: 1 = the error is '
                      'entirely intrinsic '
                      'to the flow', fontsize=9.5)
        ax2.grid(alpha=0.25, lw=0.5, which='both')
    else:
        ax2.axis('off')
        ax2.text(0.5, 0.5, 'no intrinsic-pair run supplied\n(the '
                 'intrinsic-pair overlay is mandatory in\nevery '
                 'time-resolved figure -- protocol 3.3)',
                 ha='center', va='center', fontsize=10, color='#7a5c00',
                 bbox=dict(boxstyle='round,pad=0.6', fc='#f4f4f0',
                           ec='#999999', ls='--'))
    fig.suptitle(r'C1  normalised $L_2(t)$ tracking error', y=0.99)
    fig.tight_layout(rect=(0, 0.26, 1, 0.94))
    ends = '; '.join(
        f'{S.label_for(a)} '
        f"{S.fmt(case.arms[a].prog['rel'][-1], '.3e')} "
        f'({_steps_note(case, a)})' for a in arms + tw)
    cap = (S.population('valid-masked field difference; the metric is the '
                        "run's own rel definition (single-source metrics "
                        f"module, metric_version "
                        f"{case.meta.get('metric_version')})") +
           '. [KSVM24] plot normalised L2(t) against truth with the training '
           'extent marked; the twin curves are OUR addition and are the '
           'reason the left panel is readable -- they are the same solver '
           'restarted from an O(1e-8) perturbation, so they bound how much '
           'divergence is intrinsic. Values quoted at the last row are '
           'labelled with their step, never called "final" unless they sit '
           'at the true end state (L016). End values: ' + ends + '. '
           'READ THE MIDDLE PANEL BEFORE THE LEFT ONE: the full-band L2 is a '
           'sum over rings, so it is set by whichever band is worst, not by '
           'whichever band matters. Each band curve carries its share of the '
           'enstrophy in its legend entry, so a large error in a band holding '
           'a fraction of a percent is never mistaken for a large error in '
           'the flow (L005: a band number is not read without its share).')
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # time-resolved, not an average


# ==========================================================================
def _fig_C2_velocity(case, outdir, name, vp):
    """C2 full variant: u(t), v(t) at fixed probes, arm overlaid on truth.

    Probe u is the TOTAL velocity (u_rot + U_inf) per the rig's stated
    velocity convention -- the free stream is IN these traces, unlike the
    moment maps, which are rotational. Stated because a reader comparing
    a probe mean against a profile plot would otherwise see a constant
    offset and call it a bug."""
    t = np.asarray(vp['t'], dtype=float)
    xD = np.asarray(vp['xD'], dtype=float)
    yD = np.asarray(vp['yD'], dtype=float)
    # three representative probes: near wake centreline, shear layer, far
    want = [(1.0, 0.0), (3.0, 1.0), (8.0, 0.0)]
    picks = []
    for wx, wy in want:
        d = (xD - wx) ** 2 + (yD - wy) ** 2
        if d.size:
            picks.append(int(np.argmin(d)))
    picks = sorted(set(picks))
    chans = [('u', r"$u$"), ('v', r"$v$")]
    fig, axs = plt.subplots(len(picks), len(chans),
                            figsize=(7.2 * len(chans), 2.6 * len(picks)),
                            sharex=True, squeeze=False)
    for i, ip in enumerate(picks):
        for j, (ch, tex) in enumerate(chans):
            ax = axs[i][j]
            for tag, style in (('truth', dict(color='k', lw=1.1, ls='--')),
                               ('arm', dict(color=S.PALETTE.get('raw',
                                                                'tab:blue'),
                                            lw=0.9))):
                key = f'{tag}_{ch}'
                if key not in vp:
                    continue
                y = np.asarray(vp[key], dtype=float)[:, ip]
                g, _ = S.guard(y)                      # L016
                ax.plot(t, g, label=(S.label_for('truth') if tag == 'truth'
                                     else S.label_for('raw')), **style)
            ax.grid(alpha=0.25, lw=0.5)
            if i == 0:
                ax.set_title(tex, fontsize=10)
            if j == 0:
                ax.set_ylabel(f'$(x-x_c)/D$={xD[ip]:.1f}\n'
                              f'$(y-y_c)/D$={yD[ip]:.1f}', fontsize=8.5)
    axs[0][0].legend(fontsize=8)
    for j in range(len(chans)):
        axs[-1][j].set_xlabel('$t$')
    fig.suptitle('C2  velocity probe time series', y=0.995)
    fig.tight_layout(rect=(0, 0.08, 1, 0.965))
    ntab = len(vp['table'])
    cap = (S.population(f'{ntab} fixed probes, each ASSERTED inside the '
                        'valid mask at record time; any requested probe '
                        'that landed outside was dropped and is absent '
                        'from the table rather than moved') +
           '. Probe velocity is TOTAL (u_rot + U_inf(t)); the time-mean '
           'moment maps used by B2/B3/B4 are ROTATIONAL, so a probe mean '
           'and a profile differ by U_inf by construction, not by error. '
           'Recorded every 2 steps (no metric-cadence subsampling), which '
           'is why these are denser than C1/C3. Truth = black dashed '
           'throughout, per protocol 3.0.')
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # time-resolved, not an average


def fig_C2(case, outdir):
    """Single-probe time series.  The protocol asks for u(t) at 2-3 fixed
    probes; this run records Pi at 24 region-stratified probes instead, which
    is plotted with the gap named."""
    name = 'C2_probe_timeseries'
    ref = case.meta['ref_arm']
    pi = case.arms[ref].pi

    # ---- FULL VARIANT: velocity probes (u, v, omega) at fixed stations,
    # arm vs truth. This is what protocol 3.3 bullet 2 actually asks for;
    # it needs the S19/S20 probe recorder (metric v4 rigs). Probes that
    # landed outside the valid mask were DROPPED at record time and are
    # absent from the table -- never silently relocated -- so the panel
    # count states the coverage.
    vp = getattr(case, 'probes', None) or {}
    if vp.get('table') and any(k.startswith('truth_') for k in vp):
        return _fig_C2_velocity(case, outdir, name, vp)

    if not pi or 'probes' not in pi:
        fig = S.gap_card(
            'C2  single-probe time series',
            'u(t) at 2-3 fixed probes (wake centreline x/D ~ 2, shear layer, '
            'far wake), all models overlaid against truth.',
            'a probe recorder in the rollout harness writing u, v, omega at '
            'a handful of fixed (y, x) each step -- already on the protocol '
            "open-items list; [KSVM24]'s convention is one worst-baseline "
            'probe location.', 'protocol 3.3, bullet 2')
        return S.save(fig, outdir, name, case, provenance=_prov(case))

    REG = {0: 'formation region', 1: 'near-wake column', 2: 'far field'}
    reg = np.asarray(pi['probe_region'], dtype=int)
    iy = np.asarray(pi['probe_iy'], dtype=int)
    ix = np.asarray(pi['probe_ix'], dtype=int)
    picks = [int(np.flatnonzero(reg == r)[0]) for r in sorted(set(reg))]
    arms = [a for a in ('raw', 'ylp75', 'nn', 'smag')
            if a in case.arms and case.arms[a].pi]
    fig, axs = plt.subplots(len(picks), 1, figsize=(12.5, 2.7 * len(picks)),
                            sharex=True)
    axs = np.atleast_1d(axs)
    for ax, ip in zip(axs, picks):
        for a in arms:
            sc = np.asarray(case.arms[a].pi['scal'], dtype=float)
            pr = np.asarray(case.arms[a].pi['probes'], dtype=float)
            g, _ = S.guard(pr[:, ip])
            ax.plot(sc[:, 0], g, color=S.PALETTE.get(a, 'gray'), lw=0.8,
                    label=S.label_for(a))
        xo = (ix[ip] + 0.5) * case.dx
        yo = (iy[ip] + 0.5) * case.dy
        ax.set_ylabel(r'$\Pi$')
        ax.set_title(f'{REG.get(int(reg[ip]), reg[ip])}  --  probe at '
                     f'$(x - x_c)/D$ = {(xo - case.x_c) / case.D:.2f}, '
                     f'$(y - y_c)/D$ = {(yo - case.y_c) / case.D:.2f}',
                     fontsize=9.3)
        ax.grid(alpha=0.25, lw=0.5)
        ax.axhline(0.0, color='0.6', lw=0.7)
    axs[0].legend(fontsize=8, ncol=len(arms))
    axs[-1].set_xlabel('$t$')
    fig.suptitle('C2  single-probe time series  -- REDUCED VARIANT '
                 r'(injected $\Pi$, not $u$)', y=0.995)
    fig.tight_layout(rect=(0, 0.09, 1, 0.965))
    cap = ('REDUCED VARIANT. ' +
           S.population('probes are placed only on (region & valid) pixels, '
                        '8 per region, at fixed indices for the whole run') +
           '. The protocol asks for u(t); the rollout harness records the '
           'injected Pi at 24 region-stratified probes and no velocity '
           'probe, so this is the available form -- the u(t) probe remains a '
           'declared gap and a protocol open item. Every step is recorded '
           '(no metric-cadence subsampling), which is why these curves are '
           'denser than C1/C3.')
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # time-resolved, not an average


# ==========================================================================
def _no_prog_gap(case, outdir, name, title, what, item):
    """Shared guard: figures built from per-step metric COLUMNS cannot
    render on a run that records only a relative error. Declared, never
    approximated from a different quantity (L010)."""
    fig = S.gap_card(title, what,
                     'emit the ml_closure/metrics.metric_row columns from '
                     'the rig loop into progress.csv; the metric '
                     'definitions already exist, only the caller is '
                     'missing.', item)
    return S.save(fig, outdir, name, case, provenance=_prov(case))


def fig_C3(case, outdir):
    name = 'C3_correlation_timeseries_banded'
    if not any('corr' in case.arms[a].prog for a in case.arms):
        return _no_prog_gap(
            case, outdir, 'C3_correlation_timeseries_banded',
            'C3  corr(t): full-band, band-resolved, anomaly',
            'the per-step corr/rel metric columns that metrics.metric_row emits to progress.csv. This run records a scalar relative error only, so neither the correlation history nor its banded decomposition exists.',
            'protocol 3.3, bullet 3')
    arms = _tracked(case)
    tw = _twins(case)
    bands = [('k25', r'$k \leq 25$'), ('k50', r'$k \leq 50$'),
             ('k100', r'$k \leq 100$'), ('k100_240', r'$100 < k \leq 240$'),
             ('k240_nyq', r'$240 < k \leq k_{\rm Nyq}$')]
    bands = [(b, tex) for b, tex in bands
             if f'corr_{b}' in case.arms[arms[0]].prog]
    fig, axs = plt.subplots(2, 3, figsize=(16.0, 8.0))
    ax = axs[0, 0]
    for a in arms:
        p = case.arms[a].prog
        g, _ = S.guard(p['corr'])
        ax.plot(_tau(case, p['t']), g, **S.style_for(a))
    for w in tw:
        p = case.arms[w].prog
        g, _ = S.guard(p['corr'])
        ax.plot(_tau(case, p['t']), g, color=S.PALETTE[w], ls=':', lw=1.1,
                label=S.label_for(w))
    ax.set_ylim(-0.15, 1.05)
    ax.set_ylabel(r'corr$(t)$, full band')
    ax.set_title(r'full-band $\rho(t)$ with the intrinsic-pair yardstick',
                 fontsize=9.5)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(handles=S.legend_handles(arms)
              + [plt.Line2D([], [], color=S.PALETTE[w], ls=':', lw=1.1,
                            label=S.label_for(w)) for w in tw],
              fontsize=7.6, ncol=2)
    ax1 = axs[0, 1]
    for a in arms:
        p = case.arms[a].prog
        if 'corr_anom' not in p:
            continue
        g, _ = S.guard(p['corr'] - p['corr_anom'])
        ax1.plot(_tau(case, p['t']), g, **S.style_for(a))
    ax1.axhline(0.0, color='k', lw=0.8)
    ax1.set_ylabel(r'corr $-$ corr$_{\rm anomaly}$')
    ax1.set_title('mean-field contribution: full-band minus '
                  'centred (anomaly) correlation', fontsize=9.5)
    ax1.grid(alpha=0.25, lw=0.5)
    slots = [axs[0, 2], axs[1, 0], axs[1, 1], axs[1, 2]]
    for slot, (b, tex) in zip(slots, bands[:len(slots)]):
        for a in arms:
            p = case.arms[a].prog
            g, _ = S.guard(p[f'corr_{b}'])
            slot.plot(_tau(case, p['t']), g, **S.style_for(a))
        frac = np.nanmedian(case.arms[arms[0]].prog.get(
            f'bandfrac_{b}', np.array([np.nan])))
        slot.set_ylim(-0.6, 1.05)
        slot.axhline(0.0, color='0.6', lw=0.7)
        slot.set_title(f'{tex}   (band holds '
                       f'{S.fmt(100 * frac, ".1f")}% of the enstrophy)',
                       fontsize=9.3)
        slot.set_ylabel('corr')
        slot.grid(alpha=0.25, lw=0.5)
    for a_ in axs.ravel():
        a_.set_xlabel(r'$(t - t_0) \, / \, T_{\rm shed}$')
    fig.suptitle('Correlation with fDNS: full band, anomaly and '
                 'band-resolved', y=0.995)
    fig.tight_layout(rect=(0, 0.155, 1, 0.965))
    cap = (S.population('valid-masked; band metrics are computed on '
                        'valid-zeroed fields by the run\'s own metrics '
                        'module') + '. ' + S.WINDOWING +
           '. FRAMING (protocol 3.3): no reference paper reports corr(t), so '
           'these are verification / predictability diagnostics, not model '
           'quality scores -- the twin curve is what turns them into a '
           'graded statement. The band-fraction in each title is the share '
           'of enstrophy the band carries, so a correlation in a band '
           'holding a negligible share is not over-read. Band boundaries are '
           'RING INDICES, the run\'s own convention.')
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # time-resolved, not an average


# ==========================================================================
def fig_C4(case, outdir):
    name = 'C4_force_traces_and_strouhal'
    arms = PO._arms(case)
    fig, axs = plt.subplots(1, 3, figsize=(16.5, 4.6))
    rows = []
    for a in arms:
        try:
            t, cd, cl, U = case.forces(a)
        except KeyError:
            continue
        st = S.style_for(a)
        axs[0].plot(t, cd, **st)
        axs[1].plot(t, cl, **st)
        fs = PO.force_stats(case, a)
        sel = (t - t[0]) >= 0.1
        cls = cl[sel]
        cls = cls[np.isfinite(cls)]
        if cls.size >= 32:
            dtx = float(np.median(np.diff(t[sel])))
            x = (cls - cls.mean()) * np.hanning(cls.size)
            nfft = int(2 ** np.ceil(np.log2(32 * cls.size)))
            P = np.abs(np.fft.rfft(x, n=nfft)) ** 2
            fr = np.fft.rfftfreq(nfft, d=dtx)
            axs[2].loglog(fr[1:], P[1:], **st)
        rows.append((a, fs))
    axs[0].set_ylabel(r'$C_D(t)$')
    axs[1].set_ylabel(r'$C_L(t)$')
    axs[2].set_ylabel(r'$|\widehat{C_L}|^2$')
    axs[0].set_title(r'$C_D(t)$, Brinkman integral $/\ '
                     r'\frac{1}{2} U(t)^2 D$', fontsize=9.5)
    axs[1].set_title(r'$C_L(t)$', fontsize=9.5)
    axs[2].set_title(r'$C_L$ periodogram $\rightarrow$ Strouhal',
                     fontsize=9.5)
    for i, ax in enumerate(axs):
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xlabel('$t$' if i < 2 else '$f$')
    axs[0].axvspan(axs[0].get_xlim()[0],
                   axs[0].get_xlim()[0], color='none')
    t0 = case.forces(arms[0])[0][0]
    for ax in axs[:2]:
        ax.axvspan(t0, t0 + 0.1, color='0.88', zorder=0)
    axs[0].legend(handles=S.legend_handles(arms), fontsize=8, ncol=2)
    for a, fs in rows:
        axs[2].plot([], [], **S.style_for(a),
                    label=(f'{S.label_for(a)}: '
                           r'$\mathrm{St}$ = ' + S.fmt(fs["St"], ".3f")
                           + r' (zero-crossing '
                           + S.fmt(fs["St_zc"], ".3f")
                           + f', {fs["n_cycles"]:.1f} cycles)'))
    axs[2].legend(fontsize=7.4)
    fig.suptitle('C4  force traces and Strouhal (appendix / diagnostic)',
                 y=0.99)
    fig.tight_layout(rect=(0, 0.24, 1, 0.94))
    cap = (S.population('Brinkman penalisation integral over the obstacle '
                        'ring; the TRUTH force is the FINE-grid integral -- '
                        'the coarse-chi integral on a filtered field is not '
                        'penalisation-equilibrated and is 50-100x inflated, '
                        'so it is stored under an explicit UNPHYSICAL_ key '
                        'and never used (L010)') + '. ' + S.FORCE_NORM +
           '. The grey strip is the excluded startup window (t - t0 < 0.1): '
           'the coarse IC is filtered truth, not the penalised equilibrium, '
           'so the integral spikes until the penalty relaxes; the full '
           'series is still drawn so the spike stays visible. DEMOTION '
           'NOTE, per the protocol: no reference paper overlays force traces '
           'against truth -- the statistics of these traces belong in table '
           'B1, and this figure is an appendix diagnostic. Cite the absence '
           'itself when justifying the demotion.')
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # time-resolved, not an average


# ==========================================================================
def fig_C5(case, outdir):
    """Pre-registered expectation register, scored against what the run
    actually shows.  Pre-registration is the point: the expectations are
    stated by the protocol BEFORE the numbers, and this figure only fills in
    the measured column."""
    if not any('corr' in case.arms[a].prog for a in case.arms):
        return _no_prog_gap(
            case, outdir, 'C5_expectation_register',
            'C5  pre-registered expectation register',
            'the per-step corr/rel metric columns that metrics.metric_row emits to progress.csv. This run records a scalar relative error only, so neither the correlation history nor its banded decomposition exists.',
            'protocol 3.3, bullet 5')
    name = 'C5_expectation_register'
    arms = _tracked(case)
    tw = _twins(case)
    ref = case.meta['ref_arm'] if case.meta['ref_arm'] in arms else arms[0]
    p = case.arms[ref].prog
    tau = _tau(case, p['t'])
    g, _ = S.guard(p['corr'])
    # cycles until the correlation drops below 0.9 / 0.5
    def cross(th):
        idx = np.flatnonzero(g.filled(np.nan) < th)
        return float(tau[idx[0]]) if idx.size else np.nan
    tw_txt = 'no twin supplied'
    if tw:
        pw = case.arms[tw[0]].prog
        gw, _ = S.guard(pw['rel'])
        tw_txt = (f'twin {S.fmt(gw[-1], ".2e")} vs '
                  f'{S.label_for(ref)} {S.fmt(p["rel"][-1], ".2e")} '
                  f'({_steps_note(case, ref)})')
    try:
        fs_t = PO.force_stats(case, 'truth')
        fs_a = PO.force_stats(case, ref)
        cd_txt = (f'truth {S.fmt(fs_t["mean_CD"], ".3f")} vs '
                  f'{S.label_for(ref)} {S.fmt(fs_a["mean_CD"], ".3f")} '
                  f'(rel '
                  f'{S.fmt(abs(fs_a["mean_CD"] - fs_t["mean_CD"]) / max(abs(fs_t["mean_CD"]), 1e-30), ".2%")})')
        st_txt = (f'truth St {S.fmt(fs_t["St"], ".3f")} vs '
                  f'{S.label_for(ref)} {S.fmt(fs_a["St"], ".3f")}')
    except KeyError as e:
        cd_txt = st_txt = f'unavailable: {e}'
    rows = [
        [r'$C_L$ phase lock', '1-2 shedding cycles',
         f'corr drops below 0.9 at {S.fmt(cross(0.9), ".2f")} '
         f'$T_{{\\rm shed}}$, below 0.5 at {S.fmt(cross(0.5), ".2f")}',
         'twin ladder + discretisation-defect analysis'],
        [r'$C_D$ mean level', 'immediate (first settled window)', cd_txt,
         '[KPC24] table 3; [SM23] table 2'],
        ['Strouhal', 'statistics horizon, unlimited', st_txt,
         'classical benchmark canon'],
        ['long-horizon statistics', 'unlimited horizon',
         'see B1/B2/B7 -- statistics, not tracking', '[SM23] central claim'],
        ['pointwise tracking', 'graded against the twin, never absolute',
         tw_txt, '[KSVM24] short-horizon L2 + our twin'],
    ]
    fig = S.table_figure(
        ['quantity', 'pre-registered expectation',
         'what this run shows', 'grounded in'],
        rows, 'C5  pre-registered expectation register',
        subtitle='The expectations column is fixed by protocol 3.3 BEFORE '
                 'any number is read; only the third column is filled in '
                 'from the run.',
        colw=[0.16, 0.24, 0.36, 0.24], figw=17.0, fontsize=8.4)
    cap = ('Pre-registration is what makes this table evidence rather than '
           'narration: a horizon claimed after seeing the curve is not a '
           'prediction. Measured entries carry their step label and are '
           'never called "final" unless evaluated at the true end state '
           '(L016). Correlation thresholds are read off the same curve '
           'plotted in C3, on the same valid-masked population.')
    return S.save(fig, outdir, name, case, cap, _prov(case),
                  time_averaged=False)   # time-resolved, not an average


ALL = [fig_C1, fig_C2, fig_C3, fig_C4, fig_C5]
