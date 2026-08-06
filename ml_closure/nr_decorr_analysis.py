"""nr_decorr_analysis.py -- local analysis of the NR decorrelation ladders
(Sanaa 2026-08-05). Fits slopes per rung with the ordered discipline
(instruction 2), emits THE TABLE (markdown) + all figures into
C:/Users/mouza/Downloads/rollout_diags/NR_rollout_certification/.

Fit discipline: window = { t >= t0 + 0.5 (transient cut), E <= 0.3
(saturation cut), leading floor/plateau trimmed (points before E first
exceeds 3x its running minimum are dropped) }, >= 8 points required else
the rung is EXCLUDED (never averaged in). ln E least-squares; per-rung
window recorded. Cross-rung consistency = the certification.

Conventions: PLOT_CONVENTIONS.md (fixed palette: truth black dashed,
jac32/coarse green, baseline red, none grey; x ring-index linear for
spectra; deviations stated in captions). eps ladder drawn as a single-hue
sequential ramp (ordered magnitude). One axis per figure.
"""
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = Path(r'C:\Users\mouza\Downloads\rollout_diags\NR_rollout_certification')
DATA = D / 'data'
EPS = [1e-8, 1e-4, 1e-2, 1e-1]
EPS_COL = ['#c6dbef', '#6baed6', '#2171b5', '#08306b']   # sequential blues
GREEN, RED, GREY, BLACK = '#2ca02c', '#d62728', '#7f7f7f', 'black'


def read_csv(p):
    with open(p) as f:
        r = list(csv.DictReader(f))
    return {k: np.array([float(row[k]) for row in r]) for k in r[0]}


def fit_slope(t, E, t0):
    m = (t >= t0 + 0.5) & (E > 0) & (E <= 0.3) & np.isfinite(E)
    if m.sum() < 8:
        return None
    ts, Es = t[m], E[m]
    runmin = np.minimum.accumulate(Es)
    grow = Es > 3.0 * runmin
    i0 = int(np.argmax(grow)) if grow.any() else None
    if i0 is None or (len(ts) - i0) < 8:
        return None
    ts, Es = ts[i0:], Es[i0:]
    A = np.vstack([ts, np.ones_like(ts)]).T
    y = np.log(Es)
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ coef
    dof = max(len(ts) - 2, 1)
    se = float(np.sqrt(np.sum((y - yhat) ** 2) / dof
                       / np.sum((ts - ts.mean()) ** 2)))
    return dict(slope=float(coef[0]), stderr=se,
                window=(float(ts[0]), float(ts[-1])), npts=len(ts))


def style(ax):
    ax.grid(alpha=0.25, lw=0.5)
    ax.spines[['top', 'right']].set_visible(False)


def ladder_fig(t, Es, t0, fits, title, fname, e0s):
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for i, (E, c) in enumerate(zip(Es, EPS_COL)):
        ax.semilogy(t - t0, E, color=c, lw=2,
                    label=f'eps={EPS[i]:.0e} (E0={e0s[i]:.1e})')
        f = fits[i]
        if f:
            tw = np.array(f['window']) - t0
            Ew = np.exp(f['slope'] * (np.array(f['window']))
                        + np.log(np.interp(f['window'][0], t,
                                           np.maximum(E, 1e-300)))
                        - f['slope'] * f['window'][0])
            ax.semilogy(tw, Ew, '--', color='black', lw=1.2)
            ax.annotate(f"{f['slope']:.2f}/t",
                        xy=(tw[1], Ew[1]), fontsize=9, color='black',
                        xytext=(4, 0), textcoords='offset points')
    ax.set_xlabel('t - t0  [t units]')
    ax.set_ylabel('E(t) = rel-L2 over valid px')
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=8, loc='lower right', framealpha=0.9)
    style(ax)
    fig.tight_layout()
    fig.savefig(D / fname, dpi=160)
    plt.close(fig)


def main():
    D.mkdir(parents=True, exist_ok=True)
    dec = read_csv(DATA / 'decorr.csv')                 # coarse ladder
    twin = read_csv(DATA / 'twin_progress.csv')         # fine ladder
    bat = read_csv(DATA / 'battery.csv')                # order 6 (with U)
    base = read_csv(DATA / 'base_progress.csv')         # 19735390 (no U)
    st = np.load(DATA / 'stats.npz')
    ra = np.load(DATA / 'rarm_curve.npz')

    t0c = float(dec['t'][0]); t0f = float(twin['t'][0])
    rows, fits_c, fits_f = [], [], []
    Ec = [dec[f'rel_e{i}'] for i in range(4)]
    Ef = [twin[f'relG_e{i}'] for i in range(4)]
    for i in range(4):
        ff = fit_slope(twin['t'], Ef[i], t0f)
        fc = fit_slope(dec['t'], Ec[i], t0c)
        fits_f.append(ff); fits_c.append(fc)
        for flow, f, E, tt, tz in (('filtered(fine)', ff, Ef[i], twin['t'],
                                    t0f),
                                   ('coarse(model)', fc, Ec[i], dec['t'],
                                    t0c)):
            E0 = float(E[0])
            if f:
                rows.append([flow, EPS[i],
                             f"[{f['window'][0]-tz:.2f}, "
                             f"{f['window'][1]-tz:.2f}]",
                             f"{f['slope']:.3f} +- {f['stderr']:.3f}",
                             f"{np.log(2)/f['slope']:.2f}",
                             f"{np.log(1/E0)/f['slope']:.1f}"
                             + (' (extrap.)' if E[-1] < 0.5 else ''),
                             f['npts']])
            else:
                rows.append([flow, EPS[i], 'EXCLUDED (no clean window: '
                             'saturates in transient)', '-', '-', '-', 0])
    hdr = ['flow', 'eps', 'fit window [t-t0]', 'sigma [1/t]',
           't_double [t]', 'time-to-O(1) from E0 [t]', 'npts']
    lines = ['| ' + ' | '.join(hdr) + ' |',
             '|' + '|'.join(['---'] * len(hdr)) + '|']
    for r in rows:
        lines.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    table = '\n'.join(lines)
    (D / 'THE_TABLE.md').write_text(table + '\n')
    print(table)
    sc = [f['slope'] for f in fits_c if f]
    sf = [f['slope'] for f in fits_f if f]
    cons = dict(coarse=dict(mean=float(np.mean(sc)),
                            spread=float(np.ptp(sc)), n=len(sc)),
                filtered=dict(mean=float(np.mean(sf)),
                              spread=float(np.ptp(sf)), n=len(sf)))
    print('[consistency]', json.dumps(cons))
    (D / 'consistency.json').write_text(json.dumps(cons, indent=1))

    e0c = [float(E[0]) for E in Ec]; e0f = [float(E[0]) for E in Ef]
    ladder_fig(dec['t'], Ec, t0c, fits_c,
               'COARSE (model) twins, 256^2 jac32+U: E(t) per eps rung  '
               '[valid px, no upstream cut]',
               'fig_decorr_coarse.png', e0c)
    ladder_fig(twin['t'], Ef, t0f, fits_f,
               'FILTERED (fine 2048^2) twins, specg dl=1.5: E(t) per eps '
               'rung  [coarse valid px]',
               'fig_decorr_filtered.png', e0f)

    # combined (rungs 1e-8, 1e-4 to keep it readable)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for i in (0, 1):
        ax.semilogy(dec['t'] - t0c, Ec[i], color=GREEN,
                    lw=2, alpha=1 - 0.45 * i,
                    label=f'coarse eps={EPS[i]:.0e}')
        ax.semilogy(twin['t'] - t0f, Ef[i], color='#4c2c92',
                    lw=2, alpha=1 - 0.45 * i,
                    label=f'filtered eps={EPS[i]:.0e}')
    sc_m = cons['coarse']['mean']; sf_m = cons['filtered']['mean']
    ax.set_title(f'Twin decorrelation, both flows  '
                 f'(sigma_coarse~{sc_m:.2f}/t, '
                 f'sigma_intrinsic~{sf_m:.2f}/t; old system 1.19 / 0.55)',
                 fontsize=10)
    ax.set_xlabel('t - t0'); ax.set_ylabel('E(t) rel-L2, valid px')
    ax.legend(fontsize=8); style(ax)
    fig.tight_layout(); fig.savefig(D / 'fig_decorr_combined.png', dpi=160)
    plt.close(fig)

    # none-arm vs truth: with-U vs without-U (the defect A/B) + fine-A ctrl
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(bat['t'] - bat['t'][0], bat['corr'], color=GREEN, lw=2,
            label='none arm (U restored) vs filtered truth')
    ax.plot(base['t'] - base['t'][0], base['corr'], color=RED, lw=2,
            label='none arm WITHOUT U (job 19735390, defect) vs truth')
    mA = np.isfinite(twin['corr_A_truth'])
    ax.plot(twin['t'][mA] - t0f, twin['corr_A_truth'][mA], color=GREY,
            lw=1.5, ls=':',
            label='fine restart G[A] vs stored truth (control)')
    ax.axhline(0, color='black', lw=0.6)
    ax.set_xlabel('t - t0'); ax.set_ylabel('corr over valid px')
    ax.set_title('Order 6: coarse none-arm tracking of filtered truth '
                 '(populations: valid px; corr convention as battery)',
                 fontsize=10)
    ax.legend(fontsize=8); style(ax)
    fig.tight_layout(); fig.savefig(D / 'fig_none_vs_truth.png', dpi=160)
    plt.close(fig)

    # spectra overlay (deviation stated: log-y for positive spectra)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    k = np.arange(len(st['Zk_tru']))
    ax.plot(k, st['Zk_tru'], color=BLACK, ls='--', lw=2,
            label='filtered truth')
    ax.plot(k, st['Zk_arm'], color=GREEN, lw=2, label='none arm (U fixed)')
    try:
        bs = np.load(DATA / 'base_stats.npz')
        ax.plot(np.arange(len(bs['Zk_arm'])), bs['Zk_arm'], color=RED,
                lw=1.5, label='none arm WITHOUT U (defect)')
    except FileNotFoundError:
        pass
    ax.set_yscale('log'); ax.set_xlim(0, 128)
    ax.set_xlabel('ring index k_idx (physical k = k_idx/4 at L=8pi)')
    ax.set_ylabel('Z(k), valid-zeroed, time-avg')
    ax.set_title('Z(k): arm vs truth (valid-zeroed windowing; log-y '
                 'deviation for positive-definite spectra)', fontsize=10)
    ax.legend(fontsize=8); style(ax)
    fig.tight_layout(); fig.savefig(D / 'fig_Zk.png', dpi=160)
    plt.close(fig)

    # forces + penetration (order 6 + addendum)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    tb = bat['t'] - bat['t'][0]
    axes[0].plot(tb, bat['Fx_tru'], color=BLACK, ls='--', lw=1.5,
                 label='Fx truth')
    axes[0].plot(tb, bat['Fx_arm'], color=GREEN, lw=1.5, label='Fx arm')
    axes[0].plot(tb, bat['Fy_tru'], color=GREY, ls='--', lw=1.2,
                 label='Fy truth')
    axes[0].plot(tb, bat['Fy_arm'], color='#4c2c92', lw=1.2,
                 label='Fy arm')
    axes[0].set_title('Brinkman force proxies (chi-weighted, penalty*sum)',
                      fontsize=10)
    axes[0].set_xlabel('t - t0'); axes[0].legend(fontsize=8)
    style(axes[0])
    axes[1].plot(tb, bat['pen_u_arm'], color=GREEN, lw=1.5,
                 label='pen_u arm')
    axes[1].plot(tb, bat['pen_u_tru'], color=BLACK, ls='--', lw=1.5,
                 label='pen_u truth')
    axes[1].plot(tb, bat['om_ratio_arm'], color='#4c2c92', lw=1.5,
                 label='om_ratio arm')
    axes[1].plot(tb, bat['om_ratio_tru'], color=GREY, ls='--', lw=1.5,
                 label='om_ratio truth')
    axes[1].axhline(0.034, color=BLACK, lw=0.6, ls=':')
    axes[1].axhline(0.42, color=GREY, lw=0.6, ls=':')
    axes[1].set_title('Interior penetration (inside chi>0.5): mean speed/U'
                      ' and omega rms inside/wall-band; dotted = pilot '
                      'truth 0.034 / 0.42', fontsize=9)
    axes[1].set_xlabel('t - t0'); axes[1].legend(fontsize=8)
    style(axes[1])
    fig.tight_layout(); fig.savefig(D / 'fig_forces_penetration.png',
                                    dpi=160)
    plt.close(fig)

    # R-arm residual curve
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.semilogy(np.arange(len(ra['err_rel'])), ra['err_rel'], color=GREEN,
                lw=1.5)
    ax.axhline(1e-10, color=RED, lw=1, ls='--')
    ax.set_xlabel('lockstep step'); ax.set_ylabel('rel err vs G[fine]')
    ax.set_title(f"R-arm loop certification: median "
                 f"{np.median(ra['err_rel']):.1e}, max "
                 f"{ra['err_rel'].max():.1e} (gate 1e-10 dashed)",
                 fontsize=10)
    style(ax)
    fig.tight_layout(); fig.savefig(D / 'fig_rarm.png', dpi=160)
    plt.close(fig)
    print(f'[analysis] figures + THE_TABLE.md -> {D}')


if __name__ == '__main__':
    main()
