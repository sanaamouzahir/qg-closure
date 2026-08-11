"""nr_decorr_semilog.py -- per-member SEMILOG decorrelation figures,
sigma-only legend (Sanaa order 2026-08-11).

Redraws the constant-member twin-decorrelation ladders (FPC-const,
FPCape-const, FPSub-sail_3900) from each member's own
`NR_twin_fine/progress.csv` (the FILTERED fine-twin ladder,
E(t) = rel-L2(G[omega_A], G[omega_B]) over the coarse valid population --
the same channel the previous `Decorrelation_sigma` figures drew).

WHAT CHANGED vs the previous figures, and NOTHING ELSE:
  * axes are SEMILOG (log E, linear t) -- they already were; pinned here.
  * the legend carries ONLY the fitted sigma entries.  The delta
    (perturbation-amplitude) entries are dropped entirely: with four
    delta annotations plus four sigma annotations on one panel the cape
    figure was unreadable (overlapping text at sigma ~ 2-3).
    Perturbation amplitudes stay in the figure record, not on the canvas.

EVERYTHING ELSE IS THE CERTIFICATION GENERATOR'S, IMPORTED, NOT COPIED
(L009): the fit discipline (T_TRANSIENT = 2.5, E_SAT = 0.1, min span/pts,
per-rung own maximal clean window), the sequential-blue eps ramp, and the
excluded-rung convention (dashed curve, no fitted line) all come from
`nr_decorr_analysis`.  A rung with no clean window gets NO legend entry:
the only thing that could name it is its delta, which is banned from the
legend.  Its exclusion and the reason are in the figure record.

Usage (from ml_closure/):
    python nr_decorr_semilog.py --data-dir <dir> --out <dir>

`--data-dir` holds `<member>_twin_progress.csv` + `<member>_twin_meta.json`
pulled from `<member>/NR_twin_fine/` (mseas).  Outputs one PNG per case
plus `figure_record.json` (inputs, discipline, per-rung windows/sigma).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# the ONE fit discipline + palette (L009: imported, never re-written)
from nr_decorr_analysis import (fit_slope, _first_cross, style,   # noqa: E402
                                T_TRANSIENT, E_SAT, MIN_SPAN, MIN_PTS,
                                EPS, EPS_COL)

MEMBERS = ('FPC-const', 'FPCape-const', 'FPSub-sail_3900')
CHANNEL = 'relG'      # filtered fine-twin ladder -- the drawn quantity
YLAB = (r'$E(t)=\Vert\bar{\omega}_A-\bar{\omega}_B\Vert_2'
        r'\,/\,\Vert\bar{\omega}_B\Vert_2$')


def read_csv(p):
    with open(p) as f:
        r = list(csv.DictReader(f))
    return {k: np.array([float(row[k]) for row in r]) for k in r[0]}


def one_member(member, data_dir, out_dir):
    d = read_csv(data_dir / f'{member}_twin_progress.csv')
    meta = json.loads((data_dir / f'{member}_twin_meta.json').read_text())
    t = d['t']
    t0 = float(t[0])
    tt = t - t0
    rungs = []
    for i in range(len(EPS)):
        E = d[f'{CHANNEL}_e{i}']
        f = fit_slope(t, E, t0)
        rungs.append((i, E, f))

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    # the discipline's two guide lines, named in MATH only (the English
    # annotations of the certification figure are what crowded the canvas)
    ax.axhline(E_SAT, color='#d62728', lw=0.9, ls=':', zorder=1)
    ax.annotate(rf'$E_{{sat}}={E_SAT:g}$', xy=(0.985, E_SAT),
                xycoords=('axes fraction', 'data'), fontsize=8,
                color='#d62728', va='bottom', ha='right')
    ax.axvline(T_TRANSIENT, color='#7f7f7f', lw=0.9, ls=':', zorder=1)
    rec_rungs = []
    for i, E, f in rungs:
        c = EPS_COL[i]
        if f:
            # legend = sigma ONLY (the order); window + fitted line as the
            # certification generator draws them
            lab = rf"$\sigma = {f['slope']:.3f}\,/t$"
            ax.semilogy(tt, E, color=c, lw=2, ls='-', label=lab)
            a, b = f['window']
            ax.axvspan(a, b, color=c, alpha=0.10, lw=0, zorder=0)
            m = (tt >= a) & (tt <= b) & (E > 0)
            icpt = np.mean(np.log(E[m]) - f['slope'] * tt[m])
            tw = np.array([a, b])
            ax.semilogy(tw, np.exp(f['slope'] * tw + icpt), '--',
                        color='black', lw=1.4, zorder=5)
        else:
            # excluded rung: drawn dashed, NO legend entry -- its only name
            # would be its delta, which is banned from the legend
            ax.semilogy(tt, E, color=c, lw=2, ls='--')
        rec_rungs.append(dict(
            eps=EPS[i], E0=float(E[0]),
            channel=f'{CHANNEL}_e{i}',
            excluded=f is None,
            exclusion_reason=(None if f else
                              f'no clean window: E crosses E_sat={E_SAT} at '
                              f't-t0={_first_cross(tt, E, E_SAT):.2f} '
                              f'(discipline: window [{T_TRANSIENT}, '
                              f'crossing], span >= {MIN_SPAN}, '
                              f'>= {MIN_PTS} pts)'),
            sigma=(None if f is None else f['slope']),
            stderr=(None if f is None else f['stderr']),
            r2=(None if f is None else f['r2']),
            fit_window_t_minus_t0=(None if f is None else list(f['window'])),
            npts=(None if f is None else f['npts'])))
    ax.set_xlabel(r'$t - t_0$')
    ax.set_ylabel(YLAB)
    ax.set_title(member, fontsize=11)
    ax.legend(fontsize=9, loc='lower right', framealpha=0.9)
    style(ax)
    fig.tight_layout()
    png = out_dir / f'decorr_semilog_{member}.png'
    fig.savefig(png, dpi=160)
    plt.close(fig)

    return dict(
        member=member, png=png.name,
        inputs=dict(
            progress_csv=str(data_dir / f'{member}_twin_progress.csv'),
            origin=str(Path(meta['member']) / 'NR_twin_fine'
                       / 'progress.csv') + '  (mseas)',
            product=meta.get('product'),
            t_start=meta.get('t_start'), horizon=meta.get('horizon'),
            dt=meta.get('dt'), metric_every=meta.get('metric_every'),
            eps_ladder=meta.get('eps')),
        channel=dict(
            key=CHANNEL,
            what='rel-L2( G[omega_A], G[omega_B] ) over the coarse valid '
                 'population; G = certified specg dl=1.5 filter '
                 '(nr_twin_fine.py)'),
        discipline=dict(
            source='nr_decorr_analysis (imported, L009)',
            t_transient=T_TRANSIENT, E_sat=E_SAT,
            min_span=MIN_SPAN, min_pts=MIN_PTS,
            rule='per-rung own maximal clean window '
                 '[T_TRANSIENT, first crossing of E_sat]'),
        legend='sigma entries ONLY (Sanaa 2026-08-11); delta '
               '(perturbation-amplitude) entries dropped from the canvas; '
               'excluded rungs drawn dashed with no entry',
        axes='semilog (log E, linear t-t0)',
        rungs=rec_rungs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--members', nargs='*', default=list(MEMBERS))
    a = ap.parse_args()
    data_dir, out_dir = Path(a.data_dir), Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for m in a.members:
        recs.append(one_member(m, data_dir, out_dir))
        print(f'[decorr-semilog] {m}: '
              + ', '.join((f"sigma={r['sigma']:.3f}" if not r['excluded']
                           else 'EXCLUDED')
                          for r in recs[-1]['rungs']))
    (out_dir / 'figure_record.json').write_text(
        json.dumps(dict(generated='2026-08-11',
                        order='semilog + sigma-only legend '
                              '(delta entries dropped)',
                        cases=recs), indent=1))
    print(f'[decorr-semilog] {len(recs)} figures + figure_record.json '
          f'-> {out_dir}')


if __name__ == '__main__':
    main()
