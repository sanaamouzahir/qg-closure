"""pp_regiongp_eval.py -- overnight evaluation figures for the two
region-heteroscedastic residual-GP fits of 2026-08-17 (ORCD jobs
20679273 cape / 20679274 island, sha 55431657 of train_gp_residual.py):

    regiongp_calibration_z2.png   per-(region, xi-bin) mean z^2 on the held
                                  out ID-val split, best & last checkpoint
    regiongp_noise_table.png      the frozen noise table sigma_n(region, bin)
    regiongp_nll_trajectory.png   validation NLL per epoch, both fits
    regiongp_auroc.png            OOD window-AUROC vs the LOMO null band
    regiongp_vgp_windows.png      per-window median v_GP, ID vs OOD members
    regiongp_whitener.png         eigenspectrum of the ctx whitener

SOURCE.  Every number is read from the pulled run artifacts (final.yaml,
best.pt/last.pt noise_table, vgp_auroc/*/auroc_summary.yaml +
window_scores.npz, calibration.npz) -- nothing is transcribed by hand.
Pass the artifact root as argv[1]; figures go to argv[2].

POPULATION (L001).  z^2 tables: held-out ID val split, m_train mask, bins
by the noise table's own fit edges (per final.yaml `population`).  AUROC:
per-window MEDIAN pixel v_GP (latent, noise excluded), ID = val windows of
every training member, OOD window t in [102, 120]; the null band is the
leave-one-member-out order-statistic band the probe itself ships.
"""
import os
import sys

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402
from matplotlib.lines import Line2D                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pp_style as S                                           # noqa: E402

C_IND = '#2b6cb0'      # in-distribution (pp_uq_epistemic convention)
C_OOD = '#d95f02'      # out-of-distribution
REGION_C = {'near': '#0072B2', 'far': '#D55E00', 'wake': '#009E73'}
DPI = 220

CASES = [('Coastal cape', 'piff_cape_gpres_reg'),
         ('Circular island', 'piff_fpc_gpres_reg_holdTelSA')]

REGIONS = ['near', 'far', 'wake']


def _load(root):
    import torch
    d = {}
    for label, run in CASES:
        p = os.path.join(root, 'ml_closure', 'runs_piff', run)
        fin = yaml.safe_load(open(os.path.join(p, 'final.yaml')))
        ck = torch.load(os.path.join(p, 'best.pt'), map_location='cpu',
                        weights_only=False)
        cal = np.load(os.path.join(p, 'calibration.npz'), allow_pickle=True)
        d[label] = dict(final=fin, noise=ck['noise_table'],
                        whiten=ck['ctx']['ctx_whiten'],
                        outputscale=float(ck['ctx']['outputscale']),
                        calnpz=cal)
    a = {}
    for tag in ['cape_reg_best', 'cape_reg_last', 'fpc_reg_best',
                'fpc_reg_last', 'fpc_reg_prism_best', 'fpc_reg_prism_last']:
        p = os.path.join(root, 'ml_closure', 'vgp_auroc', tag)
        a[tag] = dict(
            summary=yaml.safe_load(
                open(os.path.join(p, 'auroc_summary.yaml'))),
            scores=np.load(os.path.join(p, 'window_scores.npz'),
                           allow_pickle=True))
    return d, a


def fig_calibration(d, out):
    fig, axs = plt.subplots(1, 2, figsize=(4.05 * 2, 4.0), sharey=True)
    for ax, (label, _) in zip(axs, CASES):
        cal = d[label]['final']['sigma_calibration_val']
        edges = np.asarray(d[label]['noise']['edges'], float)
        x = 0.5 * (edges[:-1] + edges[1:])
        for r, reg in enumerate(REGIONS):
            for tag, ls in [('best', '-'), ('last', '--')]:
                z2 = np.array([np.nan if v is None else v
                               for v in cal[tag]['mean_z2'][r]], float)
                ax.plot(x, z2, ls, color=REGION_C[reg], lw=1.6,
                        label=reg if tag == 'best' else None)
        ax.axhline(1.0, color='k', ls=':', lw=1.0)
        ax.set_yscale('log')
        ax.set_xlabel(r'$\xi$ bin centre')
        ax.set_title(label)
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel(r'mean $z^2$ (ID val)')
    h = [Line2D([], [], color=REGION_C[r], lw=1.6, label=r) for r in REGIONS]
    h += [Line2D([], [], color='0.3', lw=1.6, ls='-', label='best.pt'),
          Line2D([], [], color='0.3', lw=1.6, ls='--', label='last.pt')]
    axs[0].legend(handles=h, loc='upper left', ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, facecolor='white')
    plt.close(fig)


def fig_noise_table(d, out):
    fig, axs = plt.subplots(1, 2, figsize=(4.05 * 2, 4.0))
    for ax, (label, _) in zip(axs, CASES):
        nt = d[label]['noise']
        edges = np.asarray(nt['edges'], float)
        x = 0.5 * (edges[:-1] + edges[1:])
        s2 = np.asarray(nt['sigma_n2'], float)
        npx = np.asarray(nt['n_px'], float)
        for r, reg in enumerate(REGIONS):
            sig = np.sqrt(s2[r])
            sig[npx[r] == 0] = np.nan
            ax.plot(x, sig, '-', color=REGION_C[reg], lw=1.6, label=reg)
        ax.set_yscale('log')
        ax.set_xlabel(r'$\xi$ bin centre')
        ax.set_title(label)
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel(r'$\sigma_n(\mathrm{region},\,\xi)$  (frozen)')
    axs[0].legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, facecolor='white')
    plt.close(fig)


def fig_nll(d, out):
    fig, axs = plt.subplots(1, 2, figsize=(4.05 * 2, 4.0))
    for ax, (label, _) in zip(axs, CASES):
        tr = d[label]['final']['val_nll_trajectory']
        y = np.asarray(tr['val_nll_all'], float)
        ax.plot(np.arange(len(y)), y, '-', color=C_IND, lw=1.6)
        be = int(tr['best_epoch'])
        ax.plot([be], [y[be]], 'o', color=C_OOD, ms=6.0)
        ax.set_xlabel('epoch')
        ax.set_title(label)
        ax.grid(alpha=0.25, lw=0.5)
    axs[0].set_ylabel('validation NLL')
    axs[0].legend(handles=[
        Line2D([], [], color=C_IND, lw=1.6, label='val NLL'),
        Line2D([], [], color=C_OOD, marker='o', ls='none', ms=6.0,
               label='selected (best) epoch')], loc='upper right')
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, facecolor='white')
    plt.close(fig)


def fig_auroc(a, out):
    rows = [('Cape: const_short\n(modulation OOD)', 'cape_reg_best'),
            ('Island: telS-A\n(held-out modulation)', 'fpc_reg_best'),
            ('Island: Sq-chirp prism\n(geometry+modulation OOD)',
             'fpc_reg_prism_best')]
    fig, ax = plt.subplots(figsize=(4.05 * 1.6, 4.0))
    yy = np.arange(len(rows))[::-1]
    for y, (name, tag) in zip(yy, rows):
        s = a[tag]['summary']
        o = s['ood_readings'][0]
        lo, hi = float(o['null_lo']), float(o['null_hi'])
        ax.plot([lo, hi], [y, y], '-', color='0.75', lw=7.0,
                solid_capstyle='butt', zorder=2)
        nulls = [float(m['auroc']) for m in s['header']['null']]
        ax.plot(nulls, [y] * len(nulls), 'o', color=C_IND, ms=4.5, zorder=4)
        ax.plot([float(o['auroc_vs_pooled_id'])], [y], 's', mfc='none',
                mec=C_OOD, mew=1.8, ms=9.0, zorder=5)
    ax.axvline(0.5, color='k', ls=':', lw=1.0, zorder=1)
    ax.set_yticks(yy)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    # Sanaa notation ruling 2026-08-18d: variance is sigma^2_SVGP on every
    # canvas, never v_GP / bare GP (records keep the code-side name)
    ax.set_xlabel(r'window AUROC ($\sigma^2_{\rm SVGP}$ median, '
                  r'OOD vs ID)')
    ax.grid(alpha=0.25, lw=0.5, axis='x')
    ax.legend(handles=[
        Line2D([], [], color='0.75', lw=7.0, label='LOMO null band'),
        Line2D([], [], color=C_IND, marker='o', ls='none', ms=4.5,
               label='null members'),
        Line2D([], [], color=C_OOD, marker='s', ls='none', mfc='none',
               mew=1.8, ms=9.0, label='OOD member')],
        loc='lower left')
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, facecolor='white')
    plt.close(fig)


def fig_vgp_windows(d, a, out):
    panels = [('Coastal cape', 'cape_reg_best'),
              ('Circular island', 'fpc_reg_prism_best')]
    # island panel: the telS-A windows come from the fpc_reg_best probe
    fig, axs = plt.subplots(1, 2, figsize=(4.05 * 2 + 1.2, 4.4))
    rng = np.random.default_rng(0)
    for ax, (label, tag) in zip(axs, panels):
        sc = {k: np.asarray(v, float)
              for k, v in dict(a[tag]['scores']).items()}
        if tag == 'fpc_reg_prism_best':
            sc['OOD__FPC-telS-A'] = np.asarray(
                a['fpc_reg_best']['scores']['OOD__FPC-telS-A'], float)
        names = list(sc.keys())
        idv = np.concatenate(
            [sc[n] for n in names if n.startswith('ID__')])
        ax.axhspan(idv.min(), idv.max(), color=C_IND, alpha=0.10, lw=0)
        for i, n in enumerate(names):
            v = sc[n]
            xj = i + rng.uniform(-0.10, 0.10, size=v.size)
            if n.startswith('ID__'):
                ax.plot(xj, v, 'o', color=C_IND, ms=4.0, alpha=0.75)
            else:
                ax.plot(xj, v, 's', mfc='none', mec=C_OOD, mew=1.6, ms=6.5)
        ax.axhline(d[label]['outputscale'], color='k', ls='--', lw=1.0)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([n.split('__')[1] for n in names],
                           rotation=30, ha='right',
                           fontsize=S.FS_TICK * 0.9)
        ax.set_title(label)
        ax.grid(alpha=0.25, lw=0.5, axis='y')
    axs[0].set_ylabel(r'per-window median $\sigma^2_{\rm SVGP}$')
    axs[0].legend(handles=[
        Line2D([], [], color=C_IND, marker='o', ls='none', ms=4.0,
               label='ID val windows'),
        Line2D([], [], color=C_OOD, marker='s', ls='none', mfc='none',
               mew=1.6, ms=6.5, label='OOD windows'),
        Line2D([], [], color='k', ls='--', lw=1.0,
               label='prior (outputscale)')], loc='center right',
        bbox_to_anchor=(1.0, 0.42))
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, facecolor='white')
    plt.close(fig)


def fig_whitener(d, out):
    fig, ax = plt.subplots(figsize=(4.05 * 1.25, 4.0))
    mk = {'Coastal cape': 'o', 'Circular island': '^'}
    cc = {'Coastal cape': '0.20', 'Circular island': '0.55'}
    for label, _ in CASES:
        w = d[label]['whiten']
        lam = np.asarray(w['eigvals_desc'], float)
        ax.plot(np.arange(1, lam.size + 1), lam / lam[0], mk[label] + '-',
                color=cc[label], lw=1.5, ms=5.5, label=label)
    ax.set_yscale('log')
    ax.set_xlabel('ctx eigen-direction (desc.)')
    ax.set_ylabel(r'$\lambda_i \, / \, \lambda_1$')
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(loc='lower left')
    fig.tight_layout()
    fig.savefig(out, dpi=DPI, facecolor='white')
    plt.close(fig)


def main():
    root = sys.argv[1]
    figs = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser(
        '~/Downloads')
    os.makedirs(figs, exist_ok=True)
    S.apply_style()
    d, a = _load(root)
    fig_calibration(d, os.path.join(figs, 'regiongp_calibration_z2.png'))
    fig_noise_table(d, os.path.join(figs, 'regiongp_noise_table.png'))
    fig_nll(d, os.path.join(figs, 'regiongp_nll_trajectory.png'))
    fig_auroc(a, os.path.join(figs, 'regiongp_auroc.png'))
    fig_vgp_windows(d, a, os.path.join(figs, 'regiongp_vgp_windows.png'))
    fig_whitener(d, os.path.join(figs, 'regiongp_whitener.png'))
    print('written 6 figures to', figs)


if __name__ == '__main__':
    main()
