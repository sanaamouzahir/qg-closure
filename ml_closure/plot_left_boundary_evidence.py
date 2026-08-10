"""plot_left_boundary_evidence.py -- is the left boundary an ABSORBER?

Consumes newcase_reflection_probe.py's JSON.  Two panels of evidence, both
old-vs-new on the SAME geometry, SAME U, SAME nu, SAME grid -- the only
difference being the inlet layer (`-rtd` = right + y-seam only, NO left
strip; `-lrs` = left + right + seam, cubic ramps):

  left   rms_y(omega)(x) through the inlet region, log y, with the left
         Rayleigh layer's sigma(x)/sigma_max shaded.  An absorber shows a
         monotone drop toward the wall; a missing layer shows a flat profile.
  right  the discriminator: fraction of upstream kx power BELOW the LES
         filter rolloff, and the filter's attenuation factor.  A boundary
         REFLECTION is large-scale and survives G; grid-scale ringing off
         the penalized body does not.

CONVENTIONS s1b: math-only canvas.  Population and provenance live in the
report/sidecar, not here.  Spectra axes are log-log where positive-definite
(s11); rms(x) is positive-definite so its y-axis is log.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CNEW = '#1b6ca8'
COLD = '#c1272d'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('json_path')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    R = {r['run'].split('/outputs/')[-1]: r
         for r in json.load(open(a.json_path))['runs'] if 'run' in r}

    pairs = [('FPC-const', 'SGS_closure_ensemble_noreflection/FPC-const',
              'SGS_closure_ensemble/FPC-const'),
             ('FPCape-const', 'SGS_closure_ensemble_noreflection/FPCape-const',
              'SGS_closure_ensemble/FPCape-const')]

    fig = plt.figure(figsize=(14.6, 5.6))
    gs = fig.add_gridspec(1, 3, wspace=0.42, left=0.055, right=0.985,
                          top=0.90, bottom=0.13)

    for j, (tag, knew, kold) in enumerate(pairs):
        ax = fig.add_subplot(gs[0, j])
        n, o = R[knew], R[kold]
        x = np.asarray(n['rms_x_profile_x'])
        sig = np.asarray(n['sigma_x_profile'])
        smax = n['sigma_max']
        ax.fill_between(x, 1e-6, 1e3, where=(sig > 1e-2 * smax),
                        color='0.85', lw=0, zorder=0)
        ax.plot(x, np.asarray(o['rms_x_profile']), color=COLD, lw=1.8,
                ls='--', label='rtd  (no left strip)')
        ax.plot(x, np.asarray(n['rms_x_profile']), color=CNEW, lw=1.9,
                label='lrs  (left strip)')
        ax.axvline(n['left_sponge_inner_edge_x'], color='0.35', lw=0.9, ls=':')
        ax.axvline(n['body_x_lo'], color='k', lw=0.9)
        ax.set_yscale('log')
        ax.set_xlim(0, min(n['body_x_lo'] * 1.15, 13.0))
        ax.set_ylim(1e-3, 1e1)
        ax.set_xlabel(r'$x$')
        ax.set_ylabel(r'$\mathrm{rms}_y(\bar\omega)(x)$')
        ax.set_title(tag + r'   $\sigma_{\max}=%.4g/t$   $\tau=%.0f$'
                     % (smax, n['left_optical_depth_tau']), fontsize=10.5)
        ax.legend(fontsize=9, frameon=False, loc='lower right')
        ax.grid(alpha=0.25, lw=0.5, which='both')
        ax.text(0.03, 0.95,
                r'$x_{\rm wall}$: %.4g $\to$ %.4g  ($\times$%.2f)'
                % (o['rms_x_at_x0'], n['rms_x_at_x0'],
                   n['rms_x_at_x0'] / o['rms_x_at_x0']),
                transform=ax.transAxes, va='top', fontsize=9.5)

    # ---- discriminator panel --------------------------------------------- #
    ax = fig.add_subplot(gs[0, 2])
    rows, labels, cols = [], [], []
    for tag, knew, kold in pairs:
        for key, lab, c in ((kold, tag + '  rtd', COLD),
                            (knew, tag + '  lrs', CNEW)):
            b = R[key]['bands'].get('FAR_1.00_bodylo_minus_2D') \
                or R[key]['bands']['POST_1.00_2.00']
            rows.append((b['frac_kx_below_rolloff'], b['LES_attenuation']))
            labels.append(lab)
            cols.append(c)
    b = R['SGS_closure_ensemble_noreflection/FPSub-sail_3900']['bands']['POST_1.00_2.00']
    rows.append((b['frac_kx_below_rolloff'], b['LES_attenuation']))
    labels.append('FPSub-sail_3900  lrs')
    cols.append(CNEW)

    y = np.arange(len(rows))[::-1]
    fr = np.array([r[0] for r in rows])
    at = np.array([r[1] for r in rows])
    ax.barh(y, fr, color=cols, alpha=0.85, height=0.6)
    for yy, f_, a_ in zip(y, fr, at):
        ax.text(min(f_ + 0.02, 0.75), yy,
                r'$G$: $\times$%.1f' % a_, va='center', fontsize=9.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.barh(y, np.maximum(fr, 0.006), color=cols, height=0.6)
    ax.set_xlim(0, 1.0)
    ax.set_xlabel(r'fraction of upstream $k_x$ power below $k_{\rm phys}=32$')
    ax.set_title(r'large-scale share  +  $G$ attenuation', fontsize=10.5)
    ax.grid(alpha=0.25, lw=0.5, axis='x')

    fig.savefig(a.out, dpi=165)
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
