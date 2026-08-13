"""pp_smearing_fig.py -- the paper's 3-panel smearing figure.

    DNS omega* (sharp body)  |  fDNS omega* (smeared interior + inset)
                             |  fDNS omega*, display convention (masked)

Rebuilds figs/dns_fdns_smearing.png as the INTENDED 3-panel (the 2-panel
variant shipped 2026-08-10 only because no 2048^2 DNS frame was stored
locally and mseas was unreachable -- see figs/figure_record.json).

INPUTS
  * fine frame: nn_rollout_pull/overview_stage_20260811/
    dns_frame_FPC-const_t54p007.npz, sliced ON MSEAS from FPC-const's raw
    DNS.npy (channel 0) by metrics.nearest_frame (L024, tol = half frame
    spacing) at the SAME instant the fDNS panel draws; carries the stored
    fine chi_obs (DNS_FR.npz) and its provenance string.
  * fDNS frame: the stored product frame already used by the 2-panel
    figure -- `short_truth` of _pull/02_jonly_true_subgrid.npz
    (t = 54.0073, the frame nearest t_start + 3 T_shed).
  * coarse chi/sponge: _pull/chi_obs_coarse.npz (FPC-const).

CONVENTIONS: omega* = omega D / U (D = 1.248409 from the coarse chi_obs,
U instantaneous), scale +-1.5 (3a short-horizon pick), seismic,
aspect-equal, math-only canvas (tokens + math, no prose).  Panel 3 blanks
chi > 0.5 and chi_sponge > 1e-2 (CONVENTIONS 15, display only).  The DNS
panel blanks the FINE body chi_fine > 0.5 (its own discretisation's body,
same rule) -- on the fine grid the skin is one fine cell, i.e. sharp.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                 # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PULL = r'C:\Users\mouza\Downloads\Rollout_final_version_vs_fDNS\_pull'
FIGS = os.path.join(HERE, '..', '..', 'paper', 'sgs_ieee', 'figs')
L = 25.132741228718345
D = 1.24840877940353
VLIM = 1.5

DNS_FRAME = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, 'overview_stage_20260811', 'dns_frame_FPC-const_t54p007.npz')


def main():
    zf = np.load(DNS_FRAME, allow_pickle=True)
    om_f = np.asarray(zf['omega'], np.float64)
    chi_f = np.asarray(zf['chi_obs'], np.float64)
    t_dns = float(zf['t_actual'])
    U_dns = float(zf['U'])

    zb = np.load(os.path.join(PULL, '02_jonly_true_subgrid.npz'),
                 allow_pickle=True)
    om_c = np.asarray(zb['short_truth'], np.float64)
    t_fd = float(zb['short_t_truth']) if 'short_t_truth' in zb.files \
        else float(zb['short_t'])
    U_fd = float(zb['short_U_truth']) if 'short_U_truth' in zb.files \
        else float(zb['short_U'])
    ch = np.load(os.path.join(PULL, 'chi_obs_coarse.npz'))
    chi_c = np.asarray(ch['FPC-const_chi_obs'], np.float64)
    csp_c = np.asarray(ch['FPC-const_chi_sponge'], np.float64)

    # L003: the two panels must be the same instant to within one product
    # frame; the pairing offset is recorded in the figure record.
    dt_pair = abs(t_dns - t_fd)
    assert dt_pair < 0.25, (t_dns, t_fd)

    ws_f = om_f * (D / U_dns)
    ws_c = om_c * (D / U_fd)

    cmap = plt.get_cmap('seismic').copy()
    cmap.set_bad('white')

    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.4),
                             constrained_layout=True)

    # ---- panel 1: DNS, sharp body (fine chi > 0.5 blanked + outline)
    ax = axes[0]
    m = np.ma.masked_where(chi_f > 0.5, ws_f)
    im = ax.imshow(m, origin='lower', cmap=cmap, vmin=-VLIM, vmax=VLIM,
                   extent=[0, L, 0, L], interpolation='nearest')
    g = np.linspace(0, L, chi_f.shape[0])
    ax.contour(g, g, chi_f, levels=[0.5], colors='k', linewidths=0.7)
    ax.set_title(r'DNS $\omega^{*}$')

    # ---- panel 2: fDNS, smeared interior SHOWN, chi contours + inset
    ax = axes[1]
    ax.imshow(ws_c, origin='lower', cmap=cmap, vmin=-VLIM, vmax=VLIM,
              extent=[0, L, 0, L], interpolation='nearest')
    gc = (np.arange(chi_c.shape[0]) + 0.0) * L / chi_c.shape[0]
    ax.contour(gc, gc, chi_c, levels=[0.1, 0.5, 0.9], colors='k',
               linewidths=0.6)
    ax.set_title(r'fDNS $\bar{\omega}^{*}$')
    # body zoom inset (same as the delivered 2-panel figure)
    xc = yc = 12.550136990903122
    hw = 2.2
    axi = ax.inset_axes([0.52, 0.55, 0.44, 0.44])
    axi.imshow(ws_c, origin='lower', cmap=cmap, vmin=-VLIM, vmax=VLIM,
               extent=[0, L, 0, L], interpolation='nearest')
    axi.contour(gc, gc, chi_c, levels=[0.1, 0.5, 0.9], colors='k',
                linewidths=0.8)
    axi.set_xlim(xc - hw, xc + hw)
    axi.set_ylim(yc - hw, yc + hw)
    axi.set_xticks([])
    axi.set_yticks([])
    ax.indicate_inset_zoom(axi, edgecolor='0.35')

    # ---- panel 3: fDNS, display convention (body + sponge blanked)
    ax = axes[2]
    hide = (chi_c > 0.5) | (csp_c > 1e-2)
    m = np.ma.masked_where(hide, ws_c)
    ax.imshow(m, origin='lower', cmap=cmap, vmin=-VLIM, vmax=VLIM,
              extent=[0, L, 0, L], interpolation='nearest')
    ax.contour(gc, gc, chi_c, levels=[0.5], colors='k', linewidths=0.7)
    ax.set_title(r'fDNS $\bar{\omega}^{*}$, $\bar{\chi}\leq 0.5$')

    for ax in axes:
        ax.set_aspect('equal')
        ax.set_xlabel(r'$x$')
        ax.set_xlim(0, L)
        ax.set_ylim(0, L)
    axes[0].set_ylabel(r'$y$')
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.012)
    cb.set_label(r'$\omega^{*}=\omega\,D/U$')

    out = os.path.join(FIGS, 'dns_fdns_smearing.png')
    raise RuntimeError(
        'RETIRED PRODUCER (2026-08-13).  pp_sgs_ieee_figs.py:build_smearing '
        'is the SOLE producer of dns_fdns_smearing.png; see its entry in '
        'paper/sgs_ieee/figs/figure_record.json.  Writing it from here would '
        'silently revert the per-panel raster anti-alias prefilter (the DNS '
        'panel decimates 3.782:1 and aliases without it), the white body '
        'interiors, and the omega D_chi/U(t) colorbar label, and would '
        'reinstate the banned star.  L009: one artifact, one producer.')
    fig.savefig(out, dpi=170)
    plt.close(fig)

    sat_f = float((np.abs(ws_f[chi_f <= 0.5]) > VLIM).mean())
    sat_c = float((np.abs(ws_c[(chi_c <= 0.5) & (csp_c <= 1e-2)])
                   > VLIM).mean())
    rec_path = os.path.join(FIGS, 'figure_record.json')
    rec = json.load(open(rec_path))
    rec['dns_fdns_smearing.png'] = dict(
        inputs=[DNS_FRAME,
                os.path.join(PULL, '02_jonly_true_subgrid.npz'),
                os.path.join(PULL, 'chi_obs_coarse.npz')],
        computed=('3-panel: (1) raw 2048^2 DNS omega* at t=%.4f (frame '
                  'sliced on mseas by metrics.nearest_frame, provenance in '
                  'the frame npz; fine chi>0.5 blanked -- the sharp body), '
                  '(2) stored fDNS omega_bar* frame t=%.4f with the '
                  'filter-smeared interior SHOWN, chi contours 0.1/0.5/0.9 '
                  '+ body zoom inset, (3) the display convention: '
                  'chi>0.5 and chi_sponge>1e-2 blanked (CONVENTIONS 15, '
                  'display only). omega* = omega D/U, D=1.248409, U '
                  'instantaneous per leg; scale +-1.5 (3a short-horizon '
                  'pick), seismic, aspect-equal, math-only canvas. '
                  'DNS/fDNS pairing offset %.4f t.u. Saturating '
                  'fractions: DNS %.4f, fDNS %.4f.'
                  % (t_dns, t_fd, dt_pair, sat_f, sat_c)),
        fallback=None)
    json.dump(rec, open(rec_path, 'w'), indent=1)
    print('wrote', out, 'pairing offset', dt_pair,
          'sat DNS %.4f fDNS %.4f' % (sat_f, sat_c))


if __name__ == '__main__':
    main()
