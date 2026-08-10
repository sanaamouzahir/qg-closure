"""plot_newcase_cape_geometry.py -- APPROVAL FIGURE for the new cape geometry.

Draws the PROPOSED taller/thinner cape (FPCape-const_tall) against the
existing FPCape-const cape, on the fine 2048^2 raster the solver will use
and on the 256^2 coarse chi the LES sees.

PROVENANCE (L011).  Every chi array plotted here was produced BY THE SOLVER,
not by a rasteriser written for the plot:

  * old chi_fine    : FPCape-const/DNS_FR.npz['chi_obs'] -- the production
                      member's own stored obstacle field.
  * new chi_fine    : PREFLIGHT_newcases/FPCape-const_tall/DNS_FR.npz
                      ['chi_obs'] -- from a 80-step run of run_qg.py with
                      the EXACT override string the production run will use
                      (only qg.time.T / save_rate differ).  So the geometry
                      plotted IS the geometry the solver will use.
  * coarse chi      : G[chi_fine] via refilter_specg.SpecGaussFilter
                      (scale 8, alpha 1.5, delta_les 1.5) -- the deployed
                      chain.  Verified in the same run: the recomputed
                      G[chi_fine] for FPCape-const equals the chi_obs_bar
                      STORED in DNS_LES_s8_specg_jac32_dl15.npz to
                      max|d| = 0.0 (L008 cross-boundary check).

CONVENTIONS.  s1b math-only canvas: no English prose on the figure; symbols,
units and station values only.  Sidecar carries provenance/population.
Sequential mask fields use a monotone map (not seismic -- seismic is the
ruled map for SIGNED vorticity, s3a; chi is in [0,1]).  Panels are
aspect-preserving (rule 10), never stretched.

Usage (local):
    python plot_newcase_cape_geometry.py <dir with the pulled npz/json> \
        --out <png>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

L_DOM = 25.132741228718345
D_OLD = 2.647116211854253          # PATHS.md timing table, coarse-chi D
COLD = '0.30'
CNEW = '#c1272d'
XLIM = (3.15, 6.95)          # overridable per case (--xlim / --ylim)
YLIM = (0.0, 6.65)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('--out', required=True)
    ap.add_argument('--crop-old', default='crop_cape_old.npz')
    ap.add_argument('--crop-new', default='crop_cape_new.npz')
    ap.add_argument('--geom-npz', default='geom_cape.npz')
    ap.add_argument('--geom-json', default='geom_cape.json')
    ap.add_argument('--new-label', default='FPCape-const_tall')
    ap.add_argument('--xlim', type=float, nargs=2, default=list(XLIM))
    ap.add_argument('--ylim', type=float, nargs=2, default=list(YLIM))
    ap.add_argument('--zoom-half', type=float, nargs=2, default=[0.28, 0.26],
                    help='tip-zoom half-width in x and drop in y')
    ap.add_argument('--r-tip', type=float, required=True)
    ap.add_argument('--up-old', type=float, required=True,
                    help='measured upstream clearance / D, old cape')
    ap.add_argument('--up-new', type=float, required=True)
    ap.add_argument('--ys-new', required=True)
    ap.add_argument('--hratio', type=float, nargs=2, default=[1.62, 1.0])
    ap.add_argument('--figsize', type=float, nargs=2, default=[16.0, 10.6])
    ap.add_argument('--xs-new', required=True)
    a = ap.parse_args()
    s = Path(a.src)
    XL = tuple(a.xlim); YL = tuple(a.ylim)
    NEWL = a.new_label

    co = np.load(s / a.crop_old, allow_pickle=True)
    cn = np.load(s / a.crop_new, allow_pickle=True)
    gz = np.load(s / a.geom_npz)
    G = json.load(open(s / a.geom_json))
    o, n, R = G['old'], G['new'], G['ratios']

    dx = float(co['dx'])
    ext = [float(co['x0']), float(co['x1']), float(co['y0']), float(co['y1'])]
    xo = np.linspace(ext[0], ext[1], co['chi'].shape[1])
    yo = np.linspace(ext[2], ext[3], co['chi'].shape[0])
    xs_f = (np.arange(2048) + 0.5) * dx

    fig = plt.figure(figsize=tuple(a.figsize))
    gs = fig.add_gridspec(2, 4, height_ratios=list(a.hratio),
                          hspace=0.22, wspace=0.30,
                          left=0.045, right=0.99, top=0.955, bottom=0.055)

    # ---------------- A: fine raster, both bodies ------------------------- #
    axA = fig.add_subplot(gs[0, 0])
    axA.contourf(xo, yo, np.asarray(co['chi']), levels=[0.5, 1.01],
                 colors=['0.72'])
    axA.contour(xo, yo, np.asarray(co['chi']), levels=[0.5], colors=COLD,
                linewidths=1.5, linestyles='--')
    axA.contourf(xo, yo, np.asarray(cn['chi']), levels=[0.5, 1.01],
                 colors=[CNEW], alpha=0.45)
    axA.contour(xo, yo, np.asarray(cn['chi']), levels=[0.5], colors=CNEW,
                linewidths=1.7)
    for (yv, col, lab, dy) in ((o['height_max'], COLD, r'$h=%.3f$', -0.30),
                               (n['height_max'], CNEW, r'$h=%.3f$', 0.10)):
        axA.axhline(yv, color=col, lw=0.8, ls=':')
        axA.text(XL[1] - 0.06, yv + dy, lab % yv, color=col,
                 ha='right', va='bottom', fontsize=10)
    for (d, col, dy) in ((o, COLD, 0.10), (n, CNEW, -0.24)):
        yy = 0.5 * d['height_max']
        w = d['width_at_half_height']
        xc = d['x_at_peak']
        axA.annotate('', xy=(xc - w / 2, yy), xytext=(xc + w / 2, yy),
                     arrowprops=dict(arrowstyle='<->', color=col, lw=1.3))
        axA.text(xc, yy + dy, r'$w_{1/2}=%.3f$' % w, color=col, ha='center',
                 fontsize=9.5)
    zh, zv = a.zoom_half
    axA.add_patch(Rectangle((n['x_at_peak'] - zh, n['height_max'] - zv),
                            2 * zh, zv + 0.12, fill=False, ec='k', lw=1.0))
    axA.set_xlim(*XL); axA.set_ylim(*YL); axA.set_aspect('equal')
    axA.set_xlabel(r'$x$'); axA.set_ylabel(r'$y$')
    axA.set_title(r'$\chi_{\rm obs}$   $N=2048^2$   $\Delta x=0.012272$',
                  fontsize=10.5)
    axA.plot([], [], color=COLD, ls='--', lw=1.5, label='FPCape-const')
    axA.plot([], [], color=CNEW, lw=1.7, label=NEWL)
    axA.legend(loc='upper left', fontsize=9, frameon=False, handlelength=1.9)

    # ---------------- B: coarse chi (what the LES sees) ------------------- #
    dxc = L_DOM / 256
    xc_ax = (np.arange(256) + 0.5) * dxc
    for j, (key, ttl, col, d) in enumerate(
            (('old_chi_coarse', 'FPCape-const', COLD, o),
             ('new_chi_coarse', NEWL, CNEW, n))):
        ax = fig.add_subplot(gs[0, 1 + j])
        im = ax.pcolormesh(xc_ax, xc_ax, gz[key], cmap='Greys',
                           vmin=0, vmax=1.0, shading='nearest')
        ax.contour(xc_ax, xc_ax, gz[key], levels=[0.5], colors=col,
                   linewidths=1.5)
        ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect('equal')
        ax.set_xlabel(r'$x$'); ax.set_ylabel(r'$y$')
        ax.set_title(r'$G[\chi_{\rm obs}]$   $256^2$   '
                     r'$\Delta x_c=0.098175$', fontsize=10.5)
        ax.text(0.04, 0.955,
                ttl + '\n' + r'$D=%.4f$' % d['D_coarse'] + '\n'
                + r'$A_c=%.4f$' % d['area_coarse'] + '\n'
                + r'$w_{1/2}/\Delta x_c=%.2f$' % d['cells_across_half_width_coarse'],
                transform=ax.transAxes, va='top', fontsize=9.5, color=col)
        cb = fig.colorbar(im, ax=ax, fraction=0.040, pad=0.02)
        cb.ax.tick_params(labelsize=8)

    # ---------------- A2: tip zoom, single cells -------------------------- #
    axZ = fig.add_subplot(gs[0, 3])
    zx0, zx1 = n['x_at_peak'] - zh, n['x_at_peak'] + zh
    zy0, zy1 = n['height_max'] - zv, n['height_max'] + 0.12
    ix0 = int((zx0 - ext[0]) / dx); ix1 = int((zx1 - ext[0]) / dx)
    iy0 = int((zy0 - ext[2]) / dx); iy1 = int((zy1 - ext[2]) / dx)
    sub = np.asarray(cn['chi'])[iy0:iy1, ix0:ix1]
    zext = [ext[0] + ix0 * dx, ext[0] + ix1 * dx,
            ext[2] + iy0 * dx, ext[2] + iy1 * dx]
    axZ.imshow(sub, origin='lower', cmap='Greys', vmin=0, vmax=1.0,
               extent=zext, interpolation='nearest')
    for gxi in range(ix0, ix1 + 1, 4):
        axZ.axvline(ext[0] + gxi * dx, color='#3b6ea5', lw=0.3, alpha=0.5)
    for gyi in range(iy0, iy1 + 1, 4):
        axZ.axhline(ext[2] + gyi * dx, color='#3b6ea5', lw=0.3, alpha=0.5)
    axZ.set_xlim(zext[0], zext[1]); axZ.set_ylim(zext[2], zext[3])
    axZ.set_aspect('equal')
    axZ.set_xlabel(r'$x$'); axZ.set_ylabel(r'$y$')
    axZ.set_title(r'tip,  gridlines every $4\Delta x$', fontsize=10.5)
    axZ.text(0.04, 0.95,
             r'$R_{\rm tip}=x_s^2/(y_s|f^{\prime\prime}(0)|)$'
             '\n' + r'$=%.5f=%.2f\,\Delta x$' % (a.r_tip, a.r_tip / dx),
             transform=axZ.transAxes, fontsize=9.5, va='top', color=CNEW)

    # ---------------- C: height profile ----------------------------------- #
    axP = fig.add_subplot(gs[1, :2])
    axP.plot(xs_f, gz['old_chi_fine_col'], color=COLD, lw=1.6, ls='--',
             label='FPCape-const')
    axP.plot(xs_f, gz['new_chi_fine_col'], color=CNEW, lw=2.0, label=NEWL)
    axP.set_xlim(XL[0] - 0.9, XL[1] + 0.9); axP.set_ylim(0, YL[1] * 0.995)
    axP.set_xlabel(r'$x$'); axP.set_ylabel(r'$h(x)$')
    axP.grid(alpha=0.25, lw=0.5)
    axP.legend(fontsize=9.5, frameon=False, loc='upper right')
    axP.text(0.02, 0.95,
             r'$\int h\,dx = %.4f \to %.4f$   $(\times %.4f)$'
             % (o['area_fine'], n['area_fine'], R['area_fine']) + '\n'
             + r'$h(x)=y_s\,e^{-s^2}\cos^2(\pi s/4),\;\; s=(x-x_c)/x_s$',
             transform=axP.transAxes, va='top', fontsize=10)
    axT2 = axP.twiny()
    axT2.set_xlim((XL[0] - 0.9) / D_OLD, (XL[1] + 0.9) / D_OLD)
    axT2.set_xlabel(r'$x/D$', fontsize=10)

    # ---------------- D: number table ------------------------------------- #
    axT = fig.add_subplot(gs[1, 2:])
    axT.axis('off')
    rows = [
        (r'$y_{s}$', '4.0', a.ys_new, f"{float(a.ys_new) / 4.0:.4f}"),
        (r'$x_{s}$', '1.0', a.xs_new, f"{float(a.xs_new):.4f}"),
        (r'$x_{\rm support}$', '2.0', '2.0', '1.0000'),
        (r'$h_{\max}$', f"{o['height_max']:.4f}", f"{n['height_max']:.4f}",
         f"{R['height']:.4f}"),
        (r'$w_{1/2}$', f"{o['width_at_half_height']:.4f}",
         f"{n['width_at_half_height']:.4f}", f"{R['width_at_half_height']:.4f}"),
        (r'base width', f"{o['base_width']:.4f}", f"{n['base_width']:.4f}",
         f"{R['base_width']:.4f}"),
        (r'$h_{\max}/w_{1/2}$', f"{o['aspect_h_over_halfwidth']:.4f}",
         f"{n['aspect_h_over_halfwidth']:.4f}",
         f"{n['aspect_h_over_halfwidth'] / o['aspect_h_over_halfwidth']:.4f}"),
        (r'$A$  ($\chi>0.5$, fine)', f"{o['area_fine']:.4f}",
         f"{n['area_fine']:.4f}", f"{R['area_fine']:.4f}"),
        (r'$D=2\sqrt{A_c/\pi}$', f"{o['D_coarse']:.4f}",
         f"{n['D_coarse']:.4f}", f"{R['D_coarse']:.4f}"),
        (r'$h_{\max}/D$', f"{o['height_max'] / o['D_coarse']:.4f}",
         f"{n['height_max'] / n['D_coarse']:.4f}",
         f"{(n['height_max'] / n['D_coarse']) / (o['height_max'] / o['D_coarse']):.4f}"),
        (r'$w_{1/2}/D$', f"{o['width_at_half_height'] / o['D_coarse']:.4f}",
         f"{n['width_at_half_height'] / n['D_coarse']:.4f}",
         f"{(n['width_at_half_height'] / n['D_coarse']) / (o['width_at_half_height'] / o['D_coarse']):.4f}"),
        (r'$w_{1/2}/\Delta x$', f"{o['cells_across_half_width_fine']:.1f}",
         f"{n['cells_across_half_width_fine']:.1f}",
         f"{n['cells_across_half_width_fine'] / o['cells_across_half_width_fine']:.4f}"),
        (r'$w_{1/2}/\Delta x_c$', f"{o['cells_across_half_width_coarse']:.2f}",
         f"{n['cells_across_half_width_coarse']:.2f}",
         f"{n['cells_across_half_width_coarse'] / o['cells_across_half_width_coarse']:.4f}"),
        (r'$T_{\rm shed}=D/(0.21U)$', f"{o['D_coarse'] / 0.42:.4f}",
         f"{n['D_coarse'] / 0.42:.4f}", f"{R['D_coarse']:.4f}"),
        (r'$Re_D=UD/\nu$', f"{2 * o['D_coarse'] / 6.4443e-4:.0f}",
         f"{2 * n['D_coarse'] / 6.4443e-4:.0f}", f"{R['D_coarse']:.4f}"),
        (r'$R_{\rm tip}/\Delta x$', '6.30', f"{a.r_tip / dx:.2f}",
         f"{(a.r_tip / dx) / 6.30:.4f}"),
        (r'$y_{\rm centroid}/D$',
         f"{o['clearance']['fine']['y_centroid_over_D']:.4f}",
         f"{n['clearance']['fine']['y_centroid_over_D']:.4f}",
         f"{n['clearance']['fine']['y_centroid_over_D'] / o['clearance']['fine']['y_centroid_over_D']:.4f}"),
        (r'upstream clearance$/D$',
         f"{a.up_old:.4f}", f"{a.up_new:.4f}",
         f"{a.up_new / a.up_old:.4f}"),
        (r'$\max\chi_{\rm sponge}$ on body', '0.0', '0.0', '--'),
    ]
    colx = [0.00, 0.40, 0.62, 0.86]
    hdr = ['', 'FPCape-const', NEWL, 'new/old']
    hcol = ['k', COLD, CNEW, 'k']
    for cxi, h, hc in zip(colx, hdr, hcol):
        axT.text(cxi, 1.005, h, fontsize=10, color=hc, fontweight='bold',
                 transform=axT.transAxes, va='top')
    for i, r in enumerate(rows):
        yy = 0.945 - i * 0.0515
        for cxi, cell, cc in zip(colx, r, ['k', COLD, CNEW, 'k']):
            axT.text(cxi, yy, cell, fontsize=9.0, transform=axT.transAxes,
                     va='top', color=cc)

    fig.savefig(a.out, dpi=165)
    print(f'wrote {a.out}')


if __name__ == '__main__':
    main()
