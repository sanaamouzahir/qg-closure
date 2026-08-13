"""pp_overview_geometry.py -- three DNS overview figures, one per geometry.

NEW MODULE (2026-08-10).  It shares no state with the delivered per-case
figure sets; it imports `arm_palette` for the one ruled DNS line style and
nothing else from the battery.

WHAT IT DRAWS.  Per geometry, a 2x3 canvas:

    col 1   raw DNS vorticity, omega* , at the SHORT horizon (~3 T_shed)
    col 2   raw DNS vorticity, omega* , at the LONG horizon
    col 3   Re(t) for that member, with the defining expression in LaTeX

    row 1   the BASELINE member
    row 2   the OOD member

and the three figures carry three DIFFERENT out-of-distribution axes:

    FPC    baseline FPC-const          OOD FPC-telS-A          FORCING
    cape   baseline FPCape-const       OOD FPCape-const_short  BODY SHAPE
    sub    baseline FPSub-sail_3900    OOD FPSub-sail_6000     REYNOLDS NUMBER

PROVENANCE.  Fields are the RAW 2048^2 DNS (`DNS.npy`, channel 0, the
uncompressed per-save record), NOT the filtered fDNS product.  Frames are
addressed by t = j*frame_dt, a mapping VERIFIED against the `times.npy`
stored inside each member's `DNS_FR.npz` rather than assumed.  The body
outline is the member's OWN stored fine `chi_obs` (also from `DNS_FR.npz`)
contoured at 0.5 -- never a re-implementation of the geometry rasterizer.

TIMES.  t_floor and T_shed are read verbatim from each member's own arm
`meta.json`; no value is re-derived and no value is shared between members.
Two binding constraints shape the choice and both are recorded per panel in
the sidecar: (a) no frame at simulation time t <= 30; (b) where the DNS
record is too short for the requested horizon the row falls back to the
LONGEST horizon BOTH of its members actually hold, so the two rows stay
comparable, rather than silently substituting a different physical time
(CONVENTIONS s8).

CONVENTIONS.  s3 non-dimensionalisation (omega* = omega D / U(t), D from
the member's chi_obs, U(t) from its own inlet table); s3a fixed symmetric
0-centred FIELD scale (257-level `bwr` -- seismic is reserved for ERROR
maps, Sanaa 2026-08-12), aspect-preserving, origin lower, masked pixels blank;
s1b math-only canvas -- the population and every caveat live in the
sidecar, not on the figure.
"""

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_palette  # noqa: E402  -- the one ruled DNS colour/dash

L_DOMAIN = 25.132741228718345          # 8*pi, all three geometries
D_CYL = 1.256637061435918              # shared modulation reference length
T_MIN = 30.0                           # binding: no frame at t <= 30

# ---------------------------------------------------------------- members
# t_floor / T_shed / D verbatim from each member's OWN arm meta.json.
# nu from the member's OWN config.yaml (NOT the inlet table's nu -- the
# table was generated once at the nominal nu and its stored Re column is
# therefore WRONG for any member whose nu was changed; sail_6000 is one).
MEMBERS = {
    'FPC-const': dict(
        t_floor=44.55, T_shed=2.9724018557226906, D=1.24840877940353,
        nu=0.00064443,
        expr=[r'$U(t)=U_{0}=2$', r'$\nu=6.444\times10^{-4}$',
              r'$Re=3900$']),
    'FPC-telS-A': dict(
        t_floor=44.55, T_shed=2.815435513740509, D=1.24840877940353,
        nu=0.00064443,
        expr=[r'$Re(t)\in\{2200,\,5600\},\;t>T_{w}$',
              r'$\Delta t_{sw}\sim\mathrm{Exp}(\tau_{d}),\;\tau_{d}=11.97$',
              r'$Re=3900,\;t<T_{w}=30$']),
    'FPCape-const': dict(
        t_floor=45.00, T_shed=6.302657647272031, D=2.647116211854253,
        nu=0.00064443,
        expr=[r'$U(t)=U_{0}=2$', r'$Re=3900$',
              r'$\ell_{x}=1.0,\;\ell_{y}=4.0$']),
    'FPCape-const_short': dict(
        t_floor=10.35, T_shed=6.3356849003810565, D=2.6609876581600522,
        nu=0.00064443,
        expr=[r'$U(t)=U_{0}=2$', r'$Re=3900$',
              r'$\ell_{x}=1.5,\;\ell_{y}=2.667$']),
    'FPSub-sail_3900': dict(
        t_floor=45.00, T_shed=9.332711219385095, D=3.9197387121417395,
        nu=0.00064443,
        expr=[r'$U(t)=U_{0}=2$', r'$\nu=6.444\times10^{-4}$',
              r'$Re=3900$']),
    'FPSub-sail_6000': dict(
        t_floor=5.85, T_shed=9.332711219385121, D=3.9197387121417395,
        nu=0.0004188666666666667,
        expr=[r'$U(t)=U_{0}=2$', r'$\nu=4.189\times10^{-4}$',
              r'$Re=6000$']),
}

# vmax per FIGURE (not per panel): one scale so all four field panels of a
# figure are directly comparable.  Chosen by CONVENTIONS s3a's own criterion
# -- ~1% saturation on the valid population -- i.e. the smallest round value
# at or above the 99th percentile of |omega*| over every panel in the figure.
# Measured p99 (fine DNS, chi_obs<=0.5): FPC 1.17-2.10, cape 8.41-11.33,
# sub 9.45-11.07.  For FPC the resulting +-3 IS s3a's ruled long-horizon
# value; cape and sub had no ruled limit and these are proposed, not ratified.
#
# 2026-08-10 REVISION (Sanaa): cape and submarine vmax are RULED at 15, which
# supersedes the 11 derived above and the ratification question that went with
# it. FPC stays at 3. The derivation is kept because the resulting saturating
# fractions are now well BELOW the ~1% criterion and the sidecar records that.
#
# CAPE TOP MASK. The top sponge tapers back to zero at the domain edge, so a
# thin band of vorticity at the very top wall is never damped -- that is the
# "fluid at the top that should not be there". The cape panels blank the whole
# top sponge zone, y >= 20.715 (y/Ly = 0.8242), taken from the members' OWN
# stored `chi_sponge_bar` at the project's rig-mask threshold 1e-2 (both cape
# members give the identical edge). The cape wake lives entirely below y = 10,
# so nothing physical is removed.
CAPE_SPONGE_Y = 20.715

# Row titles are REQUIRED text (Sanaa, 2026-08-10) and override the math-only
# canvas rule of CONVENTIONS s1b. Verbatim, not rephrased, IND/OOD not expanded.
#
# vmax is per row, but every figure currently SHARES one value across its two
# rows, so all four field panels of a figure are directly comparable by colour
# intensity. FPC was briefly split 3 / 1.5; that is superseded -- both FPC rows
# are now 1.5 (Sanaa, 2026-08-10, final).
_IND = 'IND Re, IND flow conditions, IND geometry'
FIGURES = {
    'FPC': dict(rows=['FPC-const', 'FPC-telS-A'], vmax=[1.5, 1.5],
                fname='overview_FPC.png', mask_above_y=None,
                titles=[_IND, 'IND Re, OOD flow conditions, IND geometry']),
    'cape': dict(rows=['FPCape-const', 'FPCape-const_short'], vmax=[15.0, 15.0],
                 fname='overview_cape.png', mask_above_y=CAPE_SPONGE_Y,
                 titles=[_IND, 'IND Re, IND flow conditions, OOD geometry']),
    'sub': dict(rows=['FPSub-sail_3900', 'FPSub-sail_6000'], vmax=[15.0, 15.0],
                fname='overview_submarine.png', mask_above_y=None,
                titles=[_IND, 'OOD Re, IND flow conditions, IND geometry']),
}


def load(data_dir, member):
    d = np.load(os.path.join(data_dir, member + '.npz'))
    return {k: d[k] for k in d.files}


def _field_panel(ax, omega, chi, D, U, vmax, mask_above_y=None):
    """omega* on a fixed symmetric FIELD scale, body blanked and outlined.

    Returns the saturating fraction on the valid population, so the clip is
    reported rather than hidden (CONVENTIONS s3a).  `mask_above_y` blanks the
    top sponge zone (cape); it leaves the population as well as the canvas, so
    the reported fraction is the fraction of what is actually SHOWN.
    """
    body = chi > 0.5
    if mask_above_y is not None:
        yy = np.linspace(0.0, L_DOMAIN, chi.shape[0])[:, None]
        body = body | (yy >= mask_above_y)
    ostar = omega * (D / U)
    sat = float((np.abs(ostar[~body]) > vmax).mean())

    # 257-level LUT: the centre bin is exact white, so 0 renders white
    # rather than the 256-entry LUT's pale pink (Sanaa 2026-08-12a).
    # bwr not seismic (Sanaa 2026-08-12b): omega* is a FLOW FIELD, and
    # seismic's ends are not mirror images -- (0,0,76) vs (128,0,0), 52/255
    # at saturation -- so a negative vortex would read darker than its
    # positive twin.  seismic is reserved for ERROR maps.
    cmap = plt.get_cmap('bwr', 257).copy()
    cmap.set_bad('white')                       # masked pixels blank, not zero
    m = np.ma.masked_where(body, ostar)

    im = ax.imshow(m, origin='lower', cmap=cmap, vmin=-vmax, vmax=vmax,
                   extent=[0.0, L_DOMAIN, 0.0, L_DOMAIN],
                   interpolation='nearest')
    ax.set_aspect('equal')                      # never stretch a field
    # geometry outline: the member's OWN stored chi_obs, contoured at 0.5
    g = np.linspace(0.0, L_DOMAIN, chi.shape[0])
    ax.contour(g, g, chi, levels=[0.5], colors='k', linewidths=0.9)
    ax.set_xlim(0.0, L_DOMAIN)
    # the blanked sponge zone is dropped from the axis too, so it reads as
    # excluded rather than as empty fluid
    ax.set_ylim(0.0, L_DOMAIN if mask_above_y is None else mask_above_y)
    ax.set_xticks([0, 8, 16, 24])
    ax.set_yticks([0, 8, 16, 24] if mask_above_y is None else [0, 8, 16])
    ax.tick_params(labelsize=8)
    return im, sat


def _stamp(ax, phase):
    """Panel time as a WHOLE multiple of the member's OWN T_shed.

    Absolute time is deliberately absent, and the multiple is rounded to an
    integer (Sanaa, 2026-08-10).

    round(), NOT int(): she asked for "int()" but gave 19.98 -> 20 as the
    example, and int() truncates (int(19.98) == 19), which contradicts her own
    example. Round-to-nearest is what reproduces the stated outcome.

    This is a LABEL-ONLY rounding. The exact phases stay in the sidecar and in
    panel_audit.json, so the honest numbers -- cape-short at 3.13, the 11.78 /
    11.79 long horizons that stand in for an unavailable 20 -- remain on record.
    """
    ax.text(0.03, 0.965, '$%d\\,\\bar{T}_{\\mathrm{shed}}$' % round(phase),
            transform=ax.transAxes, va='top', ha='left', fontsize=10.5,
            bbox=dict(fc='white', ec='0.6', lw=0.5, alpha=0.9, pad=2.6))


def _re_curve(rec, spec):
    """Re(t) = U(t) D_cyl / nu, from the member's OWN inlet table.

    The table's stored Re column is NOT used: it was generated once at the
    nominal nu and is wrong for any member whose nu differs (sail_6000).
    """
    return (rec['u_t'].astype(np.float64),
            rec['u_U'].astype(np.float64) * D_CYL / spec['nu'])


def _re_panel(ax, rec, spec, t_panels, ylim, xmax):
    st = arm_palette.by_token['DNS']
    t, re = _re_curve(rec, spec)

    ax.plot(t, re, color=st['color'], ls=st['ls'], lw=st['lw'])
    for tp in t_panels:
        ax.axvline(tp, color='0.45', ls=':', lw=1.1)
    ax.axvspan(0.0, T_MIN, color='0.85', alpha=0.55, lw=0)   # t<=30 excluded

    lo, hi = float(re.min()), float(re.max())
    # ONE y-range for both rows of a figure: the baseline-vs-OOD contrast
    # (flat vs switching, 3900 vs 6000) is the point and a per-row autoscale
    # would hide it.
    ax.set_ylim(*ylim)
    ax.set_xlim(0.0, xmax)
    ax.set_xlabel(r'$t$', fontsize=11)
    ax.set_ylabel(r'$Re$', fontsize=11)
    ax.tick_params(labelsize=8)
    ax.grid(True, alpha=0.25, lw=0.5)

    ax.text(0.97, 0.955, r'$Re(t)=U(t)\,D_{c}/\nu$', transform=ax.transAxes,
            va='top', ha='right', fontsize=11.5,
            bbox=dict(fc='white', ec='0.6', lw=0.5, alpha=0.92, pad=3))
    ax.text(0.97, 0.80, '\n'.join(spec['expr']), transform=ax.transAxes,
            va='top', ha='right', fontsize=9.5, linespacing=1.5,
            bbox=dict(fc='white', ec='0.75', lw=0.5, alpha=0.92, pad=3))
    return lo, hi


def build(fig_key, data_dir, out_dir):
    cfg = FIGURES[fig_key]
    recs = {m: load(data_dir, m) for m in cfg['rows']}

    # ONE Re y-range for the whole figure (see _re_panel), and one x-range:
    # the records differ in length, so a shared x would compress the longer
    # one -- x is therefore per-row, y is shared.
    _lohi = []
    for m in cfg['rows']:
        _, _re = _re_curve(recs[m], MEMBERS[m])
        _lohi += [float(_re.min()), float(_re.max())]
    _lo, _hi = min(_lohi), max(_lohi)
    _pad = max(0.14 * (_hi - _lo), 300.0)
    ylim = (_lo - _pad, _hi + _pad)

    fig = plt.figure(figsize=(16.0, 9.6))
    # col 3 is an empty spacer: without it the colorbar's rotated label and
    # the Re panel's y-label overlap.
    gs = GridSpec(2, 5, figure=fig, width_ratios=[1, 1, 0.045, 0.20, 1.05],
                  wspace=0.26, hspace=0.26,
                  left=0.042, right=0.985, top=0.945, bottom=0.06)

    audit = []
    im = None
    for r, member in enumerate(cfg['rows']):
        rec, spec = recs[member], MEMBERS[member]
        vmax = cfg['vmax'][r]          # per ROW, not per figure (FPC: 3 / 1.5)
        fax = []
        for c in (0, 1):
            ax = fig.add_subplot(gs[r, c])
            fax.append(ax)
            im, sat = _field_panel(ax, rec['omega'][c], rec['chi_obs'],
                                   spec['D'], float(rec['U_panel'][c]), vmax,
                                   mask_above_y=cfg['mask_above_y'])
            _stamp(ax, float(rec['phase'][c]))
            if r == 1:
                ax.set_xlabel(r'$x$', fontsize=11)
            if c == 0:
                ax.set_ylabel(r'$y$', fontsize=11)
            audit.append(dict(member=member, col=c,
                              t=float(rec['t_panel'][c]),
                              phase=float(rec['phase'][c]),
                              U=float(rec['U_panel'][c]),
                              D=spec['D'], vmax=vmax, sat_frac=sat))

        cax = fig.add_subplot(gs[r, 2])
        cb = fig.colorbar(im, cax=cax)
        # no star superscript on any variable (Sanaa 2026-08-12); the scale
        # is stated as its expression
        cb.set_label(r'$\omega D/U(t)$', fontsize=10)
        cb.ax.tick_params(labelsize=8)

        axr = fig.add_subplot(gs[r, 4])
        lo, hi = _re_panel(axr, rec, spec, [float(x) for x in rec['t_panel']],
                           ylim, float(rec['u_t'].max()))
        audit[-1]['Re_range'] = [lo, hi]

        # required row title, centred over the two field panels
        p0, p1 = fax[0].get_position(), fax[1].get_position()
        fig.text(0.5 * (p0.x0 + p1.x1), p0.y1 + 0.012, cfg['titles'][r],
                 ha='center', va='bottom', fontsize=14)

    os.makedirs(out_dir, exist_ok=True)
    png = os.path.join(out_dir, cfg['fname'])
    fig.savefig(png, dpi=170)
    plt.close(fig)
    return png, audit


def main():
    data_dir = sys.argv[1]
    out_dir = sys.argv[2]
    allaudit = {}
    for key in FIGURES:
        png, audit = build(key, data_dir, out_dir)
        allaudit[key] = audit
        print('wrote', png)
    with open(os.path.join(out_dir, 'panel_audit.json'), 'w') as f:
        json.dump(allaudit, f, indent=1)
    for k, a in allaudit.items():
        for p in a:
            print('%-20s col%d t=%8.3f  %6.3f T_shed  U=%.4f  vmax=%.1f '
                  'sat=%.3f%%' % (p['member'], p['col'], p['t'], p['phase'],
                                  p['U'], p['vmax'], 100 * p['sat_frac']))


if __name__ == '__main__':
    main()
