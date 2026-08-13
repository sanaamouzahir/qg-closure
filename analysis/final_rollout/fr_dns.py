"""fDNS against the unfiltered DNS -- experiment set 3.

STAGED AS COLUMN ACCUMULATORS on seven station columns of each member's
fine 2048^2 record.  So this set is profile statistics; there are no
fields, no spectra and no maps.  Nothing is ever synthesised for a member
that has no staging -- that is a gap card, never a substitute.

STATIONS ARE PER-MEMBER AND MUST BE.  The citable triple 1.06 / 1.54 /
2.02 is common to all three geometries and is what these canvases draw,
but the staged sets around it are not interchangeable:

    member            x_c      D        valid x/D extent   staged x/D
    FPC-const        12.5501  1.2484    -9.15 ..  9.65     -5 .. 8
    FPCape-const      5.0250  2.6471    -1.47 ..  6.84     -1 .. 6
    FPSub-sail_3900   7.4361  3.9197    -1.61 ..  4.00     -1 .. 3.5

FPC's x/D = 8 is x = 26.2 on cape against L = 25.13: reusing FPC's set
there would wrap through the periodic seam and silently sample the INLET.
Every staged product therefore carries its MEMBER, its STATIONS_XD and its
VALID_XD_EXTENT, and all three are asserted on load, so a chunk of one
geometry cannot reach another's canvas.

TWO GRIDS, ONE PHYSICAL CUT.  fDNS lives on the coarse 256^2 mesh and DNS
on the fine 2048^2 one, so the same station x/D is a different column
index in each and each curve is sampled on its OWN mesh at the same
physical cut.

ONE VELOCITY CONVENTION, MEASURED NOT ASSUMED.  The staging records
`fine_u_mean_after` and `coarse_u_mean` (2.0 = U on the three
constant-inflow members, 1.0 on a star-path member), i.e. BOTH legs were
converted to the TOTAL convention before accumulation, so <u>/U tends to
1 in the free stream on both curves and no +1 is applied here.  Reading
that flag wrong is worth a whole free stream and has cost this campaign
three separate defects.

`U` IS THE DIVISOR THE STAGING CHOSE, NOT THE INLET SPEED.  On a
modulated-inflow member (FPC-telS-A) `combine.py` accumulates each frame
already divided by U(t) -- CONVENTIONS 3 is instantaneous -- and writes
`U = 1.0` EXACTLY, with the real inlet speed kept beside it as
`U_inlet_mean`.  Dividing by the inlet speed here as well would be the
L002 double conversion, so this module divides by whatever `U` the
staging wrote and by nothing else.

MOMENTS ARE CENTRAL (CONVENTIONS 13).  The staging divides by n_stats;
this module then forms <x^2> - <x>^2 and <xy> - <x><y>.  No raw second
moment reaches a canvas.

POPULATION.  This is truth against its own filtered copy -- the ARM-STATE
row of CONVENTIONS 2 -- so `m_rig` is the population.  The rig mask is
defined on the coarse mesh; the fine leg was accumulated on station
columns without a mask, so the two are matched PHYSICALLY: a fine sample
is drawn solid only where the coarse cell it falls in is valid, and faint
elsewhere.  (Cape needs this rather than a plain interval: its columns
carry a sponge band at y/D 7.30 .. 8.74 with valid flow on both sides, so
an interval taken from the column's min and max would swallow the sponge
silently.)
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import fr_core as C

SRC_DIR = r'C:\Users\mouza\Downloads\Plots_mean_statistics'
# FPC-const keeps the original unsuffixed name because that product was
# staged and delivered first; every later member is suffixed.  This table
# mirrors dns_fdns_staging/combine.STEM exactly.
SOURCE = {
    'FPC-const': os.path.join(SRC_DIR, 'mean_statistics_source.npz'),
    'FPCape-const': os.path.join(
        SRC_DIR, 'mean_statistics_source_FPCape-const.npz'),
    'FPSub-sail_3900': os.path.join(
        SRC_DIR, 'mean_statistics_source_FPSub-sail_3900.npz'),
    'FPC-telS-A': os.path.join(
        SRC_DIR, 'mean_statistics_source_FPC-telS-A.npz'),
}
KEYS = ('u', 'u2', 'v', 'v2', 'uv')

QUANT = (
    ('u_mean_total', C.U_MEAN_TOT),
    ('u_rms', C.U_RMS),
    ('v_rms', C.V_RMS),
    ('uu', C.UU),
    ('vv', C.VV),
    ('uv', C.UV),
)


def _central(m, which, U):
    mu, mu2, mv, mv2, muv = m
    if which == 'u_mean_total':
        return mu / U
    if which == 'u_rms':
        return np.sqrt(np.maximum(mu2 - mu * mu, 0.0)) / U
    if which == 'v_rms':
        return np.sqrt(np.maximum(mv2 - mv * mv, 0.0)) / U
    if which == 'uu':
        return (mu2 - mu * mu) / U ** 2
    if which == 'vv':
        return (mv2 - mv * mv) / U ** 2
    if which == 'uv':
        return (muv - mu * mv) / U ** 2
    raise KeyError(which)


def available(member):
    return member in SOURCE and os.path.exists(SOURCE[member])


def build(out, stations=None):
    member = C.MEMBER
    z = np.load(SOURCE[member], allow_pickle=True)
    xc, yc, dxc, dyc, D = [float(v) for v in z['geom']]
    U = float(z['U'][0])
    dxf = float(z['dx_fine'][0])
    n_frames = int(z['n_frames'][0])
    t_lo, t_hi = [float(v) for v in z['window']]
    valid = np.asarray(z['valid'], bool)
    fine = np.asarray(z['fine'], float)          # (5, n_station, Nf)
    coarse = np.asarray(z['coarse'], float)      # (5, Nc, Nc)
    sts = [float(s) for s in z['stations']]
    fine_cols = np.asarray(z['fine_cols'], int)
    Nc = coarse.shape[-1]
    Nf = fine.shape[-1]

    # ---- provenance asserts (L020: the product says which body it is) ----
    staged_member = (str(z['member'][0]) if 'member' in z.files else None)
    if staged_member is None:
        # the FPC product was staged before the accumulators emitted MEMBER;
        # tolerated for FPC alone and recorded as a gap, never as a check
        assert member == 'FPC-const', (
            'the staged product for %s carries no member key' % member)
    else:
        assert staged_member == member, (
            'the staged product carries member %s but fr_core is configured '
            'for %s -- these are different geometries and their station '
            'columns mean different things' % (staged_member, member))
    # D is the staging's own value derived from chi_obs, asserted against
    # the registry -- never DATASET_MANIFEST.md, which says 1.0 / 1.256637
    # for cape against the correct 2.6471 (a 7.01x error on any Pi*)
    assert abs(D - C.D_EXPECTED[member]) < 1e-3, (
        '%s: DNS staging D %.8f against the registry %.8f'
        % (member, D, C.D_EXPECTED[member]))
    assert abs(xc - C.G['xc']) < 1e-6 and abs(yc - C.G['yc']) < 1e-6, (
        '%s: DNS staging body centre (%.6f, %.6f) against the configured '
        '(%.6f, %.6f)' % (member, xc, yc, C.G['xc'], C.G['yc']))
    assert fine.shape[1] == len(sts) == len(fine_cols), (
        '%s: %d staged stations against %d fine columns'
        % (member, len(sts), len(fine_cols)))

    yc_f = (np.arange(Nf) + 0.5) * dxf
    yd_f = (yc_f - yc) / D
    yd_c = (np.arange(Nc) * dxc - yc) / D
    xd_c = (np.arange(Nc) * dxc - xc) / D

    # every staged station must sit inside the member's own valid x extent,
    # re-derived here from the masks that travelled with the product.
    #
    # TWO CELL CONVENTIONS, ON PURPOSE.  The rig places coarse cell i at
    # i*dx (nr_common.valid_mask_from_chi takes x_c = <index>*dx, and
    # fr_core.XD/YD follow it), and that is the axis every curve in this
    # deliverable is drawn on.  The STAGING reports its extent at the CELL
    # CENTRE, (i+0.5)*dx.  The two differ by half a coarse cell = 0.039 D
    # on FPC, 0.019 on cape, 0.013 on the submarine -- reporting only, since
    # no drawn curve uses the staged extent.  The check below is therefore
    # made in the staging's own convention, so that it compares two
    # measurements rather than two conventions.
    vcol = np.where(valid.any(axis=0))[0]
    xlo = float(xd_c[vcol.min()])
    xhi = float(xd_c[vcol.max()])
    xlo_cc = float(((vcol.min() + 0.5) * dxc - xc) / D)
    xhi_cc = float(((vcol.max() + 0.5) * dxc - xc) / D)
    if 'valid_xd_extent' in z.files:
        e = [float(v) for v in z['valid_xd_extent']]
        assert abs(e[0] - xlo_cc) < 5e-3 and abs(e[1] - xhi_cc) < 5e-3, (
            '%s: staged valid x/D extent %s against %.4f .. %.4f recomputed '
            'from the staged masks in the same (cell-centre) convention'
            % (member, e, xlo_cc, xhi_cc))
    for s in sts:
        assert xlo <= s <= xhi, (
            '%s: staged station x/D = %g is outside the valid extent '
            '[%.2f, %.2f] -- on this geometry that column wraps through the '
            'periodic seam' % (member, s, xlo, xhi))

    want = stations or C.G['stations']
    assert len(want) <= len(C.STATION_RAMP), (
        '%d stations against %d ramp steps' % (len(want),
                                               len(C.STATION_RAMP)))
    rows = []
    for q, lab in QUANT:
        # BOTH LAYOUTS SHIP (Sanaa 2026-08-07): all stations on one axes,
        # and one subplot per station with the compared legs inside it.
        # The curves are computed ONCE and drawn twice, so the two figures
        # cannot disagree.
        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        fig2, ax2 = plt.subplots(1, len(want), figsize=(4.6 * len(want), 4.6),
                                 sharey=True)
        ax2 = np.atleast_1d(ax2)
        # Sanaa 2026-08-07(a): the SAME two layouts on the FULL FRAME, with
        # the body and the sponge shaded and named instead of removed.  The
        # curves come from the same `_central` call as the m_rig pair, so
        # the two populations cannot disagree about a value -- only about
        # which rows are shown.
        fig3, ax3 = plt.subplots(figsize=(8.8, 5.2))
        fig4, ax4 = plt.subplots(1, len(want), figsize=(4.6 * len(want), 4.6),
                                 sharey=True)
        ax4 = np.atleast_1d(ax4)
        for si, xd in enumerate(want):
            j = int(np.argmin([abs(s - xd) for s in sts]))
            assert abs(sts[j] - xd) < 1e-6, (
                '%s: no staged station at x/D = %g (staged: %s)'
                % (member, xd, sts))
            ic = int(np.argmin(np.abs(xd_c - sts[j])))
            vc_full = _central([coarse[k][:, ic] for k in range(5)], q, U)
            vf = _central([fine[k][j] for k in range(5)], q, U)
            col = valid[:, ic]
            vc = np.where(col, vc_full, np.nan)
            # PER-CELL, not an interval: each fine sample inherits the
            # validity of the coarse cell it falls in, so a sponge band with
            # valid flow on both sides of it (cape, y/D 7.30 .. 8.74) is
            # excluded instead of being swallowed by a min/max span
            ci = np.clip(np.rint((yc_f / dxc)).astype(int), 0, Nc - 1)
            inside = col[ci]
            ax.plot(yd_c, vc, color=C.STATION_RAMP[si], lw=2.6, ls='-',
                    label='%s   $x/%s = %s$'
                          % (C.TRUTH, C._DCHI, C.NUM(sts[j])))
            ax.plot(np.where(inside, yd_f, np.nan), vf,
                    color=C.STATION_RAMP[si], lw=1.4, ls='--',
                    label='%s   $x/%s = %s$'
                          % (C.DNS, C._DCHI, C.NUM(sts[j])))
            ax.plot(np.where(~inside, yd_f, np.nan), vf,
                    color=C.STATION_RAMP[si], lw=0.8, ls='--', alpha=0.30)
            # per-station panel: colour encodes the LEG, since the station
            # is the panel
            b = ax2[si]
            b.plot(yd_c, vc, color=C.COL[C.TRUTH], lw=2.6, ls='-',
                   label=C.TRUTH)
            b.plot(np.where(inside, yd_f, np.nan), vf, color=C.COL[C.DNS],
                   lw=1.4, ls='--', label=C.DNS)
            b.plot(np.where(~inside, yd_f, np.nan), vf, color=C.COL[C.DNS],
                   lw=0.8, ls='--', alpha=0.30)
            C.shade_wake(b, label=(si == 0))
            # 2026-08-10: also on the m_rig layout, so a break in the curve
            # is NAMED (body / sponge) rather than read as missing data.
            C.shade_column_exclusions(b, ic, label=(si == 0),
                                      xlim=C.PROFILE_XLIM)
            b.set_title('$x/%s = %s$' % (C._DCHI, C.NUM(sts[j])),
                        fontsize=11.5)
            b.set_xlabel(C.YD_LAB)
            b.set_xlim(*C.PROFILE_XLIM)
            if si == 0:
                b.set_ylabel(lab)
                b.legend(fontsize=8.6, loc='best')

            # ---- full-frame twins of the same two layouts ----------------
            ax3.plot(yd_c, vc_full, color=C.STATION_RAMP[si], lw=2.6, ls='-',
                     label='%s   $x/%s = %s$'
                           % (C.TRUTH, C._DCHI, C.NUM(sts[j])))
            ax3.plot(yd_f, vf, color=C.STATION_RAMP[si], lw=1.4, ls='--',
                     label='%s   $x/%s = %s$'
                           % (C.DNS, C._DCHI, C.NUM(sts[j])))
            f = ax4[si]
            f.plot(yd_c, vc_full, color=C.COL[C.TRUTH], lw=2.6, ls='-',
                   label=C.TRUTH)
            f.plot(yd_f, vf, color=C.COL[C.DNS], lw=1.4, ls='--',
                   label=C.DNS)
            C.shade_wake(f, label=(si == 0))
            C.shade_column_exclusions(f, ic, label=(si == 0),
                                      xlim=C.PROFILE_XLIM)
            f.set_title('$x/%s = %s$' % (C._DCHI, C.NUM(sts[j])),
                        fontsize=11.5)
            f.set_xlabel(C.YD_LAB)
            f.set_xlim(*C.PROFILE_XLIM)
            if si == 0:
                f.set_ylabel(lab)
                f.legend(fontsize=8.6, loc='best')
            core_c = np.abs(yd_c) < 0.5
            core_f = np.abs(yd_f) < 0.5
            rows.append(dict(quantity=q, xD=sts[j],
                             fDNS_core=float(np.nanmean(vc[core_c])),
                             DNS_core=float(np.nanmean(
                                 np.where(inside, vf, np.nan)[core_f]))))
        for a_, f_, nm in ((ax, fig, 'profile_%s.png' % q),
                           (ax3, fig3, 'profile_%s_pop_fullframe.png' % q)):
            C.shade_wake(a_)
            for xd in want:
                jj = int(np.argmin([abs(s - xd) for s in sts]))
                C.shade_column_exclusions(
                    a_, int(np.argmin(np.abs(xd_c - sts[jj]))),
                    label=(xd == want[0]), xlim=C.PROFILE_XLIM)
            a_.set_xlabel(C.YD_LAB)
            a_.set_ylabel(lab)
            a_.set_xlim(*C.PROFILE_XLIM)
            a_.legend(fontsize=8.2, loc='center left',
                      bbox_to_anchor=(1.01, 0.5))
            f_.tight_layout()
            C.save(f_, os.path.join(out, nm))
        fig2.tight_layout()
        C.save(fig2, os.path.join(out, 'profile_%s_by_station.png' % q))
        fig4.tight_layout()
        C.save(fig4, os.path.join(
            out, 'profile_%s_by_station_pop_fullframe.png' % q))
    return dict(member=member, source=os.path.basename(SOURCE[member]),
                staged_member=staged_member, rows=rows, n_frames=n_frames,
                window=(t_lo, t_hi), stations_drawn=list(want),
                stations_staged=sts, valid_xD_extent=[xlo, xhi],
                fine_cols=fine_cols.tolist(),
                checks=str(z['checks'][0]),
                population='m_rig (%d px) on the coarse leg; the fine leg '
                           'is matched physically to the coarse valid cell '
                           'at each station' % int(C.M_RIG.sum()))
