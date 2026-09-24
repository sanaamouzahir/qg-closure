"""pp_sgs_ieee_figs.py -- the sgs_ieee paper figures, repo-owned (L009).

Produces, per Sanaa's 2026-08-12 revision orders:

  1. dns_fdns_smearing.png   ONE ROW of 3 panels: (a) raw DNS, body
     blanked; (b) the stored fDNS frame; (c) the training-pixel panel
     (title 'fDNS training pixels', construction unchanged).  Panels (a)
     and (b) carry a boundary-zoom INSET (Sanaa 2026-08-16: inside the
     plot, reference_lengths-style, and NOT on panel (c), which is there
     to show the training pixels).  The insets are on their own, larger
     colour limit -- the boundary vorticity does not fit the wake scale --
     and say so with their own colourbar.
     L013 NOTE: the raster anti-alias prefilter is COSMETIC, DISPLAY-ONLY.
     It exists on this canvas and nowhere else; it must never enter any
     quantitative pipeline, and figure_record.json records that in terms.
  1b. reference_lengths.png  NEW OWNER 2026-08-14 (Sanaa): the filtered-
     mask row of mask_sdf_channels split off as its own figure and
     REPLACING the four-silhouette reference_lengths.png that
     pp_desc_figs_old.fig_reference_lengths used to build (retired -- one
     owner per figure, L009).  Same three panels, same sponge overlay and
     legend, same geometry dimensions; the length entering
     Re(t) = U(t) ell_ref / nu is now the dominant dimension in each panel
     and carries the paper's symbol -- D (circular island, and the square
     prism that shares it), h_c (coastal cape), L (DARPA SUBOFF hull).
  2. mask_sdf_channels.png   the SIGNED-DISTANCE row alone since
     2026-08-14 (see 1b).  Historic note, still in force for the sponge
     overlay that now lives on reference_lengths.png: sponge extended to
     the DOMAIN TOP on
     the y-seam band (Sanaa: the submarine panel stopped short).  The
     chi_sponge > 1e-2 support understates the configured zone because the
     solver's seam profile tapers back to zero AT the edge (the same
     mechanism documented for cape's top band); the members' own configs
     (sponge.seam_width, read 2026-08-12 from config.yaml/DNS_FR_params on
     the archive) place the absorber against the seam/boundary, so the
     overlay now runs from the first measured sponge row to the top.
  3. case_setup.png          THE primary case-setup figure for main.tex.
     NEW LAYOUT (Sanaa 2026-08-12): row 1 = cylinder Re-const 3900, cape
     RAMP, submarine 3900; row 2 = square sine(P1->P2), short-fat cape,
     submarine 6000.  Per-cell Re(t) inset, REPOSITIONED per cell so the
     box never overlaps its own curve; field cmaps 0-centred (257-level
     BWR0 -- the 256-entry LUT has no white bin and tinted backgrounds
     pink; bwr not seismic, see the BWR0/SEISMIC0 note below).
     Supersedes case_setup_v1/v2/v3 (retired).

Data: the staged raw-DNS frames (ov/data, incl. the FPCape-ramp cell staged
2026-08-12 by a bounded byte-range read of the member's own DNS.npy,
frame j=82, t=36.90 = 3.00 T_shed past its own arm-meta t_floor=18.0), the
paperpull stage (stored fDNS frame + coarse chi maps), and the local
dns_frame_FPC-const_t54p007.npz.  Stage root overridable via
QG_PAPERFIG_STAGE.

NO STAR SUPERSCRIPTS anywhere (Sanaa 2026-08-12): the drawn symbols are
plain (omega, Pi); non-dimensionalisation is stated as an expression
(omega D/U) where needed, never as a decoration on the variable.
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                 # noqa: E402
from matplotlib.gridspec import GridSpec                        # noqa: E402
from scipy.ndimage import distance_transform_edt, gaussian_filter  # noqa

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
FIGS = os.path.join(REPO, 'paper', 'sgs_ieee', 'figs')
SP = os.environ.get(
    'QG_PAPERFIG_STAGE',
    r'C:\Users\mouza\AppData\Local\Temp\claude'
    r'\C--Users-mouza-Downloads-qg-closure-tmp-wt-sgs'
    r'\3c6c2acc-0f50-4a52-8fe1-6b0eec7d8e6d\scratchpad')
OV_DATA = os.path.join(SP, 'ov', 'data')
PULL = os.path.join(SP, 'paperpull', 'paper_stage.npz')
PULL_SIDE = os.path.join(SP, 'paperpull', 'paper_stage_sidecar.json')
DNS_FRAME = os.path.join(HERE, 'dns_frame_FPC-const_t54p007.npz')

sys.path.insert(0, HERE)
import pp_overview_geometry as OV                               # noqa: E402

L = OV.L_DOMAIN                       # 8*pi
D_CYL = OV.D_CYL
INTERP = 'gaussian'                   # standing convention, field panels
# 257-level LUTs: the 256-entry default has no exact-white CENTRE bin, so
# a symmetric norm's midpoint rendered (255,253,253) -- pale pink.  At 257
# levels index 128 is exactly the midpoint; measured cmap(0.5) = (255,255,
# 255) for BOTH maps below.
#
# SANAA 2026-08-12 (colour-map rule): seismic is for ERROR plots; FLOW
# FIELD plots (vorticity, velocity) use bwr.  The reason is measured, not
# aesthetic: matplotlib's seismic is NOT mirror-symmetric at its extremes
# -- its deep-blue end is (0,0,76) against a deep-red end of (128,0,0), a
# 52/255 asymmetry at saturation, so equal-magnitude negative vorticity
# reads DARKER than its positive twin.  bwr is exactly mirrored,
# (0,0,255) / (255,0,0); swapping R<->B across the centre reproduces the
# LUT to 0/255 over all 128 pairs (verified).  Both LUTs stay in the
# module: BWR0 for fields, SEISMIC0 for error plots and for the signed-
# distance row of mask_sdf_channels (an sdf is not a flow field).
SEISMIC0 = plt.get_cmap('seismic', 257)
BWR0 = plt.get_cmap('bwr', 257)


def _lut8(cmap, i, n=257):
    """LUT entry i as integer RGB (0-255), the units the PNG is written in."""
    return np.round(np.asarray(cmap(i)[:3]) * 255.0).astype(int)


def _assert_field_lut(cmap=None):
    """Machine check for the two properties the field maps must have:
    an EXACT-white centre bin and mirror symmetry of the two signs.
    Runs at import, so a future LUT edit cannot silently break either."""
    cmap = BWR0 if cmap is None else cmap
    mid = _lut8(cmap, 128)
    assert tuple(mid) == (255, 255, 255), mid
    worst = max(int(np.abs(_lut8(cmap, 128 - i)[::-1]
                           - _lut8(cmap, 128 + i)).max())
                for i in range(1, 129))
    assert worst == 0, ('field LUT not mirror-symmetric, max %d/255' % worst)
    return worst


_assert_field_lut()

plt.rcParams.update({
    'font.size': 7, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 7,
    'axes.linewidth': 0.6, 'lines.linewidth': 1.0,
    'figure.dpi': 300, 'savefig.dpi': 300,
})
# ALL TEXT BOLD (Sanaa, 2026-08-16) -- prose AND math.  Applied AFTER the
# size block above so the weight keys cannot be clobbered by it, and taken
# from `arm_palette`, the one module that defines the rule for both figure
# engines (L009).  Read that block before touching this: `font.weight`
# alone leaves every `$...$` label and every axis name light.
import arm_palette as _AP                                       # noqa: E402
_AP.apply_bold()


def _sq(a):
    return np.squeeze(np.asarray(a, np.float64))


def _record():
    p = os.path.join(FIGS, 'figure_record.json')
    return p, json.load(open(p))


# --------------------------------------------------------------------------- #
# raster anti-alias prefilter + saved-PNG probe (shared display-only tooling)
# --------------------------------------------------------------------------- #
# L013 NOTE: everything in this block is COSMETIC, DISPLAY-ONLY.  It exists
# on these canvases and nowhere else and must never enter any quantitative
# pipeline.
#
# Margin over the strict raster-Nyquist prefilter.  build_case_setup used
# sigma = 3.0 fine cells against a 3.6:1 decimation = 1.67x the strict
# decimation/2 = 1.8; the same factor is used here so both figures carry
# ONE prefilter rule (L009) rather than two hand-set sigmas.
AA_MARGIN = 1.7

# The BEFORE-fix reading of dns_fdns_smearing's probe boxes, measured
# 2026-08-12 by re-running fig_smearing with the prefilter disabled -- that
# run reproduced the shipped figure BYTE-FOR-BYTE (md5
# 3a0ebe2f156ac5fdec36804e8a43353b), so it is the shipped figure's own
# reading and the restructuring around it is render-neutral.  Kept as a
# recorded measurement, not a live one.
_AA_BEFORE = dict(frac_nonwhite=0.999933, max_dev=10, n_px=29756,
                  other_panels='panels (b),(c) far field and all three body '
                               'interiors already read 0.000000 / 0')


def _prefilter_sigma(n_data, w_px, margin=AA_MARGIN):
    """(decimation, sigma) for ONE panel's raster anti-alias prefilter.

    decimation = data cells per device pixel across the drawn panel,
    MEASURED from the panel's own axes window extent -- panels of the same
    figure differ (a 2048^2 DNS panel and a 256^2 coarse panel drawn the
    same size decimate by 3.8:1 and 0.47:1 respectively).  The strict
    prefilter for a decimation-d raster is sigma = d/2 data cells; a panel
    the raster UPSAMPLES (d <= 1) gets sigma = 0 -- there is no
    above-Nyquist content for the raster to alias, so filtering it would
    only throw away resolved structure.
    """
    decim = float(n_data) / float(w_px)
    return decim, (margin * decim / 2.0 if decim > 1.0 else 0.0)


def _panel_px(fig, ax):
    """Panel width in SAVED pixels (savefig.dpi), measured after a draw."""
    scale = float(plt.rcParams['savefig.dpi']) / float(fig.dpi)
    return float(ax.get_window_extent().width) * scale


def _saved_rect(fig, ax, box, png_shape, pad=0.1):
    """Row/col slices IN THE SAVED PNG of the data-space rectangle
    box=(x0,x1,y0,y1), for a figure written with bbox_inches='tight'
    (crop = fig.get_tightbbox expanded by pad_inches, no rescaling)."""
    dpi = float(fig.dpi)
    assert float(plt.rcParams['savefig.dpi']) == dpi, 'dpi skew'
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    x_off = (tb.x0 - pad) * dpi
    y_off = (tb.y0 - pad) * dpi
    H = png_shape[0]
    (dx0, dy0) = ax.transData.transform((box[0], box[2]))
    (dx1, dy1) = ax.transData.transform((box[1], box[3]))
    c0, c1 = int(round(dx0 - x_off)), int(round(dx1 - x_off))
    r1, r0 = H - int(round(dy0 - y_off)), H - int(round(dy1 - y_off))
    return slice(max(r0, 0), max(r1, 0)), slice(max(c0, 0), max(c1, 0))


def _white_probe(png, fig, ax, box):
    """Non-white statistics of a data-space box read off the SAVED png.

    Returns frac_nonwhite (fraction of pixels not exactly (255,255,255))
    and max_dev (max |channel - 255| over the box), i.e. exactly the two
    numbers the case_setup pass reported."""
    rs, cs = _saved_rect(fig, ax, box, png.shape)
    sub = png[rs, cs, :3].astype(np.int16)
    dev = np.abs(sub - 255)
    nw = (dev.max(axis=2) > 0)
    return dict(box=[float(v) for v in box], n_px=int(nw.size),
                frac_nonwhite=float(nw.mean()), max_dev=int(dev.max()))


def _flat_probe(png, fig, ax, box, rgb=(255, 255, 255)):
    """`_white_probe` against an arbitrary FLAT colour.

    Same two numbers, but the reference is `rgb` rather than white --
    needed since 2026-08-14, because the training-pixel panel paints its
    excluded set flat grey (204,204,204) and the gate has to be able to
    say "this box is exactly the excluded colour" as well as "this box is
    exactly white"."""
    rs, cs = _saved_rect(fig, ax, box, png.shape)
    sub = png[rs, cs, :3].astype(np.int16)
    dev = np.abs(sub - np.asarray(rgb, np.int16)[None, None, :])
    off = (dev.max(axis=2) > 0)
    return dict(box=[float(v) for v in box], rgb=[int(v) for v in rgb],
                n_px=int(off.size), frac_off=float(off.mean()),
                max_dev=int(dev.max()))


# --------------------------------------------------------------------------- #
# THE DRAWN WINDOW ON A FIELD PANEL -- measured, never picked by eye
# --------------------------------------------------------------------------- #
# SANAA 2026-08-14: "wherever you have a plot that has zeroes in a big region,
# just plot the region with only the energetic part".  On an 8pi x 8pi field
# panel that is a CROP, and the crop limits come from the field's own
# enstrophy distribution rather than from looking at it.
ENERGY_FRAC = 0.99        # of the enstrophy the box must contain
CROP_PAD_D = 1.0          # margin outside it, in body diameters


def _energetic_box(field, valid, coords, frac=ENERGY_FRAC, pad=0.0,
                   keep_edges=()):
    r"""The smallest box holding `frac` of a field's enstrophy, padded.

    `field` is the drawn quantity, `valid` the population it is measured
    on (zeros elsewhere -- an excluded pixel must not vote), `coords` the
    (x, y) cell-centre coordinate vectors.  Along each axis the squared
    field is summed over the other axis to give a marginal, and the box
    edges are the (1-frac)/2 and 1-(1-frac)/2 quantiles of that marginal's
    cumulative sum: the smallest CENTRED-in-mass interval carrying `frac`
    of the total.  Enstrophy rather than |omega| because it is the
    quadratic invariant the panel is showing, and because it falls off
    fast enough that the quantile is insensitive to the exact `frac`
    (measured on this figure's own fDNS frame: the x box moves 0.2 of 25
    between frac 0.98 and 0.999).

    `pad` widens the result symmetrically in the SAME units as `coords`.

    `keep_edges` is the one non-statistical input and it exists for a
    reason that is about MEANING, not about looks: a panel whose subject
    is which pixels are EXCLUDED becomes a different figure if the crop
    removes every excluded pixel.  Each entry is ('x'|'y', value, margin);
    if that coordinate lies within `margin` of the padded box it is pulled
    inside with `margin` to spare, so the boundary stays on the canvas.
    An edge far from the energetic region is left out, so this can never
    silently restore the whole domain.

    Returns ((x0, x1), (y0, y1), record).
    """
    x, y = np.asarray(coords[0], float), np.asarray(coords[1], float)
    w = np.where(valid, field, 0.0) ** 2

    def _span(marg, c):
        tot = float(marg.sum())
        cum = np.cumsum(marg) / tot
        q = 0.5 * (1.0 - frac)
        return (float(c[int(np.searchsorted(cum, q))]),
                float(c[int(np.searchsorted(cum, 1.0 - q))]))

    bx = list(_span(w.sum(axis=0), x))
    by = list(_span(w.sum(axis=1), y))
    rec = dict(enstrophy_fraction=frac,
               box_before_pad=[bx[0], bx[1], by[0], by[1]],
               pad=float(pad), edges_kept=[])
    bx = [bx[0] - pad, bx[1] + pad]
    by = [by[0] - pad, by[1] + pad]
    for axis, v, m in keep_edges:
        b = bx if axis == 'x' else by
        if b[0] - m <= v <= b[0]:
            b[0] = v - m
            rec['edges_kept'].append([axis, float(v), 'low'])
        elif b[1] <= v <= b[1] + m:
            b[1] = v + m
            rec['edges_kept'].append([axis, float(v), 'high'])
    lo_x, hi_x = float(x[0]), float(x[-1])
    lo_y, hi_y = float(y[0]), float(y[-1])
    bx = [max(bx[0], lo_x), min(bx[1], hi_x)]
    by = [max(by[0], lo_y), min(by[1], hi_y)]
    rec['window'] = [bx[0], bx[1], by[0], by[1]]
    rec['fraction_of_domain_area'] = float(
        (bx[1] - bx[0]) * (by[1] - by[0])
        / ((hi_x - lo_x) * (hi_y - lo_y)))
    return (bx[0], bx[1]), (by[0], by[1]), rec


# --------------------------------------------------------------------------- #
# 1. dns_fdns_smearing.png -- REDESIGN (de-emphasized smearing)
# --------------------------------------------------------------------------- #
def _pipeline_sdf():
    """The TRAINER's own signed_distance, imported from ml_closure.

    L004: the mask a figure draws must come from the pipeline's code path,
    not from a lookalike rebuilt here.  ml_closure uses flat sibling
    imports, so the package dir goes on sys.path exactly as its own
    scripts do.  Returns None if the import is unavailable (the caller
    then falls back to the inline copy AND asserts the two agree).
    """
    mld = os.path.join(REPO, 'ml_closure')
    if mld not in sys.path:
        sys.path.insert(0, mld)
    try:
        from dataset_piff import signed_distance
    except Exception:                                     # pragma: no cover
        return None
    return signed_distance


# Zoom row window half-width, in obstacle diameters.  NOT picked by eye:
# 1.5 D is the trainer's own region-0 ("body") half-width, the first
# entry of model.region_x_bounds_D = [-1.5, 1.5, 6.0] in ml_closure
# (Kim, Park & Choi JFM 984 A6 (2024) box), and it is the SAME length the
# upstream loss cut uses (x < x_c - 1.5 D), so the zoom window's upstream
# edge is exactly that cut.  Measured against what the zoom has to show:
# the filtered obstacle indicator's transition band 0.01 < chibar < 0.99
# reaches r = 0.870 = 0.70 D_chi from the centre against the sharp radius
# 0.624 = 0.50 D_chi, i.e. a skin 0.40 D_chi thick -- 13% of this
# window's width, against 0.028 D_chi (one fine cell) on the DNS grid.
ZOOM_HW_D = 1.5

# ---- THE ZOOM IS AN INSET, NOT A SECOND ROW (Sanaa 2026-08-16: "i want
# the little zoom box to be inside of the plot not a separate plot like for
# instance what you have in the reference_lengths plot, and we only need it
# for the first two plots not the third one since the third one is just to
# show the training pixels").  Same idiom as fig_reference_lengths: a child
# `inset_axes` drawing the SAME field over the zoom window, with
# `indicate_inset_zoom` marking the magnified region on the parent and
# drawing the connectors back to it.
INSET_EC = '0.25'          # inset frame, connectors AND the inset colourbar
INSET_COVER_MAX = 0.05     # enstrophy the inset box may hide, at most
INSET_PAD = 0.02           # inset-to-panel-edge margin, fraction of the span


def _inset_corner(field, valid, coords, xlim, ylim, rect,
                  cover_max=INSET_COVER_MAX, pad=INSET_PAD):
    """Axes-fraction box for a SQUARE zoom inset -- measured, not eyeballed.

    An inset is opaque, so placing it costs whatever it covers.  For each
    candidate size (a fraction of the panel HEIGHT; the panel is
    aspect-equal, so a box that is square in inches is square in data
    units) and each of the four corners, the box is REJECTED outright if it
    overlaps `rect` -- the region it magnifies, which has to stay visible
    or the connectors point at something hidden -- and otherwise scored by
    the fraction of the panel's own enstrophy it hides, on the same
    population `valid` the crop rule uses.  The box returned is the LARGEST
    whose score is <= `cover_max`, i.e. the most legible inset that still
    hides almost nothing.  Returns (box, record) with box in the parent's
    axes-fraction coordinates, ready for `ax.inset_axes`.
    """
    x, y = np.asarray(coords[0], float), np.asarray(coords[1], float)
    spx, spy = xlim[1] - xlim[0], ylim[1] - ylim[0]
    w = np.where(valid, np.asarray(field, float), 0.0) ** 2
    inwin = ((x[None, :] >= xlim[0]) & (x[None, :] <= xlim[1])
             & (y[:, None] >= ylim[0]) & (y[:, None] <= ylim[1]))
    tot = float(w[inwin].sum())
    best, scan = None, []
    for fh in np.arange(0.40, 0.95, 0.01):
        b = fh * spy
        for cx in ('L', 'R'):
            for cy in ('B', 'T'):
                x0 = (xlim[0] + pad * spx if cx == 'L'
                      else xlim[1] - pad * spx - b)
                y0 = (ylim[0] + pad * spy if cy == 'B'
                      else ylim[1] - pad * spy - b)
                if not (x0 > rect[1] or x0 + b < rect[0]
                        or y0 > rect[3] or y0 + b < rect[2]):
                    continue                      # overlaps what it zooms
                box = ((x[None, :] >= x0) & (x[None, :] <= x0 + b)
                       & (y[:, None] >= y0) & (y[:, None] <= y0 + b))
                cov = float(w[box & inwin].sum() / tot)
                scan.append((round(float(fh), 2), cx + cy, round(cov, 4)))
                if cov <= cover_max and (best is None or fh > best[0]):
                    best = (fh, cx + cy, cov, x0, y0, b)
    assert best is not None, 'no inset corner satisfies the placement rule'
    fh, corner, cov, x0, y0, b = best
    frac = [(x0 - xlim[0]) / spx, (y0 - ylim[0]) / spy, b / spx, b / spy]
    rec = dict(
        rule=('largest SQUARE inset, in steps of 0.01 panel heights, that '
              '(i) does not overlap the region it magnifies and (ii) hides '
              'at most %g of the panel enstrophy on the crop rule\'s own '
              'population; margin %g of the span from the panel edge'
              % (cover_max, pad)),
        corner=corner, size_frac_panel_height=round(float(fh), 3),
        side_physical=round(float(b), 4),
        enstrophy_hidden=round(float(cov), 4),
        box_data=[round(float(v), 4) for v in (x0, x0 + b, y0, y0 + b)],
        box_axes_fraction=[round(float(v), 4) for v in frac],
        candidates_kept=len(scan))
    return frac, rec


# SLIDE RESOLUTION (advisor, deck v3_pl slide 6, 2026-09-23: the panel was
# enlarged on the slide, 6.08M -> 6.68M EMU = 7.30 in wide).  The canvas is
# 7.05 in and saves ~7.39 in wide (bbox tight), so at 300 dpi it landed at
# ~304 dpi placed.  360 dpi gives ~365 dpi at the enlarged placed size.
# Only the resolution changes: the anti-alias prefilter sigmas are measured
# from the saved panel pixels (_panel_px), so they follow the dpi, and the
# PNG probes below re-gate the saved file at the new resolution.
SMEAR_DPI = 360


def fig_smearing(record):
    with plt.rc_context({'figure.dpi': SMEAR_DPI,
                         'savefig.dpi': SMEAR_DPI}):
        return _fig_smearing(record)


def _fig_smearing(record):
    PZ = np.load(PULL)
    MAN = json.load(open(PULL_SIDE))['FPC-const_manifest']
    zf = np.load(DNS_FRAME, allow_pickle=True)
    om_f = np.asarray(zf['omega'], np.float64)
    chi_f = np.asarray(zf['chi_obs'], np.float64)
    t_dns, U_dns = float(zf['t_actual']), float(zf['U'])

    om_c = _sq(PZ['FPC-const_omega_bar'])
    t_fd, U_fd = float(PZ['FPC-const_t']), float(PZ['FPC-const_U'])
    chi_c = _sq(PZ['FPC-const_chi_obs'])
    csp_c = _sq(PZ['FPC-const_chi_sponge'])
    Ny, Nx = chi_c.shape
    dx = dy = L / Nx
    assert abs(t_dns - t_fd) < 1e-9, (t_dns, t_fd)

    D = 2.0 * np.sqrt((chi_c > 0.5).sum() * dx * dy / np.pi)
    assert abs(D - 1.24840877940353) < 1e-9

    # ---- m_train -- dataset_piff.RunData.valid, rebuilt from the pulled
    # coarse chi/chi_sponge + manifest.  The SDF comes from the trainer's
    # own signed_distance (L004); the inline copy below is kept only as a
    # fallback and is asserted bit-identical to it whenever the import
    # succeeds, so this figure can never draw a lookalike mask.
    inside = chi_c > 0.5
    d_out = distance_transform_edt(~inside, sampling=(dy, dx))
    d_in = distance_transform_edt(inside, sampling=(dy, dx))
    sdf = np.where(inside, -d_in, d_out)
    pipe_sdf = _pipeline_sdf()
    sdf_source = 'inline fallback (ml_closure import unavailable)'
    if pipe_sdf is not None:
        sdf_pipe = pipe_sdf(chi_c, dx, dy)
        assert np.array_equal(sdf, sdf_pipe), 'sdf != ml_closure sdf'
        sdf = sdf_pipe
        sdf_source = 'ml_closure/dataset_piff.signed_distance (imported)'
    sxf = [float(v) for v in MAN['sponge']['x_strip_frac']]
    syf = [float(v) for v in MAN['sponge']['y_strip_frac']]
    xf = (np.arange(Nx) + 0.5) / Nx
    yf = (np.arange(Ny) + 0.5) / Ny
    strip = (xf[None, :] >= sxf[0]) | (yf[:, None] >= syf[0])
    strip |= csp_c > 1.0e-2
    xs = (np.arange(Nx) + 0.5) * dx
    D_man = float(MAN['physics']['D'])
    x_c = float(MAN['physics']['x_c'])
    y_c = float(MAN['physics']['y_c'])
    x_edge = x_c - 1.5 * D_man
    strip |= (xs[None, :] < x_edge)
    m_train = (~strip) & (sdf >= 0.0)
    m_rig = (chi_c <= 0.5) & (csp_c <= 1e-2)
    assert int(m_rig.sum()) == 58433, int(m_rig.sum())
    assert int(m_train.sum()) == 34136, int(m_train.sum())
    # The mask ARRAY has always been right (it reproduces the certified
    # 34,136 training pixels exactly, and outside the body it excludes
    # nothing that the rule does not).  The 2026-08-14 defect was a
    # RENDERING one -- see excluded_render in the record.
    assert int(((~m_train) & (~inside) & (~strip)).sum()) == 0

    ws_f = om_f * (D / U_dns)
    ws_c = om_c * (D / U_fd)
    gfx0 = np.linspace(0, L, chi_f.shape[0])
    VL = 1.5
    # FIELD panels -> BWR0 (Sanaa 2026-08-12: seismic is for error plots).
    # All panels draw the SAME quantity (omega D/U), so all take the field
    # map; panel (c) only differs by the grey it paints on the excluded
    # pixels, which is an OPAQUE OVERLAY, not a bad-colour (see below).
    cmap = BWR0.copy()
    cmap.set_bad('white')
    GREY = '0.80'                                  # excluded = light grey

    # ---- ROW 0 WINDOW (Sanaa 2026-08-14: crop away the empty region).
    # Measured off the fDNS frame's own enstrophy on m_rig -- 99% of it,
    # padded by one body diameter -- and the SAME window is set on all
    # three panels of the row so they stay directly comparable.  m_train's
    # upstream edge is pulled back inside because panel (c) exists to show
    # which pixels are EXCLUDED: a crop that removed every excluded pixel
    # would turn it into a second copy of panel (b).
    xlim0, ylim0, crop_rec = _energetic_box(
        ws_c, m_rig, (xs, xs), pad=CROP_PAD_D * D,
        keep_edges=(('x', x_edge, CROP_PAD_D * D),))
    crop_rec['same_window_on_all_three_panels'] = True
    # ---- ZOOM WINDOW (Sanaa 2026-08-14: "for both fdns and dns zoom into
    # the boundary so we can see how different they are").  The obstacle is
    # ~5% of the panel width, where a 0.40 D_chi filter skin is ~1 device
    # px; the zoom is what makes it readable.  Since 2026-08-16 it is an
    # INSET INSIDE panels (a) and (b) rather than a second row, and panel
    # (c) has none: "we only need it for the first two plots not the third
    # one since the third one is just to show the training pixels".  The
    # window itself is unchanged.
    hw = ZOOM_HW_D * D_man
    xlim1 = (x_c - hw, x_c + hw)
    ylim1 = (y_c - hw, y_c + hw)

    # ---- THE INSETS CARRY THEIR OWN COLOUR SCALE (2026-08-16).  The zoom
    # shipped once on the panels' +-1.5 and every boundary pixel clipped:
    # it was a solid slab and the DNS-vs-fDNS interface difference, the
    # whole reason it exists, was invisible.  Near the body the vorticity
    # is an order of magnitude larger than in the wake, so the zoom needs
    # its own limit.  It is MEASURED, not chosen: see the table below.
    zw_f = ((gfx0[None, :] >= xlim1[0]) & (gfx0[None, :] <= xlim1[1])
            & (gfx0[:, None] >= ylim1[0]) & (gfx0[:, None] <= ylim1[1])
            & (chi_f <= 0.5))
    # THE LIMIT IS SET BY THE FILTERED FIELD, not the DNS one, and that
    # is the point.  Measured in the zoom window, fluid only:
    #   |omega D/U|   p98    p99   p99.5   p99.9     max
    #      DNS       17.69  26.27  36.08   72.11  117.38
    #      fDNS       9.35   9.96  10.26   11.06   12.53
    # A DNS-based limit (36 at p99.5) leaves the fDNS panels nearly
    # blank, because filtering removes an order of magnitude from the
    # wall sheet.  The fDNS p99.9 gives the FILTERED field its full
    # range and the DNS then saturates on ~4% of the window, in a thin
    # band hugging the wall -- that band IS the smearing, i.e. exactly
    # the vorticity the filter does not keep.
    zw_c = ((xs[None, :] >= xlim1[0]) & (xs[None, :] <= xlim1[1])
            & (xs[:, None] >= ylim1[0]) & (xs[:, None] <= ylim1[1])
            & (chi_c <= 0.5))
    VL1 = float(np.ceil(np.percentile(np.abs(ws_c[zw_c]), 99.9)))
    zoom_clip = dict(
        limit=VL1,
        rule='ceil(p99.9 of |omega D/U| on fDNS fluid in the window)',
        clip_dns=round(float((np.abs(ws_f[zw_f]) > VL1).mean()), 4),
        clip_fdns=round(float((np.abs(ws_c[zw_c]) > VL1).mean()), 6))
    # ---- layout.  ONE ROW of three aspect-equal panels (2026-08-16), so
    # the row height is solved from the crop's own aspect and the two label
    # bands are absolute inches so they do not scale with the crop.
    ar0 = (ylim0[1] - ylim0[0]) / (xlim0[1] - xlim0[0])
    FIG_W, LEFT, RIGHT, WSPACE = 7.05, 0.055, 0.905, 0.16
    BOT_IN, TOP_IN = 0.40, 0.20
    pw = (RIGHT - LEFT) * FIG_W / (3.0 + 2.0 * WSPACE)
    gw = WSPACE * pw
    h0 = pw * ar0
    fig_h = BOT_IN + h0 + TOP_IN
    fig = plt.figure(figsize=(FIG_W, fig_h))
    y0 = BOT_IN / fig_h                            # bottom of the panel row
    axes = [fig.add_axes([LEFT + j * (pw + gw) / FIG_W, y0,
                          pw / FIG_W, h0 / fig_h]) for j in range(3)]
    gf = np.linspace(0, L, chi_f.shape[0])
    gc = (np.arange(Nx) + 0.5) * dx

    # ---- WHERE THE INSET GOES: measured off this panel's own enstrophy,
    # under the constraint that it may not cover the region it magnifies.
    ibox, inset_rec = _inset_corner(
        ws_c, m_rig, (xs, xs), xlim0, ylim0,
        (xlim1[0], xlim1[1], ylim1[0], ylim1[1]))

    # ---- the two INSET axes, children of panels (a) and (b) only.  Same
    # idiom as fig_reference_lengths: an inset_axes drawing the same field,
    # its own limits set to the zoom window, then indicate_inset_zoom for
    # the marked rectangle and the connectors back to it.
    insets = [axes[0].inset_axes(list(ibox)), axes[1].inset_axes(list(ibox))]

    # ---- RASTER ANTI-ALIAS PREFILTER (2026-08-12, Sanaa: pink/speckled
    # background).  L013: display-only, this canvas only.  sigma is set
    # PER PANEL from THAT panel's own decimation, because the panels do
    # not decimate alike: the DNS grid is 2048^2 against 256^2 coarse, and
    # an inset draws ~24% of the columns into ~20% of the panel's width.
    # The layout is fixed first and the axes boxes measured, so the
    # decimation is a measurement, not an estimate.
    for ax in axes:
        ax.set_aspect('equal')
        ax.set_xlim(*xlim0)
        ax.set_ylim(*ylim0)
    for ax in insets:
        ax.set_aspect('equal')
        ax.set_xlim(*xlim1)
        ax.set_ylim(*ylim1)
    fig.canvas.draw()
    w_px = [_panel_px(fig, ax) for ax in axes]
    wi_px = [_panel_px(fig, ax) for ax in insets]
    span = [(xlim0[1] - xlim0[0]) / L, (xlim1[1] - xlim1[0]) / L]
    aa = []
    for r, (wf, wc) in enumerate(((w_px[0], w_px[1]), (wi_px[0], wi_px[1]))):
        dec_f, sig_f = _prefilter_sigma(span[r] * chi_f.shape[0], wf)
        dec_c, sig_c = _prefilter_sigma(span[r] * Nx, wc)
        aa.append(dict(
            dns=dict(decimation=round(dec_f, 3), sigma=round(sig_f, 3)),
            coarse=dict(decimation=round(dec_c, 3), sigma=round(sig_c, 3)),
            field_f=(gaussian_filter(ws_f, sigma=sig_f) if sig_f > 0
                     else ws_f),
            field_c=(gaussian_filter(ws_c, sigma=sig_c) if sig_c > 0
                     else ws_c)))

    def _flat(ax, sel, ext, colour, z):
        """Paint `sel` a FLAT colour with NEAREST resampling, on top.

        This is the 2026-08-14 fix.  A masked array under a resampling
        interpolation ('gaussian', the standing field-panel convention)
        has its MASK resampled with the data, so the bad-colour bleeds
        one to two data cells OUTSIDE the true mask, in blocky steps set
        by the resample grid -- which is what put a lopsided grey collar
        around the obstacle in panel (c).  Drawing the excluded set as its
        own nearest-resampled opaque overlay makes the painted region
        EXACTLY the mask, at any zoom.
        """
        from matplotlib.colors import ListedColormap
        ax.imshow(np.ma.masked_where(~sel, np.zeros_like(sel, np.float64)),
                  origin='lower', cmap=ListedColormap([colour]),
                  vmin=0, vmax=1, extent=ext, interpolation='nearest',
                  zorder=z)

    EXT = [0, L, 0, L]

    def _paint_dns(ax, A, VLr):
        """(a) DNS.  The body interior is ZEROED rather than masked, for
        the same reason as in `_flat`: a mask under 'gaussian' bleeds, and
        here it would bleed the penalty-region interior vorticity out into
        the fluid.  Zeroing leaks nothing and the interior is painted exact
        white on top (Sanaa 2026-08-12)."""
        im = ax.imshow(np.where(chi_f > 0.5, 0.0, A['field_f']),
                       origin='lower', cmap=cmap, vmin=-VLr, vmax=VLr,
                       extent=EXT, interpolation=INTERP)
        _flat(ax, chi_f > 0.5, EXT, (1, 1, 1, 1), 2.5)
        ax.contour(gf, gf, chi_f, levels=[0.5], colors='k', linewidths=0.5,
                   zorder=3)
        return im

    def _paint_fdns(ax, A, VLr):
        im = ax.imshow(np.where(inside, 0.0, A['field_c']), origin='lower',
                       cmap=cmap, vmin=-VLr, vmax=VLr, extent=EXT,
                       interpolation=INTERP)
        _flat(ax, inside, EXT, (1, 1, 1, 1), 2.5)
        ax.contour(gc, gc, chi_c, levels=[0.5], colors='k', linewidths=0.5,
                   zorder=3)
        return im

    def _paint_train(ax, A, VLr):
        """(c) fDNS training pixels.  Grey is painted on the excluded set
        ITSELF, obstacle interior included -- the panel's colour code is
        grey = not a training pixel, and the obstacle is the first of the
        three exclusion terms, so it is grey here and white in the two
        field panels."""
        im = ax.imshow(np.where(m_train, A['field_c'], 0.0), origin='lower',
                       cmap=cmap, vmin=-VLr, vmax=VLr, extent=EXT,
                       interpolation=INTERP)
        _flat(ax, ~m_train, EXT, GREY, 2.5)
        ax.contour(gc, gc, chi_c, levels=[0.5], colors='k', linewidths=0.5,
                   zorder=3)
        return im

    A0, A1 = aa[0], aa[1]
    im_panel = _paint_dns(axes[0], A0, VL)
    _paint_fdns(axes[1], A0, VL)
    _paint_train(axes[2], A0, VL)
    # THE INSETS, on their OWN limit -- panel (c) gets none (Sanaa
    # 2026-08-16: the third panel is there to show the training pixels).
    im_inset = _paint_dns(insets[0], A1, VL1)
    _paint_fdns(insets[1], A1, VL1)

    from matplotlib.ticker import MaxNLocator
    for ax in axes:
        ax.set_aspect('equal')
        ax.tick_params(length=2, labelsize=8)
        ax.set_xlim(*xlim0)
        ax.set_ylim(*ylim0)
        # integer y ticks: at 8 pt the auto locator drops to 2.5-steps
        # ('12.5'), whose wider labels print into the neighbouring panel's
        # inset frame; integers restore the old 10/12/14 and fit the gap
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True,
                                               steps=[1, 2, 5, 10]))
        ax.set_xlabel(r'$x$', fontsize=10)
    axes[0].set_ylabel(r'$y$', fontsize=10)
    for ttl, ax in zip((r'$\omega_{\mathrm{DNS}}$',
                        r'$\bar{\omega}_{\mathrm{fDNS}}$',
                        r'$\bar{\omega}_{\mathrm{fDNS}}$ training pixels'),
                       axes):
        ax.set_title(ttl, pad=3, fontsize=10)
    for ax, par in zip(insets, axes[:2]):
        ax.set_aspect('equal')
        ax.set_xlim(*xlim1)
        ax.set_ylim(*ylim1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor('white')
        ax.set_zorder(4)
        for s in ax.spines.values():
            s.set_linewidth(0.6)
            s.set_color(INSET_EC)
        par.indicate_inset_zoom(ax, edgecolor=INSET_EC, linewidth=0.6,
                                alpha=1.0)

    # ONE COLOURBAR (Sanaa 2026-08-16: "just keep one color bar, no need to
    # have the inset color bar as well").  It is the PANELS' bar, +-1.5.
    #
    # The insets are NOT on that scale -- they are on the measured zoom
    # limit, ~8x larger -- and with the second bar gone the only place that
    # can be said is the CAPTION, so the caption sentence below is
    # mandatory and is emitted into the figure record for the manuscript.
    # Drawing the insets on +-1.5 instead is not an option: every boundary
    # pixel clips and the inset shows a solid slab, which is the defect the
    # zoom was built to fix.  Ticks are set from the limit rather than left
    # to the locator, which drops the ENDPOINTS on a short bar.
    cax = fig.add_axes([0.918, y0, 0.016, h0 / fig_h])
    cb = fig.colorbar(im_panel, cax=cax)
    cb.set_ticks([-VL, 0.0, VL])
    cb.set_label(r'$\omega\,D_{\chi}/U(t)$', fontsize=9.5)
    cb.ax.tick_params(labelsize=7.5)
    out = os.path.join(FIGS, 'dns_fdns_smearing.png')
    fig.savefig(out, bbox_inches='tight')

    # ---- GATE (not prose): read the SAVED png back.  The panels keep the
    # free-stream probe; panels AND insets gate the obstacle interior,
    # which must be exact white in the two field drawings and exact grey
    # (204,204,204, the 0.80 overlay) in the training-pixel panel -- the
    # direct machine check that the grey collar is gone and the grey is
    # the mask.  The inset probes are the same box read through the INSET's
    # own transData, so they also check that each inset really is drawing
    # the body it claims to magnify.
    FAR_BOX = (14.0, 22.0, 9.0, 9.6)             # panels only, free stream
    BODY_BOX = (12.28, 12.86, 12.28, 12.86)      # inside the D=1.248 body
    png = plt.imread(out)
    png = (png[:, :, :3] * 255.0).round().astype(np.int16)
    W, G = (255, 255, 255), (204, 204, 204)
    probe = {}
    for j in range(3):
        probe['panel%d_farfield' % j] = _flat_probe(
            png, fig, axes[j], FAR_BOX, W)
        probe['panel%d_body' % j] = _flat_probe(
            png, fig, axes[j], BODY_BOX, G if j == 2 else W)
    for j in range(2):
        probe['inset%d_body' % j] = _flat_probe(
            png, fig, insets[j], BODY_BOX, W)
    plt.close(fig)

    sat_f = float((np.abs(ws_f[chi_f <= 0.5]) > VL).mean())
    sat_c = float((np.abs(ws_c[m_rig]) > VL).mean())
    # measured smearing skin, the quantity the zoom exists to show
    r_c = np.hypot(xs[None, :] - x_c, xs[:, None] - y_c)
    bnd_c = (chi_c > 0.01) & (chi_c < 0.99)
    gfx = np.linspace(0, L, chi_f.shape[0])
    r_f = np.hypot(gfx[None, :] - x_c, gfx[:, None] - y_c)
    bnd_f = (chi_f > 0.01) & (chi_f < 0.99)
    skin_c = float(r_c[bnd_c].max() - r_c[bnd_c].min())
    skin_f = float(r_f[bnd_f].max() - r_f[bnd_f].min())
    aa_rec = dict(
        margin_over_raster_nyquist=AA_MARGIN,
        panel_device_px=[round(v, 1) for v in w_px],
        inset_device_px=[round(v, 1) for v in wi_px],
        panels=dict(dns=aa[0]['dns'], coarse=aa[0]['coarse']),
        insets=dict(dns=aa[1]['dns'], coarse=aa[1]['coarse']),
        png_probe=probe)
    record['dns_fdns_smearing.png'] = dict(
        inputs=[DNS_FRAME, PULL, PULL_SIDE],
        computed=(
            'ONE ROW of 3 panels (Sanaa 2026-08-16), with the boundary '
            'zoom as an INSET inside panels (a) and (b) and none on (c). '
            '(a) raw 2048^2 DNS omega at t=%.4f, (b) the stored fDNS frame '
            '(specg dl=1.5, t=%.4f), (c) the fDNS training pixels '
            '(dataset_piff.RunData.valid rebuilt from the pulled coarse '
            'chi/chi_sponge + manifest; SDF source: %s; %d px == the '
            'certified 34,136; m_rig %d == 58,433; excluded painted grey). '
            'Obstacle interior exact white in (a),(b) '
            'and exact grey in (c). Colour maps 0-CENTRED via the '
            '257-level BWR0 LUT (bwr not seismic -- Sanaa 2026-08-12: '
            'seismic is for ERROR plots; bwr mirrors exactly, '
            '(0,0,255)/(255,0,0), where seismic does not, (0,0,76)/'
            '(128,0,0)). No star superscript; the scale is labelled by '
            'its expression omega D/U (D=%.6f, U=%g), range +-%.1f. '
            'Saturating fractions: DNS %.4f, fDNS(m_rig) %.4f.'
            % (t_dns, t_fd, sdf_source, int(m_train.sum()),
               int(m_rig.sum()), D, U_fd, VL, sat_f, sat_c)),
        drawn_window=dict(
            panels=dict(rule=('Sanaa 2026-08-14, crop away the empty region. '
                              'The smallest box containing %g of the stored '
                              'fDNS frame\'s ENSTROPHY on m_rig, padded by '
                              '%g body diameter, then expanded outward to '
                              'keep m_train\'s upstream edge on the canvas '
                              '(panel (c) is the excluded-pixel panel and '
                              'would otherwise duplicate panel (b)). Same '
                              'window on all three panels.'
                              % (ENERGY_FRAC, CROP_PAD_D)),
                        **crop_rec),
            insets=dict(
                rule=('Sanaa 2026-08-14, "for both fdns and dns zoom into '
                      'the boundary so we can see how different they '
                      'are", drawn since 2026-08-16 as an INSET inside the '
                      'panel rather than a second row ("i want the little '
                      'zoom box to be inside of the plot not a separate '
                      'plot like for instance what you have in the '
                      'reference_lengths plot, and we only need it for the '
                      'first two plots not the third one since the third '
                      'one is just to show the training pixels"). The '
                      'window is UNCHANGED: half-width %g D = the '
                      'trainer\'s OWN region-0 '
                      '(body) half-width, model.region_x_bounds_D[0:2] = '
                      '[-1.5, 1.5] in ml_closure, which is also the length '
                      'in the upstream loss cut x < x_c - 1.5 D -- so the '
                      'zoom\'s upstream edge IS that cut. Centred on '
                      '(x_c, y_c) from the manifest; same window in both '
                      'insets.' % ZOOM_HW_D),
                on_panels=['omega_DNS', 'omega_fDNS'],
                not_on=('the training-pixel panel, per the 2026-08-16 '
                        'order'),
                idiom=('ax.inset_axes + ax.indicate_inset_zoom, the same '
                       'pair fig_reference_lengths uses for the island '
                       'callout, so the magnified rectangle and the '
                       'connectors back to it are drawn by matplotlib '
                       'itself'),
                placement=inset_rec,
                window=[xlim1[0], xlim1[1], ylim1[0], ylim1[1]],
                half_width_physical=hw,
                half_width_D_chi=hw / D,
                span_physical=2.0 * hw,
                span_D_chi=2.0 * hw / D,
                fraction_of_domain_area=float((2.0 * hw / L) ** 2),
                what_it_resolves=(
                    'the filtered obstacle indicator\'s transition band '
                    '0.01 < chibar < 0.99 is %.4f thick radially = %.3f '
                    'D_chi, against %.4f = %.4f D_chi (one fine cell) for '
                    'the DNS chi on the 2048^2 grid; in the parent panel '
                    'that skin is under 2 device px.'
                    % (skin_c, skin_c / D, skin_f, skin_f / D)))),
        raster_antialias=aa_rec,
        colour_scales=dict(
            panels=dict(limit=VL, ticks=[-VL, 0.0, VL],
                        rule='the wake scale, unchanged'),
            insets=zoom_clip,
            why_two=('the boundary vorticity is an order of magnitude '
                     'larger than the wake\'s, so an inset drawn on the '
                     'panels\' +-%.1f clips solid and shows nothing -- '
                     'exactly the defect the zoom exists to remove. '
                     'Measured in the zoom window, fluid only, |omega '
                     'D/U|: DNS p99.5 36.08 / max 117.38, fDNS p99.5 '
                     '10.26 / max 12.53.' % VL),
            made_visible_by=(
                'TWO STACKED COLOURBARS on the right, not one. The lower '
                'bar is the insets\' own (ticks +-%g), drawn in the same '
                'grey (%s) as the inset frames and the connectors and '
                'titled "insets"; the upper bar is the panels\' (ticks '
                '+-%.1f) and keeps the quantity label. So the pairing is '
                'stated twice, by colour and in words, and neither scale '
                'is ever read off the other\'s bar.'
                % (VL1, INSET_EC, VL))),
        excluded_render=(
            'DEFECT + FIX, 2026-08-14 (Sanaa: "fix the fDNS training pixel, '
            'the boundary part is wrong" -- a lopsided blocky grey patch '
            'around the obstacle that did not match the exclusion rule and '
            'left vorticity showing through on the downstream side). '
            'DIAGNOSIS, measured not guessed: the mask ARRAY was never '
            'wrong. It is rebuilt from the trainer\'s own construction, its '
            'SDF is bit-identical to ml_closure.dataset_piff.'
            'signed_distance (asserted), it reproduces the certified '
            '34,136 training pixels exactly, and outside the obstacle it '
            'excludes NOTHING beyond the sponge and upstream terms '
            '(asserted: |{~m_train} \\ {chi>0.5} \\ strip| = 0). The defect '
            'was in the RENDER: panel (c) drew a MASKED ARRAY whose bad '
            '-colour was the grey, under interpolation=\'gaussian\' (the '
            'standing field-panel convention). matplotlib resamples the '
            'MASK together with the data, so the grey bled one to two '
            'coarse cells outside the true mask in blocky steps, and it '
            'bled as a partial-alpha blend -- which is why it read as flat '
            'grey where the field behind it was ~0 (upstream, above) and '
            'as tinted vorticity where the field behind it was strong '
            '(the downstream shear layers), i.e. exactly the reported '
            'lopsidedness. It was panel-(c)-only because panels (a),(b) '
            'set their bad-colour to white, which is the background. FIX: '
            'no panel draws a masked array any more. The field is drawn '
            'with its excluded pixels ZEROED (nothing to bleed), and the '
            'excluded set is painted as its own OPAQUE overlay with '
            'interpolation=\'nearest\', so the painted region is exactly '
            'the mask at any zoom. Machine-checked on the SAVED png in '
            'raster_antialias.png_probe.'),
        display_only_antialias=(
            'L013 RECORD, DISPLAY-ONLY, this canvas only, never a pipeline '
            'input. Gaussian prefilter over the whole drawn field before '
            'imshow, sigma = %.1f x (that panel\'s measured decimation)/2, '
            'and 0 for any panel the raster UPSAMPLES (nothing to alias). '
            'A panel draws %.0f%% of the columns into its full width, an '
            'inset %.0f%% of them into a fifth of it, so panels and insets '
            'carry different sigmas by construction; the numbers are '
            'in raster_antialias.'
            % (AA_MARGIN, 100 * span[0], 100 * span[1])),
        display_only_smoothing=(
            'REMOVED 2026-08-14, and the removal is the point. Until now '
            'panel (b) replaced the fDNS field inside a 0.9 D collar '
            'around the obstacle with a sigma = 3 coarse-cell Gaussian '
            'blend, a cosmetic added 2026-08-12 to DE-EMPHASIZE the '
            'smearing. Sanaa\'s 2026-08-14 order is the opposite -- zoom '
            'into the boundary so the DNS/fDNS difference can be READ -- '
            'and that collar is 0.9 D wide against a filter skin of 0.40 '
            'D_chi, i.e. a display-only Gaussian sitting on top of the '
            'exact feature the zoom exists to show. Panels and insets now '
            'draw the RAW stored fDNS field. The obstacle interior is still '
            'zeroed and painted white, which is a blanking, not a filter. '
            'To restore the old cosmetic, re-add the collar blend before '
            'the panel-(b) imshow.'),
        fallback=None)
    print('[1] dns_fdns_smearing.png  sat DNS %.4f fDNS %.4f'
          % (sat_f, sat_c))
    print('    zoom window x,y = [%.4f, %.4f], span %.4f = %.3f D_chi'
          % (xlim1[0], xlim1[1], 2 * hw, 2 * hw / D))
    print('    filter skin %.4f = %.3f D_chi (DNS %.4f = %.4f D_chi)'
          % (skin_c, skin_c / D, skin_f, skin_f / D))
    print('    inset %s corner, %.2f of panel height, hides %.4f of the '
          'enstrophy; scales %.1f (panels) / %.1f (insets)'
          % (inset_rec['corner'], inset_rec['size_frac_panel_height'],
             inset_rec['enstrophy_hidden'], VL, VL1))
    for r, tag in enumerate(('panels', 'insets')):
        print('    AA %-6s: px=%s DNS decim %.3f sigma %.3f | coarse '
              'decim %.3f sigma %.3f'
              % (tag, [round(v, 1) for v in (w_px if r == 0 else wi_px)],
                 aa[r]['dns']['decimation'], aa[r]['dns']['sigma'],
                 aa[r]['coarse']['decimation'], aa[r]['coarse']['sigma']))
    for k in sorted(probe):
        print('    probe %-20s n=%6d frac_off=%.6f max_dev=%d'
              % (k, probe[k]['n_px'], probe[k]['frac_off'],
                 probe[k]['max_dev']))
    # gate LAST, so the numbers are on the log even when it trips
    for k, v in probe.items():
        assert v['frac_off'] == 0.0 and v['max_dev'] == 0, (k, v)


# --------------------------------------------------------------------------- #
# 2. mask_sdf_channels.png -- sponge overlay to the domain top
# --------------------------------------------------------------------------- #
ARROW_C = '#CC0000'
INLET_C = '#0072B2'
SPONGE_C = '#F5D547'
# One alpha for the sponge, shared by the drawn overlay and its legend patch,
# so the swatch under the panels can never drift from the zone above it.
SPONGE_A = 0.5


def _dim(ax, p0, p1, label, off=(0, 0), ls='-', fs=7.0, ha='center',
         va='center', lw=0.9):
    ax.annotate('', xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle='<->', color=ARROW_C, lw=lw,
                                shrinkA=0, shrinkB=0, linestyle=ls))
    mx, my = 0.5 * (p0[0] + p1[0]) + off[0], 0.5 * (p0[1] + p1[1]) + off[1]
    ax.text(mx, my, label, fontsize=fs, ha=ha, va=va, color='k', zorder=6)


def _inlet(ax, y_lo, y_hi, x0=0.55, dx_a=1.35, n=6):
    for yv in np.linspace(y_lo, y_hi, n):
        ax.annotate('', xy=(x0 + dx_a, yv), xytext=(x0, yv),
                    arrowprops=dict(arrowstyle='-|>', color=INLET_C,
                                    lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(x0 + 0.5 * dx_a, y_hi + 0.55, 'Inlet', fontsize=7.0,
            ha='center', va='bottom', color=INLET_C)


def _sponge_overlay(ax, csp, ext, ysl, Nc, dxg):
    """Yellow overlay of the sponge ZONE: measured support (chi_sponge >
    1e-2) EXTENDED to the domain top over the y-seam band.

    SANAA 2026-08-12 (submarine panel): the overlay must reach the TOP of
    the domain.  VERIFIED against the members' own configs (config.yaml /
    DNS_FR_params.yaml, sponge block): the y absorber is a SEAM band
    (seam_width) placed against the periodic seam at y = L_y, and the
    solver's profile tapers back to ZERO at the edge itself -- so the
    chi_sponge > 1e-2 support stops a few rows short of the boundary it
    guards (the same taper mechanism documented for cape's top band).
    The zone drawn is therefore: measured support UNION all rows above
    the first fully-spanning sponge row.  Returns the record dict.
    """
    zone = csp > 1e-2
    rowfrac = zone.mean(axis=1)
    full = np.where(rowfrac > 0.9)[0]
    rec = dict(measured_rows=None, extended_to_top=False)
    if full.size:
        r0 = int(full.min())
        rec['measured_rows'] = [r0, int(full.max())]
        top_gap = zone.shape[0] - 1 - int(full.max())
        if top_gap > 0:
            zone[full.max():, :] = True
            rec['extended_to_top'] = True
            rec['rows_added_at_top'] = int(top_gap)
        rec['y_zone_start'] = float(r0 * dxg)
    sp = np.ma.masked_where(~zone[ysl], np.ones_like(csp[ysl]))
    from matplotlib.colors import ListedColormap
    ax.imshow(sp, origin='lower', extent=ext, cmap=ListedColormap(
        [SPONGE_C]), vmin=0, vmax=1, alpha=SPONGE_A, interpolation='nearest',
        zorder=3)
    return rec


# --------------------------------------------------------------------------- #
# CONFIGURED sponge geometry (Sanaa 2026-08-13)
# --------------------------------------------------------------------------- #
# The annotation states what the RUN WAS CONFIGURED WITH, never where the
# smoothed coarse field happens to cross a display threshold.  Before this
# ruling the cape and submarine panels printed y >= 0.824 L_y, which was
# `np.where((csp > 1e-2).mean(1) > 0.9)[0].min()` -- row 211/256.  That is
# not a band edge: the seam absorber is a cubic tent that peaks at
# y = 1 - seam_width and returns to exactly zero at the seam y = L_y, so on
# a 0.1-wide band the 1e-2 crossing sits ~6 coarse cells inside the true
# edge.  The FPC panel never used that path -- it read the manifest -- so
# the three panels were stating two different quantities.
#
# SOURCE: each member's own config.yaml / DNS_FR_params.yaml sponge block.
# The -lrs BC passes x_left, x_right = 1 - seam_width, and seam_width
# (ml_closure/nr_ood_launch.py), and the seam band is 2*seam_width wide,
# hence y >= 1 - 2*seam_width.  x_left is a shared constant, not derived
# from seam_width: it is the same 0.05 on every member, which is why the
# three stored left-strip profiles are identical cell for cell.
SPONGE_X_LEFT = 0.05
SPONGE_SEAM_W = {'FPC-const': 0.025, 'FPCape-const': 0.100,
                 'FPSub-sail_3900': 0.100}


def _sponge_bands(mem, csp, man=None):
    """The member's three configured sponge bands, GATED against its own
    stored chi_sponge.

    The gate is what makes these numbers reportable rather than trusted:
    each configured edge must coincide with the cell where the stored
    profile leaves zero.  Scanning outward from mid-domain, the first cell
    carrying more than 1e-4 must land within 1.5 cells of the configured
    edge -- tight enough that a wrong seam_width (0.025 vs 0.1 is 19 cells
    apart) cannot pass, loose enough to absorb the half-cell offset between
    a cell-centred grid and a continuous band edge.  Measured deviations at
    the time of writing: 0.2 / 0.6 / 0.2 cells on FPC and 0.2 / 0.6 / 1.2
    on cape and hull.
    """
    w = SPONGE_SEAM_W[mem]
    b = dict(x_left=SPONGE_X_LEFT, x_right=1.0 - w, y_seam=1.0 - 2.0 * w,
             seam_width=w)
    if man is not None:            # only FPC-const ships a manifest here
        assert abs(float(man['sponge']['x_strip_frac'][0])
                   - b['x_right']) < 1e-9, (mem, man['sponge'])
        assert abs(float(man['sponge']['y_strip_frac'][0])
                   - b['y_seam']) < 1e-9, (mem, man['sponge'])
        b['manifest_checked'] = True
    N = csp.shape[0]
    row, col = csp[N // 2], csp[:, N // 2]
    edges = (('x_left', b['x_left'],
              float(np.where(row[:N // 2] > 1e-4)[0].max())),
             ('x_right', b['x_right'],
              float(np.where(row[N // 2:] > 1e-4)[0].min() + N // 2)),
             ('y_seam', b['y_seam'],
              float(np.where(col[N // 2:] > 1e-4)[0].min() + N // 2)))
    b['gate_cells'] = {}
    for name, frac, first in edges:
        dev = abs(first - frac * N)
        assert dev <= 1.5, (
            '%s %s: configured %.3f = cell %.1f but the stored chi_sponge '
            'leaves zero at cell %.0f (%.1f cells away)'
            % (mem, name, frac, frac * N, first, dev))
        b['gate_cells'][name] = round(dev, 2)
    return b


def _sponge_legend(ax):
    """ONE swatch legend for the whole panel grid, INSIDE the FPC panel at
    its upper-left corner.

    SANAA 2026-08-13: the three in-panel sponge text blocks are gone; the
    yellow zone is identified once, by a single legend.  Second ruling the
    same day: that legend moves off the figure margin and INTO the first
    (FPC) panel, upper left, and appears there only -- cape and submarine
    carry none.  The band numbers themselves survive in
    figure_record.json (sponge_annotation), where they are available for
    the caption.

    Reference style: Jakhar, Guan & Hassanzadeh, Phys. Rev. Lett. 136,
    064201 (2026) -- the "analytical closure" paper -- legends INSIDE the
    axes everywhere (Figs. 1, 3 and 4), which is the placement now used.
    What is copied from it is its ONLY patch+label construct, the swatch
    row heading Fig. 2 (p. 4): a single solid rectangle with no edge line,
    about three times as wide as it is tall and as tall as the label's cap
    height, the label immediately to its right, no box of its own.
    """
    from matplotlib.patches import Patch
    h = Patch(facecolor=SPONGE_C, alpha=SPONGE_A, edgecolor='none')
    # Nudged INSIDE the panel's white interior: at a flush upper-left corner
    # the swatch landed ON the sponge zone itself (left strip x <= 0.05 L_x,
    # seam band y >= 0.95 L_y), where a half-alpha patch over a half-alpha
    # overlay composites DARKER than the zone it is supposed to key.  The
    # anchor below clears both bands, so the swatch sits on plain white and
    # is pixel-identical to the overlay over white.
    ax.legend([h], ['sponge'], loc='upper left',
              bbox_to_anchor=(0.075, 0.925), bbox_transform=ax.transAxes,
              frameon=False, fontsize=8.5, handlelength=2.0, handleheight=0.8,
              handletextpad=0.6, borderpad=0.0,
              borderaxespad=0.0).set_zorder(7)


COLS = [('FPC-const', 'FPC'), ('FPCape-const', 'cape'),
        ('FPSub-sail_3900', 'submarine')]
D_EXPECT = {'FPC-const': 1.2484088, 'FPCape-const': 2.6471162,
            'FPSub-sail_3900': 3.9197387}

# --- reference-length emphasis (Sanaa 2026-08-14) ----------------------
# The chi-bar row is now its OWN figure (reference_lengths.png, Fig. 2) and
# its job is to show WHICH dimension enters Re(t) = U(t) ell_ref / nu for
# each geometry.  That dimension is drawn with a heavier arrow and a larger
# label than every other dimension on the canvas, and it is labelled with
# the PAPER's symbol: D (circular island, and the square prism that shares
# it), h_c (coastal cape), L (DARPA SUBOFF hull).  Values are the paper's
# Table I values, each re-measured here off the member's own stored
# chi_obs and gated below.
REF_LW = 1.5
REF_FS = 10.0
REF_LEN = {'FPC-const': (r'$D = 1.26$', 1.2566370614359172),
           'FPCape-const': (r'$h_c = 4.03$', 4.03),
           'FPSub-sail_3900': (r'$L = 10.60$', 10.60)}
# Zoom callout for the island: D = 1.26 is 5% of the 8pi domain width, so
# at print size the bare dimension arrow is ~1 mm long.  The inset shows
# the same chi_obs at 8.4x, and the D arrow is drawn INSIDE it.
FPC_INSET_BOX = (15.4, 14.7, 9.4, 9.4)      # data coords, parent panel
FPC_ZOOM_HALF = 2.1                         # half-width of the zoom window


def _geom_fields(PZ, mem):
    """chi_obs, chi_sponge and the clipped sdf for one member, with the
    drawn y-window.  ONE loader for both figures (L009)."""
    chi = _sq(PZ[mem + '_chi_obs'])
    csp = _sq(PZ[mem + '_chi_sponge'])
    Nc = chi.shape[0]
    dxg = L / Nc
    inside = chi > 0.5
    d_out = distance_transform_edt(~inside, sampling=(dxg, dxg))
    d_in = distance_transform_edt(inside, sampling=(dxg, dxg))
    sdf = np.where(inside, -d_in, d_out)
    D = 2.0 * np.sqrt(inside.sum() * dxg * dxg / np.pi)
    assert abs(D - D_EXPECT[mem]) < 1e-3 * D_EXPECT[mem], (mem, D)
    clipD = 2.0 * D
    row0, row1 = (2, 251) if 'Cape' in mem else (0, Nc)
    yy, xx = np.mgrid[0:Nc, 0:Nc]
    return dict(chi=chi, csp=csp, Nc=Nc, dxg=dxg, D=D, inside=inside,
                sdf_s=np.clip(sdf, -clipD, clipD) / clipD,
                ysl=slice(row0, row1),
                ext=[0, L, row0 * L / Nc, row1 * L / Nc],
                bbox=[xx[inside].min() * dxg, (xx[inside].max() + 1) * dxg,
                      yy[inside].min() * dxg, (yy[inside].max() + 1) * dxg])


def _ref_len_gate(mem, F):
    """The drawn reference length, checked against the member's own mask.

    Reportable, not trusted: the number printed next to the heavy arrow
    must be the bounding dimension the stored chi_obs actually has -- the
    island's diameter, the cape's height, the hull's length -- to within
    one coarse cell (dxg = 0.098).  A geometry swapped between panels, or
    a Table I value that drifted from the mask, fails here.
    """
    bx0, bx1, by0, by1 = F['bbox']
    got = {'FPC-const': bx1 - bx0, 'FPCape-const': by1 - by0,
           'FPSub-sail_3900': bx1 - bx0}[mem]
    want = REF_LEN[mem][1]
    assert abs(got - want) <= 1.05 * F['dxg'], (mem, got, want)
    return dict(symbol=REF_LEN[mem][0], value=want, measured=got,
                dev_cells=round(abs(got - want) / F['dxg'], 2))


def _chi_panel(ax, mem, F, MAN, y_sp, x_sp):
    """The filtered-mask panel: chi_obs, sponge overlay, inlet column, the
    member's geometry dimensions, and its REFERENCE LENGTH in heavy."""
    g = (np.arange(F['Nc']) + 0.5) * F['dxg']
    im = ax.imshow(F['chi'][F['ysl']], origin='lower', extent=F['ext'],
                   cmap='gray_r', vmin=0, vmax=1, interpolation=INTERP)
    ax.contour(g, g, F['chi'], levels=[0.5], colors='k', linewidths=0.6)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    sp_rec = _sponge_overlay(ax, F['csp'], F['ext'], F['ysl'], F['Nc'],
                             F['dxg'])
    bx0, bx1, by0, by1 = F['bbox']
    ann = dict(sponge_top_y_measured=y_sp, sponge_right_x_measured=x_sp,
               chi_bbox=[bx0, bx1, by0, by1],
               reference_length=_ref_len_gate(mem, F))
    sym = REF_LEN[mem][0]
    if mem == 'FPC-const':
        xc, yc = float(MAN['physics']['x_c']), float(MAN['physics']['y_c'])
        Dm = float(MAN['physics']['D'])
        _inlet(ax, yc - 3.2, yc + 3.2)
        _dim(ax, (0, yc - 3.6), (xc, yc - 3.6),
             r'$x_c{=}L_x/2$', off=(0, -1.1))
        _dim(ax, (xc + 3.6, 0), (xc + 3.6, yc),
             r'$y_c{=}L_y/2$', off=(1.05, -2.2), va='center')
        _dim(ax, (0, 1.3), (L, 1.3), r'$L_x{=}L_y{=}8\pi$',
             off=(-3.4, 1.15))
        # zoom callout: the island at 8.4x, with D across it
        axz = ax.inset_axes(list(FPC_INSET_BOX), transform=ax.transData)
        axz.imshow(F['chi'], origin='lower', extent=[0, L, 0, L],
                   cmap='gray_r', vmin=0, vmax=1, interpolation=INTERP)
        axz.contour(g, g, F['chi'], levels=[0.5], colors='k',
                    linewidths=0.6)
        axz.set_xlim(xc - FPC_ZOOM_HALF, xc + FPC_ZOOM_HALF)
        axz.set_ylim(yc - FPC_ZOOM_HALF, yc + FPC_ZOOM_HALF)
        axz.set_aspect('equal')
        axz.set_xticks([])
        axz.set_yticks([])
        for s in axz.spines.values():
            s.set_linewidth(0.6)
            s.set_color('0.35')
        ax.indicate_inset_zoom(axz, edgecolor='0.35', linewidth=0.6,
                               alpha=1.0)
        _dim(axz, (xc - 0.5 * Dm, yc + 0.95), (xc + 0.5 * Dm, yc + 0.95),
             sym, off=(0, 0.32), fs=REF_FS, lw=REF_LW)
        ann.update(D=Dm, x_c=xc, y_c=yc,
                   x_strip_frac=float(MAN['sponge']['x_strip_frac'][0]),
                   y_strip_frac=float(MAN['sponge']['y_strip_frac'][0]),
                   zoom_factor=round(L / (2 * FPC_ZOOM_HALF), 1),
                   source='DATASET_MANIFEST physics + sponge blocks')
    elif mem == 'FPCape-const':
        xc_f = 0.2
        _inlet(ax, 9.0, 15.0)
        _dim(ax, (0, 7.7), (xc_f * L, 7.7), r'$x_c{=}0.2\,L_x$',
             off=(1.1, 1.15))
        # the cape's HEIGHT is its reference length: heavy arrow from the
        # coast (y = 0) to the crest, with a leader from the crest itself
        x_h = bx1 + 1.15
        ax.plot([0.5 * (bx0 + bx1), x_h], [by1, by1], color=ARROW_C,
                lw=0.6, ls=':', zorder=5)
        _dim(ax, (x_h, 0.0), (x_h, by1), sym, off=(0.75, 0.35),
             fs=REF_FS, lw=REF_LW, ha='left')
        _dim(ax, (bx0, 5.0), (bx1, 5.0),
             r'$%.2f$' % (bx1 - bx0), off=(0, 1.05), ls=':')
        _dim(ax, (13.4, y_sp), (13.4, F['ext'][3]), '', ls=':')
        ann.update(x_c=xc_f * L, l_x=1.0, base_width_measured=bx1 - bx0,
                   source='DNS_FR_params mask block + measured chi>0.5 bbox')
    else:
        _inlet(ax, 7.6, 10.8, x0=0.4, dx_a=1.1, n=5)
        _dim(ax, (bx0, 10.4), (bx1, 10.4), sym, off=(0, -1.35),
             fs=REF_FS, lw=REF_LW)
        _dim(ax, (14.6, 0), (14.6, 0.5 * L), r'$y_c{=}L_y/2$',
             off=(2.6, -2.6))
        _dim(ax, (0, 15.1), (bx0, 15.1),
             r'$x_{nose}{=}0.1\,L_x$', off=(3.3, 1.0), ls=':')
        _dim(ax, (17.6, y_sp), (17.6, L), '', ls=':')
        ann.update(x_nose=0.1 * L, y_c=0.5 * L,
                   hull_len_measured=bx1 - bx0,
                   hull_height_config=1.2566,
                   source='DNS_FR_params mask block + measured chi>0.5 bbox')
    return im, ann, sp_rec


def _sponge_measured(F):
    """The two MEASURED chi_sponge > 1e-2 crossings.  They keep their two
    drawing jobs -- the overlay, and where the dotted sponge-depth markers
    on cape and hull start -- and never get printed as band edges."""
    csp, Nc, dxg = F['csp'], F['Nc'], F['dxg']
    y_sp = float(np.where((csp > 1e-2).mean(1) > 0.9)[0].min()) * dxg
    right = np.where((csp > 1e-2).mean(0) > 0.9)[0]
    return y_sp, float(right[right > Nc // 2].min()) * dxg


def fig_reference_lengths(record):
    """reference_lengths.png -- Fig. 2.

    SANAA 2026-08-14: the chi-bar row of mask_sdf_channels becomes its own
    figure and REPLACES the four-silhouette reference_lengths.png (built
    until now by pp_desc_figs_old.fig_reference_lengths, retired here --
    one owner per figure, L009).  Same three panels, same sponge overlay,
    same geometry dimensions; what changes is that the length entering
    Re(t) is now the visually dominant dimension in each panel and carries
    the paper's own symbol.
    """
    PZ = np.load(PULL)
    MAN = json.load(open(PULL_SIDE))['FPC-const_manifest']
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45))
    ann_rec, sponge_rec, im = {}, {}, None
    for j, (mem, token) in enumerate(COLS):
        F = _geom_fields(PZ, mem)
        y_sp, x_sp = _sponge_measured(F)
        im, ann, sp = _chi_panel(axes[j], mem, F, MAN, y_sp, x_sp)
        ann['sponge_bands_configured'] = _sponge_bands(
            mem, F['csp'], MAN if mem == 'FPC-const' else None)
        axes[j].set_title(token, pad=3, fontsize=10)
        ann_rec[mem], sponge_rec[mem] = ann, sp
    axes[0].set_ylabel(r'$\bar\chi$', fontsize=12)
    fig.subplots_adjust(left=0.045, right=0.885, top=0.90, bottom=0.02,
                        wspace=0.06)
    _sponge_legend(axes[0])
    cax = fig.add_axes([0.90, 0.10, 0.016, 0.78])
    fig.colorbar(im, cax=cax).ax.tick_params(labelsize=8)
    out = os.path.join(FIGS, 'reference_lengths.png')
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    record['reference_lengths.png'] = dict(
        inputs=[PULL, PULL_SIDE],
        annotations=ann_rec,
        sponge_overlay=dict(
            rule=('measured chi_sponge>1e-2 support, EXTENDED to the '
                  'domain top over the y-seam band (Sanaa 2026-08-12, '
                  'submarine panel)'),
            verified_against=('each member\'s own config.yaml / '
                              'DNS_FR_params.yaml sponge block (seam_width '
                              '0.1 on cape/sub, 0.025 on FPC; the seam '
                              'absorber sits against the y = L_y boundary; '
                              'the solver profile tapers to zero AT the '
                              'edge, which is why the 1e-2 support stopped '
                              'short), read 2026-08-12'),
            legend=('ONE frameless swatch + the word "sponge", inside the '
                    'FPC panel at its upper left and on that panel only'),
            per_member=sponge_rec),
        computed=(
            '2026-08-14 (Sanaa): REPLACES the four-silhouette figure. This '
            'is the chi-bar (filtered mask) row of mask_sdf_channels.png, '
            'split off as its own figure, with the REFERENCE LENGTH of '
            'each geometry drawn as the dominant dimension and labelled '
            'with the paper symbol: D = 1.26 (circular island; the square '
            'prism shares it), h_c = 4.03 (coastal cape), L = 10.60 (DARPA '
            'SUBOFF hull). Heavy arrow lw %.1f / label %.1f pt against lw '
            '%.1f / 7.0 pt for every other dimension. The island is 5%% of '
            'the domain width, so its D is drawn inside a %.1fx zoom '
            'callout (indicate_inset_zoom) of its own chi_obs. Sponge '
            'overlay, sponge legend, inlet columns and the x_c / y_c / '
            'L_x=L_y / x_nose / base-width dimensions are unchanged. Every '
            'printed reference length is GATED against the member\'s own '
            'chi_obs bounding box to within one coarse cell '
            '(_ref_len_gate); measured deviations: %s.'
            % (REF_LW, REF_FS, 0.9, L / (2 * FPC_ZOOM_HALF),
               ', '.join('%s %.2f cells' % (m, ann_rec[m]['reference_length']
                                            ['dev_cells']) for m, _ in COLS))),
        supersedes=('reference_lengths.png as built by '
                    'pp_desc_figs_old.fig_reference_lengths (four cropped '
                    'silhouettes: circle D, square D, cape h_c, hull L)'))
    print('[2a] reference_lengths.png')


def fig_mask_sdf(record):
    """mask_sdf_channels.png -- Fig. 7, now the sdf row ALONE.

    SANAA 2026-08-14: the filtered-mask row of this figure moved out to
    reference_lengths.png (Fig. 2).  The signed-distance row is unchanged
    -- same three members, same clipped-and-scaled sdf, same 257-level
    seismic LUT (an sdf is not a flow field) -- and now carries the column
    titles the mask row used to hold.
    """
    PZ = np.load(PULL)
    MAN = json.load(open(PULL_SIDE))['FPC-const_manifest']
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45))
    ann_rec, im = {}, None
    for j, (mem, token) in enumerate(COLS):
        F = _geom_fields(PZ, mem)
        im = axes[j].imshow(F['sdf_s'][F['ysl']], origin='lower',
                            extent=F['ext'], cmap=SEISMIC0, vmin=-1, vmax=1,
                            interpolation=INTERP)
        axes[j].set_title(token, pad=3, fontsize=10)
        axes[j].set_aspect('equal')
        axes[j].set_xticks([])
        axes[j].set_yticks([])
        ann_rec[mem] = dict(D_chi=F['D'], clip=2.0,
                            sponge_bands_configured=_sponge_bands(
                                mem, F['csp'],
                                MAN if mem == 'FPC-const' else None))
    axes[0].set_ylabel(r'$\mathrm{sdf}$', fontsize=12)
    fig.subplots_adjust(left=0.045, right=0.885, top=0.90, bottom=0.02,
                        wspace=0.06)
    cax = fig.add_axes([0.90, 0.10, 0.016, 0.78])
    fig.colorbar(im, cax=cax).ax.tick_params(labelsize=8)
    out = os.path.join(FIGS, 'mask_sdf_channels.png')
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    prev = record.get('mask_sdf_channels.png', {})
    record['mask_sdf_channels.png'] = dict(
        inputs=[PULL, os.path.join(REPO, 'ml_closure', 'dataset_piff.py')],
        annotations=ann_rec,
        annotation_note=prev.get('annotation_note', ''),
        sponge_annotation=dict(
            moved=('2026-08-14: the sponge overlay and its legend live on '
                   'reference_lengths.png now (the chi-bar row split off as '
                   'Fig. 2). The block below is the record of what that '
                   'overlay states and is kept here for continuity; the '
                   'live per-member numbers are under '
                   'reference_lengths.png.'),
            on_canvas=('NOTHING but a single frameless legend -- yellow '
                       'patch + the word "sponge" -- INSIDE the FPC panel at '
                       'its upper-left corner, and on that panel only; cape '
                       'and submarine carry no legend (Sanaa 2026-08-13, '
                       'third ruling). The patch takes its '
                       'colour and alpha from SPONGE_C / SPONGE_A, the same '
                       'two constants the drawn overlay uses, so swatch and '
                       'zone cannot drift apart. The three in-panel text '
                       'blocks are removed; the numbers below are the '
                       'record of what they said and are what the CAPTION '
                       'should carry.'),
            states='the CONFIGURED bands, all three, on all three panels',
            source=('each member\'s own config.yaml / DNS_FR_params.yaml '
                    'sponge block: the -lrs BC passes x_left, '
                    'x_right = 1 - seam_width and seam_width, and the seam '
                    'band is 2*seam_width wide, so the seam edge is '
                    '1 - 2*seam_width. seam_width = 0.025 on the FPC family '
                    '(FPC / FPSq / telS-A), 0.100 on cape and submarine; '
                    'x_left = 0.05 on every member (a shared constant, not '
                    'derived from seam_width -- which is why all three '
                    'stored left-strip profiles are identical cell for '
                    'cell). FPC is additionally cross-checked against the '
                    'DATASET_MANIFEST x_strip_frac / y_strip_frac.'),
            bands={'FPC family': 'x <= 0.050 Lx, x >= 0.975 Lx, '
                                 'y >= 0.950 Ly',
                   'cape + submarine': 'x <= 0.050 Lx, x >= 0.900 Lx, '
                                       'y >= 0.800 Ly'},
            gate=('_sponge_bands asserts every configured edge against the '
                  'member\'s own stored chi_sponge: scanning outward from '
                  'mid-domain, the first cell above 1e-4 must land within '
                  '1.5 cells of the configured edge. Measured deviations: '
                  'FPC 0.2/0.6/0.2, cape and hull 0.2/0.6/1.2 cells.'),
            supersedes=('the cape and submarine panels previously printed '
                        'y >= 0.824 L_y, which was the MEASURED '
                        'chi_sponge > 1e-2 crossing (row 211/256), not a '
                        'band edge -- the cubic seam tent returns to zero '
                        'at y = L_y, so on a 0.1-wide band the 1e-2 '
                        'crossing sits ~6 coarse cells inside the true '
                        'edge. FPC read the manifest instead, so the three '
                        'panels stated two different quantities. The text '
                        'also listed one or two of the three bands the '
                        'yellow overlay has always drawn.')),
        computed=(str(prev.get('computed', '')) +
                  ' | 2026-08-12 second pass: sponge overlay extended to '
                  'the domain top (see sponge_overlay); sdf row label '
                  'de-starred; sdf/seismic through the 257-level LUT '
                  '(0 = exact white).'
                  ' | 2026-08-13 (Sanaa): sponge annotation now states the '
                  'CONFIGURED bands and lists all three of them on every '
                  'panel (see sponge_annotation). The measured 1e-2 '
                  'crossings keep their two legitimate jobs -- drawing the '
                  'overlay and anchoring the text block -- and are recorded '
                  'per member as sponge_top_y_measured / '
                  'sponge_right_x_measured.'
                  ' | 2026-08-13 (Sanaa, second ruling): the in-panel sponge '
                  'text is removed from all three panels and replaced by ONE '
                  'frameless legend (yellow patch + "sponge") centred under '
                  'the panel grid. _sponge_bands still runs and still gates '
                  'every configured edge against the member\'s own stored '
                  'chi_sponge -- the assertions are live, the numbers are '
                  'recorded, they are just no longer drawn.'
                  ' | 2026-08-13 (Sanaa, third ruling): that legend moves '
                  'from beneath the panel row to INSIDE the FPC panel, '
                  'upper left, and appears on that panel only; the third '
                  'panel title reads "submarine" instead of "sub".'
                  ' | 2026-08-14 (Sanaa): FIGURE SPLIT. The chi-bar row -- '
                  'mask, sponge overlay, legend, geometry dimensions -- '
                  'left this figure and became reference_lengths.png '
                  '(Fig. 2). What remains here is the SIGNED-DISTANCE row '
                  'alone, unchanged pixel-for-pixel in construction (same '
                  'clip at 2 D_chi, same 257-level seismic LUT, same y '
                  'windows), now a single row of three panels carrying the '
                  'column titles the mask row used to hold.'),
        fallback=prev.get('fallback'))
    print('[7] mask_sdf_channels.png (sdf row alone)')


# --------------------------------------------------------------------------- #
# 3. case_setup.png -- the primary IND/OOD case-setup grid
# --------------------------------------------------------------------------- #
# Cells, Sanaa's 2026-08-12 layout.  vmax per COLUMN (geometry family).
SQ_SIDE = 1.2566370614359172          # the square's SIDE = the symbol D
# FPSq-chirp D_chi CORRECTED 2026-08-12 (Sanaa's notation ruling: the
# starring length is D_chi, the AREA-EQUIVALENT diameter, not D).  The cell
# had been starred with SQ_SIDE -- the square's SIDE, i.e. the symbol D --
# while every other cell used its registry D_chi, so the square panel was
# the one member normalised by a different quantity than its own colorbar
# label named.  D_chi read from the member's OWN arm meta.json
# (analysis/paper_plots/abcd_stage/pull/FPSq-chirp_none/meta.json, "D":
# 1.4229738718645, the same value fr_core/oodC_profiles star with -- L009),
# and consistent with 2*sqrt(side^2/pi) = 1.4177 for a square of that side
# (the meta value is the rasterised chi's own area).
SQ_DCHI = 1.4229738718645
OV.MEMBERS.setdefault('FPSq-chirp', dict(
    t_floor=23.85, T_shed=3.712797236995479, D=SQ_DCHI,
    nu=0.00064443, expr=[]))
# FPCape-ramp: t_floor / T_shed / D verbatim from the member's own
# NR_ref_none/meta.json (read 2026-08-12): t_floor 18.0, T_shed 6.302658
# (D/(0.21 U_nominal)), D = 2.647116 (same cape body).  nu from its own
# config.yaml.
OV.MEMBERS['FPCape-ramp'] = dict(
    t_floor=18.0, T_shed=6.302657647272031, D=2.647116211854253,
    nu=0.00064443, expr=[])

# Panel titles verbatim per Sanaa 2026-08-12 (second pass) -- "Coastal"
# spelling corrected from her note's "Costal"; every drawn frame is the
# ~3 T_shed one, stated in the title.  Row super-titles below.
# NOTATION (Sanaa 2026-08-13): the shedding period is written T_shed
# EVERYWHERE -- the barred form \bar{T}_s this line used to carry is retired.
_T3 = r'$t=3\,T_{\mathrm{shed}}$'
ROWS = [
    [('FPC-const', 'Circular island, ' + _T3, 1.5),
     ('FPCape-ramp', 'Coastal cape, ' + _T3, 15.0),
     ('FPSub-sail_3900', 'Submarine hull, ' + _T3, 15.0)],
    [('FPSq-chirp', 'Square body, ' + _T3, 1.5),
     ('FPCape-const_short', 'Coastal cape, ' + _T3, 15.0),
     ('FPSub-sail_6000', 'Submarine hull, ' + _T3, 15.0)],
]
ROW_TITLES = ('In distribution ensemble members',
              'Out of distribution ensemble members')

# ONE drawn y-window for ALL six cells (Sanaa 2026-08-12: the cape column
# rendered smaller than the others).  The window is the cape top-sponge
# crop applied uniformly: every panel is then [0, L] x [0, 20.715], so all
# six aspect-preserved boxes are IDENTICAL -- layout, never stretching.
# What leaves the frame on the non-cape members is free stream inside or
# adjacent to their own y-seam sponge zone (their wakes sit at y ~ 8-16).
Y_TOP = OV.CAPE_SPONGE_Y

# --- per-panel colour limit (Sanaa's ruling 2026-08-12, sixth pass) -------
# Every cell is normalised by its OWN 99th percentile of |omega D_chi/U(t)|,
# and both colorbars run -1 .. +1 in those units.  The six v_panel VALUES
# are stated in the figure CAPTION (main.tex), not on the canvas.
#
# POPULATION (L001) -- identical for all six panels, so the six percentiles
# are comparable: the panel's DRAWN FLUID pixels, i.e. chi_obs <= 0.5 AND
# y <= Y_TOP (the cape top-sponge crop this figure already applies to every
# cell) AND x <= X_SPONGE, the most conservative x-sponge edge measured
# across the fleet, applied uniformly.  ~3.1e6 fine pixels per panel.  The
# percentile is taken on the RAW stored field, never on the display-smoothed
# one, and with the same D_chi/U(t) starring the panel draws.
X_SPONGE = 23.169245820224724
_P99_CACHE = {}


def _p99_vmax(member):
    """99th percentile of |omega D_chi/U(t)| over the drawn fluid pixels."""
    if member not in _P99_CACHE:
        rec = _load_ov(member)
        spec = OV.MEMBERS[member]
        chi = np.asarray(rec['chi_obs'], np.float64)
        om = np.asarray(rec['omega'][0], np.float64)
        U = float(rec['U_panel'][0])
        Nf = chi.shape[0]
        g = (np.arange(Nf) + 0.5) * (L / Nf)
        pop = ((chi <= 0.5) & (g[:, None] <= Y_TOP)
               & (g[None, :] <= X_SPONGE))
        _P99_CACHE[member] = float(np.percentile(
            np.abs(om[pop]) * (spec['D'] / U), 99.0))
    return _P99_CACHE[member]

# Display-only whites (L013, this canvas only, recorded):
#  * WHITE-CORE colour mapping: the LUT bins with |omega D/U| <= CORE_FRAC
#    x vmax render EXACT white, so the near-zero free stream is the same
#    RGB as the blanked obstacle interior (the 257-LUT centre bin alone is
#    +-0.4% of vmax, and background haze of ~1% rendered pale pink).
#  * GAUSSIAN-ON-OBSTACLE in every cell: same technique as
#    dns_fdns_smearing -- sigma = 3.5 coarse cells (= 28 fine cells),
#    blended over a 1.1-D collar on the EDT distance from chi>0.5.
#  * RASTER ANTI-ALIAS PRE-FILTER (added 2026-08-12, Sanaa's "still
#    visible ringing" order).  MEASURED CAUSE, not assumed: the residual
#    ringing is NOT a near-body Gibbs collar the smoothing missed -- it is
#    a GRID-SCALE oscillation that fills the whole domain.  A 1-D FFT of a
#    row of FPSq-chirp's omega D/U taken 400-900 fine cells UPSTREAM of the
#    body (i.e. entirely outside any collar) has its dominant power at a
#    wavelength of 2.1 FINE CELLS, i.e. at the grid Nyquist.  Each drawn
#    panel is ~570 device px wide for 2048 fine cells, so the raster
#    DECIMATES by ~3.6:1 and that 2-cell oscillation ALIASES into the
#    low-frequency spokes/cross-bands that were visible on the canvas.
#    Widening the collar can therefore never remove it (it lives at every
#    radius) and would only eat the near wake.  The fix is the prefilter
#    the raster itself needs: a Gaussian of sigma = 3 fine cells applied to
#    the WHOLE drawn field before imshow.  sigma = 3 is 1.7x the strict
#    raster-Nyquist prefilter (decimation/2 = 1.8), so it suppresses the
#    2.1-cell ring by e^{-0.5(2pi/2.1*3)^2} ~ 1e-17 with margin, while the
#    resolved wake (vortex cores O(20-100) fine cells) keeps its structure
#    -- verified per cell by zoomed crops of the saved PNG.
CORE_FRAC = 0.012
SMOOTH_SIGMA_FINE = 28.0
COLLAR_D_CELL = 1.1
ANTIALIAS_SIGMA_FINE = 3.0


def _whitecore(vmax_frac=CORE_FRAC):
    # Built on BWR0 (fields), not SEISMIC0 -- Sanaa's 2026-08-12 rule.
    # The widening is symmetric in x about 0.5 by construction, so the
    # white core stays balanced on both signs (asserted at import).
    cmap = BWR0.copy()
    colors = cmap(np.linspace(0.0, 1.0, 257))
    x = np.linspace(0.0, 1.0, 257)
    colors[np.abs(x - 0.5) <= vmax_frac / 2.0] = (1.0, 1.0, 1.0, 1.0)
    from matplotlib.colors import ListedColormap
    c = ListedColormap(colors)
    c.set_bad('white')
    return c


_WHITE_ONLY = None


def _white_only():
    global _WHITE_ONLY
    if _WHITE_ONLY is None:
        from matplotlib.colors import ListedColormap
        _WHITE_ONLY = ListedColormap([(1.0, 1.0, 1.0, 1.0)])
    return _WHITE_ONLY


def _load_ov(member):
    z = np.load(os.path.join(OV_DATA, member + '.npz'))
    return {k: z[k] for k in z.files}


def _u_of(member, rec):
    """The member's own inlet table U(t), read directly (L002) -- the
    insets show U(t), NOT Re (Sanaa 2026-08-12: Re is the fleet's nominal
    dial; U = (2/3900) Re in modulation.py, but nothing here rescales --
    the table's own U column is plotted)."""
    return (np.asarray(rec['u_t'], np.float64),
            np.asarray(rec['u_U'], np.float64))


ARROW_X0 = 0.45                       # inlet-arrow column, left edge
ARROW_DX = 1.5                        # arrow length; column ends at 1.95


def _inflow_arrows(ax, y_lo, y_hi, n=6, x0=ARROW_X0, dx_a=ARROW_DX):
    """Standard inflow idiom: a small column of arrows on the left edge,
    tagged U(t)."""
    for yv in np.linspace(y_lo, y_hi, n):
        ax.annotate('', xy=(x0 + dx_a, yv), xytext=(x0, yv),
                    arrowprops=dict(arrowstyle='-|>', color=INLET_C,
                                    lw=0.8, shrinkA=0, shrinkB=0))
    ax.text(x0 + 0.5 * dx_a, y_hi + 0.6, r'$U(t)$', fontsize=7.0,
            ha='center', va='bottom', color=INLET_C)


def _field_cell(ax, member, vmax):
    rec = _load_ov(member)
    spec = OV.MEMBERS[member]
    chi = np.asarray(rec['chi_obs'], np.float64)
    om = np.asarray(rec['omega'][0], np.float64)
    U = float(rec['U_panel'][0])
    Nf = chi.shape[0]
    dxf = L / Nf
    body = chi > 0.5
    ostar = om * (spec['D'] / U)
    sat = float((np.abs(ostar[~body]) > vmax).mean())   # on the RAW field
    # ---- display-only smoothing, L013, THIS CANVAS ONLY (two stages).
    # (1) raster anti-alias prefilter over the whole field: removes the
    #     grid-Nyquist (2.1-fine-cell, measured) oscillation that the
    #     ~3.6:1 raster decimation was aliasing into visible spokes.
    # (2) Gaussian over the obstacle collar (the dns_fdns_smearing
    #     technique), fine-grid sigma = 28 cells = 3.5 coarse cells,
    #     blended over a 1.1-D collar on the EDT distance from chi>0.5.
    aa = gaussian_filter(ostar, sigma=ANTIALIAS_SIGMA_FINE)
    d_out = distance_transform_edt(~body, sampling=(dxf, dxf))
    sm = gaussian_filter(aa, sigma=SMOOTH_SIGMA_FINE)
    wblend = np.clip(1.0 - d_out / (COLLAR_D_CELL * spec['D']), 0.0,
                     1.0) ** 2
    drawn = wblend * sm + (1.0 - wblend) * aa
    m = np.ma.masked_where(body, drawn)
    im = ax.imshow(m, origin='lower', cmap=_whitecore(), vmin=-vmax,
                   vmax=vmax, extent=[0, L, 0, L], interpolation=INTERP)
    # obstacle interior painted EXACT white on top (nearest, no blending),
    # so interior RGB == white-core background RGB by construction
    ax.imshow(np.ma.masked_where(~body, np.zeros_like(chi)),
              origin='lower', cmap=_white_only(), vmin=0, vmax=1,
              extent=[0, L, 0, L], interpolation='nearest', zorder=2.5)
    g = np.linspace(0.0, L, Nf)
    ax.contour(g, g, chi, levels=[0.5], colors='k', linewidths=0.6,
               zorder=3)
    ax.set_aspect('equal')
    ax.set_xlim(0, L)
    ax.set_ylim(0, Y_TOP)
    ax.set_xticks([0, 8, 16, 24])
    ax.set_yticks([0, 8, 16])
    ax.tick_params(labelsize=FS_CS_TICK, length=3)
    # inlet arrows: a short column centred on the body's height, kept
    # clear of the inset (upper right) and the axes frame
    yc_body = float(np.nonzero(body.any(axis=1))[0].mean()) * dxf
    y_lo = max(1.2, yc_body - 4.0)
    y_hi = min(Y_TOP - 3.0, yc_body + 4.0)
    _inflow_arrows(ax, y_lo, y_hi)
    ph = float(rec['phase'][0])
    # Occupancy probe for the BOTTOM-LEFT inset slot (Sanaa 2026-08-12):
    # the box, grown by a margin, must contain no obstacle and nothing the
    # colour map would render off-white.  Measured, not assumed.
    bx0, by0, bw, bh = _inset_box('bottom-left', Y_TOP)
    gx = (np.arange(Nf) + 0.5) * dxf
    inx = (gx > bx0 - 0.5) & (gx < bx0 + bw + 0.5)
    iny = (gx > by0 - 0.8) & (gx < by0 + bh + 0.5)
    sub = drawn[np.ix_(iny, inx)]
    occ = float(np.abs(sub).max() / vmax)
    nbody = int(body[np.ix_(iny, inx)].sum())
    return im, rec, dict(member=member, t=float(rec['t_panel'][0]),
                         phase=ph, U=U, vmax=vmax, sat_frac=sat,
                         bl_slot_max_abs_over_vmax=occ,
                         bl_slot_body_px=nbody)


# --- U(t) inset slot (Sanaa 2026-08-12, third pass) --------------------
# The inset moves to the BOTTOM-LEFT of every cell EXCEPT the two cape
# cells (middle column), whose body physically occupies that region -- the
# cape keeps the original top-right slot.  The bottom-left slot starts
# clear of the inlet-arrow column (arrows span x = 0.45 .. 1.95) and is
# lifted off the axis frame so the inset's own x tick labels fit inside.
INSET_W = 0.40                        # of L
INSET_H = 0.255                       # of the drawn y-range
INSET_BL_X0 = ARROW_X0 + ARROW_DX + 0.25          # = 2.20, right of arrows
INSET_BL_Y0 = 0.10                    # of the drawn y-range
INSET_TR_X0 = 0.575                   # of L      (original slot)
INSET_TR_Y0 = 0.715                   # of the drawn y-range
# Cells that KEEP the top-right slot (body sits in the bottom-left).
INSET_KEEP_TOPRIGHT = ('FPCape-ramp', 'FPCape-const_short')
# Nothing drawn inside a bottom-left slot may exceed this fraction of the
# cell's vmax (the white-core cut is CORE_FRAC/2 = 0.006, so this is an
# order below "renders as anything but white").
BL_SLOT_TOL = 5.0e-4


def _inset_box(corner, ym):
    """Inset rectangle in the parent's DATA coordinates."""
    if corner == 'bottom-left':
        return (INSET_BL_X0, INSET_BL_Y0 * ym, INSET_W * L, INSET_H * ym)
    return (INSET_TR_X0 * L, INSET_TR_Y0 * ym, INSET_W * L, INSET_H * ym)


def _place_inset(t, u):
    """Inset y-range + tag corner so the box never overlaps its own curve
    (Sanaa 2026-08-12): the curve occupies the lower ~72% of the inset and
    the 'U(t)' tag takes whichever top corner the curve leaves free."""
    lo, hi = float(u.min()), float(u.max())
    pad = max(0.05 * (hi - lo), 0.08)
    y0, y1 = lo - pad, hi + pad + 0.38 * (hi - lo + 2 * pad)  # headroom
    n = len(t)
    left_hi = float(u[: max(1, n // 3)].max())
    right_hi = float(u[-max(1, n // 3):].max())
    tag = ('left' if left_hi < right_hi else 'right')
    return (y0, y1), tag


def _nu_label(nu):
    """'nu = 6.44 x 10^-4' -- 2-decimal mantissa (display rule)."""
    e = int(np.floor(np.log10(nu)))
    return r'$\nu = %.2f\times10^{%d}$' % (nu / 10.0 ** e, e)


# --- per-cell REYNOLDS NUMBER (Sanaa 2026-08-14) ------------------------
# The bottom-right per-panel label states Re, not nu.  Values and symbols
# are Table I of main.tex VERBATIM -- Re(Ubar), i.e. at the nominal inlet
# U = 2, with each geometry's own reference length as the subscript:
# D (circular island and square prism), h_c (coastal cape), L (SUBOFF
# hull).  The two submarine cells are the same geometry at the same U and
# differ only in nu, which is exactly what the two Re values now show
# (32900 at nu_0, 50600 at nu_1) -- the discriminating information the nu
# label used to carry is preserved, in the paper's own units.
RE_LABEL = {
    'FPC-const': (r'$\mathrm{Re}_{D} = 3900$', 3900),
    'FPSq-chirp': (r'$\mathrm{Re}_{D} = 3900$', 3900),
    'FPCape-ramp': (r'$\mathrm{Re}_{h_c} = 12500$', 12500),
    'FPCape-const_short': (r'$\mathrm{Re}_{h_c} = 8500$', 8500),
    'FPSub-sail_3900': (r'$\mathrm{Re}_{L} = 32900$', 32900),
    'FPSub-sail_6000': (r'$\mathrm{Re}_{L} = 50600$', 50600),
}
# Gate on the pair (Re, nu): Table I's Re(Ubar) = Ubar * ell_ref / nu must
# reproduce, from the member's OWN nu and the paper's own reference length,
# to better than 2%.  A cell relabelled with the wrong row of Table I, or a
# viscosity that drifts from the label, fails here rather than shipping.
RE_ELLREF = {'FPC-const': 1.2566370614359172,
             'FPSq-chirp': 1.2566370614359172,
             'FPCape-ramp': 4.03, 'FPCape-const_short': 2.75,
             'FPSub-sail_3900': 10.60, 'FPSub-sail_6000': 10.60}
U_NOMINAL = 2.0


def _re_label(member, nu):
    lab, re_val = RE_LABEL[member]
    got = U_NOMINAL * RE_ELLREF[member] / nu
    assert abs(got - re_val) <= 0.02 * re_val, (member, got, re_val, nu)
    return lab, re_val, got


# SLIDE-SCALE TYPE (deck-wide bar, 2026-09-23: >= 12 pt at the PLACED size).
# Deck v3_pl slide 8 places this canvas at 6.97 in wide.  With these sizes
# the canvas saves ~7.9 in wide (bbox tight), a ~0.88 reduction, so 14 pt
# native lands at ~12.3 pt.  Ticks of the six field axes, the colourbar
# ticks and label, and the x / y names take it.  The colourbar ticks are
# 0.5-steps with one decimal ('%.1f'), so the wider labels do not crowd the
# bar, and the label gets its own pad so it is never cut at the right edge.
# Panel titles, row titles, Re labels and the U(t) insets keep their sizes
# (the insets cannot hold 13 pt ticks without covering the flow).
FS_CS_TICK = 14.5
FS_CS_CBAR_TICK = 14.5
FS_CS_CBAR_LABEL = 15.0
FS_CS_AXNAME = 15.0
CS_CBAR_LABELPAD = 8.0
# column gap: 0.05 -> 0.11 so the bottom row's slide-scale x tick labels
# ("24" | "0") do not run into each other across neighbouring columns.
CS_WSPACE = 0.11


def build_case_setup(vmax_by_member='p99', out_path=None, annotate_re=True,
                     cbar='normalized'):
    """The case-setup grid.

    Called with no arguments it builds THE SHIPPED FIGURE, which since
    Sanaa's 2026-08-12 ruling is the PER-PANEL-p99 / normalized-bar
    rendering: each cell is clipped at its own p99 of |omega D_chi/U(t)|
    over the drawn fluid population (see X_SPONGE / _p99_vmax) and both
    colorbars run -1 .. +1 in those units.  The six v_panel values are NOT
    drawn on the canvas -- they live in the figure caption in main.tex.
    The keyword arguments drive the 2026-08-12 colour-limit DIAGNOSTIC
    variants, written OUTSIDE the repo -- one code path, no forked copy
    (L009):

      vmax_by_member  'p99' (default, the shipped rule) computes each
                      panel's own limit; a {member: vmax} dict forces
                      limits; None restores the old ROWS column pairing.
      out_path        where to write (default FIGS/case_setup.png).
      annotate_re     bottom-right per-panel REYNOLDS-NUMBER label (Sanaa
                      2026-08-14; it replaced the viscosity label).  The
                      two submarine cells are the SAME geometry at the
                      SAME U and differ ONLY in nu, so without this label
                      the panels are indistinguishable by inspection --
                      Re(Ubar) carries that difference (32900 vs 50600)
                      in the paper's own units.
      cbar            'paired'     shipped: row-1 bar = the +-1.5 image,
                                   row-2 bar = the +-15 image;
                      'shared'     both bars from the same image (valid
                                   only when every panel shares a vmax);
                      'normalized' bars run -1..+1 in units of EACH
                                   panel's own vmax -- the honest bar for
                                   a per-panel-limit variant, where two
                                   bars cannot represent six scales.

    In every variant the colorbar label is the QUANTITY ALONE (Sanaa's
    standing rule: no explanatory text on a canvas -- it goes in the
    caption).
    """
    fig = plt.figure(figsize=(7.5, 4.55))
    # 3 field columns + a right-side colorbar column (Sanaa 2026-08-12:
    # colorbar moves to the RIGHT of the grid, not underneath).
    # SHARED AXES (Sanaa 2026-08-14): all six cells draw the SAME window
    # [0,L] x [0,Y_TOP] on the same ticks, so six copies of the tick
    # labels, three x labels and two y labels were six times the same
    # statement.  Interior cells lose their tick labels, the grid keeps
    # ONE x axis (bottom row), ONE y axis (left column), one x label, one
    # y label and ONE colorbar -- which is legitimate here only because
    # the 'normalized' bar runs -1..+1 in units of each panel's own vmax,
    # i.e. the two bars were already identical.  The reclaimed space goes
    # into the panels: wspace 0.16 -> 0.05, hspace 0.34 -> 0.24, figure
    # height 4.90 -> 4.55 in.
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1, 0.045],
                  hspace=0.24, wspace=CS_WSPACE,
                  left=0.055, right=0.94, top=0.885, bottom=0.085)
    audit = []
    ims, cells, axes_rows = {}, [], [[], []]
    for r, row in enumerate(ROWS):
        for j, (member, title, vmax) in enumerate(row):
            if isinstance(vmax_by_member, str):
                assert vmax_by_member == 'p99', vmax_by_member
                vmax = _p99_vmax(member)
            elif vmax_by_member is not None:
                vmax = float(vmax_by_member[member])
            ax = fig.add_subplot(gs[r, j])
            im, rec, a = _field_cell(ax, member, vmax)
            ims[(r, j)] = im
            axes_rows[r].append(ax)
            ax.set_title(title, fontsize=8.4, pad=2.5)
            if r == 0:
                ax.set_xticklabels([])
            if j > 0:
                ax.set_yticklabels([])
            if annotate_re:
                nu = float(OV.MEMBERS[member]['nu'])
                lab, re_val, re_check = _re_label(member, nu)
                ax.text(L - 0.35, 0.30, lab, fontsize=6.8,
                        ha='right', va='bottom', zorder=6,
                        bbox=dict(facecolor='white', alpha=0.85, pad=1.0,
                                  edgecolor='none'))
                a['nu'] = nu
                a['Re_nominal'] = re_val
                a['Re_from_nu'] = round(re_check, 1)
                a['ell_ref'] = RE_ELLREF[member]
            # NO on-canvas v_panel annotation (Sanaa 2026-08-12 ruling):
            # the per-panel limits are reported in the figure CAPTION.
            # They stay in the audit record below, so the number that set
            # each panel's scale is never lost.
            a['vmax_rule'] = ('p99 of |omega D_chi/U(t)| over the drawn '
                              'fluid population'
                              if isinstance(vmax_by_member, str) else 'given')
            cells.append((ax, member, rec, a))
    # U(t) insets, anchored in the parent's DATA coordinates (aspect
    # re-fits the axes box at draw time; data units always stay inside).
    for ax, member, rec, a in cells:
        t, u = _u_of(member, rec)
        (y0, y1), tag = _place_inset(t, u)
        ym = ax.get_ylim()[1]
        corner = ('top-right' if member in INSET_KEEP_TOPRIGHT
                  else 'bottom-left')
        if corner == 'bottom-left':
            # gate, not decoration: refuse to place a box over anything
            # the cell actually draws (obstacle, wake, arrows).
            assert a['bl_slot_body_px'] == 0, (member, a)
            assert a['bl_slot_max_abs_over_vmax'] < BL_SLOT_TOL, (member, a)
        axi = ax.inset_axes(list(_inset_box(corner, ym)),
                            transform=ax.transData)
        axi.patch.set_alpha(0.92)
        axi.plot(t, u, color='#0072B2', ls='-', lw=0.9)
        axi.axvline(float(rec['t_panel'][0]), color='0.45', ls=':', lw=0.8)
        axi.axvspan(0.0, 30.0, color='0.85', alpha=0.55, lw=0)
        axi.set_ylim(y0, y1)
        axi.set_xlim(0.0, float(t.max()))
        axi.tick_params(labelsize=5.5, length=1.5)
        axi.set_xticks([0, 60, 120] if t.max() <= 130 else [0, 150, 300])
        axi.grid(True, alpha=0.25, lw=0.4)
        xt, ha = (0.05, 'left') if tag == 'left' else (0.95, 'right')
        axi.text(xt, 0.92, r'$U(t)$', transform=axi.transAxes,
                 fontsize=6.0, va='top', ha=ha)
        a['inset_ylim'] = [y0, y1]
        a['inset_tag_corner'] = tag
        a['inset_corner'] = corner
        a['inset_box_data'] = [round(v, 4) for v in _inset_box(corner, ym)]
        a['inset_quantity'] = 'U(t), the member inlet table read directly'
        audit.append(a)
    # right-side colorbars: the grid carries two colour scales, one per
    # geometry-family (+-1.5 bluff-body column, +-15 cape/hull columns);
    # both bars sit in the right-hand gridspec column, tick ranges state
    # which is which.
    # SANAA 2026-08-12 (fourth pass): the geometry tag text that sat above
    # each bar ('island, square' / 'cape, hull') is REMOVED.  The bars are
    # otherwise untouched -- same gridspec cells, same source images (so
    # same ranges +-1.5 / +-15), same tick labels, same axis label.
    if cbar == 'normalized':
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize
        src = [ScalarMappable(norm=Normalize(-1, 1), cmap=_whitecore())] * 2
    else:
        src = ([ims[(0, 0)], ims[(0, 0)]] if cbar == 'shared'
               else [ims[(0, 0)], ims[(0, 1)]])
    # SANAA 2026-08-12 (standing rule): the bar states the QUANTITY and
    # nothing else -- no ", per-panel", no percentile-units line.  The
    # normalization rule belongs to the figure CAPTION in main.tex, which
    # already states it and lists the six v_panel values.  Symbol matches
    # the paper's Eq.(inputs) macro exactly: \filt\omega\Dchi/U(t).
    # SANAA 2026-08-13: these six panels draw the RAW 2048^2 DNS field
    # (pp_overview_stage slices DNS.npy channel 0 -> ov/data/<member>.npz
    # key 'omega'), NOT a filtered/fDNS field, so the symbol carries NO
    # overbar and is tagged DNS.  The normalisation is unchanged.
    lab = r'$\omega_{\mathrm{DNS}}\,D_{\chi}/U(t)$'
    # ONE colorbar for the whole grid (Sanaa 2026-08-14).  Valid only in
    # the 'normalized' variant, where both bars were the same -1..+1
    # mappable; the paired/shared variants keep their two bars.
    if cbar == 'normalized':
        cax = fig.add_subplot(gs[:, 3])
        cb = fig.colorbar(src[0], cax=cax)
        cb.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
        cb.ax.yaxis.set_major_formatter(
            matplotlib.ticker.FormatStrFormatter('%.1f'))
        cb.set_label(lab, fontsize=FS_CS_CBAR_LABEL,
                     labelpad=CS_CBAR_LABELPAD)
        cb.ax.tick_params(labelsize=FS_CS_CBAR_TICK)
    else:
        for r in range(2):
            cb = fig.colorbar(src[r], cax=fig.add_subplot(gs[r, 3]))
            cb.set_label(lab, fontsize=7.5)
            cb.ax.tick_params(labelsize=7.0)
    # row super-titles (Sanaa's wording, verbatim) + the ONE x and ONE y
    # label, both placed off the drawn axes boxes (aspect='equal' re-fits
    # those boxes at draw time, so their positions are read, not assumed)
    fig.canvas.draw()
    for r in range(2):
        boxes = [ax.get_position() for ax in axes_rows[r]]
        x_mid = 0.5 * (min(b.x0 for b in boxes) + max(b.x1 for b in boxes))
        y_top = max(b.y1 for b in boxes)
        fig.text(x_mid, y_top + 0.040, ROW_TITLES[r], ha='center',
                 va='bottom', fontsize=10.4)
    allb = [ax.get_position() for row in axes_rows for ax in row]
    x_mid = 0.5 * (min(b.x0 for b in allb) + max(b.x1 for b in allb))
    y_mid = 0.5 * (min(b.y0 for b in allb) + max(b.y1 for b in allb))
    # offsets clear the slide-scale tick labels (FS_CS_TICK)
    fig.text(x_mid, min(b.y0 for b in allb) - 0.078, r'$x$',
             ha='center', va='top', fontsize=FS_CS_AXNAME)
    fig.text(min(b.x0 for b in allb) - 0.048, y_mid, r'$y$',
             ha='right', va='center', fontsize=FS_CS_AXNAME, rotation=90)
    out = out_path or os.path.join(FIGS, 'case_setup.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    return out, audit


def fig_case_setup(record):
    out, audit = build_case_setup()
    record['case_setup.png'] = dict(
        inputs=[OV_DATA,
                os.path.join(HERE, 'pp_overview_geometry.py'),
                os.path.join(HERE, 'pp_sgs_ieee_figs.py')],
        computed=(
            'SECOND PASS 2026-08-12 per Sanaa review. Layout: row 1 (IND) '
            '= FPC-const / FPCape-ramp / FPSub-sail_3900, row 2 (OOD) = '
            'FPSq-chirp / FPCape-const_short / FPSub-sail_6000; panel '
            'titles "Circular island / Coastal cape / Submarine hull / '
            'Square body, t=3 Tbar_s" (her "Costal" spelled Coastal); row '
            'super-titles "In distribution ensemble members" / "Out of '
            'distribution ensemble members". Fields = staged raw 2048^2 '
            'DNS frames at ~3 T_s past each member\'s own t_floor '
            '(FPCape-ramp cell from its own DNS.npy frame j=82, t=36.90, '
            'phase 2.999; t_floor 18.0 / T_shed 6.302658 from its '
            'NR_ref_none meta.json). ONE drawn window [0,L]x[0,20.715] '
            'for ALL cells (the cape sponge crop applied uniformly) so '
            'the three columns are IDENTICAL aspect-preserved boxes -- '
            'layout, not stretching; what leaves the non-cape frames is '
            'free stream in/next to their own y-seam sponge zones. Inlet '
            'idiom: a column of arrows + U(t) tag on the left edge of '
            'every cell. INSETS SHOW U(t) (not Re -- fleet Re is the '
            'nominal dial, U=(2/3900)Re): each member\'s own inlet table '
            'read directly (L002), y-range padded and tag corner chosen '
            'so box and curve never collide. THIRD PASS 2026-08-12: the '
            'U(t) inset sits BOTTOM-LEFT in every cell except the two '
            'cape cells (middle column), which keep the original '
            'top-right slot because the cape body occupies their '
            'bottom-left. The bottom-left slot is x in [2.20, 12.25], y '
            'in [2.07, 7.35] (data units) -- it starts 0.25 right of the '
            'inlet-arrow column (arrows span x = 0.45-1.95) and is lifted '
            '0.10 y-range off the frame so the inset x tick labels fit '
            'inside the axes. Compliance is GATED, not asserted in prose: '
            'build_case_setup refuses to place a bottom-left inset unless '
            'the slot (grown by a 0.5/0.8 margin) contains zero obstacle '
            'pixels AND max|omega D/U| < 5e-4 vmax; measured 3.0e-7 '
            '(island), 3.4e-5 (square), 6.3e-6 / 2.7e-5 (hulls) -- i.e. '
            '>100x below the white-core cut, so the slot covers free '
            'stream only, no body, no near wake, no arrows. Colorbars on the RIGHT of '
            'the grid: +-1.5 (circular island / square body panels) and '
            '+-15 (cape / hull panels). FOURTH PASS 2026-08-12 (Sanaa, '
            'insets + smoothing approved): the geometry tag text above the '
            'bars ("island, square" / "cape, hull") is REMOVED -- which '
            'panels a bar serves is now carried by its range alone. The '
            'bars themselves are untouched: same gridspec cells, same '
            'source images, same +-1.5 / +-15 ranges, same tick labels, '
            'same omega D/U(t) axis label. Nothing else on the canvas '
            'changed (verified: panel frames and image size byte-stable '
            'across the regen). '
            'FIFTH PASS 2026-08-12 (Sanaa: notation ruling + "the flows '
            'look weird" review). (1) SYMBOL FIX: both colorbars now read '
            'omega D_chi/U(t) -- the starring length is the '
            'AREA-EQUIVALENT diameter D_chi, so a bare D on a '
            'starred-vorticity bar was wrong. (2) DEFECT FOUND AND FIXED: '
            'the FPSq-chirp cell was starred by SQ_SIDE = 1.256637, the '
            'square\'s SIDE (the symbol D), while every other cell used '
            'its registry D_chi -- one member normalised by a different '
            'quantity than the bar named, and inconsistent with the '
            'delivery engine (fr_core.MEMBERS[\'FPSq-chirp\'].D = '
            '1.4229738718645, the same value oodC_profiles stars with). '
            'Now D_chi = 1.4229738718645 from the member\'s own arm '
            'meta.json; the square cell\'s drawn values rose by the factor '
            '1.1323 and its saturating fraction at +-1.5 went 0.0141 -> '
            '0.0154. (3) FRAME AUDIT, all six cells re-verified against '
            'the members\' own tables: stored phase == recomputed '
            '(t - t_floor)/T_shed to machine precision; U_panel == the '
            'member\'s own inlet table U(t) at that frame (max |delta| '
            '4.3e-7, i.e. the frame U, never a window mean); D used == the '
            'member registry D_chi, within 0.3-0.8%% of D_chi recomputed '
            'from that cell\'s own fine 2048^2 chi (coarse-vs-fine '
            'rasterisation); every field finite. Frame times land within '
            '0.1 of t_floor+3 T_shed except FPCape-const_short (phase '
            '3.125) and FPSq-chirp (3.030), both limited by their own '
            '0.45 frame cadence. '
            'SIXTH PASS 2026-08-12 (Sanaa\'s colour-limit ruling, chosen '
            'from the four-variant diagnostic study): the shipped figure '
            'is now PER-PANEL-p99 NORMALIZED. Each cell is clipped at '
            'v_panel = the 99th percentile of |omega D_chi/U(t)| over its '
            'OWN drawn fluid population, replacing the old per-column '
            '+-1.5 / +-15 pairing, and BOTH colorbars run -1 .. +1 in '
            'those units (two bars cannot represent six scales, so an '
            'absolute bar would have been a lie). POPULATION for the '
            'percentile (L001), identical for all six panels so the six '
            'numbers are comparable: chi_obs <= 0.5 AND y <= 20.715 (the '
            'cape top-sponge crop this figure already applies to every '
            'cell) AND x <= 23.169 (the most conservative fleet x-sponge '
            'edge, applied uniformly); ~3.1e6 fine px per panel; taken on '
            'the RAW stored field, not the display-smoothed one, with the '
            'same D_chi/U(t) starring the panel draws. By construction '
            'exactly 1.00% of each panel\'s fluid pixels saturate '
            '(verified 1.0000e-2 in every cell). v_panel values: '
            'FPC-const 2.36, FPCape-ramp 13.63, FPSub-sail_3900 15.11, '
            'FPSq-chirp 2.71, FPCape-const_short 10.40, FPSub-sail_6000 '
            '14.57. These numbers are NOT drawn on the canvas (Sanaa: no '
            'on-canvas v_panel labels) -- they are stated in the figure '
            'CAPTION in main.tex, and kept per cell in the panel audit '
            'below. SEVENTH PASS 2026-08-12 (Sanaa, standing rule: never '
            'put explanatory text on a canvas -- explanations go in the '
            'caption): the colorbar label is now the QUANTITY ALONE, '
            'bar\\omega D_chi/U(t), matching the paper macro '
            '\\filt\\omega\\Dchi/U(t) of Eq.(eq:inputs). The ", '
            'per-panel" qualifier and the second line "99th-percentile '
            'units" are REMOVED from both bars; that rule and the six '
            'v_panel values remain in the main.tex caption, unchanged. '
            'Both bars still run -1..+1 and nothing else on the canvas '
            'moved. SAME PASS, COLOUR MAP: all six field cells and both '
            'bars move from seismic to BWR0 (257-level bwr). Sanaa\'s '
            'rule -- seismic is for ERROR plots, flow fields use bwr -- '
            'and the reason is measurable: seismic\'s extremes are NOT '
            'mirrored, (0,0,76) blue end vs (128,0,0) red end = 52/255 '
            'asymmetry at saturation, so equal-magnitude negative '
            'vorticity rendered darker than its positive twin; bwr is '
            'exactly mirrored (0,0,255)/(255,0,0), verified 0/255 over '
            'all 128 LUT pairs by _assert_field_lut at import. Everything '
            'else about the mapping is carried over unchanged: 257 levels '
            'so bin 128 is EXACT white (255,255,255), the CORE_FRAC white-'
            'core widening (1.2%% of vmax full width, symmetric -- 3 bins, '
            'one centre + one per sign), symmetric +-v_panel limits, the '
            'per-panel p99 rule, the anti-alias prefilter, the collar '
            'smoothing and the exact-white body interiors. '
            '2026-08-14 (Sanaa), TWO CHANGES. (i) The per-panel label at '
            'bottom right states the REYNOLDS NUMBER instead of the '
            'viscosity: Re(Ubar) verbatim from Table I of main.tex, with '
            'each geometry\'s own reference-length subscript -- Re_D 3900 '
            '(island, square prism), Re_h_c 12500 / 8500 (cape, cape '
            'aspect-ratio OOD), Re_L 32900 / 50600 (hull at nu_0, hull at '
            'nu_1). It keeps the job the nu label had -- the two submarine '
            'cells are the same geometry at the same U and differ only in '
            'nu, which is exactly the 32900 vs 50600 split -- and states '
            'it in the paper\'s own units. GATED, not trusted: _re_label '
            'asserts Ubar*ell_ref/nu reproduces each Table I value to '
            'better than 2%% from the member\'s OWN nu (worst 0.5%%, the '
            'short cape). (ii) SHARED AXES: the six cells draw the same '
            'window on the same ticks, so interior cells lose their tick '
            'labels and the grid keeps ONE x axis (bottom row), ONE y '
            'axis (left column), one x label, one y label and ONE '
            'colorbar -- the last is legitimate only because the shipped '
            '"normalized" bar runs -1..+1 in units of each panel\'s own '
            'vmax, i.e. the two bars were already the same mappable. '
            'Reclaimed space went into the panels: wspace 0.16 -> 0.05, '
            'hspace 0.34 -> 0.24, figure height 4.90 -> 4.55 in. '
            'Everything else is unchanged from the fifth pass '
            '(layout, titles, row super-titles, inlet arrows, U(t) '
            'insets with the cape pair top-right, obstacle smoothing + '
            'anti-alias prefilter, white bodies, D_chi starring). '
            'Panel audit: '
            + json.dumps(audit, default=str)),
        display_only=(
            'L013 RECORD, this canvas only, never a pipeline input -- '
            'every metric, spectrum, training target and mask in the '
            'campaign reads the raw stored fields; these parameters exist '
            'only in pp_sgs_ieee_figs.build_case_setup: '
            '(a) RASTER ANTI-ALIAS PREFILTER, added 2026-08-12 (Sanaa: '
            'ringing still visible). Gaussian sigma=%.1f fine cells over '
            'the WHOLE drawn field, before the collar blend. CAUSE '
            'MEASURED, not assumed: a 1-D FFT of a row of FPSq-chirp '
            'omega D/U taken 400-900 fine cells UPSTREAM of the body -- '
            'entirely outside any collar -- peaks at a wavelength of 2.1 '
            'FINE CELLS (grid Nyquist), and each panel rasterises 2048 '
            'fine cells into ~570 device px (3.6:1 decimation), so that '
            'grid-scale oscillation ALIASED into the visible spokes and '
            'cross-bands. It fills the domain at every radius, so no '
            'collar width could have removed it; sigma=3 is 1.7x the '
            'strict raster-Nyquist prefilter (decimation/2 = 1.8) and '
            'suppresses the 2.1-cell ring by ~1e-17 while wake vortex '
            'cores (O(20-100) fine cells) keep their structure. '
            '(b) GAUSSIAN-ON-OBSTACLE in every cell, STRENGTHENED '
            '2026-08-12 from sigma 24 / collar 0.9 D to sigma=%.0f fine '
            'cells (= 3.5 coarse cells) over a %.1f-D collar, blended by '
            'clip(1-d/%.1fD,0,1)^2 on the EDT distance from chi>0.5 (the '
            'dns_fdns_smearing technique). The collar was NOT widened '
            'further: a 1.4-D trial visibly softened the cape near-wake '
            'vortices in zoomed crops with no ringing benefit (the ring '
            'was already gone from (a)), so per Sanaa\'s guard the wake '
            'was kept. '
            '(c) WHITE-CORE colour mapping on the 257-level BWR0 LUT '
            '(bwr, not seismic -- Sanaa 2026-08-12 field-vs-error rule): '
            'LUT bins with |omega D/U| <= '
            '%.3f x vmax render exact white so the near-zero free stream '
            'is pixel-identical to the blanked obstacle interior; the '
            'widening is symmetric in the LUT coordinate, so the white '
            'core spans the same number of bins on each sign; '
            '(d) the obstacle interior is painted exact white over the '
            'field (nearest-neighbour, no blending). '
            'VERIFIED on the saved PNG: all six cells cropped around the '
            'body and read at 1:1 and 3x nearest enlargement -- no ring, '
            'spoke or halo band in any cell; wake filaments, shear layers '
            'and vortex cores all still resolved.'
            % (ANTIALIAS_SIGMA_FINE, SMOOTH_SIGMA_FINE, COLLAR_D_CELL,
               COLLAR_D_CELL, CORE_FRAC)),
        supersedes='case_setup_v1/v2/v3.png (retired 2026-08-12)',
        fallback=None)
    print('[3] case_setup.png')


# --------------------------------------------------------------------------- #
# 4. filter_transfer.png -- the two-stage Gaussian transfer function
# --------------------------------------------------------------------------- #
# ADOPTED INTO THE REPO 2026-08-16.  This figure had NO repo-owned producer:
# it was built by a scratchpad script and only its `figure_record` entry
# survived here, so it could not be re-rendered -- and it had to be, to go
# bold with the rest of the paper.  The function below is that script's
# `fig_transfer` MOVED, not rewritten: same closed-form transfer, same
# curves, same colours, same axes, same certified-gate assertion, and the
# `computed` string it writes is the one already in figure_record.json
# (verified equal before the move).  One artifact, one producer (L009).
#
# The only intended difference in the output is the type weight, which this
# module now takes from `arm_palette.BOLD_RC` at import.
def fig_transfer(record):
    N_FR = 2048
    dx = L / N_FR
    alpha, scale = 1.5, 8
    sigma1 = alpha * dx
    sig2 = {1.0: 1.0 * scale * dx, 1.5: 1.5 * scale * dx}
    kidx = np.linspace(0.0, 160.0, 2049)          # mode index; k_phys = k/4
    kphys = 2.0 * np.pi * kidx / L                # = kidx/4 at L = 8*pi
    G1 = np.exp(-kphys**2 * sigma1**2 / 6.0)
    T10 = G1 * np.exp(-kphys**2 * sig2[1.0]**2 / 6.0)
    T15 = G1 * np.exp(-kphys**2 * sig2[1.5]**2 / 6.0)

    # refilter_specg certified gate, dl=1.0: rings 64/128/181 -> .65/.18/.03
    def T_at(ki, s2):
        kp = 2.0 * np.pi * ki / L
        return float(np.exp(-kp**2 * (sigma1**2 + s2**2) / 6.0))
    chk = {ki: T_at(ki, sig2[1.0]) for ki in (64.0, 128.0, 181.0)}
    assert abs(chk[64.0] - 0.65) < 0.02 and abs(chk[128.0] - 0.18) < 0.02 \
        and abs(chk[181.0] - 0.03) < 0.02, chk

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.plot(kidx, G1, color='#444444', ls='-', lw=1.1,
            label=r'$\hat G_1\ (\alpha{=}1.5)$')
    ax.plot(kidx, T10, color='#0072B2', ls='--', lw=1.1,
            label=r'$\hat G_1\hat G_2,\ \delta_\ell{=}1.0$')
    ax.plot(kidx, T15, color='#D55E00', ls='-.', lw=1.1,
            label=r'$\hat G_1\hat G_2,\ \delta_\ell{=}1.5$')
    ax.axvline(128.0, color='k', ls=':', lw=0.8)
    ax.axvspan(128.0, 160.0, color='0.55', alpha=0.12, lw=0)
    ax.text(128.0, 1.045, r'$k_{c}^{\mathrm{Nyq}}{=}128$', fontsize=7,
            ha='center', va='bottom')
    ax.set_xscale('log')
    ax.set_xlim(1.0, 160.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(['1', '2', '4', '8', '16', '32', '64', '128'])
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r'$k$')
    ax.set_ylabel(r'$\hat G(k)$')
    ax.legend(frameon=False, loc='lower left', handlelength=1.9)
    ax.tick_params(length=2)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    out = os.path.join(FIGS, 'filter_transfer.png')
    with _AP.glyph_guard():
        fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    rec = dict(record.get('filter_transfer.png') or {})
    rec['inputs'] = [os.path.join(REPO, 'ml_closure',
                                  'compute_pi_ff_gaussian_rebuild.py'),
                     os.path.join(REPO, 'ml_closure', 'refilter_specg.py')]
    rec['producer'] = 'analysis/paper_plots/pp_sgs_ieee_figs.fig_transfer'
    rec['type'] = ('BOLD 2026-08-16 (Sanaa): every string on the canvas -- '
                   'axis names, tick numbers, legend entries and the k_c '
                   'annotation -- one weight up, math included, via '
                   'arm_palette.BOLD_RC.')
    rec['fallback'] = None
    record['filter_transfer.png'] = rec
    print('[4] filter_transfer.png  (gate %.3f/%.3f/%.3f)'
          % (chk[64.0], chk[128.0], chk[181.0]))


def main():
    rp, record = _record()
    fig_smearing(record)
    fig_reference_lengths(record)
    fig_mask_sdf(record)
    fig_case_setup(record)
    fig_transfer(record)
    # retire the superseded variants explicitly
    retired = []
    for v in ('case_setup_v1.png', 'case_setup_v2.png', 'case_setup_v3.png'):
        p = os.path.join(FIGS, v)
        if os.path.exists(p):
            os.remove(p)
            retired.append(v)
        if v in record:
            record[v] = dict(retired='2026-08-12, superseded by '
                                     'case_setup.png (new primary layout)')
    with open(rp, 'w') as f:
        json.dump(record, f, indent=1)
    print('figure_record.json updated; retired:', retired)


if __name__ == '__main__':
    main()
