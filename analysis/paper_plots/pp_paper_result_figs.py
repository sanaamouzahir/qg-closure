"""pp_paper_result_figs.py -- the result figures placed in paper/sgs_ieee.

Sanaa, 2026-08-12: the manuscript needs its results figures IN it, not
only in the delivery trees.  This module assembles them, and it assembles
them BY REUSE: every panel here is a figure the delivery pipeline already
produced and Sanaa has already reviewed.  Nothing is re-derived from
fields, no metric is recomputed, and no number is redrawn (L004/L009) --
if a panel is wrong here it is wrong in the delivery too, which is the
property we want.

WHAT IS ASSEMBLED, AND WHY EACH ONE

1. `apriori_corr_trio.png` -- three a-priori Pi-hat vs Pi scatters side by
   side, one per case, the case named UNDER its panel (Sanaa: the case name
   goes under the panel, not in a legend box).  Sources are the A5 renders
   in `abcd_stage/render_ap/<member>/`.

   THE THREE CASES, and the reason for them.  The figure has to make the
   GENERALIZATION point, so it is one in-distribution member against the two
   members that shift the axis the geometry channel is supposed to carry:

     FPC-const           IN-DISTRIBUTION.  The circular island the closure
                         was trained on -- the ceiling the OOD panels are
                         read against.
     FPSq-chirp          GEOMETRY OOD, hardest kind: a SHARP-CORNERED body,
                         a corner type absent from every training member,
                         and simultaneously a modulation OOD (the swept
                         inlet).  Two shifts at once.
     FPCape-const_short  GEOMETRY OOD, smooth kind: a shortened and
                         thickened cape -- an unseen SHAPE of a seen family,
                         which separates "new shape" from "new corner type".

   The Reynolds-OOD submarine (FPSub-sail_6000) is deliberately NOT here: it
   is the same body as a training member with the viscosity changed, so it
   argues the Reynolds axis rather than the geometry axis, and it carries
   the a-posteriori correlation figure instead.

   WHAT IS CROPPED, exactly, and nothing else: the shared English title
   band 'A priori model evaluation' at the top of each source panel, which
   would otherwise repeat three times across one figure.  The crop height
   is MEASURED per panel (the first image row that contains axis ink), not
   guessed, and the fraction removed is recorded.  No axis, no data, no
   annotation and no number is touched.

2. The a-posteriori figures are SEPARATE, one file each, and they are pure
   copies of the delivered favourites.  They are not composited: the three
   are a 3x3 profile grid, a two-panel time trace and a single time series,
   so one shared row would take the 3x3 grid below legibility in an IEEE
   column.  Separate figures also let each sit next to the claim it
   supports.
"""
import io
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                # noqa: E402
import matplotlib.image as mpimg                               # noqa: E402
import numpy as np                                             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ALL TEXT BOLD (Sanaa, 2026-08-16), from the one shared definition (L009).
#
# WHAT THIS CAN AND CANNOT REACH, and the difference matters on this module
# more than anywhere else in the set.  `aposteriori_vorticity` DRAWS its
# canvas, so every string on it -- panel titles, tick numbers, the two axis
# names, the colourbar label -- goes bold.  The a-priori trio and its three
# single-panel siblings do NOT: their panel interiors are CROPPED RASTERS of
# `abcd_stage/render_ap/<member>/A5_*.png`, and those cannot be re-rendered
# (the a-priori bundles are gone from disk for all three trio members -- see
# the RHO_2DP block).  So the scatter panels keep the weight they were drawn
# with, and what this module draws ITSELF -- the repainted rho boxes and the
# case sub-labels under each panel -- is bold.  That mix is deliberate and
# is recorded per figure, not silently shipped.
import arm_palette as _AP                                       # noqa: E402
_AP.apply_bold()

FIGS = os.path.abspath(os.path.join(HERE, '..', '..', 'paper', 'sgs_ieee',
                                    'figs'))
AP = os.path.join(HERE, 'abcd_stage', 'render_ap')
IND = r'C:\Users\mouza\Downloads\Final_rollout_constant_results'
OOD = r'C:\Users\mouza\Downloads\Final_rollout_constant_results_OOD_cases'
CDCL = os.path.join(OOD, 'CdCl_traces')

# (member, the sub-label drawn UNDER its panel)
APRIORI_TRIO = [
    ('FPC-const',          'Circular island, constant forcing (IND)'),
    ('FPSq-chirp',         'Square body, chirp forcing (OOD)'),
    ('FPCape-const_short', 'Altered aspect ratio cape (OOD)'),
]


# RHO IS RESTATED AT TWO DECIMALS (Sanaa's binding rule; arm_palette.num).
#
# The A5 sources in render_ap/ were rendered 2026-08-12 17:59-18:20, and
# `pp_apriori.py` only started formatting rho through `S.num` at 22:09 the
# same day (725b3f3), so those PNGs still carry a 3-decimal string.  They
# CANNOT be re-rendered: the a-priori bundles they were built from are no
# longer on disk for any of the three trio members (the one surviving
# bundle is FPSub-sail_3900, and rendering A5 from it does print 'rho =
# 0.98' -- i.e. the engine is already correct and only the raster is
# stale).  So the box is repainted here, on the assembled canvas, at the
# canvas' own resolution.
#
# NOTHING IS RE-DERIVED.  The value written is the recorded one, rounded:
#   FPC-const           0.979    -> 0.98   (any 0.979x rounds to 0.98)
#   FPSq-chirp          0.9153343303614563 -> 0.92
#                       (analysis/final_rollout/rec_FPSq-chirp.json,
#                        "rho_all"; the only member whose full-precision
#                        a-priori rho survives)
#   FPCape-const_short  0.9342   -> 0.93   (docs/FINAL_ROLLOUT_PROVENANCE.md)
# The first and third are known only to the precision printed on the source
# panel, which is more than enough: rounding to 2 dp is unambiguous at that
# precision, so no hidden digit can change the string.
RHO_2DP = {'FPC-const': '0.98',
           'FPSq-chirp': '0.92',
           'FPCape-const_short': '0.93',
           # PER-CASE EXTENSION (2026-09-20, IEEE-slides tree): two more
           # members whose A5 sources are stale 3-decimal rasters that
           # cannot be re-rendered (their a-priori bundles are gone from
           # local disk; only the two submarine bundles survive in
           # abcd_stage/pull, and THOSE members are re-rendered fresh
           # instead of listed here -- a fresh A5 already prints 2 dp).
           #   FPCape-const  0.956 printed on its own render_ap A5
           #                 (2026-08-12 18:03; no fuller-precision record
           #                 survives) -> 0.96, rounding unambiguous.
           #   FPC-telS-A    rho_all 0.9733 recorded in
           #                 docs/FINAL_ROLLOUT_PROVENANCE.md (bundle
           #                 apriori_FPC-telS-A.npz, ORCD job 19986510);
           #                 its Aug-9-vintage A5 prints 0.973 as a
           #                 SUBTITLE -- coherent (L003).
           'FPCape-const': '0.96',
           'FPC-telS-A': '0.97'}

# The sub-label drawn UNDER a single-member panel (--single CLI below).
# The first three restate APRIORI_TRIO verbatim; the rest follow the same
# wording pattern.  FPC-telS-A is labelled by what its a-priori frames ARE
# (held out IN TIME from a training member -- provenance doc, I-block on
# apriori_FPC-telS-A.npz), not with the rollout suite's OOD-modulation tag.
SINGLE_SUBLABELS = {
    'FPC-const':          'Circular island, constant forcing (IND)',
    'FPSq-chirp':         'Square body, chirp forcing (OOD)',
    'FPCape-const_short': 'Altered aspect ratio cape (OOD)',
    # These two are worded shorter than the trio pattern because the
    # single-panel canvas clips a label wider than the figure (measured:
    # edge-ink test on the first render; 40 chars is the practical cap).
    'FPC-telS-A':         'Telegraph island (held-out in time)',
    'FPCape-const':       'Cape, constant forcing (IND)',
    'FPSub-sail_3900':    'Submarine, Re = 3900 (IND)',
    'FPSub-sail_6000':    'Submarine, Re = 6000 (OOD)',
}

# Canonical rho-box geometry, MEASURED on the two boxed A5 panels
# (FPCape-const and FPC-const rasters, probe of 2026-09-20): after the
# title cut + ink trim, box height 0.0717/0.0729 of the panel height,
# box centre-y 0.0586/0.0588 of the panel height, box centre-x at
# 0.133/0.138 of the panel width right of the LEFT SPINE.  Used ONLY to
# synthesize the box for a panel whose source predates the boxed layout
# (FPC-telS-A: rho was a subtitle, which the title cut removes).
RHO_BOX_H_FRAC = 0.072
RHO_BOX_CY_FRAC = 0.0587
RHO_BOX_CX_FRAC = 0.135


def _rho_box(im):
    """(top, bottom, left, right) of the rho box inside a trimmed panel.

    MEASURED per panel, never a fixed offset.  The box is the only artist
    on A5 drawn with a 0.6-grey edge, so it is found as the pair of long
    horizontal grey runs in the panel's top-left quadrant -- the same
    edge-detection idea `_title_band` uses for the spine.  Returns None if
    the pattern is not there, and the caller then leaves the panel alone
    rather than painting over whatever is in that corner.
    """
    h, w = im.shape[:2]
    q = im[:int(0.35 * h), :int(0.5 * w), :3]
    m = np.abs(q - 0.6).max(axis=2) < 0.25
    rc = m.sum(axis=1)
    if not rc.max():
        return None
    rows = np.flatnonzero(rc > 0.5 * rc.max())
    top, bot = int(rows[0]), int(rows[-1])
    cols = np.flatnonzero(m[top:top + 3].any(axis=0))
    if not cols.size:
        return None
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > 3) + 1)
    r = max(runs, key=len)
    if len(r) < 0.2 * q.shape[1] or bot - top < 10:
        return None
    return top, bot, int(r[0]), int(r[-1])


def _title_band(img):
    """Rows of the shared title band at the top of an A5 panel.

    MEASURED, not assumed.  The axes' TOP SPINE is the first image row
    carrying a CONTIGUOUS dark run across more than half the width.  The
    contiguity is what makes the test safe: a row of title text can easily
    put dark pixels in more than half the COLUMNS (it did -- a fraction
    test alone cut the title in half), but it cannot produce an unbroken
    dark run of that length, because it is glyphs with gaps between them.
    Everything above the spine is title; everything at and below it is the
    axes and its contents, so this can only ever remove title.
    """
    g = img[..., :3].mean(axis=2) if img.ndim == 3 else img
    dark = g < 0.6
    need = 0.5 * dark.shape[1]
    for i, row in enumerate(dark):
        run = best = 0
        for v in row:
            run = run + 1 if v else 0
            if run > best:
                best = run
        if best > need:
            return i
    return 0                              # no spine found: crop nothing


def _ink_box(img, pad=2):
    """Bounding box of the NON-WHITE pixels of a source panel.

    SANAA 2026-08-14: "make it bigger".  The figure is placed at a fixed
    LaTeX width, so the only thing this module can enlarge is the fraction
    of that width the drawn panel occupies -- and each source panel ships
    with a wide white margin on all four sides (the matplotlib figure box
    around its axes plus labels).  Trimming it to the ink is a pure gain:
    nothing is removed, everything is drawn larger at the same output
    width.  `pad` keeps a couple of pixels of white so no glyph touches
    the crop edge.  Returns (r0, r1, c0, c1).
    """
    g = img[..., :3].mean(axis=2) if img.ndim == 3 else img
    ink = g < 0.995
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    if not rows.size or not cols.size:
        return 0, img.shape[0], 0, img.shape[1]
    return (max(int(rows[0]) - pad, 0), min(int(rows[-1]) + 1 + pad,
                                            img.shape[0]),
            max(int(cols[0]) - pad, 0), min(int(cols[-1]) + 1 + pad,
                                            img.shape[1]))


def _axes_frame(im):
    """(left, right) columns of the SCATTER AXES BOX inside a trimmed panel.

    SANAA 2026-08-16: "can u make sure the x labels are centered with the
    plots?".  They were not, and the reason is that a source panel is not
    symmetric about its own axes: everything left of the box (the y tick
    labels and the Pi-hat axis name) has no counterpart on the right, so
    the centre of the IMAGE -- which is what the axes box centre is -- sits
    left of the centre of the PLOT.  The offset is measured here rather
    than eyeballed: the axes box's two vertical spines are the only columns
    carrying a CONTIGUOUS dark run over half the panel height (tick labels,
    glyphs and the light grid cannot), the same edge-detection idea
    `_title_band` uses for the top spine.  Returns None if the pattern is
    absent, and the caller then falls back to the axes-box centre.
    """
    g = im[..., :3].mean(axis=2) if im.ndim == 3 else im
    d = (g < 0.6).astype(np.int32)
    run = np.zeros_like(d)
    run[0] = d[0]
    for i in range(1, d.shape[0]):
        run[i] = (run[i - 1] + 1) * d[i]
    best = run.max(axis=0)
    cols = np.flatnonzero(best > 0.5 * d.shape[0])
    if cols.size < 2:
        return None
    return int(cols[0]), int(cols[-1])


def apriori_trio(out_name='apriori_corr_trio.png', panels=None,
                 src_dir=None):
    """The a-priori scatter figure: the three-panel trio by default, or ANY
    subset -- `panels` is a list of (member, sub-label) pairs.

    SANAA 2026-08-16: "on top of that plot with the three [across] aligned,
    can you give me each corr plot separately? i want to see if it wouldnt
    render better on latex to put the three figs instead of having one fig
    with the three subplots".  The single-panel files are built by THIS
    function with a one-entry `panels`, not by a copy of it, so a panel is
    assembled, cropped, rho-restated and labelled exactly the same way
    whether it ships alone or in the row.
    """
    panels = APRIORI_TRIO if panels is None else panels
    src_root = src_dir or AP
    rec = {'figure': out_name, 'panels': [], 'assembled_by_reuse': True,
           'source_tree': src_root,
           'enlargement': (
               'Sanaa 2026-08-14 asked for this figure BIGGER. Two things '
               'were done here and one cannot be: (1) the shared title '
               'band is cut as before; (2) each source panel is then '
               'trimmed to its own INK BOUNDING BOX, so the white margin '
               'around the axes no longer eats the column width -- the '
               'drawn panel grows by the ratio recorded per panel below. '
               'What this module cannot change is the placement width: '
               'main.tex sets it at \\columnwidth, so beyond the trim the '
               'figure only gets bigger by becoming a two-column '
               'figure* -- a main.tex edit, reported rather than made.')}
    imgs, boxes, rhos, restated, frames = [], [], [], [], []
    for member, _ in panels:
        src = os.path.join(src_root, member,
                           'A5_pi_predicted_vs_true_scatter.png')
        if not os.path.exists(src):
            raise FileNotFoundError(src)
        img = mpimg.imread(src)
        cut = _title_band(img)
        r0, r1, c0, c1 = _ink_box(img[cut:])
        pan = np.array(img[cut:][r0:r1, c0:c1])
        fr = _axes_frame(pan)
        rb = _rho_box(pan)
        # THE ERASE IS GATED ON RHO_2DP (2026-09-20): a member absent from
        # RHO_2DP has a CURRENT source raster (re-rendered from a surviving
        # bundle -- the engine prints 2 dp since 725b3f3), so its own box
        # is correct and stays.  Erasing was previously unconditional,
        # which would have blanked a fresh panel's rho with nothing
        # repainted over it.
        box = None
        if member in RHO_2DP and rb is not None:    # see RHO_2DP above
            t, b, l, r = rb
            # The erase is PADDED because the box is a `round` boxstyle:
            # `_rho_box` finds the straight top edge, and the corner arcs
            # bulge past it -- measured at 5 px horizontally and 1 px
            # vertically on these panels, which is exactly the pair of
            # grey brackets that survived the first attempt.  7 and 2 clear
            # them without reaching the axes tick, which sits 14 px further
            # left.
            pan[max(t - 2, 0):b + 3, max(l - 7, 0):r + 8, :3] = 1.0
            box = rb
        elif member in RHO_2DP and rb is None:
            # SYNTHESIZED BOX (FPC-telS-A case): the source predates the
            # boxed layout -- its rho was a SUBTITLE above the top spine,
            # which the title cut removes by construction.  The recorded
            # value (RHO_2DP, provenance in the comment above) is restated
            # in a box at the canonical measured geometry
            # (RHO_BOX_*_FRAC), so the assembled panel matches its
            # siblings.  Degenerate l = r = centre-x: only the centre and
            # the height are consumed downstream.
            H, W = pan.shape[:2]
            cx = int(((fr[0] if fr is not None else 0.0)
                      + RHO_BOX_CX_FRAC * W))
            cy = RHO_BOX_CY_FRAC * H
            hh = RHO_BOX_H_FRAC * H
            box = (int(cy - 0.5 * hh), int(cy + 0.5 * hh), cx, cx)
        rhos.append(box)
        imgs.append(pan)
        frames.append(fr)
        boxes.append((src, img.shape, cut, (r0, r1, c0, c1),
                      rb is None and box is not None))
    # one figure aspect for the row, from the widest trimmed panel, so the
    # three keep a common scale instead of each filling its own box
    ar = max(im.shape[0] / float(im.shape[1]) for im in imgs)
    n = len(imgs)
    fig, axs = plt.subplots(1, n, figsize=(4.05 * n, 4.05 * ar + 0.42))
    for ax, im, (member, sub), (src, shp, cut, bx, synth), rb in zip(
            np.atleast_1d(axs), imgs, panels, boxes, rhos):
        ax.imshow(im, interpolation='none')
        ax.set_axis_off()
        if rb is not None and member in RHO_2DP:
            # Repaint at the ERASED box's own centre, in the panel's own
            # pixel coordinates, so the restated number lands exactly where
            # the stale one was (or, for a SYNTHESIZED box, at the
            # canonical measured geometry).  The SIZE is solved after
            # tight_layout, below, because the axes is still going to be
            # resized.
            t, b, l, r = rb
            restated.append((ax, member, rb, ax.text(
                0.5 * (l + r), 0.5 * (t + b),
                r'$\rho$ = ' + RHO_2DP[member], ha='center', va='center',
                fontsize=10.0, zorder=5,
                bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='0.6',
                          lw=0.6, alpha=0.9)), im.shape[0], synth))
        rec['panels'].append(dict(
            member=member, sublabel=sub, source=os.path.relpath(src, HERE),
            rows_cropped_title=cut, rows_total=int(shp[0]),
            ink_box_rows=[bx[0], bx[1]], ink_box_cols=[bx[2], bx[3]],
            drawn_width_gain=round(float(shp[1]) / (bx[3] - bx[2]), 3),
            drawn_height_gain=round(float(shp[0] - cut) / (bx[1] - bx[0]), 3),
            rho_box_synthesized=bool(synth),
            cropped='the shared English title band, then the white margin '
                    'outside the panel ink'))
    # THE REST OF THE ENLARGEMENT is the inter-panel white.  On the
    # 2026-08-12 layout the three panels covered 0.247/0.251/0.258 of the
    # canvas width and the gaps between and beside them took the other
    # 24%; the panels are trimmed to their ink now, so that gap is pure
    # padding and can go.  Each panel keeps its own aspect (imshow), so a
    # wider panel is a TALLER figure -- i.e. at a fixed \columnwidth the
    # drawn scatter really does get bigger, which a shorter canvas alone
    # would not have achieved.
    fig.tight_layout(rect=(0, 0.04, 1, 1), pad=0.05, w_pad=0.15)
    # THE RESTATED RHO IS SIZED HERE, after the axes have their final size,
    # so the repainted box matches the height of the one it replaced.  It is
    # measured and scaled, never guessed.
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for ax, member, (t, b, l, r), tx, npix, synth in restated:
        want = (b - t) * ax.get_window_extent().height / float(npix)
        # The target is the height of the PATCH, not of the glyphs: the
        # round bbox adds a pad that itself scales with the font size, so
        # matching glyph height alone overshoots by that pad and the box
        # spills past the axes spine (it did).  Text.get_window_extent
        # excludes the patch, hence the patch is measured directly and the
        # size iterated -- two passes, because the relation is linear only
        # up to the renderer's rounding.
        for _ in range(3):
            fig.canvas.draw()
            got = tx.get_bbox_patch().get_window_extent(rend).height
            if abs(got - want) < 0.5:
                break
            tx.set_fontsize(tx.get_fontsize() * want / got)
        rec.setdefault('rho_restated', []).append(dict(
            member=member, printed=RHO_2DP[member],
            erased_box_rows=[t, b], erased_box_cols=[l, r],
            synthesized_at_measured_canonical_geometry=bool(synth),
            font_pt=round(float(tx.get_fontsize()), 2)))
    # THE CASE NAME GOES UNDER THE PANEL (Sanaa 2026-08-12), and it is
    # placed AFTER tight_layout, in FIGURE coordinates.  As an in-axes
    # artist it was wider than its own panel -- the labels run 33 to 39
    # characters -- so tight_layout shrank every axes to make room for it
    # and the three panels ended up at ~0.25 of the canvas width instead
    # of the 0.33 the layout allots them.  Placed afterwards, neighbouring
    # labels share the gap between panels, which is what a line of text
    # under a panel is supposed to do.
    #
    # CENTRED ON THE PLOT, NOT ON THE IMAGE (Sanaa 2026-08-16).  Until now
    # the anchor was the axes-box centre, and an axes box holds the source
    # panel's y tick labels and axis name on the left with nothing to
    # balance them on the right, so every label sat left of the scatter it
    # names.  The anchor is now the midpoint of the panel's own two
    # vertical spines, measured by `_axes_frame` and carried through the
    # axes' transData, so it lands on the x axis whatever the crop did.
    # The shift is recorded per panel, in canvas fraction and in output px.
    fig.canvas.draw()
    W_px = float(fig.get_figwidth()) * 220.0
    for ax, (member, sub), fr in zip(np.atleast_1d(axs), panels, frames):
        b = ax.get_position()
        x_box = 0.5 * (b.x0 + b.x1)
        x_lab, how = x_box, 'axes-box centre (no frame found)'
        if fr is not None:
            x_disp = ax.transData.transform(
                (0.5 * (fr[0] + fr[1]), 0.0))[0]
            x_lab = float(fig.transFigure.inverted().transform(
                (x_disp, 0.0))[0])
            how = 'midpoint of the panel\'s two vertical spines'
        tx = fig.text(x_lab, b.y0 - 0.012, sub, ha='center', va='top',
                      fontsize=12.5)
        # CLAMPED TO THE CANVAS (2026-09-20): on a SINGLE whose source
        # panel is asymmetric (the plot centre sits far right of the image
        # centre -- FPC-telS-A's old-vintage A5), a plot-centred label can
        # run off the figure edge and savefig CLIPS it (measured: edge-ink
        # test).  The label is measured after drawing and shifted only as
        # far as needed to fit, with a 1% margin; a label that already
        # fits is untouched (verified: FPC-const rebuilt byte-identical).
        fig.canvas.draw()
        ext = tx.get_window_extent(fig.canvas.get_renderer())
        fx0, fx1 = fig.transFigure.inverted().transform(
            [(ext.x0, 0), (ext.x1, 0)])[:, 0]
        x_clamped = x_lab
        if fx1 > 0.99:
            x_clamped = x_lab - (fx1 - 0.99)
        if fx0 + (x_clamped - x_lab) < 0.01:
            x_clamped = x_lab + (0.01 - fx0)
        if x_clamped != x_lab:
            tx.set_position((x_clamped, b.y0 - 0.012))
        rec.setdefault('sublabel_alignment', []).append(dict(
            member=member, anchor=how,
            frame_cols_in_panel=list(fr) if fr is not None else None,
            x_before=round(x_box, 5), x_after=round(x_lab, 5),
            x_clamped=round(x_clamped, 5),
            clamped=bool(x_clamped != x_lab),
            shift_fraction=round(x_lab - x_box, 5),
            shift_output_px=round((x_lab - x_box) * W_px, 1)))
    p = os.path.join(FIGS, out_name)
    with _AP.glyph_guard():
        fig.savefig(p, dpi=220, facecolor='white')
    plt.close(fig)
    rec['written'] = p
    rec['type_weight'] = (
        'MIXED, and deliberately so (Sanaa 2026-08-16 asked for bold text on '
        'every paper figure). What THIS module draws is bold: the repainted '
        'rho box and the case sub-label under each panel. The panel INTERIOR '
        '-- axes names, tick numbers, the scatter annotations -- is a cropped '
        'raster of the A5 render and keeps the weight it was drawn with, '
        'because the a-priori bundles those panels came from are no longer '
        'on disk for any of the three trio members and the source cannot be '
        're-typeset.')
    return rec


# The single-panel variants of the trio, one file per case.
APRIORI_SINGLE_NAME = 'apriori_corr_%s.png'


def apriori_singles():
    """The trio's three panels, one FILE each (Sanaa 2026-08-16, to compare
    three LaTeX figures against one three-panel figure).

    Built by `apriori_trio` with a one-entry panel list, so each file is
    the SAME panel as the corresponding column of the trio: same title-band
    cut, same ink trim, same erased-and-restated two-decimal rho (RHO_2DP
    -- the A5 sources still carry the stale 3-decimal string and cannot be
    re-rendered), same sub-label, now centred on the plot.  The only
    difference is the canvas: a single panel sets the figure aspect from
    its OWN trimmed shape instead of from the widest of the three.
    """
    return [apriori_trio(out_name=APRIORI_SINGLE_NAME % m, panels=[(m, s)])
            for m, s in APRIORI_TRIO]


# (destination in figs/, source path)  -- pure copies, byte-identical
APOSTERIORI = [
    ('res_square_stresses.png',
     os.path.join(OOD, 'FPSq-chirp', 'favorite_plots', 'posteriori',
                  'mean_stats', 'A_posteriori_mean_stress_pred.png')),
    ('res_cape_cdcl.png',
     os.path.join(CDCL, 'F1_CdCl_FPCape-const_short.png')),
    ('res_sub6000_correlation.png',
     os.path.join(OOD, 'FPSub-sail_6000', 'favorite_plots', 'posteriori',
                  'A_posterioir_corr(omega_truth,omega_pred).png')),
    # SANAA 2026-08-13 (naming sweep).  The ood* files in figs/ were hand-
    # dropped in commit cbece74 with no producer, from renders made BEFORE
    # the arm relabel, so they still say 'LES' / 'SMAG'.  They are the same
    # figures as the delivery-tree renders below -- identity established by
    # exact width match plus a normalised-crop correlation of 0.90-0.97
    # against the correct member and <= 0.53 against every other member.
    # Giving them a producer entry here is what makes the refresh
    # repeatable (L009: one artifact, one producer).
    # ood A = FPC-telS-A (OOD modulation), ood B = FPCape-const_short (OOD
    # geometry).
    ('oodA_profiles.png',
     os.path.join(OOD, 'FPC-telS-A', 'favorite_plots', 'posteriori',
                  'mean_stats',
                  'A_posteriori_mean_streamwise_velocity_profiles.png')),
    ('oodA_corr.png',
     os.path.join(OOD, 'FPC-telS-A', 'favorite_plots', 'posteriori',
                  'A_posterioir_corr(omega_truth,omega_pred).png')),
    ('oodA_spectra.png',
     os.path.join(OOD, 'FPC-telS-A', 'favorite_plots', 'posteriori',
                  'mean_stats', 'A_posteriori_spectra.png')),
    ('oodB_profiles.png',
     os.path.join(OOD, 'FPCape-const_short', 'favorite_plots', 'posteriori',
                  'mean_stats',
                  'A_posteriori_mean_streamwise_velocity_profiles.png')),
    ('oodB_corr.png',
     os.path.join(OOD, 'FPCape-const_short', 'favorite_plots', 'posteriori',
                  'A_posterioir_corr(omega_truth,omega_pred).png')),
    ('oodB_spectra.png',
     os.path.join(OOD, 'FPCape-const_short', 'favorite_plots', 'posteriori',
                  'mean_stats', 'A_posteriori_spectra.png')),
    ('oodB_cdcl.png',
     os.path.join(CDCL, 'F1_CdCl_FPCape-const_short.png')),
]


# THE THREE `res_*` FIGURES ARE NO LONGER BYTE COPIES (2026-08-16).
#
# Sanaa asked for bold type on every figure of the paper.  These three were
# copies of DELIVERED renders, and the delivery trees are not restyled -- so
# each was re-rendered BOLD from its own producer into a scratch directory
# and the bold PNG was placed in figs/.  A later `aposteriori_copies()` run
# would silently overwrite them with the light delivered raster again, which
# is precisely the kind of quiet regression this module exists to prevent,
# so the copy step now SKIPS them and says why.
#
# To rebuild one, run its producer and copy the named output into figs/:
#
#   res_square_stresses.png
#       python make_paper_plots.py --abcd FPSq-chirp --only B4 --out <tmp>
#       <tmp>/B4_reynolds_stress_profiles.png
#   res_sub6000_correlation.png
#       python make_paper_plots.py --abcd FPSub-sail_6000 --only C3A \
#           --out <tmp>
#       <tmp>/C3_correlation_timeseries.png      (C3A, not C3 -- plain `C3`
#       selects fig_C3, which writes the *_banded variant)
#   res_cape_cdcl.png
#       cd ../force_traces && python ft_cdcl.py --stage stage \
#           --member FPCape-const_short --out <tmp>
#       <tmp>/F1_CdCl_FPCape-const_short.png
#
# Pass `include_bold_owned=True` to restore the old copy behaviour, which is
# correct only once the delivery trees themselves carry bold type.
BOLD_OWNED = {
    'res_square_stresses.png': ('make_paper_plots.py --abcd FPSq-chirp '
                                '--only B4'),
    'res_cape_cdcl.png': ('../force_traces/ft_cdcl.py --stage stage '
                          '--member FPCape-const_short'),
    'res_sub6000_correlation.png': ('make_paper_plots.py --abcd '
                                    'FPSub-sail_6000 --only C3A'),
}


def aposteriori_copies(include_bold_owned=False):
    import shutil
    out = []
    for name, src in APOSTERIORI:
        if name in BOLD_OWNED and not include_bold_owned:
            out.append(dict(
                figure=name, source=src, copied=False,
                why=('bold-owned since 2026-08-16: the file in figs/ was '
                     're-rendered with bold type from its own producer '
                     '(%s) and copying the light delivered raster back '
                     'would undo it' % BOLD_OWNED[name])))
            continue
        if not os.path.exists(src):
            out.append(dict(figure=name, source=src, copied=False,
                            why='source absent'))
            continue
        shutil.copy2(src, os.path.join(FIGS, name))
        out.append(dict(figure=name, source=src, copied=True,
                        note='byte copy of the delivered figure'))
    return out


# --------------------------------------------------------------------------- #
# 3. aposteriori_vorticity.png -- 2x2, ONE colourbar, ONE x axis, ONE y axis
# --------------------------------------------------------------------------- #
# SANAA 2026-08-14: "currently four panels in a row each with its own
# colourbar and axes.  Make it a 2x2 grid with ONE shared colourbar, ONE x
# axis, ONE y axis.  Panel titles stay."  Plus: "crop to the submarine and
# its eddies."
#
# PROVENANCE OF WHAT IS DRAWN.  The file this replaces was a BYTE COPY of
# `fieldplots/Combined/T3/omega_T3_own_range20.png` (md5 bd85d8aa..., hand-
# dropped in commit a8b5a8c with no producer entry).  A copy cannot be
# re-laid-out, so this function becomes the artifact's producer -- and it
# reads the SAME arrays through the SAME module, `fr_core`: the same
# member, the same stored short-horizon frames, the same `display()`
# blanking rule, the same 257-level BWR0 field map, and the same +-20
# limit that the fieldplots chooser tree settled on.  Nothing is
# recomputed and no number changes; only the layout and the window do.
VORT_MEMBER = 'FPSub-sail_6000'
VORT_VLIM = 20.0            # inherited from the shipped fieldplots pick
VORT_HORIZON = 'short'      # the ruled 3 T_shed panel (CONVENTIONS 3b/8)
VORT_FRAC = 0.99            # of the enstrophy the crop must contain
VORT_PAD = 0.05             # margin, as a fraction of the box's LONG side
# RASTER RESOLUTION (advisor, deck v3_pl, 2026-09-23: "save png with enough
# resolution").  220 dpi on the ~7.65 in canvas gave only ~226 dpi at its
# 7.45 in slide placement (deck slide 19); 400 gives ~410 dpi placed.
VORT_DPI = 400


def _vort_box(fields, valid, coord, frac=VORT_FRAC, pad=VORT_PAD):
    """The crop for the vorticity grid: the UNION over the drawn legs.

    Per leg, the smallest box carrying `frac` of that leg's own enstrophy
    on `valid`; the drawn window is the union of the four, so no arm is
    cropped by another arm's wake -- the two penalised baselines carry
    their vorticity ~2 diameters further downstream than fDNS does, and a
    truth-only box would have cut exactly the part of them the figure is
    there to show.  The margin is ONE length, `pad` x the longer side,
    applied to both axes, so the crop does not squeeze the short axis
    harder than the long one.
    """
    c = np.asarray(coord, float)
    lo_x = lo_y = np.inf
    hi_x = hi_y = -np.inf
    per = {}

    def _span(marg):
        cum = np.cumsum(marg) / float(marg.sum())
        q = 0.5 * (1.0 - frac)
        return (float(c[int(np.searchsorted(cum, q))]),
                float(c[int(np.searchsorted(cum, 1.0 - q))]))

    for tok, f in fields:
        w = np.where(valid, np.asarray(f, float), 0.0) ** 2
        bx, by = _span(w.sum(axis=0)), _span(w.sum(axis=1))
        per[tok] = [bx[0], bx[1], by[0], by[1]]
        lo_x, hi_x = min(lo_x, bx[0]), max(hi_x, bx[1])
        lo_y, hi_y = min(lo_y, by[0]), max(hi_y, by[1])
    m = pad * max(hi_x - lo_x, hi_y - lo_y)
    win = [max(lo_x - m, float(c[0])), min(hi_x + m, float(c[-1])),
           max(lo_y - m, float(c[0])), min(hi_y + m, float(c[-1]))]
    return win, dict(
        rule=('union over the drawn legs of the smallest box carrying %g '
              'of that leg\'s enstrophy on m_rig, then one common margin '
              'of %g x the longer side' % (frac, pad)),
        per_leg=per, margin=float(m), window=win,
        fraction_of_domain_area=float(
            (win[1] - win[0]) * (win[3] - win[2])
            / (float(c[-1]) - float(c[0])) ** 2))


def aposteriori_vorticity(out_name=None, member=None):
    """The 2x2 vorticity grid for ANY pulled member (parameterized
    2026-09-20, Sanaa's IEEE conference tree: every per-case plot type
    for every case).  member=None keeps the canonical paper behaviour
    exactly: VORT_MEMBER at the inherited VORT_VLIM under the canonical
    file name.  Any other member writes aposteriori_vorticity_<m>.png
    and takes its colour limit from the CONVENTIONS 3a ~1% rule measured
    on ITS OWN stored fDNS over m_rig (fr_core._vlim_3a_measure, the
    delivery pipeline's own chooser -- L004; 3a forbids inheriting
    another member's limit, so VORT_VLIM never leaks across members)."""
    member = member or VORT_MEMBER
    if out_name is None:
        out_name = ('aposteriori_vorticity.png' if member == VORT_MEMBER
                    else 'aposteriori_vorticity_%s.png' % member)
    sys.path.insert(0, os.path.abspath(
        os.path.join(HERE, '..', 'final_rollout')))
    import fr_core as C
    C.configure(member)
    C.style()
    if member == VORT_MEMBER:
        vlim, vlim_rec = float(VORT_VLIM), (
            'inherited from the shipped fieldplots pick (own_range20) -- '
            'the canonical paper figure, unchanged')
    else:
        # fr_core.configure already ran the 3a measure for members
        # registered with vlim None; ruled members get the same measure
        # run here (read-only: G is not modified for them).
        lad = (C.G['vlim_3a_ladder'] if 'vlim_3a_ladder' in C.G
               else C._vlim_3a_measure()['vlim_3a_ladder'])
        vlim = float(lad['short']['pick'])
        vlim_rec = dict(lad['short'],
                        rule='CONVENTIONS 3a ~1% saturating pick on the '
                             "member's own stored fDNS short panel over "
                             'm_rig (fr_core._vlim_3a_measure)')

    cases = {t: C.Case(t) for t in ('LES', 'SMAG', 'LES-CNN')}
    ref = C.truth_case(list(cases.values()))
    t_ref = ref.field_t(VORT_HORIZON)
    legs = [(C.TRUTH, ref.field(VORT_HORIZON, 'truth'), t_ref)]
    for tok in ('LES', 'SMAG', 'LES-CNN'):
        c = cases[tok]
        # same guard the delivered row uses: an arm on a different frame
        # may not be drawn beside this truth panel
        assert abs(C.tshed(c.field_t(VORT_HORIZON))
                   - C.tshed(t_ref)) <= C.HORIZON_TOL_TS, tok
        legs.append((tok, c.field(VORT_HORIZON, 'arm'),
                     c.field_t(VORT_HORIZON)))

    dx = C.L / C.N
    coord = (np.arange(C.N) + 0.5) * dx
    win, box_rec = _vort_box([(k, f) for k, f, _ in legs], C.M_RIG, coord)

    # ONE x axis and ONE y axis: sharex/sharey, ticks on the bottom row and
    # the left column only, and a single label per direction.  The panels
    # are aspect-equal, so the figure is sized from the crop's own aspect
    # for the same reason as the smearing figure -- a square canvas would
    # only move the white from inside the axes to outside them.
    ar = (win[3] - win[2]) / (win[1] - win[0])
    pw = 3.35
    fig, axs = plt.subplots(2, 2, figsize=(2 * pw + 0.95, 2 * pw * ar + 0.95),
                            sharex=True, sharey=True, layout='constrained')
    fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01,
                                wspace=0.02, hspace=0.03)
    extent = [0.0, C.L, 0.0, C.L]
    sat, im = {}, None
    for k, (tok, raw, tt) in enumerate(legs):
        ax = axs[k // 2, k % 2]
        raw = np.asarray(raw, float)
        pop = raw[C.M_RIG]
        pop = pop[np.isfinite(pop)]
        sat[tok] = float(np.sum(np.abs(pop) > vlim)
                         / max(pop.size, 1)) * 100.0
        im = ax.imshow(C.display(raw), origin='lower', cmap=C.CMAP_FIELD,
                       vmin=-vlim, vmax=vlim,
                       interpolation='gaussian', aspect='equal',
                       extent=extent)
        ax.contour(coord, coord, C.CHI, levels=[0.5], colors='k',
                   linewidths=1.3)
        # THE TITLES STAY (Sanaa 2026-08-14) -- same text, same template as
        # fr_core.field_panel wrote on the four-in-a-row version.
        # ADVISOR 2026-09-23 (deck slides 14-19): C.itshed is
        # (t - t_start)/T_shed -- the same origin as the C3 correlation axis
        # (pp_style._tau_origin) -- so the title carries the (t - t_0) form.
        # Verified 2026-09-23 against the registry (fr_core.GEOM t_start /
        # T_shed == the loaded case meta, snapshot phase 3.00 on sub-6000).
        # The longer (t - t_0) form no longer fits beside
        # 'LES-SMAG, C_s=0.15' at 11.5 pt with the old 8-space gap (it ran
        # into the neighbouring panel's title), so gap 3 and 10.5 pt.
        ax.set_title('%s   $(t - t_0)/T_{\\mathrm{shed}} = %d$'
                     % (C.DISP(tok), C.itshed(tt)), fontsize=10.5)
        ax.set_xlim(win[0], win[1])
        ax.set_ylim(win[2], win[3])
        ax.grid(False)
    # ONE x axis and ONE y axis, literally: `sharex`/`sharey` already put
    # the tick labels on the bottom row and the left column only, and the
    # two axis NAMES are drawn once for the whole grid rather than once per
    # row and column.  The layout is CONSTRAINED rather than tight because
    # `tight_layout` does not account for figure-level labels or for a
    # colourbar attached to several axes -- it left a band of white under
    # the grid and dropped the x name into the tick row.
    # 2026-09-23 deck-wide bar (>= 12 pt at the placed size; slide 19 places
    # this ~7.65 in canvas at 7.45 in, 0.97): ticks 10.5 -> 13, names and
    # colourbar label 12 -> 14.  The panel TITLES stay 10.5: at the longer
    # (t - t_0) label they already fill the panel width (measured on the
    # SMAG panel, whose title ran into its neighbour at 11.5).
    fig.supxlabel(r'$x$', fontsize=14.0)
    fig.supylabel(r'$y$', fontsize=14.0)
    cb = fig.colorbar(im, ax=list(axs.ravel()), fraction=0.020, pad=0.012)
    cb.set_label(r'$\omega\,D_{\chi}/U(t)$', fontsize=14.0)
    for _a in list(axs.ravel()) + [cb.ax]:
        _a.tick_params(labelsize=13.0)
    # NOTHING SAYS 'a posteriori' ON THIS CANVAS (Sanaa 2026-08-14, second
    # ruling, verbatim: "For the aposteriori field plots remoce the
    # posteriori, only the legend in the overleaf should say that not the
    # plot itself").  The italic corner label added earlier the same day is
    # removed; the panel titles (arm name + horizon) are untouched.  The
    # LaTeX caption must now carry the words, because the raster no longer
    # does.
    p = os.path.join(FIGS, out_name)
    with _AP.glyph_guard():
        fig.savefig(p, dpi=VORT_DPI, facecolor='white')
    plt.close(fig)
    return dict(
        figure=out_name, written=p, member=member,
        vlim_provenance=vlim_rec,
        type_weight='bold throughout (Sanaa 2026-08-16): panel titles, the '
                    'shared x and y names, the tick numbers and the '
                    'colourbar label, math included',
        layout='2 x 2, one shared colourbar, shared x and y axes',
        supersedes=('a byte copy of fieldplots/Combined/T3/'
                    'omega_T3_own_range20.png (md5 bd85d8aa...), which had '
                    'no producer entry'),
        arms=[k for k, _, _ in legs],
        panel_times={k: [float(tt), float(C.tshed(tt))]
                     for k, _, tt in legs},
        vlim=vlim, saturating_percent_m_rig=sat,
        population='m_rig (%d px) for the saturating fraction; the panel '
                   'blanks chi_obs > 0.5 only (fr_core.display)'
                   % int(C.M_RIG.sum()),
        drawn_window=box_rec)


def main():
    os.makedirs(FIGS, exist_ok=True)
    rec = {'apriori_trio': apriori_trio(),
           'apriori_singles': apriori_singles(),
           'aposteriori_vorticity': aposteriori_vorticity(),
           'aposteriori': aposteriori_copies()}
    with io.open(os.path.join(HERE, 'rec_paper_result_figs.json'), 'w',
                 encoding='utf-8') as fh:
        fh.write(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec, indent=1, default=float))


def apriori_single(member, src_dir=None):
    """One `apriori_corr_<member>.png` for ANY member with an A5 render.

    The per-case generalization of `apriori_singles` (Sanaa, IEEE
    conference tree 2026-09-20: every per-case plot type for every case).
    Same assembly path as the trio -- one-entry panel list, same crop,
    same rho policy (RHO_2DP restates stale rasters; a fresh raster keeps
    its own 2-dp box), sub-label from SINGLE_SUBLABELS.
    """
    if member not in SINGLE_SUBLABELS:
        raise KeyError(f'no sub-label registered for {member!r}; add it to '
                       'SINGLE_SUBLABELS')
    return apriori_trio(out_name=APRIORI_SINGLE_NAME % member,
                        panels=[(member, SINGLE_SUBLABELS[member])],
                        src_dir=src_dir)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--single', default=None, metavar='MEMBER',
                    help='assemble one apriori_corr_<MEMBER>.png and exit '
                         '(default: the full main() set)')
    ap.add_argument('--src-dir', default=None,
                    help='override the A5 source tree (default: '
                         'abcd_stage/render_ap)')
    ap.add_argument('--vorticity', default=None, metavar='MEMBER',
                    help='render the 2x2 vorticity grid for one member '
                         'and exit (canonical name for the paper member, '
                         'aposteriori_vorticity_<MEMBER>.png otherwise)')
    a = ap.parse_args()
    if a.vorticity:
        os.makedirs(FIGS, exist_ok=True)
        r = aposteriori_vorticity(member=a.vorticity)
        print(json.dumps(r, indent=1, default=float))
    elif a.single:
        os.makedirs(FIGS, exist_ok=True)
        r = apriori_single(a.single, src_dir=a.src_dir)
        print(json.dumps(r, indent=1, default=float))
    else:
        main()
