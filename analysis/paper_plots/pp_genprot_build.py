r"""pp_genprot_build.py -- the producer of figs/generalisation_protocol.png.

WHY THIS REPLACES THE RASTER SURGERY.  generalisation_protocol.png was
uploaded as a finished PNG; the first three edit passes were applied as
auditable raster surgery on the pristine upload
(pp_genprot_relabel.py, still in the repo, still runnable, still the
authority on the ORIGINAL's measurements).  Sanaa's 2026-08-14 pass asks
for something surgery cannot do: shrink the cells so the figure is denser.
That moves every grid rule, re-flows the hatch, and re-centres every
column label, row label and axis arrow -- i.e. it re-lays out the whole
canvas.  Doing that by moving bitmaps would leave seams at every rule
junction, so the figure is instead REBUILT as a real matplotlib producer.

THE REBUILD IS NOT A RESTYLE.  Every colour, line width, hatch pitch,
font face and font size below was MEASURED off the upload, not chosen.
The measurements and how they were obtained:

  geometry      the upload is an exact 5 x 5 lattice: column rules at
                x = 493.5, 895, 1295, 1695.5, 2095.5, 2495.5 (pitch
                400.4 px) and row rules at y = 333.5, 639.5, 944.5,
                1249.5, 1555.5, 1860.5 (pitch 305.4 px), found as the
                full-width dark runs.  Cols 1-3 are the U-family block,
                col 4 = Re > Re_max, col 5 = new modulation.
  faces         font.family 'serif' (DejaVu Serif) with
                mathtext.fontset 'cm' and text.hinting 'none'.  Proven,
                not assumed: solving the font size against the measured
                ink bbox reproduces 'Generalization protocol' at 726x60,
                'in-distribution flow conditions' at 603x31 and
                'OOD flow conditions' at 412x31 to the PIXEL (err 0.0000)
                in DejaVu Serif, and the same solve in CM mathtext misses
                by 5-7%.  Conversely a coverage-residual fit of the
                untouched '$Re>Re_{\max}$' ink prefers fontset 'cm'
                (0.044) over 'dejavuserif' (0.100).  The italic
                'inference' is plain text with fontstyle='italic', which
                is why pp_genprot_relabel.py had to match it with the
                dejavuserif math italic rather than CM.
  sizes         solved the same way from the upload's ink bboxes:
                title 20, header labels 13, row labels 14 (linespacing
                1.05), TRAIN bold 26 (293x59 vs measured 292x58),
                TRAIN subtitle 12, column labels 15, legend labels 12.5,
                side labels 13, 'inference' italic 13.
  colours       sampled, never guessed: TRAIN fill (127,179,214), rule
                and hatch ink (43,108,163), hatched fill (216,233,244),
                grey fill (240,240,240) with (170,170,170) rule, deep
                blue type (19,74,117), 'inference' blue (26,79,122),
                orange (176,84,33), grey type (136,136,136).
  line widths   from the antialiasing profiles across each rule:
                TRAIN box 9.8 px = 3.2 pt, every thin cell rule 3.7-3.8
                px = 1.2 pt, arrows 4.3 px = 1.4 pt.
  hatch         '//' at dpi 220 reproduces the upload's 36.67 px pitch
                (measured 36.5-36.65) and hatch.linewidth 1.0 reproduces
                its integrated ink exactly: 4.337 px per line against a
                measured 4.337.  Agg anchors the hatch in DEVICE space,
                which is why it runs unbroken across cell borders -- the
                same fact pp_genprot_relabel.py verified as
                f(x+y) being single-valued over 1798 diagonals.

SANAA'S 2026-08-14 CHANGES (and nothing else)
  1. row labels split to three short lines.  Row 3 is the exception:
     'Flow past submarine' has only two chunks and the paper's own extra
     words ('DARPA SUBOFF') were not authorised, so it stays two lines.
  2. cells name the case instead of the generic word, using the paper's
     own names (main.tex tab:dimensions):
       * bottom wide hatched cell: 'Square' + 'Gentle and flatter cape'
         (Sanaa's literal strings) instead of 'inference  (OOD geometry)'.
       * col 4 (Re > Re_max) x submarine: the Re-OOD submarine,
         Re_L = 50,600 (main.tex tab:dimensions), run
         FPSub-sail_6000.
       * OOD geometry x new modulation (the right grey cell): the OOD
         square prism under the swept-sine ('chirped') inlet, run
         FPSq-chirp.  main.tex names it twice -- 'the OOD square prism
         with chirped inlet forcing' (fig:sqstress) and 'the square prism
         under the frequency-swept inlet' -- and
         docs/FINAL_ROLLOUT_PROVENANCE.md O-round calls it 'the first
         that is OOD on BOTH axes at once: a NEW GEOMETRY ... under a NEW
         MODULATION', which is exactly this cell.
       * every other col-4 / col-5 / grey cell keeps its generic word
         because NO run exists for it (see CELL_NOTES).  In particular
         FPC-telS-A is NOT a new-modulation case: telegraph is one of the
         five TRAINING inlet laws and docs/UQ_PLAN_OOD_2026-08-10.md says
         in terms 'FPC-telS-A is not OOD ... it is a training member',
         held out in time only.
  3. in-cell type is bigger and bold and the cells are smaller.  The
     lattice is no longer uniform: the three U-family columns carry no
     text of their own, so they are the narrow ones (240 px against the
     upload's 400.4) and the two OOD columns, which now carry case
     names, stay wide (384).  Likewise the three in-distribution rows
     shrink to 170 px (upload 305.4) and the merged OOD-geometry band to
     236.  That is what fixes Sanaa's complaint: the TRAIN block is
     3 narrow columns x 3 short rows, 720 x 510 px against one OOD
     cell's 384 x 170, so it falls from 9.0x to 5.6x the area of a
     single cell while every string inside it grows.  All outer
     furniture keeps the upload's spacing, and the title/legend keep
     their measured OFFSET-AS-A-FRACTION of the canvas, so the whole
     composition scales with the grid.

SANAA'S 2026-08-14 SECOND PASS
  4. NO HATCH.  "remove the stripes and the effects in the boxes" -- the
     '//' hatch is off on every cell and in the legend, so the three
     categories are told apart by FLAT fill alone (TRAIN blue, held-out
     pale blue, double-extrapolation grey).  The per-string background
     patches added in the first pass go with it: they existed only to keep
     a hatch stroke from crossing a glyph, and with no hatch there is
     nothing to mask.  The measured hatch constants above are kept for the
     record; HATCH_LW is now inert.
  5. the bottom wide cell reads 'Square/ Gentle cape' (Sanaa's string).
     NOTE that the square also names the double-extrapolation cell, where
     it belongs by axis: FPSq-chirp is the only square member and it is
     chirped, i.e. a new modulation.  Sanaa asked for the name in both
     places; this is her call, recorded here so it is not read as a bug.
  6. the title is centred on the canvas (TITLE_FRAC = 0.5) rather than on
     the upload's measured offset.

Run from analysis/paper_plots/:  python pp_genprot_build.py
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.patches import Rectangle                         # noqa: E402
from matplotlib.lines import Line2D                              # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DST = os.path.join(REPO, 'paper', 'sgs_ieee', 'figs',
                   'generalisation_protocol.png')
REF = os.path.join(REPO, 'docs', 'IEEE_reference_papers',
                   'generalisation_protocol_.png')

DPI = 220.0

# ------------------------------------------------------------- measured ink
C_FILL = (127 / 255., 179 / 255., 214 / 255.)      # TRAIN block fill
C_RULE = (43 / 255., 108 / 255., 163 / 255.)       # blue rules + hatch ink
C_HFILL = (216 / 255., 233 / 255., 244 / 255.)     # hatched cell fill
C_GFILL = (240 / 255., 240 / 255., 240 / 255.)     # grey cell fill
C_GRULE = (170 / 255., 170 / 255., 170 / 255.)     # grey cell rule
C_DEEP = (19 / 255., 74 / 255., 117 / 255.)        # TRAIN type, blue arrow
C_INF = (26 / 255., 79 / 255., 122 / 255.)         # 'inference' blue
C_ORANGE = (176 / 255., 84 / 255., 33 / 255.)      # OOD orange
C_GTYPE = (136 / 255., 136 / 255., 136 / 255.)     # grey cell type

LW_BOX = 3.2          # TRAIN block border      (measured 9.8 px)
LW_CELL = 1.2         # every thin cell rule    (measured 3.7-3.8 px)
LW_ARROW = 1.4        # axis arrows             (measured 4.3 px)
HATCH_LW = 1.0        # reproduces 4.337 px of ink per hatch line

FS_TITLE = 20.0
FS_HEADER = 13.0
FS_ROWLAB = 14.0
FS_COLLAB = 15.0
FS_LEGEND = 12.5
FS_SIDE = 13.0
LS = 1.05             # the upload's line spacing (49 px pitch at 14 pt)

# ---- Sanaa 2026-08-14: in-cell type is bigger and bold --------------------
FS_TRAIN = 34.0       # was 26.0
FS_SUB = 14.0         # was 12.0, and three lines now: bold is ~5% wider
                      # and the block is narrower than the upload's
FS_INF = 18.0         # was 13.0
FS_CASE = 16.0        # case names
FS_WIDE = 19.0        # the bottom wide cell
FS_DBL = 15.0         # was 10.5

# --------------------------------------------------------------- geometry
# Non-uniform on purpose (see the header): the U-family columns hold no
# text, the OOD columns hold case names.  Upload pitches were 400.4 x 305.4
# everywhere.
CW_U = 240.0          # the three U^(k) columns
CW_O = 384.0          # Re > Re_max and new modulation (they carry names)
RH_T = 170.0          # the three in-distribution rows
RH_B = 118.0          # each half of the merged OOD-geometry band
COLW = (CW_U, CW_U, CW_U, CW_O, CW_O)
ROWH = (RH_T, RH_T, RH_T, RH_B, RH_B)
NC, NR = 5, 5         # 5 columns; 5 row-slots, the last two merged

PAD_L = 55.0          # page pad left of the row labels (upload: 55)
GAP_LAB = 18.5        # row-label ink to grid          (upload: 18.5)
TOP = 333.5           # grid top                       (upload: 333.5)
BOT_BLOCK = 291.5     # grid bottom to canvas bottom   (upload: 291.5)
RIGHT_BLOCK = 434.5   # grid right to canvas right     (upload: 434.5)

# upload furniture offsets, all relative to the grid, all preserved
Y_TITLE = 22.0        # title ink top
Y_HEADER = 176.0      # header label ink top
Y_TOPARROW = 248.5    # top arrow centre
Y_COLLAB = 17.5       # grid bottom -> column label ink top
Y_LEGEND = 215.5      # grid bottom -> legend centre (upload 2076..2114)
TITLE_FRAC = 0.5                 # Sanaa 2026-08-14: centre the title
LEGEND_FRAC = 1412.5 / 2930.0    # the upload's legend centre, as a fraction
SWATCH_W, SWATCH_H = 75.0, 26.0  # legend patch, borders excluded
SWATCH_GAP = 28.0                # patch right edge -> label ink
ENTRY_GAP = 79.0                 # label ink -> next patch

ROW_LABELS = ['Flow past\ncircular\nisland',
              'Flow past\ncoastal\ncape',
              'Flow past\nsubmarine',
              'Flow past\nunseen\nbluff bodies']

# Which run backs which cell.  Empty string => no run in the paper, so the
# cell keeps its generic word rather than inventing a case (Sanaa's rule).
CELL_NOTES = {
    (0, 3): '', (1, 3): '',                     # island / cape at Re > Re_max
    (2, 3): 'FPSub-sail_6000',                  # submarine, Re OOD
    (0, 4): '', (1, 4): '', (2, 4): '',         # new modulation, in-dist rows
    (3, 3): '',                                 # OOD geometry x Re > Re_max
    (3, 4): 'FPSq-chirp',                       # square prism, swept inlet
}
CASE_TEXT = {
    'FPSub-sail_6000': 'submarine,\n$\\boldsymbol{Re_L=50\\,600}$',
    'FPSq-chirp': 'square prism,\nchirped $\\boldsymbol{U(t)}$',
}

FITTED = []       # (string, requested size, size actually used)

TEXT_RC = {'text.hinting': 'none', 'font.family': 'serif',
           'mathtext.fontset': 'cm', 'hatch.linewidth': HATCH_LW}


# The upload places TRAIN and its subtitle at these fractions of the TRAIN
# block's height (measured ink centres 748.5 and 914.0 in a block spanning
# y 333.5..1249.5).  Reusing the fractions keeps the composition.
TRAIN_F, SUB_F = 0.40, 0.72   # upload 0.453 / 0.634; the subtitle
                              # is two lines now and the block is
                              # shorter, so they are pulled apart
CELL_PAD = 24.0       # ink must clear the cell rule by this much

# Agg anchors the hatch in DEVICE space and draws it under the type, so a
# hatch stroke can cross a glyph.  It did: in the submarine cell a stroke ran
# through the '=' of Re_L = 50 600 and the sign read as a not-equals.  Every
# string that sits on a hatched cell therefore gets a solid patch of that
# cell's own fill behind it.  No font, size, colour or position changes.
HBOX = dict(facecolor=C_HFILL, edgecolor='none', pad=3.0)


def _label_width(fig, txt, fs, **kw):
    """Ink width of `txt` in device px, measured by rendering it."""
    t = fig.text(0.5, 0.5, txt, fontsize=fs, **kw)
    fig.canvas.draw()
    bb = t.get_window_extent(fig.canvas.get_renderer())
    t.remove()
    return bb.width


def build():
    with matplotlib.rc_context(TEXT_RC):
        # --- the row labels set the left margin, so measure them first ----
        probe = plt.figure(figsize=(10, 4), dpi=DPI)
        lab_w = max(_label_width(probe, s, FS_ROWLAB, linespacing=LS,
                                 ha='right', va='center',
                                 multialignment='right')
                    for s in ROW_LABELS)
        plt.close(probe)

        left = PAD_L + lab_w + GAP_LAB
        xe = np.concatenate([[0.0], np.cumsum(COLW)])
        ye = np.concatenate([[0.0], np.cumsum(ROWH)])
        gw, gh = float(xe[-1]), float(ye[-1])
        W = left + gw + RIGHT_BLOCK
        H = TOP + gh + BOT_BLOCK

        fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
        fig.patch.set_facecolor('white')
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)                      # image convention: y down
        ax.axis('off')

        def X(i):
            return left + float(xe[i])

        def Y(j):
            return TOP + float(ye[j])

        def rect(i0, j0, i1, j1, **kw):
            ax.add_patch(Rectangle((X(i0), Y(j0)), X(i1) - X(i0),
                                   Y(j1) - Y(j0), **kw))

        rend = fig.canvas.get_renderer()

        def txt(x, y, s, fs, color, maxw=None, maxh=None, **kw):
            """Place `s`, shrinking it if it would not clear its cell.

            Nothing in this figure may touch a rule, so the size is not
            trusted: the ink is measured and the size scaled down until it
            fits.  Sizes are therefore UPPER bounds, and the printout says
            which ones actually bound."""
            kw.setdefault('ha', 'center')
            kw.setdefault('va', 'center')
            kw.setdefault('multialignment', kw['ha'])
            t = ax.text(x, y, s, fontsize=fs, color=color, **kw)
            if maxw or maxh:
                bb = t.get_window_extent(rend)
                ks = [1.0]
                if maxw:
                    ks.append(maxw / bb.width)
                if maxh:
                    ks.append(maxh / bb.height)
                k = min(ks)
                if k < 1.0:
                    t.set_fontsize(fs * k)
                    FITTED.append((s.split('\n')[0][:26], fs, fs * k))
            return t

        # ---------------- cell fills -------------------------------------
        # hatched: the six single-axis-OOD cells and the bottom wide cell.
        # Agg anchors the hatch in device space, so these seven patches
        # share one continuous tiling with no phase break at any border.
        for j in range(3):
            for i in (3, 4):
                rect(i, j, i + 1, j + 1, facecolor=C_HFILL,
                     edgecolor=C_RULE, linewidth=LW_CELL, zorder=1)
        rect(0, 3, 3, 5, facecolor=C_HFILL, edgecolor=C_RULE,
             linewidth=LW_CELL, zorder=1)
        for i in (3, 4):
            rect(i, 3, i + 1, 5, facecolor=C_GFILL, edgecolor=C_GRULE,
                 linewidth=LW_CELL, zorder=1)

        # TRAIN block: solid fill, white internal rules, thick border
        rect(0, 0, 3, 3, facecolor=C_FILL, edgecolor='none', zorder=2)
        for i in (1, 2):
            ax.add_line(Line2D([X(i), X(i)], [Y(0), Y(3)], color='white',
                               linewidth=LW_CELL, zorder=3))
        for j in (1, 2):
            ax.add_line(Line2D([X(0), X(3)], [Y(j), Y(j)], color='white',
                               linewidth=LW_CELL, zorder=3))
        rect(0, 0, 3, 3, facecolor='none', edgecolor=C_RULE,
             linewidth=LW_BOX, zorder=4)

        # ---------------- in-cell type -----------------------------------
        # Every string below is bold (Sanaa 2026-08-14).  Math is bolded
        # with \boldsymbol, which keeps the upload's math ITALIC -- \mathbf
        # would silently switch Re and U to upright.
        cx3 = (X(0) + X(3)) / 2.0                     # TRAIN block centre
        blk_w, blk_h = X(3) - X(0), Y(3) - Y(0)
        txt(cx3, Y(0) + TRAIN_F * blk_h, 'TRAIN', FS_TRAIN, C_DEEP,
            fontweight='bold', zorder=5, maxw=blk_w - 4 * CELL_PAD)
        txt(cx3, Y(0) + SUB_F * blk_h,
            '3 geometries $\\boldsymbol{\\times}$ 5 modulated\n'
            '$\\boldsymbol{U(t)}$ families,\n'
            '$\\boldsymbol{Re\\in[Re_{\\min},Re_{\\max}]}$',
            FS_SUB, C_DEEP, fontweight='bold', zorder=5,
            linespacing=1.35, maxw=blk_w - 2 * CELL_PAD,
            maxh=0.42 * blk_h)

        for j in range(3):
            for i in (3, 4):
                run = CELL_NOTES[(j, i)]
                cx, cy = X(i) + COLW[i] / 2.0, Y(j) + ROWH[j] / 2.0
                if run:
                    txt(cx, cy, CASE_TEXT[run], FS_CASE, C_INF,
                        fontweight='bold', zorder=5, linespacing=1.35,
                        maxw=COLW[i] - 2.0 * CELL_PAD)
                else:
                    txt(cx, cy, 'inference', FS_INF, C_INF,
                        fontstyle='italic', fontweight='bold', zorder=5,
                        maxw=COLW[i] - 2 * CELL_PAD)

        # The bottom wide cell spans the in-distribution U^(k) columns, so it
        # may only name a body run under a TRAINING inlet law.  The square is
        # FPSq-chirp and nothing else -- chirped, i.e. a new modulation -- so
        # it belongs in the double-extrapolation column, where it now is, and
        # not here.  What remains here is FPCape-const_short, constant inlet.
        yb = (Y(3) + Y(5)) / 2.0
        txt(cx3, yb, 'Square/ Gentle cape',
            FS_WIDE, C_INF, fontweight='bold', zorder=5, linespacing=1.3,
            maxw=blk_w - 2 * CELL_PAD)
        for i in (3, 4):
            run = CELL_NOTES[(3, i)]
            txt(X(i) + COLW[i] / 2.0, yb,
                CASE_TEXT[run] if run else 'double\nextrapolation',
                FS_CASE if run else FS_DBL, C_GTYPE,
                fontweight='bold', linespacing=1.35 if run else LS,
                zorder=5, maxw=COLW[i] - 2.0 * CELL_PAD)

        # ---------------- row labels --------------------------------------
        for j, s in enumerate(ROW_LABELS):
            cy = Y(j) + ROWH[j] / 2.0 if j < 3 else (Y(3) + Y(5)) / 2.0
            txt(X(0) - GAP_LAB, cy, s, FS_ROWLAB, 'black', ha='right',
                linespacing=LS, zorder=5)

        # ---------------- header, arrows ----------------------------------
        txt(TITLE_FRAC * W, Y_TITLE, 'Generalization protocol', FS_TITLE,
            'black', va='top')
        txt(cx3, Y_HEADER, 'in-distribution flow conditions', FS_HEADER,
            C_DEEP, va='top')
        txt((X(3) + X(5)) / 2.0, Y_HEADER, 'OOD flow conditions', FS_HEADER,
            C_ORANGE, va='top')
        ax.add_line(Line2D([X(0) + 25, X(3) - 25], [Y_TOPARROW] * 2,
                           color=C_DEEP, linewidth=LW_ARROW))
        ax.annotate('', xy=(X(5) - 29, Y_TOPARROW), xytext=(X(3) + 24,
                    Y_TOPARROW), arrowprops=dict(arrowstyle='-|>',
                    color=C_ORANGE, linewidth=LW_ARROW,
                    shrinkA=0, shrinkB=0, mutation_scale=22))

        # ---------------- side arrows + rotated labels --------------------
        xa = X(5) + 97.5                       # the upload's grid->arrow gap
        ax.add_line(Line2D([xa, xa], [Y(0) + 20, Y(3)], color=C_DEEP,
                           linewidth=LW_ARROW))
        ax.annotate('', xy=(xa, Y(5) - 24), xytext=(xa, Y(3) + 1),
                    arrowprops=dict(arrowstyle='-|>', color=C_ORANGE,
                                    linewidth=LW_ARROW, shrinkA=0,
                                    shrinkB=0, mutation_scale=22))
        txt(xa + 55, (Y(0) + Y(3)) / 2.0, 'in-dist geometries', FS_SIDE,
            C_DEEP, rotation=90)
        txt(xa + 55, (Y(3) + Y(5)) / 2.0, 'OOD\ngeometry', FS_SIDE,
            C_ORANGE, rotation=90, linespacing=LS)

        # ---------------- column labels -----------------------------------
        yl = Y(5) + Y_COLLAB
        for i, s in ((0, '$U^{(1)}(t)$'), (2, '$U^{(5)}(t)$'),
                     (3, '$Re>Re_{\\max}$')):
            txt(X(i) + COLW[i] / 2.0, yl, s, FS_COLLAB, 'black', va='top')
        # the upload centres the ellipsis on the U-label block, not its top
        txt(X(1) + COLW[1] / 2.0, yl + 27, '$\\cdots$', FS_COLLAB, 'black')
        txt(X(4) + COLW[4] / 2.0, yl, 'new modulation\n$U(t)$', FS_COLLAB,
            'black', va='top', linespacing=1.1)

        # ---------------- legend ------------------------------------------
        entries = [('training set (all cells jointly)',
                    dict(facecolor=C_FILL, edgecolor=C_RULE,
                         linewidth=LW_BOX)),
                   ('held-out inference (single-axis OOD)',
                    dict(facecolor=C_HFILL, edgecolor=C_RULE,
                         linewidth=LW_CELL)),
                   ('double extrapolation',
                    dict(facecolor=C_GFILL, edgecolor=C_GRULE,
                         linewidth=LW_CELL))]
        probe = plt.figure(figsize=(16, 4), dpi=DPI)
        widths = [_label_width(probe, s, FS_LEGEND, ha='left', va='center')
                  for s, _ in entries]
        plt.close(probe)
        total = sum(SWATCH_W + SWATCH_GAP + w for w in widths) \
            + ENTRY_GAP * (len(entries) - 1)
        x = LEGEND_FRAC * W - total / 2.0
        ycl = Y(5) + Y_LEGEND
        for (s, style), w in zip(entries, widths):
            ax.add_patch(Rectangle((x, ycl - SWATCH_H / 2.0), SWATCH_W,
                                   SWATCH_H, **style))
            x += SWATCH_W + SWATCH_GAP
            txt(x, ycl, s, FS_LEGEND, 'black', ha='left')
            x += w + ENTRY_GAP

        fig.savefig(DST, dpi=DPI, facecolor='white')
        plt.close(fig)
        for nm, a, b in FITTED:
            print('  auto-shrunk %-28r %.1f -> %.1f pt' % (nm, a, b))
        print('wrote %s  (%d x %d px)' % (DST, round(W), round(H)))
        return W, H


if __name__ == '__main__':
    build()
