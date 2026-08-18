r"""pp_genprot_build.py -- the producer of figs/generalisation_protocol.png.

WHAT THIS FIGURE IS.  A 4 x 3 protocol grid in which ONLY the boxes that
carry something are drawn.  There are no rules, no lattice and no empty
cells: the grid is a coordinate system, and a blank position IS the
statement that nothing was run at that combination.  Sanaa, 2026-08-14,
across four passes -- "the 'inference' boxes are just wasted space", "remove
the white lines in train", "remove the stripes and the effects in the
boxes", and finally "just remove the vertical and horizontal stripes".

  rows  circular island / coastal cape / submarine / unseen bluff bodies
  cols  U^(1)...U^(5)   |   Re > Re_max   |   new modulation U(t)

  drawn: TRAIN                spans the three trained geometries at the
                              trained inlet laws, ONE solid block with no
                              internal rules
         submarine, Re 50 600 submarine row, Re > Re_max column
         Square/ Gentle cape  unseen-bodies row, trained inlet laws
         square prism         unseen-bodies row, new-modulation column

The old lattice spent more than a third of its canvas on six cells reading
only the word 'inference', and five of those six had no run behind them at
all -- it claimed an evaluation that never happened, in the space it had
left over.

THE NAMED BOXES, each traced to a member, none invented:
  submarine, Re_L = 50 600      FPSub-sail_6000 (main.tex tab:dimensions)
  Square/ Gentle cape           FPCape-const_short, constant inlet
                                (Sanaa's string)
  square prism, chirped U(t)    FPSq-chirp, the swept-sine inlet -- OOD on
                                geometry AND modulation at once
                                (docs/FINAL_ROLLOUT_PROVENANCE.md, O-round)
FPC-telS-A appears nowhere: telegraph is one of the five TRAINING inlet laws
and docs/UQ_PLAN_OOD_2026-08-10.md says in terms "FPC-telS-A is not OOD ...
it is a training member", held out in time only.

THE PALETTE AND FACES ARE THE UPLOAD'S, MEASURED.  The original protocol PNG
was sampled once and those samples are reused so the figure still belongs to
the paper's family: TRAIN fill (127,179,214), rule ink (43,108,163), held-out
fill (216,233,244), grey fill (240,240,240) with (170,170,170) rule, deep
blue type (19,74,117), OOD orange (176,84,33), grey type (136,136,136); TRAIN
border 3.2 pt, thin borders 1.2 pt; DejaVu Serif with CM mathtext, the face
solved against the upload's ink bboxes.  No hatch anywhere.  The producer
that documents the upload's full measured geometry is pp_genprot_relabel.py.

LAYOUT IS MEASURED, NOT GUESSED.  Every column width, margin and legend
position comes from the rendered ink extent of the string that has to fit in
it (`_w`), so nothing can collide when a string changes.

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

DPI = 220.0

# ------------------------------------------------------------- measured ink
C_FILL = (127 / 255., 179 / 255., 214 / 255.)      # TRAIN block fill
C_RULE = (43 / 255., 108 / 255., 163 / 255.)       # blue borders
C_HFILL = (216 / 255., 233 / 255., 244 / 255.)     # single-axis OOD fill
C_GFILL = (240 / 255., 240 / 255., 240 / 255.)     # double extrapolation
C_GRULE = (170 / 255., 170 / 255., 170 / 255.)
C_DEEP = (19 / 255., 74 / 255., 117 / 255.)        # TRAIN type
C_INF = (26 / 255., 79 / 255., 122 / 255.)         # single-axis OOD type
C_ORANGE = (176 / 255., 84 / 255., 33 / 255.)      # OOD orange
C_GTYPE = (136 / 255., 136 / 255., 136 / 255.)

LW_BOX, LW_CELL, LW_ARROW = 3.2, 1.2, 1.4
FS_ROW, FS_COL = 17.0, 17.0
FS_CELL, FS_SUB, FS_HDR, FS_LEG, FS_TRAIN = 18.0, 16.0, 15.5, 15.0, 40.0
PAD = 26.0

import arm_palette as _AP                                        # noqa: E402

# ALL TEXT BOLD (Sanaa, 2026-08-16).  The cell strings were already bold --
# prose through `fontweight='bold'` at the call sites, math through
# `\boldsymbol` -- but the row labels, the column labels, the two axis
# headers, the rotated side labels and the legend entries were not, and
# neither was the math inside the column labels.  `BOLD_RC` (the one
# definition, `arm_palette`) carries the whole canvas up one weight in ONE
# place: `font.weight` for the prose, the three *weight rcParams that
# override it on axis names and titles, and the bold DejaVu Serif faces in
# every mathtext slot.
#
# THE MATH FACE CHANGES WITH IT, deliberately: `mathtext.fontset` moves
# from 'cm' to the bold DejaVu Serif custom set, so the math on this canvas
# now matches its own prose and the rest of the paper suite.  Computer
# Modern has no bold path that `font.weight` can reach (measured: ink
# identical), and leaving the column labels in light CM beside bold cells
# was the failure this change exists to avoid.  `\boldsymbol` in the cell
# strings is now redundant rather than wrong, and is left in place so the
# strings stay legible as LaTeX.
#
# LAYOUT NEEDS NO ADJUSTMENT: every column width, margin and legend
# position is `_w()` of the string that has to fit, rendered inside this
# same rc context, so the boxes grow with the heavier type instead of
# clipping it.
RC = {'text.hinting': 'none', 'font.family': 'serif',
      'mathtext.fontset': 'cm'}
RC.update(_AP.BOLD_RC)

ROWS = ['Flow past\ncircular island', 'Flow past\ncoastal cape',
        'Flow past\nsubmarine', 'Flow past\nunseen\nbluff bodies']
COLS = [r'$U^{(1)}(t)\ \ldots\ U^{(5)}(t)$', r'$Re>Re_{\max}$',
        'new modulation $U(t)$']
SIDE = ['in-dist geometries', 'OOD\ngeometry']
SIDE_GAP, SIDE_LAB = 64.0, 88.0     # grid -> axis, axis -> rotated label
SUB = ('3 geometries $\\boldsymbol{\\times}$ 5 modulated '
       '$\\boldsymbol{U(t)}$ families,\n'
       '$\\boldsymbol{Re\\in[Re_{\\min},Re_{\\max}]}$')

# (row, col) -> (text, fill, border, type colour).  Nothing else is drawn.
BOXES = {
    (2, 1): ('submarine,\n$\\boldsymbol{Re_L=50\\,600}$', C_HFILL, C_RULE,
             C_INF),
    (3, 0): ('Square/ Gentle cape', C_HFILL, C_RULE, C_INF),
    (3, 2): ('square prism,\nchirped $\\boldsymbol{U(t)}$', C_GFILL,
             C_GRULE, C_GTYPE),
}
RH = [160.0, 160.0, 160.0, 215.0]


def _w(txt, fs, **kw):
    """Ink width of `txt` in device px at this DPI, by rendering it."""
    f = plt.figure(figsize=(24, 6), dpi=DPI)
    t = f.text(0.5, 0.5, txt, fontsize=fs, **kw)
    f.canvas.draw()
    bb = t.get_window_extent(f.canvas.get_renderer())
    plt.close(f)
    return bb.width


def build():
    with matplotlib.rc_context(RC):
        # ---- widths from the ink that has to fit in them ------------------
        CW = [max(_w(SUB.split('\n')[0], FS_SUB, fontweight='bold'),
                  _w(BOXES[(3, 0)][0], FS_CELL, fontweight='bold'),
                  _w(COLS[0], FS_COL)) + 2 * PAD,
              max(_w('submarine,', FS_CELL, fontweight='bold'),
                  _w(COLS[1], FS_COL)) + 2 * PAD,
              max(_w('square prism,', FS_CELL, fontweight='bold'),
                  _w(COLS[2], FS_COL)) + 2 * PAD]
        left, top = max(_w(ln, FS_ROW) for s in ROWS
                        for ln in s.split('\n')) + 70.0, \
            230.0
        xe = np.concatenate([[0.0], np.cumsum(CW)])
        ye = np.concatenate([[0.0], np.cumsum(RH)])

        leg = [('training set', dict(facecolor=C_FILL, edgecolor=C_RULE,
                                     linewidth=LW_BOX)),
               ('inference, single-axis OOD',
                dict(facecolor=C_HFILL, edgecolor=C_RULE,
                     linewidth=LW_CELL)),
               ('inference, double extrapolation',
                dict(facecolor=C_GFILL, edgecolor=C_GRULE,
                     linewidth=LW_CELL))]
        lgw = [_w(s, FS_LEG) for s, _ in leg]
        SW, SG, EG = 56.0, 20.0, 52.0
        legw = sum(SW + SG + w for w in lgw) + EG * (len(leg) - 1)

        # The right margin has to hold the geometry axis: gap, arrow, gap,
        # rotated label.  Measured from the label that has to fit, so the
        # canvas grows with the string rather than clipping it.
        side_w = max(_w(s.replace('\n', ' '), FS_HDR) for s in SIDE)
        right = SIDE_GAP + SIDE_LAB + side_w + 30.0
        W = max(left + xe[-1] + right, legw + 80.0)
        H = top + ye[-1] + 210.0
        fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
        fig.patch.set_facecolor('white')
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)                      # image convention: y down
        ax.axis('off')

        def X(i):
            return left + float(xe[i])

        def Y(j):
            return top + float(ye[j])

        # ---- only the boxes that carry something -------------------------
        for (j, i), (s, fc, ec, tc) in BOXES.items():
            ax.add_patch(Rectangle((X(i), Y(j)), CW[i], RH[j], facecolor=fc,
                                   edgecolor=ec, linewidth=LW_CELL,
                                   zorder=1))
            ax.text(X(i) + CW[i] / 2.0, Y(j) + RH[j] / 2.0, s, ha='center',
                    va='center', fontsize=FS_CELL, fontweight='bold',
                    color=tc, linespacing=1.35, zorder=5)
        # TRAIN: ONE solid block spanning the three trained geometries
        ax.add_patch(Rectangle((X(0), Y(0)), CW[0], Y(3) - Y(0),
                               facecolor=C_FILL, edgecolor=C_RULE,
                               linewidth=LW_BOX, zorder=2))
        cx = X(0) + CW[0] / 2.0
        ax.text(cx, Y(0) + 0.34 * (Y(3) - Y(0)), 'TRAIN', ha='center',
                va='center', fontsize=FS_TRAIN, fontweight='bold',
                color=C_DEEP, zorder=5)
        ax.text(cx, Y(0) + 0.72 * (Y(3) - Y(0)), SUB, ha='center',
                va='center', fontsize=FS_SUB, fontweight='bold',
                color=C_DEEP, linespacing=1.4, zorder=5)

        # ---- furniture ----------------------------------------------------
        for j, s in enumerate(ROWS):
            ax.text(X(0) - 20, Y(j) + RH[j] / 2.0, s, ha='right',
                    va='center', fontsize=FS_ROW, linespacing=1.15,
                    multialignment='right')
        for i, s in enumerate(COLS):
            ax.text(X(i) + CW[i] / 2.0, Y(4) + 16, s, ha='center', va='top',
                    fontsize=FS_COL)
        ax.text(cx, top - 128, 'in-distribution flow conditions',
                ha='center', va='top', fontsize=FS_HDR, color=C_DEEP)
        ax.text((X(1) + X(3)) / 2.0, top - 128, 'OOD flow conditions',
                ha='center', va='top', fontsize=FS_HDR, color=C_ORANGE)
        ax.add_line(Line2D([X(0) + 20, X(1) - 20], [top - 62] * 2,
                           color=C_DEEP, linewidth=LW_ARROW))
        ax.annotate('', xy=(X(3) - 20, top - 62),
                    xytext=(X(1) + 20, top - 62),
                    arrowprops=dict(arrowstyle='-|>', color=C_ORANGE,
                                    linewidth=LW_ARROW, shrinkA=0,
                                    shrinkB=0, mutation_scale=20))
        # ---- the geometry axis, on the right (Sanaa 2026-08-16) -----------
        # The mirror of the flow-conditions axis above: a plain rule over the
        # three trained geometries, an arrow over the unseen-bodies row, each
        # with its rotated label.  Same colours and the same line width, so
        # the two axes read as one pair.
        xa = X(3) + SIDE_GAP
        ax.add_line(Line2D([xa, xa], [Y(0) + 14, Y(3)], color=C_DEEP,
                           linewidth=LW_ARROW))
        ax.annotate('', xy=(xa, Y(4) - 14), xytext=(xa, Y(3)),
                    arrowprops=dict(arrowstyle='-|>', color=C_ORANGE,
                                    linewidth=LW_ARROW, shrinkA=0,
                                    shrinkB=0, mutation_scale=20))
        # THE TWO ROTATED LABELS ARE PLACED FROM THEIR OWN INK, not from the
        # centre of their segment (2026-08-16, with the bold type).  Centred,
        # 'in-dist geometries' is now LONGER than the three-row segment it
        # names -- bold widens it past the 384 px between Y(0) and Y(3) -- so
        # it grew across the boundary and printed on top of 'geometry' in the
        # orange label below.  Each label is therefore pushed AWAY from the
        # shared boundary by however much it overruns, so the overflow goes
        # into the free canvas at the top and the bottom instead of into the
        # other label, and the result is ASSERTED rather than eyeballed.
        SIDE_CLEAR = 10.0                      # minimum gap at the boundary
        top_len = _w(SIDE[0], FS_HDR)
        bot_len = max(_w(s, FS_HDR) for s in SIDE[1].split('\n'))
        c_top = min(0.5 * (Y(0) + 14 + Y(3)),
                    Y(3) - SIDE_CLEAR - top_len / 2.0)
        c_bot = max(0.5 * (Y(3) + Y(4)),
                    Y(3) + SIDE_CLEAR + bot_len / 2.0)
        assert c_top + top_len / 2.0 <= c_bot - bot_len / 2.0 + 1e-9, (
            'the two geometry-axis labels overlap: %.1f vs %.1f'
            % (c_top + top_len / 2.0, c_bot - bot_len / 2.0))
        ax.text(xa + SIDE_LAB, c_top, SIDE[0], ha='center',
                va='center', fontsize=FS_HDR, color=C_DEEP, rotation=90)
        ax.text(xa + SIDE_LAB, c_bot, SIDE[1], ha='center',
                va='center', fontsize=FS_HDR, color=C_ORANGE, rotation=90,
                linespacing=1.15)

        x = 0.5 * (W - legw)
        y = Y(4) + 140
        for (s, st), w in zip(leg, lgw):
            ax.add_patch(Rectangle((x, y - 13), SW, 26, **st))
            x += SW + SG
            ax.text(x, y, s, ha='left', va='center', fontsize=FS_LEG)
            x += w + EG

        # mathtext is parsed at DRAW time, so the glyph guard has to wrap
        # savefig: a symbol missing from the bold faces raises here instead
        # of shipping as an empty box.
        with _AP.glyph_guard():
            fig.savefig(DST, dpi=DPI, facecolor='white')
        plt.close(fig)
        print('wrote %s  (%d x %d px)' % (DST, round(W), round(H)))
        return W, H


if __name__ == '__main__':
    build()
