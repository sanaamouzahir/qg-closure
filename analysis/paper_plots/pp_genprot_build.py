r"""pp_genprot_build.py -- the producer of figs/generalisation_protocol.png.

WHAT THIS FIGURE IS NOW.  A matrix with NO EMPTY CELLS: a box is drawn only
where something was run, and the grid coordinates it sits at say what kind of
run it was.  Sanaa, 2026-08-14, in three passes: "the 'inference' boxes are
just wasted space", then "all we see is the stuff we ran, no white space",
then "keep the matrix plot just for the OODs, just have only the squares for
them and no empty squares".

So there are exactly four boxes:

               U^(1)...U^(5)          Re > Re_max        new modulation U(t)
  trained    [ TRAIN               ] [ submarine,     ]
  geometries   3 geometries x 5       Re_L = 50 600   ]
               U(t) families
  unseen     [ Square/ Gentle cape ]                    [ square prism,
  bodies                                                  chirped U(t)  ]

The columns keep their meaning even where nothing is drawn -- a gap IS the
statement that nothing was run at that combination, which is the truth and
takes no ink.  The old lattice spent more than a third of its canvas on six
cells reading only 'inference', and five of those six had no run behind them
at all.

THE ROWS COLLAPSED FROM FOUR TO TWO on purpose.  With TRAIN drawn as one
solid block (Sanaa: "remove the white lines in train") the three separate
geometry rows labelled nothing distinct, so the three trained bodies are
named inside the block instead.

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
border 3.2 pt, thin rules 1.2 pt; DejaVu Serif with CM mathtext, the face
solved against the upload's ink bboxes.  No hatch anywhere -- "remove the
stripes and the effects in the boxes".  The producer that documents the
upload's full measured geometry is pp_genprot_relabel.py.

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
C_RULE = (43 / 255., 108 / 255., 163 / 255.)       # blue rules
C_HFILL = (216 / 255., 233 / 255., 244 / 255.)     # single-axis OOD fill
C_GFILL = (240 / 255., 240 / 255., 240 / 255.)     # double extrapolation
C_GRULE = (170 / 255., 170 / 255., 170 / 255.)
C_DEEP = (19 / 255., 74 / 255., 117 / 255.)        # TRAIN type
C_INF = (26 / 255., 79 / 255., 122 / 255.)         # single-axis OOD type
C_ORANGE = (176 / 255., 84 / 255., 33 / 255.)      # OOD orange
C_GTYPE = (136 / 255., 136 / 255., 136 / 255.)

LW_BOX, LW_CELL, LW_ARROW = 3.2, 1.2, 1.4
FS_TITLE, FS_ROW, FS_COL = 20.0, 13.0, 13.0
FS_CELL, FS_SUB, FS_HDR, FS_LEG, FS_TRAIN = 14.5, 12.5, 12.0, 11.5, 30.0
PAD, GAP = 34.0, 20.0

RC = {'text.hinting': 'none', 'font.family': 'serif',
      'mathtext.fontset': 'cm'}

ROWS = ['trained\ngeometries', 'unseen\nbluff bodies']
COLS = [r'$U^{(1)}(t)\ \ldots\ U^{(5)}(t)$', r'$Re>Re_{\max}$',
        'new modulation $U(t)$']
SUB = ('circular island, coastal cape, submarine\n'
       '3 geometries $\\boldsymbol{\\times}$ 5 modulated '
       '$\\boldsymbol{U(t)}$ families,\n'
       '$\\boldsymbol{Re\\in[Re_{\\min},Re_{\\max}]}$')

# (row, col) -> (text, fill, edge, type colour, thick border?).  Nothing else
# is drawn: a missing (row, col) means nothing was run there.
BOXES = {
    (0, 1): ('submarine,\n$\\boldsymbol{Re_L=50\\,600}$', C_HFILL, C_RULE,
             C_INF, False),
    (1, 0): ('Square/ Gentle cape', C_HFILL, C_RULE, C_INF, False),
    (1, 2): ('square prism,\nchirped $\\boldsymbol{U(t)}$', C_GFILL,
             C_GRULE, C_GTYPE, False),
}
# RH[0] holds TRAIN at 30 pt (92 px) above three subtitle lines at
# 12.5 pt with 1.45 spacing (166 px); 330 clears both with margin.
RH = [330.0, 150.0]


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
        CW = [max(max(_w(s, FS_SUB, fontweight='bold')
                      for s in SUB.split('\n')),
                  _w(BOXES[(1, 0)][0], FS_CELL, fontweight='bold'),
                  _w(COLS[0], FS_COL)) + 2 * PAD,
              max(_w('submarine,', FS_CELL, fontweight='bold'),
                  _w(COLS[1], FS_COL)) + 2 * PAD,
              max(_w('square prism,', FS_CELL, fontweight='bold'),
                  _w(COLS[2], FS_COL)) + 2 * PAD]
        left = max(_w(s.split('\n')[1], FS_ROW) for s in ROWS) + 80.0
        top = 330.0
        xe = np.concatenate([[0.0], np.cumsum([c + GAP for c in CW])])
        ye = np.concatenate([[0.0], np.cumsum([r + GAP for r in RH])])

        leg = [('training set', dict(facecolor=C_FILL, edgecolor=C_RULE,
                                     linewidth=LW_BOX)),
               ('single-axis OOD',
                dict(facecolor=C_HFILL, edgecolor=C_RULE,
                     linewidth=LW_CELL)),
               ('double extrapolation',
                dict(facecolor=C_GFILL, edgecolor=C_GRULE,
                     linewidth=LW_CELL))]
        lgw = [_w(s, FS_LEG) for s, _ in leg]
        SW, SG, EG = 56.0, 20.0, 52.0
        legw = sum(SW + SG + w for w in lgw) + EG * (len(leg) - 1)

        W = max(left + xe[-1] - GAP + 40.0, legw + 80.0,
                _w('Generalization protocol', FS_TITLE) + 80.0)
        H = top + ye[-1] - GAP + 220.0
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

        # ---- the TRAIN block: one solid box, no internal rules -----------
        ax.add_patch(Rectangle((X(0), Y(0)), CW[0], RH[0], facecolor=C_FILL,
                               edgecolor=C_RULE, linewidth=LW_BOX, zorder=2))
        cx = X(0) + CW[0] / 2.0
        ax.text(cx, Y(0) + 0.22 * RH[0], 'TRAIN', ha='center', va='center',
                fontsize=FS_TRAIN, fontweight='bold', color=C_DEEP, zorder=5)
        ax.text(cx, Y(0) + 0.63 * RH[0], SUB, ha='center', va='center',
                fontsize=FS_SUB, fontweight='bold', color=C_DEEP,
                linespacing=1.45, zorder=5)

        # ---- the three OOD boxes ------------------------------------------
        for (j, i), (s, fc, ec, tc, thick) in BOXES.items():
            ax.add_patch(Rectangle((X(i), Y(j)), CW[i], RH[j], facecolor=fc,
                                   edgecolor=ec,
                                   linewidth=LW_BOX if thick else LW_CELL,
                                   zorder=2))
            ax.text(X(i) + CW[i] / 2.0, Y(j) + RH[j] / 2.0, s, ha='center',
                    va='center', fontsize=FS_CELL, fontweight='bold',
                    color=tc, linespacing=1.35, zorder=5)

        # ---- furniture ----------------------------------------------------
        ax.text(0.5 * W, 34, 'Generalization protocol', ha='center',
                va='top', fontsize=FS_TITLE)
        for j, s in enumerate(ROWS):
            ax.text(X(0) - 22, Y(j) + RH[j] / 2.0, s, ha='right',
                    va='center', fontsize=FS_ROW, linespacing=1.15,
                    multialignment='right')
        for i, s in enumerate(COLS):
            ax.text(X(i) + CW[i] / 2.0, Y(2) - GAP + 16, s, ha='center',
                    va='top', fontsize=FS_COL)
        ax.text(cx, top - 128, 'in-distribution flow conditions',
                ha='center', va='top', fontsize=FS_HDR, color=C_DEEP)
        ax.text(0.5 * (X(1) + X(3) - GAP), top - 128, 'OOD flow conditions',
                ha='center', va='top', fontsize=FS_HDR, color=C_ORANGE)
        ax.add_line(Line2D([X(0) + 20, X(0) + CW[0] - 20], [top - 62] * 2,
                           color=C_DEEP, linewidth=LW_ARROW))
        ax.annotate('', xy=(X(3) - GAP - 20, top - 62),
                    xytext=(X(1) + 20, top - 62),
                    arrowprops=dict(arrowstyle='-|>', color=C_ORANGE,
                                    linewidth=LW_ARROW, shrinkA=0,
                                    shrinkB=0, mutation_scale=20))
        x = 0.5 * (W - legw)
        y = Y(2) - GAP + 140
        for (s, st), w in zip(leg, lgw):
            ax.add_patch(Rectangle((x, y - 13), SW, 26, **st))
            x += SW + SG
            ax.text(x, y, s, ha='left', va='center', fontsize=FS_LEG)
            x += w + EG

        fig.savefig(DST, dpi=DPI, facecolor='white')
        plt.close(fig)
        print('wrote %s  (%d x %d px)' % (DST, round(W), round(H)))
        return W, H


if __name__ == '__main__':
    build()
