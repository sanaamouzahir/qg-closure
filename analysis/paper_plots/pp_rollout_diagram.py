r"""pp_rollout_diagram.py -- the producer of figs/rollout_diagram.png.

WHAT THIS FIGURE IS.  The ONLINE ROLLOUT LOOP: the closed cycle a coupled
LES-CNN(-GP) run executes once per solver step.  Four stages left to right
across the top -- state, inputs, network, denormalisation -- then a single
wide box below carrying the AB2CN2 update, and an arrow back to the state.
A one-line recursion summary sits underneath.  No title (Sanaa, 2026-08-16).

THE MATH IS THE PIPELINE'S, READ OUT OF THE CODE -- not transcribed from
shorthand.  Every symbol traces to a line:

  inputs theta_t       7 spatial planes (Sanaa 2026-08-16: the input vector
                       is theta_t on this canvas, not Xi -- renamed in the
                       inputs box and in the CNN+GP box, nothing else).
                       ml_closure/closure_forcing.py:530
                       stacks [omega*, u*, v*, sdf*]; model_cnn.py:163-183
                       (features_in) appends psi* and the two region
                       indicators (reg==1),(reg==2).  in_channels: 7 in
                       conf_piff_nr_fpc_v4.yaml:99 with use_lap_input false
                       (:106), use_psi_input true (:107), use_region_input
                       true (:108) -- and nr_nn_run.py:236 asserts the v4-NR
                       spec has NO lap plane.  Matches main.tex Sec. V-A:
                       four filtered flow quantities + clipped sdf + two
                       region planes = seven.
                       The nondimensionalisations drawn are Eq. (inputs):
                       omega* = omega D_chi/U(t), u* = u/U, v* = v/U,
                       psi* = psi/(U D_chi) -- closure_forcing.py:514,520,
                       521,555.  (u* carries the free stream, +1.0 at :520;
                       that is a solver-state detail, not paper notation.)
  FiLM pair            (zeta, zeta_dot), a 2-vector, no spatial extent:
                       model_cnn.py:82 cond_dim = 1 + use_zeta_dot,
                       model_piff.py:54-80 applies it per conv block.
                       main.tex Eq. (conditioning) writes zeta from U(t);
                       dataset_piff.py:180 parameterises the SAME quantity
                       through Re(t) -- affine-equivalent, so the drawn
                       symbol is unambiguous.
  y_hat = y_CNN + r_GP main.tex Eq. (gp_residual); the GP is a RESIDUAL
                       model, its mean enters as mu*sigma_loc at
                       closure_forcing.py:657.
  denormalisation      Pi_hat = y_hat sigma_loc(x) U(t)^2/D_chi^2 --
                       closure_forcing.py:645-646, the exact inverse of
                       dataset_piff.py:80-83 (Pi* = Pi D^2/U^2).
                       sigma_loc is FROZEN: buffers registered in
                       model_cnn.py:109-115, restored from the checkpoint at
                       closure_forcing.py:163-172, and set_sigma_profile is
                       never called on any rollout path.  Drawn as a fixed
                       table, never as something learned online.
  the time step        THE PART THAT WAS VERIFIED, NOT ASSUMED.  Pi_hat is
                       added INSIDE the wrapped operator.source
                       (nr_nn_run.py:274-281: `out = base(st) + v`), so the
                       solver's AB2 cache consumes ONE array, N_bar + Pi_hat.
                       solver_patches/src/qg/solver/qg.py:54-55 then does
                       explicit_source = AB2(source(state)); CN2(...), with
                       AB2 weights [3/2, -1/2] (imex.py:16) and
                       CN2 rhs = u + dt(0.5 L u + source),
                       lhs = 1 - 0.5 dt L (imex.py:5-9).  Hence

  (1 - dt nu grad^2/2) w_{t+1}
      = (1 + dt nu grad^2/2) w_t
        + dt[ (3/2)(N_t + Pi_t) - (1/2)(N_{t-1} + Pi_{t-1}) ]

                       PLUS sign (Eq. (filtered) puts +Pi on the RHS), the
                       SAME explicit slot as the advection, and the second
                       AB2 weight is MINUS one half.  N_bar is the coarse
                       explicit source assembled at nr_common.py:365-395:
                       -J(psi,omega) - U(t) d_x omega + F_obs + F_sponge.

NOT ON THE CANVAS, ON PURPOSE.  The injection-side plumbing -- the case-1
source dealias and radial |k| < 5 index cut (nr_nn_run.py:316-323), the
valid-mask zeroing (closure_forcing.py:670, deviation D2), and the first
step falling back to weight [1] while the AB cache holds one entry
(qg/solver/util.py:38-54) -- are deployment conventions that appear nowhere
in main.tex.  pp_style G7: physics on the canvas, plumbing in the records.

PALETTE (Sanaa restyle 2026-08-25): boxes are UNFILLED -- white interior,
BLACK contour (1.4 pt), BLACK type inside.  The deep-blue fill of the
first version is gone.  What remains of the protocol-figure palette
(pp_genprot_build.py) is the accent orange-red (176,84,33) for headings,
arrows and the recursion line.
No \tfrac and no \left( wrapped around a \frac (CLAUDE rule 9): fractions
are written with plain delimiters.

EVERYTHING IS BOLD (Sanaa, 2026-08-16: headings bigger + bold red, box type
bigger + bold white).  Matplotlib gives mathtext no weight axis -- neither
`fontweight='bold'` nor \boldsymbol touches a `cm`/`dejavuserif` fontset
(measured: identical ink extents) -- so the weight has to come from the
FACES.  mathtext.fontset is therefore 'custom' with DejaVu Serif Bold /
Bold-Italic in every slot: the same family the paper suite already uses for
math (pp_style: mathtext.fontset='dejavuserif'), one weight up.  Plain text
gets the weight from rcParams font.weight, so the measuring pass and the
drawing pass are automatically the same type -- do not pass fontweight at a
call site, or the two will drift apart.
NOTE: mathtext is parsed at DRAW time, so the rc_context must wrap savefig
as well as the text calls (it does).  Setting it only around fig.text()
silently renders the default fontset.

TWO GLYPHS CHANGED WITH THE WEIGHT, both forced, both harmless here:
the indicator \mathbb{1} -> \mathbf{1} (DejaVuSerif-Bold has no U+1D7D9;
matplotlib would have drawn an empty box -- the _GlyphGuard below now makes
that an exception rather than ink), and \mathcal{A} draws as a bold italic
A, since no bold face in the tree carries script capitals.  main.tex uses
neither symbol, so nothing in the text disagrees with the canvas.

SIZES ARE AT THE CEILING THE WIDTH ALLOWS.  The four stage boxes plus three
arrow runs have to fit inside \textwidth; bold type is ~15% wider than the
regular faces at equal size, so the row is the binding constraint.
2026-08-25 state (Sanaa: bigger type, smaller orange arrows, bigger scheme
box; restyle round pushed type up again): head 11.5 / body 12.25 /
recursion 12.25 pt.  Two moves bought the width: (a) heads may OVERHANG
their box by HEAD_OH per side (heads sit above the boxes, so box width
follows the BODY ink) -- this un-binds the LES-state and CNN+SVGP boxes;
(b) the binder is now the AB2CN2 LINE itself, ~483 pt at 12.25, so
SPADX is 10 and body 12.5 does NOT fit (the step box would exceed
\textwidth even at zero padding).  Arrows are deliberately small
(mutation_scale 7.5, lw 1.3; were 11 / 1.9).  The AB2CN2 step box
carries its own larger padding SPADX/SPADY and a 0.92*content width floor
so the scheme's equation breathes.  The layout never shrinks silently:
if the row or the step line stops fitting, the canvas GROWS and build()
prints a FIT warning (a canvas wider than \textwidth is scaled down by
LaTeX, which would silently undo the size Sanaa asked for).

LAYOUT IS MEASURED, NOT GUESSED.  Every box is sized from the rendered ink
extent of the string inside it (`_w` / `_h`, in POINTS), so a string change
resizes its box instead of clipping.  The canvas is laid out in points and
saved at exactly IEEE \textwidth, so the figure prints 1:1 -- an 8 pt symbol
on this canvas is 8 pt on the page.  It is a figure*: the AB2CN2 line alone
is wider than \columnwidth at any legible size.

Run from analysis/paper_plots/:  python pp_rollout_diagram.py
"""
import logging
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
DST = os.path.join(REPO, 'paper', 'sgs_ieee', 'figs', 'rollout_diagram.png')

DPI = 400.0                    # raster density only; geometry is in points
TEXTWIDTH_IN = 7.16            # IEEEtran conference \textwidth

# ------------------------------------------------------- measured ink (RGB)
# Sanaa restyle 2026-08-25: NO fill -- white boxes, black contour, black
# type inside.  The orange accents (heads, arrows, recursion line) stay.
C_FILL = 'white'                                   # box fill (was deep blue)
C_RULE = 'black'                                   # box contour (was blue)
C_ORANGE_255 = (176, 84, 33)                       # the paper's accent red
C_ORANGE = tuple(c / 255. for c in C_ORANGE_255)   # heads + arrows + summary
C_TYPE = 'black'                                   # math inside the boxes
# Headings are the accent, NOT a new red: they sit in the same visual field
# as the arrows, which are this colour in every figure of the suite.  If a
# truer red is wanted, change this ONE line to (178, 24, 24) firebrick --
# but then the arrows read as a second, unexplained warm hue.
C_HEAD = C_ORANGE

FS_BOX, FS_HEAD, FS_SUM, FS_TAG = 14.0, 13.0, 14.0, 10.0
LW_RULE, LW_ARROW = 1.4, 1.3
AR_SCALE = 7.5                 # arrow head size (mutation_scale); was 11
PADX, PADY = 4.5, 8.0          # box interior padding, points
HEAD_OH = 8.0                  # a heading may overhang its box edge by this
                               # much per side: heads sit ABOVE the boxes, so
                               # box width follows the BODY ink; only heads
                               # wider than body+2(PADX+HEAD_OH) widen a box
SPADX, SPADY = 10.0, 11.0      # STEP box interior padding: the scheme's
                               # equation gets extra air (Sanaa 2026-08-25);
                               # SPADX capped by \textwidth: at body 12.25
                               # the AB2CN2 line is ~483 pt of the 503.5
                               # available -- the step box is the row binder
GAP_MIN, GAPY = 9.0, 34.0      # min horizontal arrow run; top row -> step box
SUM_GAP = 16.0                 # step box -> recursion line
MARGIN = 6.0
ROUND = 3.0

# Bold in BOTH alphabets: font.weight for the prose, bold DejaVu Serif faces
# in every mathtext slot for the math (mathtext has no weight axis).
RC = {'text.hinting': 'none', 'font.family': 'serif',
      'font.serif': ['DejaVu Serif'], 'font.weight': 'bold',
      'mathtext.fontset': 'custom', 'mathtext.default': 'it',
      'mathtext.rm': 'DejaVu Serif:bold',
      'mathtext.it': 'DejaVu Serif:italic:bold',
      'mathtext.bf': 'DejaVu Serif:bold',
      'mathtext.cal': 'DejaVu Serif:italic:bold',
      'mathtext.sf': 'DejaVu Sans:bold',
      'mathtext.tt': 'DejaVu Sans Mono'}

# ---------------------------------------------------------------- the loop
# (heading, body).  Bodies are multi-line; each line is measured separately.
STAGES = [
    ('LES state',
     r'$\bar\omega_t$'),
    # 2026-08-25 big-type round: the list is rebalanced across the same
    # number of lines (psi* moved down) so the box stays narrow at 14 pt.
    ('inputs',
     '\n'.join([
         r'$\theta_t=\left[\bar\omega^\ast,\bar u^\ast,\bar v^\ast,'
         r'\right.$',
         r'$\left.\bar\psi^\ast,\mathrm{sdf}^\ast,'
         r'\mathbf{1}_{\Omega_{\rm f}},'
         r'\mathbf{1}_{\Omega_{\rm w}}\right]$',
         r'$(\zeta,\dot\zeta)$'])),
    # Sanaa notation ruling 2026-08-18d: the model tag is SVGP on every
    # canvas, never bare GP -- head and residual symbol together.
    ('CNN $+$ SVGP residual',
     '\n'.join([
         r'$\widehat y_t=\widehat y_{\rm CNN}(\theta_t;\zeta,\dot\zeta)$',
         r'$+\,\widehat r_{\rm SVGP}(\bar\omega_t, \hat y_{\rm CNN})$'])),
    # TWO LINES (Sanaa 2026-08-16, "put Pi=.. in two lines"): the SAME
    # formula -- same symbols, no new operator -- broken at the last
    # product.  Narrowing this box (the widest of the four) is what lets
    # the whole row carry bigger type inside \textwidth.
    # The HEAD wraps too (same words): one-line it is 149 pt at 9.5 pt and
    # would hand the box the very width the body split just freed.
    ('denormalization,\n$\\sigma_{\\rm loc}$ frozen',
     '\n'.join([
         r'$\widehat\Pi_t=\widehat y_t\,\sigma_{\rm loc}(\mathbf{x})\,$',
         r'$U(t)^2/D_\chi^2$'])),
]

STEP_HEAD = (r'AB2CN2 step $\mathcal{A}$, $\widehat\Pi$ in the explicit '
             r'slot')
# 2026-08-25 big-type round: the update WRAPS at the explicit slot -- same
# formula, no new symbols; 14 pt does not fit it on one \textwidth line.
STEP_BODY = '\n'.join([
    r'$(1-\Delta t\,\nu\nabla^2/2)\,\bar\omega_{t+1}='
    r'(1+\Delta t\,\nu\nabla^2/2)\,\bar\omega_t$',
    r'$+\,\Delta t\,[\,\frac{3}{2}(\bar N_t+\widehat\Pi_t)-'
    r'\frac{1}{2}(\bar N_{t-1}+\widehat\Pi_{t-1})\,]$',
    r'$\bar N=-J(\bar\psi,\bar\omega)-U(t)\,\partial_x\bar\omega'
    r'+F_{\rm obs}+F_{\rm sponge}$'])

RETURN_TAG = r'$t\rightarrow t+1$'

# One clause only: the Pi-hat restatement was dropped 2026-08-16 (Sanaa) --
# the denormalization box on the top row already carries that definition.
SUMMARY = (r'Online recursion:  $\bar\omega_{t+1}=\mathcal{A}'
           r'[\,\bar\omega_t,\ \frac{3}{2}(\bar N_t+\widehat\Pi_t)-'
           r'\frac{1}{2}(\bar N_{t-1}+\widehat\Pi_{t-1})\,]$')

# --------------------------------------------------- size-variant rewraps
# Sanaa 2026-08-25 (variant round): four candidate canvases at body 16 /
# 18 / 20 / 22 pt, width pinned at \textwidth -- SAME symbols and words as
# the canonical strings above, only the LINE BREAKS move.  Each block below
# is one of those rewraps; VARIANTS wires them per size.  Nothing here is
# new text (memory rule: no unrequested plot text).
# MEASURED (bold faces, points): the step box never needs rewrapping --
# its widest line is 456 pt at 22 pt body, inside the 483 pt available.
# The wall is the STAGE ROW, and inside it the unbreakable HEAD WORDS:
# 'denormalization,' is 157/176/195 pt at 16.5/18.5/20.5 pt and pins box 4
# (an edge box: its head may not overhang past the canvas), 'LES state'
# likewise pins box 1.  Bodies are rewrapped instead; heads cannot be.
INPUTS_BODY_4 = '\n'.join([          # the 7-plane list across three lines
    r'$\theta_t=\left[\bar\omega^\ast,\bar u^\ast,\right.$',
    r'$\left.\bar v^\ast,\bar\psi^\ast,\mathrm{sdf}^\ast,\right.$',
    r'$\left.\mathbf{1}_{\Omega_{\rm f}},\mathbf{1}_{\Omega_{\rm w}}'
    r'\right]$',
    r'$(\zeta,\dot\zeta)$'])
INPUTS_BODY_5 = '\n'.join([          # ... across four lines (18-22 pt)
    r'$\theta_t=\left[\bar\omega^\ast,\right.$',
    r'$\left.\bar u^\ast,\bar v^\ast,\bar\psi^\ast,\right.$',
    r'$\left.\mathrm{sdf}^\ast,\mathbf{1}_{\Omega_{\rm f}},\right.$',
    r'$\left.\mathbf{1}_{\Omega_{\rm w}}\right]$',
    r'$(\zeta,\dot\zeta)$'])
CNN_HEAD_2 = 'CNN $+$ SVGP\nresidual'
STEP_HEAD_2 = (r'AB2CN2 step $\mathcal{A}$,'
               '\n'
               r'$\widehat\Pi$ in the explicit slot')
CNN_BODY_4 = '\n'.join([             # both calls split at their paren
    r'$\widehat y_t=\widehat y_{\rm CNN}($',
    r'$\theta_t;\zeta,\dot\zeta)$',
    r'$+\,\widehat r_{\rm SVGP}($',
    r'$\bar\omega_t, \hat y_{\rm CNN})$'])
SUMMARY_2 = ('Online recursion:  '
             r'$\bar\omega_{t+1}=$'
             '\n'
             r'$\mathcal{A}[\,\bar\omega_t,\ '
             r'\frac{3}{2}(\bar N_t+\widehat\Pi_t)-'
             r'\frac{1}{2}(\bar N_{t-1}+\widehat\Pi_{t-1})\,]$')


def _stages(inputs_body, cnn_head, cnn_body):
    return [
        (STAGES[0][0], STAGES[0][1]),
        (STAGES[1][0], inputs_body),
        (cnn_head, cnn_body),
        (STAGES[3][0], STAGES[3][1]),
    ]


VARIANTS = {
    16: dict(FS_BOX=16.0, FS_HEAD=14.5, FS_SUM=16.0, FS_TAG=11.0,
             HEAD_OH=10.5,
             STAGES=_stages(INPUTS_BODY_4, CNN_HEAD_2, STAGES[2][1]),
             SUMMARY=SUMMARY_2),
    # 18 keeps the FOUR-line inputs list although the 3-line one would fit
    # the row: the freed width becomes gap, and the gap is what keeps the
    # overhanging 'CNN + SVGP' and 'denormalization,' heads apart.
    18: dict(FS_BOX=18.0, FS_HEAD=16.5, FS_SUM=18.0, FS_TAG=12.0,
             HEAD_OH=10.0,
             STAGES=_stages(INPUTS_BODY_5, CNN_HEAD_2, CNN_BODY_4),
             SUMMARY=SUMMARY_2),
    # 20/22 exceed \textwidth whatever the wrapping (the head words alone
    # outgrow the row) -- so the canvas grows and LaTeX will scale them
    # down; GAP_MIN is raised to keep the overhanging heads apart, and the
    # step head wraps so the return arrows and the t->t+1 tag clear it.
    20: dict(FS_BOX=20.0, FS_HEAD=18.5, FS_SUM=20.0, FS_TAG=13.0,
             HEAD_OH=10.0, PADX=4.0, GAP_MIN=18.0,
             STAGES=_stages(INPUTS_BODY_5, CNN_HEAD_2, CNN_BODY_4),
             STEP_HEAD=STEP_HEAD_2, SUMMARY=SUMMARY_2),
    22: dict(FS_BOX=22.0, FS_HEAD=20.5, FS_SUM=22.0, FS_TAG=14.0,
             HEAD_OH=10.0, PADX=4.0, GAP_MIN=18.0,
             STAGES=_stages(INPUTS_BODY_5, CNN_HEAD_2, CNN_BODY_4),
             STEP_HEAD=STEP_HEAD_2, SUMMARY=SUMMARY_2),
}


class _GlyphGuard(logging.Handler):
    """Turn matplotlib's 'no glyph, substituting a dummy symbol' log line
    into an exception.  A bold face is a SMALLER character set than its
    regular: DejaVuSerif-Bold has no U+1D7D9, so the old \\mathbb{1}
    indicator would have shipped as an empty box (it is drawn \\mathbf{1}
    here for exactly that reason).  Without this guard the next symbol that
    is missing from the bold faces fails the same way, in ink, silently."""

    def emit(self, record):
        msg = record.getMessage()
        if 'does not have a glyph' in msg or 'dummy symbol' in msg:
            raise RuntimeError('missing glyph in the bold mathtext faces: '
                               + msg)


def _ink(txt, fs, **kw):
    """(width, height) of `txt` in POINTS, by rendering it once."""
    f = plt.figure(figsize=(40, 10), dpi=200)
    t = f.text(0.5, 0.5, txt, fontsize=fs, **kw)
    f.canvas.draw()
    bb = t.get_window_extent(f.canvas.get_renderer())
    plt.close(f)
    return bb.width * 72.0 / 200.0, bb.height * 72.0 / 200.0


def _w(txt, fs, **kw):
    return _ink(txt, fs, **kw)[0]


def _h(txt, fs, **kw):
    return _ink(txt, fs, **kw)[1]


def _body_size(body, fs):
    """Box interior for a multi-line body: widest line, and the height of
    the WHOLE block rendered with the same linespacing the draw call uses
    (per-line ink * 1.55 overestimates when a fraction line is tall --
    matplotlib spaces lines by fontsize, not ink)."""
    lines = body.split('\n')
    w = max(_w(s, fs) for s in lines)
    h = _h(body, fs, linespacing=1.55)
    return w, h


def build(cfg=None, dst=None):
    """Render one canvas.  `cfg` (a VARIANTS entry) temporarily overrides
    the module-level layout constants; `dst` overrides the output path.
    No cfg = the canonical figure."""
    saved = {}
    over = dict(cfg or {})
    if dst is not None:
        over['DST'] = dst
    for k, v in over.items():
        saved[k] = globals()[k]
        globals()[k] = v
    try:
        return _build()
    finally:
        globals().update(saved)


def _build():
    guard = _GlyphGuard()
    logging.getLogger('matplotlib').addHandler(guard)
    with matplotlib.rc_context(RC):
        # ---- interiors measured from the ink that has to fit in them -----
        bw, bh = [], []
        for head, body in STAGES:
            w, h = _body_size(body, FS_BOX)
            bw.append(max(w, _w(head, FS_HEAD) - 2 * HEAD_OH) + 2 * PADX)
            bh.append(h + 2 * PADY)
        sw, sh = _body_size(STEP_BODY, FS_BOX)
        step_w = max(sw, _w(STEP_HEAD, FS_HEAD)) + 2 * SPADX
        step_h = sh + 2 * SPADY
        # heads may be MULTI-LINE (the denormalization head wraps since
        # 2026-08-17): the reserved band is the tallest head's measured
        # ink plus the same clearance a one-line head had.
        hl1 = _h('Ag', FS_HEAD)
        head_h = max(_h(h, FS_HEAD)
                     for h in [s for s, _ in STAGES] + [STEP_HEAD]) \
            + 0.9 * hl1
        sum_h = _h(SUMMARY, FS_SUM) * 1.15

        # ---- the canvas is EXACTLY \textwidth; slack becomes arrow run ---
        W = TEXTWIDTH_IN * 72.0
        content = W - 2 * MARGIN
        # NEVER CLIP: both the stage row (boxes + minimum arrow runs) and the
        # AB2CN2 line have to fit; whichever is wider sets the canvas, and a
        # canvas wider than \textwidth is REPORTED, not absorbed silently.
        sum_w = max(_w(s, FS_SUM) for s in SUMMARY.split('\n'))
        need = max(sum(bw) + (len(bw) - 1) * GAP_MIN, step_w, sum_w)
        if need > content:
            W = need + 2 * MARGIN
            content = need
        gap = (content - sum(bw)) / (len(bw) - 1)
        step_w = min(max(step_w, 0.92 * content), content)

        top_y = MARGIN + head_h                       # top edge of stage row
        row_h = max(bh)
        step_y = top_y + row_h + GAPY + head_h
        H = step_y + step_h + SUM_GAP + sum_h + MARGIN

        fig = plt.figure(figsize=(W / 72.0, H / 72.0), dpi=DPI)
        fig.patch.set_facecolor('white')
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)                             # image convention
        ax.axis('off')

        def box(x, y, w, h, head, body, fs):
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h,
                boxstyle='round,pad=0,rounding_size=%.2f' % ROUND,
                facecolor=C_FILL, edgecolor=C_RULE, linewidth=LW_RULE,
                zorder=2, mutation_aspect=1.0))
            ax.text(x + w / 2.0, y - 0.45 * hl1, head, ha='center',
                    va='bottom', fontsize=FS_HEAD, color=C_HEAD,
                    linespacing=1.15, zorder=5)
            ax.text(x + w / 2.0, y + h / 2.0, body, ha='center', va='center',
                    fontsize=fs, color=C_TYPE, linespacing=1.55, zorder=5)

        # ---- the four stages, left to right -------------------------------
        xs = []
        x = MARGIN
        for i, (head, body) in enumerate(STAGES):
            xs.append(x)
            box(x, top_y, bw[i], row_h, head, body, FS_BOX)
            x += bw[i] + gap

        def arrow(p0, p1, rad=0.0):
            ax.add_patch(FancyArrowPatch(
                p0, p1, arrowstyle='-|>', mutation_scale=AR_SCALE,
                connectionstyle='arc3,rad=%.3f' % rad, color=C_ORANGE,
                linewidth=LW_ARROW, shrinkA=0, shrinkB=0, zorder=4,
                joinstyle='miter', capstyle='butt'))

        ymid = top_y + row_h / 2.0
        for i in range(len(STAGES) - 1):
            arrow((xs[i] + bw[i] + 0.18 * gap, ymid),
                  (xs[i + 1] - 0.18 * gap, ymid))

        # ---- down into the step box, and back up to the state -------------
        step_x = MARGIN + (content - step_w) / 2.0
        box(step_x, step_y, step_w, step_h, STEP_HEAD, STEP_BODY, FS_BOX)

        x_last = xs[-1] + bw[-1] / 2.0
        x_first = xs[0] + bw[0] / 2.0
        arrow((x_last, top_y + row_h), (step_x + 0.88 * step_w, step_y),
              rad=-0.30)
        arrow((step_x + 0.12 * step_w, step_y), (x_first, top_y + row_h),
              rad=-0.30)
        ax.text(x_first + 0.30 * (step_x + 0.12 * step_w - x_first),
                step_y - 0.30 * GAPY, RETURN_TAG, ha='center', va='center',
                fontsize=FS_TAG, color=C_ORANGE, zorder=6,
                bbox=dict(boxstyle='square,pad=0.12', facecolor='white',
                          edgecolor='none'))

        # ---- the one-line recursion summary: a HEADING too, same colour ---
        ax.text(W / 2.0, step_y + step_h + SUM_GAP + sum_h / 2.0,
                SUMMARY, ha='center', va='center', fontsize=FS_SUM,
                color=C_HEAD, zorder=5)

        os.makedirs(os.path.dirname(DST), exist_ok=True)
        fig.savefig(DST, dpi=DPI, facecolor='white')   # mathtext parses HERE
        plt.close(fig)
        logging.getLogger('matplotlib').removeHandler(guard)
        print('wrote %s' % DST)
        print('  canvas %.1f x %.1f pt  =  %.2f x %.2f in  (\\textwidth '
              '= %.2f in)' % (W, H, W / 72.0, H / 72.0, TEXTWIDTH_IN))
        print('  stage box widths (pt): '
              + ', '.join('%.0f' % v for v in bw)
              + '   gap %.1f   step box %.0f' % (gap, step_w))
        print('  type: head %.1f pt bold %s, box %.1f pt bold black, '
              'recursion %.1f pt bold' % (FS_HEAD, str(tuple(
                  int(round(255 * c)) for c in C_HEAD)), FS_BOX, FS_SUM))
        slack = TEXTWIDTH_IN * 72.0 - 2 * MARGIN - (
            sum(bw) + (len(bw) - 1) * GAP_MIN)
        if W > TEXTWIDTH_IN * 72.0 + 0.5:
            print('  FIT WARNING: canvas %.1f pt EXCEEDS \\textwidth %.1f pt '
                  '-- the figure will be scaled down in the paper and the '
                  'type will NOT print at the size set here.'
                  % (W, TEXTWIDTH_IN * 72.0))
        else:
            print('  fits \\textwidth 1:1; row slack over the minimum arrow '
                  'runs = %.1f pt' % slack)
        return W, H


if __name__ == '__main__':
    if '--variants' in sys.argv:
        out_dir = os.path.join(HERE, 'out', 'rollout_diagram_variants')
        for size in sorted(VARIANTS):
            build(VARIANTS[size],
                  dst=os.path.join(out_dir,
                                   'rollout_diagram_%d.png' % size))
    else:
        build()
