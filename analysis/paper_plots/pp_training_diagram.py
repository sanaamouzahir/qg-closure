r"""pp_training_diagram.py -- the producer of figs/training_diagram.png.

WHAT THIS FIGURE IS.  The OFFLINE TRAINING CHAIN, the sibling of
pp_rollout_diagram.py (which draws the ONLINE loop).  Four stages left to
right across the top -- fDNS inputs, CNN+FiLM, the CNN residual, the SVGP
feature vector -- then a single wide box below carrying the SVGP fit
(marginalized posterior + ELBO protocol), and one summary line underneath
with the trained prediction and its dimensionalization.  No title, exactly
as the rollout canvas (Sanaa, 2026-08-16).

The visual grammar is CLONED from pp_rollout_diagram.py, deliberately, so
the two canvases read as one pair in the talk: unfilled boxes, black 1.4 pt
contour, black type inside, accent orange-red (176,84,33) for headings,
arrows and the summary line; bold DejaVu Serif in both alphabets; every box
sized from MEASURED ink; the canvas pinned at IEEE \textwidth so the figure
prints 1:1.  The constants below are copies, not imports, for the same
reason the rollout producer keeps its own: a size change on one canvas must
never silently move the other.

THE MATH IS THE PAPER'S, READ OUT OF Sec. "Neural Closure Model and
Training" and its architecture table -- not transcribed from shorthand.
Every symbol traces to an equation:

  theta_t              Eq. (inputs) + Sec. "Inputs and Normalization": four
                       filtered flow channels nondimensionalized with U(t)
                       and D_chi (omega* = omega D_chi/U, u* = u/U,
                       v* = v/U, psi* = psi/(U D_chi)), the clipped sdf*
                       of Eq. (sdf), and the two region indicators
                       1_{Omega_f} (formation) and 1_{Omega_w} (near wake)
                       = SEVEN spatial input channels.
  (zeta, zeta_dot)     Eq. (conditioning): zeta = (U(t)-Ubar)/(a_U Ubar),
                       zeta_dot its T_shed-averaged derivative.  FiLM maps
                       the pair to channel-wise (gamma, beta) after each
                       conv block.  Drawn as conditioning, NOT as a plane:
                       it has no spatial extent.
  y = Pi*/sigma_loc    Eq. (target_norm): Pi* = Pi D_chi^2/U(t)^2 then
                       divided by the FROZEN piecewise-linear sigma_loc of
                       Eq. (sigloc) (3 regions x 24 xi-bins, fitted once on
                       the training split).  This is the CNN's target.
  L                    Eq. (loss): standardized MSE over the retained
                       training pixels P.  The population is named ON THE
                       CANVAS (x in P) -- the lessons registry L001 rule:
                       a quantity without its population is not a quantity.
  r = y - y_CNN        Eq. (gp_residual) line 1: the SVGP's target.
  phi in R^13          Sec. "Training Procedure": four frame-level spectral
                       statistics + six short-window statistics in the
                       pixel's wall-distance region (mean, sd, skewness,
                       kurtosis of omega_bar; sd of u_bar and v_bar) = ten
                       flow statistics, together with y_CNN, sdf* and the
                       region coordinate xi.
  the SVGP box         Eq. (svgp_marginal): r_SVGP,i = c + k_i^T K_ZZ^-1 m
                       and s_i^2 = k_ii - k_i^T K_ZZ^-1 (K_ZZ - S)
                       K_ZZ^-1 k_i, with sigma_SVGP,i^2 = s_i^2 +
                       sigma_n^2(phi_i) and sigma_n^2 a frozen 3x24
                       (region, xi-bin) table.  M = 1020 inducing variables,
                       q(u) = N(m, S) full-rank Cholesky.  The head carries
                       the PROTOCOL from the architecture table: variational
                       ELBO, CNN frozen, only (Z, m, S) and the constant
                       mean c trained.
  the summary line     Eq. (gp_residual) lines 2-3: y_hat = y_CNN + r_SVGP
                       and Pi_hat = y_hat sigma_loc(x) U(t)^2/D_chi^2 --
                       the same dimensionalization the rollout canvas draws
                       in its denormalization box, written here as the END
                       of the training chain.

NOTATION RULES (binding, Sanaa): variance is sigma^2, never v or nu; the
model is SVGP or CNN-SVGP, never a bare GP; no beta anywhere on this canvas
(the FiLM shift is called out only as "FiLM" -- its (gamma, beta) pair would
collide with the QG beta of the sibling track, so it stays in the text).
Symbols are written exactly as the paper renders them: y_CNN and r_SVGP
carry NO hat (they are defined quantities), the hat sits on y_hat and Pi_hat.

NOT ON THE CANVAS, ON PURPOSE.  Optimizer settings, epoch counts, crop
sampling, the GPyTorch implementation note -- all of that is the
architecture table's job, and a diagram that repeats a table is a worse
diagram.  pp_style G7: physics on the canvas, the settings in the table.

WHY A GLYPH GUARD.  A bold face is a SMALLER character set than its regular.
Everything drawn here was checked against the bold DejaVu Serif tree before
it was written (mathbb R, \top, \mathcal, \sum, \frac, the dotted zeta all
resolve); the guard turns the NEXT missing glyph into an exception instead
of an empty box shipped in ink.  mathtext is parsed at DRAW time, so the
rc_context wraps savefig as well as the text calls.

SIZES.  Canonical canvas: head 11.5 / body 12.25 / summary 12.25 pt, the
rollout's numbers, so the two figures set identical type in the paper.
Slide variants at body 16 / 18 / 20 / 22 pt follow the rollout's discipline:
SAME symbols and words, only the LINE BREAKS move.  As on the rollout
canvas, 18 pt is the last size that still fits \textwidth; 20 and 22 grow
the canvas and print a FIT warning (LaTeX would scale them down, silently
undoing the size that was asked for) -- they exist for slides, where the
canvas is placed at whatever width the slide gives it.

Run from analysis/paper_plots/:  python pp_training_diagram.py
                                 python pp_training_diagram.py --variants
"""
import logging
import os
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch   # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
OUT = os.path.join(HERE, 'out')
DST = os.path.join(OUT, 'training_diagram.png')
# the paper copy, alongside the rollout diagram it pairs with
PAPER_DST = os.path.join(REPO, 'paper', 'sgs_ieee', 'figs',
                         'training_diagram.png')

DPI = 400.0                    # raster density only; geometry is in points
TEXTWIDTH_IN = 7.16            # IEEEtran conference \textwidth

# ------------------------------------------------------- measured ink (RGB)
# Identical palette to pp_rollout_diagram.py (Sanaa restyle 2026-08-25):
# NO fill -- white boxes, black contour, black type inside; the accent
# orange-red carries the heads, the arrows and the summary line.
C_FILL = 'white'
C_RULE = 'black'
C_ORANGE_255 = (176, 84, 33)
C_ORANGE = tuple(c / 255. for c in C_ORANGE_255)
C_TYPE = 'black'
C_HEAD = C_ORANGE

FS_BOX, FS_HEAD, FS_SUM = 12.25, 11.5, 12.25
LW_RULE, LW_ARROW = 1.4, 1.3
AR_SCALE = 7.5                 # arrow head size (mutation_scale)
PADX, PADY = 4.5, 8.0          # box interior padding, points
HEAD_OH = 8.0                  # a heading may overhang its box edge by this
                               # much per side (heads sit ABOVE the boxes,
                               # so box width follows the BODY ink)
SPADX, SPADY = 10.0, 11.0      # STEP box interior padding: the SVGP
                               # posterior gets extra air
GAP_MIN, GAPY = 9.0, 50.0      # min horizontal arrow run; top row -> SVGP
                               # box.  DEEPER than the rollout's 34: the two
                               # feeds here descend across most of the
                               # canvas width, and the drop is what sets
                               # how far ABOVE the SVGP head they pass at
                               # the head's left edge (9 pt at GAPY 40,
                               # ~17 pt at 50 -- measured, not guessed).
LINESP = 1.90                  # body linespacing.  HIGHER than the rollout's
                               # 1.55 because this canvas carries a DISPLAY
                               # fraction over a limit-bearing sum (the loss,
                               # Eq. (loss)): matplotlib spaces lines by
                               # FONTSIZE, not by ink, so at 1.55 the sum's
                               # under-limit collides with the line beneath
                               # and the fraction with the line above
                               # (observed in the first render).  The same
                               # value is used to MEASURE and to DRAW, so the
                               # boxes grow with it.
SUM_GAP = 22.0                 # SVGP box -> summary line (the down arrow
                               # lives in this band, so it is wider than the
                               # rollout's 16)
MARGIN = 6.0
ROUND = 3.0
# Curvature of the two feeds into the SVGP box.  arc3 bows the path
# PERPENDICULAR to its chord -- control point = midpoint + rad*(dy,-dx) --
# so the SIGN's meaning depends on which way the feed runs, and it is the
# opposite of the obvious guess for these two:
#   residual feed  (runs right-to-left): rad < 0 lifts it AWAY from the
#                  SVGP head, toward the stage row.  More negative = more
#                  head clearance (measured at body 16: 11.7 pt at -0.045,
#                  18.7 pt at -0.10) but less clearance under box 3, which
#                  is the tighter of the two: at -0.08 the arc clips box 3
#                  on the canonical canvas and at body 16 (the check says
#                  so).  -0.06 is the last value clear on all five sizes.
#   phi feed       (runs left-to-right): rad < 0 pushes it OUT to the right,
#                  away from the boxes above it.
# Both arcs are sampled at every build and tested against every box on the
# canvas plus the head's ink -- see the clearance check in _build.
RAD_RES, RAD_PHI = -0.06, -0.16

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

# ------------------------------------------------------------- the chain
# (heading, body).  Bodies are multi-line; each line is measured separately.
STAGES = [
    # 1. what comes off the fDNS: seven planes, the FiLM pair, the target.
    # The 7-plane list runs across THREE lines rather than two: the loss in
    # box 2 wants to stay on ONE line (a display fraction over a
    # limit-bearing sum is already two lines tall -- breaking it as well
    # stacks three tall constructs and they collide), and at 136 pt that
    # loss line makes box 2 the widest of the row.  Narrowing box 1 from
    # 129 to 99 pt is what buys the row that width back inside \textwidth.
    ('fDNS inputs',
     '\n'.join([
         r'$\theta_t=\left[\bar\omega^\ast,\bar u^\ast,\right.$',
         r'$\left.\bar v^\ast,\bar\psi^\ast,\mathrm{sdf}^\ast,\right.$',
         r'$\left.\mathbf{1}_{\Omega_{\rm f}},\mathbf{1}_{\Omega_{\rm w}}'
         r'\right]$',
         r'$(\zeta,\dot\zeta)$',
         r'$y=\Pi^\ast/\sigma_{\rm loc}$'])),
    # 2. the deterministic leg and the loss it minimizes.  The population
    #    P is written INTO the sum (lessons L001: a quantity carries its
    #    population).
    ('CNN $+$ FiLM',
     '\n'.join([
         r'$y_{\rm CNN}(\theta_t;\zeta,\dot\zeta)$',
         r'$\mathcal{L}=\frac{1}{|\mathcal{P}|}'
         r'\sum_{\mathbf{x}\in\mathcal{P}}[\,y_{\rm CNN}-y\,]^2$'])),
    # 3. the hand-off: the CNN's residual IS the SVGP's target.
    ('CNN residual',
     r'$r=y-y_{\rm CNN}$'),
    # 4. the SVGP feature vector.
    ('SVGP inputs',
     '\n'.join([
         r'$\phi\in\mathbb{R}^{13}$:',
         r'10 flow statistics,',
         r'$y_{\rm CNN},\ \mathrm{sdf}^\ast,\ \xi$'])),
]

# The head is SHORT on purpose.  A head as wide as the box leaves the two
# feed arrows nowhere to land: they have to cross the head band to reach the
# box top, and at full width every landing x is inside the head's ink (that
# is exactly what the first render did).  The training PROTOCOL therefore
# sits in the body's last line, where it also reads better -- it is a
# statement about the fit, like the two lines above it.
STEP_HEAD = 'SVGP closes the residual'
STEP_BODY = '\n'.join([
    r'$r_{{\rm SVGP},i}=c+\mathbf{k}_i^\top\mathbf{K}_{ZZ}^{-1}\mathbf{m}$,'
    r'$\qquad q(\mathbf{u})=\mathcal{N}(\mathbf{m},\mathbf{S})$, $M=1020$',
    r'$s_i^2=k_{ii}-\mathbf{k}_i^\top\mathbf{K}_{ZZ}^{-1}'
    r'(\mathbf{K}_{ZZ}-\mathbf{S})\mathbf{K}_{ZZ}^{-1}\mathbf{k}_i$,'
    r'$\qquad\sigma_{{\rm SVGP},i}^2=s_i^2+\sigma_n^2(\phi_i)$',
    r'ELBO, CNN frozen; only $(\mathbf{Z},\mathbf{m},\mathbf{S})$ and the'
    r' constant mean $c$ trained'])

SUMMARY = (r'Trained prediction:  $\widehat y=y_{\rm CNN}+r_{\rm SVGP}$,'
           r'$\quad\widehat\Pi=\widehat y\,\sigma_{\rm loc}(\mathbf{x})\,'
           r'U(t)^2/D_\chi^2$')

# --------------------------------------------------- size-variant rewraps
# Same discipline as the rollout producer: SAME symbols and words, only the
# LINE BREAKS move.  Nothing below is new text (memory rule: no unrequested
# plot text).  The wall is the STAGE ROW and, inside it, the unbreakable
# HEAD WORDS -- 'fDNS inputs' pins box 1 and 'SVGP inputs' pins box 4 (both
# are edge boxes, whose heads may not overhang past the canvas); bodies get
# rewrapped instead, heads get split at a word boundary where they have one.
INPUTS_BODY_5 = '\n'.join([          # the 7-plane list across four lines
    r'$\theta_t=\left[\bar\omega^\ast,\right.$',
    r'$\left.\bar u^\ast,\bar v^\ast,\bar\psi^\ast,\right.$',
    r'$\left.\mathrm{sdf}^\ast,\mathbf{1}_{\Omega_{\rm f}},\right.$',
    r'$\left.\mathbf{1}_{\Omega_{\rm w}}\right]$',
    r'$(\zeta,\dot\zeta)$',
    r'$y=\Pi^\ast/\sigma_{\rm loc}$'])
INPUTS_BODY_6 = '\n'.join([          # ... two planes per line (18-22 pt)
    r'$\theta_t=\left[\bar\omega^\ast,\right.$',
    r'$\left.\bar u^\ast,\bar v^\ast,\right.$',
    r'$\left.\bar\psi^\ast,\mathrm{sdf}^\ast,\right.$',
    r'$\left.\mathbf{1}_{\Omega_{\rm f}},\mathbf{1}_{\Omega_{\rm w}}'
    r'\right]$',
    r'$(\zeta,\dot\zeta)$',
    r'$y=\Pi^\ast/\sigma_{\rm loc}$'])
CNN_BODY_3 = '\n'.join([             # the loss splits before its bracket
    r'$y_{\rm CNN}(\theta_t;\zeta,\dot\zeta)$',
    r'$\mathcal{L}=\frac{1}{|\mathcal{P}|}'
    r'\sum_{\mathbf{x}\in\mathcal{P}}$',
    r'$[\,y_{\rm CNN}-y\,]^2$'])
CNN_BODY_4 = '\n'.join([             # ... and the CNN call at its semicolon
    # NOT at the opening paren: '$y_{\rm CNN}($' alone on a line leaves a
    # dangling delimiter, which reads as a typesetting fault rather than a
    # wrap.  The semicolon already separates inputs from conditioning.
    r'$y_{\rm CNN}(\theta_t;$',
    r'$\zeta,\dot\zeta)$',
    r'$\mathcal{L}=\frac{1}{|\mathcal{P}|}'
    r'\sum_{\mathbf{x}\in\mathcal{P}}$',
    r'$[\,y_{\rm CNN}-y\,]^2$'])
CNN_HEAD_2 = 'CNN $+$\nFiLM'
PHI_BODY_4 = '\n'.join([             # the feature list one item per line
    r'$\phi\in\mathbb{R}^{13}$:',
    r'10 flow',
    r'statistics,',
    r'$y_{\rm CNN},\ \mathrm{sdf}^\ast,\ \xi$'])
PHI_BODY_5 = '\n'.join([             # ... and the last three split in two
    r'$\phi\in\mathbb{R}^{13}$:',
    r'10 flow',
    r'statistics,',
    r'$y_{\rm CNN},$',
    r'$\mathrm{sdf}^\ast,\ \xi$'])
# The SVGP box: at big type the two posterior lines and the two protocol
# clauses no longer share a line -- the SAME four statements, one per line.
STEP_BODY_4 = '\n'.join([
    r'$r_{{\rm SVGP},i}=c+\mathbf{k}_i^\top\mathbf{K}_{ZZ}^{-1}\mathbf{m}$,'
    r'$\quad q(\mathbf{u})=\mathcal{N}(\mathbf{m},\mathbf{S})$, $M=1020$',
    r'$s_i^2=k_{ii}-\mathbf{k}_i^\top\mathbf{K}_{ZZ}^{-1}'
    r'(\mathbf{K}_{ZZ}-\mathbf{S})\mathbf{K}_{ZZ}^{-1}\mathbf{k}_i$',
    r'$\sigma_{{\rm SVGP},i}^2=s_i^2+\sigma_n^2(\phi_i)$',
    r'ELBO, CNN frozen; only $(\mathbf{Z},\mathbf{m},\mathbf{S})$ and the'
    r' constant mean $c$ trained'])
# MEASURED, and the reason the wraps go where they do: at body 12.25 pt the
# protocol clause is 453 pt of ink, the widest line in the box -- wider than
# the s_i^2 equation (363) and the posterior line (336).  It is therefore
# the FIRST line to break as the type grows (at 16 pt it alone would need
# 592 of the 483.5 pt a \textwidth box has inside its padding).
STEP_BODY_5 = '\n'.join([            # ... the protocol clause breaks first
    r'$r_{{\rm SVGP},i}=c+\mathbf{k}_i^\top\mathbf{K}_{ZZ}^{-1}\mathbf{m}$,'
    r'$\quad q(\mathbf{u})=\mathcal{N}(\mathbf{m},\mathbf{S})$, $M=1020$',
    r'$s_i^2=k_{ii}-\mathbf{k}_i^\top\mathbf{K}_{ZZ}^{-1}'
    r'(\mathbf{K}_{ZZ}-\mathbf{S})\mathbf{K}_{ZZ}^{-1}\mathbf{k}_i$',
    r'$\sigma_{{\rm SVGP},i}^2=s_i^2+\sigma_n^2(\phi_i)$',
    r'ELBO, CNN frozen; only $(\mathbf{Z},\mathbf{m},\mathbf{S})$',
    r'and the constant mean $c$ trained'])
STEP_BODY_7 = '\n'.join([            # ... and every statement stands alone
    r'$r_{{\rm SVGP},i}=c+\mathbf{k}_i^\top\mathbf{K}_{ZZ}^{-1}\mathbf{m}$,',
    r'$q(\mathbf{u})=\mathcal{N}(\mathbf{m},\mathbf{S})$, $M=1020$',
    r'$s_i^2=k_{ii}-\mathbf{k}_i^\top\mathbf{K}_{ZZ}^{-1}$',
    r'$(\mathbf{K}_{ZZ}-\mathbf{S})\mathbf{K}_{ZZ}^{-1}\mathbf{k}_i$',
    r'$\sigma_{{\rm SVGP},i}^2=s_i^2+\sigma_n^2(\phi_i)$',
    r'ELBO, CNN frozen; only $(\mathbf{Z},\mathbf{m},\mathbf{S})$',
    r'and the constant mean $c$ trained'])
SUMMARY_2 = ('Trained prediction:  '
             r'$\widehat y=y_{\rm CNN}+r_{\rm SVGP}$,'
             '\n'
             r'$\widehat\Pi=\widehat y\,\sigma_{\rm loc}(\mathbf{x})\,'
             r'U(t)^2/D_\chi^2$')


RES_HEAD_2 = 'CNN\nresidual'
PHI_HEAD_2 = 'SVGP\ninputs'


def _stages(inputs_body, cnn_head, cnn_body, phi_body,
            res_head=None, phi_head=None):
    return [
        (STAGES[0][0], inputs_body),
        (cnn_head, cnn_body),
        (res_head or STAGES[2][0], STAGES[2][1]),
        (phi_head or STAGES[3][0], phi_body),
    ]


# 16 and 18 still fit \textwidth 1:1; 20 and 22 do not, whatever the
# wrapping (MEASURED: at 20 pt the four stage bodies alone are 514 pt of the
# 449.5 the row has left once GAP_MIN is raised).  Same ceiling as the
# rollout canvas, for the same reason -- the stage row, not the wide box.
VARIANTS = {
    16: dict(FS_BOX=16.0, FS_HEAD=14.5, FS_SUM=16.0, HEAD_OH=10.5,
             STAGES=_stages(INPUTS_BODY_5, STAGES[1][0], CNN_BODY_3,
                            PHI_BODY_4),
             STEP_BODY=STEP_BODY_5, SUMMARY=SUMMARY_2),
    # 18 is the last size that fits, and it takes three moves: the plane
    # list goes to two planes per line, PADX drops to 3.5, and the two heads
    # that OVERHANG their boxes wrap.  At gap 11 with one-line heads, 'CNN
    # residual' and 'SVGP inputs' ended 4 pt apart and read as one phrase
    # (rendered).  Wrapping a head is what un-binds the row: a box's width
    # follows its BODY, so only the head overhang eats the gap.
    18: dict(FS_BOX=18.0, FS_HEAD=16.5, FS_SUM=18.0, HEAD_OH=10.0,
             PADX=3.5, GAP_MIN=16.0,
             STAGES=_stages(INPUTS_BODY_6, CNN_HEAD_2, CNN_BODY_4,
                            PHI_BODY_5, RES_HEAD_2, PHI_HEAD_2),
             STEP_BODY=STEP_BODY_7, SUMMARY=SUMMARY_2),
    20: dict(FS_BOX=20.0, FS_HEAD=18.5, FS_SUM=20.0, HEAD_OH=10.0, PADX=4.0,
             GAP_MIN=18.0,
             STAGES=_stages(INPUTS_BODY_6, CNN_HEAD_2, CNN_BODY_4,
                            PHI_BODY_5, RES_HEAD_2, PHI_HEAD_2),
             STEP_BODY=STEP_BODY_7, SUMMARY=SUMMARY_2),
    22: dict(FS_BOX=22.0, FS_HEAD=20.5, FS_SUM=22.0, HEAD_OH=10.0, PADX=4.0,
             GAP_MIN=18.0,
             STAGES=_stages(INPUTS_BODY_6, CNN_HEAD_2, CNN_BODY_4,
                            PHI_BODY_5, RES_HEAD_2, PHI_HEAD_2),
             STEP_BODY=STEP_BODY_7, SUMMARY=SUMMARY_2),
}


class _GlyphGuard(logging.Handler):
    """Turn matplotlib's 'no glyph, substituting a dummy symbol' log line
    into an exception.  A bold face is a SMALLER character set than its
    regular (DejaVuSerif-Bold has no U+1D7D9, which is why the indicator is
    drawn \\mathbf{1} and not \\mathbb{1}).  Without this guard the next
    symbol missing from the bold faces ships as an empty box, in ink,
    silently."""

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
    (per-line ink * LINESP overestimates when a fraction line is tall --
    matplotlib spaces lines by fontsize, not ink)."""
    lines = body.split('\n')
    w = max(_w(s, fs) for s in lines)
    h = _h(body, fs, linespacing=LINESP)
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
        # heads may be MULTI-LINE: the reserved band is the tallest head's
        # measured ink plus the clearance a one-line head had.
        hl1 = _h('Ag', FS_HEAD)
        head_h = max(_h(h, FS_HEAD)
                     for h in [s for s, _ in STAGES] + [STEP_HEAD]) \
            + 0.9 * hl1
        sum_h = _h(SUMMARY, FS_SUM) * 1.15

        # ---- the canvas is EXACTLY \textwidth; slack becomes arrow run ---
        W = TEXTWIDTH_IN * 72.0
        content = W - 2 * MARGIN
        # NEVER CLIP: the stage row (boxes + minimum arrow runs), the SVGP
        # box and the summary line all have to fit; whichever is wider sets
        # the canvas, and a canvas wider than \textwidth is REPORTED, not
        # absorbed silently.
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
                    fontsize=fs, color=C_TYPE, linespacing=LINESP, zorder=5)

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

        # ---- down into the SVGP box ---------------------------------------
        # UNLIKE the rollout canvas there is no return arc: training is a
        # chain, not a loop.  Two feeds enter the box, and they are the two
        # halves of a supervised fit -- the TARGET r from the residual box
        # and the FEATURES phi from the input box.  Both are unlabelled by
        # rule (no unrequested plot text): the boxes they leave already
        # name what travels.
        step_x = MARGIN + (content - step_w) / 2.0
        box(step_x, step_y, step_w, step_h, STEP_HEAD, STEP_BODY, FS_BOX)

        # The feeds land on the box's TOP EDGE, near its two corners.  They
        # must NOT land on the side edges: an arc ending on a side edge
        # below the top crosses the top edge first and then runs through the
        # box INTERIOR, straight over the posterior equations (rendered, and
        # rejected).  The corners are also the only top-edge x that a
        # centred head leaves free -- checked geometrically below.
        #
        # rad SIGN: the axis is y-inverted (image convention), so POSITIVE
        # rad bulges the arc UPWARD, into the stage row.  Both feeds take a
        # NEGATIVE rad so they sag away from the boxes they pass, and the
        # curvature is SMALL: a long feed with a big rad arrives nearly
        # horizontal, i.e. along the head band instead of across it.
        x_res = xs[2] + bw[2] / 2.0
        x_phi = xs[3] + bw[3] / 2.0
        p_res = ((x_res, top_y + row_h), (step_x + 0.08 * step_w, step_y))
        p_phi = ((x_phi, top_y + row_h), (step_x + 0.92 * step_w, step_y))
        arrow(p_res[0], p_res[1], rad=RAD_RES)
        arrow(p_phi[0], p_phi[1], rad=RAD_PHI)

        # GEOMETRIC clearance check, on the ARC THAT IS ACTUALLY DRAWN, not
        # on the chord: sample the quadratic Bezier arc3 constructs (control
        # point = midpoint + rad*(dy,-dx), matplotlib's own formula) and
        # test every sample against every obstacle -- the four stage boxes
        # and the SVGP head's ink.  Both failures this layout actually hit
        # are in that set: a feed crossing a full-width head (the head is
        # short for exactly this reason) and a feed clipping the CNN box it
        # passes beneath.
        hw = max(_w(s, FS_HEAD) for s in STEP_HEAD.split('\n')) / 2.0
        hh = _h(STEP_HEAD, FS_HEAD, linespacing=1.15)
        c_step = step_x + step_w / 2.0
        hy1 = step_y - 0.45 * hl1                  # head baseline (va=bottom)
        PAD = 2.0
        obstacles = [('the SVGP head',
                      (c_step - hw - PAD, hy1 - hh - PAD,
                       c_step + hw + PAD, hy1 + PAD))]
        for i in range(len(STAGES)):
            obstacles.append(('stage box %d' % (i + 1),
                              (xs[i] - PAD, top_y - PAD,
                               xs[i] + bw[i] + PAD, top_y + row_h + PAD)))
        for nm, (p0, p1), rad in (('residual', p_res, RAD_RES),
                                  ('phi', p_phi, RAD_PHI)):
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            cx = 0.5 * (p0[0] + p1[0]) + rad * dy
            cy = 0.5 * (p0[1] + p1[1]) - rad * dx
            # Sampling starts at t=0.05, not 0: the tail SITS ON the source
            # box's bottom edge by construction, so the first samples are
            # inside the 2 pt pad and would flag every build.  At 5% of the
            # chord the arrow is ~4 pt clear of that edge, well past the pad.
            pts = []
            for k in range(10, 200):
                t = k / 200.0
                u = 1.0 - t
                pts.append((u * u * p0[0] + 2 * u * t * cx + t * t * p1[0],
                            u * u * p0[1] + 2 * u * t * cy + t * t * p1[1]))
            for what, bx in obstacles:
                n = sum(1 for px, py in pts
                        if bx[0] <= px <= bx[2] and bx[1] <= py <= bx[3])
                if n:
                    print('  LAYOUT WARNING: the %s feed runs through %s '
                          '(x %.1f..%.1f, y %.1f..%.1f pt) at %d of %d '
                          'sampled points -- change its rad or its landing '
                          'point.'
                          % (nm, what, bx[0], bx[2], bx[1], bx[3], n,
                             len(pts)))

        # ---- out of the box into the trained prediction -------------------
        sum_y = step_y + step_h + SUM_GAP + sum_h / 2.0
        arrow((step_x + step_w / 2.0, step_y + step_h),
              (step_x + step_w / 2.0, step_y + step_h + 0.62 * SUM_GAP))
        ax.text(W / 2.0, sum_y, SUMMARY, ha='center', va='center',
                fontsize=FS_SUM, color=C_HEAD, zorder=5)

        os.makedirs(os.path.dirname(DST), exist_ok=True)
        fig.savefig(DST, dpi=DPI, facecolor='white')   # mathtext parses HERE
        plt.close(fig)
        logging.getLogger('matplotlib').removeHandler(guard)
        print('wrote %s' % DST)
        print('  canvas %.1f x %.1f pt  =  %.2f x %.2f in  (\\textwidth '
              '= %.2f in)' % (W, H, W / 72.0, H / 72.0, TEXTWIDTH_IN))
        print('  stage box widths (pt): '
              + ', '.join('%.0f' % v for v in bw)
              + '   gap %.1f   SVGP box %.0f' % (gap, step_w))
        print('  type: head %.1f pt bold %s, box %.1f pt bold black, '
              'summary %.1f pt bold' % (FS_HEAD, str(tuple(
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
        out_dir = os.path.join(OUT, 'training_diagram_variants')
        for size in sorted(VARIANTS):
            build(VARIANTS[size],
                  dst=os.path.join(out_dir,
                                   'training_diagram_%d.png' % size))
    else:
        build()
        os.makedirs(os.path.dirname(PAPER_DST), exist_ok=True)
        shutil.copyfile(DST, PAPER_DST)
        print('  copied to %s' % PAPER_DST)
