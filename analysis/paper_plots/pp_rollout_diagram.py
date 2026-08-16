r"""pp_rollout_diagram.py -- the producer of figs/rollout_diagram.png.

WHAT THIS FIGURE IS.  The ONLINE ROLLOUT LOOP: the closed cycle a coupled
LES-CNN(-GP) run executes once per solver step.  Four stages left to right
across the top -- state, inputs, network, denormalisation -- then a single
wide box below carrying the AB2CN2 update, and an arrow back to the state.
A one-line recursion summary sits underneath.  No title (Sanaa, 2026-08-16).

THE MATH IS THE PIPELINE'S, READ OUT OF THE CODE -- not transcribed from
shorthand.  Every symbol traces to a line:

  inputs Xi_t          7 spatial planes.  ml_closure/closure_forcing.py:530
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

PALETTE AND TYPE ARE THIS PAPER'S, MEASURED.  The reference Sanaa sent was
matched in SPIRIT only (row of boxes, return arrow, one-line summary): the
colours here are the ones sampled for the protocol figure in
pp_genprot_build.py -- deep blue (19,74,117) box fill, rule (43,108,163),
accent orange (176,84,33) for headings, arrows and the summary line.
DejaVu Serif with CM mathtext.  No \tfrac and no \left( wrapped around a
\frac (CLAUDE rule 9): fractions are written with plain delimiters.

LAYOUT IS MEASURED, NOT GUESSED.  Every box is sized from the rendered ink
extent of the string inside it (`_w` / `_h`, in POINTS), so a string change
resizes its box instead of clipping.  The canvas is laid out in points and
saved at exactly IEEE \textwidth, so the figure prints 1:1 -- an 8 pt symbol
on this canvas is 8 pt on the page.  It is a figure*: the AB2CN2 line alone
is wider than \columnwidth at any legible size.

Run from analysis/paper_plots/:  python pp_rollout_diagram.py
"""
import os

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
C_FILL = (19 / 255., 74 / 255., 117 / 255.)        # deep blue box fill
C_RULE = (43 / 255., 108 / 255., 163 / 255.)       # blue rule
C_ORANGE = (176 / 255., 84 / 255., 33 / 255.)      # accent: heads + arrows
C_TYPE = 'white'                                   # math inside the boxes

FS_BOX, FS_HEAD, FS_SUM, FS_TAG = 8.0, 7.0, 8.0, 6.6
LW_RULE, LW_ARROW = 0.9, 1.9
PADX, PADY = 9.0, 7.0          # box interior padding, points
GAP_MIN, GAPY = 26.0, 34.0     # min horizontal arrow run; top row -> step box
SUM_GAP = 16.0                 # step box -> recursion line
MARGIN = 6.0
ROUND = 3.0

RC = {'text.hinting': 'none', 'font.family': 'serif',
      'mathtext.fontset': 'cm'}

# ---------------------------------------------------------------- the loop
# (heading, body).  Bodies are multi-line; each line is measured separately.
STAGES = [
    ('LES state',
     r'$\bar\omega_t$'),
    ('inputs',
     '\n'.join([
         r'$\Xi_t=\left[\bar\omega^\ast,\bar u^\ast,\bar v^\ast,'
         r'\bar\psi^\ast,\right.$',
         r'$\left.\mathrm{sdf}^\ast,\mathbb{1}_{\Omega_{\rm f}},'
         r'\mathbb{1}_{\Omega_{\rm w}}\right]$',
         r'$(\zeta,\dot\zeta)$'])),
    ('CNN $+$ GP residual',
     '\n'.join([
         r'$\widehat y_t=\widehat y_{\rm CNN}(\Xi_t;\zeta,\dot\zeta)$',
         r'$+\,\widehat r_{\rm GP}(\Xi_t)$'])),
    (r'denormalization, $\sigma_{\rm loc}$ frozen',
     r'$\widehat\Pi_t=\widehat y_t\,\sigma_{\rm loc}(\mathbf{x})\,'
     r'U(t)^2/D_\chi^2$'),
]

STEP_HEAD = (r'AB2CN2 step $\mathcal{A}$, $\widehat\Pi$ in the explicit '
             r'slot')
STEP_BODY = '\n'.join([
    r'$(1-\Delta t\,\nu\nabla^2/2)\,\bar\omega_{t+1}='
    r'(1+\Delta t\,\nu\nabla^2/2)\,\bar\omega_t+\Delta t\,'
    r'[\,\frac{3}{2}(\bar N_t+\widehat\Pi_t)-'
    r'\frac{1}{2}(\bar N_{t-1}+\widehat\Pi_{t-1})\,]$',
    r'$\bar N=-J(\bar\psi,\bar\omega)-U(t)\,\partial_x\bar\omega'
    r'+F_{\rm obs}+F_{\rm sponge}$'])

RETURN_TAG = r'$t\rightarrow t+1$'

SUMMARY = (r'Online recursion:  $\bar\omega_{t+1}=\mathcal{A}'
           r'[\,\bar\omega_t,\ \frac{3}{2}(\bar N_t+\widehat\Pi_t)-'
           r'\frac{1}{2}(\bar N_{t-1}+\widehat\Pi_{t-1})\,]$,'
           r'$\quad\widehat\Pi_t=\sigma_{\rm loc}(\mathbf{x})\,'
           r'U(t)^2 D_\chi^{-2}\,\widehat y'
           r'(\Xi(\bar\omega_t),\zeta,\dot\zeta)$')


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
    """Box interior for a multi-line body: widest line, stacked height."""
    lines = body.split('\n')
    w = max(_w(s, fs) for s in lines)
    lh = max(_h(s, fs) for s in lines) * 1.55
    return w, lh * len(lines)


def build():
    with matplotlib.rc_context(RC):
        # ---- interiors measured from the ink that has to fit in them -----
        bw, bh = [], []
        for head, body in STAGES:
            w, h = _body_size(body, FS_BOX)
            bw.append(max(w, _w(head, FS_HEAD)) + 2 * PADX)
            bh.append(h + 2 * PADY)
        sw, sh = _body_size(STEP_BODY, FS_BOX)
        step_w = max(sw, _w(STEP_HEAD, FS_HEAD)) + 2 * PADX
        step_h = sh + 2 * PADY
        head_h = _h('Ag', FS_HEAD) * 1.9
        sum_h = _h(SUMMARY, FS_SUM) * 1.15

        # ---- the canvas is EXACTLY \textwidth; slack becomes arrow run ---
        W = TEXTWIDTH_IN * 72.0
        content = W - 2 * MARGIN
        need = sum(bw) + (len(bw) - 1) * GAP_MIN
        if need > content:                     # never clip: grow the canvas
            W = need + 2 * MARGIN
            content = need
        gap = (content - sum(bw)) / (len(bw) - 1)
        step_w = min(max(step_w, 0.72 * content), content)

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
            ax.text(x + w / 2.0, y - 0.30 * head_h, head, ha='center',
                    va='bottom', fontsize=FS_HEAD, color=C_ORANGE, zorder=5)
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
                p0, p1, arrowstyle='-|>', mutation_scale=11,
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

        # ---- the one-line recursion summary -------------------------------
        ax.text(W / 2.0, step_y + step_h + SUM_GAP + sum_h / 2.0,
                SUMMARY, ha='center', va='center', fontsize=FS_SUM,
                color=C_ORANGE, zorder=5)

        fig.savefig(DST, dpi=DPI, facecolor='white')
        plt.close(fig)
        print('wrote %s' % DST)
        print('  canvas %.1f x %.1f pt  =  %.2f x %.2f in  (\\textwidth '
              '= %.2f in)' % (W, H, W / 72.0, H / 72.0, TEXTWIDTH_IN))
        print('  stage box widths (pt): '
              + ', '.join('%.0f' % v for v in bw)
              + '   gap %.1f   step box %.0f' % (gap, step_w))
        return W, H


if __name__ == '__main__':
    build()
