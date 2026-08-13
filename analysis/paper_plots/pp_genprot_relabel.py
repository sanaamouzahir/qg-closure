r"""pp_genprot_relabel.py -- the producer of figs/generalisation_protocol.png.

WHY THIS EXISTS.  generalisation_protocol.png was uploaded as a finished
PNG (commit 8420d08 "Add files via upload", then copied into figs/ by
cbece74); no drawing script for it exists anywhere in the repo or in the
staging scratchpad.  Sanaa's 2026-08-13 pass asked for three text edits on
that canvas.  Redrawing the figure from scratch would have changed every
pixel of a figure nobody asked to restyle, so the edits are applied as
RASTER SURGERY on the pristine upload instead: only the glyphs named below
are repainted, everything else is byte-identical to the upload.

The pristine upload is still in the repo at docs/IEEE_reference_papers/
generalisation_protocol_.png and is this script's INPUT, so the script is
idempotent and auditable -- it never reads its own output.  The input hash
is asserted, so an upstream change to the upload stops the run rather than
producing a silently wrong overlay.

THE EDITS (Sanaa 2026-08-13)
  * every Re(t) becomes U(t): the TRAIN-box subtitle, the two x-axis
    family labels Re^(1)(t) / Re^(5)(t), and the second line of the
    "new modulation" column label.
  * "(optional stress test)" is deleted from the third legend entry.
  * "Re > Re_max" and "Re in [Re_min, Re_max]" are LEFT ALONE -- those are
    Reynolds-number RANGE statements, not the modulation signal.

HOW THE REPLACEMENTS MATCH THE ORIGINAL TYPE.  The upload's PNG metadata
names Matplotlib 3.10.8 at 220 dpi and the glyphs are Computer Modern, so
each replacement is rendered with mathtext fontset 'cm' at 220 dpi and the
font size is SOLVED, not guessed: a coarse-to-fine search on the size that
reproduces the measured ink bbox of the string being replaced (errors below
2.5% on width and height for all four).  A rendered 'Re(t)' at the solved
size was overlaid on the original before any pixel was written -- same
face, same weight, same colour.

Placement: the replacement is centred horizontally on the old bbox and
TOP-aligned with it.  Top alignment is exact here because both the old and
the new string are bounded above and below by the same parentheses (and,
for the indexed labels, by the same superscript), so equal tops imply
equal baselines.

Safety: before erasing, the one-pixel ring around each erase box is
asserted to be pure background, which is what proves the box contains the
target glyphs and nothing else -- no gridline, no neighbouring word.

Run from analysis/paper_plots/:  python pp_genprot_relabel.py
"""
import hashlib
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                 # noqa: E402
from PIL import Image                                           # noqa: E402

plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.family'] = 'serif'
DPI = 220                              # the upload's own dpi

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
SRC = os.path.join(REPO, 'docs', 'IEEE_reference_papers',
                   'generalisation_protocol_.png')
DST = os.path.join(REPO, 'paper', 'sgs_ieee', 'figs',
                   'generalisation_protocol.png')
SRC_MD5 = '87a74eb08f6ebe21a741d56da874765d'

# (old, new, x0, y0, x1, y1, text colour, background, erase pad)
# the boxes are the MEASURED ink bboxes of the old strings in the upload.
EDITS = [
    (r'$Re(t)$', r'$U(t)$', 1076, 895, 1159, 933,
     (19, 74, 117), (127, 179, 214), 5),          # TRAIN-box subtitle
    (r'$Re^{(1)}(t)$', r'$U^{(1)}(t)$', 622, 1878, 770, 1933,
     (0, 0, 0), (255, 255, 255), 6),              # x label, first family
    (r'$Re^{(5)}(t)$', r'$U^{(5)}(t)$', 1423, 1878, 1571, 1933,
     (0, 0, 0), (255, 255, 255), 6),              # x label, fifth family
    (r'$Re(t)$', r'$U(t)$', 2246, 1933, 2347, 1979,
     (0, 0, 0), (255, 255, 255), 6),              # "new modulation" line 2
]
LEGEND_BOX = (2496, 2077, 2890, 2113)             # "(optional stress test)"


def _render(txt, fs, color, bg):
    """The string on a solid `bg` canvas, cropped to its ink bbox."""
    fig = plt.figure(figsize=(8, 3), dpi=DPI)
    fig.patch.set_facecolor(np.asarray(bg) / 255.0)
    fig.text(0.05, 0.5, txt, fontsize=fs, color=np.asarray(color) / 255.0,
             va='center', ha='left')
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].astype(int)
    plt.close(fig)
    ys, xs = np.where(buf.sum(2) < (sum(bg) - 60))
    return buf[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def _solve_fs(txt, w_t, h_t, color, bg):
    """Font size whose rendered ink bbox matches (w_t, h_t)."""
    best = bfs = bwh = None
    grid = list(np.arange(8.0, 26.0, 0.5))
    for _ in range(3):
        for fs in grid:
            h, w = _render(txt, fs, color, bg).shape[:2]
            err = abs(w - w_t) / w_t + abs(h - h_t) / h_t
            if best is None or err < best:
                best, bfs, bwh = err, fs, (w, h)
        step = (grid[1] - grid[0]) / 5.0
        grid = list(np.arange(bfs - 4 * step, bfs + 4.5 * step, step))
    return bfs, bwh, best


def _assert_pure_ring(a, x0, y0, x1, y1, pad, bg, tol=12):
    blk = a[y0 - pad:y1 + pad + 1, x0 - pad:x1 + pad + 1].astype(int)
    edge = np.concatenate([blk[0].ravel(), blk[-1].ravel(),
                           blk[:, 0].ravel(), blk[:, -1].ravel()])
    dev = np.abs(edge.reshape(-1, 3) - np.asarray(bg)).sum(1)
    assert dev.max() < tol, ('erase ring is not pure background at '
                             '(%d,%d)-(%d,%d): max deviation %d'
                             % (x0, y0, x1, y1, dev.max()))


def main():
    md5 = hashlib.md5(open(SRC, 'rb').read()).hexdigest()
    assert md5 == SRC_MD5, ('%s is not the pristine upload (md5 %s, '
                            'expected %s)' % (SRC, md5, SRC_MD5))
    arr = np.asarray(Image.open(SRC).convert('RGBA')).astype(np.uint8).copy()
    alpha, a = arr[..., 3].copy(), arr[..., :3].copy()

    for old, new, x0, y0, x1, y1, col, bg, pad in EDITS:
        w_t, h_t = x1 - x0 + 1, y1 - y0 + 1
        fs, wh, err = _solve_fs(old, w_t, h_t, col, bg)
        print('%-14s -> %-13s target %dx%d  fs=%.2f -> %dx%d  err=%.4f'
              % (old, new, w_t, h_t, fs, wh[0], wh[1], err))
        _assert_pure_ring(a, x0, y0, x1, y1, pad, bg)
        img = _render(new, fs, col, bg)
        nh, nw = img.shape[:2]
        a[y0 - pad:y1 + pad + 1, x0 - pad:x1 + pad + 1] = np.asarray(bg,
                                                                     np.uint8)
        px = (x0 + x1) // 2 - nw // 2
        a[y0:y0 + nh, px:px + nw] = img.astype(np.uint8)
        print('   %dx%d placed at (%d,%d)' % (nw, nh, px, y0))

    lx0, ly0, lx1, ly1 = LEGEND_BOX
    _assert_pure_ring(a, lx0, ly0, lx1, ly1, 8, (255, 255, 255))
    a[ly0 - 8:ly1 + 9, lx0 - 8:lx1 + 9] = 255
    print('legend "(optional stress test)" erased')

    Image.fromarray(np.dstack([a, alpha]), 'RGBA').save(
        DST, dpi=(219.9894, 219.9894))
    print('wrote', DST)


if __name__ == '__main__':
    main()
