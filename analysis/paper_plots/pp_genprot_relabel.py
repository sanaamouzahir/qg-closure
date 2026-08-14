r"""pp_genprot_relabel.py -- SUPERSEDED producer of the protocol figure.

SUPERSEDED 2026-08-14 by pp_genprot_build.py.  Sanaa's fourth pass (bigger
bold in-cell type, smaller cells, a case name in every OOD cell) re-lays
out the whole lattice, which raster surgery cannot do, so the figure is
now DRAWN by pp_genprot_build.py and that script owns
paper/sgs_ieee/figs/generalisation_protocol.png.  DO NOT RUN THIS FILE:
its input (the pristine upload) is unchanged and its md5 assert still
passes, so it would happily overwrite the current figure with the old
merged-raster version.  It is kept because it remains the authority on
the ORIGINAL upload's measurements -- every colour, size, face and rule
position pp_genprot_build.py reuses was derived here.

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

THE EDITS (Sanaa 2026-08-13, first pass)
  * every Re(t) becomes U(t): the TRAIN-box subtitle, the two x-axis
    family labels Re^(1)(t) / Re^(5)(t), and the second line of the
    "new modulation" column label.
  * "(optional stress test)" is deleted from the third legend entry.
  * "Re > Re_max" and "Re in [Re_min, Re_max]" are LEFT ALONE -- those are
    Reynolds-number RANGE statements, not the modulation signal.

THE MERGE (Sanaa 2026-08-13, second pass)
The two OOD-geometry rows ("Flow past short and wider capes" / "Flow past
submarine without sail") become ONE row of exactly their combined height,
labelled "Flow past unseen bluff bodies".  Nothing else moves: the merged
band occupies the same pixels rows 4+5 did, so rows 1-3, the header
arrows, the column labels, the bottom legend, the title AND the orange
"OOD geometry" arrow (shaft y 1269..1835, already spanning the pair) are
untouched by construction.  Four erasures + three repaints:
  * the y=1554..1557 separator is removed, in the hatched wide cell and
    in both grey columns;  the vertical rules it crossed are left alone.
  * the two italic captions become ONE, centred on the merged band.
    They differed -- "constant Re in [Re_min,Re_max]" vs "constant Re not
    in [Re_min,Re_max]" -- so neither can survive a merge without saying
    something false about the other member; the merged cell carries the
    common part, "inference  (OOD geometry)".  [Sanaa to confirm.]
  * the two "double extrapolation" labels per grey column become one,
    centred;  the surviving label is the ORIGINAL BITMAP moved, not a
    re-render (all four blocks are byte-identical in the upload).
  * the two left row labels become "Flow past / unseen bluff bodies".

HOW THE HATCH IS REPAIRED.  Inside the hatched cell the fill is EXACTLY
constant on the 45-degree diagonals: a(y,x) = f(x+y), verified on the
upload to be single-valued over 1795 diagonals sampled from four
text-free, rule-free bands spanning BOTH rows (which is also the proof
that the hatch is one continuous device-space tiling across the
separator, so deleting it leaves no phase break).  Every erased hatch
pixel is therefore restored to its own diagonal's colour, not to a guess.
The grey cells are a flat 240 fill and are restored by assertion on the
erase ring.

HOW THE NEW TYPE MATCHES.  Solved the same way as the first pass, but the
two faces differ and were identified against the upload's own ink:
  * row labels: DejaVu Serif upright, 14 pt at 220 dpi, text.hinting
    'none' -- reproduces "Flow past submarine" at 451x42 px and every
    other label bbox exactly (any other hinting mode quantises the
    advances to 442 or 457 and cannot).
  * the italic caption: mathtext fontset 'dejavuserif', \mathit, 13 pt --
    reproduces "inference  (OOD geometry," at 540x39 px.  It is NOT the
    'cm' fontset used by the first pass (cm math italic sets the letters
    with math inter-variable spacing, ~15% wider and visibly loose).
Both are re-derived and ASSERTED at run time against the upload before
anything is written, so a font/freetype change on another machine stops
the run instead of silently restyling the figure.

Text is composited the way Agg would: out = alpha*colour + (1-alpha)*bg,
with alpha read off a black-on-white render of the same string, so the
new glyphs sit on the hatch exactly as the old ones did.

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

# ------------------------------------------------------------------ merge
# All of the geometry below is MEASURED on the upload (grid rules found as
# the full-width dark runs; cell interiors are the pixels strictly between
# consecutive rules).  Row pitch is 305.5 px; the five rule centres are
# 333.5 / 639.5 / 944.5 / 1249.5 / 1555.5 and the bottom edge 1860.5.
HATCH_X = (497, 1693)          # wide hatched OOD cell, interior columns
GREY_X = ((1698, 2093), (2098, 2493))          # the two grey columns
RULE_Y = (1554, 1557)          # the row4/row5 separator to delete
BAND_Y = (1252, 1858)          # merged cell interior (between the borders)
# the four vertical rules the separator crossed.  Their pixels are NOT
# background, so they are not erased -- but the crossing left the line's
# antialiased edge column saturated over those 4 rows, a faint T-junction
# nub.  It is repaired by copying 110 rows up: the hatch is EXACTLY
# 110-periodic in x+y, so every column of the figure (including the border
# columns that blend with the hatch) repeats exactly every 110 rows.
VRULES = ((493, 496), (1694, 1697), (2094, 2097), (2494, 2497))
HATCH_PERIOD = 110
# text-free, rule-free hatch bands used to tabulate f(x+y)
CLEAN_BANDS = ((1256, 1372), (1436, 1551), (1560, 1676), (1741, 1857))

CAP_INK = ((554, 1383, 1637, 1423), (554, 1688, 1637, 1728))   # captions
CAP_PREFIX = r'$\mathit{inference\ \ (OOD\ geometry,}$'   # validated piece
CAP_PREFIX_INK = (554, 1383, 1093, 1421)
# calibration window round that prefix in the upload, and the ha='left',
# va='baseline' anchor that puts the rendered prefix on top of it
CAP_CAL = (540, 1360, 1103, 1449, 551.8, 1414.0)
CAP_NEW = r'$\mathit{inference\ \ (OOD\ geometry)}$'
CAP_FS = 13.0
CAP_RGB = (26, 79, 122)        # the caption/inference blue (NOT 19,74,117)
CAP_CX = 1095                  # hatched cell centre column

DE_INK = ((1790, 1370, 2002, 1436), (1790, 1675, 2002, 1741))  # col-4 rows
DE_DX = 400                    # col-4 -> col-5 offset of the same block
GREY_RGB = (240, 240, 240)

# row labels: fig.text(ha='right', va='center') anchors recovered from the
# upload.  The five anchors are an arithmetic sequence of step 305.25, so
# the merged row's anchor is the mean of rows 4 and 5.  linespacing 1.05
# (not the 1.2 default) is what reproduces the upload's 49 px line pitch.
LAB_INK = ((123, 1366, 476, 1455), (24, 1671, 475, 1753))
LAB_ANCHOR_X = 476.4
LAB_ANCHORS_Y = (493.75, 798.75, 1104.25, 1409.25, 1714.75)
LAB_FS = 14.0
LAB_LINESPACING = 1.05
# two independent calibration labels: row 1 fixes the face, row 5 confirms
# the anchor sequence at the far end of the column.
LAB_REF = ('Flow past\ncircular island', (150, 430, 489, 555), 0, 0.015)
LAB_REF5 = ('Flow past submarine\nwithout sail', (0, 1650, 489, 1775),
            4, 0.030)
LAB_NEW = 'Flow past\nunseen bluff bodies'

TEXT_RC = {'text.hinting': 'none', 'font.family': 'serif',
           'mathtext.fontset': 'dejavuserif'}


def _alpha(txt, fs, canvas, ax, ay, ha, va, **kw):
    """Coverage map of `txt` rendered into `canvas` = (x0, y0, x1, y1) of
    the FIGURE's own pixel grid, with the text anchor at image pixel
    (ax, ay).  Returns (alpha, x0, y0) so the caller composites in place."""
    cx0, cy0, cx1, cy1 = canvas
    w, h = cx1 - cx0 + 1, cy1 - cy0 + 1
    with matplotlib.rc_context(TEXT_RC):
        fig = plt.figure(figsize=(w / DPI, h / DPI), dpi=DPI)
        fig.patch.set_facecolor('white')
        fig.text((ax - cx0) / w, 1.0 - (ay - cy0) / h, txt, fontsize=fs,
                 color='black', ha=ha, va=va, multialignment='right', **kw)
        fig.canvas.draw()
        g = np.asarray(fig.canvas.buffer_rgba())[..., :3].mean(2)
        plt.close(fig)
    assert g.shape == (h, w), 'canvas rasterised at %s, wanted %s' % (
        g.shape, (h, w))
    return 1.0 - g / 255.0, cx0, cy0


def _ink_bbox(alpha, x0=0, y0=0, thr=0.35):
    ys, xs = np.where(alpha > thr)
    return (x0 + int(xs.min()), y0 + int(ys.min()),
            x0 + int(xs.max()), y0 + int(ys.max()))


def _hatch_table(a):
    """f(s), s = x+y.  Asserts the hatch really is a pure 45-degree fill."""
    x0, x1 = HATCH_X
    tab = {}
    for ylo, yhi in CLEAN_BANDS:
        ys, xs = np.mgrid[ylo:yhi + 1, x0:x1 + 1]
        for s, v in zip((ys + xs).ravel(),
                        map(tuple, a[ylo:yhi + 1, x0:x1 + 1].reshape(-1, 3))):
            if s in tab:
                assert tab[s] == v, ('hatch is not diagonal-constant at '
                                     's=%d: %s vs %s' % (s, tab[s], v))
            else:
                tab[s] = v
    smin, smax = min(tab), max(tab)
    T = np.zeros((smax - smin + 1, 3), np.uint8)
    for s, v in tab.items():
        T[s - smin] = v
    print('hatch f(x+y): %d diagonals, s in [%d,%d], single-valued'
          % (len(tab), smin, smax))
    return T, smin


def _hatch_bg(T, smin, y0, y1, x0, x1):
    ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    s = ys + xs - smin
    assert s.min() >= 0 and s.max() < len(T), 'hatch table does not cover box'
    return T[s].astype(int)


def _coverage(a, box, rgb, bg):
    """The upload's OWN coverage map for a string: solve
    pixel = alpha*rgb + (1-alpha)*bg for alpha, in the least-squares
    sense over the three channels (bg may vary pixel to pixel)."""
    x0, y0, x1, y1 = box
    u = np.asarray(rgb, float) - bg
    d = a[y0:y1 + 1, x0:x1 + 1].astype(float) - bg
    return np.clip((d * u).sum(2) / np.maximum((u * u).sum(2), 1e-9), 0, 1)


def _fit_subpixel(txt, fs, canvas, ax, ay, ha, va, ref, tol, **kw):
    """Sub-pixel offset of the anchor that best reproduces the upload's own
    coverage map `ref`.  Doubles as the check that the face, the weight and
    the size are right: a wrong font cannot get the residual under `tol`."""
    best = None
    for dx in np.arange(-0.4, 0.41, 0.2):
        for dy in np.arange(-0.4, 0.41, 0.2):
            al, ox, oy = _alpha(txt, fs, canvas, ax + dx, ay + dy, ha, va,
                                **kw)
            r = float(np.abs(al - ref).mean())
            if best is None or r < best[0]:
                best = (r, float(dx), float(dy))
    assert best[0] < tol, ('%r does not reproduce the upload: coverage '
                           'residual %.4f > %.4f -- font, size or hinting '
                           'has changed' % (txt, best[0], tol))
    return best


def _ref_block(expect, shape):
    return (np.broadcast_to(np.asarray(expect, int), shape)
            if np.ndim(expect) == 1 else expect)


def _assert_edges(a, box, expect, sides='NSEW', tol=12):
    """The rows/columns just OUTSIDE `box` must already be `expect`.

    Only the named sides are checked: a full-width strip is flanked left
    and right by the cell BORDER, not by background, and those borders
    are exactly what must survive the erase untouched."""
    x0, y0, x1, y1 = box
    ref = _ref_block(expect, (y1 - y0 + 3, x1 - x0 + 3, 3))
    blk = a[y0 - 1:y1 + 2, x0 - 1:x1 + 2].astype(int)
    d = np.abs(blk - ref).sum(2)
    edge = []
    if 'N' in sides:
        edge.append(d[0, 1:-1])
    if 'S' in sides:
        edge.append(d[-1, 1:-1])
    if 'W' in sides:
        edge.append(d[1:-1, 0])
    if 'E' in sides:
        edge.append(d[1:-1, -1])
    dev = int(np.concatenate(edge).max())
    assert dev < tol, ('erase edge %s is not clean background at %s: '
                       'max deviation %d' % (sides, box, dev))


def _composite(a, alpha, rgb, x0, y0, clip):
    """out = alpha*rgb + (1-alpha)*bg, restricted to the inked pixels."""
    ix0, iy0, ix1, iy1 = _ink_bbox(alpha, x0, y0)
    cx0, cy0, cx1, cy1 = clip
    assert cx0 <= ix0 and ix1 <= cx1 and cy0 <= iy0 and iy1 <= cy1, (
        'new type ink %s falls outside its cell %s' % ((ix0, iy0, ix1, iy1),
                                                      clip))
    sub = alpha[iy0 - y0:iy1 - y0 + 1, ix0 - x0:ix1 - x0 + 1][..., None]
    bg = a[iy0:iy1 + 1, ix0:ix1 + 1].astype(float)
    a[iy0:iy1 + 1, ix0:ix1 + 1] = np.rint(
        sub * np.asarray(rgb, float) + (1 - sub) * bg).astype(np.uint8)
    return ix0, iy0, ix1, iy1


def _merge_rows(a):
    """Collapse the two OOD-geometry rows into one band of equal height."""
    hx0, hx1 = HATCH_X
    T, smin = _hatch_table(a)

    def wipe_hatch(x0, y0, x1, y1, pad=8, sides='NSEW'):
        bg = _hatch_bg(T, smin, y0 - pad, y1 + pad, x0 - pad, x1 + pad)
        _assert_edges(a, (x0 - pad, y0 - pad, x1 + pad, y1 + pad),
                      _hatch_bg(T, smin, y0 - pad - 1, y1 + pad + 1,
                                x0 - pad - 1, x1 + pad + 1), sides)
        a[y0 - pad:y1 + pad + 1, x0 - pad:x1 + pad + 1] = bg.astype(np.uint8)

    # --- 1. the separator, hatched cell then the two grey columns ---------
    ry0, ry1 = RULE_Y
    wipe_hatch(hx0, ry0, hx1, ry1, pad=0, sides='NS')
    for gx0, gx1 in GREY_X:
        _assert_edges(a, (gx0, ry0, gx1, ry1), GREY_RGB, 'NS')
        a[ry0:ry1 + 1, gx0:gx1 + 1] = np.asarray(GREY_RGB, np.uint8)
    per = HATCH_PERIOD
    for vx0, vx1 in VRULES:
        ctl = a[1680:1840, vx0:vx1 + 1]
        assert np.array_equal(ctl, a[1680 - per:1840 - per, vx0:vx1 + 1]), (
            'column %d..%d is not %d-periodic; the T-junction repair would '
            'invent pixels' % (vx0, vx1, per))
        a[ry0:ry1 + 1, vx0:vx1 + 1] = a[ry0 - per:ry1 - per + 1,
                                        vx0:vx1 + 1]
    print('separator y=%d..%d removed (hatch repaired from f(x+y), grey '
          'refilled flat, the 4 vertical rules de-nubbed from %d rows up)'
          % (ry0, ry1, per))

    # --- 2. one "double extrapolation" per grey column --------------------
    (bx0, by0, bx1, by1), (_, cy0, _, cy1) = DE_INK
    pad = 8
    keep = a[by0 - pad:by1 + pad + 1, bx0 - pad:bx1 + pad + 1].copy()
    dy = int(round((BAND_Y[0] + BAND_Y[1]) / 2.0 - (by0 + by1) / 2.0))
    for dx in (0, DE_DX):
        for y0, y1 in ((by0, by1), (cy0, cy1)):
            _assert_edges(a, (bx0 + dx - pad, y0 - pad,
                              bx1 + dx + pad, y1 + pad), GREY_RGB)
            a[y0 - pad:y1 + pad + 1, bx0 + dx - pad:bx1 + dx + pad + 1] = \
                np.asarray(GREY_RGB, np.uint8)
        a[by0 - pad + dy:by1 + pad + 1 + dy,
          bx0 - pad + dx:bx1 + pad + 1 + dx] = keep
    print('"double extrapolation": 4 blocks -> 2, the upload\'s own bitmap '
          'moved +%d px (ink centre now %d = merged band centre)'
          % (dy, (by0 + by1) // 2 + dy))

    # --- 3. one caption, centred on the merged band -----------------------
    # Calibrate the italic face against the upload's own upper caption:
    # the prefix "inference  (OOD geometry," is common to both captions and
    # to the merged one, so matching it pins face, size AND baseline.
    cbox = (CAP_CAL[0], CAP_CAL[1], CAP_CAL[2], CAP_CAL[3])
    ref = _coverage(a, cbox, CAP_RGB,
                    _hatch_bg(T, smin, cbox[1], cbox[3], cbox[0], cbox[2]))
    res, dx, dy = _fit_subpixel(CAP_PREFIX, CAP_FS, cbox, CAP_CAL[4],
                                CAP_CAL[5], 'left', 'baseline', ref, 0.020)
    print('caption face check: coverage residual %.4f at sub-pixel '
          '(%+.1f,%+.1f)' % (res, dx, dy))
    bases = [ink[1] - (CAP_PREFIX_INK[1] - CAP_CAL[5])
             for ink in CAP_INK]                        # the two baselines
    y_base = sum(bases) / len(bases) + dy               # merged band
    print('caption baselines %s -> merged %.2f' % (bases, y_base))
    for x0, y0, x1, y1 in CAP_INK:
        wipe_hatch(x0, y0, x1, y1, pad=8)
    na, nox, noy = _alpha(CAP_NEW, CAP_FS, (546, 1500, 1645, 1619),
                          CAP_CX + dx, y_base, 'center', 'baseline')
    print('new caption ink %s (hatched cell centre column %d)'
          % (_composite(a, na, CAP_RGB, nox, noy,
                        (hx0, BAND_Y[0], hx1, BAND_Y[1])), CAP_CX))

    # --- 4. one row label, centred on the merged band ---------------------
    ls = {'linespacing': LAB_LINESPACING}
    fit = None
    for ref_txt, lbox, idx, tol in (LAB_REF, LAB_REF5):
        white = np.full((lbox[3] - lbox[1] + 1, lbox[2] - lbox[0] + 1, 3),
                        255.0)
        res, dx, dy = _fit_subpixel(ref_txt, LAB_FS, lbox, LAB_ANCHOR_X,
                                    LAB_ANCHORS_Y[idx], 'right', 'center',
                                    _coverage(a, lbox, (0, 0, 0), white),
                                    tol, **ls)
        print('row-label check %r: coverage residual %.4f at sub-pixel '
              '(%+.1f,%+.1f)' % (ref_txt.replace('\n', ' / '), res, dx, dy))
        fit = fit or (dx, dy)
    dx, dy = fit
    for x0, y0, x1, y1 in LAB_INK:
        _assert_edges(a, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), (255, 255, 255))
        a[y0 - 8:y1 + 9, x0 - 8:x1 + 9] = 255
    ay = (LAB_ANCHORS_Y[3] + LAB_ANCHORS_Y[4]) / 2.0 + dy
    la, lox, loy = _alpha(LAB_NEW, LAB_FS, (0, 1450, 489, 1669),
                          LAB_ANCHOR_X + dx, ay, 'right', 'center', **ls)
    print('new row label %r anchored at (%.1f, %.2f), ink %s'
          % (LAB_NEW.replace('\n', ' / '), LAB_ANCHOR_X + dx, ay,
             _composite(a, la, (0, 0, 0), lox, loy, (0, 1450, 489, 1669))))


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

    _merge_rows(a)

    Image.fromarray(np.dstack([a, alpha]), 'RGBA').save(
        DST, dpi=(219.9894, 219.9894))
    print('wrote', DST)


if __name__ == '__main__':
    main()
