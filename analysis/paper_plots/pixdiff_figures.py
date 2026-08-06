"""Per-figure pixel diff, old (published) vs new (re-rendered).

Answers constraint (2) by MEASUREMENT, not inspection: which figures
actually changed, and by how much. Reports differing-pixel fraction and
the bounding box of the change, so a caption-only edit is visibly
distinguishable from a change to the plotted data.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.image as mpimg

OLD = Path(sys.argv[1] if len(sys.argv) > 1
           else r'C:/Users/mouza/Downloads/_e4_published_backup')
NEW = Path(sys.argv[2] if len(sys.argv) > 2
           else r'C:/Users/mouza/Downloads/Plots_for_paper_true_closure_injected')

names = sorted(p.name for p in OLD.glob('*.png'))
rows = []
for n in names:
    a_p, b_p = OLD / n, NEW / n
    if not b_p.exists():
        rows.append((n, 'MISSING IN NEW', '', ''))
        continue
    a = mpimg.imread(a_p)
    b = mpimg.imread(b_p)
    if a.shape != b.shape:
        rows.append((n, f'SHAPE {a.shape[1]}x{a.shape[0]} -> '
                        f'{b.shape[1]}x{b.shape[0]}', '', ''))
        continue
    d = np.abs(a.astype(np.float64) - b.astype(np.float64)).max(axis=-1)
    m = d > 0.02                      # ignore antialiasing dither
    frac = m.mean()
    if not m.any():
        rows.append((n, 'identical', '0.000%', ''))
        continue
    ys, xs = np.where(m)
    H = a.shape[0]
    # where in the figure: caption strip is the bottom ~15% of the canvas
    y0, y1 = ys.min(), ys.max()
    zone = ('caption/footer only' if y0 > 0.84 * H else
            'plot area' if y1 < 0.84 * H else 'plot area + caption')
    rows.append((n, 'CHANGED', f'{100 * frac:.3f}%',
                 f'{zone}; rows {y0}-{y1} of {H}, cols {xs.min()}-{xs.max()}'))

w = max(len(r[0]) for r in rows) + 2
print(f'{"figure":<{w}}{"status":<12}{"px diff":<10}where')
print('-' * (w + 60))
for r in rows:
    print(f'{r[0]:<{w}}{r[1]:<12}{r[2]:<10}{r[3]}')
ch = [r for r in rows if r[1] == 'CHANGED']
print(f'\n{len(ch)} of {len(rows)} figures changed: '
      + ', '.join(r[0].split("_")[0] for r in ch))
