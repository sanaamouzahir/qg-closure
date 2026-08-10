"""cvd_simulate_image.py -- push a RENDERED figure through the CVD simulator.

The pairwise deltaE numbers in check_palette_cvd.py are necessary and not
sufficient: they score the INKS, and a figure is thin curves on white, at
whatever weight and dash the line actually got.  The 2026-08-07 round found
exactly this gap -- the numbers passed while the deuteranopia PICTURE showed
SMAG and LES-CNN as two greys -- and that is what earned SMAG its dash-dot.
So the last check is to look at the image.

    python cvd_simulate_image.py <figure.png> [--out DIR]

writes <stem>_normal/_deuteranopia/_protanopia/_tritanopia.png for reading.

L011: simulation by `colorspacious` (Machado/Oliveira/Fernandes 2009) at
severity 100, not a local re-implementation.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
from colorspacious import cspace_convert

try:
    from PIL import Image
except ImportError:  # matplotlib is always present in this env
    Image = None
import matplotlib.image as mpimg

CVD = {
    'deuteranopia': 'deuteranomaly',
    'protanopia': 'protanomaly',
    'tritanopia': 'tritanomaly',
}


def simulate(rgb, kind):
    space = {'name': 'sRGB1+CVD', 'cvd_type': CVD[kind], 'severity': 100}
    return np.clip(cspace_convert(rgb, space, 'sRGB1'), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('png')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    out = a.out or os.path.dirname(os.path.abspath(a.png))
    os.makedirs(out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.png))[0]

    img = mpimg.imread(a.png)
    if img.dtype != np.float64 and img.dtype != np.float32:
        img = img.astype(np.float64) / 255.0
    rgb = img[..., :3]

    paths = []
    p0 = os.path.join(out, '%s_normal.png' % stem)
    _save(rgb, p0)
    paths.append(p0)
    for kind in CVD:
        p = os.path.join(out, '%s_%s.png' % (stem, kind))
        _save(simulate(rgb, kind), p)
        paths.append(p)
    for p in paths:
        print(p)


def _save(rgb, path):
    arr = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    if Image is not None:
        Image.fromarray(arr).save(path)
    else:
        mpimg.imsave(path, arr)


if __name__ == '__main__':
    main()
