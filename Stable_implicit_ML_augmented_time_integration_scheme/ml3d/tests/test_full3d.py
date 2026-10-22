"""Full periodic fields, never crops, in training (Sanaa's ruling 2026-10-22).

  test_crop_breaks_periodicity_jax   a wrap-padded crop is NOT the periodic field: the net's output on a crop differs from
                                     the full-field output on the same cells (so training on crops would train a different
                                     map than the one run in the scheme)
  test_trainer_refuses_crops         ml3d/lazy3d.assert_full / PassSamples / StepSamples refuse any record whose spatial
                                     shape is not the run's full (N, N, N) grid; the samples the trainers see are full
  test_samples_full_from_records     the trainer's own loaders (load_pass_refs, load_step_refs) give full-grid samples

  python -B ml3d/tests/test_full3d.py"""
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _t3d  # noqa: E402
import test_io3d as TIO  # noqa: E402
from ml3d import io3d, lazy3d  # noqa: E402


def test_crop_breaks_periodicity_jax():
    _t3d.need_jax()
    from ml3d import models3d
    net = models3d.build('N2', 'dil2t', variant='sep', name='t_crop')
    r = np.random.default_rng(0)
    x = r.standard_normal((17, 16, 16, 16))
    c = r.standard_normal(4)
    full = net.infer(x, c)
    o, cs = (3, 5, 7), 8
    on_crop = net.infer(io3d.crop(x, o, cs), c)          # the crop wrap-padded with ITS OWN period (8), not the box's
    ref = io3d.crop(full, o, cs)
    d = np.abs(on_crop - ref)
    print('max |net(crop) - crop(net(full))| = %.3e (border), %.3e (centre cell)' % (d.max(), d[:, 4, 4, 4].max()))
    assert d.max() > 1e-3, 'crop and full-field outputs agree: the receptive field must exceed the crop for this test'


def test_trainer_refuses_crops():
    a = np.zeros((5, 8, 8, 8))
    lazy3d.assert_full(a, 8, 'x')
    try:
        lazy3d.assert_full(io3d.crop(a, (0, 0, 0), 4), 8, 'x')
        raise AssertionError('a crop was accepted')
    except lazy3d.CropError:
        pass
    root = _t3d.tmpdir()
    try:
        d = os.path.join(root, 'train', 'tgv', 'tgv_k0.025_N64_M2')
        TIO._synthetic_run(d, N=8)
        refs = [dict(_dir=d, _i=i, N=16, k=1.0, rate=0.3) for i in range(1, 3)]     # the run claims a 16^3 grid: crops
        try:
            lazy3d.PassSamples(refs, None, lambda r: 0.3)
            raise AssertionError('PassSamples accepted records smaller than the run grid')
        except lazy3d.CropError:
            pass
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_samples_full_from_records():
    from ml3d.v3 import train as T
    from ml3d.v2 import train_pred as TP
    root = _t3d.tmpdir()
    try:
        TIO._synthetic_run(os.path.join(root, 'train', 'tgv', 'tgv_k0.025_N64_M2'), N=8)
        refs = T.load_pass_refs('train', root)
        G = lazy3d.by_shape(lazy3d.PassSamples, [r for r in refs if r['rate'] < 0.999], None, lambda r: r['rate'])
        assert G and all(g.shape == (8, 8, 8) for g in G)
        X, C, Y, W = G[0].get([0, 1])
        assert X.shape == (2, 17, 8, 8, 8) and Y.shape == (2, 5, 8, 8, 8) and C.shape == (2, 4)
        S = lazy3d.by_shape(lazy3d.StepSamples, TP.load_step_refs('train', root))
        X, C, Y, W = S[0].get([0])
        assert X.shape == (1, 32, 8, 8, 8) and Y.shape == (1, 5, 8, 8, 8) and C.shape == (1, 7)
        assert len(G[0].digest()) == 64
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(_t3d.run(sys.modules[__name__]))
