"""ml3d nets: MAC / parameter counts (numpy, laptop) and the JAX-marked net tests (skip without jax; run in the ORCD GPU
job): build, MAC cross-check on the parameter tree, shapes, circular equivariance under roll, save / load round trip,
float64 out, the MLP.

  python -B ml3d/tests/test_models3d.py"""
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _t3d  # noqa: E402
from ml3d import models3d as M  # noqa: E402


def test_mac_table_numbers():
    sp = M.layer_spec('dil4', 17, 5)
    assert sp == [(17, 4, 1), (4, 4, 2), (4, 4, 4), (4, 5, 8)]
    assert M.macs_per_point(sp, 'full') == 27 * (68 + 16 + 16 + 20) == 3240      # the plan's table
    assert M.macs_per_point(sp, 'sep') == 9 * 120 == 1080
    assert M.receptive_field(sp) == 31
    assert M.n_params(sp, 'full', 4) == 3240 + 17 + (4 * 8 + 8 + 8 * 17 + 17)
    assert M.n_params(sp, 'sep', 4) == 1080 + 17 + (4 * 8 + 8 + 8 * 17 + 17)
    assert M.macs_film(sp, 4) == 4 * 8 + 8 * 17
    assert M.mlp_macs() == 9 * 16 + 16 * 16 + 16 and M.mlp_params() == 9 * 16 + 16 + 16 * 16 + 16 + 16 + 1
    assert M.layer_spec('dil2t', 17, 5) == [(17, 2, 1), (2, 2, 4), (2, 5, 8)] and M.receptive_field(M.layer_spec('dil2t', 17, 5)) == 27
    rows = M.mac_table()
    assert len(rows) == 2 * len(M.ARCHS) * 2 + 1


def _net(kind, variant, arch=None):
    _t3d.need_jax()
    return M.build(kind, arch, variant=variant, seed=0, name='t_%s_%s' % (kind, variant))


def test_build_and_macs_jax():
    for kind in ('N2', 'P1'):
        for v in M.VARIANTS:
            net = _net(kind, v)
            sp = [tuple(l) for l in net.meta['layers']]
            assert net.meta['macs_per_point'] == M.macs_per_point(sp, v) == M.macs_from_params(net.params, v)
            assert net.meta['params'] == M.n_params(sp, v, net.meta['nconst'])
    n3 = M.build('N3', name='t_n3')
    assert n3.meta['params'] == M.mlp_params()


def test_shapes_equivariance_jax():
    _t3d.need_jax()
    import jax.numpy as jnp
    for v in M.VARIANTS:
        net = _net('N2', v)
        r = np.random.default_rng(0)
        x = r.standard_normal((17, 12, 10, 8))
        c = r.standard_normal(4)
        y = net.infer(x, c)
        assert y.shape == (5, 12, 10, 8) and y.dtype == np.float64
        sh = (3, -2, 5)
        yr = net.infer(np.roll(x, sh, axis=(1, 2, 3)), c)
        assert np.allclose(yr, np.roll(y, sh, axis=(1, 2, 3)), atol=1e-5), v       # periodic on all three axes
        yj = net.infer(jnp.asarray(x), jnp.asarray(c))
        assert np.allclose(np.asarray(yj), y, atol=1e-6)
        assert np.allclose(net.infer((x, c)), y)


def test_save_load_jax():
    d = os.path.join(_t3d.tmpdir(), 't_n2')
    try:
        net = _net('N2', 'sep')
        M.save_net(d, net, dict(features_version='A-N.2-3d', consts=([0.0] * 4, [1.0] * 4)))
        assert M.is_3d_model(d) and M.load_manifest(d)['name'] == 't_n2'
        net2 = M.load_net(d)
        x = np.random.default_rng(1).standard_normal((17, 6, 6, 6))
        c = np.zeros(4)
        assert np.array_equal(net.infer(x, c), net2.infer(x, c))
        n3 = M.build('N3', name='x')
        d3 = os.path.join(os.path.dirname(d), 't_n3')
        M.save_net(d3, n3, dict(mu=[0.0] * 9, sd=[1.0] * 9))
        f = np.linspace(-1, 1, 9)
        v = M.load_net(d3).infer(f)
        assert np.shape(v) == () and np.asarray(v).dtype == np.float64 and float(v) == float(n3.infer(f))
    finally:
        shutil.rmtree(os.path.dirname(d), ignore_errors=True)


if __name__ == '__main__':
    M.print_mac_table()
    sys.exit(_t3d.run(sys.modules[__name__]))
