"""ml3d trainers: the manifest field set vs the 1-D trainers (numpy, laptop: parsed from the 1-D source), the price hook
(numpy part), and the JAX-marked smoke tests (skip without jax; ORCD GPU job): N2 / N3 / P1 2-epoch fits on synthetic
records written by io3d, the resume refusal / resume, nnprice on a net.

  python -B ml3d/tests/test_train3d.py"""
import ast
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _t3d  # noqa: E402
import test_io3d as TIO  # noqa: E402
from ml3d import nnprice  # noqa: E402


def _meta_keys_1d(fn):
    """the keyword names of the `meta = dict(...)` call inside function fn of the 1-D v3 train.py"""
    src = open(os.path.join(_t3d.hoi_root(), 'ml', 'Step1_NoML_Step2_NNcorrection_Step3_NNest', 'train.py'), encoding='utf-8').read()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == fn:
            for a in ast.walk(node):
                if isinstance(a, ast.Assign) and getattr(a.targets[0], 'id', None) == 'meta' and isinstance(a.value, ast.Call):
                    return {k.arg for k in a.value.keywords}
    raise AssertionError('meta dict not found in 1-D %s' % fn)


def _meta_keys_3d(fn):
    src = open(os.path.join(_t3d.SI, 'ml3d', 'v3', 'train.py'), encoding='utf-8').read()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == fn:
            for a in ast.walk(node):
                if isinstance(a, ast.Assign) and getattr(a.targets[0], 'id', None) == 'meta' and isinstance(a.value, ast.Call):
                    return {k.arg for k in a.value.keywords}
    raise AssertionError(fn)


def test_manifest_fields_match_1d():
    for fn in ('train_n2', 'train_n3'):
        k1, k3 = _meta_keys_1d(fn), _meta_keys_3d(fn)
        missing = k1 - k3
        assert not missing, (fn, sorted(missing))


def test_nnprice_numpy():
    a = np.random.default_rng(0).standard_normal((64, 64))
    rows, warm = nnprice.price_calls({'feat[toy]': lambda: a @ a}, n_unit=3, rounds=2)
    r = rows['feat[toy]']
    assert tuple(r) == nnprice.COLUMNS and r['n_trials'] == 6 and r['min_s'] <= r['median_s'] <= r['max_s']
    d = _t3d.tmpdir()
    try:
        p = os.path.join(d, 'prices_toy_N64.csv')
        nnprice.write_rows(p, rows)
        rows2, _ = nnprice.price_calls({'nn[toy]': lambda: a.sum()}, n_unit=2, rounds=1)
        nnprice.write_rows(p, rows2)
        try:
            nnprice.write_rows(p, rows)
            raise AssertionError('duplicate key accepted')
        except ValueError:
            pass
        assert open(p).read().count('\n') == 3
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _synthetic_root():
    """a data root with one finished run in train and one in val (io3d layout), fields on the kept steps"""
    root = _t3d.tmpdir()
    TIO._synthetic_run(os.path.join(root, 'train', 'tgv', 'tgv_k0.025_N64_M2'), N=8, steps=3, passes=3, crop=4, ncrop=2)
    TIO._synthetic_run(os.path.join(root, 'val', 'tgv', 'tgv_k0.05_N64_M2'), N=8, steps=3, passes=3, crop=4, ncrop=2)
    return root


def test_train_smoke_jax():
    _t3d.need_jax()
    from ml3d.v2 import train_est, train_pred
    from ml3d.v3 import train as T
    from ml3d import models3d
    root = _synthetic_root()
    models = os.path.join(root, '_models')
    try:
        net, meta = T.train_n2('n2t', root, models, arch='dil2t', variant='sep', per_run=None, kmax=None, epochs=2,
                               rate_weight=True, device='cpu')
        assert meta['data']['n_train'] > 0 and meta['band_table']['all'] and meta['complete']
        assert set(_meta_keys_1d('train_n2')) <= set(meta)
        n2 = models3d.load_net(os.path.join(models, 'n2t'))
        assert n2.meta['consts'] and n2.meta['macs_per_point'] == net.meta['macs_per_point']
        try:                                              # a resubmission never silently restarts a net
            T.train_n2('n2t', root, models, arch='dil2t', variant='sep', per_run=None, kmax=None, epochs=2, device='cpu')
            raise AssertionError('existing state not refused')
        except SystemExit:
            pass
        out = T.train_n2('n2t', root, models, arch='dil2t', variant='sep', per_run=None, kmax=None, epochs=2, device='cpu',
                         resume=True)
        assert out[0] is None                              # finished state + complete manifest: nothing to do
        n3, m3 = T.train_n3('n3t', root, models, per_run=None, epochs=2, device='cpu')
        assert set(_meta_keys_1d('train_n3')) <= set(m3) and len(m3['mu']) == 9
        e2, me2 = train_est.main('e2t', root, models, per_run=None, epochs=2, device='cpu')
        assert me2['generation'] == 'v2' and me2['schedule'] == 'drop80'
        p1, mp1 = train_pred.main('p1t', root, models, arch='small', variant='full', ncrop=2, crop=4, epochs=2, device='cpu')
        assert mp1['kind'] == 'P1' and mp1['cin'] == 32
        rows, warm = nnprice.price_calls(nnprice.net_calls([(n2, (np.zeros((17, 8, 8, 8)), np.zeros(4)))]), n_unit=2, rounds=1)
        assert list(rows) == ['nn[n2t]']
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_fit_resume_bitidentical_jax():
    """an interrupted fit resumed from its state == the uninterrupted fit (true resume)"""
    _t3d.need_jax()
    from ml3d import fit3d, models3d
    r = np.random.default_rng(0)
    X = [r.standard_normal(9).astype(np.float32) for _ in range(40)]
    Y = [r.standard_normal(1).astype(np.float32) for _ in range(40)]
    G = fit3d.group_by_shape(X[:30], None, Y[:30], np.ones(30))
    Gv = fit3d.group_by_shape(X[30:], None, Y[30:], np.ones(10))
    d = _t3d.tmpdir()
    try:
        import jax
        kw = dict(epochs=6, batch=8, patience=None, schedule='drop80', device='cpu', seed=3)
        a = models3d.build('N3', seed=1)
        fit3d.fit(a, G, Gv, **kw)
        b = models3d.build('N3', seed=1)
        st = os.path.join(d, 'state.pkl')
        fit3d.fit(b, G, Gv, state_path=st, stop_after=2, **kw)          # 'killed' after epoch index 2
        assert fit3d.load_state(st)['next_epoch'] == 3 and not fit3d.load_state(st)['finished']
        c = models3d.build('N3', seed=1)
        fit3d.fit(c, G, Gv, state_path=st, resume=True, **kw)
        for x, y in zip(jax.tree_util.tree_leaves(a.params), jax.tree_util.tree_leaves(c.params)):
            assert np.array_equal(np.asarray(x), np.asarray(y))          # bit-identical to the uninterrupted fit
        try:
            fit3d.fit(models3d.build('N3', seed=1), G, Gv, state_path=st, resume=True, **dict(kw, epochs=7))
            raise AssertionError('changed epochs not refused')
        except fit3d.ResumeMismatch:
            pass
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(_t3d.run(sys.modules[__name__]))
