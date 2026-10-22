"""ml3d data lane on a real run of the three-step scheme (JAX-marked: laptop JAX venv or the ORCD job): the synthetic gas
test bed (ml3d/toy3d.py, 8^3) through ml3d.v3.data.run_problem, then the records read back and checked against the
definitions, the in-loop option, and the a-priori evaluation on them.

  python -B ml3d/tests/test_data3d.py"""
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _t3d  # noqa: E402


def _factory(N=8, kappa0=0.05):
    def fac(s, M, max_steps):
        from ml3d.toy3d import ToyProb3D
        P = ToyProb3D(N=N, kappa0=kappa0)
        h = P.h_explicit()
        return P, P.fields(), P.u0, 0.0, M * h, max_steps * M * h, 'half2', dict(case_id='toy', M=M)
    return fac


def _setting(split='laptop_train'):
    from ml3d import splits3d
    return splits3d.settings(split)[0]


def test_generate_records_jax():
    _t3d.need_jax()
    from ml3d import features3d as F
    from ml3d import io3d
    from ml3d.v3 import data as D
    root = _t3d.tmpdir()
    try:
        s = _setting()
        d, st = D.generate_run(s, 2, 'laptop_train', root, max_steps=5, crop=4, ncrop=2, problem=_factory(),
                               pass_first=10, pass_every=1, field_every=2)
        assert st == 'ok', st
        assert D.generate_run(s, 2, 'laptop_train', root, problem=_factory())[1] == 'skipped (finished)'   # resumable
        R = io3d.RunReader(d)
        m = R.meta
        assert m['finished'] and m['n_pass_records'] > 0 and m['n_step_records'] >= 2 and m['n_field_records'] >= 1
        assert m['opts']['stop_bound'] == 'exact' and m['opts']['L_at'] == 'iterate' and m['opts']['pass_tight'] == 1e-12
        S = R.step_scalars()
        k_rows = [R.pass_row(i) for i in range(R.n_pass)]
        assert all(np.isfinite(r['ustar_res']) and r['ustar_res'] <= 1e-11 for r in k_rows)
        assert all(np.isfinite(r['dup_norm']) and r['dup_norm'] > 0 and np.isfinite(r['floor_abs']) for r in k_rows)
        assert all(r['floor_pass_bad'] in (0.0, 1.0) and r['floor_bad'] in (0.0, 1.0) for r in k_rows)
        from ml3d.v3 import train as T
        for r in k_rows:                                   # the per-pass rule, recomputed from the stored scalars
            assert bool(r['floor_pass_bad']) == (r['floor_abs'] > 1e-3 * max(r['rate'], 1e-3) * r['dup_norm'])
            assert T.floor_excluded(r, 'both') == (bool(r['floor_bad']) or bool(r['floor_pass_bad']))
        for r in k_rows:
            if r['k'] > 0:
                assert r['dup_prev'] is not None
        # the in-run features == the features recomputed from the stored fields (one code path)
        w = np.asarray(m['fields']['w']).reshape(-1, 1, 1, 1) if m['fields']['w'] else None
        for i, fr in enumerate(S['field_row']):
            if fr < 0:
                continue
            f = R.step_fields(int(fr))
            ff, eb, es = F.est_features(f['alpha'].astype(np.float64), float(S['h'][i]), f['kappa'].astype(np.float64),
                                        tuple(S['dx'][i]), w, ewom=0.3, xp=np)
            assert np.allclose(ff, S['feats'][i], rtol=1e-4, atol=1e-4), (ff, S['feats'][i])   # float32 fields on disk
        assert np.all(S['e_sharp'] <= S['e_bound'] * 1.0000001)
        R.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_inloop_option_and_eval_jax():
    _t3d.need_jax()
    from ml3d import models3d
    from ml3d.v3 import data as D
    from ml3d.v3 import evaluate as E
    root = _t3d.tmpdir()
    try:
        s = _setting()
        net = models3d.build('N2', 'tiny', variant='sep', name='n2_zero')
        import jax
        net.params = jax.tree_util.tree_map(lambda a: 0.0 * a, net.params)   # a zero net: corrections 0
        d, st = D.generate_run(s, 2, 'laptop_train', root, max_steps=4, crop=4, ncrop=2, problem=_factory(), netobj=net,
                               pass_first=10, pass_every=1)
        assert st == 'ok' and os.sep + 'laptop_train_loop' + os.sep in d, d
        n3 = models3d.build('N3', name='n3_t')
        n3.meta.update(mu=[0.0] * 9, sd=[1.0] * 9)
        rows = E.inloop([(s, 2)], _factory(), {'N2': net, 'N3': n3}, arms=('base', 'N2', 'N3'), max_steps=4)
        by = {r['arm']: r for r in rows}
        assert by['base']['err_vs_base'] == 0.0 and by['N2']['status'] == 'ok'
        assert by['N2']['err_vs_base'] <= 1e-3, by['N2']            # a zero pass net changes only the stop rule (secant)
        assert by['N3']['n_NN'] > 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(_t3d.run(sys.modules[__name__]))
