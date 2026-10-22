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
        d, st = D.generate_run(s, 2, 'laptop_train', root, max_steps=5, problem=_factory(), save_spacing='even:2')
        assert st == 'ok', st
        assert D.generate_run(s, 2, 'laptop_train', root, problem=_factory())[1] == 'skipped (finished)'   # resumable
        R = io3d.RunReader(d)
        m = R.meta
        assert m['finished'] and m['n_pass_records'] > 0 and m['n_step_records'] >= 2 and m['n_field_records'] >= 1
        assert m['opts']['stop_bound'] == 'exact' and m['opts']['pass_tight'] == 1e-12
        from ml3d import schemeopts                      # ruling (4): no Newton, L at every Picard iterate
        base, start1d, mode = schemeopts.base_opts()
        assert all(m['opts'][k] == v for k, v in base.items()) and m['newton_mode'] == mode
        assert m['opts'].get('rules') == '1d' or m['opts']['L_at'] == 'iterate'
        assert all(v == 0 for k, v in m['counters_1d'].items() if 'switch' in k.lower()), m['counters_1d']
        assert m['rung_actual'] == m['rung_planned'] == 2 and m['run_label_actual'] == m['label']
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
        d, st = D.generate_run(s, 2, 'laptop_train', root, max_steps=4, problem=_factory(), netobj=net,
                               save_spacing='even:1000')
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


def test_actual_rung_after_halving_jax():
    """a run whose steps fail (here: an unattainable tight tolerance with the fail switch on) continues at the halved dt;
    meta.json records the planned and the ACTUAL rung and the run label of the rung it actually ran"""
    _t3d.need_jax()
    import json
    from ml3d.v3 import data as D
    root = _t3d.tmpdir()
    try:
        d, st = D.generate_run(_setting(), 2, 'laptop_train', root, tight=1e-30, max_steps=4, problem=_factory(),
                               fail_unconverged=True)
        m = json.load(open(os.path.join(d, 'meta.json')))
        if m['halvings']:                                # dt_final = dt / 2^h (at most 3 halvings; a 4th failure ends it)
            Ma = 2.0 * m['dt_final'] / m['dt']
            assert Ma < 2.0 and abs(m['rung_actual'] - Ma) < 1e-12 and m['run_label_actual'].endswith('_M%g' % Ma)
            assert m['rung_planned'] == 2 and os.path.basename(d) == m['label'] and st in ('ok_halved', 'failed_step')
        else:                                            # rules '1d' (march3): no halving; a sub-step failing after 4
            assert m['rung_actual'] == 2 and m['dt_final'] == m['dt']   # halvings fails the RUN ('failed_run')
            assert st in ('ok', 'failed_run', 'error'), st
            assert (st != 'failed_run') or m.get('fail_reason')
        assert m['rejected_regime'] == (m['nsubfb'] > 0.5 * max(m['nsteps'], 1))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_save_spacing():
    """even:K spreads the saved steps over the WHOLE window (first and last step included); K >= Nst saves every step;
    early:F,E,FE is the old pattern"""
    from ml3d.v3 import data as D
    sp = D.SaveSpec('even:4', 38)
    assert sorted(sp.idx) == [0, 12, 25, 37] and sp.passes(37) and not sp.passes(1) and sp.fields(12)
    assert sorted(D.SaveSpec('even:16', 6).idx) == list(range(6))
    e = D.SaveSpec('early:10,4,5', 40)
    assert e.passes(3) and e.passes(12) and not e.passes(13) and e.fields(15) and not e.fields(16)
    assert D.SaveSpec('even:8', 18).describe()['saved'] == [0, 2, 5, 7, 10, 12, 15, 17]


def test_fail_unconverged_switch():
    """the data lane's switch (numpy, no scheme run): a step whose tight loop ended unconverged (ustar_res > FAIL_FACTOR x
    tight) is recorded and accepted with the switch OFF (the 1-D rule), and raises StepFail with it ON (march3 then halves
    dt and restarts); the attempt's records are dropped.  (With the 1-D base options a NON-contracting tight loop already
    fails inside the scheme -- newton_switch False -- so the switch only matters for loops that end at the pass cap while
    still contracting.)"""
    from ml3d.v3 import data as D
    from ml3d.fields3d import Fields, synthetic_state
    from integrators.scheme import rhem2 as R2

    import tempfile

    class W:
        def __init__(self):
            self.n = 0
            self.n_step = 0
            self.d = tempfile.mkdtemp(prefix='ml3d_fu_')

        def append_pass(self, *a, **k):
            self.n += 1

        def append_step(self, *a, **k):
            pass
    N = 6
    fl = Fields.from_constants(5.0 / 3.0, 1.0, lambda T: 0.02 * T ** 3, (1.0 / N,) * 3, w=np.ones((5, 1, 1, 1)))
    u = synthetic_state(N, 1)

    def passes(res):
        return [dict(k=k, u=u, un=u, ustar=u, dup=1e-6 * u, rate=0.5, h=1e-3, thr=1e-6, ustar_res=res, kappa=fl.kappa(u))
                for k in range(3)]
    for on in (False, True):
        w = W()
        lane = D._Lane(w, fl, [], passes(1e-6), D.SaveSpec('even:1000', 10), fail_unconverged=on, tight=1e-12)
        if on:
            try:
                lane.on_step({'t': 0.1}, {}, u)
                raise AssertionError('switch ON did not fail the step')
            except R2.StepFail as ex:
                assert 'tight pass loop not converged' in str(ex) and lane.prec == [] and w.n == 0
        else:
            lane.on_step({'t': 0.1}, {}, u)
            assert lane.n_unconverged == 1 and w.n == 3 and lane.unconverged[0]['ustar_res'] == 1e-6
    lane = D._Lane(W(), fl, [], passes(1e-13), D.SaveSpec('even:1000', 10), fail_unconverged=True, tight=1e-12)
    lane.on_step({'t': 0.1}, {}, u)                       # converged (<= FAIL_FACTOR x tight): no failure
    assert lane.n_unconverged == 0


if __name__ == '__main__':
    sys.exit(_t3d.run(sys.modules[__name__]))
