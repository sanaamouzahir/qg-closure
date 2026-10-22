"""ml3d io3d (writer / reader / crops) and splits3d / leak3d (numpy, laptop).

  python -B ml3d/tests/test_io3d.py"""
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _t3d  # noqa: E402
from ml3d import features3d as F  # noqa: E402
from ml3d import io3d, leak3d, splits3d  # noqa: E402
from ml3d.fields3d import Fields, synthetic_state  # noqa: E402


def test_crop_periodic_wrap():
    a = np.arange(5 * 7 * 6 * 5, dtype=float).reshape(5, 7, 6, 5)
    o, c = (5, 4, 3), 4
    ref = np.roll(np.roll(np.roll(a, -o[0], axis=1), -o[1], axis=2), -o[2], axis=3)[:, :c, :c, :c]
    assert np.array_equal(io3d.crop(a, o, c), ref)
    r = np.random.default_rng(0)
    O = io3d.random_origins(r, (7, 6, 5), 50)
    assert O.shape == (50, 3) and O.min() >= 0 and np.all(O.max(0) < np.array([7, 6, 5]))


def _synthetic_run(d, N=8, steps=3, passes=3):
    fl = Fields.from_constants(5.0 / 3.0, 1.0, lambda T: 0.02 * T ** 3, (1.0 / N,) * 3, w=np.ones((5, 1, 1, 1)))
    W = io3d.RunWriter(d)
    truth = []
    for i in range(steps):
        un = synthetic_state(N, 10 + i)
        ustar = synthetic_state(N, 20 + i)
        rows = []
        for k in range(passes):
            u = ustar + 1e-3 * 0.5 ** k * synthetic_state(N, 30 + 10 * i + k)
            dup = 1e-3 * 0.5 ** k * (synthetic_state(N, 40 + 10 * i + k) - synthetic_state(N, 1))
            q = dict(t=0.1 * i, k=k, u=u, dup=dup, rate=0.3 if (i or k) else 1.0, delta=dup, corr=None, scale=None,
                     bound=1e-3, thr=1e-2, refreshed=0, t_pass=0.01, h=1e-3, t_step=0.1 * i, ustar=ustar, un=un,
                     kappa=fl.kappa(u), dx=fl.dx, npass=passes, e_prev=0.1, vel=fl.speed(u), crate_start=1.0, q_in=np.nan,
                     Lfresh=1, ustar_res=1e-14 if k else 1.0)
            sc = F.pass_scales(dup, u, un, q['kappa'], q['vel'], q['h'], fl.dx, rate=q['rate'])
            W.append_pass(q, sc, i, floor_bad=q['ustar_res'] > 1e-3 * q['thr'])
            rows.append(q)
        uq, um = synthetic_state(N, 50 + i), synthetic_state(N, 60 + i)
        al = 1e-6 * synthetic_state(N, 70 + i)
        rec = dict(h=1e-3, t=0.1 * i, un=un, um=um, uq=uq, fn=un, fm=um, fq=uq, uP=ustar, u1=ustar, alpha=al, e_sharp=1e-7,
                   e_bound=2e-7, kappa=fl.kappa(un), upp=un, dx=fl.dx, ncorr=0, rate0=0.3, npass=passes, nd1=1e-3,
                   e_prev_used=0.1, theta=0.1, stop_bound=1.0, rate_stop=0.2, stop_fac=0.25, Jf1=un)
        feats, eb, es = F.est_features(al, 1e-3, rec['kappa'], fl.dx, fl.w, ewom=0.3)
        W.append_step(rec, dict(feats=feats, e_spec=es, s=np.ones(5), sQ=np.ones(5), kmax=1.0, vmax=1.0, xmax=1.0,
                                step_index=i, vel=fl.speed(un)), keep_fields=(i % 2 == 0))
        truth.append((rows, rec, feats))
    W.write_trace([(0.0, 0, 'picard', 0.3, 1e-3, 1e-2, 0)])
    m = W.finalize(dict(setting=dict(N=N), fields=fl.describe()), finished=True)
    return m, truth


def test_writer_reader_roundtrip():
    d = os.path.join(_t3d.tmpdir(), 'tgv', 'tgv_k0.025_N8_M2')
    try:
        m, truth = _synthetic_run(d)
        assert io3d.is_finished(d) and m['n_pass_records'] == 9 and m['n_step_records'] == 3 and m['n_field_records'] == 2
        R = io3d.RunReader(d)
        assert R.n_pass == 9
        for i in range(9):
            r = R.pass_row(i)
            q = truth[i // 3][0][i % 3]
            assert r['u'].shape == (5, 8, 8, 8) and r['kappa'].shape == (8, 8, 8)      # FULL periodic fields
            assert np.allclose(r['u'], q['u'].astype(np.float32))
            assert np.allclose(r['dstar'], (q['ustar'] - q['u']).astype(np.float32), rtol=1e-6, atol=0.0)
            assert np.allclose(r['du'], (q['u'] - q['un']).astype(np.float32), rtol=1e-6, atol=0.0)
            assert np.all(r['corr'] == 0.0) and 'p_corr' not in R.meta['arrays']           # no net in the loop: not stored
            if q['k'] == 0:
                assert r['dup_prev'] is None
            else:                                         # rebuilt from the previous pass of the same step (same crops)
                qp = truth[i // 3][0][i % 3 - 1]
                assert np.allclose(r['dup_prev'], qp['dup'].astype(np.float32))
            assert r['floor_bad'] == (1.0 if q['k'] == 0 else 0.0)
            assert np.isnan(r['q_in']) and r['step_index'] == i // 3
            sc = F.pass_scales(q['dup'], q['u'], q['un'], q['kappa'], q['vel'], q['h'], (1 / 8.0,) * 3, rate=q['rate'])
            assert np.allclose(r['sd'], sc['sd']) and np.allclose(r['craw'], sc['craw'])
        S = R.step_scalars()
        assert list(S['field_row']) == [0, -1, 1] and S['feats'].shape == (3, 9)
        assert np.allclose(S['feats'][1], truth[1][2])
        f = R.step_fields(1)
        assert np.allclose(f['alpha'], truth[2][1]['alpha'].astype(np.float32)) and f['vel'].shape == (8, 8, 8)
        assert np.allclose(f['d_u1'], (truth[2][1]['u1'] - truth[2][1]['un']).astype(np.float32), rtol=1e-6, atol=0.0)
        assert R.trace()['mode'][0] == 0.0
        assert m['fields']['w'] == [1.0] * 5
        del S, f, r
        R.close()
        io3d.clear_run(d)
        assert not io3d.is_finished(d) and not [x for x in os.listdir(d) if x.endswith('.bin')]
    finally:
        shutil.rmtree(os.path.dirname(os.path.dirname(d)), ignore_errors=True)


def test_splits_disjoint_and_sources():
    """the default design six_case: the six linear-weight cases at 64^3, four train / two val, whole cases held out,
    every run with its S5 rungs and window; every design leak-free at its own level (six_rung: run labels)"""
    assert splits3d.DESIGN == 'six_case' and splits3d.LEAK_LEVEL == 'physics'
    assert leak3d.audit(verbose=False) == []
    cases = {s['case'] for g in ('train', 'val') for s in splits3d.settings(g)}
    assert cases == set(splits3d.SIX)
    for g in ('train', 'val'):
        for s in splits3d.settings(g):
            assert s['source'] == 'e31' and s['N'] == 64 and len(s['rungs']) >= 4 and s['cend'] and s['start'] in ('half2', 'ramp4')
    assert not ({s['physics'] for s in splits3d.settings('train')} & {s['physics'] for s in splits3d.settings('val')})
    # Sanaa 2026-10-22: both heaters held out; train on TG, KH, slab, hot bump; full reference windows
    assert {s['case'] for s in splits3d.settings('val')} == {'Q1a', 'H1'}
    assert {s['case'] for s in splits3d.settings('train')} == {'HOT', 'TGVL', 'KHr', 'SLABprm'}
    assert splits3d.CEND['TGVL'] == 600 and splits3d.CEND['KHr'] == 400 and splits3d.CEND['SLABprm'] == 400
    assert splits3d.CEND['H1'] == 3393 and splits3d.CEND['Q1a'] == 1010
    assert splits3d.size('train') == sum(len(s['rungs']) for s in splits3d.settings('train'))
    assert all(not splits3d.settings(t) for t in splits3d.TEST_GROUPS)
    labs = [lab for g in ('train', 'val') for _, _, lab in splits3d.runs_of(g)]
    assert len(labs) == len(set(labs))
    for name, d in splits3d.DESIGNS.items():             # every design is leak-free at its own level
        old = dict(splits3d.GROUPS)
        splits3d.GROUPS.clear()
        splits3d.GROUPS.update(d)
        try:
            lvl = 'run' if name == 'six_rung' else 'physics'
            assert leak3d.audit(['train', 'val', 'laptop_train', 'laptop_val'] + list(splits3d.TEST_GROUPS),
                                verbose=False, level=lvl) == [], name
            if name == 'six_rung':                       # the rung split shares the physics BY DESIGN (run-level audit)
                assert leak3d.audit(['train', 'val'], verbose=False, level='physics') != []
        finally:
            splits3d.GROUPS.clear()
            splits3d.GROUPS.update(old)
    assert splits3d.settings('train_loop') == splits3d.settings('train')
    assert leak3d.check_training('train,train_loop', 'val').startswith('leak audit green')


def test_leak_detected():
    import copy
    G = copy.deepcopy(splits3d.GROUPS)
    try:
        splits3d.GROUPS['val'].append(('TGVL', None, 64))     # a TRAIN case planted in val
        bad = leak3d.audit(verbose=False)
        assert bad and bad[0][:2] == ('train', 'val')
        try:
            leak3d.check_training('train', 'val')
            raise AssertionError('check_training did not refuse a leak')
        except SystemExit:
            pass
    finally:
        splits3d.GROUPS.clear()
        splits3d.GROUPS.update(G)
    root = _t3d.tmpdir()
    try:
        for sp in ('train', 'val_loop'):
            os.makedirs(os.path.join(root, sp, 'TGVL', 'TGVL_kna_N64_M10'))
        assert leak3d.audit_on_disk(root, verbose=False)
        shutil.rmtree(os.path.join(root, 'val_loop'))
        os.makedirs(os.path.join(root, 'train_loop', 'TGVL', 'TGVL_kna_N64_M10'))
        assert leak3d.audit_on_disk(root, verbose=False) == []
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(_t3d.run(sys.modules[__name__]))
