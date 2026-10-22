"""ml3d stratified save selection (--save-spacing strat:K, ml3d/v3/stratsave.py) and the shared per-step log
(ml3d/stepslog.py): the selector on synthetic rate sequences (numpy), then a 16^3 Taylor-Green run (JAX-marked) whose saved
steps are checked against the in-run fields.

  python -B ml3d/tests/test_strat3d.py"""
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _t3d  # noqa: E402


def _drive(sel, qs):
    """feed q_med per step; returns the commits (step indices) and the largest spool seen after any offer"""
    saved, mx = [], 0
    for i, q in enumerate(qs):
        sel.offer(i, q, lambda i=i: dict(i=i))
        mx = max(mx, sel.spool_size())
        if sel.last_of_quarter(i):
            saved += [j for j, p in sel.close_quarter(sel.quarter(i))]
    saved += [j for j, p in sel.finish()]
    return saved, mx


def test_quotas_spacing_and_spool():
    """K = 16 over 400 steps with every band present in every quarter: 4 saves per quarter, one per band, saves at least
    Nt / (2K) apart, never more than 16 candidates in the spool, the payload is the step's own"""
    from ml3d.v3 import stratsave as SS
    d = _t3d.tmpdir()
    try:
        rng = np.random.default_rng(0)
        bands_q = [0.003, 0.05, 0.2, 0.7]
        qs = [bands_q[int(b)] for b in rng.integers(0, 4, size=400)]
        sel = SS.StratSelector(16, 400, os.path.join(d, 'sp'), Nt=403)
        saved, mx = _drive(sel, qs)
        D = sel.describe()
        assert len(saved) == 16 and sorted(saved) == D['saved'], (saved, D['shortfall'])
        assert mx <= 16 and D['max_spool'] <= 16
        assert all(b - a >= 403 / 32 for a, b in zip(sorted(saved), sorted(saved)[1:]))
        for Q in range(4):
            sq = [i for i in saved if sel.quarter(i) == Q]
            assert len(sq) == 4 and sorted({SS.band_of(qs[i]) for i in sq}) == [0, 1, 2, 3], (Q, sq)
            assert D['coverage']['Q%d' % (Q + 1)] == [0, 1, 2, 3]
        assert not D['fills'] and not D['shortfall'], (D['fills'], D['shortfall'])
        assert not os.path.isdir(os.path.join(d, 'sp'))           # the spool is discarded at the end
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_empty_band_filled_from_nearest():
    """a band with no step in a quarter gives its slot to the nearest band with candidates, the higher-q neighbour first"""
    from ml3d.v3 import stratsave as SS
    assert SS.fill_order(1) == [2, 0, 3] and SS.fill_order(0) == [1, 2, 3] and SS.fill_order(3) == [2, 1, 0]
    d = _t3d.tmpdir()
    try:
        qs = [0.003 if i % 2 else 0.05 for i in range(200)]         # bands 0 and 1 only: bands 2, 3 empty everywhere
        sel = SS.StratSelector(16, 200, os.path.join(d, 'sp'), Nt=203)
        saved, mx = _drive(sel, qs)
        D = sel.describe()
        # with two bands only, a cell keeps <= 4 candidates (the spool rule), so a quarter can run short of spaced ones: every
        # slot is either saved or recorded as a shortfall with its reason
        assert mx <= 16 and len(saved) + len(D['shortfall']) == 16 and len(saved) >= 12, (saved, D['shortfall'])
        f = D['fills']
        assert f and all(x['band'] in (2, 3) and x['empty'] for x in f)
        assert all(x['nearest'] == 1 for x in f)                # band 2 -> band 1; band 3 -> 2 (empty) -> 1
        assert sum(x['rule'] == 'nearest band' for x in f) >= len(f) // 2
        assert all(b - a >= 203 / 32 for a, b in zip(sorted(saved), sorted(saved)[1:]))
        # a run with nst = Nt - 3 <= K saves every step
        s2 = SS.StratSelector(16, 12, os.path.join(d, 'sp2'))
        assert s2.every and all(s2.offer(i, 0.1, dict) for i in range(12)) and s2.describe()['every_step']
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_stepslog_row_numpy():
    """the shared section-2.1 log: every column present, in order; NaN written as null"""
    import io
    from ml3d import stepslog as L
    from ml3d.fields3d import Fields, synthetic_state
    fl = Fields.from_constants(5.0 / 3.0, 1.0, lambda T: 0.01 * T ** 3, (0.1, 0.1, 0.1))
    u0 = np.asarray(synthetic_state(8))

    class P:
        def __init__(self):
            self.solves = [{'g': 'r', 'vcycles': 7, 'rel_true': 1e-9}, {'g': 'c', 'vcycles': 9, 'rel_true': 3e-9}]

        def take(self):
            x, self.solves = self.solves, []
            return x

        def norm(self, a):
            return float(np.sqrt((np.asarray(a) ** 2).mean()))
    st = L.StepStats(P(), fl, u0, 0.0, 0.01)
    rec = {'t': 0.01, 'dt': 0.01, 'rates': [1.0, 0.2, 0.05, float('nan')], 'npass': 4, 'e_est': 1e-6, 'e_bound': 2e-6,
           'n_subfb': 0, 'n_Lrefresh': 1, 'theta': 0.1, 'e_prev_used': 1e-5}
    prec = [{'k': 0, 'rate': 0.2, 'bound': 1e-6, 'refreshed': 0}, {'k': 1, 'rate': 0.05, 'bound': 1e-7, 'refreshed': 1}]
    r = st.row({'u': u0 * 1.001, 't': 0.01}, rec, prec, 0, uP=u0)
    assert tuple(r) == L.COLUMNS
    assert r['q_med'] == 0.125 and r['band'] == 2 and r['gmres_its'] == [7, 9] and r['Lrefresh_at'] == [[1, 0.05]]
    assert abs(r['drift_mass'] - 1e-3) < 1e-12 and abs(r['stop_margin'] - 10.0) < 1e-9 and r['acfl'] > 0
    f = io.StringIO()
    L.StepStats.write(f, r)
    back = json.loads(f.getvalue())
    assert back['q'][3] is None and 'ref_err' not in back and 'e_ratio' not in back


def test_strat_tg16_jax():
    """16^3 Taylor-Green (ctx16, the 1-D rules): strat:8 over 27 planned steps; quotas and spacing hold, the spool never
    exceeds 16, an empty band is filled from the nearest band, the saved fields equal the in-run fields, every step is in
    steps_log.jsonl with the section-2.1 columns"""
    _t3d.need_jax()
    from ml3d import io3d, laptop, splits3d, stepslog
    from ml3d.v3 import data as D
    root = _t3d.tmpdir()
    try:
        s = dict(splits3d.settings('laptop16_train')[0], cend=None)
        d, st = D.generate_run(s, 2, 'laptop16_train', root, max_steps=30, problem=laptop.ctx16_factory,
                               save_spacing='strat:8', keep_inrun=True)
        assert st == 'ok', st
        lane = D.LAST_LANE
        R = io3d.RunReader(d)
        m = R.meta
        ss = m['save_select']
        assert ss['rule'] == 'strat' and ss['K'] == 8 and not ss['every_step'] and ss['max_spool'] <= 16
        saved = ss['saved']
        assert 1 <= len(saved) <= 8 and all(b - a >= ss['min_gap_steps'] for a, b in zip(saved, saved[1:]))
        for Q in range(4):
            assert len([i for i in saved if lane.sel.quarter(i) == Q]) <= ss['slots_per_quarter'][Q]
        present = {int(k.split('_b')[1]) for k, v in ss['cells'].items() if v['steps']}
        if len(present) < 4:                                   # some band empty in a quarter -> filled from the nearest
            assert ss['fills'], ss
        S = R.step_scalars()
        fr = {int(S['step_index'][j]): int(S['field_row'][j]) for j in range(len(S['field_row']))}
        assert sorted(i for i, f in fr.items() if f >= 0) == saved
        for i in saved:                                        # the saved fields == the in-run fields
            assert np.array_equal(R.step_fields(fr[i])['un'], lane.inrun[i]['un'][0])
        P = [R.pass_row(j) for j in range(R.n_pass)]
        for i in saved:
            us = [p['u'] for p in P if int(p['step_index']) == i]
            assert len(us) == len(lane.inrun[i]['u']) and all(np.array_equal(a, b) for a, b in zip(us, lane.inrun[i]['u']))
        assert sorted({int(p['step_index']) for p in P}) == saved
        L = [json.loads(x) for x in open(os.path.join(d, 'steps_log.jsonl'))]
        assert len(L) == m['n_step_records'] and [x['step_index'] for x in L] == list(range(len(L)))
        assert all(tuple(x)[:len(stepslog.COLUMNS)] == stepslog.COLUMNS for x in L)
        assert sum(x['spooled'] for x in L) >= len(saved) and max(x['spool_size'] for x in L) <= 16
        assert not os.path.isdir(os.path.join(d, '_spool'))
        assert os.path.exists(os.path.join(d, 'passes', 'u.npy')) and os.path.exists(os.path.join(d, 'steps', 'scalars.npz'))
        R.close()
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(_t3d.run(sys.modules[__name__]))
