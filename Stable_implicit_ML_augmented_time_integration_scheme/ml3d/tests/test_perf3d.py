"""ml3d performance plots (ml3d/perf3d.py): the 1-D plot set (F-E, F-M, order, F-D) from synthetic S5-style rows, the fixed
colours and legend names, the cost currency (C_adj for the three-step scheme and its nets, Cmeas for the comparators), the
1-D cost_at / observed-order rules, and the PNG-only folder layout.  numpy + matplotlib only.

  python -B ml3d/tests/test_perf3d.py"""
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _t3d  # noqa: E402


def _rows(scheme, case, p, c0, h=1e-3, Ms=(1, 2, 4, 8), cost_extra=None):
    out = []
    for M in Ms:
        dt = M * h
        r = dict(M=M, dt=dt, Nt=int(0.064 / dt), err_T=c0 * dt ** p, f_count=int(1000 / M), wall_s=50.0 / M,
                 status='ok', h_rk3=h, nsteps=int(0.064 / dt), nsubfb=0, rejected_regime=False,
                 Cmeas=2000.0 / M, C_start=100.0, C_refresh=50.0)
        r.update(cost_extra or {})
        out.append(r)
    return dict(case=case, scheme=scheme, name='Taylor-Green 64^3', gpu='test', rows=out)


def test_colours_names_and_cost():
    from ml3d import perf3d as P
    assert P.HUE['rhem3_N3'] == '#d62728' and P.HUE['rhem3_N2N3'] == '#1f5fd6' and P.HUE['rhem3_N2loopN3'] == '#2ca02c'
    assert P.HUE['rk3'] == '#bcbd22' and P.HUE['ark3'] == '#ff7f0e' and P.HUE['rhem3'] == '#7f7f7f'
    assert P.scheme_name('rhem3_N2loopN3') == 'SANAA + NN2 + NN3 (in-loop training)'
    assert P.scheme_name('rhem3_N2N3') == 'SANAA + NN2 + NN3 (out-of-loop training)'
    assert len(set(P.HUE.values())) == len(P.HUE)
    c, _ = P.cost_of(dict(scheme='rhem3_N3', Cmeas=1000.0, C_start=100.0, C_refresh=50.0))
    assert c == 850.0
    assert P.cost_of(dict(scheme='rhem3_N3', Cmeas=1000.0, C_adj=700.0))[0] == 700.0
    assert P.cost_of(dict(scheme='rk3', Cmeas=1000.0, C_start=100.0, C_refresh=50.0))[0] == 1000.0
    c, note = P.cost_of(dict(scheme='rhem3', Cmeas=1000.0, C_start=100.0))
    assert c is None and 'C_refresh' in note                       # never a guessed number


def test_1d_rules():
    from ml3d import perf3d as P
    rs = [dict(dt=d, err=2.0 * d ** 3, stable=True, rejected_regime=False, cost=1.0 / d, ref_floor=0.0)
          for d in (0.1, 0.05, 0.025, 0.0125)]
    p, n, lo, hi, loc = P.observed_order(rs)
    assert abs(p - 3.0) < 1e-9 and n == 4                          # every err <= ORDER_ERR_MAX = 1e-2
    v, how = P.cost_at(rs, 1e-4, 'cost')
    assert how == 'interp' and 1.0 / 0.05 < v < 1.0 / 0.025
    v, how = P.cost_at(rs, 1.0, 'cost')
    assert how == 'stability-limited' and v == 10.0
    rs[0]['rejected_regime'] = True                                # rejected-regime rungs are out of every fit
    assert P.observed_order(rs)[1] == 3 and P.cost_at(rs, 1.0, 'cost')[0] == 20.0


def test_plot_set_and_layout():
    _t3d.need_mpl() if hasattr(_t3d, 'need_mpl') else None
    from ml3d import perf3d as P
    d = _t3d.tmpdir()
    try:
        rows = os.path.join(d, 'rows')
        os.makedirs(rows)
        for sc, p, c0 in (('rk3', 3, 50.0), ('ark3', 2, 5.0), ('rhem3', 4, 1e3), ('rhem3_N3', 4, 1.2e3),
                          ('rhem3_N2N3', 4, 1.1e3), ('rhem3_N2loopN3', 4, 1.05e3), ('rhem3_P1', 4, 1e3)):   # exact + P1 rows given, never drawn
            for case in ('TGVL_64', 'TGVL_128'):
                json.dump(_rows(sc, case, p, c0, h=1e-3 if case.endswith('64') else 2.5e-4), open(
                    os.path.join(rows, '%s__%s.json' % (case, sc)), 'w'))
        files = P.make([rows], os.path.join(d, 'plots'))
        base = os.path.join(d, 'plots', 'performance_20261022')
        for case in ('TGVL_64', 'TGVL_128'):                      # F-M once per case family (coarsest grid's folder)
            pn = sorted(os.listdir(os.path.join(base, case, 'png')))
            want = ['F-E_cost.png'] + (['F-M_cost.png'] if case == 'TGVL_64' else []) + ['order.png']
            assert pn == want, pn                                 # no wall-currency figure (Sanaa 2026-10-22)
            assert 'captions.md' in os.listdir(os.path.join(base, case, 'md'))
        assert os.listdir(os.path.join(base, 'max_dt_flows_N64', 'png')) == ['F-D_S_N64.png']
        for dp, _, fns in os.walk(base):                           # PNG only in png/ folders
            if os.path.basename(dp) == 'png':
                assert all(f.endswith('.png') for f in fns)
        o = open(os.path.join(base, 'TGVL_64', 'md', 'order.md')).read()
        assert 'SANAA + NN3' in o and '| 4' in o.replace('4.00', '4')   # p = 4 for the three-step arms
        assert len(files) == 3 + 2 + 2 and not [f for f in files if 'wall' in os.path.basename(f)]
        for dp, _, fns in os.walk(base):                           # no exact-arm series in any figure table / row table
            for f in fns:
                if f.endswith('.md'):
                    t = open(os.path.join(dp, f), encoding='utf-8').read()
                    assert 'SANAA exact' not in t and 'NN1' not in t, (dp, f)
        rows_md = open(os.path.join(base, 'TGVL_64', 'md', 'F-E_cost.md'), encoding='utf-8').read()
        assert all(w in rows_md for w in ('SANAA + NN3', 'out-of-loop', 'in-loop', 'SSP-RK3', 'ARK3'))
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    sys.exit(_t3d.run(sys.modules[__name__]))
