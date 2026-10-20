"""The adopted predictor metric (Sanaa R16, 19 Oct): q = ||u_pred - u_1|| / (0.1 e_prev), start-up / later max split,
near-0/0 exclusion, every exclusion counted; evaluate.py (records of a split) and aposteriori.py (simulations) report it."""
import math, numpy as np, pytest
from HighOrderIntegration.ml.validation import predmetric as PM

def _rec(t, h=0.1, e=1e-6, u1=(3.0, 4.0), label='run'):
    return dict(t=t, h=h, e_sharp=e, u1=np.array(u1), label=label)

def test_annotate_index_and_eprev_from_the_previous_constant_step():
    rs = [_rec(0.3, e=1e-6), _rec(0.4, e=2e-6), _rec(0.5, e=3e-6), _rec(0.7, e=4e-6),       # gap at 0.6 (a redone step)
          _rec(0.3, e=9e-6, label='other')]
    PM.annotate(rs)
    assert [r['_k'] for r in rs] == [0, 1, 2, 3, 0]
    assert math.isnan(rs[0]['_eprev']) and rs[1]['_eprev'] == 1e-6 and rs[2]['_eprev'] == 2e-6
    assert math.isnan(rs[3]['_eprev'])                              # predecessor is not the previous constant step
    assert math.isnan(rs[4]['_eprev'])                              # first record of its own run
    assert PM.tol(rs[2]) == pytest.approx(0.1 * 2e-6)

def test_record_q_status_and_value():
    a, b = PM.annotate([_rec(0.3, e=1e-6), _rec(0.4, e=2e-6)])
    assert PM.record_q(a, 1e-7, 1e-3)[0] == 'no_eprev'
    s, q, k = PM.record_q(b, 2e-7, 1e-3); assert s == 'ok' and k == 1 and q == pytest.approx(2e-7 / 1e-7)
    assert PM.record_q(b, 2e-7, 5e-8)[0] == 'excl_00'               # rational error below the tolerance 0.1 e_prev = 1e-7
    assert PM.record_q(b, 2e-7, 4e-10)[0] == 'excl_00'              # ... and below 1e-10 ||u_1|| = 5e-10
    assert PM.record_q(b, 2e-7, None)[0] == 'ok'                    # rational error unknown: no 0/0 test
    assert PM.record_q(a, 2e-7, 4e-10)[0] == 'excl_00'              # without e_prev the absolute floor still applies

def test_summarize_split_and_counts():
    items = [('ok', 0.5, 0), ('ok', 20.0, 1), ('ok', 0.2, 3), ('ok', 3.0, 4), ('ok', 5.0, 5), ('no_eprev', math.nan, 0), ('excl_00', math.nan, 7)]
    s = PM.summarize(items)
    assert s['n'] == 5 and s['n_no_eprev'] == 1 and s['n_excl_00'] == 1 and s['n_start'] == 2 and s['n_later'] == 3
    assert s['med'] == 3.0 and s['frac_lt1'] == pytest.approx(2 / 5) and s['max_start'] == 20.0 and s['max_later'] == 5.0
    assert s['p95'] == pytest.approx(np.percentile([0.5, 20, 0.2, 3, 5], 95))
    e = PM.summarize([]); assert e['n'] == 0 and math.isnan(e['med']) and math.isnan(e['max_start'])
    assert set(PM.columns('tolq', s)) == {f'tolq_{k}' for k in PM.FIELDS}

@pytest.fixture(scope='module')
def heater_records():
    from HighOrderIntegration.equations import Heater1D
    from HighOrderIntegration.integrators.registry import REGISTRY
    from HighOrderIntegration.integrators.linear.solvers import KrylovRational
    p = Heater1D(M=64); rec = []; s = REGISTRY['rHEM3'](p, backend=KrylovRational, record=rec); s.advance(p.u0(), p.T / 16, p.T, start='ramp')
    for r in rec: r.update(kind='F1', N=16, label='F1_heater__N64_Nt16_t1')
    return rec

def test_evaluate_reports_the_adopted_metric(heater_records):
    from HighOrderIntegration.ml.validation import evaluate as EV
    recs = PM.annotate([dict(r) for r in heater_records])
    cells = EV.predictor_cells('predictor3_small_h3', recs); (k, d), = cells.items()
    assert k == ('F1', 64, 16) and d['count'] == len(recs) > 3
    assert d['tolq_n'] + d['tolq_n_no_eprev'] + d['tolq_n_excl_00'] == d['count']           # every record accounted for
    assert d['tolq_n_no_eprev'] >= 1 and d['tolq_n_start'] + d['tolq_n_later'] == d['tolq_n']
    assert d['tolq_med'] > 0 and d['tolq_p95'] >= d['tolq_med'] and 0 <= d['tolq_frac_lt1'] <= 1
    # independent recomputation of one record's q from the raw fields
    from HighOrderIntegration.ml.features import pred_channels3, quintic_u
    net, meta = EV.load_net('predictor3_small_h3'); r, rp = recs[4], recs[3]
    ch, sQ = pred_channels3(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], float(r['h']), r['kappa'], float(r['dx']))
    uML = quintic_u(r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], float(r['h'])) + sQ * net.forward(ch[list(meta['channels'])][None])[0, 0]
    assert PM.record_q(r, np.linalg.norm(uML - r['u1']), np.linalg.norm(r['uP'] - r['u1']))[1] == pytest.approx(np.linalg.norm(uML - r['u1']) / (0.1 * rp['e_sharp']))
    # the ratio view is unchanged
    assert EV.evaluate_predictor('predictor3_small_h3', recs)[k] == (d['med_ratio'], d['max_ratio'], d['med_quintic_ratio'], d['count'], d['skipped'])
    assert d['rat_tolq_n'] + d['rat_tolq_n_no_eprev'] + d['rat_tolq_n_excl_00'] == d['count']

def test_aposteriori_row_carries_the_adopted_metric():
    from HighOrderIntegration.equations import Heater1D
    from HighOrderIntegration.ml.validation import aposteriori as AP
    r = AP.one(Heater1D(M=64), 'F1', 16, 'SANAA5-ML', 'SANAA5-noML')
    assert r['pred_tolq_n'] + r['pred_tolq_n_no_eprev'] + r['pred_tolq_n_excl_00'] == r['pred_n'] == r['n_records']
    assert r['pred_tolq_n_unmatched'] == 0 and r['pred_tolq_med'] > 0 and 0 <= r['pred_tolq_frac_lt1'] <= 1
    assert r['pred_tolq_ref'] == 'rational' and r['noml_tolq_n'] > 0 and r['noml_tolq_n_start'] + r['noml_tolq_n_later'] == r['noml_tolq_n']
    rq = AP.one(Heater1D(M=64), 'F1', 16, 'SANAA5-ML', 'SANAA5-num')                           # R17 no-ML arm: quintic predictor
    assert rq['pred_tolq_ref'] == 'quintic' and rq['pred_tolq_n_unmatched'] == 0
    assert rq['pred_tolq_n'] + rq['pred_tolq_n_no_eprev'] + rq['pred_tolq_n_excl_00'] == rq['n_records']
    r0 = AP.one(Heater1D(M=64), 'F1', 8, 'SANAA5-noML', 'SANAA5-noML')
    assert r0['pred_tolq_n'] == 0 and math.isnan(r0['pred_tolq_med'])                         # no network: empty, not invented

def test_dropped_arm_refused_and_left_out_of_tables(tmp_path, monkeypatch):
    from HighOrderIntegration.ml.validation import aposteriori as AP
    from HighOrderIntegration.benchmark import compare
    assert 'SANAA5-ML-clean' in compare.DROPPED_ARMS
    with pytest.raises(SystemExit): AP.main(['table', 'ML=SANAA5-ML-clean'])

def test_onepass_fraction_and_missing_fields_note():
    r1 = dict(rate0=0.01, e_prev_used=1e-6, theta=0.2, npass=1, nd1=1e-5, uP=np.array([3.0, 4.0]), u1=np.array([3.0, 4.0]))
    # tol_pass = max(0.2 * 1e-6 / 0.01, 1e-9 * 6) = 2e-5
    assert PM.tol_pass(r1) == pytest.approx(2e-5)
    o = PM.onepass([(r1, 1e-5), (r1, 3e-5)]); assert o['onepass_frac'] == 0.5 and o['onepass_n'] == 2 and o['onepass_n_missing'] == 0 and o['onepass_note'] == ''
    old = dict(uP=np.array([1.0]), u1=np.array([1.0]))                               # a record generated before R19
    m = PM.onepass([(old, 1e-5)]); assert math.isnan(m['onepass_frac']) and m['onepass_n_missing'] == 1 and 'stop fields missing' in m['onepass_note']
    nn = dict(r1, rate0=float('nan')); u = PM.onepass([(nn, 1e-5)]); assert u['onepass_n'] == 0 and 'not stopped by the rate test' in u['onepass_note']

def test_aposteriori_reports_onepass_from_the_run_records():
    from HighOrderIntegration.equations import Heater1D
    from HighOrderIntegration.ml.validation import aposteriori as AP
    r = AP.one(Heater1D(M=64), 'F1', 16, 'SANAA5-ML', 'SANAA5-num')
    assert r['pred_onepass_n'] > 0 and 0 <= r['pred_onepass_frac'] <= 1 and r['pred_onepass_n_missing'] == 0
    assert r['noml_onepass_n'] > 0 and 0 <= r['noml_onepass_frac'] <= 1                # (SANAA5-num at Nt 16 takes 2 passes per step: 0 is a valid value)
