"""tests/test_nn2.py — the NN2 training package (ml/nn2) and its opt-in integration into rhem3.

Cross-boundary checks (L008: the two operands come from independent code paths):
  - the package's d(u_k) against production's RECORDED dup_k (record_passes) at production's own iterates, F3 / F4 / F6;
  - the package's u* against a production pass_tight run's recorded ustar, F3 / F4 / F6;
  - on a variable-step run (varstep, non-uniform history) the recorder's map check against the LIVE dup_k of every pass.
Plus: the recorder never changes a run (bit-identical state, counters and ledger with / without it); the NN2 arm (designs A, B)
runs, books its features under 'feat' and its forward as nn[NN2:<model>]; refusals; velocity conventions; record consistency."""
import os, sys, json, numpy as np, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from HighOrderIntegration import paths
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.linear.solvers import KrylovRational
from HighOrderIntegration.equations.burgers import BurgersConduction1D, BistableBurgers1D
from HighOrderIntegration.equations.advection import Advection1D
from HighOrderIntegration.equations.conduction import Heater1D
from HighOrderIntegration.equations.reaction_transport import BuckleyLeverett1D, TrafficLWR1D, CubicFlux1D
from HighOrderIntegration.io.records import write_records
from HighOrderIntegration.ml.nn2 import stepmap, sample, features as F, train as T, inloop, evaluate as EV

def _eqs():
    return [BurgersConduction1D(M=48, case='smooth', kappa0=0.1, T=0.5), BistableBurgers1D(M=48, T=0.5), Advection1D(M=48, T=0.5)]

def _run(eq=None, Nt=12, **opts):
    eq = eq or BurgersConduction1D(M=48, case='smooth', kappa0=0.1, T=0.5); rec = []
    s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec, **opts); u = s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp'); return eq, s, rec, u

# ------------------------------------------------------------------ independent cross-checks against production ----
@pytest.mark.parametrize('k', [0, 1, 2])
def test_map_equals_production_recorded_dup(k):
    eq = _eqs()[k]; prec = []; eq, s, rec, _ = _run(eq, record_passes=prec)
    s2 = REGISTRY['rHEM3'](eq, backend=KrylovRational); by_t = {float(r['t']): r for r in rec}
    assert len(prec) >= 20
    for q in prec:
        d = stepmap.from_record(s2, by_t[float(q['t_step'])]).d(q['u'])
        assert np.linalg.norm(d - q['dup']) <= 1e-13 * np.linalg.norm(q['dup'])          # measured: 0 (bit for bit)

@pytest.mark.parametrize('k', [0, 1, 2])
def test_ustar_equals_production_pass_tight(k):
    eq = _eqs()[k]; prec = []; eq, s, rec, _ = _run(eq, record_passes=prec, pass_tight=1e-13)
    s2 = REGISTRY['rHEM3'](eq, backend=KrylovRational); by_t = {float(r['t']): r for r in rec}; n = 0
    for q in prec:
        if q['k'] != 0: continue
        r = by_t[float(q['t_step'])]; us, npass, ok = stepmap.from_record(s2, r).solve_exact(r['u1']); n += 1
        assert ok and np.linalg.norm(us - q['ustar']) <= 1e-12 * np.linalg.norm(q['ustar'])    # measured 1e-14 .. 3e-14
        assert stepmap.basin_ok(us, r['u1'], float(r['e_sharp']))[0]
    assert n >= 5

def test_varstep_map_checked_against_live_dup():
    eq = BurgersConduction1D(M=48, case='smooth', kappa0=0.1, T=0.5)
    s = REGISTRY['rHEM3'](eq, backend=KrylovRational, varstep=True); rec = inloop.InLoopRecorder(s, q_min=0.0); s.opts['nn2_recorder'] = rec
    u = s.advance_adaptive(eq.u0(), eq.T, 1e-6); assert np.all(np.isfinite(u))
    assert s.c.nvarstep > 0 and rec.n_map_mismatch == 0 and rec.max_map_relerr <= 1e-13
    U = [r['uniform'] for r in rec.records]; assert 0 in U and len(rec.records) > 20

# ------------------------------------------------------------------ the recorder hook ----
def _ledger(s): return dict(s.c.led.counts)

def test_recorder_is_a_noop_on_the_run():
    eqa = BurgersConduction1D(M=48, case='smooth', kappa0=0.1, T=0.5); s0 = REGISTRY['rHEM3'](eqa, backend=KrylovRational); u0 = s0.advance(eqa.u0(), eqa.T / 12, eqa.T, start='ramp')
    eqb = BurgersConduction1D(M=48, case='smooth', kappa0=0.1, T=0.5); s1 = REGISTRY['rHEM3'](eqb, backend=KrylovRational); rec = inloop.InLoopRecorder(s1, q_min=0.0)
    s1.opts['nn2_recorder'] = rec; u1 = s1.advance(eqb.u0(), eqb.T / 12, eqb.T, start='ramp')
    assert np.array_equal(u0, u1) and _ledger(s0) == _ledger(s1)
    c0, c1 = s0.c.as_dict(), s1.c.as_dict(); assert {k: v for k, v in c0.items() if not k.startswith(('t_', 'w_', 'wall'))} == {k: v for k, v in c1.items() if not k.startswith(('t_', 'w_', 'wall'))}
    assert rec.nsteps >= 9 and len(rec.records) > 20 and rec.n_map_mismatch == 0 and rec.n_basin == 0 and rec.max_map_relerr == 0.0
    assert all(np.isnan(r['eps_run']) and r['net_called'] == 0 for r in rec.records)
    keys = set(sample.RECORD_KEYS); assert keys <= set(rec.records[0])

def test_recorder_schema_and_cstar():
    eq, s, R, _ = _run(); r = R[3]; sm = stepmap.from_record(s, r)
    rc = inloop.InLoopRecorder(s, q_min=0.0); rc.begin_step(r['un'], r['um'], r['uq'], r['t'], r['h'], fn=r['fn'], fm=r['fm'], fq=r['fq'], Jfn=r['upp'])
    u = r['uP'].copy(); d = sm.d(u); rc.on_pass(u, d, None, None, True, 0.5 * d)
    u1 = u + d + 0.5 * d; d1 = sm.d(u1); rc.on_pass(u1, d1, u1 - u, d, False, None)
    rc.end_step(r['u1'], float(r['e_sharp'])); assert len(rc.records) == 2
    ustar, _, _ = sm.solve_exact(r['u1']); assert np.allclose(rc.records[1]['cstar'], ustar - (u1 + d1), atol=1e-10)
    assert rc.records[0]['has_history'] == 0 and rc.records[1]['has_history'] == 1 and np.isfinite(rc.records[0]['eps_run']) and np.isnan(rc.records[1]['eps_run'])

def test_basin_guard_rejects_a_foreign_root():
    eq, s, R, _ = _run(); r = R[3]; ustar, _, _ = stepmap.from_record(s, r).solve_exact(r['u1'])
    assert stepmap.basin_ok(ustar, r['u1'], float(r['e_sharp']))[0]
    assert not stepmap.basin_ok(ustar + 10 * float(r['e_sharp']), r['u1'], float(r['e_sharp']))[0]
    assert not stepmap.basin_ok(ustar, r['u1'], float('nan'))[0]

def test_refusals_lagged_ndot_L_at():
    s = REGISTRY['rHEM3'](Heater1D(M=32, Lvar='lagged'), backend=KrylovRational)
    with pytest.raises(stepmap.NotAFixedMap): inloop.InLoopRecorder(s)
    s = REGISTRY['rHEM3'](Heater1D(M=32), backend=KrylovRational, L_at='pred')
    with pytest.raises(stepmap.NotAFixedMap): stepmap.check_map_ok(s)

def test_history_times_chain():
    eq, s, R, _ = _run(); T_ = sample.history_times(R)
    assert [t[2] for t in T_[:2]] == [-1, -1] and all(t[2] == 1 for t in T_[2:])
    for r, (tm, tq, _) in zip(R[2:], T_[2:]): assert abs(tm - (float(r['t']) - float(r['h']))) < 1e-12 and abs(tq - (float(r['t']) - 2 * float(r['h']))) < 1e-12

# ------------------------------------------------------------------ features / velocity convention ----
def test_velocity_conventions():
    b = BurgersConduction1D(M=32); u = b.u0()
    assert np.allclose(F.velocity(b, u, 0.1, 'transport_speed'), np.abs(u)) and not F.velocity(b, u, 0.1, 'prescribed_only').any()
    for E in (BuckleyLeverett1D(M=32), TrafficLWR1D(M=32), CubicFlux1D(M=32)):
        v = E.u0(); g = np.asarray(E.g_face(), float); gc = g if g.ndim == 0 else 0.5 * (g + np.roll(g, 1))      # face g averaged to the centres
        assert np.allclose(F.velocity(E, v, 0.1, 'transport_speed'), gc * E.dphi(v)) and not F.velocity(E, v, 0.1, 'prescribed_only').any()
    a = Advection1D(M=32); af = a.a_face(0.1); ac = 0.5 * (af + np.roll(af, 1))
    assert np.allclose(F.velocity(a, a.u0(), 0.1, 'prescribed_only'), ac) and np.allclose(F.velocity(a, a.u0(), 0.1, 'transport_speed'), np.abs(ac))
    h = Heater1D(M=32); assert not F.velocity(h, h.u0(), 0.1, 'transport_speed').any()
    assert F.VELOCITY_DEFAULT == 'transport_speed'
    with pytest.raises(ValueError): F.velocity(b, u, 0.1, 'speed')

def test_sampled_records_consistency():
    eq, s, R, _ = _run(); r = R[4]; sm = stepmap.from_record(s, r); rng = np.random.default_rng(1)
    recs, info = sample.records_for_step(sm, r, rng, per_step=8, p_hist=0.5, q_min=0.0)
    assert info['ok'] and len(recs) >= 5
    ustar, _, _ = sm.solve_exact(r['u1'])
    for x in recs:
        g = x['u'] + x['d']; assert np.allclose(x['cstar'], ustar - g, atol=1e-10)
        assert 0.0 <= x['q_loc'] < 1.5 and np.allclose(x['a'], np.abs(x['u']))
        if x['has_history']:
            u_prev = x['u'] - x['D_prev']; assert np.allclose(sm.G(u_prev) - u_prev, x['d_prev'], atol=1e-9)
    assert any(x['has_history'] for x in recs) and any(not x['has_history'] for x in recs)

# ------------------------------------------------------------------ training + the NN2 arm ----
def _records(eq, s, R, vconv='transport_speed'):
    rng = np.random.default_rng(2); out = []
    for i, r in enumerate(R[2:8]):
        rs, _ = sample.records_for_step(stepmap.from_record(s, r), r, rng, per_step=6, p_hist=0.6, q_min=0.0, velocity_convention=vconv); out += rs
    return out

@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, 'MODELS', str(tmp_path / 'models')); eq, s, R, _ = _run(); recs = _records(eq, s, R); root = str(tmp_path / 'sampled')
    for split, part in (('train', recs[: len(recs) * 2 // 3]), ('val', recs[len(recs) * 2 // 3:])):
        write_records(os.path.join(root, split, 'F3', 'x'), part, dict(record_fields=dict(kind='F3', velocity_convention='transport_speed')))
    for name, design in (('nn2_tA', 'A'), ('nn2_tB', 'B')): T.main(name, design=design, width=2, epochs=2, sampled_root=root, out_dir=str(tmp_path / 'out' / name))
    return root

def test_feature_shapes_and_training(models):
    for design, gch, nch in (('A', False, 7), ('B', False, 10), ('A', True, 9), ('B', True, 12)): assert F.n_channels(design, gch) == nch == len(F.channel_names(design, gch))
    for name, design in (('nn2_tA', 'A'), ('nn2_tB', 'B')):
        net, meta = T.load_model(name); man = json.load(open(os.path.join(paths.MODELS, name, 'manifest.json')))
        assert meta['design'] == man['design'] == design and man['velocity_convention'] == meta['velocity_convention'] == 'transport_speed' and net.name == f'NN2:{name}'
        assert (man['macs_per_point'], man['tanh_per_point']) == T.layer_counts(man['cin'], man['width'])

def test_mixed_conventions_refused():
    with pytest.raises(SystemExit): T.record_convention([dict(velocity_convention='transport_speed'), dict(velocity_convention='prescribed_only')])
    with pytest.raises(SystemExit): T.record_convention([dict()])

@pytest.mark.parametrize('name', ['nn2_tA', 'nn2_tB'])
def test_nn2_arm_runs_and_books_costs(models, name):
    eq = BurgersConduction1D(M=48, case='smooth', kappa0=0.1, T=0.5)
    s = REGISTRY['rHEM3-base'](eq, backend=KrylovRational, pass_net=name, pass_stop='corrected_rate', pass_gate=0.2)
    assert s._nn2_pass and s._pass_rules and not s._v3_pass
    rc = inloop.InLoopRecorder(s, q_min=0.0); s.opts['nn2_recorder'] = rc
    u = s.advance(eq.u0(), eq.T / 12, eq.T, start='ramp'); assert np.all(np.isfinite(u))
    keys = {k for (_, k) in s.c.led.counts}; comps = {(c, k) for (c, k) in s.c.led.counts}
    if s.c.nNN > 0:
        assert f'nn[NN2:{name}]' in keys and ('feat', 'feat[_nn2_ch]') in comps
        assert s.c.nMAC >= s.c.nNN * T.load_model(name)[1]['macs_per_point'] * eq.n
    assert rc.n_map_mismatch == 0 and rc.records
    for r in rc.records:
        assert np.isfinite(r['eps_run']) == bool(r['net_called']) and (not r['dropped'] or r['net_called'])
    from HighOrderIntegration.benchmark import group as GR
    sp = GR.nn2_arith_specs(paths.MODELS); assert f'nn[NN2:{name}]' in sp and GR.nn_arith_overrides({}, None, None, 48) == ({}, {})

def test_nn2_drop_corr_records_flag(models):
    eq = BistableBurgers1D(M=48, T=0.5); s = REGISTRY['rHEM3-base'](eq, backend=KrylovRational, pass_net='nn2_tA', pass_stop='drop_corr')
    rc = inloop.InLoopRecorder(s, q_min=0.0); s.opts['nn2_recorder'] = rc; s.advance(eq.u0(), eq.T / 12, eq.T, start='ramp')
    for r in rc.records: assert (not r['dropped']) or (r['net_called'] and np.isfinite(r['eps_run']))
    assert rc.n_dropped == sum(int(r['dropped']) for r in rc.records)

def test_nn2_refusals(models):
    eq = BurgersConduction1D(M=32)
    for bad in (dict(rules_v='legacy_1903709'), dict(anderson=2), dict(L_at='pred'), dict(pass_secant=False)):
        with pytest.raises(ValueError): REGISTRY['rHEM3'](eq, backend=KrylovRational, pass_net='nn2_tA', **bad)
    with pytest.raises(ValueError): REGISTRY['rHEM3'](Heater1D(M=32, Lvar='lagged'), backend=KrylovRational, pass_net='nn2_tA')

def test_training_outputs_and_no_overwrite(models, tmp_path):
    for name in ('nn2_tA', 'nn2_tB'):
        d = tmp_path / 'out' / name
        for f in ('training_curve.csv', 'validation_epsilon.csv', 'validation_epsilon.json'): assert (d / f).is_file()
        assert len((d / 'training_curve.csv').read_text().strip().splitlines()) == 3        # header + 2 epochs
    with pytest.raises(SystemExit): T.main('nn2_tA', design='A', width=2, epochs=1, sampled_root=models)

def test_evaluate_on_trained_models(models, tmp_path):
    md = {m: str(tmp_path / 'ev' / m) for m in ('nn2_tA', 'nn2_tB')}
    out = EV.main(['nn2_tA', 'nn2_tB'], 'sampled:val', sampled_root=models, model_dirs=md)
    assert set(out) == {'nn2_tA', 'nn2_tB'}
    for m, d in md.items():
        for f in ('evaluation_sampled_val.csv', 'evaluation_sampled_val.json', 'comparison_sampled_val.csv'): assert os.path.isfile(os.path.join(d, f))
