"""comparator lane (Sanaa spec 19 Oct night + R13): no-ML arm key, timers / measured weights, repeats, reference
(banded Radau, floor, Cole-Hopf, cache at M >= 512), ladder stop, saved states / snapshots, q_loc, row checklist, T7."""
import os, json, math, tempfile, numpy as np, pytest
from HighOrderIntegration import paths
from HighOrderIntegration.equations import Heater1D, BurgersConduction1D
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.integrators.base import Counters
from HighOrderIntegration.benchmark import group, instrument, refcache
from HighOrderIntegration.benchmark.protocols import run_one
from HighOrderIntegration.ml.training import splits

@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(paths, 'RESULTS', tempfile.mkdtemp())
    for v in instrument.THREAD_VARS: monkeypatch.setenv(v, '1')
    monkeypatch.setenv('HOI_EXPECT_BACKEND', 'banded'); monkeypatch.delenv('HOI_EXPECT_GIT', raising=False)
    monkeypatch.setattr(group, 'REPEATS', 1); monkeypatch.setattr(group, 'WARMUP', 0)
    return paths.RESULTS

def _setting(fam='F1', **kw): return (fam, dict(kw), splits.CAMPAIGN_LADDER)

# ---- 1. the arms (Sanaa's arms.patch, R17): skipped until the patch is in the tree ----
ARMS = ('SANAA5-num', 'SANAA5-mlPred', 'SANAA5-mlEst', 'SANAA5-ML', 'SANAA5-ML-only')
@pytest.mark.skipif('SANAA5-num' not in REGISTRY, reason="arms.patch (R17) not applied yet")
def test_num_arm_is_quintic_predictor_embedded_estimator_theta_02():
    p = Heater1D(M=32); a = REGISTRY['SANAA5-num'](p)
    assert a.opts['pred'] == 'quintic' and a.opts.get('est', 'exact') == 'exact' and a.opts['E1'] == 0.2
    assert not hasattr(a, '_ml_pred') and not hasattr(a, '_ml_est')
    for k, v in (('L_at', 'iterate'), ('est_check', 32), ('first_step', 'estimate')): assert a.opts[k] == v

def test_no_benchmarker_noml_key_besides_the_arms():
    assert 'SANAA5-noML-poly' not in REGISTRY          # R17: the no-ML arm is SANAA5-num; no extra key

# ---- 2. timers never change what is counted ----
@pytest.mark.parametrize('scheme', ['SANAA5-ML', 'ARK3', 'BDF4', 'ETDRK4'])
def test_instrumented_run_has_identical_counts(env, scheme):
    p = Heater1D(M=32); p.ref_at(p.T); N = 8
    plain = run_one(p, scheme, N); row, s, T, loaded = group._instrumented(scheme, lambda: run_one(p, scheme, N))
    for k in Counters.FIELDS:
        if k != 'wall': assert row[k] == plain[k], k
    assert row['err'] == plain['err'] and row['cost'] == plain['cost']
    f = instrument.timing_fields(s, T, row)
    assert row['t_f'] > 0 and f['calls_f'] == row['nf'] and np.isfinite(f['t_f1'])           # t_f, t_phi, t_NN, w_phi, w_NN: the v5 core's
    if row['nJ']: assert f['t_J'] > 0 and np.isfinite(f['w_J'])
    if row['nL']: assert f['t_L'] > 0 and np.isfinite(f['w_L'])
    if row['nphi']: assert row['t_phi'] > 0 and np.isfinite(row['w_phi']) and f['nS_in_phi'] == 0 and row['nkryphi'] > 0   # R13: phi solves record-only
    if row['nMAC']: assert row['t_NN'] > 0 and np.isfinite(row['w_NN']) and len(loaded) == 2
    assert f['timer_overhead_s'] > 0 and np.isfinite(f['wall_start']) and f['wall_start'] < row['wall']

def test_repeats_report_minimum_and_counts_agree(env, monkeypatch):
    monkeypatch.setattr(group, 'REPEATS', 3); monkeypatch.setattr(group, 'WARMUP', 1)
    p = Heater1D(M=32); prov = refcache.prepare(p)
    r = group.run_one_counted(p, 'ARK3', 64, group='g', refprov=prov)
    reps = json.loads(r['wall_reps']); assert r['n_repeats'] == 3 and r['wall'] == min(reps) and np.isfinite(r['wall_warmup'])
    assert r['repeat_counts_identical'] is True

# ---- 3. the reference ----
def test_banded_radau_reference_and_floor():
    p = Heater1D(M=64); sol, m = refcache.compute(p); dense = p.reference()
    assert np.linalg.norm(sol.sol(p.T) - dense.sol(p.T)) / np.linalg.norm(dense.sol(p.T)) < 1e-10      # same reference to its tolerance
    assert 0 < m['floor'] < 1e-8 and m['kind'] == 'radau' and 'banded' in m['solver']
    from HighOrderIntegration.equations import operators as op
    J = op.banded_jacobian(lambda v: p.jvp(p.u0(), v, 0.0), p.n, p.jac_bw)
    assert np.array_equal(refcache._to_sparse(J).toarray(), J.toarray())

def test_cole_hopf_reference_provenance():
    p = BurgersConduction1D(M=64, case='sindecay', mean=2.0, amp=1.0, kappa0=0.2, n_exp=0.0)
    prov = refcache.prepare(p)                         # Sanaa ruling 2026-10-20 (option A): Radau is the error reference here too
    assert prov['ref_kind'] == 'radau' and prov['ref_rtol'] == 1e-12 and np.isfinite(prov['ref_semidisc_dist']) and 0 < prov['ref_floor'] < 1e-8
    assert np.array_equal(p.ref_at(p.T), p.cole_hopf(p.T))           # the equation's own ref_at still returns the series (recorded extra)

def test_cache_required_at_M512_and_roundtrip(env, monkeypatch):
    with pytest.raises(FileNotFoundError): refcache.prepare(Heater1D(M=512))
    p = Heater1D(M=32); path, how = refcache.build(p); assert how.startswith('built')
    q = Heater1D(M=32); prov = refcache.prepare(q, mmin=32); assert prov['ref_path'] == path
    fresh = Heater1D(M=32); sol, _ = refcache.compute(fresh)
    assert np.array_equal(q.ref_at(q.T), sol.sol(q.T)) and np.isfinite(prov['ref_floor'])
    other = Heater1D(M=32, S=150.0); monkeypatch.setattr(refcache, 'cache_path', lambda eq, rtol=1e-12: path)
    with pytest.raises(RuntimeError): refcache.install(other)

# ---- 4. ladder, states, snapshots, unstable rungs ----
def test_ladder_stops_at_two_stable_rungs_below_floor(env, monkeypatch):
    errs = {4: 1e-3, 8: 1e-8, 16: 5e-10, 32: 2e-9, 64: 1e-10, 128: 1e-11, 256: 1e-12}; seen = []
    def fake(eq, scheme, Nt, group=None, refprov=None):
        seen.append(Nt); return dict(label=eq.label(Nt=Nt), scheme=scheme, N=Nt, dt=eq.T / Nt, err=errs[Nt], stable=True, rejected_regime=False)
    monkeypatch.setattr(group, 'run_one_counted', fake); monkeypatch.setattr(group, '_save_checked', lambda r, g: None)
    monkeypatch.setattr(group, 'stability_limit', lambda *a, **k: dict(dt_max=0.1, capped=True))
    group.run_pair('g', _setting(M=32), 'ARK3', verbose=False)
    assert seen == [4, 8, 16, 32, 64]                  # 16 and 64 are the two below 1e-9 (32 is above it again)

def test_rows_states_snapshots_and_checklist(env):
    group.run_pair('T0campaign', _setting(M=32), 'rHEM3', verbose=False)
    from HighOrderIntegration.io.records import read_rows
    rows = read_rows(paths.rows_dir('T0campaign')); assert rows
    for r in rows:
        assert instrument.check_row(r, raise_on_fail=False) == []
        assert os.path.exists(r['state_path']) and np.load(r['state_path'])['u'].shape == (32,)
        z = np.load(r['snapshot_path']); assert 0 < len(z['t']) <= 65 and z['u'].shape[1] == 32
        assert r['q_loc'] in (None, '') and r['ref_kind'] == 'radau' and str(r['ref_path']).startswith('in-memory')   # q_loc: convective families only (envelope.py)
    group.run_pair('T1', _setting(M=32), 'SSPRK3', verbose=False)
    t1 = read_rows(paths.rows_dir('T1')); assert all(not r.get('snapshot_path') for r in t1)
    bad = [r for r in t1 if not r['stable']]; assert bad and all(r['reason'] for r in bad)   # unstable rungs kept, with the reason

def test_exprb43_jacobian_tangents_per_step(env):
    p = Heater1D(M=32); prov = refcache.prepare(p)
    r = group.run_one_counted(p, 'EXPRB43', 4, group='g', refprov=prov)
    assert r['nJ_per_step'] == r['nJ_per_step_expected'] == 4.0 and r['nkryphi'] > 0 and instrument.check_row(r, raise_on_fail=False) == []

# ---- 5. q_loc and the checklist ----
def test_q_loc_on_rows_from_the_core_envelope(env):
    from HighOrderIntegration.benchmark import envelope
    assert abs(envelope.q_points(np.array([0.97]), np.array([0.0]))[0] - 1.0) < 0.02     # C* = 0.97 at D = 0 (INVESTIGATION_cfl_envelope.md)
    p = BurgersConduction1D(M=64); prov = refcache.prepare(p)
    r = group.run_one_counted(p, 'ARK3', 8, group='g', refprov=prov); assert r['q_loc'] == envelope.q_loc(p, p.T / 8) > 0

def test_check_row_fails_loudly(env):
    p = Heater1D(M=32); prov = refcache.prepare(p)
    good = group.run_one_counted(p, 'ARK3', 64, group='g', refprov=prov)
    assert instrument.check_row(good, raise_on_fail=False) == []
    for k, v, msg in (('backend', 'krylov', 'backend'), ('threads_omp', '4', 'OMP'), ('nkryphi', 3, 'nkryphi'), ('git_hash', 'unknown', 'git'),
                      ('repeat_counts_identical', False, 'repeats')):
        with pytest.raises(instrument.RowCheckError, match=msg if msg != 'repeats' else 'repeats'): instrument.check_row(dict(good, **{k: v}))
    bad = dict(good); del bad['t_f']
    with pytest.raises(instrument.RowCheckError, match='t_f missing'): instrument.check_row(bad)
    with pytest.raises(instrument.RowCheckError, match='expected'): instrument.check_row(good, expect_git='0000000000')

def test_T7_extended_to_1024_and_still_disjoint():
    Ms = sorted({kw['M'] for _, kw, _ in splits.settings('T7')}); assert Ms[-1] == 1024 and 512 in Ms and len(splits.settings('T7')) == 9
    assert not (splits.labels('T7') & (splits.labels('train') | splits.labels('val')))

def test_T0_dropped_and_T3_only_new_settings():
    assert group.pairs('T0', ['ARK3']) == []
    P = group.pairs('T3', ['ARK3']); assert len(P) == 2 and all(st[0] == 'F3' and st[1]['case'] == 'sindecay' for _, st, _ in P)
    assert len(group.pairs('T3sweep', ['ARK3'])) == 29

def test_net_map_points_the_arms_at_other_nets(monkeypatch):
    monkeypatch.setattr(paths, 'NET_MAP', {'estimator3': 'estimator3_clean', 'predictor3_small_h3': 'predictor3_small_h3_clean'})
    p = Heater1D(M=32); p.ref_at(p.T)
    row, s, T, loaded = group._instrumented('SANAA5-ML', lambda: run_one(p, 'SANAA5-ML', 8))
    assert sorted(os.path.basename(os.path.dirname(x)) for x in loaded) == ['estimator3_clean', 'predictor3_small_h3_clean']
    monkeypatch.setattr(paths, 'NET_MAP', {})
    _, _, _, loaded0 = group._instrumented('SANAA5-ML', lambda: run_one(p, 'SANAA5-ML', 8))
    assert sorted(os.path.basename(os.path.dirname(x)) for x in loaded0) == ['estimator3', 'predictor3_small_h3']
