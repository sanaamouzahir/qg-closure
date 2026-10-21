"""ml/validation/fullT.py (Sanaa 20 Oct): full-T validation runs, v2 ML arm vs SANAA-5 exact (rHEM3), measured cost (step_profile).
The ML-arm checks need the v2 nets (HOI_MODELS with estimator3_v2, predictor3_v2) and are skipped without them."""
import os, json, math, numpy as np, pytest
from HighOrderIntegration import paths
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.equations.base import rel_err, Equation
from HighOrderIntegration.ml.validation import fullT as FT
from HighOrderIntegration.ml.validation.aposteriori import _pred_errors
from HighOrderIntegration.benchmark import protocols

HAVE_V2 = os.path.exists(paths.model_path('estimator3_v2')) and os.path.exists(paths.model_path('predictor3_v2'))
needs_v2 = pytest.mark.skipif(not HAVE_V2, reason='v2 nets not under HOI_MODELS')
ARMS_AVAILABLE = ('ML', 'exact') if HAVE_V2 else ('exact',)

@pytest.fixture
def small(monkeypatch, tmp_path):
    """M = 128 (the other validation M), results into a temporary root, 2 repeats"""
    monkeypatch.setattr(FT, 'M', 128); monkeypatch.setattr(paths, 'RESULTS', str(tmp_path)); monkeypatch.setattr(FT, 'REPEATS', 2)
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): monkeypatch.setenv(v, '1')
    return tmp_path

def test_settings_are_the_first_validation_setting_and_arms():
    for fam in FT.FAMILIES:
        f, kw = FT.setting(fam); assert f == fam and kw['M'] == 512
    assert FT.setting('F4')[1]['T'] == 2.0 and FT.equation('F4').T == 2.0          # the validation data's T, not the T = 5 default
    assert FT.setting('F3')[1]['case'] == 'smooth' and FT.setting('F3')[1]['n_exp'] == 0.0
    assert FT.ARMS == {'ML': 'SANAA5-ML-v2', 'exact': 'rHEM3', 'mlPred': 'SANAA5-mlPred', 'mlEst': 'SANAA5-mlEst-v2', 'noML': 'SANAA5-noML', 'mlEstR': 'SANAA5-noML', 'num': 'SANAA5-num'} and set(FT.NT_CHOICE) == set(FT.FAMILIES)
    for fam, nt in FT.NT_CHOICE.items():
        assert nt in (4, 6, 8, 12, 16, 24, 32, 48, 64, 96) and set(FT.NT_REJECTED[fam]) == {n for n in (4, 6, 8, 12, 16, 24, 32, 48, 64, 96) if n < nt}

@pytest.mark.parametrize('arm', ARMS_AVAILABLE)
def test_picard_rate_is_the_only_option_added(arm):
    eq = FT.equation('F1')
    base = REGISTRY[FT.ARMS[arm]](eq, backend=protocols.BACKEND); s = FT.make(arm, eq, 0.9)
    assert 'picard_rate' not in base.opts and s.opts['picard_rate'] == 0.9                 # defaults unchanged; the option is set
    assert {k: v for k, v in s.opts.items() if k != 'picard_rate'} == base.opts
    assert s.opts.get('stop_bound', 'q') == 'q'
    assert s.opts.get('E1', 0.1) == {'ML': 0.2, 'exact': 0.1}[arm]

@pytest.mark.parametrize('arm', ARMS_AVAILABLE)
def test_picard_rate_reaches_the_rho_test(arm, small):
    """rho > picard_rate decides the L refresh (rhem3 corrections): picard_rate 0 refreshes on every contracting pass after the
    first, so the refresh count must move with the option on both arms"""
    eq = FT.equation('F3')
    def refreshes(pr):
        _, s, _, _, _, _ = FT.simulate(arm, eq, 24, pr, False); return s.c.nLrefresh, s.c.nnewton
    r0, r5 = refreshes(0.0), refreshes(0.5)
    assert r0[0] > r5[0], (r0, r5)

@pytest.mark.parametrize('arm', ARMS_AVAILABLE)
def test_explicit_default_rate_is_bit_identical_to_no_option(arm, small):
    eq = FT.equation('F3')
    s0 = REGISTRY[FT.ARMS[arm]](eq, backend=protocols.BACKEND); u0 = s0.advance(eq.u0(), eq.T / 24, eq.T, start='ramp')
    u, s, st, _, _, fail = FT.simulate(arm, eq, 24, 0.5, False)
    assert not fail and np.array_equal(u, u0)
    for k in ('nf', 'nJ', 'nL', 'nS', 'nNN', 'nMAC', 'nnewton', 'npicard', 'nLrefresh', 'npredfb', 'nsubfb', 'nsteps'): assert getattr(s.c, k) == getattr(s0.c, k), k

@pytest.mark.parametrize('arm', ARMS_AVAILABLE)
def test_measured_cost_positive_finite_and_additive(arm, small):
    row, u = FT.run('F1', arm, 0.5, Nt=8)
    assert row['timer_coverage'] == 'ok' and row['same_as_instrumented'] and row['nS_in_phi'] == 0
    for k in ('Cmeas', 'Cmeas_start', 'Cmeas_nostart', 'Cwall', 'wall', 'wall_start', 'wall_nostart'):
        assert math.isfinite(row[k]) and row[k] > 0, (k, row[k])
    assert math.isclose(row['Cmeas_start'] + row['Cmeas_nostart'], row['Cmeas'], rel_tol=1e-12)
    # the definition: sum_k count_k * tau_k / tau_f, tau = per-call times of the run
    tot = sum(row[c] * row[f'us_per_{k}'] for k, c in (('f', 'nf'), ('ft', 'nft'), ('J', 'nJ'), ('L', 'nL'), ('S', 'nS'), ('NN', 'nNN'), ('feat', 'nfeat')) if row[c])
    tot += (row['nfft'] + row['nrfft']) * row['us_per_fft'] if (row['nfft'] + row['nrfft']) else 0.0
    assert math.isclose(tot / row['us_per_f'], row['Cmeas'], rel_tol=1e-9)
    assert row['nsteps'] == 8 - 3 and row['picard_rate'] == row['picard_rate_opt'] == 0.5

def test_error_columns(small, monkeypatch):
    """err_ML_vs_exact = ||u_A(T) - u_B(T)|| / ||u_B(T)|| from the stored states, err_vs_radau against Radau rtol 1e-12"""
    if not HAVE_V2: monkeypatch.setattr(FT, 'ARMS', {'ML': 'SANAA5-num', 'exact': 'rHEM3'})   # the definition, any two arms
    FT.reference('F1')
    uA = FT.run('F1', 'ML', 0.9, Nt=8)[1]; uB = FT.run('F1', 'exact', 0.9, Nt=8)[1]
    out = FT.table(); rows = json.load(open(out['json']))
    assert len(rows) == 2 and {r['arm'] for r in rows} == {'ML', 'exact'}
    want = float(np.linalg.norm(uA - uB) / np.linalg.norm(uB)); assert 0 < want < 1e-2
    for r in rows: assert math.isclose(r['err_ML_vs_exact'], want, rel_tol=1e-12)
    uref = Equation.reference(FT.equation('F1'), FT.equation('F1').T).sol(FT.equation('F1').T)
    eA = {r['arm']: r['err_vs_radau'] for r in rows}
    assert math.isclose(eA['ML'], rel_err(uA, uref), rel_tol=1e-9) and math.isclose(eA['exact'], rel_err(uB, uref), rel_tol=1e-9)
    assert FT.ml_vs_exact(None, uB) != FT.ml_vs_exact(None, uB)        # nan when a state is missing

@needs_v2
def test_pred_used_agrees_with_the_record_rule(small):
    """pred_used (hook: net called, no fallback, no substep redo on the step) == aposteriori's bit-for-bit record rule"""
    eq = FT.equation('F6')
    for Nt in (12, 24):
        rec = []; s = REGISTRY['SANAA5-ML-v2'](eq, backend=protocols.BACKEND, record=rec, picard_rate=0.5)
        st = FT._hooks(s); s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp')
        assert st['pred_used'] == _pred_errors(s, rec)[2]

def test_nonfinite_guard_stops_the_run(small, monkeypatch):
    eq = FT.equation('F1'); s = FT.make('exact', eq, 0.5); st = FT._hooks(s)
    orig = type(s).step; n = [0]
    def bad(self, t, h):
        n[0] += 1; u = orig(self, t, h); return u * np.nan if n[0] == 2 else u
    monkeypatch.setattr(type(s), 'step', bad)
    s2 = FT.make('exact', eq, 0.5); st2 = FT._hooks(s2)
    with pytest.raises(FT.NonFiniteState): s2.advance(eq.u0(), eq.T / 8, eq.T, start='ramp')
    assert n[0] == 2                                                         # stopped at the first non-finite state

def test_table_refuses_pairs_at_different_Nt(small, monkeypatch):
    """review fix 3a: err_ML_vs_exact pairs only rows of the same Nt / T / M"""
    if not HAVE_V2: monkeypatch.setattr(FT, 'ARMS', {'ML': 'SANAA5-num', 'exact': 'rHEM3'})
    FT.run('F1', 'ML', 0.5, Nt=8); FT.run('F1', 'exact', 0.5, Nt=12)
    with pytest.raises(SystemExit, match='differ in Nt'): FT.table()

def test_M_option_default_unchanged_and_separate_folder(monkeypatch):
    """M option (Sanaa 20 Oct, M = 1024 runs): default 512 = the original setting and folder; any other M changes only M and the folder"""
    assert FT.M == 512 and FT._dir('json').endswith(os.path.join('json', 'fullT'))
    s512 = FT.setting('F4')[1]; monkeypatch.setattr(FT, 'M', 1024); s1024 = FT.setting('F4')[1]
    assert s1024 == dict(s512, M=1024) and FT.equation('F4').n == 1024 and FT._dir('json').endswith(os.path.join('json', 'fullT_M1024'))

def test_input_cost_column():
    r = dict(nfeat=10, nfeat_start=0, nfft=4, nrfft=6, nfft_start=0, nrfft_start=0, us_per_feat=30.0, us_per_fft=5.0, us_per_f=100.0)
    assert math.isclose(FT.input_cost_nostart(r), (10 * 30 + 10 * 5) / 100)
    assert FT.input_cost_nostart(dict(r, nfeat=0, nfft=0, nrfft=0)) == 0.0

@needs_v2
def test_attribution_arms_load_the_v2_nets_only_where_named():
    """mlPred = v2 predictor + exact estimate; mlEst = v2 estimator + quintic predictor; theta 0.2; the net map does not leak"""
    import pickle
    eq = FT.equation('F1'); a, b = FT.make('mlPred', eq, 0.5), FT.make('mlEst', eq, 0.5)
    P = pickle.load(open(paths.model_path('predictor3_v2'), 'rb'))['params']
    assert all(np.array_equal(x, y) for x, y in zip(a._ml_pred[0].params(), P)) and not hasattr(a, '_ml_est') and a.opts.get('est', 'exact') == 'exact'
    E = pickle.load(open(paths.model_path('estimator3_v2'), 'rb'))['params']
    assert all(np.array_equal(x, y) for x, y in zip(b._ml_est[0].params(), E)) and not hasattr(b, '_ml_pred') and b.opts['pred'] == 'quintic'
    assert a.opts['E1'] == b.opts['E1'] == 0.2 and 'predictor3_small_h3' not in paths.NET_MAP
    assert FT.nets_of('mlPred', a) == ('', 'predictor3_v2') and FT.nets_of('mlEst', b) == ('estimator3_v2', '')

@pytest.mark.parametrize('arm', ARMS_AVAILABLE)
def test_trace_is_consistent_and_off_by_default(arm, small):
    meta, steps, passes = FT.trace('F6', arm, 0.9, Nt=12)
    assert meta['trace_same_traj'] and len(steps) == 12 - 3
    _, s, _, _, _, _ = FT.simulate(arm, FT.equation('F6'), 12, 0.9, False)
    assert s.c.nsubfb == 0 and sum(x['n_passes'] for x in steps) == len(passes)
    for x in steps: assert x['stop_pass'] >= 0 and math.isclose(x['threshold'], x['e_prev_used'] * meta['theta'])
    for p in passes: assert p['stopped'] == (p['lhs'] <= p['threshold'] or p['stopped_by'] == 'floor')
    assert not os.path.exists(os.path.join(FT._dir('csv'), 'trace', 'never'))       # nothing else written by run()

def test_two_by_two_arms_at_theta_02():
    """the 2 x 2 on the rational base at theta 0.2 + the quintic base: predictor / estimator / theta of every arm"""
    eq = FT.equation('F1'); want = dict(noML=('rational', 'exact'), num=('quintic', 'exact'), mlPred=('ml3', 'exact'), ML=('ml3', 'ml'), mlEstR=('rational', 'ml'), mlEst=('quintic', 'ml'))
    for arm, (pred, est) in want.items():
        if est == 'ml' or pred == 'ml3':
            if not HAVE_V2: continue
        s = FT.make(arm, eq, 0.5)
        assert (s.opts.get('pred', 'rational'), s.opts.get('est', 'exact'), s.opts['E1']) == (pred, est, 0.2), arm
    if HAVE_V2:
        a, b = FT.make('mlEstR', eq, 0.5), FT.make('noML', eq, 0.5)
        assert {k: v for k, v in a.opts.items() if k not in ('est', 'est_model')} == b.opts and FT.nets_of('mlEstR', a) == ('estimator3_v2', '')
