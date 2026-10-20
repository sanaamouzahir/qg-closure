"""ML round 2, lane ML-1c (regime features, arm SANAA5-ML-reg). Checks:
  1. default inputs are bit-identical to v2: pred_inputs3 / record_inputs3 without the 'reg' meta return pred_channels3
     exactly, and a full scheme run with a v2-style (10-channel) net is bit-identical to the pre-patch code path;
  2. record-time features == run-time features: the scheme's live inputs (feat_probe hook, rhem3.py) equal the inputs
     rebuilt from the written records (iter_records with the derived e_prev, equation rebuilt from meta kwargs), bit for bit,
     on F1 (C = 0), F3 (C = |u|) and F6 (C = |a(x,t)|); every step on which the net ran has a derivable e_prev;
  3. the regime normalisation is fitted on train only and applied unchanged to val (JAX trainer; skips without jax);
  4. the e_prev predecessor rule (predmetric, ONE derivation), convection_speed, the sd floor;
  5. est='ml': the channel's training input (the ML-2 estimate of the predecessor record) == the run-time e_prev, bit for bit;
  6. R13: the feature build is timed into t_NN; F5's velocity (a conduction evaluation) is counted as one f."""
import os, shutil, tempfile, contextlib, numpy as np
from HighOrderIntegration import paths
from HighOrderIntegration.ml import features as F
from HighOrderIntegration.ml.models import Net, Conv1dP, Dense
from HighOrderIntegration.ml.training import datasets
from HighOrderIntegration.integrators.sanaa import RHEM3
from HighOrderIntegration.integrators.linear.solvers import KrylovRational
from HighOrderIntegration.integrators.registry import REGISTRY
from HighOrderIntegration.equations import FAMILIES
from HighOrderIntegration.io.records import write_records
from HighOrderIntegration.io.naming import run_label

@contextlib.contextmanager
def _roots():
    tmp = tempfile.mkdtemp(prefix='hoi_reg_'); old = (paths.DATA, paths.DATA_LEGACY, paths.MODELS)
    paths.DATA, paths.DATA_LEGACY, paths.MODELS = os.path.join(tmp, 'data'), os.path.join(tmp, 'data_legacy'), os.path.join(tmp, 'models')
    try: yield tmp
    finally: paths.DATA, paths.DATA_LEGACY, paths.MODELS = old; shutil.rmtree(tmp, ignore_errors=True)

REG_META = dict(features='reg', reg_mu=np.array([0.05, 0.4, -3.0]), reg_sd=np.array([0.1, 0.5, 1.5]), reg_names=list(F.REG_NAMES))

def _save_net(tag, cin, meta_extra=None, scale=0.02, seed=3):
    """a tiny2 predictor3_<tag> with small random weights (the run stays on the quintic's branch but every channel matters)"""
    rng = np.random.default_rng(seed); net = Net([Conv1dP(cin, 2, 3, rng), Conv1dP(2, 1, 3, rng, act='none')])
    for p in net.params(): p[...] = rng.standard_normal(p.shape) * scale
    os.makedirs(os.path.dirname(paths.model_path(f'predictor3_{tag}')), exist_ok=True)
    meta = dict(macs_per_point=net.macs_per_point(), arch='tiny2', version=3, channels=list(range(cin))); meta.update(meta_extra or {})
    net.save(paths.model_path(f'predictor3_{tag}'), meta=meta)

def _run(eq, tag, Nt, probe=None, rec=None, est=None):
    kw = dict(est='ml', est_model=est, est_check=32) if est else {}
    s = RHEM3(eq, backend=KrylovRational, solver='hybrid', pred='ml3', pred_model=tag, L_at='iterate', first_step='estimate', E1=0.2,
              record=rec, feat_probe=probe, **kw)
    u = s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp'); return u, s

def _rand_record(n=24, seed=0):
    rng = np.random.default_rng(seed); r = {k: 1.0 + 0.1 * rng.standard_normal(n) for k in ('uq', 'um', 'un', 'fq', 'fm', 'fn', 'kappa')}
    r.update(h=0.01, dx=2 * np.pi / n, t=0.1); return r

# ---- 1. default = v2, bit for bit ----
def test_default_inputs_are_pred_channels3():
    r = _rand_record(); args = (r['uq'], r['um'], r['un'], r['fq'], r['fm'], r['fn'], r['h'], r['kappa'], r['dx'])
    ref, sref = F.pred_channels3(*args)
    for meta in (None, {}, dict(channels=list(range(10)), arch='small', version=3)):
        ch, sQ = F.pred_inputs3(*args, meta=meta); assert np.array_equal(ch, ref) and sQ == sref and ch.shape == (10, 24)
        ch2, sQ2 = F.record_inputs3(r, meta); assert np.array_equal(ch2, ref) and sQ2 == sref
    ch, _ = F.pred_inputs3(*args, meta=REG_META, speed=np.zeros(24), e_prev=1e-6)
    assert ch.shape == (13, 24) and np.array_equal(ch[:10], ref)

def test_v2_scheme_run_bit_identical_to_prepatch_path():
    """a 10-channel net (no 'features' in meta) through the patched rhem3 == the pre-patch call pred_channels3(...)"""
    with _roots():
        _save_net('v2dummy', 10)
        eq = FAMILIES['F3'](M=32, kappa0=0.2, T=0.3); u_new, s_new = _run(eq, 'v2dummy', 24)
        orig = F.pred_inputs3
        try:
            F.pred_inputs3 = lambda uq, um, un, fq, fm, fn, h, kappa, dx, **kw: F.pred_channels3(uq, um, un, fq, fm, fn, h, kappa, dx)
            u_old, s_old = _run(FAMILIES['F3'](M=32, kappa0=0.2, T=0.3), 'v2dummy', 24)
        finally: F.pred_inputs3 = orig
        cn, co = ({k: v for k, v in s.c.as_dict().items() if k not in ('wall', 't_f', 't_phi', 't_NN', 't_fft', 't_feat', 'w_phi', 'w_NN', 'w_fft', 'w_feat')} for s in (s_new, s_old))   # timers are measurements
        assert np.array_equal(u_new, u_old) and cn == co
        assert s_new.c.nMAC > 0                                            # the net really ran

def test_iter_records_default_unchanged():
    """keys=None (every trainer's default) yields no derived fields"""
    with _roots():
        eq = FAMILIES['F1'](M=16, T=0.05); rec = []; _run_exact(eq, 8, rec)
        _write(eq, 'train', 8, rec)
        for r in datasets.iter_records('train', clean_records=False): assert not ({'e_prev_in', '_eprev', '_k', '_kwargs'} & set(r))

def _run_exact(eq, Nt, rec):
    s = REGISTRY['rHEM3'](eq, backend=KrylovRational, record=rec); s.advance(eq.u0(), eq.T / Nt, eq.T, start='ramp'); return s

def _write(eq, split, Nt, rec, kw=None):
    label = run_label(eq, Nt=Nt); d = os.path.join(paths.data_dir(split, eq.family), label)
    recs = [{k: r[k] for k in datasets.RECORD_KEYS if k in r} for r in rec]
    meta = dict(label=label, split=split, family=eq.family, kwargs=kw if kw is not None else dict(M=eq.M), M=eq.M, n=eq.n, Nt=Nt, finished=True,
                nrecords=len(recs), record_fields=dict(kind=eq.family, N=Nt, label=label))
    write_records(d, recs, meta); return d

# ---- 2. record-time == run-time ----
CASES = [('F1', dict(M=32, T=0.1), 24), ('F3', dict(M=32, kappa0=0.2, T=0.3), 24), ('F6', dict(M=32, T=0.3), 24)]

def _save_estimator(name, seed=5):
    rng = np.random.default_rng(seed); net = Net([Dense(9, 16, rng), Dense(16, 16, rng), Dense(16, 1, rng, act='none')])
    for p_ in net.params(): p_[...] = rng.standard_normal(p_.shape) * 0.1
    os.makedirs(os.path.dirname(paths.model_path(name)), exist_ok=True)
    net.save(paths.model_path(name), meta=dict(mu=np.zeros(9), sd=np.ones(9) * 3.0, macs=net.macs()))

def _check_record_vs_run(est):
    with _roots():
        _save_net('regdummy', 13, dict(REG_META, e_prev_est=est or 'exact'))
        if est: _save_estimator(est)
        for fam, kw, Nt in CASES:
            eq = FAMILIES[fam](**kw); probe, rec = [], []
            u, s = _run(eq, 'regdummy', Nt, probe=probe, rec=rec, est=est)
            assert u is not None and np.all(np.isfinite(u)) and len(probe) >= Nt // 2, (fam, len(probe))
            _write(eq, 'train', Nt, rec, kw=kw)
            R = {(round(float(r['t']), 12), round(float(r['h']), 12)): r for r in
                 datasets.iter_records('train', families=[fam], clean_records=False, e_prev_source=est or 'exact')}
            _, meta = s._ml_pred; CH = meta['channels']; matched = 0
            for p in probe:
                r = R.get((round(p['t'], 12), round(p['h'], 12)))
                if r is None: continue                                     # a step that was later rejected (no record)
                assert np.isfinite(r['e_prev_in']), (fam, p['t'])         # the net ran -> e_prev existed -> derivable from the records
                ch, _ = F.record_inputs3(r, meta)
                assert np.array_equal(ch[CH], p['ch']), (fam, p['t'], np.abs(ch[CH] - p['ch']).max())
                matched += 1
            assert matched >= Nt // 2, (fam, matched)
            from HighOrderIntegration.ml.validation import aposteriori as ap, evaluate as ev
            _, _, used, skipped = ap._pred_errors(s, rec)                 # a posteriori re-evaluation reproduces the run's predictions
            assert skipped == 0 and used >= matched - s.c.npredfb - s.c.npredguard and used > 0, (fam, used, matched)
            cells = ev.predictor_cells('predictor3_regdummy', list(R.values()))
            assert all('tolq_med' in d and 'reg_n_no_eprev_channel' in d for d in cells.values())
            C = p['ch'][10]
            if fam == 'F1': assert np.allclose(C, (0.0 - REG_META['reg_mu'][0]) / REG_META['reg_sd'][0])     # C = 0 on conduction
            else: assert np.ptp(C) > 0                                                                         # a real speed field

def test_record_time_features_equal_run_time():
    _check_record_vs_run(None)

def test_record_time_features_equal_run_time_ml_estimator():
    """est='ml' (the arm's setting): the training channel is the ML-2 estimate of the predecessor record (rhem3 arithmetic)"""
    _check_record_vs_run('estimator3_dummy')

# ---- 3. normalisation: train only ----
def test_reg_norm_fit_on_train_only():
    try:
        import jax  # noqa: F401
        from HighOrderIntegration.ml.training import train_predictor_jax as tpj
    except ImportError: return
    with _roots():
        eq_t = FAMILIES['F3'](M=16, kappa0=0.2, T=0.2); rec = []; _run_exact(eq_t, 16, rec); _write(eq_t, 'train', 16, rec, kw=dict(M=16, kappa0=0.2, T=0.2))
        eq_v = FAMILIES['F6'](M=16, T=0.2); rec = []; _run_exact(eq_v, 16, rec); _write(eq_v, 'val', 16, rec, kw=dict(M=16, T=0.2))
        G, info, _ = tpj.load_groups('train', None, features='reg', e_prev_est='exact')
        mu, sd = np.array(info['reg_norm']['mu']), np.array(info['reg_norm']['sd'])
        A = np.concatenate([a for a, _ in G.values()]); z = A[:, 10:]
        assert A.shape[1] == 13 and np.all(np.isfinite(A))
        for c in range(2): assert abs(z[:, c].mean()) < 1e-9 and abs(z[:, c].std() - 1) < 1e-6   # standardised on train (every point finite)
        Gv, vinfo, _ = tpj.load_groups('val', None, features='reg', reg_norm=(mu, sd), e_prev_est='exact')
        assert vinfo['reg_norm']['mu'] == info['reg_norm']['mu']              # val uses the TRAIN statistics
        recs = list(datasets.iter_records('val', e_prev_source='exact'))
        raw, _ = F.record_inputs3(recs[0], dict(features='reg', reg_mu=None, reg_sd=None))
        Av = np.concatenate([a for a, _ in Gv.values()])
        assert np.allclose(Av[0, 10:12], (raw[10:12] - mu[:2, None]) / sd[:2, None], rtol=0, atol=1e-12)
        G0, _, _ = tpj.load_groups('train', None)                                    # default: the 10 v2 channels
        assert next(iter(G0.values()))[0].shape[1] == 10

# ---- 4. helpers ----
def test_eprev_rule_speed_floor():
    from HighOrderIntegration.ml.validation import predmetric
    t = np.array([0.0, 0.1, 0.3, 0.4, 0.5]); h = np.full(5, 0.1); e = np.array([1., 2., 3., -1., 4.])
    out = datasets._regime_eprev(dict(t=t, h=h, e_sharp=e), range(5), 'exact')
    ep = [out[i][2] for i in range(5)]
    assert np.isnan(ep[0]) and ep[1] == 1.0 and np.isnan(ep[2]) and ep[3] == 3.0 and np.isnan(ep[4])   # gap at 2; e_sharp <= 0 is missing
    lite = predmetric.annotate([dict(t=t[i], h=h[i], e_sharp=e[i]) for i in range(5)])
    assert all((np.isnan(a) and np.isnan(r['_eprev'])) or a == r['_eprev'] for a, r in zip(ep, lite))     # the same rule as the metric
    eq = FAMILIES['F6'](M=16, A=1.0, nu=0.5); a = F.convection_speed(eq, eq.u0(), 0.2)
    assert np.allclose(a, np.abs(np.sin(eq.x)) * np.cos(0.5 * eq.dx) * np.exp(-0.1), atol=1e-14)          # face mean of A sin(x) e^{-nu t}
    u = 1.0 + 0.5 * np.sin(np.linspace(0, 6, 16)); assert np.array_equal(F.convection_speed(FAMILIES['F3'](M=16), u, 0.0), u)
    assert not np.any(F.convection_speed(FAMILIES['F1'](M=16), u, 0.0)) and not np.any(F.convection_speed(FAMILIES['F2'](M=16), u, 0.0))
    eq5 = FAMILIES['F5'](M=16); w = eq5.u0(); w[:16] += 0.1 * np.sin(eq5.x); c5 = F.convection_speed(eq5, w, 0.2)
    assert c5.size == eq5.n and c5[-1] == 0.0 and np.all(np.isfinite(c5))
    class _X: family = 'F9'
    try: F.convection_speed(_X(), u, 0.0); raise AssertionError('unknown family must raise')
    except ValueError: pass
    mu, sd = F.fit_reg_norm([np.stack([np.zeros(8), np.arange(8.0), np.full(8, np.nan)])])
    assert sd[0] == F.REG_SD_FLOOR and mu[0] == 0.0 and sd[2] == 1.0

# ---- 6. R13 cost ----
def test_feature_build_counted_in_feat_not_nn():
    """the regime build runs inside Integrator._feat (nfeat, t_feat -> w_feat), never in t_NN; F5's velocity (a conduction
    evaluation) is charged by that measurement, not as an assumed f"""
    eq = FAMILIES['F5'](M=16); s = RHEM3(eq, backend=KrylovRational, solver='hybrid'); w = eq.u0() * 1.01
    nf0, nn0, tn0 = s.c.nf, s.c.nNN, s.c.t_NN
    sp = s._feat(F.convection_speed, eq, w, 0.1)
    assert np.array_equal(sp, F.convection_speed(eq, w, 0.1)) and s.c.nfeat == 1 and s.c.t_feat > 0
    assert s.c.nf == nf0 and s.c.nNN == nn0 and s.c.t_NN == tn0
    with _roots():
        _save_net('regdummy', 13, dict(REG_META, e_prev_est='exact')); probe = []
        _, s = _run(FAMILIES['F3'](M=32, kappa0=0.2, T=0.3), 'regdummy', 24, probe=probe)
        assert len(probe) > 0 and s.c.nfeat >= len(probe) and s.c.t_feat > 0 and s.c.nNN >= len(probe)
        assert s.c.measured_weights()['w_feat'] > 0
