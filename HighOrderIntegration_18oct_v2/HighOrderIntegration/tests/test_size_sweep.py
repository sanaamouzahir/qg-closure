"""ML round 2, lane ML-1d (predictor size sweep): the default size is the v2 net bit for bit (spec, init, weights-file
meta, scheme loader); the new sizes have the MACs of their actual network (measured on the traced forward pass = the
parameter count = what the scheme charges), load in the scheme and in evaluate.py with the same forward pass as JAX; the
arms differ from SANAA5-ML-v2 only in the predictor; the selection rule. No fixtures (the built-in runner has none)."""
import os, sys, pickle, hashlib, tempfile, math, numpy as np, pytest
try:
    import jax  # noqa: F401
    from HighOrderIntegration.ml import models_jax as mj
    HAVE_JAX = True
except ImportError:
    HAVE_JAX = False
from HighOrderIntegration import paths

def _skip():
    if HAVE_JAX: return False
    if hasattr(pytest, 'skip'): pytest.skip('jax not installed')
    return True

V2_SPEC = [('conv', 10, 4, 3, 1, 'tanh'), ('conv', 4, 4, 3, 1, 'tanh'), ('conv', 4, 1, 3, 1, 'none')]     # 'small' at 673d8444
V2_INIT_SHA = 'ddcdab5dda7502a92f77af1ef28806d7e3cdf2bf8641a143d7e930a409fcc972'                        # mj.init(small, rng(0)) at 673d8444

def _sha(arrs):
    h = hashlib.sha256()
    for a in arrs: h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    return h.hexdigest()

def test_default_size_is_v2():
    if _skip(): return
    from HighOrderIntegration.ml.training.train_predictor_jax import _cli
    assert _cli(['predictor3_x'])['size'] == 'small' and mj.SIZE_SWEEP['s180'] == 'small'
    assert mj.arch('small', 10) == V2_SPEC and mj.arch(mj.SIZE_SWEEP['s180'], 10) == V2_SPEC
    assert _sha(mj.init(mj.arch('small', 10), np.random.default_rng(0))) == V2_INIT_SHA

def test_default_meta_bit_identical():
    """the weights-file meta of the default size: the v2 dict exactly (keys, order, values, pickle bytes); no 'layers'"""
    if _skip(): return
    from HighOrderIntegration.ml.training.train_predictor_jax import predictor_meta
    spec = mj.arch('small', 10); p = mj.init(spec, np.random.default_rng(0))
    meta, chk = predictor_meta('small', spec, p, 10)
    v2 = dict(macs_per_point=mj.macs(spec), arch='small', version=3, channels=list(range(10)))    # train_predictor_jax.py at 673d8444
    assert pickle.dumps(meta) == pickle.dumps(v2) and chk == dict(measured_jaxpr=180, from_params=180, from_spec=180)
    m60, _ = predictor_meta('tiny2', mj.arch('tiny2', 10), mj.init(mj.arch('tiny2', 10), np.random.default_rng(0)), 10)
    assert 'layers' not in m60 and m60['macs_per_point'] == 66

@pytest.mark.parametrize('name,expect', [('small', 180), ('tiny2', 66), ('s24', 26), ('s8', 10), ('estimator', 416), ('dilated', 276)])
def test_measured_macs(name, expect):
    if _skip(): return
    spec = mj.arch(name); p = mj.init(spec, np.random.default_rng(1))
    assert mj.measured_macs(p, spec) == mj.params_macs(p) == mj.macs(spec) == expect
    if spec[0][0] == 'conv': assert mj.measured_macs(p, spec, n=37) == expect           # per point, any n

class _Models:
    """temporary HOI_MODELS (paths.MODELS is read at call time by model_path)"""
    def __enter__(self):
        self.d = tempfile.TemporaryDirectory(); self.old = paths.MODELS; paths.MODELS = self.d.name; return self.d.name
    def __exit__(self, *a):
        paths.MODELS = self.old; self.d.cleanup()

def _write_net(models, name, size, seed=3):
    from HighOrderIntegration.ml.training.train_predictor_jax import predictor_meta
    spec = mj.arch(size, 10); rng = np.random.default_rng(seed); p = [rng.standard_normal(s) * 0.3 for s in mj.shapes(spec)]
    meta, _ = predictor_meta(size, spec, p, 10); os.makedirs(os.path.join(models, name))
    mj.save(os.path.join(models, name, 'weights.pkl'), p, meta, spec); return spec, p, meta

@pytest.mark.parametrize('size', ['s24', 's8', 'tiny2', 'small'])
def test_scheme_and_evaluate_load_size(size):
    """rhem3 builds the stack (from meta['layers'] for s24/s8), its forward equals JAX, it charges the actual network's
    MACs per point per ML prediction, and a short F1 run completes; evaluate.load_net / size_sweep.net_macs agree"""
    if _skip(): return
    from HighOrderIntegration.integrators.sanaa.rhem3 import RHEM3
    from HighOrderIntegration.equations.conduction import Heater1D
    from HighOrderIntegration.benchmark.protocols import run_one
    from HighOrderIntegration.ml.validation import evaluate, size_sweep
    from HighOrderIntegration.integrators import registry
    with _Models() as M:
        spec, p, meta = _write_net(M, f'predictor3_tst_{size}', size)
        s = RHEM3(Heater1D(M=32), solver='hybrid', pred='ml3', pred_model=f'tst_{size}', L_at='iterate', est_check=32, first_step='estimate', E1=0.2)
        net, m = s._ml_pred; x = np.random.default_rng(4).standard_normal((2, 10, 32))
        assert np.abs(net.forward(x) - np.asarray(mj.forward(mj.to_device(p), mj.jnp.asarray(x), spec))).max() < 1e-12
        assert m['macs_per_point'] == net.macs_per_point() == mj.macs(spec)
        assert size_sweep.net_macs(f'predictor3_tst_{size}') == mj.macs(spec)
        en, _ = evaluate.load_net(f'predictor3_tst_{size}'); assert np.abs(en.forward(x) - net.forward(x)).max() < 1e-12
        old = registry.REGISTRY.get('_tst')
        registry.REGISTRY['_tst'] = lambda q, **kw: RHEM3(q, solver='hybrid', pred='ml3', pred_model=f'tst_{size}', L_at='iterate', est_check=32, first_step='estimate', E1=0.2, **kw)
        try: r = run_one(Heater1D(M=32), '_tst', 16)
        finally:
            if old is None: registry.REGISTRY.pop('_tst', None)
            else: registry.REGISTRY['_tst'] = old
        assert r['nMAC'] > 0 and r['nMAC'] % (mj.macs(spec) * 32) == 0                   # whole ML predictions only

def test_scheme_rejects_inconsistent_net():
    if _skip(): return
    from HighOrderIntegration.integrators.sanaa.rhem3 import RHEM3
    from HighOrderIntegration.equations.conduction import Heater1D
    kw = dict(solver='hybrid', pred='ml3', L_at='iterate', est_check=32, first_step='estimate', E1=0.2)
    with _Models() as M:
        spec, p, meta = _write_net(M, 'predictor3_bad', 's24')
        f = os.path.join(M, 'predictor3_bad', 'weights.pkl'); d = pickle.load(open(f, 'rb'))
        d['meta']['macs_per_point'] = 20; pickle.dump(d, open(f, 'wb'))                   # a formula constant that is not the net
        with pytest_raises(ValueError): RHEM3(Heater1D(M=32), pred_model='bad', **kw)
        d['meta']['macs_per_point'] = 26; d['meta'].pop('layers'); pickle.dump(d, open(f, 'wb'))
        with pytest_raises(ValueError): RHEM3(Heater1D(M=32), pred_model='bad', **kw)

class pytest_raises:
    def __init__(self, exc): self.exc = exc
    def __enter__(self): return self
    def __exit__(self, t, v, tb):
        assert t is not None and issubclass(t, self.exc), f'expected {self.exc.__name__}, got {t}'
        return True

def test_arms_change_only_the_predictor():
    from HighOrderIntegration.integrators import registry
    old = registry.RHEM3; registry.RHEM3 = lambda p, **kw: kw
    try:
        v2 = registry.REGISTRY['SANAA5-ML-v2'](None)
        assert registry.REGISTRY['SANAA5-ML-s180'](None) == v2
        for s, tag in (('s60', 'v2_tiny2'), ('s24', 'v2_s24'), ('s8', 'v2_s8')):     # s60 = the existing tiny2 ablation net
            a = registry.REGISTRY[f'SANAA5-ML-{s}'](None)
            assert a == dict(v2, pred_model=tag), (s, a)
    finally: registry.RHEM3 = old

def test_selection_rule():
    from HighOrderIntegration.ml.validation.size_sweep import select
    macs = dict(big=180, mid=66, small=26, tiny=10)
    cells = {('F1', 128, 64): dict(big=0.50, mid=0.54, small=0.56, tiny=2.0),            # mid within 10 %, small not
             ('F3', 128, 64): dict(big=0.30, mid=0.31, small=0.32, tiny=0.33),           # all within 10 %
             ('F2', 64, 8): dict(big=math.nan, mid=math.nan, small=math.nan, tiny=math.nan)}
    per, pick, fails = select(cells, macs, 0.10)
    assert pick == 'mid' and per[('F1', 128, 64)]['smallest'] == 'mid' and per[('F3', 128, 64)]['smallest'] == 'tiny'
    assert per[('F2', 64, 8)]['rankable'] is False and fails['small'] == [('F1', 128, 64)]
    cells[('F4', 64, 16)] = dict(big=0.95, mid=math.nan, small=0.9, tiny=1.2)          # a net without q in a rankable cell fails it
    per, pick, fails = select(cells, macs, 0.10)
    assert ('F4', 64, 16) in fails['mid'] and pick == 'big'

def test_full_step_macs():
    """A1: the per-step n_MAC per point = predictor + (estimator 416 + 12 M) / M; 195.25 / 81.25 / 41.25 / 25.25 at M = 128"""
    from HighOrderIntegration.ml.validation.size_sweep import full_macs
    assert [full_macs(p, 416, 128) for p in (180, 66, 26, 10)] == [195.25, 81.25, 41.25, 25.25]
